"""Thin glue between the browser and the REAL cube_dance engine.

This file lives only in ``web/`` and imports the engine package *unchanged* — no
edits to ``cube_dance`` anywhere. It runs inside Pyodide (CPython+numpy in WASM).
JS owns the screen, audio and controls; this owns the actual visual engine.

Data exchange is zero-marshalling: Python owns both buffers and JS reads/writes
their Float32Array views each frame (see ``feat`` / ``out``).
"""

from __future__ import annotations

import numpy as np

# --- Pyodide/WASM compatibility shim (glue only — the engine is untouched) ---
# On 32-bit numpy (WASM), np.choose() refuses an int64 index under the 'safe'
# cast rule; the desktop default int is int64, so hsv_to_rgb() (used by every
# element) trips on it. Coerce the index to the platform int. No-op on 64-bit.
if np.intp(0).itemsize < 8:  # pragma: no cover - only true under Pyodide/WASM
    _np_choose = np.choose

    def _safe_choose(a, choices, out=None, mode="raise"):
        return _np_choose(np.asarray(a).astype(np.intp), choices, out=out, mode=mode)

    np.choose = _safe_choose

from cube_dance.hardware.model import build_hardware_model
from cube_dance.boards import BoardLook, board_mesh, load_boards
from cube_dance.stage import load_stage
from cube_dance.panel_mesh import PanelMesh
from cube_dance.scenery import build_dj_gear, build_ground, build_tripods
from cube_dance.truss import build_arm, build_truss
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer
from cube_dance import presets

# feat buffer layout (JS writes these each frame; see web/main.js):
#  0 level  1 bass  2 mid  3 treble  4 bass_l  5 bass_r  6 beat  7 kick(0/1)
#  8 kickStrength   9..16 buckets_l[8]   17..24 buckets_r[8]
#  25 .. 25+M-1  waveform L   25+M .. 25+2M-1  waveform R   (the scope; M=_WAVE_M)
_WAVE_M = 96  # downsampled oscilloscope samples per channel (fed by the web glue)
_F = 25 + 2 * _WAVE_M

# Downhill beyond the audience, across the clearing from Stumpy.
_FIRE = (-9.0, 19.0)
_WORKSHOP = (-4.5, -7.0)
_RAFFLE = (7.03, 5.05)  # just beyond the right edge of Set Times, toward Stumpy


class _Ev:  # the minimal onset event the engine reads (.kind / .strength)
    __slots__ = ("kind", "strength")

    def __init__(self, kind: str, strength: float = 1.0) -> None:
        self.kind = kind
        self.strength = float(strength)


class Bridge:
    def __init__(self, preset: str = "atlas") -> None:
        # The REAL hardware layout (cube_dance/hardware/fixture_map.toml) — same
        # interface as the old abstract model, so the engine is untouched.
        self.model = build_hardware_model()
        self.n = int(self.model.n)
        self.panels = PanelMesh(self.model)
        self.panel_means = np.zeros((len(self.model.panels), 3), np.float32)
        self._beat_seen, self._beat_at, self._beats, self._bpm = (0.0, 0.0), -9.0, 0, 0.0
        self.mixer = DeckMixer(self.model, deck_presets=[preset, "snake", "impulse", "countdown"])
        self.mixer.volumes[0] = 1.0
        self.surface = self.mixer.surface
        self.out = self.model.colors
        self.studio_rgb = np.zeros_like(self.out)
        self.feat = np.zeros(_F, np.float32)
        self.boards = BoardLook(self.model.positions)  # Luke's extra LED boards
        self.board_rgb = self.boards.colors
        self._board_at = 0.0

    @property
    def eng(self):
        return self.mixer.decks[self.surface.focus]

    @property
    def preset(self):
        return self.mixer.preset_name[self.surface.focus]

    # --- one-time geometry for the renderer -------------------------------
    def shaders(self):
        import json
        from pathlib import Path

        folder = Path("cube_dance/render")
        return json.dumps({p.stem: p.read_text(encoding="utf-8") for p in folder.glob("*.glsl")})

    def gear(self):
        stage = load_stage(self.model.cfg)
        return np.vstack([build_dj_gear(stage, interactive=True), build_tripods(stage)]).ravel()

    def boards_mesh(self):
        size, spots = load_boards(load_stage(self.model.cfg))
        return board_mesh(size, next(iter(spots.values()))).ravel()

    def heights(self):
        grid = np.linspace(-24.0, 24.0, 193)
        return load_stage(self.model.cfg).hill.height(*np.meshgrid(grid, grid)).astype("f4").ravel()

    def lamps(self):
        from cube_dance.stump_lights import lights

        fixtures, self.beams = lights(load_stage(self.model.cfg))
        return fixtures.ravel()

    def stars(self):
        from cube_dance.sky import star_field

        return star_field(load_stage(self.model.cfg).sky).ravel()

    def board_mesh(self):
        from cube_dance.set_times import structure

        mesh, self.notice = structure(load_stage(self.model.cfg))
        return mesh.ravel()

    def board_art(self, data=""):
        import json
        from cube_dance.set_times import art

        return json.dumps(art(json.loads(data) if data else None))

    def ground(self):
        return np.hstack(build_ground(self.model.cfg)[:2]).ravel()

    def trees(self):
        from cube_dance.woodland import build_woodland

        trunks, leaves = build_woodland(load_stage(self.model.cfg))
        # Leave a small pocket around the stone ring without moving any gums.
        quads = leaves.reshape(-1, 6, 6)
        x, y, z = quads[:, :, :3].mean(axis=1).T
        brush = (y < 0) & (np.hypot(x - _FIRE[0], z - _FIRE[1]) < 2.0)
        # Clear low brush from the short path to the hidden workshop.
        brush |= (y < 3.5) & (np.hypot(x - _WORKSHOP[0] + 2, z - _WORKSHOP[1] - 0.6) < 3.7)
        self.leaves = quads[~brush].reshape(-1, 6)
        return trunks.ravel()

    def wood(self):
        from cube_dance.deadwood import deadwood

        return deadwood(load_stage(self.model.cfg).hill).ravel()

    def canvas_json(self) -> str:
        """Static faces and strip endpoints for Canvas, in physical LED order."""
        import json

        def strip(start, count):
            a, b = self.model.positions[[start, start + count - 1]]
            return [int(start), int(count), a.tolist(), b.tolist()]

        return json.dumps([
            {**{key: np.asarray(panel[key]).tolist() for key in ("center", "normal", "u", "v")},
             "strips": [strip(*span) for span in panel["spans"]]}
            for panel in self.model.panels
        ])

    def scene_json(self) -> str:
        """Panels, stage and speakers for the renderer (metres), as JSON."""
        import json

        stage = load_stage(self.model.cfg)
        from cube_dance.stump import UV_RESPONSE
        from cube_dance.set_times import placement
        from cube_dance.booth import LAYOUT

        tripod = stage.tripods[-1] if stage.tripods else None
        vec = lambda a: [round(float(x), 5) for x in np.ravel(a)]
        return json.dumps(
            {
                "subs": stage.sub_footprints,
                "booth": LAYOUT,
                "boards": load_boards(stage)[0].tolist() if stage.boards else None,
                "raffle": [*_RAFFLE, float(stage.hill.height(*_RAFFLE))],
                "workshop": [*_WORKSHOP, float(stage.hill.height(*_WORKSHOP))],
                "fire": _FIRE,
                "fireY": float(stage.hill.height(*_FIRE)),
                "tripod": [tripod.base[0], tripod.base[2], tripod.radius] if tripod else [0, 0, 0],
                "board": placement(stage) if stage.board else None,
                "stump": stage.stump,
                "uvResponse": UV_RESPONSE,
                "stumpY": float(stage.hill.height(*stage.stump["position"])) if stage.stump else None,
                "left": [bool(p["center"][0] < 0) for p in self.model.panels],
                "radius": float(np.linalg.norm(self.model.positions, axis=1).max()),
                "boxes": [
                    {
                        "name": b.name,
                        "kind": b.kind,
                        "model": b.model,
                        "center": vec(b.center),
                        "size": vec(b.size),
                        "rot": vec(b.rot),
                    }
                    for b in stage.boxes
                ],
            }
        )

    def truss(self) -> np.ndarray:
        """Aluminium: flat float32 [x y z nx ny nz] per vertex, cube truss + speaker arms."""
        parts = [build_truss(self.model.cfg)]
        parts += [build_arm(*arm) for arm in load_stage(self.model.cfg).arms]
        return np.concatenate([np.hstack(p) for p in parts]).astype(np.float32).ravel()

    def preset_list(self):
        return list(presets.PRESET_ORDER)

    def preset_source(self, name: str) -> str:
        """The real .py source of a built-in preset, with package-relative imports
        rewritten to absolute so the edited copy runs standalone via load_code()."""
        import os
        import re

        path = os.path.join(os.path.dirname(presets.__file__), name + ".py")
        try:
            src = open(path).read()
        except OSError:
            return ""
        return re.sub(r"(?m)^from \.\.", "from cube_dance.", src)

    # --- schema (knobs + trigger pads) for the on-screen controller -------
    def schema(self):
        eng = self.eng
        focus = self.surface.focus
        ranges = list(eng.program.knobs.values()) if eng.program else []
        return {
            "ok": True,
            "name": self.preset,
            "deck": focus,
            "decks": list(self.mixer.preset_name),
            "page": self.surface.page,
            "volumes": list(self.mixer.volumes),
            "knobs": [
                {
                    "label": k.label,
                    "effect": k.effect,
                    "value": float(v),
                    "low": ranges[i].low if i < len(ranges) else 0.0,
                    "high": ranges[i].high if i < len(ranges) else 1.0,
                }
                for i, (k, v) in enumerate(zip(eng.knob_spec, eng.knob_vals))
            ],
            "triggers": [
                {"label": k, "hold": eng.triggers[k].hold, "color": list(rgb)}
                for k, rgb in self.mixer.trigger_cells(focus)
            ],
            "swatches": self.surface.swatches(focus),
        }

    def select(self, deck):
        self.surface.focus = int(deck)
        return self.schema()

    def volume(self, i, value):
        self.mixer.volumes[i] = max(0.0, min(1.0, float(value)))

    def load(self, name):
        try:
            self.mixer.set_deck_preset(self.surface.focus, name)
            return self.schema()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def load_code(self, src, name="dropped"):
        try:
            self.mixer.load_code(self.surface.focus, src, name)
            return self.schema()
        except Exception:
            import traceback

            return {"ok": False, "error": traceback.format_exc()}

    def set_knob(self, i, v):
        self.mixer.set_knob(self.surface.focus, i, v)

    def fire(self, label):
        self.press(self.surface.focus, self.eng.trigger_order.index(label))

    def press(self, deck, row):
        self.surface.press(deck, row)

    def release(self, deck, row):
        self.surface.release(deck, row)

    def cancel(self):
        self.surface.cancel()

    def page(self, enabled):
        self.surface.show_colours(bool(enabled))

    def target_step(self, step):
        i = self.surface.focus
        count = len(self.surface.swatches(i))
        if count:
            self.surface.target[i] = (self.surface.target[i] + step) % count

    def assign(self, index, hexcode):
        self.surface.assign(self.surface.focus, index, hexcode)

    def feedback(self):
        import json

        return json.dumps([self.surface.cells(), self.mixer.errors])

    def set_flag(self, name, on):
        if name == "quant":
            self.surface.quant = bool(on)
        elif hasattr(self.mixer.vparams, name):
            setattr(self.mixer.vparams, name, bool(on))

    def reset_knobs(self):
        self.mixer.reset_knobs(self.surface.focus)
        return self.mixer.knob_vals(self.surface.focus)

    def _mark_beat(self, f, t, kick):
        """The page sends a kick and a beat phase. Programs also get whole beats and a tempo."""
        phase, at = self._beat_seen
        rate = (f.beat - phase) / (t - at) if t > at else 0.0
        if 1.0 < rate < 3.4 and not kick:  # beats per second, on frames that don't cross one
            self._bpm = rate * 60
        if t < self._beat_at:
            self._beat_at = -9.0
        if (kick or f.beat < phase - 0.5) and t - self._beat_at > 0.28:
            f.beat_hit, self._beats, self._beat_at = True, self._beats + 1, t
        self._beat_seen = f.beat, t
        f.beats, f.bpm = self._beats, self._bpm

    # --- the frame --------------------------------------------------------
    def step(self, t: float, confidence=0.0, studio_deck=-1) -> None:
        b = self.feat
        evs = [_Ev("kick", float(b[8]) or 1.0)] if b[7] > 0.5 else []
        feats = Features(
            level=float(b[0]),
            bass=float(b[1]),
            mid=float(b[2]),
            treble=float(b[3]),
            bass_l=float(b[4]),
            bass_r=float(b[5]),
            buckets_l=np.asarray(b[9:17], np.float32),
            buckets_r=np.asarray(b[17:25], np.float32),
            events=evs,
            beat=float(b[6]),
            beat_confidence=float(confidence),
            event_kinds=("kick",),
            # (m,2) stereo waveform for scope effects — atlas's oscilloscope reads this.
            wave=np.stack(
                [
                    np.asarray(b[25 : 25 + _WAVE_M], np.float32),
                    np.asarray(b[25 + _WAVE_M : 25 + 2 * _WAVE_M], np.float32),
                ],
                axis=1,
            ),
        )
        self._mark_beat(feats, float(t), bool(evs))
        external = (studio_deck, self.studio_rgb) if studio_deck >= 0 else None
        self.mixer.update(self.model, float(t), feats, external=external)
        self.panel_means[:] = self.panels.average(self.out)
        self.boards.update(self.out, float(t) - self._board_at, dark=self.mixer.vparams.blackout)
        self._board_at = float(t)


BRIDGE = Bridge("atlas")
