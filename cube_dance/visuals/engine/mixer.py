"""A 4-deck preset mixer: several preset engines blended by per-deck volume.

Each deck is an independent ``VisualEngine`` running a preset with its own
evolution state, knob params, and pad triggers; the decks share one
``VisualParams`` (the global button flags) and are blended additively, each
weighted by its deck volume (the F1 fader). The mixer is a ``Visual``.
"""

from __future__ import annotations

import math

import numpy as np

from ..params import VisualParams
from .context import EnvFollower
from .engine import VisualEngine


SAFE = "deep"  # what comes on when a look breaks


class DeckMixer:
    def __init__(
        self,
        model,
        n_buckets: int = 8,
        vparams: VisualParams | None = None,
        deck_presets: list[str] | None = None,
    ) -> None:
        from ... import presets

        from ...control.surface import Surface

        self.surface = Surface(self)
        self.errors = [""] * 4
        self._fallback = {}
        self.safe_at = {}  # when a broken look was last swapped for the safe one
        self._awaiting_frame = set()
        self._ready = {}  # name: (source, engine), built ahead of time
        self.model = model
        self.n_buckets = n_buckets
        self.vparams = vparams or VisualParams()
        order = list(presets.PRESET_ORDER)
        names = list(deck_presets or order[:4])
        while len(names) < 4:
            names.append(order[len(names) % len(order)])
        self.n_decks = 4
        self.decks: list[VisualEngine] = []
        self.preset_name: list[str] = []
        self.preset_index: list[int] = []
        for name in names[:4]:
            self.decks.append(self._make_deck(name))
            self.preset_name.append(name)
            self.preset_index.append(order.index(name) if name in order else 0)
        self.volumes: list[float] = [0.85, 0.0, 0.0, 0.0]
        self._scratch = np.zeros((model.n, 3), np.float32)
        self._acc = np.zeros((model.n, 3), np.float32)
        self._pulse = EnvFollower(0.18)
        self._last_t: float | None = None

    def _make_deck(self, name: str) -> VisualEngine:
        from ... import presets

        eng = VisualEngine(self.model, n_buckets=self.n_buckets, vparams=self.vparams)
        presets.load(name, eng)
        return eng

    def set_deck_preset(self, i: int, name: str) -> None:
        self._replace(i, name, self._make_deck(name))

    def _replace(self, i, name, engine):
        from ... import presets

        self.surface.cancel(i)
        self.surface.target[i] = 0
        self._fallback.pop(i, None)
        self._awaiting_frame.discard(i)
        self.errors[i] = ""
        self.decks[i] = engine
        self.preset_name[i] = name
        self.preset_index[i] = presets.PRESET_ORDER.index(name) if name in presets.PRESET_ORDER else 0

    def _builder(self, source, name):
        from ...program import install, program_namespace

        namespace = program_namespace(source, name)
        return lambda: install(VisualEngine(self.model, self.n_buckets, self.vparams), namespace)

    def prepare(self, source, name) -> None:
        """Build a program now, from any thread, so that ``load_code`` has it at once. Keeps the last few."""
        engine = self._builder(source, name)()
        self._ready.pop(name, None)
        self._ready[name] = source, engine
        for old in list(self._ready)[:-4]:
            self._ready.pop(old, None)

    def load_code(self, i, source, name, trial=True):
        """Try a trusted file away from the current deck before swapping.

        ``trial=False`` skips the test frames, which halves the hitch when a checked program
        loads mid-show. A bad first frame still puts the old look back.
        """
        from ..base import Features

        ready = self._ready.pop(name, None)
        if trial or ready is None or ready[0] != source:
            build = self._builder(source, name)
        else:
            build = lambda: ready[1]
        if trial:
            probe = build()
            out = np.zeros_like(self._scratch)
            bands = np.zeros(self.n_buckets, np.float32)
            audio = Features(buckets_l=bands, buckets_r=bands.copy(), wave=np.zeros((96, 2), np.float32))
            for t in (0.0, 1 / 60):
                probe.render(self.model, t, audio, out.view())
                if not np.isfinite(out).all():
                    raise ValueError("Non-finite output")
        # Several edits can arrive before the first real frame on a muted deck.
        active = (
            self._fallback[i] if i in self._awaiting_frame else (self.preset_name[i], self.decks[i])
        )
        candidate = build()
        candidate._user_file = True
        self._replace(i, name, candidate)
        self._fallback[i] = active
        self._awaiting_frame.add(i)

    # --- Performance surface accessors (for the F1 panel + app) --------------
    def fire(self, deck: int, label: str, strength: float = 1.0):
        if 0 <= deck < self.n_decks:
            return self.decks[deck].fire(label, strength)
        return None

    def trigger_hold(self, deck: int, label: str) -> bool:
        tr = self.decks[deck].triggers.get(label) if 0 <= deck < self.n_decks else None
        return bool(tr and tr.hold)

    def trigger_cells(self, deck: int):
        """Up to 4 (label, (r,g,b)) for a deck's pad column (top to bottom)."""
        eng = self.decks[deck]
        return [
            (lbl, eng.program.rgb(lbl) if eng.program else eng.triggers[lbl].color)
            for lbl in eng.trigger_order[:4]
        ]

    def trigger_label(self, deck: int, row: int):
        eng = self.decks[deck]
        return eng.trigger_order[row] if row < len(eng.trigger_order) else None

    def knob_labels(self, deck: int):
        return [kb.label for kb in self.decks[deck].knob_spec]

    def knob_vals(self, deck: int):
        return list(self.decks[deck].knob_vals)

    def set_knob(self, deck: int, i: int, v: float) -> None:
        eng = self.decks[deck]
        if i < len(eng.knob_vals):
            eng.knob_vals[i] = float(v)

    def reset_knobs(self, deck: int) -> None:
        eng = self.decks[deck]
        eng.knob_vals = [kb.default for kb in eng.knob_spec]

    # --- Frame ---------------------------------------------------------------
    def update(self, model, t: float, features, *, external=None) -> None:
        """Optionally mix a pre-rendered (deck index, RGB array) in one slot."""
        vp = self.vparams
        dt = 0.0 if self._last_t is None else max(0.0, min(t - self._last_t, 0.1))
        self._last_t = t
        self.surface.tick(features, dt)
        acc = self._acc
        acc[:] = 0.0
        for i, deck in enumerate(self.decks):
            v = float(self.volumes[i]) if i < len(self.volumes) else 0.0
            if v <= 0.005:
                # Don't replay a stale press when the fader comes back up.
                deck.transients.clear()
                if deck.program:
                    deck.program.events.clear()
                    for pad in deck.program.buttons.values():
                        pad.pressed = pad.released = False
                continue
            if external is not None and i == external[0]:
                # Keep the resident preset intact while Studio occupies its fader.
                acc += external[1] * v
                continue
            try:
                deck.render(model, t, features, self._scratch.view())
                if i in self._fallback and not deck.program and not np.isfinite(self._scratch).all():
                    raise ValueError("Non-finite program output")
                self._awaiting_frame.discard(i)
            except Exception as exc:
                if i not in self._fallback:
                    if self.preset_name[i] == SAFE and self.safe_at.get(i) == t:
                        raise  # it has only just been put there
                    self.set_deck_preset(i, SAFE)
                    self.safe_at[i] = t
                    self.errors[i] = f"Deck {i + 1} restored {SAFE}: {exc}"
                    continue
                name, previous = self._fallback[i]
                previous_was_file = getattr(previous, "_user_file", False)
                self._replace(i, name, previous)
                self.errors[i] = f"Deck {i + 1} restored {name}: {exc}"
                if previous_was_file:
                    # A previous edit may fail on the same audio or event.
                    self._fallback[i] = ("deep", self._make_deck("deep"))
                try:
                    previous.render(model, t, features, self._scratch.view())
                    if not np.isfinite(self._scratch).all():
                        raise ValueError("Non-finite output")
                except Exception as restore_error:
                    self.set_deck_preset(i, "deep")
                    self.errors[i] = f"Deck {i + 1} restored deep: {exc} / {restore_error}"
                    self._scratch.fill(0)
            acc += self._scratch * v

        if vp.sync_pulse:  # SYNC: pump the whole rig on detected kicks
            for e in getattr(features, "events", None) or []:
                if e.kind == "kick":
                    self._pulse.trigger(e.strength)
            acc *= 1.0 + 0.55 * self._pulse.step(dt)

        if vp.blackout:
            acc.fill(0.0)
        if vp.master != 1.0:
            acc *= vp.master
        if not math.isfinite(float(acc.sum())):
            np.nan_to_num(acc, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        np.clip(acc, 0.0, 1.0, out=model.colors)
