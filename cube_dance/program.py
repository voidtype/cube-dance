"""Cube program API 1. See docs/programs.md for the single-file contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
import math
import numpy as np

from .fast import HELPERS, quicker
from .geometry import CORNER_SIGNS, build_edges
from .spare import KNOBS as SPARE_KNOBS, PADS as SPARE_PADS, Spare, fill
from .visuals.base import Features


@dataclass(frozen=True)
class Knob:
    default: float = 0.5
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self):
        if not (
            math.isfinite(self.high - self.low)
            and self.low < self.high
            and self.low <= self.default <= self.high
        ):
            raise ValueError("Knob needs a finite range containing its default")

    def value(self, position):
        return self.low + position * (self.high - self.low)


@dataclass(frozen=True)
class Pad:
    mode: str = "fire"
    swatch: str | None = None
    group: str = "default"

    def __post_init__(self):
        if self.mode not in ("fire", "hold", "toggle", "choose"):
            raise ValueError(f"Unknown pad mode {self.mode!r}")


@dataclass
class PadState:
    pressed: bool = False
    released: bool = False
    held: bool = False
    active: bool = False
    strength: float = 0.0


def colour(value):
    """Resolve a #RRGGBB or fractional RGB triple to immutable float32."""
    if isinstance(value, str):
        if len(value) != 7 or not value.startswith("#"):
            raise ValueError("Use #RRGGBB for swatches")
        value = np.array(list(bytes.fromhex(value[1:])), np.float32) / 255
    rgb = np.array(value, dtype=np.float32, copy=True)
    if rgb.shape != (3,) or not ((rgb >= 0) & (rgb <= 1)).all():
        raise ValueError("Expected RGB values in [0,1]")
    rgb.flags.writeable = False
    return rgb


def _readonly(a):
    view = a.view()
    view.flags.writeable = False
    return view


class Cube:
    """Optional coordinates and masks. Index order always matches the LED buffer."""

    def __init__(self, model):
        self.n = model.n
        self.xyz = _readonly(model.positions)
        self.xyz01 = _readonly(np.clip(0.5 + self.xyz / model.cfg.side_m, 0.0, 1.0))
        self.normals = _readonly(model.normal)
        self.corners = _readonly(model.corner_mask)
        self.edges = _readonly(model.edge_mask)
        self.posts = _readonly(
            self.edges & np.isin(model.element_id, [e.index for e in build_edges() if e.axis == 1])
        )
        self.rails = _readonly(self.edges & ~self.posts)
        self.top = _readonly(self.xyz[:, 1] >= 0)
        self.bottom = _readonly(~self.top)
        self.regions = MappingProxyType({k: _readonly(v) for k, v in model.region_indices.items()})
        self.corner = tuple(_readonly(idx) for idx in model.corner_indices.values())
        self.corner_xyz = _readonly(np.asarray(CORNER_SIGNS, np.float32) * model.cfg.half)
        self.runs = tuple(slice(i, i + n) for i, n in model.run_spans)
        self.panels = tuple(
            tuple(slice(i, i + n) for i, n in p["spans"]) for p in getattr(model, "panels", ())
        )
        self.paths = tuple(
            _readonly(idx[np.argsort(self.xyz[idx, e.axis], kind="stable")])
            for e in build_edges()
            for idx in [model.edge_indices[e.index]]
        )
        diagonal = np.zeros(model.n, bool)
        for run in self.runs:
            if self.corners[run.start] and np.count_nonzero(np.ptp(self.xyz[run], axis=0) > 0.01) >= 2:
                diagonal[run] = True
        self.diagonals = _readonly(diagonal)
        self.rng = np.random.default_rng(42)
        self._routes = {}

    def route(self, start, end):
        """Geometric progress along one edge, including its two corner pieces.

        Return matching (LED indices, fractional distance). Ascending distance
        follows travel direction even if two strips were wired in reverse.
        """
        key = (start, end)
        if key not in self._routes:
            diff = start ^ end
            if diff not in (1, 2, 4) or not (0 <= start < 8 and 0 <= end < 8):
                raise ValueError("Route endpoints must be adjacent corners 0–7")
            axis = (4, 2, 1).index(diff)
            signs = tuple(s for j, s in enumerate(CORNER_SIGNS[start]) if j != axis)
            edge = next(e for e in build_edges() if e.axis == axis and e.fixed == signs)
            pixels = np.concatenate((self.corner[start], self.paths[edge.index], self.corner[end]))
            progress = self.xyz01[pixels, axis]
            if end < start:
                progress = 1 - progress
            order = np.argsort(progress, kind="stable")
            self._routes[key] = _readonly(pixels[order]), _readonly(progress[order])
        return self._routes[key]


@dataclass
class Frame:
    cube: Cube
    audio: Features
    t: float
    dt: float
    discontinuity: bool
    state: object
    knob: dict
    pad: dict
    colour: dict
    events: tuple
    energy: float
    reverse: bool
    freeze: bool
    size: float
    lights: dict = field(default_factory=dict)

    @property
    def track(self):
        """The song on the deck being heard (see song.Track), or None if that isn't known."""
        return getattr(self.audio, "track", None)

    def light(self, pad, rgb, brightness=1.0):
        """Set this frame's pad light independently of the colour being drawn."""
        if pad not in self.pad:
            raise KeyError(pad)
        self.lights[pad] = colour(rgb) * max(0.0, min(1.0, brightness))

    def is_quiet(self, ahead_s: float = 0.0, window_s: float = 4.0, *, threshold: float = 0.35) -> bool:
        """Lazy lookahead: True when upcoming track waveform is a quiet section/breakdown."""
        lk = getattr(self.audio, "lookahead", None)
        return bool(lk.is_quiet(ahead_s=ahead_s, window_s=window_s, threshold=threshold)) if lk is not None else False

    def is_riser(self, ahead_s: float = 0.0, window_s: float = 6.0, *, min_rise: float = 0.14) -> bool:
        """Lazy lookahead: True when upcoming track waveform is building/rising."""
        lk = getattr(self.audio, "lookahead", None)
        return bool(lk.is_riser(ahead_s=ahead_s, window_s=window_s, min_rise=min_rise)) if lk is not None else False

    def is_drop(self, ahead_s: float = 4.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> bool:
        """Lazy lookahead: True when a bass/energy drop lands within ``ahead_s`` seconds."""
        lk = getattr(self.audio, "lookahead", None)
        return bool(lk.is_drop(ahead_s=ahead_s, pre_s=pre_s, post_s=post_s)) if lk is not None else False

    def drop_in(self, max_ahead_s: float = 16.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> float | None:
        """Lazy lookahead: seconds until the next drop within ``max_ahead_s``, or ``None``."""
        lk = getattr(self.audio, "lookahead", None)
        return lk.drop_in(max_ahead_s=max_ahead_s, pre_s=pre_s, post_s=post_s) if lk is not None else None


def turned(model, quarters: int):
    """Which light each light copies when a picture goes ``quarters`` of the way round, clockwise from above.

    The cube is the same from every side but for a few corner panels, which take the nearest light there is.
    """
    from scipy.spatial import cKDTree

    angle = math.pi / 2 * (quarters % 4)
    back = np.round([[math.cos(angle), 0, -math.sin(angle)], [0, 1, 0], [math.sin(angle), 0, math.cos(angle)]])
    # Which way a light faces counts too, so the outside of a beam doesn't take from its inside
    where = np.hstack((np.asarray(model.positions), 0.2 * np.asarray(model.normal)))
    return cKDTree(where).query(np.hstack((where[:, :3] @ back, where[:, 3:] @ back)))[1]


def _spec(ns, key, cls):
    values = dict(ns.get(key, {}))
    if not all(isinstance(k, str) and k.strip() and isinstance(v, cls) for k, v in values.items()):
        raise ValueError(f"Invalid {key} declaration")
    return values


class Program:
    """One instance per deck. The mixer owns gain, master effects and clipping."""

    def __init__(self, engine, ns):
        from .visuals.engine.element import Knob as Control, Trigger

        if ns.get("API") != 1 or not callable(ns.get("render")):
            raise ValueError("A program needs API = 1 and render(frame, rgb)")
        self.draw = ns["render"]
        self.knobs = _spec(ns, "KNOBS", Knob)
        self.pads = _spec(ns, "PADS", Pad)
        if len(self.pads) > 4:
            raise ValueError("Each program has four pad slots")
        self.swatches = {
            k: colour(v) for k, v in _spec(ns, "SWATCHES", (str, tuple, list, np.ndarray)).items()
        }
        for name, spec in self.pads.items():
            if spec.swatch is not None and spec.swatch not in self.swatches:
                raise ValueError(f"{name} refers to undeclared swatch {spec.swatch!r}")
        quarters = ns.get("CROWD_TURN", 0)
        if quarters not in (0, 1, 2, 3):
            raise ValueError("CROWD_TURN is 0, 1, 2 or 3 quarter turns")
        self.turn = turned(engine.model, quarters) if quarters else None
        self.cube = Cube(engine.model)
        self.state = ns.get("setup", lambda cube: {})(self.cube)
        self.buttons = {k: PadState() for k in self.pads}
        self.events = []
        self.lights = {}
        self.last = None
        self.energy = 0.0
        engine.knob_spec = [
            Control(k, k, (v.default - v.low) / (v.high - v.low)) for k, v in self.knobs.items()
        ]
        engine.knob_vals = [k.default for k in engine.knob_spec]
        engine.triggers = {
            k: Trigger(k, self.rgb(k), None, hold=v.mode == "hold") for k, v in self.pads.items()
        }
        engine.trigger_order = list(self.pads)
        # The slots it leaves empty get controls that work on any picture
        self.spare = Spare(self.cube, fill(self.knobs, SPARE_KNOBS), fill(self.pads, SPARE_PADS))
        engine.knob_spec += [Control(k, k, SPARE_KNOBS[k]) for k in self.spare.knobs]
        engine.knob_vals = [k.default for k in engine.knob_spec]
        engine.triggers.update({k: Trigger(k, self.rgb(k), None, hold=SPARE_PADS[k] == "hold") for k in self.spare.pads})
        engine.trigger_order += self.spare.pads
        engine.program = self

    def rgb(self, label):
        if label not in self.pads:
            shade = 255 if self.spare.lit(label) else 110
            return (shade, shade, shade)
        pad = self.buttons[label]
        rgb = self.swatches.get(self.pads[label].swatch, (1.0, 1.0, 1.0))
        value = self.lights.get(label)
        if value is None:
            value = np.asarray(rgb) * (1.0 if pad.active else 0.74)
        return tuple(int(255 * x + 0.5) for x in value)

    def active(self, label):
        return self.spare.lit(label) if label not in self.pads else self.buttons[label].active

    def press(self, label, strength):
        if label not in self.pads:
            return _SpareRelease(self.spare, label) if self.spare.press(label) else None
        p, spec = self.buttons[label], self.pads[label]
        p.pressed, p.strength = True, strength
        self.events.append((label, "press", strength))
        if spec.mode == "toggle":
            p.active = not p.active
        elif spec.mode == "choose":
            for key, other in self.pads.items():
                if other.mode == "choose" and other.group == spec.group:
                    self.buttons[key].active = key == label
        elif spec.mode == "hold":
            p.held = p.active = True
            return _Release(self, label)

    def render(self, eng, t, audio, out):
        delta = 0.0 if self.last is None else t - self.last
        jump = delta < 0 or delta > 0.5
        dt = 0.0 if jump else delta
        self.last = t
        self.energy += (float(audio.level) - self.energy) * (1.0 - math.exp(-dt / 0.6))
        vp = eng.vparams
        frame = Frame(
            self.cube,
            audio,
            t,
            dt,
            jump,
            self.state,
            {k: v.value(x) for (k, v), x in zip(self.knobs.items(), eng.knob_vals)},
            self.buttons,
            MappingProxyType(self.swatches),
            tuple(self.events),
            min(1.0, self.energy * 1.3),
            vp.reverse,
            vp.freeze,
            1.4 if vp.size_boost else 1.0,
        )
        out.fill(0)
        try:
            self.draw(frame, out)
            if out.shape != (self.cube.n, 3) or out.dtype != np.float32 or not np.isfinite(out).all():
                raise ValueError("render must write finite RGB into the supplied (N,3) float32 array")
            if self.turn is not None:
                out[:] = out[self.turn]
            self.spare.draw(dict(zip(self.spare.knobs, eng.knob_vals[len(self.knobs):])), audio, dt, out)
            if vp.mono:
                out[:] = out.max(axis=1, keepdims=True)
            self.lights = frame.lights
        finally:
            self.events.clear()
            for pad in self.buttons.values():
                pad.pressed = pad.released = False


@dataclass
class _Release:
    program: Program
    label: str

    def release(self):
        p = self.program.buttons[self.label]
        if p.held:
            p.held = p.active = False
            p.released = True
            self.program.events.append((self.label, "release", 0.0))


@dataclass
class _SpareRelease:
    spare: Spare
    label: str

    def release(self):
        self.spare.release(self.label)


def install(engine, ns):
    """Accept a versioned program or an existing preset/standalone Effect."""
    if "API" in ns or "render" in ns:
        Program(engine, ns)
    else:
        if callable(ns.get("build")):
            ns["build"](engine)
        elif callable(ns.get("Effect")):
            import inspect

            cls = ns["Effect"]
            engine.add(cls(engine.model) if inspect.signature(cls).parameters else cls())
        else:
            raise ValueError(
                "Expected API = 1 and render(frame, rgb), build(engine), or an Effect class"
            )
        engine.set_schema(ns.get("KNOBS"), ns.get("TRIGGERS"))
    return engine


def program_namespace(source, name):
    """Execute only trusted local code. This is not a security boundary."""
    ns = {"__name__": "cube_dance.presets.user_program", "__package__": "cube_dance.presets", **HELPERS}
    exec(quicker(source, name), ns)
    return ns
