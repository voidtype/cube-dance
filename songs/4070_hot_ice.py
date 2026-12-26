"""Hot ice: a liquid that holds far more than it should, and sets solid, and warm, from a single grain.

First the frame is brim-full of clear dim rose, dead still, with one bright line round the roof where the liquid
stands above the glass. Every bar a pinch of white is stirred in at a corner, sinks and is gone. The voice sends
ripples both ways round the brim, and the closer the drop the harder the corners tremble.

In the dark one white grain falls down a post. Where it lands pearl needles shoot out through the liquid, each at
its own pace, and set in glowing peach. Heat runs out along them on every beat, and the voice lights one family
of needles at a time. Every eight bars a new grain starts a new crystal: needles, then flat plates, then shells laid
down one a beat. The second drop has two crystals growing until they collide, the third has four. In the breakdown
it melts back to the grain it came from.
"""
import numpy as np

from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All This Love - Tonite Only Remix", "artist": "The Similou", "bpm": 128.0, "seconds": 436}
SWATCHES = {"rose": "#ff2f62", "peach": "#ff7a3c", "ember": "#e0341c", "pearl": "#fff1e6"}
KNOBS = {"brim": Knob(0.7, 0.0, 1.0), "heat": Knob(1.0, 0.3, 1.4)}
SEEDS = (5, 0, 4, 1)  # the four corners on the floor, in the order they are used
NEEDLES = 150


def add(rgb, tone, much):
    """Add a colour, touching only the lights that get any."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.asarray(tone, np.float32) * much[lit, None].astype(np.float32)


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = cube.xyz.astype(np.float32)
    crystals = {}
    for corner in SEEDS:
        off = xyz - np.asarray(cube.corner_xyz[corner], np.float32)
        r = np.linalg.norm(off, axis=1)
        way = rng.standard_normal((NEEDLES, 3))
        way = np.abs(way) * -np.sign(cube.corner_xyz[corner])  # all of them into the cube
        way = (way / np.linalg.norm(way, axis=1, keepdims=True)).astype(np.float32)
        near = (off / np.maximum(r, 1e-3)[:, None]) @ way.T
        which = near.argmax(axis=1)
        miss = np.sqrt(np.maximum(0, 1 - near.max(axis=1) ** 2)) * r  # metres from the middle of the needle
        pace = (0.55 + 0.75 * rng.random(NEEDLES))[which]
        # Plates: a stack of sheets leaning away from the seed, cut off at different lengths
        lean = way[0] * 0.4 + np.array([0.9, 0.35, -0.55], np.float32) * -np.sign(cube.corner_xyz[corner])
        lean = lean / np.linalg.norm(lean)
        deep = off @ lean
        sheet = np.floor(deep / 0.46).astype(int)
        crystals[corner] = {
            "r": r, "needle": np.clip((0.135 - miss) / 0.025, 0, 1).astype(np.float32), "pace": pace.astype(np.float32),
            "family": which % 4, "plate": (deep / 0.46 % 1 < 0.42).astype(np.float32), "sheet": sheet % 4,
            "sheet_pace": (0.6 + 0.4 * (sheet * 0.618 % 1)).astype(np.float32)}
    outer = (xyz[:, 1] > 1.25) & (xyz[:, 1] < 1.305)
    roof = np.flatnonzero(xyz[:, 1] > 0.98)
    return {"hero": Hero("voice", 260, 1000), "score": Score(), "at": at, "y": xyz[:, 1], "crystals": crystals,
            "brim": outer.astype(np.float32), "roof": roof, "gap": [np.linalg.norm(xyz - c, axis=1) for c in cube.corner_xyz],
            "post": {q: at.post & (at.near == q) | at.post & (at.near == (q | 2)) for q in SEEDS},
            "front": 0.0, "form": None, "key": None, "family": 0, "glow": np.zeros(4), "ripples": [], "side": 0,
            "pinch": [], "heat": 9.0, "grown": 0.0, "shake": 0.0}


def grow(st, seeds, kind):
    """One crystal from one or more seeds. Each light belongs to the nearest."""
    all_ = [st["crystals"][q] for q in seeds]
    r = np.stack([v["r"] for v in all_])
    own, i = r.argmin(axis=0), np.arange(r.shape[1])
    pick = lambda name: np.stack([v[name] for v in all_])[own, i]
    near = r[own, i]
    if kind == "needles":
        core, pace, family = pick("needle"), pick("pace"), pick("family")
    elif kind == "plates":
        core, pace, family = pick("plate"), pick("sheet_pace"), pick("sheet")
    else:
        ring = np.floor(near / 0.52).astype(int)
        core, pace, family = (near / 0.52 % 1 < 0.5).astype(np.float32), np.ones_like(near), ring % 4
    return {"kind": kind, "r": near, "core": core, "pace": pace, "family": family}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, at = s.ear, st["y"], st["at"]
    beats = f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["ripples"], st["pinch"], st["front"], st["key"] = [], [], 0.0, None

    # --- which crystal, and how far it has got ---
    solid = s.drops > 0 and (s.since < 20 or s.storm > 0.4)
    many = (1, 2, 4)[min(2, max(0, s.drops - 1))]
    if solid:
        kind = ("needles", "plates", "shells")[s.scene % 3]
        first = (s.drops - 1 + s.scene) % 4
        key = (s.drops, s.scene)
        if key != st["key"]:
            st["key"], st["front"], st["grown"] = key, 0.0, 0.0
            st["form"] = grow(st, [SEEDS[(first + j) % 4] for j in range(many)], kind)
    form = st["form"]
    st["grown"] += beats
    if solid and form["kind"] == "shells":  # a shell a beat, then it starts over
        st["front"] = 0.52 * (1 + min(8.0, st["grown"] % 16 / 1.0) // 1)
    elif solid:
        st["front"] = min(9.0, st["front"] + beats * 3.6)
    else:
        st["front"] = max(0.0, min(st["front"], 5.0) - beats * 0.40)
    set_ = np.zeros_like(y)
    if form is not None and st["front"] > 0.02:
        behind = st["front"] * form["pace"] - form["r"]
        set_ = np.clip(behind / 0.06, 0, 1)

    # --- the liquid ---
    lift = ear.lift * (1 - s.drive)
    st["shake"] += beats * 5.3
    clear = 1 - set_
    if solid:
        clear = clear * np.exp(-st["grown"] / 3)  # what hasn't set drains out of sight
    add(rgb, c["rose"], clear * alive * (0.075 + 0.02 * np.sin(1.9 * y + 0.4 * f.t)))
    still = alive * k["brim"] * (0.0 if solid else 1.0)
    if still:
        tremble = np.clip(1 - at.arm / (0.10 + 0.5 * lift + 0.15 * ear.thump * s.drive), 0, 1)
        wobble = 0.5 + 0.5 * np.sin(st["shake"] + 34 * at.grain)
        add(rgb, c["rose"] * 0.75 + c["pearl"] * 0.25, st["brim"] * clear * still * 0.9)
        add(rgb, c["pearl"], tremble * wobble * (at.corner & (y > 0)) * clear * still * (0.25 + 0.75 * max(lift, ear.thump * s.drive)))
        # The kick only shows as a glow under the glass
        add(rgb, c["ember"], (at.corner & (y < 0)) * clear * still * ear.thump * s.drive * 0.7)
        if ear.beat and ear.beats % 4 == 0:
            st["side"] = (st["side"] + 1) % 4
            st["pinch"] = st["pinch"][-2:] + [[0.0, SEEDS[st["side"]] | 2]]
    for pinch in st["pinch"]:
        pinch[0] += beats
        age = pinch[0]
        if age < 5 and still:
            sink = 0.25 + 2.3 * (1 - np.exp(-age / 1.8))
            gap = st["gap"][pinch[1]]
            specks = (gap < sink) * (gap > sink - 0.8) * (at.grain > 0.55 + 0.09 * age)
            add(rgb, c["pearl"], specks * clear * still * (1 - age / 5) * 1.1)

    # --- the crystal ---
    white = 0.0
    if form is not None and st["front"] > 0.02:
        if solid and ear.beat:
            st["heat"] = 0.0
        st["heat"] += beats
        warm = np.clip(1 - np.abs(form["r"] - 4.2 * st["heat"]) / 0.55, 0, 1) if solid else 0.0
        tip = np.clip(1 - behind / 0.40, 0, 1) * set_ * (1.0 if solid and st["front"] < 8.9 else 0.45 * (not solid))
        body = form["core"] * set_ * alive * k["heat"]
        tone = 0.60 + 0.16 * (form["family"] % 2)
        add(rgb, c["peach"], body * (tone + 0.45 * warm))
        add(rgb, c["ember"], (1 - form["core"]) * set_ * alive * 0.10)
        white = np.maximum(form["core"], 0.5 * (st["front"] < 4)) * tip * alive
    rgb *= (1 - 0.30 * h.shine) * (s.light if not s.since < 2 else 1.0)
    if form is not None and st["front"] > 0.02:
        add(rgb, c["pearl"], white * (1.0 if solid else s.light))

    # --- the voice: ripples round the brim, or one family of needles lit through ---
    st["glow"] *= np.exp(-beats / 0.45)
    if h.note:
        st["family"] = (st["family"] + 1) % 4
        st["glow"][st["family"]] = 1.0
        st["ripples"] = st["ripples"][-4:] + [[0.0, (0.125 + 0.25 * st["family"] + 0.5 * h.pitch) % 1]]
    st["glow"][st["family"]] = max(st["glow"][st["family"]], 0.75 * h.shine)
    if form is not None and st["front"] > 0.02:
        add(rgb, c["pearl"], form["core"] * set_ * st["glow"][form["family"]] * alive * s.hero_light * 0.9)
    for wave in st["ripples"]:
        wave[0] += beats
        if wave[0] < 2.6 and not solid:
            roof = st["roof"]
            gap = np.abs((at.around[roof] - wave[1] + 0.5) % 1 - 0.5)
            block = np.clip((0.035 - np.abs(gap - 0.2 * wave[0])) / 0.006, 0, 1) * (1 - wave[0] / 2.6)
            rgb[roof] += c["pearl"] * (block * alive * s.hero_light * 1.1)[:, None].astype(np.float32)

    # --- the grain: it falls through the dark, and it lands on the beat ---
    if s.togo < 4 and not solid:
        there = 1.3 - 2.6 * ((4 - s.togo) / 4) ** 2
        for j in range((1, 2, 4)[min(2, s.drops)]):
            post = st["post"][SEEDS[(s.drops + j) % 4]]
            add(rgb, c["pearl"], post * np.clip((0.09 - np.abs(y - there)) / 0.03, 0, 1))
            add(rgb, c["rose"], post * (y > there) * np.clip(1 - (y - there) / 0.5, 0, 1) ** 2 * 0.5)
