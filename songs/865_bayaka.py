"""Voices calling across a clearing at night. Each yelp pops as one short solid block of leaf green low on
a post, and the next one answers it higher up on another post, until the calls interlock and the gaps
vanish. The breakdown is the canopy: moonlit gaps in the leaves drift along the top while calls echo from
tree to tree, each echo higher and fainter. At the drop the voices become dancers: a circle of eight
earth-red stampers round the floor, who leap round one place and land together on every kick, throwing
dust up the posts. Later circles leap higher, open into two rings, or lean right over like a tilted drum.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Bayaka", "artist": "Berg", "bpm": 138, "seconds": 420}
SWATCHES = {"leaf": "#74ff1f", "pale": "#e6ffb0", "clay": "#ff3a0c", "ochre": "#ff9a2e", "moon": "#1f9c8c"}
KNOBS = {"voices": Knob(1.0, 0, 1.5), "leap": Knob(1.0, 0.2, 1.6)}
PADS = {"yelp": Pad("fire", "leaf"), "stamp": Pad("fire", "clay")}
CALLS = (0, 2, 1, 3, 0, 1, 3, 2)  # which tree calls: the far side answers first, then the neighbours


def setup(cube):
    g = Place(cube)
    y = cube.xyz[:, 1].astype(np.float32)
    high = (y > 0.9) & ~g.post
    return {"voice": Hero("voice", 300, 1300), "score": Score(), "at": g, "y": y,
            "tree": np.where(np.abs(cube.xyz[:, [0, 2]]).min(axis=1) > 0.9, g.quarter, -1),
            "high": high, "calls": [], "echoes": [], "n": 0, "last": 9.0, "step": 0, "gone": 9.0, "drift": 0.0,
            "dust": 9.0, "fill": 0.0, "bend": g.around * TAU}


def ring(st, middle, at, count, width, thick, lean=0.0, turn=0.0):
    """Hard blocks standing in a circle at one height. Only what the frame cuts can be seen."""
    y = st["y"] - middle
    if lean:
        y = y - lean * np.cos(st["bend"] - turn)
    part = np.abs((st["at"].around * count - at) % 1.0 - 0.5) * 2
    return (np.abs(y) < thick) & (part > 1 - width)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    voice, g, y = st["voice"], st["at"], st["y"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["calls"], st["echoes"] = [], []
    storm = s.storm if s.drops else 0.0
    stamp = f.pad["stamp"].pressed
    st["last"] += beats
    st["gone"] += beats
    st["dust"] += beats
    st["drift"] += beats * 0.06
    if ear.beat or stamp:
        st["step"] += -1 if f.reverse else 1
        st["gone"] = 0.0
    if ear.kick or stamp:
        st["dust"] = 0.0

    # --- the canopy: gaps in the leaves, only when the stamping stops
    calm = np.clip(1.2 - 1.6 * s.drive, 0, 1) * (1 - storm)
    if calm > 0.02:
        a, d = g.around, st["drift"]
        leaves = np.sin(TAU * (5 * a + d)) + np.sin(TAU * (8 * a - 1.7 * d) + 3 * g.lane)
        rgb += c["moon"] * (st["high"] * np.clip((leaves - 0.35) * 4, 0, 1) * 0.9 * calm)[:, None]

    # --- a small fire on the ground that keeps the time before the dancers come
    if storm < 0.98 and s.drive > 0.3:
        wide = 0.16 + 0.07 * min(6, s.opened // 16)
        one = ring(st, -1.15, 0.5, 4, wide + 0.10 * ear.thump, 0.21)
        rgb += c["ochre"] * (one * (0.22 + 0.78 * ear.thump) * (1 - storm))[:, None]

    # --- the circle of stampers
    if storm > 0.02:
        kind = (s.drops - 1 + s.scene) % 4
        b = min(1.0, st["gone"])
        hop = b * b * (3 - 2 * b)
        air = 4 * b * (1 - b) * k["leap"]
        at = st["step"] + hop - 1  # one place round on each beat
        glow = 0.55 + 0.45 * np.exp(-st["gone"] / 0.35)
        width = 0.62 - 0.24 * min(1.0, air)
        tall = 0.20
        if kind == 0:
            red = ring(st, -1.05 + 0.75 * air, at * 0.5, 8, width, 0.34)
            under = ring(st, -1.13, at * 0.5, 8, width, tall) & ~red  # their glow on the ground
            rgb += c["clay"] * ((red + under * (0.35 + 0.3 * glow)) * storm)[:, None]
        elif kind == 1:  # they leap to shoulder height, all but every other one
            low = ring(st, -1.13, at * 0.5, 4, width, tall)
            up = ring(st, -1.13 + 1.55 * air, at * 0.5 + 0.5, 4, width, tall + 0.14)
            rgb += c["clay"] * (low * glow * storm)[:, None]
            rgb += c["ochre"] * (up * storm * 0.95)[:, None]
        elif kind == 2:  # a second ring in the branches goes the other way
            low = ring(st, -1.13 + 0.4 * air, at * 0.5, 8, width, tall)
            top = ring(st, 1.13 - 0.4 * air, -at * 0.5, 8, width * 0.7, tall)
            rgb += c["clay"] * (low * glow * storm)[:, None]
            rgb += c["ochre"] * (top * (0.2 + 0.7 * ear.crack) * storm)[:, None]
        else:  # the whole circle leans over and the lean goes round
            red = ring(st, -0.1, at * 0.5, 8, 0.7, 0.24, 0.95, (st["step"] - 1 + hop) * TAU / 16)
            rgb += c["clay"] * (red * (0.5 + 0.5 * glow) * storm)[:, None]
        # dust: a short band thrown up each post by the landing
        d = st["dust"]
        if d < 1:
            lift = -0.95 + 0.9 * d ** 0.6
            rgb += c["ochre"] * (g.post * (np.abs(y - lift) < 0.08) * (1 - d) * storm)[:, None]
        # the landing of the drop itself: everybody down at once, and the shock climbs the trees
        if s.since < 4:
            edge = -1.3 + 0.75 * s.since
            rgb += c["clay"] * ((y < -0.9) * np.exp(-s.since / 0.7))[:, None]
            rgb += c["pale"] * ((np.abs(y - edge) < 0.09) * np.clip(1.3 - s.since / 4, 0, 1))[:, None]

    rgb *= s.light
    # --- the voices
    push = (voice.note and st["last"] > 0.22) or f.pad["yelp"].pressed
    if push:
        st["last"] = 0.0
        st["n"] += 1
        n = st["n"]
        answer = n % 2
        height = (-0.62 + 0.55 * voice.pitch) if not answer else (0.12 + 0.62 * voice.pitch)
        if storm > 0.5:
            height = 0.25 + 0.6 * voice.pitch
        tree = CALLS[n % 8]
        st["calls"] = st["calls"][-6:] + [[tree, height, 0.0, 1.0, answer]]
        if storm > 0.5:  # interlocked: two trees at once
            st["calls"].insert(-1, [(tree + 2) % 4, height - 0.45, -0.5, 0.85, 1])
        if calm > 0.3:
            for j in (1, 2, 3):
                st["echoes"].append([(tree + j) % 4, min(1.0, height + 0.28 * j), -0.75 * j, 0.75 ** j, 1])
            st["echoes"] = st["echoes"][-12:]
    for one in st["calls"] + st["echoes"]:
        fresh = one is st["calls"][-1] if st["calls"] else False
        one[2] += beats * (0.35 if fresh and voice.on else 1.0)
        if one[2] < 0 or one[2] > 2:
            continue
        age = one[2]
        half = 0.36 * min(1.0, 0.45 + age * 6) * np.clip(1.25 - age * 0.62, 0, 1) * f.size  # pops open, then closes to a point
        block = (st["tree"] == one[0]) & (np.abs(y - one[1]) < half)
        power = np.exp(-max(0, age - 0.12) / 1.0) * one[3] * k["voices"] * s.hero_light
        rgb[block] *= 0.1
        tone = c["pale"] + (c["leaf"] - c["pale"]) * min(1.0, age * 5)
        rgb[block] += tone * power
    st["calls"] = [one for one in st["calls"] if one[2] < 2]
    st["echoes"] = [one for one in st["echoes"] if one[2] < 2]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("stamp", c["clay"], 0.2 + 0.8 * ear.thump)
