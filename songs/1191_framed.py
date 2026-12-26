"""The bands that put the wrong man there. Each half of a face is a lane of a DNA gel, folded round the frame: from the
middle of the floor, out to a post, up it, and in along the top. Short ice-blue bars crawl down the lanes at their own
speeds, sorted by weight. Front left is the scene, front right is him, and rung by rung they slide into a mirror match.
Now and then a gloved shadow wipes across the front and swaps the tubes. Kicks are jolts of current, snares switch on
the lamp under one lane, the growl of the bass picks out a band and swells it.
The drop runs the current backwards: the bars race up again and the lane that nobody was reading turns crimson.
The second drop is the negative: a crimson gel with the bands cut out of it in black."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Framed", "artist": "Klinical, Waeys", "bpm": 172.0, "seconds": 279}
SWATCHES = {"ice": "#58b4ff", "gel": "#1226ff", "lamp": "#5a1cff", "crimson": "#ff0820", "bone": "#fff4ec"}
BANDS, BINS = 7, 260


def setup(cube):
    at = Place(cube)
    x, y, z = np.abs(at.x), at.y, np.abs(at.z)
    in_ = np.where((x > 0.74) & (z > 0.74), 0.0, np.where(x < z, 1 - x, 1 - z))
    post = (x > 0.74) & (z > 0.74)
    way = np.where(post, 0.25 + 0.5 * at.up, np.where(y > 0, 0.75 + 0.25 * in_, 0.25 - 0.25 * in_))
    rng = cube.rng
    off = rng.uniform(0.05, 0.13, (4, BANDS)) * rng.choice([-1, 1], (4, BANDS))
    off[0] = 0.0
    return {
        "hero": Hero("bass", 70, 420), "score": Score(), "at": at,
        "lane": (at.x > 0).astype(int) + 2 * (at.z < 0), "bin": np.clip(way * BINS, 0, BINS - 1).astype(int),
        "u": (np.arange(BINS) + 0.5) / BINS, "off": off, "phase": np.arange(BANDS) / BANDS,
        "weight": np.array([0.3, 1.0, 0.55, 0.8, 0.2, 0.65, 0.45]), "x": at.x.astype(np.float32), "front": np.where(at.z > 0, 1.0, 0.62).astype(np.float32),
        "hot": np.zeros(BANDS), "pick": 0, "lamp": np.zeros(4), "side": 0, "snapped": 9.0, "glove": 9.0, "swapped": False,
        "jolt": 0.0, "red": np.zeros(4), "neg": 0.0, "match": 0.0, "last": -1,
    }


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st.update(glove=9.0, neg=0.0, jolt=0.0, match=0.0, last=-1)
        st["hot"][:], st["lamp"][:], st["red"][:] = 0.0, 0.0, 0.0
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    raced = s.drops > 0 and drive > 0.3 or s.storm > 0.7
    ease = lambda now, to, slow: float(now + (to - now) * (1 - math.exp(-beats / slow)))
    hush = float(np.clip((s.togo - 0.5) / 12, 0, 1)) if s.togo < 90 else 1.0  # the last bars: the bars thin to threads
    scene = s.scene % 4 if s.drops else 0

    # --- the sounds ---
    if ear.beat or ear.kick:
        st["jolt"] = 1.0
    st["jolt"] *= math.exp(-beats / 0.35)
    st["snapped"] += beats
    if ear.snap and st["snapped"] > 0.9:
        st["snapped"], st["side"] = 0.0, st["side"] ^ 1
        st["lamp"][st["side"]] = 1.0
    st["lamp"] *= math.exp(-beats / (0.28 if raced else 0.42))
    if h.note:
        st["pick"] = (st["pick"] + 1 + int(h.pitch * 3)) % BANDS
        st["hot"][st["pick"]] = 1.0
    st["hot"] *= math.exp(-beats / 0.7)

    # --- the gel runs ---
    pull = (0.035 + 0.11 * st["weight"]) * (0.35 + 0.65 * drive)
    if raced:
        pull = np.full(BANDS, -0.15 - 0.02 * min(s.drops, 2))
    st["phase"] = (st["phase"] - way * beats * pull * (0.5 + 2.2 * st["jolt"] * drive)) % 1.0
    if raced:  # sorted at last: the bars close up into an even ladder
        slot = st["phase"] - np.arange(BANDS) / BANDS
        mean = np.angle(np.exp(2j * np.pi * slot).sum()) / (2 * np.pi)
        st["phase"] = (st["phase"] - ((slot - mean + 0.5) % 1.0 - 0.5) * (1 - math.exp(-beats / 0.5))) % 1.0
    block = s.ear.beats // 16
    if block != st["last"]:
        if st["last"] >= 0 and drive > 0.5 and s.since > 24 and hush == 1.0:
            st["glove"], st["swapped"] = 0.0, False
        st["last"] = block
    st["glove"] += beats / 2.5
    if st["glove"] > 0.5 and not st["swapped"] and st["glove"] < 2:
        st["off"][[0, 1]] = st["off"][[1, 0]]
        st["swapped"] = True
    want = 1.0 if raced and scene % 2 == 0 or s.togo < 16 else (s.ear.beats % 48) / 40
    st["match"] = ease(st["match"], want, 1.0)
    stuck = np.clip(st["match"] * (BANDS + 1) - np.arange(BANDS), 0, 1)
    pos = st["phase"] + st["off"] * (1 - stuck)
    if raced and scene == 3:  # the two lanes run against each other
        pos[[1, 2]] = 1 - pos[[1, 2]]

    # --- the bars, drawn on a strip for each lane ---
    wide = (0.012 + 0.013 * st["weight"]) * (0.75 + 0.55 * ear.rumble + 0.35 * st["jolt"] * drive) + 0.014 * st["hot"]
    wide = wide * (1.0 + 0.15 * raced) * (0.3 + 0.7 * hush)
    gap = np.abs((st["u"][None, None] - pos[:, :, None] + 0.5) % 1.0 - 0.5)
    bars = np.clip((wide[None, :, None] * np.array([1, 1, 0.7, 0.7])[:, None, None] - gap) * BINS + 0.5, 0, 1)
    if drive < 0.4:
        bars = bars * (0.55 + 0.45 * (st["weight"] > 0.4))[None, :, None]
    power = 0.62 + 0.25 * st["jolt"] * drive
    cold = (bars * (power + 0.6 * st["hot"])[None, :, None]).max(axis=1)
    white = (bars * st["hot"][None, :, None]).max(axis=1)
    solid = bars.max(axis=1)

    # which lanes confess: first the one on the right, then both, then the far side too
    guilty = np.zeros(4)
    if raced:
        guilty[:] = ((0, 1, 1, 0), (1, 0, 0, 1), (1, 1, 0, 0), (0, 1, 1, 0))[scene]
        if s.drops >= 2:
            guilty[:] = ((1, 1, 0, 0), (0, 1, 1, 0), (1, 1, 0, 0), (1, 0, 0, 1))[scene]
    st["red"] = st["red"] + (guilty - st["red"]) * (1 - math.exp(-beats / (0.12 if s.since < 4 else 0.5)))
    st["neg"] = ease(st["neg"], 1.0 if raced and (s.drops >= 2 and scene in (0, 2) or s.drops == 1 and scene == 2) else 0.0, 0.15)
    red, neg = st["red"][:, None], st["neg"]
    strip = cold[:, :, None] * (c["ice"] * (1 - red)[..., None] + c["crimson"] * 1.25 * red[..., None])
    strip = strip + (c["bone"] * 0.55) * white[:, :, None]
    # the negative: only a guilty lane, lit between its bands
    cut = (1 - np.clip(solid * 1.2, 0, 1)) * red * neg
    strip = strip * (1 - (red * neg)[..., None]) + c["crimson"] * (cut * (0.42 + 0.35 * st["jolt"] + 0.2 * ear.rumble))[..., None]
    # the lamp under the glass, and the current rising from the floor with the bass
    level = np.clip((0.05 + 0.24 * ear.rumble * drive - st["u"]) * 30, 0, 1)
    strip = strip + c["gel"] * (level * (0.20 + 0.25 * ear.rumble) * (1 - solid) * hush * (0.0 if raced else 1.0))[..., None]
    under = st["lamp"][:, None] * (1 - solid) * 0.75 * drive * hush * (1 - red * neg)
    glass = c["gel"] if raced else c["lamp"]
    strip = strip + under[..., None] * (glass * (1 - red)[..., None] + c["crimson"] * 0.6 * red[..., None])
    if drive < 0.5:  # a breakdown: the glass itself glows with the voice of the track
        glow = np.exp(-np.square((gap.min(axis=1)) / 0.045)) * (0.18 + 0.25 * h.level) * (1 - drive) * hush
        strip = strip + c["gel"] * glow[..., None]
    out = strip.astype(np.float32)[st["lane"], st["bin"]] * st["front"][:, None]

    if st["glove"] < 1:  # the gloved shadow, with a lit cuff on each side
        mid = -1.6 + 3.2 * st["glove"]
        off = np.abs(at.x - mid)
        out *= np.where((off < 0.42) & (at.z > -0.7), 0.0, 1.0)[:, None]
        out += c["bone"] * (np.clip(1 - np.abs(off - 0.46) / 0.05, 0, 1) * (at.z > 0.7) * 0.9)[:, None]
    if s.since < 1.5:  # the current turns: a crimson bar thrown up both front lanes
        head = s.since / 1.5
        way_ = (st["bin"] + 0.5) / BINS
        out += c["bone"] * (np.clip((0.07 - np.abs(way_ - head)) * 40, 0, 1) * (at.z > 0))[:, None]
    rgb += out * (alive * s.light)
