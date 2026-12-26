"""A flag after a month of gales. Grey and mustard strips stream from one front post, hard-edged at the
pole and frayed to loose dots at the far end. The growling bass is the wind: it heaves the cloth. Every kick
cracks a whip-wave from the pole to the tip, and every snare rips strips off, which fly away down the rails.
Before a drop the strips go one by one until a single rag is left on the pole. The drop tears it off: it
tumbles round the frame while a new flag snaps open from the far post. At the second drop two flags fly at
each other from both front posts with their strips laced together, and at the third the gale comes from
underneath and the cloth streams straight up. In a breakdown the wind dies and the rags hang and drift.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Haggard", "artist": "The Upbeats", "bpm": 174, "seconds": 216}
SWATCHES = {"grey": "#6f87a8", "mustard": "#e08600", "bone": "#fff0cc", "rust": "#7a2a00"}
N = 5                                            # strips in the flag
ORDER = np.array([2, 3, 1, 4, 0])                # the middle strip holds on longest
RIPS = ((4, 0), (3, 1), (2, 4), (0, 2), (1, 3))  # which go on each snare
FLAGS = {0: ((0,),), 1: ((1,), (0,)), 2: ((0, 1), (2,)), 3: ((2,), (0, 1))}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    rng = cube.rng
    deep = (1 - z) / 2
    hangs = [((1 + x) / 2 + deep, y), ((1 - x) / 2 + deep, y), ((1 + y) / 2 + 0.35 * deep, x)]
    cell = (np.floor((y + 1.1) * 9) + 23 * np.floor((x + 1.1) * 9) + 57 * np.floor((z + 1.1) * 9)).astype(int) % 997
    lanes = [((np.floor((v + 1.1) * 9) + 20 * (z > 0) + 7 * np.floor(z * 3)).astype(int)) % 64 for _, v in hangs]
    # the way round for the torn rag: front left, left, back, right, front right
    side = np.abs(x) > np.abs(z)
    way = np.where(side, np.where(x < 0, deep, 3 - deep), np.where(z < 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2))
    return {"hero": Hero("bass"), "score": Score(), "at": at, "hangs": hangs, "lanes": lanes, "way": way,
            "ragged": rng.random(997)[cell].astype(np.float32), "dots": rng.random((64, 256)).astype(np.float32),
            "rail": np.abs(y) > 0.86, "gain": np.where(z > 0.8, 1.0, 0.62).astype(np.float32),
            "off": np.zeros(N), "len": np.zeros(N), "torn": np.zeros(N, bool), "wind": 0.0, "blow": 0.0,
            "cracks": [], "rip": 0, "mode": None, "lap": 99.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    off, length, torn = st["off"], st["len"], st["torn"]
    if f.discontinuity:
        off[:] = length[:] = 0
        torn[:] = False
        st["cracks"], st["lap"] = [], 99.0
    drive = s.drive
    mode = FLAGS[min(3, s.drops)]
    mode = mode[int(s.scene) % len(mode)]
    if mode != st["mode"] or s.drop:             # a new flag snaps open from its own pole
        st["mode"] = mode
        off[:] = 0
        length[:] = 0.9 if s.drop else 0
        torn[:] = False
    st["wind"] += beats * (0.12 + 0.55 * drive + 0.5 * h.level)
    st["blow"] += beats * (0.3 + 1.9 * drive)
    full = 0.6 + 0.7 * drive + 0.3 * s.storm

    # --- strips left on the pole: few at first, fewer and fewer before a drop
    strips = N if s.drops else min(N, 3 + s.opened // 16)
    if s.togo < 16:
        strips = min(strips, 1 + int(s.togo / 4))
    if drive < 0.4:
        strips = min(strips, 4)
    allowed = np.zeros(N, bool)
    allowed[ORDER[:strips]] = True
    torn |= ~allowed & (length > 0)
    if s.ear.snap and drive > 0.4:
        st["rip"] += 1
        torn[list(RIPS[st["rip"] % len(RIPS)])] = True
    off[torn] += beats * 2.3
    gone = off > 2.4
    off[gone], length[gone] = 0, 0
    torn &= ~gone
    grow = allowed & ~torn
    length[grow] += (full - length[grow]) * (1 - np.exp(-beats * 1.6))
    if s.ear.kick or s.ear.beat and drive > 0.6:
        if not st["cracks"] or st["cracks"][-1] > 0.4:
            st["cracks"].append(0.0)
    st["cracks"] = [p + beats * 2.0 for p in st["cracks"] if p < 2.4]

    power = (0.58 + 0.12 * drive) * (1 - s.storm) + 0.85 * s.storm
    heave = 0.07 + 0.2 * drive + 0.32 * h.level
    for j, k in enumerate(mode):
        d, v = st["hangs"][k]
        ph = st["wind"] + 0.37 * j
        lift = heave * np.minimum(1, 0.2 + d) * (0.7 * np.sin(TAU * (0.65 * d - ph)) + 0.35 * np.sin(TAU * (1.4 * d - 1.7 * ph)))
        crack = np.zeros(g.n, np.float32)
        for p in st["cracks"]:
            crack = np.maximum(crack, np.clip(1.6 - np.abs(d - p) / 0.13, 0, 1) * max(0, 1 - p / 2.6))
        place = (v + lift + 0.3 * crack + 1.1) / 2.2 * N
        strip = np.floor(place)
        part = place - strip
        cloth = (strip >= 0) & (strip < N) & (part > 0.2)
        strip = np.clip(strip, 0, N - 1).astype(int)
        if len(mode) > 1:
            cloth &= strip % 2 == j
        along = d - off[strip]
        reach = length[strip] - 0.75 * st["ragged"] * np.clip(length[strip], 0, 1)
        lit = cloth & (along >= 0) & (along < reach)
        loose = st["dots"][st["lanes"][k], np.floor((d - st["blow"]) * 14).astype(int) % 256] > 0.87
        loose &= (d > length[strip] * 0.8) & (d < length.max() + 0.9)
        rip = torn[strip]
        glow = lit * np.where(rip, 1.0, power * (0.55 + 0.45 * h.level) + 0.6 * crack)
        yellow = strip % 2 == 0
        tint = np.where(yellow[:, None], c["mustard"], c["grey"])
        hot = np.clip(0.55 * crack + 0.5 * rip, 0, 0.8)[:, None]
        tint = tint * (1 - hot) + c["bone"] * hot
        rgb += tint * ((glow + loose * (0.35 + 0.4 * drive)) * st["gain"])[:, None]
        # torn strips bowl away along the rails, whichever strip they were
        for b in np.flatnonzero(torn):
            if len(mode) > 1 and b % 2 != j:
                continue
            low = b < N // 2
            edge = st["rail"] if k < 2 else np.abs(g.x) > 0.86
            on = edge & ((v < 0) if low else (v > 0)) & (np.abs(d - off[b] - 0.25) < 0.3)
            rgb[on] = c["bone"] * 0.95 if b % 2 else c["mustard"]
        # the pole takes the strain
        pole = d < 0.09
        rgb[pole] += c["rust"] * (0.35 + 0.65 * s.ear.thump * drive)

    # --- the last rag goes round the frame and snags, and again every sixteen beats of a storm
    if s.drop:
        st["lap"] = 0.0
    st["lap"] += beats
    if st["lap"] > 16 and s.storm > 0.7 and s.ear.beat:
        st["lap"] = 0.0
    if st["lap"] < 5:
        there = min(3.0, st["lap"] * 1.1)
        gap = np.abs(st["way"] - there)
        gap = np.minimum(gap, 4 - gap)
        tall = 0.75 * np.cos(st["lap"] * 2.6)
        rag = (gap + 0.25 * st["ragged"] < 0.5) & (np.abs(g.y - tall) < 0.6)
        rgb[rag] = c["bone"] * min(1.0, 5 - st["lap"])
    rgb *= min(1.0, 4 * f.energy) * max(s.light, 0.7 * s.hero_light)
