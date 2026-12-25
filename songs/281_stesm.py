"""A stem cell sits in one corner of the frame: a pale nucleus inside a round amber membrane.
It grows crooked limbs along the truss, thin threads that lurch from one side of the beam to the
other at every knuckle, and each limb ends in a fat round bud, the only pale thing in the dark.

Four ideas. GROWTH: every bass note makes a limb lurch forward and its bud swell; kicks push a lump
of food from the cell out to the bud. A full-grown bud bursts and the limb starts again on another
way. MIGRATION: every eight bars a bud's corner becomes the home of the cell. Some scenes are a single
long limb, some light only every other knuckle, swapping on the snare. DIVISION: at the first drop the
membrane tears off as one round shell crossing the frame, and two cells at opposite corners throw out
limbs behind it. DIFFERENTIATION: at the second drop there are four cells, and stem cells have become
something: nerve, blood, bile and yolk, clenching and reaching in turn. In a breakdown the limbs wither
and the buds let go, hollow rings adrift on the frame, one lighting for each clear tone.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Stesm", "artist": "Circumference", "bpm": 172.0, "seconds": 217}
SWATCHES = {"yolk": "#ffa010", "flesh": "#ff1f58", "bud": "#c8fff0", "nerve": "#4338ff",
            "blood": "#ff1808", "bile": "#9dff10"}
KNOBS = {"growth": Knob(1.0, 0.3, 2.0), "buds": Knob(1.0, 0.6, 1.5)}
PADS = {"divide": Pad("fire", "yolk"), "burst": Pad("fire", "bud")}
KINDS = ("nerve", "blood", "bile", "yolk")
FOUR = (0, 3, 5, 6)  # corners that never share an edge
KNUCKLES = 5  # to an edge


class Way:
    """One crooked way along the frame from a corner: which lights, how far along, and the thread."""

    def __init__(self, cube, home, axis):
        rng, self.stops, bit = cube.rng, [home], axis
        for _ in range(4):
            self.stops.append(self.stops[-1] ^ bit)
            bit = int(rng.choice([b for b in (1, 2, 4) if b != bit]))
        far, mark = np.full(cube.n, 99.0, np.float32), np.zeros(cube.n, bool)
        for k, (a, b) in enumerate(zip(self.stops, self.stops[1:])):
            idx, d = cube.route(a, b)
            here, there = cube.corner_xyz[a], cube.corner_xyz[b]
            off = cube.xyz[idx] - here - (there - here) * d[:, None]
            u, v = np.delete(off, int(np.argmax(np.abs(there - here))), axis=1).T
            side = (u > 0) * 2 + (v > 0)
            turns = np.cumsum(rng.integers(1, 4, KNUCKLES + 1)) % 4
            new = far[idx] > 90
            far[idx[new]] = k + d[new]
            mark[idx[new]] = (side == turns[np.minimum((d * KNUCKLES).astype(int), KNUCKLES)])[new]
        self.idx = np.argsort(far, kind="stable")[:np.count_nonzero(far < 90)]  # nearest first
        self.d, self.thread = far[self.idx], mark[self.idx].astype(np.float32)
        self.odd = (self.d * KNUCKLES).astype(int) % 2
        self.xyz = cube.xyz[self.idx].astype(np.float32)
        self.corner = np.asarray(cube.corner_xyz)

    def tip(self, far):
        k = min(int(far), 3)
        a, b = self.corner[self.stops[k]], self.corner[self.stops[k + 1]]
        return a + (b - a) * min(far - k, 1.0)


def setup(cube):
    ways = {(h, i): [Way(cube, h, b) for _ in range(2)] for h in range(8) for i, b in enumerate((1, 2, 4))}
    cells = [np.flatnonzero(np.linalg.norm(cube.xyz - q, axis=1) < 0.85) for q in cube.corner_xyz]
    return {"cells": cells, "hero": Hero("bass", 60, 240), "tone": Hero("lead", 300, 1100), "score": Score(), "at": Place(cube),
            "ways": ways, "drift": Walkers(cube, 4), "glow": np.zeros(4), "which": 0,
            "limbs": [], "homes": (), "scene": -1, "home": 1, "drops": 0, "turn": 0, "calm": 0.0,
            "shell": 9.0, "from": 1, "food": [], "swap": 0, "push": 0.0}


def plant(st, homes, many, start=0.15):
    """New limbs, ``many`` from each cell."""
    st["homes"], st["limbs"] = tuple(homes), []
    for c, home in enumerate(homes):
        for i in range(many):
            way = st["ways"][home, (i + c) % 3][st["swap"] % 2]
            st["limbs"].append({"home": home, "cell": c, "arm": (i + c) % 3, "way": way, "far": start,
                                "goal": start + 0.2, "swell": 0.0, "burst": 9.0, "old": None})


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    st["tone"].hear(f.audio, s.ear, f.dt, s.span)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(limbs=[], scene=-1, food=[], shell=9.0, calm=0.0, drops=0)
    alive = min(1.0, 4 * f.energy)

    # --- the life of the cell --------------------------------------------------
    divide = s.drop or f.pad["divide"].pressed
    second = s.drops >= 2 or s.scene >= 2
    storm = s.storm > 0.5
    if divide or s.scene != st["scene"] or not st["limbs"]:
        if not divide and st["limbs"]:  # the bud that got furthest is the new cell
            old = max(st["limbs"], key=lambda m: m["far"])
            st["home"] = old["way"].stops[max(1, min(4, round(old["far"])))]
        st["scene"], st["swap"] = s.scene, st["swap"] + 1
        home = st["home"]
        if divide:
            st["shell"], st["from"] = 0.0, home
        if storm and second:
            plant(st, [q ^ (s.scene % 2) for q in FOUR], 3)
        elif storm or divide:
            plant(st, (home, home ^ 7), 3 if s.scene % 2 == 0 else 2)
        else:
            plant(st, (home,), (1, 3, 1, 2)[s.scene % 4] if s.opened > 32 else 1 + s.opened // 16)
    four = len(st["homes"]) == 4
    limbs = st["limbs"]
    reach = 1.25 if four else 2.3 if len(st["homes"]) == 2 else 3.6 if len(limbs) == 1 else 2.8
    st["push"] = 1.0 if ear.beat else st["push"] * np.exp(-beats / 0.5)
    if ear.beat:
        st["turn"] += 1
        st["food"].append(0.0)
        for m in limbs:
            m["goal"] += 0.05 * f.knob["growth"]
    if ear.snap:
        st["swap"] += 1
    if h.note:
        chosen = [m for m in limbs if m["cell"] == st["turn"] % 4] if four else limbs[st["turn"] % len(limbs)::3]
        for m in chosen:
            m["goal"] += (0.3 if storm else 0.2) * f.knob["growth"]
            m["swell"] = 1.0
    if s.drop:
        for m in limbs:
            m["goal"], m["swell"] = (0.9 if four else 1.7), 1.0
    st["food"] = [p + beats * 0.9 for p in st["food"] if p < 3.6][-3:]
    st["shell"] += beats
    st["calm"] += ((s.calm > 9) - st["calm"]) * (1 - np.exp(-beats / 3))
    calm = st["calm"]

    # --- limbs and buds --------------------------------------------------------
    knuckled = not four and s.scene % 4 in (2, 3)
    for m in limbs:
        way, tint = m["way"], c[KINDS[m["cell"]]] if four else c["flesh"]
        m["far"] += (min(m["goal"], reach) - m["far"]) * (1 - np.exp(-beats / 0.35))
        m["swell"] *= np.exp(-beats / 0.9)
        m["burst"] += beats
        far = m["far"]
        mine = 1.0 if not four or m["cell"] == st["turn"] % 4 else 0.4
        # Only as much of the way as the limb, its bud and a burst can touch
        n = len(way.d) if m["burst"] < 1.5 else int(np.searchsorted(way.d, far + 0.3))
        d = way.d[:n]
        lit = way.thread[:n] * np.clip((far - d) * 25, 0, 1)
        if knuckled:
            lit = lit * np.where(way.odd[:n] == st["swap"] % 2, 1.0, 0.06)
        body = 0.6 + 0.5 * np.clip(1 - (far - d) / 0.7, 0, 1)
        for p in st["food"]:
            body = body + 0.9 * np.clip(1 - np.abs(d - p) / 0.12, 0, 1)
        light = (lit * body * mine * (1 - 0.93 * calm) * alive * s.light)[:, None] * tint
        # The bud: round, hard sided, the brightest thing there is
        gap = way.xyz[:n] - way.tip(far).astype(np.float32)
        gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
        r = (0.27 + 0.2 * m["swell"]) * f.knob["buds"] * f.size * (0.85 if four else 1)
        inside = np.clip((r - gap) * 30, 0, 1)
        light *= 1 - inside[:, None]
        power = (0.55 + 0.45 * m["swell"]) * (0.45 + 0.55 * mine) * (1 - calm) * alive * s.hero_light
        shade = c["bud"] if not four else 0.45 * c["bud"] + 0.55 * tint
        light += (inside * power * (0.6 + 0.4 * (gap > 0.6 * r)))[:, None] * shade
        if m["burst"] < 1.5:  # a burst bud leaves a ring opening both ways
            ring = np.sqrt(np.square(way.xyz[:n] - m["old"]).sum(axis=1)) - 0.2 - 0.5 * m["burst"]
            light += (np.clip(1.5 - np.abs(ring) / 0.06, 0, 1) * (1 - m["burst"] / 1.5) * alive * s.light)[:, None] * c["bud"]
        rgb[way.idx[:n]] += light
        if f.pad["burst"].pressed or m["goal"] > reach + 0.35 and ear.beat:
            m["old"], m["burst"] = way.tip(far).astype(np.float32), 0.0
            pair = st["ways"][m["home"], m["arm"]]
            m["way"] = pair[1] if way is pair[0] else pair[0]
            m["far"], m["goal"] = 0.15, 0.55

    # --- the cells: nucleus and membrane ---------------------------------------
    for i, home in enumerate(st["homes"]):
        near = st["cells"][home]
        d = g.gaps[near, home] * 2.6
        mine = 1.0 if not four or i == st["turn"] % 4 else 0.35
        r = (0.36 if four else 0.5) + 0.1 * st["push"] * mine
        wall = np.clip(1.5 - np.abs(d - r) / 0.055, 0, 1) * (0.55 + 0.45 * st["push"])
        tint = c[KINDS[i]] if four else c["yolk"]
        rgb[near] += (wall * mine * alive * (1 - 0.7 * calm) * s.light)[:, None] * tint
        core = np.clip((0.25 + 0.08 * st["push"] - d) * 30, 0, 1)
        rgb[near] += (core * (0.6 + 0.4 * st["push"]) * mine * alive * s.light)[:, None] * (0.5 * tint + 0.5 * c["bud"])

    # --- division: the torn membrane crosses the frame as one round shell -------
    if st["shell"] < 5:
        d = g.gaps[:, st["from"]] * 2.6 - 0.4 - st["shell"] * 1.0
        rgb += (np.clip(1.5 - np.abs(d) / 0.13, 0, 1) * alive * s.light)[:, None] * c["yolk"]

    # --- breakdown: hollow buds adrift -----------------------------------------
    st["drift"].move(beats * 0.045 * calm)
    if st["tone"].note:
        st["which"] = (st["which"] + 1) % 4
        st["glow"][st["which"]] = 1.0
    st["glow"] *= np.exp(-beats / 2.5)
    if calm > 0.03:
        for k, spot in enumerate(st["drift"].at.astype(np.float32)):
            gap = xyz - spot
            gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
            lamp = st["glow"][k]
            ring = np.clip(1.5 - np.abs(gap - 0.24 - 0.12 * lamp) / 0.07, 0, 1) * (0.75 + 0.25 * lamp)
            ring += (gap < 0.13) * lamp * 0.8
            rgb += (ring * calm * alive * s.hero_light)[:, None] * (c["bud"] if k % 2 else c["flesh"])
    np.clip(rgb, 0, 1, out=rgb)
