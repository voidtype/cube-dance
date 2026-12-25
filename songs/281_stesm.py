"""A stem cell sits in one corner of the frame: a pale nucleus inside a round amber membrane.
It grows crooked limbs along the truss, thin threads that lurch from one side of the beam to the
other at every knuckle, its young end a solid beam, and each limb ends in a fat round bud, the only pale thing in the dark.

Four ideas. GROWTH: every bass note makes a limb lurch forward and its bud swell; kicks push a lump
of food from the cell out to the bud. A full-grown bud bursts and the limb starts again on another
way. MIGRATION: every eight bars a bud's corner becomes the home of the cell. Some scenes are thin
crooked threads, some one fat limb with dark lumps of food sliding down it, some light only every other
knuckle. DIVISION: the first drop is one cell caught splitting, two thick shells pulled apart across the
cube, amber and flesh, pale where they still share a wall; each half shrinks into its own corner.
DIFFERENTIATION: at the second drop four solid cells sit in four corners, nerve, blood, bile and yolk, each
with a pale core and rim. They shrink one by one, then clench in turn. Later two of them send out shells
that touch at the empty corner between them and a pale bud is born there; at the end they clench in pairs.
After that a limb keeps the colour of what it became. In a breakdown the limbs wither and the buds let go,
hollow rings adrift on the frame, one swelling for each clear tone, gold where two overlap.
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
        far, mark, half = np.full(cube.n, 99.0, np.float32), np.zeros(cube.n, bool), np.zeros(cube.n, bool)
        for k, (a, b) in enumerate(zip(self.stops, self.stops[1:])):
            idx, d = cube.route(a, b)
            here, there = cube.corner_xyz[a], cube.corner_xyz[b]
            off = cube.xyz[idx] - here - (there - here) * d[:, None]
            u, v = np.delete(off, int(np.argmax(np.abs(there - here))), axis=1).T
            side = (u > 0) * 2 + (v > 0)
            turns = np.cumsum(rng.integers(1, 4, KNUCKLES + 1)) % 4
            new = far[idx] > 90
            far[idx[new]] = k + d[new]
            turn = turns[np.minimum((d * KNUCKLES).astype(int), KNUCKLES)]
            mark[idx[new]] = (side == turn)[new]
            half[idx[new]] = (side // 2 == turns[0] // 2)[new]
        self.idx = np.argsort(far, kind="stable")[:np.count_nonzero(far < 90)]  # nearest first
        self.d, self.thread = far[self.idx], mark[self.idx].astype(np.float32)
        self.fat = half[self.idx].astype(np.float32)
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
            "limbs": [], "homes": (), "scene": -1, "home": 1, "turn": 0, "calm": 0.0,
            "shell": 9.0, "from": 1, "food": [], "swap": 0, "push": 0.0, "pulse": 0.0, "clench": np.zeros(4), "wave": 9.0, "pair": (0, 1)}


def plant(st, homes, many, start=0.15):
    """New limbs, ``many`` from each cell."""
    st["homes"], st["limbs"] = tuple(homes), []
    for c, home in enumerate(homes):
        for i in range(many):
            way = st["ways"][home, (i + c) % 3][st["swap"] % 2]
            st["limbs"].append({"home": home, "cell": c, "arm": (i + c) % 3, "way": way, "far": start,
                                "goal": start + 0.2, "swell": 0.0, "burst": 9.0, "old": None})


def paint(rgb, where, tint):
    """A solid hides what's behind it, so its sides stay hard."""
    rgb[where] = tint


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    st["tone"].hear(f.audio, s.ear, f.dt, s.span)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(limbs=[], scene=-1, food=[], shell=9.0, wave=9.0, calm=0.0)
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
            st["shell"], st["from"], st["wave"], st["calm"] = 0.0, home, 9.0, 0.0
        if storm and second:
            plant(st, [q ^ (s.scene % 2) for q in FOUR], 2 if s.scene % 3 == 0 else 3)
        elif storm or divide:
            plant(st, (home, home ^ 7), 3 if s.scene % 2 == 0 else 2)
        else:
            plant(st, (home,), (2, 3, 2, 2)[s.scene % 4] if s.opened > 32 else 1 + s.opened // 16)
            if s.opened > 32:  # the cell has moved, but it never starts from nothing again
                for m in st["limbs"]:
                    m.update(far=0.8, goal=1.3)
    four = len(st["homes"]) == 4
    limbs = st["limbs"]
    wide = len(st["homes"]) == 1  # one quiet cell: the young end of each limb is a solid beam
    fat = wide and s.scene % 2 == 0 and s.opened > 32
    reach = 1.25 if four else 2.3 if len(st["homes"]) == 2 else 3.6 if fat else 2.8
    st["push"] = 1.0 if ear.beat else st["push"] * np.exp(-beats / 0.5)
    st["pulse"] *= np.exp(-beats / 0.8)
    st["clench"] *= np.exp(-beats / 1.5)
    if s.drop:
        st["clench"][:] = 1.0
    if ear.beat:
        st["turn"] += 1
        now = st["turn"] % max(1, len(st["homes"]))
        st["clench"][now] = 1.0
        if four and s.scene >= 2:
            st["clench"][(now + 2) % 4] = 1.0
        if st["turn"] % 2 == 0:  # every other beat, so a fast deck never makes it flicker
            st["pulse"] = 1.0
        if storm or st["turn"] % 2 == 0:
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
    st["shell"] += 0 if divide else beats
    st["wave"] += beats
    st["calm"] += ((s.calm > 9) - st["calm"]) * (1 - np.exp(-beats / 3))
    calm = st["calm"]

    # --- limbs and buds --------------------------------------------------------
    knuckled = not four and s.scene % 4 in (2, 3)
    for m in limbs:
        way, tint = m["way"], c[KINDS[m["cell"]]] if four else c["flesh"] if s.drops < 2 or storm else c[KINDS[s.scene % 4]]
        m["far"] += (min(m["goal"], reach) - m["far"]) * (1 - np.exp(-beats / 0.35))
        m["swell"] *= np.exp(-beats / 0.9)
        m["burst"] += beats
        far = m["far"]
        mine = 1.0 if not four or m["cell"] == st["turn"] % 4 else 0.7
        # Only as much of the way as the limb, its bud and a burst can touch
        n = len(way.d) if m["burst"] < 1.5 else int(np.searchsorted(way.d, far + 0.3))
        d = way.d[:n]
        lit = (way.fat if fat else way.thread)[:n] * np.clip((far - d) * 25, 0, 1)
        if knuckled and not fat:
            lit = lit * np.where(way.odd[:n] == st["swap"] % 2, 1.0, 0.06)
        body = 0.6 + 0.5 * np.clip(1 - (far - d) / 0.7, 0, 1)
        if wide:
            solid = (d <= far) & (d > far - (1.0 if s.opened > 16 else 0.6))
            lit, body = np.where(solid, 1.0, lit), np.where(solid, 0.9, body)
        for p in st["food"]:
            if wide:  # a dark lump with hard ends, sliding out to the bud
                body = body * (np.abs(d - p * 1.2) > 0.13)
            else:
                body = body + 0.9 * np.clip(1 - np.abs(d - p) / 0.12, 0, 1)
        light = (lit * body * mine * (1 - 0.93 * calm) * alive * s.light)[:, None] * tint
        # The bud: round, hard sided, the brightest thing there is
        gap = way.xyz[:n] - way.tip(far).astype(np.float32)
        gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
        r = (0.25 + 0.2 * m["swell"] + 0.14 * h.level) * f.knob["buds"] * f.size * (0.85 if four else 1)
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
            m["far"], m["goal"] = (0.5, 1.0) if fat else (0.15, 0.55)

    # --- the cells: nucleus and membrane ---------------------------------------
    for i, home in enumerate(st["homes"]):
        near = st["cells"][home]
        d = g.gaps[near, home] * 2.6
        mine = 1.0 if not four or i == st["turn"] % 4 else 0.35
        r = (0.36 if four else 0.5) + 0.1 * st["pulse"] * mine
        wall = np.clip(1.5 - np.abs(d - r) / 0.055, 0, 1) * (0.55 + 0.45 * st["pulse"])
        tint = c[KINDS[i]] if four else c["yolk"]
        rgb[near] += (wall * mine * alive * (1 - 0.7 * calm) * s.light)[:, None] * tint
        core = np.clip((0.25 + 0.08 * st["pulse"] - d) * 30, 0, 1)
        rgb[near] += (core * (0.6 + 0.4 * st["pulse"]) * mine * alive * s.light)[:, None] * (0.5 * tint + 0.5 * c["bud"])

    # --- clenching: in a chorus a cell fills up solid on its beat and lets go ----
    age, power = st["shell"], alive * (1 - calm) * s.light
    homes = st["homes"]
    if storm and age > (5 if four else 4.5):
        for i in range(len(homes)):  # the others stay plump while they wait
            d = g.gaps[:, homes[i]] * 2.6
            r = 0.55 + 0.65 * st["clench"][i]
            paint(rgb, d < r, (c[KINDS[i]] if four else c["flesh" if i else "yolk"]) * power)
            paint(rgb, np.abs(d - r) < 0.07, c["bud"] * power)
        # Two cells reach for each other. Where the shells touch, a bud is born
        if four and s.scene % 2 == 1 and ear.beat and st["turn"] % 4 == 0:
            i = st["turn"] // 4 % 4
            st["wave"], st["pair"] = 0.0, (i, (i + 1 + st["turn"] // 16 % 2) % 4)
    if four and st["wave"] < 3.2:
        i, j = st["pair"]
        r = 0.5 + 1.05 * st["wave"]
        one, two = (np.abs(g.gaps[:, homes[k]] * 2.6 - r) < 0.2 for k in (i, j))
        paint(rgb, one, c[KINDS[i]] * power)
        paint(rgb, two, c[KINDS[j]] * power)
        paint(rgb, one & two, c["bud"] * power)

    # --- the drops: one cell splitting in two, or four that have become something -
    if age < 5.2 and four:
        for i, home in enumerate(homes):
            gone = np.clip(age - 1 - i, 0, 1) ** 2  # they hold, then shrink one by one
            d = g.gaps[:, home] * 2.6
            r = 1.5 - 0.75 * gone
            paint(rgb, d < r, c[KINDS[i]] * power)
            paint(rgb, (np.abs(d - r + 0.08) < 0.08) | (d < 0.42 * (1 - gone)), c["bud"] * power)
    elif age < 4.5:
        apart = np.clip((age - 1) / 3.5, 0, 1) ** 1.6
        r, thick = 2.0 - 1.5 * apart, 0.45 - 0.37 * apart
        middle = f.cube.corner_xyz[st["from"]] * (0.3 + 0.7 * apart)
        walls = []
        for side in (1, -1):
            gap = xyz - (side * middle).astype(np.float32)
            gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
            walls.append((gap < r) & (gap > r - thick))
        paint(rgb, walls[0], c["yolk"] * power)
        paint(rgb, walls[1], c["flesh"] * power)
        paint(rgb, walls[0] & walls[1], c["bud"] * power)

    # --- breakdown: hollow buds adrift -----------------------------------------
    st["drift"].move(beats * 0.045 * calm)
    if st["tone"].note:
        st["which"] = (st["which"] + 1) % 4
        st["glow"][st["which"]] = 1.0
    st["glow"] *= np.exp(-beats / 2.5)
    if calm > 0.03:
        shared = np.zeros(f.cube.n, np.float32)
        for k, spot in enumerate(st["drift"].at.astype(np.float32)):
            gap = xyz - spot
            gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
            lamp = st["glow"][k]
            size = 0.34 + 0.45 * lamp
            ring = (np.abs(gap - size) < 0.1) * (0.7 + 0.3 * lamp)
            ring += (gap < 0.13) * lamp * 0.8
            shared += gap < size + 0.1
            rgb += (ring * calm * alive * s.hero_light)[:, None] * (c["bud"] if k % 2 else c["flesh"])
        both = shared > 1.5  # gold joins in without dimming the limbs as it fades up
        rgb[both] = np.maximum(rgb[both], c["yolk"] * calm * alive * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
