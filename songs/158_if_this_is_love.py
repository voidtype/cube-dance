"""Loves me, loves me not. The cube is a daisy, and every sung syllable pulls a petal off it.

The game. A flower sits on a corner: a yellow eye and three white petals, one along each edge.
Each note tears one off. It flares pink (loves me) or cold blue (loves me not), slips along the
frame and drops down a post. When the flower's bare, the game moves to the corners next door,
which on a cube is always the other answer. It starts with one flower and grows to four.
The wait. In the breakdown there's one petal left, trembling with the voice, while loose
petals tumble slowly through the dark, seen only where the frame cuts them and gold where two cross.
Each note lets a pink or a blue drop fall down the post, and every eight bars the last petal is elsewhere.
The yes. On the drop a bud on one corner bursts open into a giant daisy that wraps the cube,
seven petals and black gaps. Seven is odd, so counting them out always ends on "loves me". Notes
fling petals off to the far corner, and the last one brings the whole flower back in pink.
The chain. Between giant daisies, petals and eyes are threaded into a daisy chain round eight edges.
On the second drop two daisies open from opposite corners, one white and one pink: loved back.
Where they touch is gold, and the chain becomes two, running through each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, ball, turned

API = 1
SONG = {"title": "If This Is Love", "artist": "DC Breaks", "bpm": 174, "seconds": 261}
SWATCHES = {"petal": "#ffe6d2", "yes": "#ff1f6e", "no": "#2036ff", "eye": "#ffae00", "stem": "#0c9a2c"}
KNOBS = {"petals": Knob(1.0, 0.3, 1.5), "spin": Knob(1.0, 0, 3)}
PADS = {"pull": Pad("fire", "yes"), "bloom": Pad("hold", "petal")}
COUNT = 7                          # petals on the giant daisy. Odd, so the last says yes
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)    # the daisy chain's way round
HOMES = (7, 1, 6, 0, 3, 5, 2, 4)   # where each giant daisy sits
LAST = ((7, 4), (6, 2), (3, 1), (7, 2), (2, 4), (3, 2))   # where the last petal hangs, corner and edge


class Flower:
    """The giant daisy: which petals are on, and those flying off."""

    def __init__(self):
        self.on = np.ones(COUNT)
        self.away = np.full(COUNT, 9.0)
        self.tone = np.zeros(COUNT)    # 0 white, 1 loves me, -1 loves me not
        self.next, self.pink = 0, 0.0

    def pull(self):
        i = (self.next * 3) % COUNT
        self.on[i], self.away[i] = 0.0, 0.0
        self.tone[i] = 1.0 if self.next % 2 == 0 else -1.0
        self.next += 1
        if self.next == COUNT:          # she loves me: everything back at once, pink
            self.next, self.pink = 0, 1.0
            self.on[:] = 0.5

    def move(self, beats):
        self.away += beats * (0.35 + 0.5 * self.away)
        back = self.next == 0
        if back:
            self.on += (1 - self.on) * (1 - np.exp(-beats * 2.5))
        self.pink *= np.exp(-beats / 5)


def setup(cube):
    at = Place(cube)
    paths, far = {}, np.asarray(cube.corner_xyz)
    for c in range(8):
        for bit in (4, 2, 1):
            d = c ^ bit
            i, p = cube.route(c, d)
            if bit != 2 and d & 2:       # along the top, then down the post
                j, q = cube.route(d, d ^ 2)
                i, p = np.concatenate((i, j)), np.concatenate((p, q + 1))
            paths[c, bit] = i, p.astype(np.float32)
    ang, phi = [], []
    unit = cube.xyz / np.linalg.norm(cube.xyz, axis=1)[:, None]
    for c in far:
        a = c / np.linalg.norm(c)
        u = np.cross(a, [0, 1, 0]); u /= np.linalg.norm(u)
        v = np.cross(a, u)
        ang.append(np.arccos(np.clip(unit @ a, -1, 1)).astype(np.float32))
        phi.append((np.arctan2(unit @ v, unit @ u) / TAU % 1).astype(np.float32))
    chain = np.zeros(cube.n, np.float32) - 1
    for k, c in enumerate(LOOP):
        i, p = cube.route(c, LOOP[(k + 1) % 8])
        chain[i] = k + p
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "paths": paths, "ang": ang,
            "phi": phi, "chain": chain, "xyz": cube.xyz.astype(np.float32), "flower": Flower(),
            "beds": [7], "grow": {}, "fall": [], "drops": [], "answer": 0, "turn": 0.0, "run": 0.0, "blow": 0.0,
            "even": np.array([bin(c).count("1") % 2 == 1 for c in range(8)]), "seat": 0}


def plant(st, many):
    """Move the game to the corners next door, whose answer is always the other one."""
    st["seat"] += 1
    sides = np.flatnonzero(st["even"] == (st["seat"] % 2 == 0))
    k = st["seat"] // 2
    st["beds"] = [int(sides[(-1 - k - j) % 4]) for j in range(many)]
    st["grow"] = {(c, b): 0.0 for c in st["beds"] for b in (2, 4, 1)}


def giant(st, rgb, c, turn, opened, flower, white, warm, bright, col, punch=0.0):
    """A daisy whose stalk points out of corner c. Its petals wrap round to the far side."""
    ang, phi = st["ang"][c], st["phi"][c]
    v = (phi * COUNT + turn) % COUNT
    i = v.astype(int) % COUNT
    off = np.abs(v % 1 - 0.5)
    r = ang / max(opened, 0.05)
    wide = 0.40 * np.sqrt(np.clip(1.04 - r, 0, 1)) * np.clip(0.55 + r, 0, 1) * (1 + 0.12 * punch)
    shape = np.clip((wide - off) * 22, 0, 1)
    tint = white + (warm - white) * flower.pink
    # Pale at the tip, blushing toward the eye
    rgb += (shape * flower.on[i] * bright * np.clip(0.35 + 0.75 * r + 0.5 * punch, 0, 1))[:, None] * tint
    fly = flower.away[i]
    loose = np.clip((0.30 - off) * 14, 0, 1) * np.clip((0.34 - np.abs(ang - 0.6 - fly)) * 12, 0, 1)
    tones = np.where(flower.tone[:, None] > 0, col["yes"], col["no"])
    rgb += (loose * (fly < 3))[:, None] * tones[i] * 1.2
    eye = ang < 0.30 + 0.05 * (opened > 2.4)
    rgb[eye] = col["eye"] * bright
    return shape * flower.on[i]


def render(f, rgb):
    st, col = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["fall"].clear(); st["drops"].clear(); st["grow"].clear(); st["flower"] = Flower()
    flower = st["flower"]
    note = h.note or f.pad["pull"].pressed
    st["blow"] += beats
    big = s.storm > 0.65 or f.pad["bloom"].active
    wait = s.calm > 6 and not big
    pet = f.knob["petals"]
    heard = min(1.0, f.energy * 5)

    if s.drop:
        st["flower"] = flower = Flower()
        flower.pink = 1.0 if s.drops > 1 else 0.0
        st["fall"].clear()
        st["turn"] = 0.0

    if big:
        scene = int(s.scene)
        if note and s.since > 4:       # the flower lands whole, then the counting starts
            flower.pull()
        flower.move(beats)
        if ear.beat:
            st["turn"] = round(st["turn"]) + 1.0
        # Each beat the flower clicks round by half a petal, quick then still
        st["run"] += (st["turn"] - st["run"]) * (1 - np.exp(-beats * 7))
        bright = (0.62 + 0.38 * ear.thump) * pet
        if scene % 2 == 0:
            into = s.since if s.since < 32 else 9.0
            # A drop lands wide open. The later ones grow out of a bud.
            opened = 2.45 + 0.12 * ear.thump
            if s.since >= 32:
                opened -= 1.75 * np.exp(-(s.since % 32) * 1.5)
            punch = np.exp(-max(0.0, into - 0.8) * 1.6)
            bright = max(bright, punch * pet)
            home = HOMES[(scene // 2 + 4 * (s.drops > 1)) % 8]
            turn = st["run"] * 0.5 * f.knob["spin"]
            if s.drops > 1:            # loved back: two, from opposite corners, meeting tip to tip
                a = giant(st, rgb, home, turn, opened * 0.66, flower, col["petal"], col["yes"], bright, col, punch)
                b = giant(st, rgb, 7 - home, turn, opened * 0.66, flower, col["yes"], col["petal"], bright, col, punch)
                rgb[a * b > 0.25] = col["eye"] * bright    # where they touch
            else:
                giant(st, rgb, home, turn, opened, flower, col["petal"], col["yes"], bright, col, punch)
        elif s.drops > 1:              # two chains running through each other, gold where petals meet
            on = st["chain"] >= 0
            a = np.abs((st["chain"] - st["run"] * 0.25) % 1 - 0.5) < 0.25
            b = np.abs((st["chain"] + st["run"] * 0.25 + 0.25) % 1 - 0.5) < 0.17
            both = a & b & on
            rgb[a & on] = col["yes"] * (0.5 + 0.5 * ear.thump) * pet
            rgb[b & on] = (col["no"] + (col["petal"] - col["no"]) * h.shine) * (0.4 + 0.6 * ear.crack) * pet
            rgb[both] = col["eye"] * bright
            slip = np.abs(g.y - 1.2 + 1.1 * flower.away.min()) < 0.3
            rgb[slip & ~on] = col["petal"] * h.shine
        else:                          # the daisy chain
            way = -1 if scene % 4 == 3 else 1
            v = st["chain"] * 2 - way * st["run"] * 0.5
            i = np.floor(v).astype(int)
            w = np.abs(v % 1 - 0.5)
            on = st["chain"] >= 0
            yes = i % 2 == 0
            shade = np.where(yes[:, None], col["petal"] + (col["yes"] - col["petal"]) * h.shine,
                             col["no"] * 0.5 + col["yes"] * 0.5)
            gain = np.where(yes, 0.55 + 0.45 * ear.thump, 0.25 + 0.75 * ear.crack)
            rgb += (on * np.clip((0.31 - w) * 16, 0, 1) * gain * pet)[:, None] * shade
            rgb += (on * np.clip((w - 0.44) * 40, 0, 1))[:, None] * col["eye"]
            # What the chain doesn't use is where the pulled petals go
            slip = np.clip((0.3 - np.abs(g.y - 1.2 + 1.1 * flower.away.min())) * 12, 0, 1)
            rgb += (slip * ~on * h.shine)[:, None] * col["yes"]
        rgb *= s.light
        return

    many = 1 if s.opened < 16 else 2 if s.opened < 64 else 4
    if wait:
        # The wait: loose petals tumble down through the dark
        lit = []
        for k in range(4):
            fall = (st["blow"] / 24 + k / 4) % 1
            sway = np.sin(st["blow"] / 5 + k * 2)
            p = turned(xyz, st["blow"] / 9 + k * 1.7, 0.9 * sway, k, at=(
                1.15 * np.cos(k * 2.4) + 0.3 * sway, 1.9 - 3.8 * fall, 1.15 * np.sin(k * 2.4)))
            lit.append(np.clip(-ball(p / np.array([1.1, 0.34, 0.7], np.float32), 1.0) * 16, 0, 1))
        blue, pale = np.maximum(lit[1], lit[3]), np.maximum(lit[0], lit[2])
        rgb += (blue * 0.9 * heard)[:, None] * col["no"] + (pale * 0.45 * heard)[:, None] * col["petal"]
        rgb[sum(lit) > 1.3] = col["eye"] * 0.8 * heard
        # One petal left, shaking with the voice. Every eight bars it's somewhere else.
        c, b = LAST[int(s.calm // 32) % len(LAST)]
        i, p = st["paths"][c, b]
        i, p = i[p <= 1], p[p <= 1]
        reach = 0.32 + 0.5 * h.level + 0.02 * np.sin(st["blow"] * 9) * h.shine
        rgb *= s.light
        lit = ((p > 0.18) & (p < 0.18 + reach)) * (0.2 + 0.8 * h.level) * heard
        rgb[i] = (lit * s.hero_light)[:, None] * (col["petal"] + (col["yes"] - col["petal"]) * h.held)
        # Each note lets a drop fall: loves me, loves me not
        if note:
            st["drops"].append([c, b, 0.17, 0.0, st["answer"] % 2 == 0])
            st["answer"] += 1
        for q in st["drops"]:
            i, p = st["paths"][q[0], 4 if q[1] == 2 else 2]
            q[3] += beats * 0.22
            q[2] += q[3] * beats
            rgb[i[np.abs(p - q[2]) < 0.09]] = col["yes" if q[4] else "no"] * s.hero_light
        st["drops"][:] = [q for q in st["drops"] if q[2] < 2.1][-8:]
        rgb[g.gaps[:, c] < 0.17] = col["eye"] * (0.25 + 0.6 * h.level) * heard * s.hero_light
        st["grow"].clear()
        return

    # The game
    if not st["grow"] or len(st["beds"]) != many and not any(st["grow"].values()):
        plant(st, many)
    grow = st["grow"]
    for k in grow:
        if grow[k] >= 0:
            grow[k] = min(1.0, grow[k] + beats * 0.8)
    if note:
        ready = [k for k in grow if grow[k] > 0.3]
        if ready:
            # From flower to flower rather than stripping one at a time
            k = ready[(st["answer"] * 5) % len(ready)]
            grow[k] = -1.0
            st["fall"].append([k, 0.5, 0.0, st["answer"] % 2 == 0])
            st["answer"] += 1
    if all(v < 0 for v in grow.values()) and len(st["fall"]) < 2:
        plant(st, many)
    reach = {1: 0.5, 2: 0.34, 4: 0.2}[many]
    dim = 1 - 0.45 * h.shine
    # Fingers on the next petal: it stands out long and tugs on the snare, the rest stay short
    ready = [k for k in grow if grow[k] > 0.3]
    chosen = ready[(st["answer"] * 5) % len(ready)] if ready else None
    for (c, b), size in grow.items():
        if size > 0:
            i, p = st["paths"][c, b]
            on = (p > 0.17) & (p < 0.17 + ((0.52 + 0.2 * ear.crack) if (c, b) == chosen else reach) * size)
            rgb[i[on]] = col["petal"] * (0.4 + (0.6 * ear.crack if (c, b) == chosen else 0)) * pet * dim * heard
    for c in st["beds"]:
        rgb[g.gaps[:, c] < 0.09 + 0.09 * ear.thump] = col["eye"] * (0.45 + 0.55 * ear.thump) * heard
        if many < 4 and c & 2:          # its stalk, a thin green line that jumps with the kick
            i, p = st["paths"][c, 2]
            on = p > 1 - 0.8 * ear.thump
            rgb[i[on]] += col["stem"] * 0.6 * heard
    rgb *= s.light
    # The pulled petals, last so they stay on top
    alive = []
    for q in st["fall"]:
        (c, b), u, speed, yes = q
        up = b == 2 and not c & 2       # one that stood upright slips back down
        i, p = st["paths"][c, b]
        half = 0.31
        on = np.abs(p - u) < half
        fresh = np.exp(-q[2] * 1.2)
        rgb[i[on]] = ((col["yes"] if yes else col["no"]) * (1 - 0.12 * fresh) + 0.12 * fresh) * s.hero_light
        q[2] += beats * 0.55
        q[1] += (-1 if up else 1) * q[2] * beats
        if -half < q[1] < p.max() + half:
            alive.append(q)
    st["fall"][:] = alive[-10:]
