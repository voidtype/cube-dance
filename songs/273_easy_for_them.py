"""Easy for Them, Rohaan: a bully who makes it look simple.

One thick bruise-purple slab with bone-white faces owns the cube. Small mustard blocks keep turning up on
the edges, one for each note of the lead, and stand there shuffling. The slab never hurries: it strolls across,
and whatever it touches is flicked along its edge, smacks into a corner and shatters there in orange.
Intro: only the blocks, and the slab as a thin line that gives them a slow warning push.
Breakdown: the slab lies down on the floor and dozes while the blocks sneak up the posts behind its back.
First drop: it gets up and clears four edges in one stroll, then does it sideways, then as a lift.
Second drop: it doesn't even walk. It pivots on the spot like a heavy door, a quarter turn a time, then leans
over and swats at a slant, and flicked blocks skid round the corner on to a second edge.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Easy for them", "artist": "Rohaan", "bpm": 140.0, "seconds": 137}
SWATCHES = {"slab": "#4A10D8", "face": "#FFE9D2", "block": "#FFB400", "smash": "#FF3A08"}
KNOBS = {"weight": Knob(0.34, 0.15, 0.5)}
PADS = {"swat": Pad("fire")}

COUNT = 12
HALF = 1.3
SIZE = 0.19


def ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


class Blocks:
    """Little blocks on the edges: absent, standing, or flying after a flick."""

    def __init__(self, cube):
        self.xyz = cube.xyz.astype(np.float32)
        self.rng = np.random.default_rng(int(cube.rng.integers(1 << 30)))
        self.corner = np.asarray(cube.corner_xyz, float)
        self.reach = np.abs(self.corner).mean(axis=0)
        self.edge = {}  # the lights close to each edge, by its axis and which sides it's on
        for a in range(3):
            for u in (-1, 1):
                for v in (-1, 1):
                    off = np.maximum(np.abs(self.xyz[:, a - 1] - u * self.reach[a - 1]),
                                     np.abs(self.xyz[:, a - 2] - v * self.reach[a - 2]))
                    idx = np.flatnonzero(off < 0.14)
                    self.edge[a, u, v] = idx, self.xyz[idx, a]
        self.clear()

    def clear(self):
        self.mode = np.zeros(COUNT, int)
        self.at = np.zeros((COUNT, 3))
        self.axis = np.zeros(COUNT, int)
        self.way = np.zeros(COUNT)
        self.pop = np.zeros(COUNT)
        self.skids = np.zeros(COUNT, int)
        self.smash = np.zeros(8)
        self.next = 0

    def add(self, axis, n, p):
        """Put one down on an edge along this axis, away from the slab."""
        free = np.flatnonzero(self.mode == 0)
        if not len(free):
            return
        spots = []
        for _ in range(8):
            spot = self.rng.choice((-1.0, 1.0), 3)
            spot[axis] = self.rng.uniform(-0.6, 0.6)
            spot *= self.reach
            room = min([np.abs(spot - q).max() for q in self.at[self.mode == 1]] or [9.0])
            spots.append((min(room, abs(spot @ n - p) - 0.2), tuple(spot)))
        i = free[0]
        self.at[i], self.axis[i] = max(spots)[1], axis
        self.mode[i], self.pop[i], self.way[i] = 1, 1.0, 0.0

    def step(self, beats, n, p, half, skids, creep):
        for i in np.flatnonzero(self.mode):
            a = self.axis[i]
            gap = self.at[i] @ n - p
            if self.mode[i] == 1:
                self.at[i, a] = np.clip(self.at[i, a] + creep * beats, -0.8 * HALF, 0.8 * HALF)
                if abs(gap) < half + SIZE * 0.6 and abs(n[a]) > 0.25:
                    self.mode[i], self.skids[i], self.pop[i] = 2, skids, 1.0
                    self.way[i] = np.sign(gap * n[a]) or 1.0
            else:
                self.at[i, a] += self.way[i] * 4.2 * beats
                if abs(self.at[i, a]) >= self.reach[a]:
                    self.at[i, a] = np.sign(self.at[i, a]) * self.reach[a]
                    k = np.square(self.corner - self.at[i]).sum(axis=1).argmin()
                    self.smash[k] = 1.0
                    if self.skids[i] > 0:
                        self.skids[i] -= 1
                        b = (a + 1 + int(self.rng.integers(2))) % 3
                        self.axis[i], self.way[i] = b, -np.sign(self.at[i, b])
                    else:
                        self.mode[i] = 0
        self.pop *= np.exp(-beats * 3)
        self.smash *= np.exp(-beats * 1.7)

    def light(self, hop):
        still, fly = np.zeros(len(self.xyz), np.float32), np.zeros(len(self.xyz), np.float32)
        for i in np.flatnonzero(self.mode):
            a, at = self.axis[i], self.at[i]
            idx, along = self.edge[a, 1 if at[a - 1] > 0 else -1, 1 if at[a - 2] > 0 else -1]
            q = along - np.float32(at[a])
            if self.mode[i] == 1:
                size = SIZE * (1 + 0.8 * self.pop[i] + hop * (0.35 if i % 2 else -0.2))
                lit = np.clip(0.5 - (np.abs(q) - size) / 0.03, 0, 1) * (0.7 + 0.3 * self.pop[i])
                still[idx] = np.maximum(still[idx], lit)
            else:
                back = -q * self.way[i]  # metres behind the block
                streak = np.where(back < -SIZE, 0, np.clip(1 - (back - SIZE) / 0.9, 0, 1) ** 1.5)
                fly[idx] = np.maximum(fly[idx], streak)
        return still, fly


def setup(cube):
    return {"hero": Hero("lead", 260, 1100), "score": Score(), "at": Place(cube), "blocks": Blocks(cube),
            "xyz": cube.xyz.astype(np.float32), "n": np.array([0.0, 1.0, 0.0]), "p": -HALF,
            "stroll": 0.0, "half": 0.05, "power": 0.0, "wait": 0.0, "quiet": 99.0, "fights": 0}


def render(f, rgb):
    st = f.state
    h, g, b = st["hero"], st["at"], st["blocks"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.5)
    if f.discontinuity:
        b.clear()
        st["quiet"], st["fights"] = 99.0, 0
    if s.drop and st["quiet"] > 16:  # a real drop, not just the next chorus
        st["fights"] += 1
        st["quiet"] = 0.0
        st["stroll"] = 0.0 if st["p"] > 0 else 4.0  # set off from where it is
        for k in range(8):
            b.add(0, st["n"], 9.0)
    st["stroll"] += beats
    if f.pad["swat"].pressed:
        st["stroll"] = np.ceil(st["stroll"] / 4) * 4
    t = st["stroll"]
    turn, inside_turn = int(t // 4), t % 4
    raging = s.storm > 0.6
    st["quiet"] = 0.0 if raging else st["quiet"] + beats
    dozing = st["fights"] > 0 and st["quiet"] > 4
    move = ease(inside_turn / 2)
    side = 1 if turn % 2 else -1
    second = st["fights"] >= 2

    # Where the slab wants to be: a direction it faces and how far along that it stands
    axis = 0
    if dozing:
        want, p, axis = np.array([0.0, 1.0, 0.0]), -HALF, 1
    elif not raging:
        want, p = np.array([1.0, 0.0, 0.0]), -HALF * np.cos(np.pi * t / 16)
    elif second and s.scene % 2 == 0:
        a = np.pi / 2 * (turn + move) + np.pi / 4  # the door, parked across a diagonal
        want, p, axis = np.array([np.cos(a), 0.0, np.sin(a)]), 0.0, 2 * (len(np.flatnonzero(b.mode)) % 2)
    elif second:
        lean = 0.75 if (turn // 2) % 2 else -0.75
        want, p = np.array([np.cos(lean), np.sin(lean), 0.0]), side * (2 * move - 1) * 1.35
        axis = turn % 2
    else:
        axis = (0, 2, 1)[s.scene % 3]
        want, p = np.eye(3)[axis], side * (2 * move - 1) * HALF
    n = st["n"]
    if n @ want < -0.2:  # the same slab seen from its other side
        n, st["p"] = -n, -st["p"]
    n = n + (want - n) * (1 - np.exp(-beats * (14 if second else 6)))
    n = st["n"] = n / max(np.linalg.norm(n), 1e-6)
    st["p"] += (p - st["p"]) * (1 - np.exp(-beats * 14))
    goal = f.knob["weight"] * (1 + 0.3 * ear.thump) if raging else 0.13 if dozing else 0.07
    st["half"] += (goal - st["half"]) * (1 - np.exp(-beats * 10))
    half = st["half"]

    # Each note puts another block in its way. If the lead is quiet, the beat sends a few
    st["wait"] += beats
    heard = f.energy > 0.05
    if heard and (h.note and st["wait"] > 0.45 or ear.beat and st["wait"] > 1.9):
        b.add(axis, n, st["p"])
        st["wait"] = 0.0
    b.step(beats, n, st["p"], half, 1 if second else 0, 0.10 if dozing else 0.0)

    # The slab: a dark body between two hard pale faces
    d = np.abs(st["xyz"] @ n.astype(np.float32) - np.float32(st["p"])) - np.float32(half)
    body = np.clip(0.5 - d / 0.03, 0, 1)
    face = np.clip(1.6 - np.abs(d + 0.035) / 0.03, 0, 1)
    strength = 1.0 if raging else 0.25 + 0.2 * h.level if dozing else 0.4
    st["power"] += (strength - st["power"]) * (1 - np.exp(-beats * 5))
    power = st["power"] * (0.25 + 0.75 * min(1.0, f.energy * 5))
    rgb += (body * power * (0.55 + 0.45 * ear.thump))[:, None] * f.colour["slab"]
    rgb += (face * power * (0.8 if raging else 0.35))[:, None] * f.colour["face"]

    # A smashed block breaks up along the three edges that leave its corner
    for k in np.flatnonzero(b.smash > 0.03):
        life = b.smash[k]
        front = 0.62 * (1 - life)
        gap = g.gaps[:, k]
        chips = (np.abs(gap - front) < 0.05 + 0.09 * life) | ((gap < front) & (g.grain < 0.22 * life))
        rgb += (chips * life)[:, None] * f.colour["smash"]
    rgb *= s.light

    still, fly = b.light(ear.thump)
    glow = 0.75 + 0.25 * max(h.level, h.shine)
    lit = np.maximum(still * glow, fly) * s.hero_light
    rgb *= (1 - 0.9 * np.minimum(lit * 1.5, 1))[:, None]
    rgb += lit[:, None] * f.colour["block"]
    rgb += (fly**4 * 0.5 * s.hero_light)[:, None] * f.colour["face"]
    np.clip(rgb, 0, 1, out=rgb)
