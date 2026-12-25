"""Easy for Them, Rohaan: a bully who makes it look simple.

One thick bruise-purple slab with bone-white faces owns the cube. Small mustard blocks keep turning up on
the edges, one for each note of the lead, and stand there shuffling. The slab never hurries: it strolls across,
and whatever it touches is flicked along its edge, smacks into a corner and shatters there in orange.
While it crosses, its violet shadow stays standing where it was, and goes out when it arrives.
Intro: only the blocks, long and alone, each note making one hop along its edge and bump orange off a corner. Then the slab turns up as a thin line
that gives them a slow warning push.
First drop: a whole wall slams in, solid bone, and the violet opens up inside it as it sets off. It clears four
edges in one stroll, then does it sideways, then as a lift.
Breakdown: the slab lies down on the floor and dozes while a few blocks tiptoe up the posts behind its back.
Second drop: it doesn't even walk. It slams in across a diagonal with a mate lying through it, orange where the
two cut each other. It pivots on the spot like a heavy door, then leans over and swats at a slant, then the mate
comes back and they take turns. Flicked blocks skid round the corner on to a second edge.
Outro: it nods off standing up against one wall, and the blocks have the rest of the cube to themselves.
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
        self.go = np.ones(COUNT)  # which way a standing block hops, and how far it still has to
        self.left = np.zeros(COUNT)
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
        self.go[i], self.left[i] = 1.0 if axis == 1 else self.rng.choice((-1.0, 1.0)), 0.0

    def hop(self, far):
        """The next block in line takes one step."""
        here = np.flatnonzero(self.mode == 1)
        if len(here):
            i = here[self.next % len(here)]
            self.next += 1
            self.left[i], self.pop[i] = far, 1.0

    def scatter(self):
        """The whole lot sent flying at once."""
        for i in np.flatnonzero(self.mode == 1):
            self.mode[i], self.skids[i], self.pop[i] = 2, 0, 1.0
            self.way[i] = np.sign(self.at[i, self.axis[i]]) or 1.0

    def thin(self, keep):
        self.mode[np.flatnonzero(self.mode)[keep:]] = 0

    def walk(self, i, beats, low, bump):
        """Carry on with a hop, round the corner if need be. Nobody walks on the floor if it's taken."""
        a, far = self.axis[i], min(self.left[i], 2.4 * beats)
        self.left[i] -= far
        self.at[i, a] += self.go[i] * far
        if abs(self.at[i, a]) >= self.reach[a]:
            self.at[i, a] = np.sign(self.at[i, a]) * self.reach[a]
            if low and self.at[i, 1] < 0:
                self.go[i] = -self.go[i]
                return
            if bump:
                self.smash[np.square(self.corner - self.at[i]).sum(axis=1).argmin()] = 1.0
            b = (a + 1 + int(self.rng.integers(2))) % 3
            if low and b == 1:
                b = 3 - a - b
            self.axis[i], self.go[i] = b, -np.sign(self.at[i, b])

    def step(self, beats, slabs, skids, low, bump):
        for i in np.flatnonzero(self.mode):
            a = self.axis[i]
            if self.mode[i] == 1:
                self.walk(i, beats, low, bump)
                a = self.axis[i]
                for n, p, half in slabs:
                    gap = self.at[i] @ n - p
                    if abs(gap) < half + SIZE * 0.6 and abs(n[a]) > 0.25:
                        self.mode[i], self.skids[i], self.pop[i] = 2, skids, 1.0
                        self.way[i] = np.sign(gap * n[a]) or 1.0
            else:
                self.at[i, a] += self.way[i] * 3.2 * beats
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

    def light(self, hop, big):
        still, fly, new = np.zeros((3, len(self.xyz)), np.float32)
        for i in np.flatnonzero(self.mode):
            a, at = self.axis[i], self.at[i]
            idx, along = self.edge[a, 1 if at[a - 1] > 0 else -1, 1 if at[a - 2] > 0 else -1]
            q = along - np.float32(at[a])
            if self.mode[i] == 1:
                size = SIZE * big * (1 + 0.8 * self.pop[i] + hop * (0.35 if i % 2 else -0.2))
                lit = np.clip(0.5 - (np.abs(q) - size) / 0.03, 0, 1) * (0.7 + 0.3 * self.pop[i])
                still[idx] = np.maximum(still[idx], lit)
                new[idx] = np.maximum(new[idx], lit * self.pop[i])
            else:
                back = -q * self.way[i]  # metres behind the block
                streak = np.where(back < -SIZE, 0, np.clip(1 - (back - SIZE) / 0.9, 0, 1) ** 1.5)
                fly[idx] = np.maximum(fly[idx], streak)
        return still, fly, new


def setup(cube):
    return {"hero": Hero("lead", 260, 1100), "score": Score(), "at": Place(cube), "blocks": Blocks(cube),
            "xyz": cube.xyz.astype(np.float32), "n": np.array([0.0, 1.0, 0.0]), "p": -HALF,
            "stroll": 0.0, "half": 0.05, "power": 0.0, "wait": 0.0, "quiet": 99.0, "fights": 0,
            "busy": 0.0, "awake": False, "hit": 99.0, "scene": 0, "mate": HALF, "mated": 0.0, "slept": False,
            "big": 2.3, "shadow": np.zeros(len(cube.xyz), np.float32)}


def render(f, rgb):
    st = f.state
    h, g, b = st["hero"], st["at"], st["blocks"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.5)
    if f.discontinuity:
        b.clear()
        st["quiet"], st["fights"], st["hit"], st["busy"], st["awake"] = 99.0, 0, 99.0, 0.0, False
        st["shadow"][:] = 0
    st["hit"] += beats
    landed = s.drop and st["quiet"] > 16  # a real drop, not just the next chorus
    if landed:
        st["fights"] += 1
        st["quiet"] = st["hit"] = 0.0
        st["busy"], st["awake"] = 1.0, True
        st["stroll"] = 0.0 if st["p"] > 0 else 4.0  # set off from where it is
        st["mate"] = 0.0
        for k in range(8):
            b.add(0, st["n"], 9.0)
    elif s.scene != st["scene"] and st["awake"]:
        st["hit"] = 0.6  # a new way of doing it starts with a smaller slam that clears the frame
        b.scatter()
    st["scene"] = s.scene
    st["stroll"] += beats
    if f.pad["swat"].pressed:
        st["stroll"], st["hit"] = np.ceil(st["stroll"] / 4) * 4, 0.0
        if not np.any(b.mode == 1):
            b.smash[:] = 1.0  # nobody to swat, so it hits the frame itself
        elif not st["awake"]:
            b.smash[b.corner @ st["n"] * (1 if st["p"] >= 0 else -1) > 0.3] = 1.0  # half asleep, it slaps its own wall
        b.scatter()

    # Once it's up it stays up through the gaps in the beat, until the beat is really gone
    st["busy"] += (ear.drive - st["busy"]) * (1 - np.exp(-beats / 5))
    st["awake"] = st["busy"] > (0.3 if st["awake"] else 0.65)
    raging = st["awake"] if st["fights"] else s.storm > 0.6
    st["quiet"] = 0.0 if raging else st["quiet"] + beats
    dozing = st["fights"] > 0 and not raging
    second = st["fights"] >= 2
    if dozing and not st["slept"]:
        b.thin(4)
    st["slept"] = dozing

    hit = st["hit"]
    slam = min(1.0, max(0.0, 1.5 - 0.5 * hit))  # solid for a beat, then opening for two
    t = st["stroll"]
    turn, inside_turn = int(t // 4), t % 4
    move = ease((inside_turn - 1) / 2 if hit < 4 else inside_turn / 2)
    side = 1 if turn % 2 else -1
    lurking = not raging and not dozing and s.opened < 32  # the first bars belong to the blocks

    # Where the slab wants to be: a direction it faces and how far along that it stands
    axis, mated = 0, False
    if dozing and second:
        want, p, axis = np.array([1.0, 0.0, 0.0]), HALF, 2 * (b.next % 2)
    elif dozing:
        want, p, axis = np.array([0.0, 1.0, 0.0]), -HALF, 1
    elif not raging:
        want, p = np.array([1.0, 0.0, 0.0]), -HALF * np.cos(np.pi * t / 16)
    elif second and s.scene % 2 == 0:
        a = np.pi / 2 * (turn + move) + np.pi / 4  # the door, parked across a diagonal
        want, p, axis = np.array([np.cos(a), 0.0, np.sin(a)]), 0.0, 2 * (len(np.flatnonzero(b.mode)) % 2)
        mated = s.scene >= 2 or hit < 4
    elif second:
        lean = 0.75 if (turn // 2) % 2 else -0.75
        want, p = np.array([np.cos(lean), np.sin(lean), 0.0]), side * (2 * move - 1) * 1.35
        axis = turn % 2
    else:
        axis = (0, 2, 1)[s.scene % 3]
        want, p = np.eye(3)[axis], side * (2 * move - 1) * HALF
    if lurking:
        axis = (1, 0, 2)[np.count_nonzero(b.mode) % 3]
    n = st["n"]
    if n @ want < -0.2:  # the same slab seen from its other side
        n, st["p"] = -n, -st["p"]
    n = n + (want - n) * (1.0 if landed else 1 - np.exp(-beats * (14 if second else 6)))
    n = st["n"] = n / max(np.linalg.norm(n), 1e-6)
    st["p"] += (p - st["p"]) * (1.0 if landed else 1 - np.exp(-beats * 14))
    weight = f.knob["weight"]
    thud = np.exp(-3 * (inside_turn - 2)) if inside_turn >= 2 else 0.0  # its weight arriving
    goal = weight * (1 + 0.25 * ear.thump + 0.35 * thud) if raging else 0.13 if dozing else 0.09
    goal += 0.32 * weight * slam if raging else 0.0
    st["half"] += (goal - st["half"]) * (1.0 if landed else 1 - np.exp(-beats * 10))
    half = st["half"]

    # The mate lies flat, and moves while the door is resting
    st["mated"] += (mated - st["mated"]) * (1.0 if landed else 1 - np.exp(-beats * 5))
    if hit >= 4:
        lift = ease((inside_turn - 2) / 2)
        st["mate"] += (side * (2 * lift - 1) * 0.8 - st["mate"]) * (1 - np.exp(-beats * 10))
    thick = 0.62 * half * st["mated"]

    # Each note puts another block in its way, or makes one hop. If the lead is quiet, the beat does it
    st["wait"] += beats
    heard = f.energy > 0.05
    if heard and (h.note and st["wait"] > 0.45 or ear.beat and st["wait"] > 1.9):
        if np.count_nonzero(b.mode) < (5 if dozing else 9):
            b.add(axis, n, st["p"])
            if lurking and np.count_nonzero(b.mode) == 1:
                b.add(1, n, st["p"])  # never just the one: another stands on a far post
        else:
            b.hop(0.45 if dozing else 0.7)
        st["wait"] = 0.0
    slabs = [] if lurking or dozing else [(n, st["p"], half)]
    if thick > 0.05:
        slabs.append((np.array([0.0, 1.0, 0.0]), st["mate"], thick))
    b.step(beats, slabs, 1 if second else 0, dozing and not second, lurking)

    # The slab: a dark body between two hard pale faces. It slams in pale right through
    d = np.abs(st["xyz"] @ n.astype(np.float32) - np.float32(st["p"])) - np.float32(half)
    skin = 0.065 + 0.12 * thud * raging + (half + 0.05) * slam * raging
    body = np.clip(0.5 - d / 0.03, 0, 1)
    face = body * np.clip(0.5 + (d + skin) / 0.03, 0, 1)
    if not raging or landed:
        st["shadow"][:] = 0
    elif move <= 0 or move >= 1:
        st["shadow"] = body
    breath = 0.5 + 0.5 * np.cos(np.pi * t / 4)
    strength = 1.0 if raging else 0.5 + 0.3 * breath if dozing else 0.0 if lurking else 0.45
    st["power"] += (strength - st["power"]) * (1.0 if landed else 1 - np.exp(-beats * 5))
    power = st["power"] * (0.25 + 0.75 * min(1.0, f.energy * 5))
    pale = face * (1.0 if raging else 0.3 if dozing else 0.5)
    rgb += (body * (1 - pale) * power * (0.72 + 0.28 * ear.thump))[:, None] * f.colour["slab"]
    rgb += (pale * power)[:, None] * f.colour["face"]
    if raging and 0 < move < 1:  # its shadow holds the old place until it gets there
        rgb += (st["shadow"] * (1 - body) * power * 0.7)[:, None] * f.colour["slab"]
    if thick > 0.03:
        d = np.abs(st["xyz"][:, 1] - np.float32(st["mate"])) - np.float32(thick)
        flat = np.clip(0.5 - d / 0.03, 0, 1)
        rim = flat * np.clip(0.5 + (d + 0.065) / 0.03, 0, 1)
        both = flat * body
        rgb += (flat * (1 - body) * (1 - rim) * power * 0.85)[:, None] * f.colour["slab"]
        rgb += (rim * (1 - body) * power)[:, None] * f.colour["face"]
        rgb *= (1 - both)[:, None]
        rgb += (both * power)[:, None] * f.colour["smash"]

    # A smashed block breaks up along the three edges that leave its corner
    for k in np.flatnonzero(b.smash > 0.03):
        life = b.smash[k]
        front = 0.62 * (1 - life)
        gap = g.gaps[:, k]
        chips = (np.abs(gap - front) < 0.05 + 0.09 * life) | ((gap < front) & (g.grain < 0.22 * life))
        rgb += (chips * life)[:, None] * f.colour["smash"]
    rgb *= s.light

    st["big"] += ((2.3 if lurking else 1.5 if dozing else 1.15) - st["big"]) * (1 - np.exp(-beats / 2))
    still, fly, new = b.light(ear.thump, st["big"])
    glow = 0.75 + 0.25 * max(h.level, h.shine)
    lit = np.maximum(still * glow, fly) * s.hero_light**2
    rgb *= (1 - 0.9 * np.minimum(lit * 1.5, 1))[:, None]
    rgb += lit[:, None] * f.colour["block"]
    rgb += ((fly**4 * 0.5 + new**2 * 0.45) * s.hero_light**2)[:, None] * f.colour["face"]
    np.clip(rgb, 0, 1, out=rgb)
