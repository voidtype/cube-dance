"""Closer: a door that needs two people. One beam is cold, one is warm, and the lock is a corner.

The two: a blue and a rose beam each start two edges away and take their own way round the frame.
Alone they do nothing. In the intro every bass note lets one of them take a step, first one and
then the other, and they stop just short, so the lock corner only smoulders.
The lock: when both heads arrive in the same corner on the same beat it turns gold and rings.
The door: a whole side of the cube is outlined as a doorway, its leaf swings round the hinge post
(seen only where it cuts the frame) and gold light spills over the floor behind it.
Closer: in other scenes the two are upright sheets coming from opposite sides, which turn gold where
they touch. The breakdown is one top rail with a breathing gap in the middle that never closes.
The first drop opens one door. The second opens two, from opposite hinges, one for each of them,
and the light is gold only where both spills overlap.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Closer (Zero T remix)", "artist": "", "bpm": 0, "seconds": 246}
SWATCHES = {"cold": "#0a5cff", "warm": "#ff1f58", "gold": "#ffb01c", "white": "#fff0cc"}
KNOBS = {"beams": Knob(1.0, 0.2, 1.4), "doors": Knob(1.0, 0.0, 1.4)}
PADS = {"meet": Pad("fire", "gold"), "open": Pad("hold", "white")}
LOCKS = (7, 0, 5, 2, 6, 1, 4, 3)  # far apart each time, high and low by turns


def setup(cube):
    n, half = cube.n, float(np.abs(cube.corner_xyz).max())
    way = np.full((8, 2, n), -9.0, np.float32)  # edges walked on the way to each lock, 2 is there
    for lock in range(8):
        for who, rail in enumerate((4, 1)):
            start, via = lock ^ 2 ^ rail, lock ^ rail
            # One comes up its post and along, the other along its rail and up the lock's own post
            if who:
                via = lock ^ 2
            for leg, (a, b) in enumerate(((start, via), (via, lock))):
                i, u = cube.route(a, b)
                way[lock, who, i] = np.maximum(way[lock, who, i], u + leg)
    xyz = cube.xyz.astype(np.float32)
    turn, reach = np.zeros((8, n), np.float32), np.zeros((8, n), np.float32)
    for lock, c in enumerate(cube.corner_xyz):
        dx, dz = np.maximum(-np.sign(c[0]) * (xyz[:, 0] - c[0]), 0), np.maximum(-np.sign(c[2]) * (xyz[:, 2] - c[2]), 0)
        turn[lock], reach[lock] = np.arctan2(dz, dx), np.hypot(dx, dz)
    return {"hero": Hero("bass"), "score": Score(), "way": way, "turn": turn, "reach": reach,
            "gap": np.linalg.norm(xyz[None] - cube.corner_xyz[:, None], axis=2).astype(np.float32),
            "x": xyz[:, 0] / half, "y": xyz[:, 1] / half, "z": xyz[:, 2] / half,
            "clock": 0.0, "step": np.zeros(2), "head": np.zeros(2), "who": 0, "ring": 9.0, "lock": 7,
            "push": np.zeros(2), "last": -1,
            "low": 0.0, "apart": False, "rest": 0.0, "since": 999.0, "opened": 0, "two": False}


def beam(way, head, tail):
    """A hard-nosed beam: brightest at the head, thinning along its tail."""
    back = head - way
    return np.where((back > -0.015) & (back < tail), 1 - 0.85 * np.clip(back / tail, 0, 1), 0)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def render(f, rgb):
    st, k = f.state, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    cold, warm, gold, white = (f.colour[c] for c in ("cold", "warm", "gold", "white"))
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(clock=0.0, ring=9.0, last=-1, low=0.0, apart=False, rest=0.0, since=999.0, opened=0, two=False, step=np.zeros(2), head=np.zeros(2), push=np.zeros(2))
    alive = min(1.0, 4 * f.energy)

    # A clock in beats that leans towards the beats we hear, and starts again on a drop
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    # This remix takes its weight away and gives it back on one hit, so the door listens for that
    light = ear.drive < 0.4
    st["low"] = st["low"] + beats if light else max(0.0, st["low"] - beats / 4)
    st["rest"] = st["rest"] + beats if light else max(0.0, st["rest"] - beats / 2)  # the long breakdown
    st["since"] = min(999.0, st["since"] + beats)
    back = st["apart"] and ear.drive > 0.97 and (ear.kick or ear.beat) and st["since"] > 6
    if back:
        st["two"] = st["two"] or st["rest"] > 20
        st["opened"] += 1
        st.update(clock=0.0, last=-1, low=0.0, since=0.0, apart=False)
    clock, st["ring"] = st["clock"], st["ring"] + beats
    st["push"] *= np.exp(-beats / 0.6)
    if h.note:
        st["who"] ^= 1
        st["push"][st["who"]] = 1.0
    push = st["push"]
    if f.pad["meet"].pressed:
        st["ring"] = 0.0

    def add(shape, colour, much=1.0):
        rgb[:] += (shape * float(much))[:, None] * colour

    def door(lock, swing, tint, frame, spill):
        """The doorway, its leaf at this angle (0 shut, 1 flat open) and the light behind it."""
        t, r = st["turn"][lock], st["reach"][lock]
        angle = swing * np.pi / 2
        hinge = r < 0.16
        doorway = hinge | (t * r < 0.10)
        leaf = (np.abs(t - angle) * r < 0.10) & (r > 0.16)
        floor = (np.abs(y) > 0.90) & (t < angle) & (r > 0.16)
        add(doorway, tint, frame)
        add(leaf, white, 0.95 * (0.35 + 0.65 * min(1, 8 * swing)))
        return floor * np.float32(spill) * (1 - 0.65 * np.clip((angle - t) / 1.2, 0, 1))

    def lock_light(lock, much):
        d = st["gap"][lock]
        age = st["ring"]
        add(d < 0.42, white * 0.35 + gold * 0.65, much * np.exp(-age / 1.1))
        for late in (0.0, 0.5):  # the click runs out along its three edges
            r = 0.42 + 1.1 * (age - late)
            if 0.42 < r < 2.3:
                add(np.abs(d - r) < 0.07, gold, much * (1 - r / 2.4))

    def pair(lock, heads, tail, much):
        for who, tint in enumerate((cold, warm)):
            b = beam(st["way"][lock, who], heads[who], tail)
            add(b, tint, much * (0.6 + 0.5 * push[who]))
            add(np.abs(st["way"][lock, who] - heads[who] + 0.04) < 0.055, white, much * (0.35 + 0.6 * push[who]))

    calm = st["low"] > 2 and s.opened >= 8 and st["since"] > 8
    st["apart"] = st["apart"] or calm
    intro = st["opened"] == 0 and s.opened < 90 and not calm
    if calm:
        # One rail high and one low, opposite. Two people reaching. The gap breathes with the bass and never closes.
        side = 1 if int(clock // 32) % 2 else -1
        rail = (np.abs(y) > 0.90) & (z * side * np.sign(y) > 0.90)
        gap = 0.13 + 0.30 * (0.5 + 0.5 * np.cos(clock * np.pi / 8)) * (1 - 0.4 * h.level)
        for sign, tint, who in ((-1, cold, 0), (1, warm, 1)):
            u = x * sign
            add(rail & (u > gap), tint, 0.6 + 0.4 * push[who])
            add(rail & (np.abs(u - gap) < 0.05), white, 0.8)
            drip = (clock / 8 + who * 0.5) % 1.0  # what each lets go runs down its own post
            add((u > 0.90) & (z * side > 0.90) & (np.abs(y - 0.9 + 1.8 * drip) < 0.10), tint, 0.7 * (1 - drip))
    elif intro:
        # Turns: a note moves one of them. They wait for each other just outside the lock.
        block = int(clock // 32)
        lock = LOCKS[block % 8]
        if block != st["last"]:
            st["last"], st["step"], st["head"] = block, np.zeros(2), np.zeros(2)
        if h.note:
            w = st["who"]
            st["step"][w] = min(1.72, st["step"][w] + 0.22)
            if st["step"].min() > 1.7:  # so close. Both fall back.
                st["step"][:] = 0.35
        st["head"] += (st["step"] - st["head"]) * (1 - np.exp(-beats / 0.22))
        pair(lock, st["head"], 0.45, 0.85)
        near = float(np.clip(st["head"].min() - 1.0, 0, 1))
        add(st["gap"][lock] < 0.30, gold, 0.04 + 0.5 * near * ear.thump)
    else:
        scene = int(clock // 32) % 4
        second = st["two"]
        if scene == 0:
            # Four beats to get there, the lock clicks, four beats of door
            loop = int(clock // 8)
            phase = clock % 8
            lock = LOCKS[loop % 8]
            if st["since"] < 8 and loop == 0:
                phase = 4 + phase / 2  # a drop starts with the click, and the door takes its time
            went = phase - 4
            if went >= 0 and st["last"] != ("door", loop):
                st["last"], st["ring"] = ("door", loop), 0.0
            swing = sum(ease((went - i) / 0.55) for i in range(4)) / 4 * 0.94 if went > 0 else 0.0
            if f.pad["open"].held:
                swing = 1.0
            frame = (0.75 if went >= 0 else 0.10) * (0.65 + 0.35 * ear.thump) * k["doors"]
            one = door(lock, swing, gold if not second else cold, frame, 0.5 * k["doors"])
            if second:
                two = door(lock ^ 5, swing, warm, frame, 0.5 * k["doors"])
                both = np.minimum(one, two)
                add(one - both, cold)
                add(two - both, warm)
                add(both, gold, 1.8)
            else:
                add(one, gold)
            if went < 0:
                pair(lock, np.full(2, 0.15 + 1.85 * (phase / 4) ** 1.3), 0.7, k["beams"])
            else:
                lock_light(lock, 1.0)
        elif scene == 1:
            # Quick knocks: a new corner every two beats, the late one always just makes it
            loop, phase = int(clock // 4), clock % 4
            lock = LOCKS[(loop * 3) % 8]
            if phase >= 2 and st["last"] != ("knock", loop):
                st["last"], st["ring"] = ("knock", loop), 0.0
            u, late = phase / 2, loop % 2
            if u < 1:
                heads = np.array([2 * ease(u * 1.35), 2 * u**2.2])
                pair(lock, heads[::-1] if late else heads, 0.8, k["beams"])
            else:
                lock_light(lock, 1.0)
                for who, tint in enumerate((cold, warm)):  # both beams soak into the lock
                    w = st["way"][lock, who]
                    add((w > 1 + (u - 1)) & (w <= 2), tint, 0.55 * (0.5 + push[who]))
        elif scene == 2:
            # Closer: two upright sheets from opposite sides. Where they touch it goes gold.
            loop, phase = int(clock // 8), clock % 8
            across = x if loop % 2 else z
            apart = 0.80 * (1 - ease(phase / 4)) if phase < 4 else 0.80 * ease((phase - 5) / 3)
            if phase >= 4 and st["last"] != ("sheet", loop):
                st["last"], st["ring"] = ("sheet", loop), 0.0
            wide = 0.07 + 0.05 * h.level
            a, b = np.abs(across - apart) < wide, np.abs(across + apart) < wide
            add(a & ~b, cold, 0.7 + 0.4 * push[0])
            add(b & ~a, warm, 0.7 + 0.4 * push[1])
            add(a & b, white * 0.4 + gold * 0.6)
            if phase >= 4:  # the gold runs out both ways from where they met
                r = 0.28 * (phase - 4)
                add(np.abs(np.abs(across) - r) < 0.06 + 0.1 * r, gold, 0.8 * np.exp(-(phase - 4) / 2.5))
            else:  # what's still between them
                add((np.abs(across) < apart) & (y < -0.90), gold, 0.10 + 0.15 * ear.thump)
        else:
            # Ajar: the leaf rocks on its hinge with the bass, one of them on each side of it
            loop = int(clock // 16)
            lock = LOCKS[(loop * 2 + 1) % 8]
            swing = 0.5 + 0.42 * np.sin(clock * np.pi / 4) * (0.7 + 0.3 * h.level)
            add(door(lock, swing, gold, 0.30 + 0.35 * ear.thump, 0.40), gold)
            t, r = st["turn"][lock], st["reach"][lock]
            for who, (tint, off) in enumerate(((cold, -0.24), (warm, 0.24))):
                add((np.abs(t - swing * np.pi / 2 - off) * r < 0.12) & (r > 0.2), tint, 0.7 + 0.4 * push[who])
    if f.pad["meet"].pressed or st["ring"] < 2 and (calm or intro):
        lock_light(LOCKS[0], 1.0)
    rgb *= (alive * max(s.light, 0.0))
    np.clip(rgb, 0, 1, out=rgb)
