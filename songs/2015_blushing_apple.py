"""An apple blushing over ten slow minutes. One big green globe hangs in the cube: you only see it
where the frame cuts it, so the middles of the rails glow and the corners stay black, and only the
side the sun can reach is lit. Every breath of the sax sends a hot ring out from the sunny spot and
pushes the red a little further. Three leaves lie across the skin and cast hard shadows. The kick
bounces the whole globe.
When the bass drains away the globe dims to an ember. The moment the weight comes back the leaves fall off, the
apple rolls over, and the pale patches they left turn out to be two eyes on the top corners and a grin along the
bottom rail. The face rocks from side to side, chews and winks at the crowd. Every landing after that is its own:
a bite straight out of the front, then a face on every side turning a quarter each bar, then the face asleep while the
music rests, then wide awake with its mouth open, singing with the kick.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "549845_Man_With_The_Red_Face_Original_Club_Mix", "artist": "", "bpm": 127.0, "seconds": 635}
SWATCHES = {"green": "#4fc414", "red": "#f01010", "hot": "#ff7a1a", "pale": "#ffd670", "leaf": "#0f8f3a"}

SUN = np.array([0.38, 0.40, 0.84], np.float32)
LEAVES = ((0.75, 0.95, 0.8, 0.5), (-0.9, 0.25, 1.0, 1.2), (0.35, -0.95, 1.0, 0.2))   # where, and which way they lie
BITES = ((1, 1, 1), (0, -1, 1), (-1, 0, 1), (1, 0, -1), (0, 1, 1), (1, -1, 0), (-1, 1, 0), (1, 0, 1))


# What each landing brings, in turn, eight bars at a time: 0 the face, 1 eaten, 2 blushing again, 3 a face on every
# side, 4 asleep, 5 singing
ACTS = ((0, 0, 2, 0, 2), (1, 0, 3, 2), (3, 1, 0, 2), (4,), (5, 0, 1, 2), (1, 5, 3, 0, 2))


class Landing:
    """Hears weight land: a jump in the bass (``big``) or only in the loudness, or a slow swell that has
    climbed well clear of the quietest point of a rest.

    The song's own sudden steps are often not a breakdown and a drop, so this listens for the step itself.
    """

    def __init__(self, jump=1.8, share=0.6, stir=1.8, rest=999, back=0.5, gap=16, floor=0.1, swell=1.9):
        self.want = (jump, share, stir, rest, back, gap, floor, swell)
        self.clear()

    def clear(self):
        self.now, self.usual, self.top = np.zeros(2), np.zeros(2), np.full(2, 1e-3)
        self.heard = self.quiet = self.was = self.beats = 0.0
        self.even, self.least = 0.0, 9.0
        self.since, self.count, self.hit, self.big = 999.0, 0, False, False

    def hear(self, f, beats):
        jump, share, stir, rest, back, gap, floor, swell = self.want
        if f.discontinuity:
            self.clear()
        dt, wave, self.hit = f.dt, f.audio.wave, False
        if dt <= 0:
            return self
        new = np.array([f.audio.bass, f.energy]) * 0.4
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            total = np.cumsum(mono)
            new = np.sqrt([np.square((total[16:] - total[:-16]) / 16).mean(), np.square(mono).mean()])
        self.heard += dt
        self.beats += beats
        self.since = min(999.0, self.since + beats)
        self.now = np.maximum(np.minimum(new, self.now + (new - self.now) * (1 - np.exp(-dt / 0.03))), self.now * np.exp(-dt / 0.5))
        if self.heard < 2:
            self.usual = self.now.copy()
        low, loud = self.now
        self.even += (low - self.even) * (1 - np.exp(-beats / 1.0))
        big = low > floor and (low > share * self.top[0] and low > jump * self.usual[0] or self.quiet > rest and self.even > max(swell * self.least, 0.3 * self.top[0]))
        again = 1 < self.since < gap and low > 1.7 * self.was and big       # that was only the pick-up
        if self.heard > 2 and (self.since > gap and (big or loud > max(0.03, stir * self.usual[1])) or again):
            self.hit, self.big, self.since, self.was = True, bool(big), 0.0, low
            self.count += 1
        self.quiet = 0.0 if low > back * self.top[0] or self.hit else self.quiet + beats
        self.least = min(self.least, self.even) if self.quiet > 4 else 9.0
        if self.since < 4:
            self.was = max(self.was, low)
        self.usual = self.usual + (self.now - self.usual) * (1 - np.exp(-dt / 2.5))
        self.top = np.maximum(self.top * np.exp(-dt / 300), self.usual)
        return self


def setup(cube):
    p = cube.xyz.astype(np.float32)
    far = np.linalg.norm(p, axis=1)
    n = p / far[:, None]
    leaves = []
    for x, y, z, lie in LEAVES:
        c = np.array([x, y, z], np.float32)
        c /= np.linalg.norm(c)
        side = np.cross(c, [0, 1, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, c)
        long, wide = side * np.cos(lie) + up * np.sin(lie), up * np.cos(lie) - side * np.sin(lie)
        leaves.append((c, long.astype(np.float32), wide.astype(np.float32)))
    bites = [np.array(b, np.float32) * 1.25 for b in BITES]
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "p": p, "n": n, "sun": n @ (SUN / np.linalg.norm(SUN)),
            "leaves": leaves, "bites": [np.linalg.norm(p - b, axis=1) for b in bites],
            "streak": 0.06 + 0.94 * (np.sin(np.arctan2(n[:, 2], n[:, 0]) * 34 + 1.2 * cube.rng.random(cube.n)) > -0.25),
            "ripe": 0.0, "rings": [], "kick": 0.0, "sax": 0.0, "clock": 0.0, "t": 0.0, "yaw": 0.0, "to": 0.0,
            "land": Landing(2.2, 0.75, 1.8, rest=12, back=0.6, gap=16, swell=1.7), "dim": 0.0, "landed": 0}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c, dt, p = f.state, f.colour, f.dt, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(rings=[], ripe=0.0, clock=0.0, yaw=0.0, to=0.0, dim=0.0, landed=0)
    alive = min(1.0, 4 * f.energy)
    st["t"] += beats
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 0.3)
    land = st["land"].hear(f, beats)
    if land.hit and land.beats > 8:
        st["landed"] += 1
        st.update(clock=0.0, yaw=0.0, to=0.0)
    st["sax"] = max(h.level if h.on else 0.0, st["sax"] * np.exp(-beats / 0.5))
    if h.note:
        st["ripe"] = min(1.0, st["ripe"] + 0.0011)
        st["rings"] = st["rings"][-5:] + [[0.0, h.pitch]]
    for r in st["rings"]:
        r[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < 2.2]
    t, drops, sax = st["clock"], st["landed"], st["sax"]
    since = land.since if drops else 999.0
    calm = np.clip((s.calm - 2) / 6, 0, 1) * (1 - ear.drive)       # the beat coming back lights it at once
    if drops:
        acts = ACTS[(drops - 1) % len(ACTS)]
        act = acts[int(since // 32) % len(acts)]
    else:
        act = 1 if s.drive > 0.5 and s.opened // 32 % 4 == 3 else -1      # a long groove: someone has a nibble
    faces, eaten = act in (0, 3, 4, 5), act == 1
    low = float(np.clip((land.quiet - 4) / 8, 0, 1)) * (since > 24)       # the bass has gone: down to an ember
    st["dim"] += (low - st["dim"]) * (1 - np.exp(-beats / (2.0 if low > st["dim"] else 0.05)))
    ember = 1 - (0.40 if act == 4 else 0.55 if faces else 0.72) * st["dim"]
    pop = float(np.exp(-since / 6))                                       # full strength as it lands

    # The globe. It bounces on the kick and swells with the sax.
    hop = 0.16 * st["kick"] * s.drive
    q = p - np.array([0, hop, 0], np.float32)
    far = np.sqrt(np.einsum("ij,ij->i", q, q))
    size = (2.00 + 0.10 * sax + 0.05 * np.sin(st["t"] * 0.39)) * (1 + 0.04 * (f.size - 1))
    globe = np.clip((size - far) / 0.03 + 0.5, 0, 1)
    sun, streak = st["sun"], st["streak"]

    if not faces and not eaten:
        lit = np.clip((sun + 0.02) / 0.05, 0, 1)                    # the shaded side is black
        edge = 0.97 - 0.95 * max(st["ripe"], 0.55 * (drops > 0)) - 0.10 * sax
        red = np.clip((sun - edge) / 0.04, 0, 1) * lit
        line = np.exp(-np.square((sun - edge) / 0.035)) * lit       # where the blush has got to
        shade = np.ones(len(p), np.float32)
        rim = np.zeros(len(p), np.float32)
        for i, (at, long, wide) in enumerate(st["leaves"]):
            sway = 0.10 * np.sin(st["t"] * np.pi / 8 + 2 * i)
            u, v = st["n"] @ long, st["n"] @ wide + sway
            leaf = np.abs(v) / np.maximum(0.19 * (1 - np.square(u / 0.62)), 1e-3)
            on = (st["n"] @ at > 0) & (np.abs(u) < 0.62)
            shade[on & (leaf < 1)] = 0.0
            rim += on * ((leaf < 1.25) & (leaf > 0.9) | (np.abs(v) < 0.025) & (leaf < 1))
        green = (0.80 + 0.30 * st["kick"] * s.drive - 0.55 * calm) * lit * (1 - red) * streak
        body = c["green"] * (green * shade)[:, None] + c["red"] * (red * shade * (0.75 + 0.38 * sax + 0.2 * st["kick"] * s.drive) * (1 - 0.6 * calm) * streak)[:, None]
        hot = 0.8 * line * shade * (0.4 + sax)
        for age, pitch in st["rings"]:                              # each note runs out from the sunny spot
            where = 1.0 - age * (0.75 + 0.35 * pitch)
            if where > edge - 0.12:
                hot += np.clip(1.5 - np.abs(sun - where) / 0.035, 0, 1) * np.exp(-age / 1.1) * 1.1 * (0.35 + 0.65 * shade)
        body += c["hot"] * np.minimum(hot, 1.3)[:, None]
        body += c["leaf"] * (np.minimum(rim, 1) * lit * 0.5)[:, None]
        rgb += body * (globe * alive)[:, None]

    elif faces:
        way = 1 if drops % 2 else -1
        if act in (0, 5) and t < 1.5 and since < 2:                     # right round, face over the top
            spin = turned(p, 0.0, way * 2 * np.pi * (1 - ease(t / 1.5)) * 0.25, 0.0)
        else:
            if act != 3:
                st["to"] = 0.07 * way * (1 if t % 8 < 4 else -1)      # rocks, always facing the crowd
            elif ear.beat and ear.beats % 4 == 0:
                st["to"] += way * np.pi / 2
            st["yaw"] += (st["to"] - st["yaw"]) * (1 - np.exp(-beats / 0.35))
            tilt = 0.05 * np.sin(np.pi * t / 2)
            spin = turned(p, st["yaw"], 2 * np.pi * ease((t % 16 - 12) / 4) * (act == 3), tilt)
        x, z = spin[:, 0], spin[:, 2]
        front, along = np.abs(z), x * np.sign(z)
        if act == 3:                                              # a face on every side
            side = np.abs(x) > front
            front, along = np.where(side, np.abs(x), front), np.where(side, -z * np.sign(x), along)
        m = np.maximum(np.abs(spin).max(axis=1), 1e-3)
        on = front > 0.45 * m
        d = np.maximum(front, 1e-3)
        u, v = along / d, spin[:, 1] / d
        wink = np.clip(3 * abs((t % 8) - 7.4) - 0.6, 0.12, 1)        # the left eye shuts for a moment
        left = np.hypot(u + 0.86, (v - 0.84) / wink)
        right = np.hypot(u - 0.86, v - 0.84)
        look = 0.14 * np.sin(np.pi * t / 4)
        open_ = 0.55 if act == 5 else 0.42 + 0.10 * pop
        eyes = on & ((left < open_) | (right < open_))
        pupil = (np.hypot(u + 0.86 - look, v - 0.82) < 0.12) | (np.hypot(u - 0.86 - look, v - 0.82) < 0.12)
        chew = 0.15 + 0.12 * st["kick"] + 0.10 * sax
        grin = on & (np.abs(v - (-0.98 + 0.62 * u * u)) < chew) & (np.abs(u) < 1.12) & (v < -0.2)
        if act == 4:                                                # lids down, a slow breath through a small mouth
            breath = 0.5 + 0.5 * np.sin(np.pi * t / 4)
            eyes = on & (np.abs(v - 0.90) < 0.10) & (np.abs(np.abs(u) - 0.80) < 0.42)
            pupil = np.zeros(len(p), bool)
            grin = on & (np.hypot(u, v + 0.95) < 0.22 + 0.16 * breath)
        elif act == 5:                                              # singing: the mouth jumps open on the kick
            mouth = np.hypot(0.8 * u, v + 0.95)
            wide = 0.45 + 0.30 * st["kick"] + 0.15 * sax
            grin = on & (mouth < wide) & ((mouth > wide - 0.28) | (v < -1.0))
        gap = grin & (np.abs(u * 4 % 1 - 0.5) > 0.44)                # teeth
        pale = (eyes & ~pupil | grin & ~gap)
        skin = globe * np.clip((sun + 0.02) / 0.05, 0, 1) * streak * (0.42 + 0.40 * st["kick"] + 0.2 * sax + 0.5 * pop) * (0.4 if act == 4 else 1.0) * ~(eyes | grin)
        rgb += c["red"] * (skin * alive)[:, None]
        rgb += c["pale"] * (pale * alive * (0.95 + 0.25 * st["kick"]))[:, None]

    else:                                                           # eaten, a bite every four beats
        got = t % 32
        chomp = np.exp(-(got % 4) / 0.8)                            # the whole apple jumps at every bite
        flesh, gone = np.zeros(len(p), np.float32), np.zeros(len(p), bool)
        for k, near in enumerate(st["bites"]):
            age = got - 4 * k
            if age < 0:
                break
            r = (0.78 + 0.30 * (k == 0)) * min(1.0, age * 5 + 0.5)
            gone |= near < r
            flesh = np.maximum(flesh, (np.abs(near - r - 0.05) < 0.055 + 0.07 * np.exp(-age)) * (0.70 + 0.60 * np.exp(-age / 1.5)))
        turn = np.clip((st["n"][:, 2] + 0.55 + 0.4 * np.sin(st["t"] * np.pi / 8)) / 0.1, 0.15, 1)
        skin = globe * ~gone * streak * turn * (0.50 + 0.30 * st["kick"] + 0.25 * sax + 0.35 * chomp + 0.4 * pop)
        big = far < size + 0.25
        rgb += c["red"] * (skin * alive * (flesh < 0.1))[:, None] + c["pale"] * (flesh * big * alive)[:, None]

    # The leaves that came off, tumbling to the floor and out of sight
    if since < 3 and drops == 1:
        for i, (at, long, wide) in enumerate(st["leaves"]):
            there = at * 1.6 + np.array([0, 0.3 - 0.55 * since**2, 0], np.float32)
            d = p - there
            spin = since * 2.5 + i
            a = d @ (long * np.cos(spin) + wide * np.sin(spin)).astype(np.float32)
            gapv = np.einsum("ij,ij->i", d, d)
            on = (gapv < 0.30) & (gapv - a * a < 0.10)
            rgb[on] = c["leaf"] * 1.2
    rgb *= ember
