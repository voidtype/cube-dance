"""Closer: a door that needs two people. One beam is cold, one is warm, and the lock is a corner.

The two: a blue and a rose beam each start two edges away and take their own way round the frame.
In the intro every bass note lets one of them take a step, first one and then the other, and they
stop just short, so the lock corner only smoulders.
The build: each deep bass hit leans on the door. It gives by a crack, wider every time, and falls shut.
The hush: whenever this remix takes its bass away the cube goes black, apart from two white heads
waiting a hand apart at the lock. The bass comes back and the door is thrown open in one hit.
Once the first door has been open, they hold their ground instead: a cold post and a warm post, solid,
either side of the lock, through every gap in the chorus and whenever the door is shut.
The chorus: doors, quick knocks at new corners, two sheets and two balls closing in on each other,
always gold only where cold and warm overlap.
The breakdown: the two are at opposite corners. Each hit sends a shell of light from both, a little
further every time, and one rail has a gap in it that never closes.
The first drop opens one door. The second opens two, from opposite hinges, one for each of them, and
from then on everything the two do is done twice.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Closer (Zero T remix)", "artist": "", "bpm": 0, "seconds": 246}
SWATCHES = {"cold": "#0a5cff", "warm": "#ff1f58", "gold": "#ffb01c", "white": "#fff0cc"}
KNOBS = {"beams": Knob(1.0, 0.2, 1.4), "doors": Knob(1.0, 0.0, 1.4)}
PADS = {"meet": Pad("fire", "gold"), "open": Pad("hold", "white")}
FIRST = ("door", "knock", "sheet", "ajar", "door", "ball", "knock", "ajar")
SECOND = ("door", "ball", "knock", "ajar", "door", "sheet", "ball", "door")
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
    post = np.zeros((8, n), bool)  # the whole upright that each corner belongs to
    for c in range(8):
        post[c, cube.route(c & ~2, c | 2)[0]] = True
    return {"hero": Hero("bass"), "score": Score(), "way": way, "post": post, "turn": turn, "reach": reach,
            "gap": np.linalg.norm(xyz[None] - cube.corner_xyz[:, None], axis=2).astype(np.float32),
            "x": xyz[:, 0] / half, "y": xyz[:, 1] / half, "z": xyz[:, 2] / half,
            "ear": Weight(), "span": 60 / 174, **fresh()}


def fresh():
    return {"clock": 0.0, "step": np.zeros(2), "head": np.zeros(2), "who": 0, "ring": 9.0, "met": 9.0, "last": -1,
            "push": np.zeros(2), "shells": [], "base": 0}


class Weight:
    """Hears the deep bass come and go. This remix always takes it away for a bar before a big hit.

    ``mode`` is intro (none yet), build (hits that die away), full (it never lets go) or calm (as build,
    after a chorus). ``hush`` counts the beats without any. ``hit`` and ``slam`` are True for one frame.
    """

    def __init__(self):
        self.top = 0.3
        self.clear()

    def clear(self):
        self.mode, self.two = "intro", False
        self.hit = self.slam = False
        self.level = self.lean = self.hush = self.solid = self.thin = self.beats = self.peak = 0.0
        self.since, self.gap, self.after, self.hits, self.dip, self.came, self.low = 999.0, 0.0, 9.0, 0, 0.0, 99.0, 0.0

    def hear(self, audio, beats):
        self.hit = self.slam = False
        wave = audio.wave
        if beats <= 0:
            return self
        if wave is None or len(wave) < 64:
            now = 0.6 * float(audio.bass)
        else:
            mono = np.asarray(wave).mean(axis=1)
            part = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[6:25] / len(mono)
            now = float(np.sqrt(np.square(part).sum()))
        self.top = max(0.3, now, self.top * np.exp(-beats / 700))
        v = self.level = now / self.top
        self.since, self.beats, self.after = min(999.0, self.since + beats), self.beats + beats, self.after + beats
        self.hush = self.hush + beats if v < 0.14 else 0.0
        self.gap = max(self.gap, self.hush)
        self.came += beats
        self.low = self.low + beats if v < 0.24 else 0.0
        self.solid = min(6.0, self.solid + beats) if v > 0.24 else max(0.0, self.solid - 6 * beats)
        self.thin += ((v < 0.24) - self.thin) * (1 - np.exp(-beats / 6))
        self.dip = min(self.dip * np.exp(beats / 1.5) + 0.002, v)
        self.lean *= np.exp(-beats / 0.9)
        if v > 0.40 and v > 1.5 * self.dip and self.after > 0.4:
            self.hit, self.after, self.dip = True, 0.0, v
            self.lean, self.hits = 1.0, self.hits + 1
            if self.gap > 1.5:  # there was a hole before this one
                self.came = 0.0
            self.gap = 0.0
            if self.mode == "intro":
                self.mode, self.beats, self.hits, self.peak = "build", 0.0, 1, 0.0
        if self.mode in ("build", "calm"):
            harder = self.hits > 2 and now > 1.17 * self.peak > 0
            if (self.came < 0.4 and self.beats > 20 and (harder or self.beats > 57) and v > 0.40) or self.solid > 3.5:
                self.two = self.two or self.mode == "calm" and self.beats > 24
                self.mode, self.slam = "full", True
            self.peak = max(self.peak, now)
        elif self.mode == "full":
            self.slam = self.came < 0.4 and v > 0.48 and self.since > 50
            weak = 1.5 < self.came < 2.0 and self.low > 1.05
            if weak or self.thin > 0.72 or self.hush > 10:
                self.mode, self.beats, self.hits, self.peak, self.thin, self.solid = "calm", 0.0, 0, 0.0, 0.0, 0.0
        if self.slam:
            self.since = self.thin = 0.0
        return self


def beam(way, head, tail):
    """A hard-nosed beam: brightest at the head, thinning along its tail."""
    back = head - way
    return np.where((back > -0.015) & (back < tail), 1 - 0.85 * np.clip(back / tail, 0, 1), 0)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def render(f, rgb):
    st, k = f.state, f.knob
    h, w = st["hero"], st["ear"]
    s = st["score"].follow(f, h)
    ear = s.ear
    cold, warm, gold, white = (f.colour[c] for c in ("cold", "warm", "gold", "white"))
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(fresh())
        w.clear()
    alive = min(1.0, 4 * f.energy)

    # The tempo is often heard as half or two thirds of what it is, so put it back
    bpm = f.audio.bpm or 0
    true = next((bpm * m for m in (1, 2, 1.5) if 155 < bpm * m < 195), 0)
    if true:
        st["span"] += (60 / true - st["span"]) * (1 - np.exp(-f.dt / 1.5))
    beats = f.dt / st["span"]
    w.hear(f.audio, beats)
    st["clock"] += beats
    clock_was = st["clock"]
    if ear.beat and w.since > 4 and 155 < bpm < 195:
        st["clock"] += 0.15 * (round(st["clock"]) - st["clock"])
    if w.slam:
        st["base"] = 0 if st["last"] == "wait" else (st["base"] + 2 * max(1, round(clock_was / 64))) % 8
        st.update(clock=0.0, last=-1, ring=0.0, shells=[])
    if w.mode in ("build", "calm"):
        st["last"] = "wait"
    clock, st["ring"] = st["clock"], st["ring"] + beats
    st["met"] += beats
    st["push"] *= np.exp(-beats / 0.6)
    if h.note or w.hit:
        st["who"] ^= 1
        st["push"][st["who"]] = 1.0
    push = st["push"]
    if f.pad["meet"].pressed:
        st["met"] = 0.0

    def add(shape, colour, much=1.0):
        on = np.flatnonzero(shape)
        rgb[on] += (shape[on] * float(much))[:, None] * colour

    def door(lock, swing, tint, frame, spill, part=True):
        """The doorway, its leaf at this angle (0 shut, 1 flat open) and the light behind it."""
        t, r = st["turn"][lock], st["reach"][lock]
        angle = swing * np.pi / 2
        hinge = part & (r < 0.16)
        doorway = hinge | part & (t * r < 0.10)
        leaf = part & (np.abs(t - angle) * r < 0.10) & (r > 0.16)
        floor = part & (np.abs(y) > 0.90) & (t < angle) & (r > 0.16)
        add(doorway, tint, frame)
        add(leaf, white, 0.95 * (0.35 + 0.65 * min(1, 8 * swing)))
        return floor * np.float32(spill) * (1 - 0.65 * np.clip((angle - t) / 1.2, 0, 1))

    def lock_light(lock, much, age):
        d = st["gap"][lock]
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

    def thrown(lock, tint, part, angle):
        """The first beat of a drop: everything the door sweeps past, solid, with a white edge."""
        t, r = st["turn"][lock], st["reach"][lock]
        add(part & (t < angle), tint * 0.94 + white * 0.06)
        add(part & (np.abs(t - angle) * r < 0.09) & (r > 0.16), white)

    def stand(one, two, much, tints=(cold, warm)):
        """The two of them as solid posts. After the second drop they change places halfway up."""
        for at, tint, other in ((one, tints[0], tints[1]), (two, tints[1], tints[0])):
            on = st["post"][at]
            add(on & (y > 0) if second else on, tint, much)
            if second:
                add(on & (y <= 0), other, much)

    second, scene = w.two, ""
    slam = w.mode == "full" and w.since < 2.0
    # In a chorus a bass note may just be short: wait a little longer before calling it a hush
    hush = w.hush > (1.2 if w.mode == "full" else 0.5) and w.mode != "intro" and w.hush < 10
    if hush and not slam:
        # The bass is gone: black, and the two of them a hand apart at the lock where the door will be
        lock = LOCKS[0]
        close = 1.45 + 0.03 * min(w.hush, 7)
        if w.mode == "full":
            stand(lock ^ 4, lock ^ 1, 0.70 * k["beams"])
        for who, tint in enumerate((cold, warm)):
            d = st["way"][lock, who] - close
            add(np.abs(d) < 0.05, white, 0.9)
            add((d <= -0.05) & (d > -0.22), tint, 0.8)
    elif w.mode == "calm":
        # Opposite corners. Every hit sends a shell from both, further each time, and they die just short.
        far = min(1.0, w.beats / 56)
        lock = LOCKS[int(clock // 16) % 8]
        if w.hit:
            st["shells"] = [*st["shells"][-2:], [lock, 0.0]]
        for shell in st["shells"]:
            shell[1] += beats
            r = (1.35 + 0.85 * far) * (1 - np.exp(-shell[1] / 1.6))
            fade = float(np.exp(-shell[1] / 3.5))
            for at, tint in ((shell[0], cold), (shell[0] ^ 7, warm)):
                d = st["gap"][at]
                add(np.abs(d - r) < 0.07, tint * 0.75 + white * 0.25, 1.1 * fade)
                add((d < r) & (d > r - 0.30), tint, 0.40 * fade)
        # One rail between them. The gap narrows with the bass and never closes.
        turn = int(clock // 16) % 4
        u, over = (x, z) if turn % 2 else (z, x)
        rail = (np.abs(y) > 0.90) & (over * (1 if turn < 2 else -1) * np.sign(y) > 0.90)
        gap = 0.62 - (0.22 + 0.25 * far) * w.lean
        for sign, tint, who in ((-1, cold, 0), (1, warm, 1)):
            add(rail & (u * sign > gap), tint, 0.25 + 0.5 * push[who])
            add(rail & (np.abs(u * sign - gap) < 0.05), white, 0.9)
    elif w.mode == "build":
        # The bass leans on the door: it gives by a crack, more each time, and falls shut again
        far = min(1.0, w.beats / 60)
        lock = LOCKS[1 + int(w.beats // 16) % 4]
        lean = w.lean
        add(door(lock, (0.12 + 0.30 * far) * lean, cold * (1 - st["who"]) + warm * st["who"], 0.05 + 0.40 * lean, 0.9 * lean), gold)
        pair(lock ^ 5, np.array([1.0 + 0.6 * far * (1 - 0.5 * push[1]), 1.0 + 0.6 * far * (1 - 0.5 * push[0])]), 0.35, 0.45)
    elif w.mode == "intro":
        # Turns: a note moves one of them. They wait for each other just outside the lock.
        block = int(clock // 32)
        lock = LOCKS[block % 8]
        if block != st["last"]:
            st["last"], st["step"], st["head"] = block, np.zeros(2), np.zeros(2)
        if h.note:
            me = st["who"]
            st["step"][me] = min(1.72, st["step"][me] + 0.22)
            if st["step"].min() > 1.7:  # so close. Both fall back.
                st["step"][:] = 0.35
        st["head"] += (st["step"] - st["head"]) * (1 - np.exp(-beats / 0.22))
        pair(lock, st["head"], 0.45, 0.85)
        near = float(np.clip(st["head"].min() - 1.0, 0, 1))
        add(st["gap"][lock] < 0.30, gold, 0.04 + 0.5 * near * ear.thump)
    elif slam:
        # Thrown open. One door: a gold wedge. Two: a cold one above and a warm one below, turning apart.
        u = w.since / 2
        angle = 0.95 * (1 - ease(u) * 0.75)
        lock = LOCKS[(st["base"] * 2) % 8]
        if second:
            thrown(lock, cold, y > 0, angle)
            thrown(lock ^ 5, warm, y < 0, angle)
            add(st["reach"][lock] < 0.16, gold)
            add(st["reach"][lock ^ 5] < 0.16, gold)
        else:
            thrown(lock, gold, np.ones(len(x), bool), angle)
        lock_light(lock, 1.0, st["ring"])
    else:
        number = (st["base"] + int(clock // 32)) % 8
        scene = (SECOND if second else FIRST)[number]
        twice = (0, 7) if second else (0,)
        if scene == "door":
            # Two beats to get there, the lock clicks, six beats of door
            loop, phase = int(clock // 8), clock % 8
            lock = LOCKS[(loop + st["base"] * 2) % 8]
            opening = clock < 8
            went = phase - 2
            if went >= 0 and st["last"] != ("door", loop):
                st["last"], st["ring"] = ("door", loop), 0.0 if not opening else 9.0
            swing = sum(ease((went - i) / 0.4) for i in range(4)) / 4 * (0.94 if not second else 0.80) if went > 0 else 0.0
            if opening:
                swing = 0.16 + 0.82 * swing
            if f.pad["open"].held:
                swing = 1.0
            frame = (0.75 if went >= 0 else 0.10) * (0.60 + 0.40 * w.lean) * k["doors"]
            glow = (0.45 + 0.35 * w.lean) * k["doors"]
            one = door(lock, swing, cold if second else gold, frame, glow)
            if second:
                two = door(lock ^ 5, swing, warm, frame, glow)
                both = np.minimum(one, two)
                add(one - both, cold)
                add(two - both, warm)
                add(both, gold, 1.8)
            else:
                add(one, gold)
            if went < 0:
                stand(lock ^ 4, lock ^ 1, (0.55 + 0.25 * w.lean) * k["beams"])
                pair(lock, np.full(2, 0.15 + 1.85 * (phase / 2) ** 1.3), 1.1, k["beams"])
            elif not opening:
                lock_light(lock, 1.0, st["ring"])
        elif scene == "knock":
            # Quick knocks: a new corner every four beats, the late one always just makes it
            loop, phase = int(clock // 4), clock % 4
            lock = LOCKS[(loop * 3) % 8]
            if phase >= 2 and st["last"] != ("knock", loop):
                st["last"], st["ring"] = ("knock", loop), 0.0
            u, late = phase / 2, loop % 2
            stand(lock ^ 4, lock ^ 1, (0.55 + 0.25 * w.lean) * k["beams"])
            for flip in twice:
                at = lock ^ flip
                if u < 1:
                    heads = np.array([2 * ease(u * 1.35), 2 * u**2.2])
                    pair(at, heads[::-1] if late else heads, 1.5, k["beams"])
                else:
                    lock_light(at, 1.0, st["ring"])
                    if not second:  # and the door in that corner shows its outline
                        door(at, 0.0, gold, 0.65 * (1 - 0.7 * (u - 1)), 0.0)
                    for who, tint in enumerate((cold, warm)):  # both beams soak into the lock
                        way = st["way"][at, who]
                        add((way > 2 * (u - 1)) & (way <= 2), tint, 0.75 * (0.5 + push[who]))
        elif scene == "sheet":
            # Closer: two upright sheets from opposite sides. Where they touch it goes gold.
            loop, phase = int(clock // 8), clock % 8
            across = x if loop % 2 else z
            apart = 0.86 * (1 - ease(phase / 4)) if phase < 4 else 0.86 * ease((phase - 5) / 3)
            if phase >= 4 and st["last"] != ("sheet", loop):
                st["last"], st["ring"] = ("sheet", loop), 0.0
            wide = 0.12 + 0.08 * w.lean
            a, b = np.abs(across - apart) < wide, np.abs(across + apart) < wide
            if second:  # above, the same two change places
                a, b = np.where(y > 0, b, a), np.where(y > 0, a, b)
            add(a & ~b, cold, 0.8 + 0.4 * push[0])
            add(b & ~a, warm, 0.8 + 0.4 * push[1])
            add(a & b, white * 0.4 + gold * 0.6)
            # Each comes from a post of its own, and both posts turn gold when they meet
            stand(5, 0, (0.55 + 0.25 * w.lean) * k["beams"], (gold, gold) if phase >= 4 else (cold, warm))
            if phase >= 4:  # the gold runs out both ways from where they met
                r = 0.28 * (phase - 4)
                add(np.abs(np.abs(across) - r) < 0.06 + 0.1 * r, gold, np.exp(-(phase - 4) / 2.5))
            else:  # what's still between them
                add((np.abs(across) < apart) & (y < -0.90), gold, 0.15 + 0.35 * w.lean)
        elif scene == "ball":
            # Two balls at the ends of a post grow a step each beat until they cut into each other, gold
            loop, phase = int(clock // 8), clock % 8
            lock = LOCKS[(loop + 2) % 8]
            step = int(phase) + ease((phase % 1) / 0.35)
            size = 0.40 + 0.26 * min(step, 5) if phase < 6 else 1.70 * (1 - ease((phase - 6) / 2)) + 0.2
            size += 0.10 * w.lean
            if not second:  # the posts either side stand by until there are two pairs of balls
                stand(lock ^ 4, lock ^ 1, (0.50 + 0.25 * w.lean) * k["beams"])
            for flip in ((0, 5) if second else (0,)):
                one, two = st["gap"][lock ^ flip], st["gap"][lock ^ flip ^ 2]
                a, b = one < size, two < size
                for d, only, tint, who in ((one, a & ~b, cold, 0), (two, b & ~a, warm, 1)):
                    add(only, tint, 0.45 + 0.4 * push[who])
                    add(only & (d > size - 0.10), white, 0.8)
                add(a & b, gold)
        else:
            # Ajar: the leaf rocks on its hinge with the bass, one of them on each side of it
            loop = int(clock // 16)
            lock = LOCKS[(loop * 2 + 1 + st["base"]) % 8]
            swing = 0.5 + 0.42 * np.sin(clock * np.pi / 4) * (0.7 + 0.3 * h.level)
            for flip in ((0, 5) if second else (0,)):  # two of them: one above, one below, out of step
                at, part = lock ^ flip, (y > 0) == (flip == 0) if second else True
                swing = 1 - swing if flip else swing
                t, r = st["turn"][at], st["reach"][at]
                spill = door(at, swing, gold, 0.30 + 0.45 * w.lean, 0.70, part)
                add(spill * (t > swing * np.pi / 2 - 0.45), gold)  # a strip of light that follows the leaf
                for who, (tint, off) in enumerate(((cold, -0.24), (warm, 0.24))):
                    add(part & (np.abs(t - swing * np.pi / 2 - off) * r < 0.12) & (r > 0.2), tint, 0.7 + 0.4 * push[who])
    # Both pads work in every section
    if f.pad["open"].held and scene != "door":
        add(door(LOCKS[0], 1.0, gold, 0.75 * k["doors"], 0.6 * k["doors"]), gold)
    if st["met"] < 2:
        lock_light(LOCKS[0], 1.0, st["met"])
    rgb *= alive * max(s.light, 0.0)
    np.clip(rgb, 0, 1, out=rgb)
