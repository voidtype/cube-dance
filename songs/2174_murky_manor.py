"""Dust sheets in a shut-up house. Four tall lumps stand in the dark under grey-white drapes, one of
them breathing, while a sickly candle is carried round the front of the frame. When the bass lands every
sheet is whisked up to the ceiling and there's nobody underneath: only bottle-green footprints, a huge
left foot and right foot stamping on the floor and bare prints walking up the posts. The bass tugs the
hem of the cloth. Then the sheets fly tilted through the room, fall and are snatched up again, and at
last hang torn in two halves that seesaw. Later drops have the candle caught in the cloth.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 - Murky Manor", "artist": "", "bpm": 127, "seconds": 305}
SWATCHES = {"linen": "#cdd6e2", "shade": "#5a6788", "candle": "#ffb01e", "bottle": "#00b04a", "wet": "#0a5a3c"}


class Weight:
    """How heavy the low end is against the heaviest it gets, and the moment it lands."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.top, self.peak, self.past, self.full = 0.8, 0.0, 0.0, 0.0
        self.since, self.clock, self.drops, self.landed = 99.0, 0.0, 0, False

    def hear(self, f, s):
        dt, wave = f.dt, f.audio.wave
        if f.discontinuity:
            self.clear()
        now = f.audio.bass * 0.6
        if wave is not None and len(wave) >= 32:
            total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(total) // 16
            now = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.top = max(now, 0.8, self.top * np.exp(-dt / 300))
        now /= self.top
        beats = dt / s.span
        self.since += beats
        self.clock += beats
        if s.ear.beat:
            self.clock += 0.5 * (round(self.clock) - self.clock)
        self.landed = now > 0.45 and now > 1.55 * self.past and self.since > 14
        if self.landed:
            self.since, self.clock = 0.0, 0.0
            self.drops += 1
        self.peak = max(now, self.peak * np.exp(-dt / 0.6))
        self.past += (self.peak - self.past) * (1 - np.exp(-dt / 2.5))
        goal = float(np.clip((self.peak - 0.25) / 0.4, 0, 1))
        self.full += (goal - self.full) * (1 - np.exp(-dt / (0.03 if goal > self.full else 0.25)))
        return self


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    x, y, z = at.x, at.y, at.z
    fold = 0.5 + 0.5 * np.sin(9.0 * x + 1.5 * np.sin(3 * z)) * np.cos(7.0 * z + 0.8 * np.sin(4 * x))
    stand = np.select([(x < 0) & (z > 0), (x > 0) & (z > 0), (x < 0) & (z < 0)], [0.55, 0.05, 0.25], -0.15)
    lean = np.minimum(np.abs(x), np.abs(z))  # 1 at a post, 0 in the middle of a rail
    outer = np.abs(x) > 0.86
    pleat = np.clip((fold - 0.54) * 7, 0, 1) * (0.5 + 0.5 * fold)  # hard folds with dark between them
    pleat, stand, lean = (v.astype(np.float32) for v in (pleat, stand, lean))
    # every place a bare foot can land: height, left or right foot, which post
    prints = {}
    tall, side = (np.abs(x) > 0.68) & (np.abs(z) > 0.68), np.where(z > 0, x, -x)
    for n in range(6):
        for foot in (0, 1):
            for post in (-1, 0, 1):  # 0 is both
                here = tall & (np.abs(y + 0.62 - 0.24 * n) < 0.15) & (outer == bool(foot)) & (side * post >= 0)
                prints[n, foot, post] = np.flatnonzero(here)
    return {"places": prints, "hero": Hero("bass", 90, 260), "score": Score(fade=False), "weight": Weight(), "at": at,
            "fold": pleat, "stand": stand, "lean": lean, "outer": outer,
            "breather": (x > 0) & (z > 0), "floor": np.clip((-0.68 - y) * 20, 0, 1),
            "swell": (0.10 * np.sin(9 * x + 5 * z) - 1.0 * (1 - lean)).astype(np.float32),  # sagging between the lumps
            "tall": (np.abs(x) > 0.68) & (np.abs(z) > 0.68),
            "side": np.where(z > 0, x, -x),  # the same picture on the front and the back
            "prints": [], "step": -1, "stomp": 0.0, "foot": 1, "tug": 0.0, "crease": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    w = st["weight"].hear(f, s)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, side = at.x, at.y, at.z, st["side"]
    if f.discontinuity:
        st["prints"].clear()
    full, clock = w.full, w.clock
    alive = min(1.0, 4 * f.energy)
    scene = int(clock // 32) % 4 if w.since < 900 else 0

    def add(colour, amount):
        rgb[:] += np.multiply.outer(amount.astype(np.float32), colour)

    # --- the shut-up room: draped figures and a candle ------------------------------
    calm = (1 - full) * alive
    if calm > 0.02:
        breath = 0.5 - 0.5 * np.cos(np.pi * clock / 4)  # in for four beats, out for four
        height = st["stand"] + np.where(st["breather"], 0.55 * breath, 0.05 * np.sin(np.pi * clock / 8))
        height = height + st["swell"]
        body = np.clip((height - y) * 14, 0, 1)
        brow = np.clip(1.4 - np.abs(height - y) / 0.10, 0, 1) * st["tall"]
        add(c["shade"], body * st["fold"] * 0.42 * calm)
        add(c["linen"], (body * st["fold"] ** 3 * 0.18 + brow * 0.50) * calm)
        # carried round the front of the frame, one side in eight beats
        way = (clock / 8) % 4
        leg, go = int(way), 2 * (way % 1) - 1
        cx, cy = ((go, -0.85), (0.85, go), (-go, 0.85), (-0.85, -go))[leg]
        gap = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (0.8 * (z - 0.86)) ** 2)
        flicker = 0.85 + 0.15 * np.sin(5.1 * clock) * np.sin(8.3 * clock)
        add(c["candle"], (np.clip(1 - gap / 0.85, 0, 1) ** 1.5 * 0.75 + np.clip(2 - gap / 0.13, 0, 1)) * flicker * calm)
        # any note in the dark stirs the pelmet of cloth along the front of the ceiling
        stir = np.clip(1.3 - np.abs(np.abs(x) - 0.9 * h.pitch) / 0.22, 0, 1) * (y > 0.68) * (z > 0.68)
        add(c["linen"], stir * h.shine * 0.45 * calm)

    # --- the sheets go up ----------------------------------------------------------
    st["tug"] += (h.level - st["tug"]) * (1 - np.exp(-f.dt / 0.07))
    st["crease"] += beats
    if ear.snap and st["crease"] > 0.8:
        st["crease"] = 0.0
    if full > 0.02:
        ripple = 0.13 * np.sin(5 * x + np.pi * clock / 2) + 0.10 * np.sin(6 * z - np.pi * clock / 2)
        tug = st["tug"]
        if scene == 0:  # bunched on the ceiling, the bass pulling the hem down
            hem, thick = 0.58 + ripple - 0.75 * tug * (0.5 + 0.5 * np.cos(3.2 * x + np.pi * clock / 4)), 3.0
        elif scene == 1:  # one sheet flying round the room, tilted
            turn = np.pi * clock / 4
            hem, thick = -0.30 + 0.75 * (x * np.cos(turn) + z * np.sin(turn)) + 0.6 * ripple, 0.45 + 0.45 * tug
        elif scene == 2:  # falls for three beats, snatched up on the fourth
            fall = clock % 4
            drop = 1.5 * (min(fall, 3.0) / 3) ** 1.6 * (1 - np.clip((fall - 3) * 2.2, 0, 1))
            hem, thick = 0.55 - drop + ripple, 0.65 + 0.3 * tug
        else:  # torn in two, one half up while the other comes down
            see = np.cos(np.pi * clock / 2)
            see = np.sign(see) * np.abs(see) ** 0.4
            hem, thick = -0.05 + 0.62 * see * np.tanh(9 * side) + 0.5 * ripple, 0.50 + 0.45 * tug
        up = float(np.clip(w.since / 0.9, 0, 1)) ** 0.7  # the whisk itself, floor to ceiling in under a beat
        hem = hem * up - 1.15 * (1 - up)
        cloth = np.clip((y - hem) * 16, 0, 1) * np.clip((hem + thick - y) * 16, 0, 1)
        edge = np.clip(1.5 - np.abs(y - hem - 0.05) / 0.09, 0, 1)
        kick = 0.75 + 0.25 * ear.thump
        add(c["shade"], cloth * st["fold"] * 0.50 * full)
        add(c["linen"], cloth * st["fold"] ** 2 * (0.72 * kick) * full + edge * 0.85 * full)
        if st["crease"] < 1.2:  # a snare cracks the cloth from the middle outward
            crack = np.clip(1.5 - np.abs(np.abs(x) - 1.1 * st["crease"] / 0.8) / 0.16, 0, 1)
            add(c["linen"], crack * cloth * (1 - st["crease"] / 1.2) * full)
        if w.drops >= 2:  # the candle has been left inside the sheets
            cx = np.sin(np.pi * clock / 8)
            glow = np.clip(1.2 - np.abs(side - cx) / 0.55, 0, 1) * np.maximum(cloth, 0.8 * edge) * full
            add(c["candle"], 0.6 * glow)

    # --- nobody underneath: a left foot, a right foot, and prints going up the posts ------
    step = int(clock)
    if step != st["step"]:
        st["step"] = step
        if full > 0.4:
            st["foot"], st["stomp"] = -st["foot"], 1.0
            n = step % 6
            st["prints"] = st["prints"][-6:] + [[0.0, n, step % 2, 1 if step // 6 % 2 else -1]]
    st["stomp"] *= np.exp(-beats / 0.55)
    if full > 0.02:
        foot = np.clip(0.5 + 12 * (st["foot"] * side - 0.04), 0, 1) * st["floor"]
        add(c["bottle"], foot * (0.03 + 1.10 * st["stomp"]) * full)
        add(c["wet"], st["floor"] * 0.20 * full)
    for one in st["prints"]:
        one[0] += beats
        left = np.exp(-one[0] / 1.8) * max(full, 0.25)
        if left < 0.04:
            continue
        mark = st["places"][one[1], one[2], one[3] if w.drops < 2 else 0]  # later there are two of them
        rgb[mark] = rgb[mark] * (1 - 0.85 * min(1, 1.5 * left)) + c["bottle"] * (left * 1.25)
