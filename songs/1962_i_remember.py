"""A dance written down so it isn't lost. The front posts are the lines of a dance score: chalk-blue
blocks and triangles climb them, left foot, right foot, one per step, and long signs for slow steps.
In the breakdown the page stands still and one warm apricot limb slowly remembers a gesture, moved by the
chords. At the drop the page slides off sideways and there's the dancer: four hard apricot limbs
that leap to a new pose on every beat. Later she turns with a partner, dances and writes at once, and
is answered from the sides of the room in rose.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "1709468_I_Remember_Original_Mix", "artist": "", "bpm": 128, "seconds": 593}
SWATCHES = {"chalk": "#6fb4ff", "ink": "#1c3f9e", "apricot": "#ff8a2e", "skin": "#ffd2a0", "rose": "#ff3f6e"}
# Where the two arms and two legs point, in turns from the dancer's left hand side (0.25 is up)
POSES = np.array([(0.12, 0.38, 0.64, 0.86), (0.25, 0.44, 0.70, 0.94), (0.06, 0.25, 0.56, 0.80), (0.00, 0.50, 0.68, 0.82),
                  (0.12, 0.19, 0.60, 0.76), (0.31, 0.38, 0.74, 0.90), (0.20, 0.30, 0.62, 0.88), (0.04, 0.46, 0.72, 0.78)])


class Weight:
    """How heavy the low end is against the heaviest it gets, and the moment it lands."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.top, self.peak, self.past, self.full = 0.8, 0.0, 0.0, 0.0
        self.since, self.clock, self.drops, self.landed = 0.0, 0.0, 0, False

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
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    side = np.where(z > 0, x, -x)
    post = (np.abs(x) > 0.68) & (np.abs(z) > 0.68)
    # The score, 32 beats long. Rows are the left and right line; 0 rest, 1 block, 2 triangle, 3 long, 4 long's end
    left = [1, 0, 1, 0, 1, 0, 2, 0, 3, 3, 4, 0, 1, 0, 2, 0, 1, 0, 1, 1, 0, 0, 2, 0, 3, 3, 3, 4, 0, 1, 2, 0]
    right = [0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0, 1, 3, 4, 0, 2, 0, 1, 0, 0, 3, 4, 0, 2, 0, 1, 0, 1, 1, 0, 0, 2]
    pen = np.abs(np.abs(x) - 0.855) / 0.135  # across the width of a post: 0 inside, 1 on its outer strips
    across = np.where(np.abs(x) > 0.68, 0, np.floor((x + 0.7) / 0.175))
    return {"hero": Hero("stab", 300, 1500), "score": Score(fade=False), "weight": Weight(),
            "x": x, "y": y, "z": z, "side": side, "post": post, "front": z > 0, "pen": pen,
            "book": np.array([left, right], np.int8), "line": (side > 0).astype(int), "cell": across,
            "angle": (np.arctan2(y, side) / TAU % 1.0).astype(np.float32),
            "wing": (np.arctan2(y, z) / TAU % 1.0).astype(np.float32),
            "high": y > 0.68, "low": y < -0.68, "face": np.where(z > 0, 1.0, 0.45).astype(np.float32),
            "stage": np.where(z > 0, 1.0, 0.09).astype(np.float32),  # she dances at the front
            "u": (at.around * 32).astype(np.float32), "gesture": 0.25, "level": 0.0, "clap": 0.0}


def signs(st, birth):
    """The dance score: how lit each light is where the sign written on that beat would be."""
    n = np.floor(birth).astype(int)
    part = birth - n
    kind = st["book"][st["line"], n % 32]
    block = (np.abs(part - 0.5) < 0.40) & (kind == 1)
    wedge = (part > 0.10) & (part < 0.92) & (st["pen"] < 1.15 - 0.9 * part + 0.35 * (part < 0.5)) & (kind == 2)
    slow = (kind == 3) | (kind == 4) & (part < 0.88)
    return (block | wedge | slow).astype(np.float32)


def limb(angle, to, width):
    gap = np.abs((angle - float(to) + 0.5) % 1.0 - 0.5)
    width = float(width)
    return np.clip((width - gap) * 70 + 0.5, 0, 1), np.clip((0.35 * width - gap) * 70 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    w = st["weight"].hear(f, s)
    ear, full, clock = s.ear, w.full, w.clock
    y, side, post, face = st["y"], st["side"], st["post"], st["face"]
    alive = min(1.0, 4 * f.energy)
    dancing = w.drops > 0 or clock > 256
    st["level"] += (h.level - st["level"]) * (1 - np.exp(-f.dt / 0.08))
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-f.dt / (0.35 * s.span))

    def add(colour, amount):
        rgb[:] += np.multiply.outer(amount.astype(np.float32), colour)

    birth = clock - (y + 1) * 4  # signs take eight beats to climb the page

    # --- writing: the page climbs a step a beat --------------------------------------
    page = full * alive * (not dancing)
    if page > 0.02:
        act = min(3, int(clock // 32))
        lines = post * (face if act else st["front"])
        ink = signs(st, birth) * lines
        fresh = np.clip(1.6 - (y + 1) * 1.6, 0, 1)  # still wet where it was just written
        add(c["chalk"], ink * (0.62 + 0.25 * ear.thump + 0.35 * fresh) * page)
        bar = (np.abs((birth + 0.12) % 4 - 0.12) < 0.09) * post
        add(c["skin"], bar * 0.55 * page)
        # the floor takes the weight of each step, left or right
        foot = 1 if int(clock) % 2 else -1
        tread = st["low"] * (side * foot > 0) * face
        add(c["chalk"], tread * np.exp(-(clock % 1) / 0.35) * 0.95 * page)
        # a pointer reads along the top of the page, twice a beat from the second act
        beat8 = int(clock * (2 if act >= 2 else 1)) % 8
        reading = st["high"] * st["front"] * (np.abs(side - (beat8 - 3.5) / 4) < 0.13)
        add(c["skin"], reading * 0.75 * page)
        if act >= 1:  # chords rule a line from the middle of the top outward
            rule = st["high"] * (np.abs(side) < 0.15 + 0.75 * st["level"]) * h.shine
            add(c["ink"], rule * 0.9 * page)

    # --- remembering: a still page and one slow limb ----------------------------------
    calm = (1 - full) * alive * float(np.clip(w.past / 0.18, 0.35, 1))
    if calm > 0.02:
        still = signs(st, np.floor(clock / 16) * 16 + 3.0 - (y + 1) * 4) * post * face
        breathe = 0.5 - 0.5 * np.cos(TAU * clock / 16)
        add(c["ink"], still * (0.45 + 0.35 * breathe) * calm)
        want = 0.25 + 0.20 * np.sin(TAU * clock / 32) + 0.10 * (h.pitch - 0.5)
        st["gesture"] += (want - st["gesture"]) * (1 - np.exp(-f.dt / 0.5))
        for to, much in ((st["gesture"], 1.0), (0.5 - st["gesture"], 0.6), (st["gesture"] + 0.5, 0.45)):
            wide, core = limb(st["angle"], to, 0.024 + 0.024 * st["level"])
            add(c["apricot"], wide * st["stage"] * much * (0.25 + 0.45 * st["level"]) * calm)
            add(c["skin"], core * st["stage"] * much * 0.35 * h.shine * calm)

    # --- dancing -------------------------------------------------------------------------
    dance = full * alive * dancing
    if dance > 0.02:
        scene, again = int(clock // 32) % 4, int(clock // 128)
        beat = int(clock)
        go = clock - beat
        ease = 1 - (1 - min(1.0, go / 0.42)) ** 3  # leaps, then holds the pose
        body = c["apricot"] if (w.drops + again) % 2 else 0.55 * c["apricot"] + 0.45 * c["rose"]
        # the page slides away sideways along the rails, off the left on top and off the right below
        slide = st["u"] + np.where(st["high"], 1.0, -1.0) * clock * 1.5
        n = np.floor(slide)
        away = (st["book"][(n // 32 % 2).astype(int), n.astype(int) % 32] > 0) & (slide - n < 0.80) & (np.abs(y) > 0.68) & ~post
        rgb[away] += c["chalk"] * (0.50 * dance)
        # her limbs
        width = 0.027 + 0.012 * st["level"] + 0.006 * ear.thump
        if scene == 1:  # with a partner: one long line that turns an eighth on every beat
            way = -1 if again % 2 else 1
            spin = way * (beat + ease) / 8
            arms = [(spin, 1.0), (spin + 0.5, 1.0), (spin - way * 0.07, 0.4), (spin + 0.5 - way * 0.07, 0.4)]
            width *= 1.5
        else:
            order = beat * (3 if again % 2 else 1)
            here, was = POSES[order % 8], POSES[(order - (3 if again % 2 else 1)) % 8]
            arms = [(a, 1.0) for a in was + (here - was) * ease]
            if scene == 2:
                arms = arms[2:]
        lit, core = np.zeros_like(y), np.zeros_like(y)
        for to, much in arms:
            a, b = limb(st["angle"], to, width)
            np.maximum(lit, a * much, out=lit)
            np.maximum(core, b * much, out=core)
        if scene == 2:  # she writes with her hands: the score races up the posts in warm light
            np.maximum(lit, signs(st, 2 * clock - (y + 1) * 4) * post * 0.85, out=lit)
        lit *= st["stage"]
        rgb *= (1 - 0.9 * lit)[:, None]
        add(body, lit * (0.95 + 0.30 * ear.thump) * dance)
        add(c["skin"], core * st["stage"] * (0.25 + 0.75 * st["clap"]) * dance)
        if scene == 3:  # answered from both sides of the room, half a beat late
            late = int(clock - 0.5)
            reply = np.zeros_like(y)
            for to in POSES[(late + 4) % 8][:2]:
                np.maximum(reply, limb(st["wing"], to, 0.04)[0], out=reply)
            add(c["rose"], reply * (np.abs(st["x"]) > 0.68) * (1 - lit) * 0.8 * dance)
        if w.drops and w.since < 1.6:  # the page being pulled off sideways
            front = w.since * 1.0
            torn = np.clip((0.30 - np.abs(np.abs(side) - front)) * 12, 0, 1) * (1 - w.since / 1.6)
            add(c["chalk"], torn * 1.1 * dance)
