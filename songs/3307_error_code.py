"""An engine trying to say what's wrong with it, in blinks. One amber lamp halfway up a front post:
long, long, short, pause. With each phrase a thin mint line, the mechanic's book, slides down to meet it,
stops at the wrong answer and goes back up, while the starter motor heaves at the feet of the posts.
The drop is the page he should have read first: everything goes ruby, the bonnet square is thrown open on
its hinge and four pistons hammer the posts out of order in the same long, long, short. Then the rev
counter runs into the red, the bonnet swings by one corner, and two mint lines finally close on the lamp.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "01 Case & Point - Error Code", "artist": "", "bpm": 128, "seconds": 209}
SWATCHES = {"amber": "#ff9d00", "mint": "#4dffbe", "ruby": "#ff0a2c", "steel": "#ffe9d6", "oil": "#5c1408"}
CODE = ((0.0, 0.80), (1.0, 0.80), (2.0, 0.35))  # long, long, short: start and length in beats
STRIKES = ((0.0, 2.6), (1.0, 2.4), (2.0, 1.4), (2.5, 1.4))  # the same, as strokes. The fourth one trips over it
ORDER = ((0, 1, 3, 2), (1, 0, 2, 3), (0, 2, 1, 3), (1, 3, 0, 2))  # posts: front left, front right, back left, back right
WRONG = (0.45, -0.50, 0.62, -0.30, 0.30, -0.62, 0.52, -0.40)  # where the mechanic's finger stops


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
        self.peak = max(now, self.peak * np.exp(-dt / 1.3))
        self.past += (self.peak - self.past) * (1 - np.exp(-dt / 2.5))
        goal = float(np.clip((self.peak - 0.25) / 0.4, 0, 1))
        self.full += (goal - self.full) * (1 - np.exp(-dt / (0.03 if goal > self.full else 0.25)))
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    post = (np.abs(x) > 0.68) & (np.abs(z) > 0.68)
    which = (x > 0).astype(int) + 2 * (z < 0)
    return {"hero": Hero("bass", 80, 260), "score": Score(fade=False), "weight": Weight(), "x": x, "y": y, "z": z,
            "legs": [np.flatnonzero(post & (which == i)) for i in range(4)],
            "front": z > 0.68, "sill": np.flatnonzero((y < -0.68) & (np.abs(x) < 0.68) & (z > 0.68)),
            "roof": (y > 0.68),
            "dial": ((0.75 - np.arctan2(y, x) / TAU) % 1.0).astype(np.float32),  # clockwise from the bottom, 0 to 1
            "rev": 0.0, "heavy": 0.0, "clap": 0.0, "level": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    w = st["weight"].hear(f, s)
    ear, clock = s.ear, w.clock
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 4 * f.energy)
    now = float(np.clip((w.full - 0.55) / 0.25, 0, 1))
    # full weight holds between kicks, so the two halves of the show never flicker into each other
    st["heavy"] = 0.0 if f.discontinuity else st["heavy"] + (now - st["heavy"]) * (1 - np.exp(-f.dt / (0.04 if now > st["heavy"] else 0.9)))
    heavy = float(np.clip((st["heavy"] - 0.3) / 0.4, 0, 1)) * alive
    running = w.drops > 0 or clock > 80
    bar, p = int(clock // 4), float(clock % 4)
    st["level"] += (h.level - st["level"]) * (1 - np.exp(-f.dt / 0.07))
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-f.dt / (0.35 * s.span))
    lamp = max((float(np.clip((p - a) * 25, 0, 1) * np.clip((a + n - p) * 12, 0, 1)) for a, n in CODE))

    def add(colour, amount):
        rgb[:] += np.multiply.outer(amount.astype(np.float32), colour)

    def block(leg, middle, half, colour, much):
        i = st["legs"][leg]
        rgb[i] += np.multiply.outer(np.clip((half - np.abs(y[i] - middle)) * 22 + 0.5, 0, 1).astype(np.float32) * float(much), colour)

    def column(leg, top, colour, much, hot):
        i = st["legs"][leg]
        d = top - y[i]
        fill = np.clip(d * 22 + 0.5, 0, 1) * (0.30 + 0.70 * np.exp(-np.maximum(d, 0) / hot))
        rgb[i] += np.multiply.outer(fill.astype(np.float32) * float(much), colour)

    def line(at, half, colour, much, trail=0.0):
        d = y - at
        lit = np.clip((half - np.abs(d)) * 28 + 0.5, 0, 1)
        if trail:
            lit = np.maximum(lit, 0.45 * np.clip(1 - np.abs(d) / abs(trail), 0, 1) * (d * trail > 0))
        add(colour, lit * float(much))

    # --- finding the fault ----------------------------------------------------------------
    asking = alive * (1 - heavy if running else 1.0)
    if asking > 0.02:
        busy = float(np.clip(w.full * 1.6, 0, 1))
        home = bar // 4 % 2  # the lamp changes sides every four phrases
        size = 0.26 + 0.12 * busy
        block(home, 0.0, size, c["amber"], (0.06 + 1.10 * lamp) * asking)
        block(home, 0.0, size * 0.45, c["steel"], 0.7 * lamp * asking)
        block(3 - home, 0.0, size, c["amber"], 0.45 * lamp * asking)
        if busy > 0.05:
            # the other post says it back, half a beat late
            q = (p - 0.5) % 4
            back = max(float(np.clip((q - a) * 25, 0, 1) * np.clip((a + n * 0.6 - q) * 12, 0, 1)) for a, n in CODE)
            block(1 - home, 0.0, 0.16, c["amber"], 0.8 * back * busy * asking)
            # starter motor: a different pair of feet heaves on every beat and gives up
            turn = float(clock % 1)
            heave = np.exp(-turn / 0.45) * busy
            for leg in ((0, 3), (1, 2))[int(clock) % 2]:
                column(leg, -1.05 + 0.75 * heave, c["ruby"], (0.25 + 0.75 * heave) * asking, 0.35)
            # snares rattle the shut bonnet
            add(c["amber"], st["roof"] * (np.abs(np.sin(9 * x + bar)) > 0.45) * st["clap"] * 0.75 * busy * asking)
            i = st["sill"]
            rgb[i] += np.multiply.outer((np.abs(x[i]) < 0.7 * st["level"]).astype(np.float32) * float(0.8 * busy * asking), c["steel"])
        # the book: down to the wrong answer, a shake of the head, and back up
        wrong = WRONG[bar % 8]
        down = 1 - (1 - min(1.0, p / 2.1)) ** 2
        up = float(np.clip((p - 3.0) / 0.7, 0, 1)) ** 2
        place = 0.86 + (wrong - 0.86) * down * (1 - up)
        if 2.1 < p < 3.0:
            place += 0.05 * np.sin(TAU * 3 * p)
        line(place, 0.075, c["mint"], (0.30 + 0.60 * busy) * asking, 0.40 if p < 2.1 else 0.0)

    # --- the right page ---------------------------------------------------------------------
    go = heavy * running
    if go < 0.02:
        return
    round_, part = divmod(int(clock // 32), 4)
    scene = ((0, 1, 2, 3) if w.drops < 3 else (3, 0, 2, 1))[part]
    order = ORDER[(bar + round_) % 4]
    red, head = c["ruby"], c["steel"] if w.drops < 3 else c["mint"]
    kick = 0.75 + 0.35 * ear.thump

    if scene in (0, 2):  # pistons
        quick = 2 if scene == 2 else 1  # the second time at double pace, in pairs
        beat4 = (clock * quick) % 4
        for n, (start, length) in enumerate(STRIKES):
            age = (beat4 - start) % 4
            stroke = min(1.0, age / 0.16) * (1 - float(np.clip((age - 0.16) / length, 0, 1)) ** 1.5)
            top = -0.45 + 1.25 * stroke + 0.05 * ear.rumble
            legs = (order[n],) if quick == 1 else ((0, 1, 2, 3)[n], (1, 0, 3, 2)[(n + 1) % 4])
            for leg in legs:
                share = go * (1 if quick == 1 else 0.7)
                column(leg, top, red, (0.55 + 0.75 * stroke) * share, 0.9)
                block(leg, top, 0.10, head, (0.45 + 0.65 * stroke) * share)
        # the bonnet: thrown open on the pause, slammed for the next phrase
        throw = float(np.clip((p - 2.9) / 0.25, 0, 1)) * (1 - float(np.clip((p - 3.75) / 0.25, 0, 1)) ** 2)
        if w.since < 2:
            throw = max(throw, 1 - w.since / 2)
        hinge = (z + 1) / 2 if scene == 0 else (1 + (x if bar % 2 else -x)) / 2  # from the back, or by one side
        lid = 0.88 - 1.35 * throw * hinge
        shut = np.exp(-p / 0.35)
        sheet = np.clip((0.13 - np.abs(y - lid)) * 25 + 0.5, 0, 1) * (z > -0.68)
        add(c["amber"], sheet * (0.22 + 0.85 * max(throw, shut)) * go)
        if st["clap"] > 0.05 and throw < 0.2:
            add(c["steel"], st["front"] * st["roof"] * (np.abs(x) < 0.68) * 0.7 * st["clap"] * go)
    elif scene == 1:  # the rev counter, right round the front of the cube
        want = 0.12 + 0.20 * min(3, int(p) + 1) * (p < 3) + 0.80 * (p >= 3) * (1 - 0.3 * (p - 3)) + 0.12 * st["level"]
        st["rev"] += (want - st["rev"]) * (1 - np.exp(-f.dt / (0.16 * s.span)))
        dial, rev = st["dial"], st["rev"]
        near = np.where(z > 0, 1.0, 0.10).astype(np.float32)
        behind = np.clip((rev - dial) * 60, 0, 1) * near
        notch = (dial * 24 % 1.0) < 0.62
        limit = dial > 0.74
        add(c["amber"], behind * notch * ~limit * 0.75 * kick * go)
        add(red, behind * notch * limit * 1.2 * kick * go)
        add(red, limit * near * notch * 0.16 * go)
        needle = np.clip((0.020 - np.abs(dial - rev)) * 90 + 0.5, 0, 1)
        add(head, needle * near * go)
        for leg in (2, 3):  # two pistons go on hammering at the back
            stroke = float(np.exp(-((clock + leg) % 2) / 0.5))
            column(leg, -0.7 + 1.3 * stroke, red, (0.2 + 0.7 * stroke) * go, 0.5)
    else:  # both mint lines close on the lamp, lock on the short blink, and burst
        shutting = min(1.0, p / 2.0) ** 1.6
        apart = 0.88 * (1 - shutting)
        if p > 2.5:
            apart = 0.95 * min(1.0, (p - 2.5) / 0.5)
        fade = 1.0 if p < 2.5 else 1 - 0.6 * (p - 2.5) / 1.5
        line(apart, 0.085, c["mint"], 0.95 * fade * go, 0.30 if p < 2 else -0.30)
        line(-apart, 0.085, c["mint"], 0.95 * fade * go, -0.30 if p < 2 else 0.30)
        locked = float(np.exp(-max(0.0, p - 2.0) / 0.6)) if p >= 2 else 0.0
        for leg in (0, 1, 2, 3):
            share = go * (1.0 if leg < 2 else 0.55)
            block(leg, 0.0, 0.22 + 0.50 * locked, red, (0.30 + 0.65 * lamp + 0.5 * locked) * share)
            column(leg, -1.0 + 0.55 * float(np.exp(-((clock + leg) % 2) / 0.4)), red, 0.8 * share, 0.4)
        add(c["amber"], st["roof"] * st["front"] * (np.abs(np.abs(x) - 0.4) < 0.2) * st["clap"] * 0.9 * go)

    # the bass growls along the sill at the crowd's feet
    i = st["sill"]
    rgb[i] += np.multiply.outer((np.abs(x[i]) < 0.10 + 0.6 * st["level"]).astype(np.float32) * float(0.9 * go), c["amber"])
