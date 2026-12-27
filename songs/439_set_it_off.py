"""A mousetrap floor. Small sprung bars lie cocked in dull wood round the bottom square, and the posts are coil springs
held down tight, with one white ball bouncing between the two front ones. Each word of the rapper snaps a trap: a red
bar on the floor, and a beat later its ball smacks the roof straight above. In the quiet the traps are set again.
When the beat plays the springs stand tall: the kick stamps on one front spring and the snare on the other, and each
throws a long white ball up to the roof, while the snap runs from trap to trap round the floor. When the sub drops out
the springs are pushed down and the lights hold their breath. Its first hit back fires all four springs to full height,
snaps every trap and rings the front roof edge white. The drop does it harder, round the whole roof. Every
eight bars the chain reaction changes: out from the middle, corner against corner, upside down with the traps
hanging from the roof, and a burning fuse. Every second drop is played with green balls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Set It Off", "artist": "Camo & Krooked, Jeru The Damaja", "bpm": 175, "seconds": 274}
SWATCHES = {"wood": "#a04a12", "steel": "#8fa6c4", "snap": "#ff1208", "ball": "#ffffff", "lime": "#35ff6a"}
KNOBS = {"spring": Knob(1.0, 0.5, 1.5), "floor": Knob(1.0, 0, 2.0)}
PADS = {"set it off": Pad("fire", "snap"), "one trap": Pad("fire", "ball")}
TRAPS = 40           # ten a side, 0-9 along the front from left to right, then round
POSTS = (1, 5, 4, 0)  # the bottom corners: front left, front right, back right, back left
PULL = 3.0           # how hard the balls fall, in post heights per beat per beat
SPRING = 6.3         # how fast a spring swings, radians per beat


class Weight:
    """Hears the sub go and come back. Two strengths: a first strike, and the drop itself at full weight."""

    def __init__(self):
        self.drops = 0
        self.clear()

    def clear(self):
        self.fast = self.mids = self.full = self.peak = self.held = 0.0
        self.heard, self.since, self.struck, self.gone, self.gap, self.small = 0.0, 999.0, 99.0, 0.0, 0.0, 99.0
        self.heavy = self.storm = self.fuse = self.armed = 0.0
        self.force = 0.0
        self.drop = self.strike = self.loud = self.played = False
        self.hush = 1.0

    def follow(self, wave, dt, span, also=False):
        low = mid = 0.0
        beats = dt / span
        self.strike = self.drop = False
        if wave is not None and len(wave) >= 64 and dt > 0:
            mono = np.asarray(wave).mean(axis=1)
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
            low, mid = (float(np.sqrt(np.square(part).sum())) for part in (spec[8:31], spec[31:400]))
            self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.30))
            self.mids += (mid - self.mids) * (1 - np.exp(-dt / 1.5))
            self.full = max(self.fast, self.full * np.exp(-dt / 240))
            self.peak = max(low, self.peak * np.exp(-dt / 240))
        self.heard, self.since = self.heard + beats, min(999.0, self.since + beats)
        self.struck = min(99.0, self.struck + beats)
        # The sub is back after a gap: the first strike
        sub = low > 0.48 * self.peak and low > 1e-3
        if self.gap > 2.2:
            self.armed, self.force = 0.8, min(1.0, 0.3 + self.gap / 10)  # longer silence, harder strike
        else:
            self.armed -= beats
        if sub and self.armed > 0 and self.struck > 3 and self.heard > 4:
            self.strike = True
        # Deep in a break, a sound twice as big as anything lately: half a beat of black, then a strike
        stir = mid > 1.35 * self.held and mid > 0.2 * self.full and self.gap > 20 and self.struck > 20 and self.played
        self.held = max(mid, self.held * np.exp(-beats / 5))
        if stir and not self.fuse:
            self.fuse = 0.5
        elif self.fuse:
            self.fuse = max(0.0, self.fuse - beats)
            self.strike = self.strike or not self.fuse
        self.gone = 0.0 if sub else self.gone + beats
        self.gap = 0.0 if low > 0.2 * self.peak and low > 1e-3 else self.gap + beats
        # At full power the sub towers over everything else. In the verses it only matches it.
        self.small = 0.0 if self.loud else self.small + beats
        self.loud = self.fast > (0.55 if self.loud else 0.72) * self.full and self.fast > (1.1 if self.loud else 1.7) * self.mids
        if self.since > 24 and self.heard > 12 and (also or self.loud and self.small > 20):
            self.drop, self.since = True, 0.0
            self.drops += 1
        if self.strike or self.drop:
            self.struck = self.fuse = 0.0
            self.force = 1.0 if self.drop else self.force
        thin = self.fast < 0.42 * self.full or self.fast < 0.75 * self.mids
        goal = 1.0 if not thin or self.since < 8 else 0.0
        self.heavy += (goal - self.heavy) * (1 - np.exp(-beats / (0.5 if goal > self.heavy else 4.0)))
        self.played = self.played or self.heavy > 0.8 and self.heard > 12
        full = float(self.loud or self.since < 6)
        self.storm += (full - self.storm) * (1 - np.exp(-beats / (0.6 if full else 5.0)))
        # The sub drops out: everything holds its breath. If it stays away, the quiet scene comes up.
        hold = self.played and self.gap > 1.6 and self.struck > 5
        goal = 0.0 if self.fuse else 0.14 + 0.86 * min(1.0, max(0.0, (self.gap - 17) / 6)) if hold else 1.0
        self.hush += (goal - self.hush) * (1 - np.exp(-beats / (0.05 if self.strike or self.fuse else 0.4)))
        return self


def setup(cube):
    p = Place(cube)
    # Which trap each light on the floor or the roof belongs to, and where along it
    x, z = np.clip(cube.xyz[:, 0] / 1.3, -1, 1), np.clip(cube.xyz[:, 2] / 1.3, -1, 1)
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    walk = np.choose(side, ((x + 1) / 2, (1 - z) / 2, (1 - x) / 2, (z + 1) / 2))
    turn = (side + np.clip(walk, 0, 0.9999)) * TRAPS / 4
    flat = [np.flatnonzero(cube.xyz[:, 1] < -1.1), np.flatnonzero(cube.xyz[:, 1] > 1.1)]
    trap, part = turn.astype(int) % TRAPS, (turn % 1.0).astype(np.float32)
    posts = []
    for a in POSTS:
        idx, far = cube.route(a, a ^ 2)
        keep = (far > 0.07) & (far < 0.93)
        idx, far = idx[keep], (far[keep] - 0.07) / 0.86
        # the strips of a post each take the coil a third further on, so it winds round
        wind = np.unique(p.run[idx], return_inverse=True)[1] % 3 / 3
        posts.append((idx, far.astype(np.float32), wind.astype(np.float32)))
    return {"hero": Hero("voice"), "score": Score(fade=False), "weight": Weight(), "at": p, "posts": posts,
            "trap": [trap[i] for i in flat], "part": [part[i] for i in flat], "flat": flat,
            "due": np.full(TRAPS, 999.0), "age": np.full(TRAPS, 99.0), "tall": np.full(4, 0.2), "push": np.zeros(4),
            "ball": np.full(4, 0.2), "fly": np.zeros(4), "hot": np.zeros(4), "roof": np.full(4, 99.0),
            "clock": 0.0, "blast": 0.0, "thud": 0.0, "last": 9.0, "turn": 0, "lead": 0, "next": 0, "wait": 0.0, "over": 0}


def set_off(st, first, speed, reach=TRAPS):
    """The snap runs both ways round the floor from one trap."""
    away = np.abs((np.arange(TRAPS) - first % TRAPS + TRAPS // 2) % TRAPS - TRAPS // 2)
    st["due"] = np.where(away <= reach, np.minimum(st["due"], away * speed), st["due"])


def stamp(st, k, low, throw):
    """Squash spring k and throw its ball at the roof, up through the coil."""
    st["tall"][k], st["push"][k], st["hot"][k] = min(st["tall"][k], low), 0.6, 1.0
    st["ball"][k], st["fly"][k] = 0.10, throw


def streak(u, at, way, half, trail):
    """A ball with a hard front and a fading trail behind it. ``way`` is 1 going up, -1 coming down."""
    behind = (at - u) * way
    return np.where(behind > half, np.clip(1 - (behind - half) / trail, 0, 1) ** 1.5 * 0.7, 1.0) * (behind > -half)


def render(f, rgb):
    st, c = f.state, f.colour
    h, w = st["hero"], st["weight"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        w.clear()
        st["due"][:], st["age"][:], st["roof"][:], st["hot"][:], st["blast"] = 999.0, 99.0, 99.0, 0.0, 0.0
    w.follow(f.audio.wave, f.dt, s.span, s.drop and f.track is not None)
    db = 0.0 if f.freeze else f.dt / s.span
    before = st["clock"]
    st["clock"] += db
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
    clock = st["clock"] = max(before, st["clock"])
    st["wait"] -= db
    st["last"] += db
    alive = min(1.0, 3 * f.energy)
    storm = w.storm
    playing = w.heavy > 0.4 and w.heard > 6 or w.since < 12 or w.struck < 12 and w.force > 0.6
    playing = playing and w.hush > 0.5
    scene = int(w.since // 32) % 4 if playing and w.since < 900 else 0
    if w.drops % 2 == 0 and w.drops:
        scene = (3, 1, 2, 0)[scene]
    over = int(scene == 2 and playing)
    if over != st["over"]:
        st["over"], st["age"][:], st["due"][:] = over, 99.0, 999.0
    fresh = c["lime"] if w.drops % 2 == 0 and w.drops else c["ball"]
    ready = (2.4 - 0.7 * storm) if playing else 4.0

    # --- what sets a trap off --------------------------------------------------------
    big = w.drop or w.strike or f.pad["set it off"].pressed
    hit = playing and st["last"] > 0.7 and (ear.kick or ear.snap or ear.beat and st["last"] > 1.6)
    if big:  # the lot: out from the middle of the front, and every spring at once
        st["age"][:] = 99.0
        set_off(st, 4, 0.03)
        set_off(st, 5, 0.03)
        for k in range(4):
            stamp(st, k, 1.0, 3.4)
        st["tall"][:], st["push"][:] = 1.0, 0.0
        st["blast"] = 1.0 if w.drop else max(st["blast"], w.force if w.strike else 1.0)
        st["last"] = 0.0
    elif hit:
        st["last"] = 0.0
        st["turn"] = right = 1 if ear.snap and not ear.kick else 0 if ear.kick and not ear.snap else 1 - st["turn"]
        stamp(st, right, 0.62, 2.6 * f.knob["spring"])
        if storm > 0.4 or w.since < 900:
            stamp(st, right + 2, 0.62, 2.6 * f.knob["spring"])
        if scene == 0:  # the kick runs out from the middle of the front, the snare in from its corners
            set_off(st, 5 - right * 5, 0.09)
            set_off(st, 4 + right * 5, 0.09)
        elif scene == 1:  # corner against corner
            set_off(st, 9 if right else 0, 0.05, 5)
            set_off(st, 29 if right else 20, 0.05, 5)
        elif scene == 2:  # every other trap, then the rest
            mine = np.arange(right, TRAPS, 2)
            st["due"][mine] = np.minimum(st["due"][mine], (mine % 10) * 0.05)
    if scene == 3 and playing and int(clock * 4) != int(before * 4):  # two fuses each way, meeting on the front
        at = int(clock * 4) % 20
        for k in (at, 39 - at, (at + 20) % TRAPS, (59 - at) % TRAPS):
            st["due"][k] = 0.0
    if h.note and st["wait"] <= 0 or f.pad["one trap"].pressed:  # a word: always a trap on the front
        st["wait"], st["next"] = 0.45, st["next"] + 1
        k = st["next"] * 3 % 10
        st["due"][k] = 0.0
        st["age"][k] = max(st["age"][k], ready + 0.01)
    if not playing and int(clock / 2) != int(before / 2):  # the one ball drops on the other front spring
        st["lead"] = 1 - st["lead"]
        st["due"][(8 if st["lead"] else 1)] = 0.0
        st["due"][(6 if st["lead"] else 3)] = 0.5

    # --- the springs and the balls they throw ----------------------------------------
    rest = 0.72 + 0.14 * storm if playing else 0.30 if w.hush > 0.5 else 0.16
    st["blast"] *= np.exp(-db / 3.5)
    blast = st["blast"]
    tall, push, ball, fly = st["tall"], st["push"], st["ball"], st["fly"]
    for _ in range(4):
        d = db / 4
        push += (SPRING**2 * (rest - tall) - (2.5 if playing else 6.0) * push) * d
        tall += push * d
        tall[:] = np.clip(tall, max(0.60, min(1.0, 1.6 * blast)) if playing else 0.08, 1.0)
        fly -= PULL * d
        ball += fly * d
        on = (ball <= tall) & (fly <= 0)
        fly[on] = np.maximum(push[on], 0.0) * 0.6
        ball[on] = tall[on]
        top = ball >= 1.0
        st["roof"][top & (fly > 0.3)] = 0.0
        ball[top], fly[top] = 1.0, -0.4 * np.abs(fly[top])
    st["hot"] *= np.exp(-db / 0.9)
    st["roof"] += db

    dim = alive * w.hush
    shown = 0.0 if w.fuse else alive * max(w.hush, 0.7)  # the one ball stays when the rest holds its breath
    for k, (idx, far, wind) in enumerate(st["posts"]):
        body = 1.0 if k < 2 else 0.6 + 0.3 * storm
        u = 1 - far if over else far
        coil = ((u / tall[k] * 4 + wind) % 1.0 < (0.62 if k < 2 else 0.42)) & (u < tall[k])
        hot = max(st["hot"][k], min(1.0, 1.3 * blast))
        if playing:
            tint = c["steel"] * (0.22 * (1 - hot)) + c["snap"] * (0.55 + 0.65 * hot)
            shot = streak(u, ball[k], 1 if fly[k] > 0 else -1, 0.10 * f.size, 0.08 + 0.08 * abs(fly[k])) * body * alive
            ink = fresh
        else:
            tint = c["snap"] * 0.42 + c["steel"] * 0.08
            t = clock / 2 % 1  # the one white ball, two beats a bounce
            up = 0.34 + 0.56 * 4 * t * (1 - t)
            on = shown if k == st["lead"] else 0.0
            shot = streak(u, up, 1 if t < 0.5 else -1, 0.11 * f.size, 0.08 + 0.26 * abs(1 - 2 * t)) * on
            ink = c["ball"]
        shot = np.minimum(shot, 1.0)[:, None]
        rgb[idx] += tint * (coil * body * dim)[:, None] * (1 - shot) + ink * 1.2 * shot

    # --- the traps on the floor ------------------------------------------------------
    st["due"] -= db
    st["age"] += db
    go = st["due"] <= 0
    st["due"][go] = 999.0
    st["age"][go & (st["age"] >= ready)] = 0.0
    trap, along = st["trap"][over], st["part"][over]
    age = st["age"][trap]
    cocked = (age > ready) & (along > 0.05) & (along < np.where(trap < 10, 0.66, 0.42))
    catch = (age > ready) & (along > 0.80) & (along < 0.97)
    click = np.exp(-np.clip(age - ready, 0, 9) / 0.5)
    snapped = (age < ready) & (along > np.where(trap < 10, 0.04, 0.30))
    st["thud"] = 1.0 if hit or big else st["thud"] * np.exp(-db / 0.5)
    level = dim * f.knob["floor"]
    wood = c["wood"] * (0.75 + 0.25 * st["thud"]) if playing else c["wood"] * 0.35 + c["snap"] * 0.35
    paint = wood * (cocked * level)[:, None]
    paint += c["steel"] * (catch * (0.35 + 0.6 * click) * level)[:, None]
    slow = 1.3 if playing else 1.0
    paint += (c["snap"] * 1.3 + c["ball"] * np.exp(-age / 0.15)[:, None]) * (snapped * np.exp(-age / slow) * level)[:, None]
    rgb[st["flat"][over]] += paint

    # --- and their balls, landing on the roof straight above a moment later ----------
    trap, along = st["trap"][1 - over], st["part"][1 - over]
    late = st["age"][trap] - 0.45
    there = (late > 0) & (late < 3) & (np.abs(along - 0.5) < np.where(trap < 10, 0.36, 0.26))
    smack = there * np.exp(-np.maximum(late, 0) / (1.3 if playing else 0.8)) * dim
    white = np.exp(-np.maximum(late, 0) / 0.45)[:, None]
    paint = (fresh * white + c["snap"] * (1 - white)) * (smack * 1.15)[:, None]
    # a ball off a spring rings the corner it hits
    for k, first in enumerate((0, 9, 20, 29)):
        r = st["roof"][k]
        if r < 2:
            near = np.abs((trap + along - first - 0.5 + 20) % TRAPS - 20)
            paint += fresh * ((np.abs(near - 3.5 * r) < 0.8) * 0.9 * np.exp(-r / 0.7) * alive)[:, None]
    # the first hit rings the whole front roof edge white, the drop goes on round the other three
    if blast > 0.03:
        edge = np.where(trap < 10, 1.0, 0.85 if w.since < 12 else 0.0) * dim
        flash = min(1.0, 1.4 * blast**2)
        paint = np.maximum(paint, (fresh * flash + c["snap"] * (0.8 * min(1.0, 2 * blast) * (1 - flash))) * edge[:, None])
    rgb[st["flat"][1 - over]] += paint

    f.light("set it off", c["snap"], 0.3 + 0.7 * st["thud"])
    f.light("one trap", c["ball"], 0.2 + 0.8 * h.level)
