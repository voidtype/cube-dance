"""A mousetrap floor. The bottom square is a row of small sprung bars lying cocked in dull wood, and one white ball
bounces among them, a post at a time. Each landing, and each word of the rapper, snaps one trap: a red flash, a red
bar flung up the post with a white ball on its nose. In the quiet the traps are set again one by one, click by click.
The drop sets the lot off. The snap runs round the floor both ways from two traps, everything leaps up the posts and
spills out along the roof, then rains back and lands on more traps, so it really is a chain reaction. Later the
corners volley at each other, and then the room turns over and the traps hang from the roof. The second drop is
played with green balls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Set It Off", "artist": "Camo & Krooked, Jeru The Damaja", "bpm": 175, "seconds": 274}
SWATCHES = {"wood": "#7a3a12", "steel": "#9fb2c8", "snap": "#ff1208", "ball": "#ffffff", "lime": "#35ff6a"}
KNOBS = {"spring": Knob(1.0, 0.5, 1.5), "floor": Knob(1.0, 0, 2.0)}
PADS = {"set it off": Pad("fire", "snap"), "one trap": Pad("fire", "ball")}
TRAPS = 40
POSTS = (0, 1, 5, 4)  # the bottom corners in order round the floor


class Weight:
    """Hears the sub come back after a stretch without it: that's the drop, with or without a deck."""

    def __init__(self):
        self.drops = 0
        self.clear()

    def clear(self):
        self.fast = self.long = self.mids = self.full = 0.0
        self.heard, self.light, self.since, self.drop, self.heavy, self.count = 0.0, 0.0, 999.0, False, 0.0, 0

    def follow(self, wave, dt, span, also=False):
        if wave is not None and len(wave) >= 64 and dt > 0:
            mono = np.asarray(wave).mean(axis=1)
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
            low, mid = (float(np.sqrt(np.square(part).sum())) for part in (spec[8:31], spec[31:400]))
            self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.30))
            self.long += (self.fast - self.long) * (1 - np.exp(-dt / 4.0))
            self.mids += (mid - self.mids) * (1 - np.exp(-dt / 1.5))
            self.full = max(self.fast, self.full * np.exp(-dt / 240))
        beats = dt / span
        self.heard, self.since = self.heard + beats, min(999.0, self.since + beats)
        thin = self.fast < 0.42 * self.full or self.fast < 0.75 * self.mids
        self.light = self.light + beats if thin else max(0.0, self.light - 3 * beats)
        back = self.fast > 1.7 * self.long and self.fast > 0.55 * self.full and self.fast > 1.2 * self.mids
        self.drop = self.since > 24 and (also or self.heard > 12 and self.light > 6 and back)
        if self.drop:
            self.since, self.light = 0.0, 0.0
            self.drops += 1
        goal = float(not thin) if self.since > 8 else 1.0
        self.heavy += (goal - self.heavy) * (1 - np.exp(-beats / (0.5 if goal > self.heavy else 4.0)))
        return self

def setup(cube):
    p = Place(cube)
    lanes = []  # up a post on one of its strips, then out along the roof. Both ways up, for when the room turns over.
    for over in (0, 2):
        for strip in range(3):
            for a in POSTS:
                for out in (4, 1):
                    a_ = a ^ over
                    i, u = cube.route(a_, a_ ^ 2)
                    j, v = cube.route(a_ ^ 2, a_ ^ 2 ^ out)
                    keep = v > 0.09
                    idx, far = np.concatenate((i, j[keep])), np.concatenate((u, 1 + v[keep]))
                    mine = p.run[idx] % 3 == strip
                    lanes.append((idx[mine], far[mine].astype(np.float32)))
    # Which trap each light on the floor (or on the roof) belongs to, and where in it
    turn = (np.arctan2(cube.xyz[:, 2], cube.xyz[:, 0]) / (2 * np.pi) % 1.0) * TRAPS
    home = [int(np.argmin([np.linalg.norm(cube.corner_xyz[a][[0, 2]] - 1.6 * np.array([np.cos(q), np.sin(q)])) for a in POSTS]))
            for q in (np.arange(TRAPS) + 0.5) / TRAPS * 2 * np.pi]
    flat = [np.flatnonzero(cube.xyz[:, 1] < -1.1), np.flatnonzero(cube.xyz[:, 1] > 1.1)]
    return {"hero": Hero("voice"), "score": Score(), "weight": Weight(), "at": p, "lanes": lanes, "flat": flat,
            "trap": turn.astype(int) % TRAPS, "part": turn % 1.0, "home": np.array(home),
            "due": np.full(TRAPS, 999.0), "age": np.full(TRAPS, 99.0), "balls": [], "clock": 0.0, "thud": 0.0,
            "bounce": 0, "lead": 0, "next": 0, "wait": 0.0, "over": 0}


def set_off(st, first, speed, reach=TRAPS):
    """The snap runs both ways round the floor from one trap."""
    away = np.abs((np.arange(TRAPS) - first % TRAPS + TRAPS // 2) % TRAPS - TRAPS // 2)
    st["due"] = np.where(away <= reach, np.minimum(st["due"], away * speed), st["due"])


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, w, rng = st["hero"], st["weight"], f.cube.rng
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        w.clear()
        st["balls"], st["due"][:], st["age"][:] = [], 999.0, 99.0
    w.follow(f.audio.wave, f.dt, s.span, s.drop and f.track is not None)
    db = 0.0 if f.freeze else f.dt / s.span
    before = st["clock"]
    st["clock"] += db
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
    clock = max(before, st["clock"])
    st["clock"] = clock
    st["wait"] -= db
    st["thud"] = 1.0 if ear.kick else st["thud"] * np.exp(-db / 0.35)
    alive = min(1.0, 3 * f.energy)
    playing = w.drops > 0 and w.heavy > 0.4 or w.since < 12
    scene = int(w.since // 32) % 4 if playing else -1
    if w.drops % 2 == 0 and playing:
        scene = (0, 2, 1, 3)[scene]
    over = int(scene == 2)
    if over != st["over"]:
        st["over"], st["balls"] = over, []
    fresh = c["lime"] if playing and w.drops % 2 == 0 else c["ball"]

    # --- what sets a trap off ---------------------------------------------------------
    if w.drop or f.pad["set it off"].pressed:
        st["age"][:] = 99.0
        first = int(rng.integers(TRAPS))
        set_off(st, first, 0.07)
        set_off(st, first + TRAPS // 2, 0.07)
    elif scene in (0, 2) and int(clock / 8) != int(before / 8):
        set_off(st, int(rng.integers(TRAPS)), 0.14)
    elif scene == 1 and ear.snap and st["wait"] <= 0:  # volleys: one corner, then the one across from it
        st["wait"], st["next"] = 0.8, st["next"] + 1
        post = (0, 2, 1, 3)[st["next"] % 4]
        mine = np.flatnonzero(st["home"] == post)
        st["age"][mine] = 99.0
        set_off(st, int(mine[len(mine) // 2]), 0.05, 4)
    elif scene == 3 and int(clock) != int(before):  # a fuse: the snap goes round trap by trap, two a beat each way
        for k in (0, TRAPS // 2):
            at = int(clock * 3 + k) % TRAPS
            st["age"][at] = min(st["age"][at], 99.0)
            set_off(st, at, 0.3, 1)
    if h.note and st["wait"] <= 0 or f.pad["one trap"].pressed:
        st["wait"], st["next"] = 0.45, st["next"] + 1
        st["due"][(st["next"] * 11) % TRAPS] = 0.0

    # --- the traps -------------------------------------------------------------------
    st["due"] -= db
    st["age"] += db
    ready = 5.0 if playing else 10.0
    for k in np.flatnonzero(st["due"] <= 0):
        st["due"][k] = 999.0
        if st["age"][k] < ready:
            continue
        st["age"][k] = 0.0
        lane = 24 * over + 8 * int(rng.integers(3)) + 2 * int(st["home"][k]) + int(rng.integers(2))
        if all(b[1] != lane or b[0] > (0.09 if w.since < 5 else 0.22) for b in st["balls"]) and len(st["balls"]) < 40:
            tall = (0.55 + 1.15 * rng.random() if playing else 0.35 + 0.4 * rng.random()) * f.knob["spring"]
            if w.since < 5:  # the big one: the lot goes right up to the roof
                tall = 1.15 + 0.7 * rng.random()
            st["balls"].append([0.0, lane, min(1.85, tall), 2.6 + 2.6 * rng.random(), int(k)])
    flat, part = st["flat"][over], st["part"]
    age = st["age"][st["trap"][flat]]
    along = part[flat]
    cocked = (age > ready) & (along > 0.16) & (along < 0.74)
    catch = (age > ready) & (along > 0.80) & (along < 0.95)
    setting = np.exp(-np.clip(age - ready, 0, 9) / 0.6) * (age > ready)  # a click of light as it's set again
    rgb[flat] += c["wood"] * (cocked * (0.45 + 0.35 * st["thud"]) * alive * f.knob["floor"])[:, None]
    rgb[flat] += c["steel"] * (catch * (0.40 + 0.6 * setting) * alive * f.knob["floor"])[:, None]
    flash = np.exp(-age / (2.5 if w.since < 8 else 0.9 if playing else 0.45)) * (along < 0.95)
    rgb[flat] += (c["snap"] * 1.3 + c["ball"] * np.exp(-age / 0.12)[:, None]) * (flash * alive)[:, None]

    # --- the kick thumps the corners the traps stand on
    if playing:
        for a in POSTS:
            rgb[f.cube.corner[a ^ (2 * over)]] += c["snap"] * (0.75 * st["thud"] * alive)
    rgb *= s.light

    # --- everything in the air: a red bar with a ball on its nose
    flying, long = [], 0.17 if playing else 0.10
    for one in st["balls"]:
        one[0] += db / one[3]
        t = one[0]
        if t >= 1:
            if playing and rng.random() < 0.6:  # it lands on another trap
                st["due"][(one[4] + int(rng.integers(3, 9))) % TRAPS] = 0.0
            continue
        flying.append(one)
        up = one[2] * 4 * t * (1 - t)
        idx, far = st["lanes"][one[1]]
        ball = np.abs(far - up) < (0.06 if playing else 0.045) * f.size
        lag = one[2] * 4 * max(0.0, t - 0.05) * (1 - max(0.0, t - 0.05))
        bar = (np.abs(far - (lag - 0.07 - long if t < 0.5 else lag + 0.07 + long)) < long) & (far > 0.02)
        rgb[idx] += (c["snap"] * (bar * (1.15 if t < 0.5 else 0.5))[:, None] + fresh * (ball * 1.25)[:, None]) * alive * s.hero_light
    st["balls"] = flying

    # --- the one white ball, two beats a bounce, on every strip of the post so it reads from far away
    if not playing:
        t = clock / 2 % 1
        if int(clock / 2) != int(before / 2):
            st["lead"] = (st["lead"] + 1) % 4
            mine = np.flatnonzero(st["home"] == st["lead"])
            st["due"][mine[int(rng.integers(len(mine)))]] = 0.0
        a = POSTS[st["lead"]]
        idx, far = f.cube.route(a, a ^ 2)
        up = 0.06 + 0.78 * 4 * t * (1 - t)
        ghost = np.abs(far - up + 0.10 * np.sign(0.5 - t)) < 0.05
        rgb[idx] += c["ball"] * (((np.abs(far - up) < 0.055 * f.size) * 1.2 + 0.22 * ghost) * alive * s.hero_light)[:, None]
    f.light("set it off", c["snap"], 0.3 + 0.7 * st["thud"])
    f.light("one trap", c["ball"], 0.2 + 0.8 * h.level)
