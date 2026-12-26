"""A shot clock, and nobody passing. Twenty-four scarlet ticks stand along the top edge facing the crowd
and die one a beat, each with a white spit, while pale defenders slide up and down the posts to block the
lanes. On the last tick an orange ball leaves the bottom corner, arcs over, and falls clean through the
frame as the backboard flares red. Under the full drums the ball is dribbled: every kick slams it on the
floor and a shock runs out along the rail and up both posts, every snare makes the defenders jump, and the
bass bleeds red down from the top corners. Each new clock is another play: dribble, fast break round the
square, then a press where the clock stands upright on the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "CRITLP06D-001-Dub_Phizix-The_Clock_Ticks", "artist": "", "bpm": 170.0, "seconds": 345}
SWATCHES = {"scarlet": "#ff1408", "ball": "#ff4e00", "pale": "#b4c8ff", "white": "#fff4e6"}


class Weight:
    """Notices when the full weight of the tune arrives, even with no deck to say so."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fast = self.slow = self.mid = self.top = self.heavy = self.age = 0.0
        self.since, self.jumps, self.landed, self.land = 99.0, 0, False, False

    def follow(self, f, s):
        if f.discontinuity:
            self.reset()
        dt, wave, loud = f.dt, f.audio.wave, f.audio.bass * 0.3
        if wave is not None and len(wave) >= 32:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            n = len(total) // 16
            loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.age += dt
        self.since += dt / s.span
        for name, slow in (("fast", 0.2), ("slow", min(5.0, 0.3 + self.age)), ("mid", 1.5)):
            now = getattr(self, name)
            setattr(self, name, now + (loud - now) * (1 - np.exp(-dt / slow)))
        self.top = max(self.mid, self.top * np.exp(-dt / 300), 1e-3)
        hit = (self.fast > 1.5 * self.slow and self.fast > (0.75 if self.jumps else 1.25) * self.top and self.since > 24 and self.age > 6
               and (s.ear.kick or s.ear.beat))
        self.land = bool(hit or s.drop and self.since > 16)
        if self.land:
            self.jumps += hit
            self.landed, self.since = True, 0.0
            if hit:
                self.slow = self.fast
        self.landed = self.landed or s.opened > 280  # mixed in late: play on at full
        goal = s.drive * (1.0 if self.jumps else 0.75 if self.landed else 0.24)
        goal = max(goal, 0.8) if self.since < 8 else goal
        self.heavy = goal if self.land else self.heavy + (goal - self.heavy) * (1 - np.exp(-dt / 0.6))
        return self


def put(rgb, colour, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), colour)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    lap = np.select([y <= -np.abs(x), x >= np.abs(y), y >= np.abs(x)],
                    [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - y) / 2)
    cut = lambda v: (np.clip(((v + 1) * 12).astype(int), 0, 23), np.abs(((v + 1) * 12) % 1 - 0.5) < 0.34)
    top = np.isin(g.edge, (10, 5, 3, 11))
    # side rails count along their depth, so the clock turns the corner
    flat = np.where(np.isin(g.edge, (3, 11)), z, x)
    return {"hero": Hero("drums"), "score": Score(fade=False), "weight": Weight(), "at": g, "lap": lap,
            "row": cut(flat), "tall": cut(y), "front": g.edge == 10, "top": top, "floor": g.edge == 1,
            "post": g.post | np.isin(g.edge, (0, 2, 4, 6)), "face": np.isin(g.edge, (0, 1, 2, 10)),
            "deep": 0.3 + 0.35 * (z + 1), "zero": 0, "frac": 0.0, "waves": [], "block": np.array([0.3, -0.4]),
            "goal": np.array([0.3, -0.4]), "jump": 0.0, "plays": 0, "last": 0, "spit": 9.0, "bounce": 9.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    s = st["score"].follow(f, st["hero"])
    w = st["weight"].follow(f, s)
    ear, step, big = s.ear, f.dt / s.span, float(np.clip(w.heavy, 0, 1))
    x, y, z, deep = g.x, g.y, g.z, st["deep"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["waves"], st["zero"], st["plays"], st["last"] = [], ear.beats, 0, 0
    st["frac"] = 0.0 if ear.beat else min(0.99, st["frac"] + step)
    if w.land:  # the ball is already falling when the weight lands
        st["zero"] = ear.beats - 28
        st["last"] = 28
    n = (ear.beats - st["zero"]) % 32
    if n < st["last"]:
        st["plays"] += 1
    st["last"] = n
    now = n + st["frac"]
    st["spit"] = 0.0 if ear.beat else st["spit"] + step
    play = st["plays"] % 3 if big > 0.5 else 0
    press = play == 2

    # --- the clock: ticks die from the right, then stack up again in two beats
    left = 24 - n if n < 24 else 0 if now < 29.5 else int((now - 29.5) * 12)
    count, face = st["tall"] if press else st["row"]
    where = st["post"] if press else st["top"] if big > 0.3 else st["front"]
    ticks = where & face & (count < left)
    late = 1.0 if left > 5 else 0.6 + 0.6 * np.exp(-3 * st["spit"])
    put(rgb, c["scarlet"], ticks * (late * (0.75 + 0.5 * big) * alive * np.where(st["face"], 1.0, 0.45)))
    if w.jumps > 1 and big > 0.5:  # later on the floor has a clock too, running the other way
        put(rgb, c["scarlet"], ((g.edge == 1) | (g.edge == 8)) * face * (23 - count < left) * 0.8 * deep)
    if n < 24:
        dead = where & (np.abs(count - left) < 1 + (big > 0.5))
        put(rgb, c["white"], dead * (1.3 * np.exp(-st["spit"] / 0.25) * alive) * deep)

    # --- defenders: two pale bodies in the lanes. A snare makes them jump.
    if ear.snap or ear.beat and ear.beats % 4 == 0 and big < 0.3:
        st["goal"] = f.cube.rng.uniform(-0.65, 0.65, 2)
        st["jump"] = 1.0
    st["jump"] *= np.exp(-step / 0.5)
    st["block"] += (st["goal"] - st["block"]) * (1 - np.exp(-step / (0.15 if big > 0.3 else 1.2)))
    along = x if press else y
    lanes = (np.abs(y) > 0.86) & (np.abs(x) < 0.95) if press else st["post"]
    mine = np.where((y if press else x) > 0, st["block"][0], st["block"][1])
    body = lanes & (np.abs(along - mine) < 0.26 + 0.12 * st["jump"] * big)
    pale = (0.30 + 0.25 * big + 0.55 * st["jump"] * big) * alive

    # --- the ball in play
    glow = np.zeros(g.n, np.float32)
    st["bounce"] += step
    if big > 0.25 and n < 24:
        if play == 1:  # fast break: round the square, a lap every four beats, with a long tail
            behind = (now - st["lap"]) % 4
            glow += ((behind < 0.3) * 1.3 + (behind < 1.3) * (np.abs(behind * 5 % 1 - 0.5) < 0.3) * 0.7) * (z > -0.8)
            behind = (now + 2 - st["lap"]) % 4
            glow += (behind < 0.9) * (z < 0) * 0.5
        else:
            floor = 1.0 if press else -1.0
            bx = 0.75 * np.sin(2 * np.pi * now / 8)
            hop = 0.55 * np.sin(np.pi * min(1.0, st["bounce"]))
            away = np.sqrt(np.square(x - bx) + np.square(y - floor * (1 - hop)) + 0.3 * np.square(z - 1))
            glow += (away < 0.36) * 1.25
        if ear.kick or ear.beat and ear.thump < 0.3:
            st["bounce"] = 0.0
            st["waves"] = st["waves"][-3:] + [[0.0, 0.75 * np.sin(2 * np.pi * now / 8), 1.0 if press else -1.0]]
    for wave in st["waves"]:  # the slam runs out along the floor and up the posts
        wave[0] += step
        ahead = np.abs(x - wave[1]) + (y * -wave[2] + 1) + 0.8 * (1 - z) - 2.4 * wave[0]
        glow += (np.abs(ahead + 0.14) < 0.2) * (z > -0.8) * np.exp(-wave[0] / 1.4) * 1.1 * big
    st["waves"] = [v for v in st["waves"] if v[0] < 2.2]
    glow *= ~body  # blocked
    put(rgb, c["pale"], body * pale * deep)

    # --- the bass bleeds down from the top corners
    low = np.clip(ear.rumble, 0, 1) * big
    bleed = st["post"] & (y * (-1 if press else 1) > 1.02 - 0.75 * low)
    put(rgb, c["scarlet"], bleed * ~body * 0.6 * low * deep)

    # --- the crowd stamps: under full drums the backboard jolts red on every kick
    if big > 0.45:
        inner = st["face"] & (np.abs(y if press else x) > 0.8) & (np.abs(x if press else y) < 0.8)
        put(rgb, c["scarlet"], inner * ~body * (0.75 * big * np.exp(-st["bounce"] / 0.45)))
    # --- the shot
    if 24 <= now < 28:  # out of the bottom corner, up one post and along the top
        p = (now - 24) / 4
        way = p * 1.5
        d = np.where(x < 0, (y + 1) / 2, 9.0)
        d = np.where(y > np.abs(x) - 0.02, 1 + (x + 1) / 2, d)
        behind = way - d
        glow += ((behind > -0.10) & (behind < 0.10)) * (z > 0.6) * 1.3
        glow += ((behind > 0) & (behind < 0.7)) * np.clip(1 - behind / 0.7, 0, 1) * 0.45 * (z > 0.6)
    elif 28 <= now < 32:  # clean through
        t = now - 28
        put(rgb, c["scarlet"], st["face"] * (1.25 * np.exp(-t / 1.6)) + ~st["face"] * (0.5 * big * np.exp(-t / 0.7)))
        drop = 1.1 - 1.5 * t ** 1.4
        net = np.abs(y - drop) < 0.17
        rgb *= (1 - 0.9 * net)[:, None]
        glow += net * 1.3 * deep
        splash = 2.2 * (t - 1.3)
        if splash > 0:
            glow += (np.abs(np.abs(x) - splash) < 0.2) * (y < -0.85) * 1.1
    put(rgb, c["ball"], glow * max(alive, 0.3) * np.where(z > 0, 1.0, 0.55))
