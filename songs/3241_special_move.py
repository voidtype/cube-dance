"""Down, down-forward, forward, punch. Two fighters crouch on the front posts, violet on the left and lemon on the
right, under their two health bars. Violet keeps rolling the secret input round its bottom corner: post, brace, rail.
Fumbled, it coughs a grey puff; each phrase the corner keeps more of the charge. The drop is the perfect input: a fat
blue-white fireball bowls across the frame on one kick and flattens lemon on the next, and the dent stays glowing.
Then they trade: volleys, two balls that clash in the middle, rising uppercuts, and a super that fills the rails.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Special Move", "artist": "No Mana", "bpm": 128, "seconds": 263}
SWATCHES = {"violet": "#8a1cff", "lemon": "#ffe51a", "ball": "#1f8bff", "white": "#eaf6ff", "puff": "#5c6470", "hurt": "#ff2038"}


class Clock:
    """Beats that never jump back. A whole number divisible by four is the first beat of a bar."""

    def __init__(self):
        self.at, self.off = 0.0, 0.0

    def step(self, f, s):
        a = f.audio
        self.at += f.dt / s.span
        if a.bpm:
            self.at += ((a.beat - self.at + 0.5) % 1 - 0.5) * min(1.0, 9 * f.dt)
        bar = f.track.beat if f.track else None
        if s.drop:
            self.at, self.off = (a.beat + 0.5) % 1 - 0.5, 0.0
        elif bar and s.since > 8:
            wrong = round(((bar - 1 + a.beat - self.at) + 2) % 4 - 2)
            self.off = self.off + f.dt if wrong else 0.0
            if self.off > 0.4:
                self.at, self.off = self.at + wrong, 0.0
        return self.at


def setup(cube):
    g = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = z > 0.95
    k = np.flatnonzero(front)
    fx, fy = x[k], y[k]
    st = {"hero": Hero("stab", 300, 1800), "score": Score(), "clock": Clock(), "x": x, "y": y, "z": z, "k": k,
          "fx": fx, "fy": fy, "side": np.where(front, 0.0, np.where(z > 0, 0.6, 0.35)).astype(np.float32),
          "grain": g.grain[k], "top": fy > 0.95, "low": fy < -0.95,
          "rail": np.abs(fy) > 0.95, "post": [fx < -0.95, fx > 0.95],
          "dent": np.zeros((2, len(k)), np.float32), "hp": [1.0, 1.0], "ghost": [1.0, 1.0],
          "hit": [9.0, 9.0], "aim": [0.0, 0.0], "beat": 0, "step": 0, "stepped": 9.0, "puff": 9.0, "charge": 0.0}
    # The input, once for each corner: down the post, across the brace, out along the rail
    st["roll"] = []
    for sign in (-1, 1):
        out = sign * fx
        st["roll"].append([(out > 0.95) & (fy > -1.0) & (fy < -0.45), (out > 0.95) & (fy <= -0.95),
                           (out > 0.35) & (out < 1.0) & (fy <= -0.95)])
    # How far the blow has to go from each front post, round the sides to the back
    st["far"] = [np.sqrt(np.square(x - sign * 1.3) + np.square(z - 1.3) + 0.25 * y * y).astype(np.float32) for sign in (-1, 1)]
    return st


def soft(d, w=0.03):
    return np.clip(0.5 - d / (2 * w), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, k, x, y, fx, fy = st["hero"], st["k"], st["x"], st["y"], st["fx"], st["fy"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    t = float(st["clock"].step(f, s))
    b = dt / s.span
    if f.discontinuity:
        st["dent"][:] = 0
        st["hp"], st["ghost"], st["hit"] = [1.0, 1.0], [1.0, 1.0], [9.0, 9.0]
    alive = min(1.0, 3 * float(f.energy))
    drive, level, thump = float(s.drive), float(h.level), float(ear.thump)
    fight = 1.0 if s.since < 20 else float(np.clip((s.storm * min(1.0, 1.5 * drive) - 0.45) / 0.3, 0, 1))
    spar = 1 - fight
    beat = int(np.floor(t + 1e-3))
    new = beat != st["beat"]
    st["beat"] = beat
    men = (c["violet"], c["lemon"])
    front = np.zeros((len(k), 3), np.float32)
    if s.drop:
        st["hp"], st["ghost"], st["hit"] = [1.0, 1.0], [1.0, 1.0], [9.0, 9.0]
        st["dent"][:] = 0

    # --- the fight: launch on one kick, land on the next ---
    p = (t + 1) % 2
    who = int(np.floor((t + 1) / 2)) % 2
    scene = (s.scene + max(0, s.drops - 1)) % 4
    act = fight > 0.5
    if new and act:
        struck = []
        if scene == 1:
            struck = {0: [0], 3: [1]}.get(beat % 4, []) if s.since > 2 else []
        elif scene == 2:
            struck = [1 - beat % 2]
        elif beat % 2 == 1:
            struck = [1 - who_lands(beat)]
        for j in struck:
            st["hit"][j] = 0.0
            st["hp"][j] -= 0.07
            if st["hp"][j] < 0.05:
                st["hp"] = [1.0, 1.0]
            st["aim"][j] = 0.55 * ((beat * 5) % 7 - 3) / 3
            st["dent"][j] = np.maximum(st["dent"][j], soft(np.abs(fy - st["aim"][j]) - 0.42, 0.06) * st["post"][j])
    st["dent"] *= float(np.exp(-b / 6))
    for j in (0, 1):
        st["hit"][j] += b
        st["ghost"][j] += (st["hp"][j] - st["ghost"][j]) * (1 - float(np.exp(-b / 1.5)))

    # Health bars on the top rail, each one emptying towards its own corner
    for j, sign in enumerate((-1, 1)):
        out = sign * fx
        full = st["top"] & (out > 0.06)
        have = full & (out > 1.3 - 1.24 * st["hp"][j])
        lost = full & ~have & (out > 1.3 - 1.24 * max(st["ghost"][j], st["hp"][j]))
        front += men[j] * (have * (0.20 + 0.14 * fight + 0.20 * thump * drive) * alive)[:, None]
        front += c["hurt"] * (lost * 0.9 * fight)[:, None]

    # The fighters: bobbing on the beat, crouched, and squashed flat when they're hit
    for j in (0, 1):
        bob = 0.10 * abs(float(np.sin(np.pi * t))) * (0.4 + 0.6 * drive)
        squash = float(np.exp(-st["hit"][j] / 0.5)) * fight
        tall, mid = 0.30 + 0.95 * squash, (-0.42 + bob) * (1 - squash) + st["aim"][j] * squash
        if act and scene == 2 and beat % 2 == j:  # an uppercut: all the way up the post
            mid = -1.0 + 2.3 * min(1.0, 1.35 * (t - beat)) ** 0.7
            streak = st["post"][j] * soft(fy - mid) * np.clip(1 - (mid - fy) / 2.4, 0, 1)
            front += men[j] * (streak * 0.95 * fight)[:, None]
            front += c["white"] * (st["post"][j] * soft(np.abs(fy - mid) - 0.22) * fight)[:, None]
        body = st["post"][j] * soft(np.abs(fy - mid) - tall)
        front += men[j] * (body * (0.62 + 0.38 * max(thump * drive, squash)) * alive)[:, None]
        front += c["white"] * (body * squash * 0.8)[:, None]
        front += c["ball"] * (st["dent"][j] * (0.55 + 0.35 * level) * fight)[:, None]
        if st["hit"][j] < 2.0 and fight > 0.01:  # the blow goes on round the cube
            wave = np.clip(1.4 - np.abs(st["far"][j] - 0.3 - 2.6 * st["hit"][j]) / 0.36, 0, 1) * st["side"]
            rgb += c["ball"] * (wave * (1 - st["hit"][j] / 2.0) * 1.5 * fight)[:, None]

    # --- sparring: the input again and again, better each phrase ---
    st["stepped"] += b
    st["puff"] += b
    skill = min(1.0, s.opened / 96) if not s.drops else 1.0
    tick = new if drive > 0.4 else h.note and st["stepped"] > 0.9
    if tick and spar > 0.3:
        st["step"] = (beat % 4 if drive > 0.4 else (st["step"] + 1) % 4)
        st["stepped"] = 0.0
        if st["step"] == 3:
            st["puff"] = 0.0
            st["charge"] = min(1.0, st["charge"] + 0.10 + 0.10 * skill)
    if act:
        st["charge"] = 0.0
    if spar > 0.01:
        glow = max(0.35, float(np.exp(-st["stepped"] / 1.2)))
        for i, part in enumerate(st["roll"][0]):
            on = 1.0 if i == st["step"] else 0.35 if i < st["step"] else 0.0
            front += c["violet"] * (part * on * (0.4 + 0.6 * glow) * spar * alive)[:, None]
            front += c["white"] * (part * (i == st["step"]) * glow * 0.45 * spar * alive)[:, None]
        # lemon keeps guard: its corner answers every other beat
        guard = thump * drive * (beat % 2)
        front += c["lemon"] * ((st["roll"][1][1] | st["roll"][1][2]) * (0.10 + 0.55 * guard) * spar * alive)[:, None]
        held = st["charge"] * (0.45 + 0.35 * level + 0.2 * float(ear.lift))
        ball = soft(np.hypot(fx + 1.15, fy + 1.15) - 0.25 - 0.75 * st["charge"], 0.05) * (st["grain"] < 0.35 + 0.5 * held)
        front += c["ball"] * (ball * held * spar)[:, None]
        if st["puff"] < 2.0:  # not yet: a cough of grey that gets a little further each time
            head = -0.9 + (0.7 + 1.0 * skill) * (1 - float(np.exp(-st["puff"] * 1.6)))
            smoke = st["low"] * soft(np.abs(fx - head) - 0.16 - 0.16 * st["puff"], 0.05) * (st["grain"] > 0.25 + 0.3 * st["puff"])
            front += c["puff"] * (smoke * (1 - st["puff"] / 2) * 1.5 * spar * alive)[:, None]

    # --- the fireballs, the brightest thing there is ---
    if fight > 0.01 and scene != 2:
        shots = []  # (place, direction, half width)
        if scene == 1:  # both throw, and they clash in the middle
            q = t % 4
            if q < 2:
                far = min(1.0, q) ** 1.3
                shots = [(-1.3 + 1.05 * far, 1, 0.42), (1.3 - 1.05 * far, -1, 0.42)]
                if q > 1:
                    shots = []
                    burst = st["rail"] * soft(np.abs(np.abs(fx) - 1.3 * (q - 1)) - 0.26 * (2 - q), 0.04)
                    core = st["rail"] * soft(np.abs(fx) - 0.5 * (2 - q))
                    front += c["ball"] * (burst * (2.2 - q) * 1.2 * fight)[:, None]
                    front += c["white"] * (core * fight)[:, None]
            else:  # they answer with one each, the left one first
                left = q < 3
                far = q % 1
                shots = [(-1.3 + 2.6 * far, 1, 0.5) if left else (1.3 - 2.6 * far, -1, 0.5)]
        elif p >= 1:
            way = 1 if who == 0 else -1
            shots = [(way * (-1.45 + 2.75 * (p - 1) ** 0.85), way, 0.85 if s.since < 1.2 or scene == 3 else 0.62)]
        elif scene == 3:  # the super: the beam holds behind the ball and thins away
            way = 1 if who == 1 else -1
            beam = st["rail"] * (np.sin(9 * way * fx - 14 * t) > -0.2 - 0.8 * (1 - p)) * (1 - p)
            front += c["ball"] * (beam * 0.9 * fight)[:, None]
        for at, way, wide in shots:
            along = way * (fx - at)
            core = soft(np.abs(along) - wide * 0.55, 0.04)
            tail = np.clip(1 + along / (2.2 * wide), 0, 1) * (along < 0) * (st["grain"] < 0.55 + 0.4 * level)
            face = 0.75 * soft(np.abs(along) - wide) + 0.7 * tail
            front += c["ball"] * (face * fight * (0.8 + 0.2 * level))[:, None]
            front += c["white"] * (core * fight * 0.95)[:, None]
            depth = np.clip(1.5 - np.abs(x - at) / (0.6 * wide), 0, 1) * st["side"]
            rgb += c["ball"] * (depth * 0.55 * fight)[:, None]
        if p < 1 and scene != 1:  # the counter: the next one rolls the input, quick and clean
            step = min(2, int(p * 4))
            for i, part in enumerate(st["roll"][who][: step + 1]):
                front += men[who] * (part * (0.9 if i == step else 0.5) * fight)[:, None]
                front += c["white"] * (part * (i == step) * 0.5 * fight)[:, None]
    rgb[k] += front
    rgb *= float(s.light)


def who_lands(beat):
    """Who threw the ball that lands on this beat."""
    return int(np.floor(beat / 2)) % 2
