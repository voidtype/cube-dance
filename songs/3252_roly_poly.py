"""A roly-poly man who can't be knocked down. He is a solid too big for the cube, so the frame cuts him: a wide
pillar-box red foot on the floor square, and a chalk-white head on the top rails with two calm black eyes on every
side. Each clap shoves him, further every phrase, his long blue shadow swinging the other way, and the bass rocks
him back up. When the beat goes he lies flat out on the floor, barely breathing, eyes shut. When the bass lands he
is up in one move: his white face fills the front of the roof, a front post goes white from top to bottom, and the
red foot flares out along the front of the floor. He rocks across to the other post, and then the claps get him. Later he wobbles round like a coin, and spins on his foot.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, ball

API = 1
SONG = {"title": "MANT - Coming Back (Original Mix) [sickworldmusic]", "artist": "", "bpm": 125.0, "seconds": 340}
SWATCHES = {"red": "#ff1408", "chalk": "#fff3e2", "shadow": "#1238c8", "mouth": "#ff2a10"}

# Where the bass comes back, in the song's own seconds, for a deck that says where it is
PINS = (15.66, 61.74, 123.18, 215.33, 246.08, 280.40)


class Weight:
    """The low end as it's heard right now, and the moment it lands after being away."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.env = self.slow = 0.0
        self.since, self.was, self.landed = 99.0, None, False

    def hear(self, f, beats):
        if f.discontinuity:
            self.clear()
        dt, wave = f.dt, f.audio.wave
        low = 0.4 * f.audio.bass
        if wave is not None and len(wave) >= 64:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            low = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        self.env = max(low, self.env * np.exp(-dt / 0.25))
        self.since += beats
        here = getattr(f.track, "elapsed", None) if f.track else None
        if here is not None:
            self.landed = self.was is not None and any(self.was < p <= here < self.was + 0.5 for p in PINS)
        else:
            self.landed = self.env > 0.32 and self.env > 3 * self.slow and self.since > 20
        self.was = here
        if self.landed:
            self.since = 0.0
        self.slow += (self.env - self.slow) * (1 - np.exp(-dt / 1.6))
        return self


def setup(cube):
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "weight": Weight(), "hand": 1.0, "front": cube.xyz[:, 2] > 0.93, "rear": cube.xyz[:, 2] < -0.93,
            "around": Place(cube).around.astype(np.float32),
            "lean": np.zeros(2), "speed": np.zeros(2), "way": 0.6, "down": 0.0, "look": 0.0, "still": 0.0, "back": 99.0, "mouth": 0.0,
            "claps": 0, "wait": 9.0, "thud": 9.0, "blink": 9.0, "round": 0.0, "wide": 0.0, "to": np.array([1.0, 0.0])}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    if f.discontinuity:
        st["lean"][:], st["speed"][:] = 0.0, 0.0
        st["down"], st["thud"] = 0.0, 9.0
    beats = min(dt / s.span, 0.25)
    alive = min(1.0, 3 * f.energy)
    st["wait"] += beats
    st["thud"] += beats
    st["blink"] += beats
    scene = s.scene % 4 if s.drops else 0
    w = st["weight"].hear(f, beats)
    held = w.since < 8  # just up: nobody knocks him down yet
    up = w.since < 20 or s.drive > 0.5 or ear.drive > 0.7 and s.opened >= 8  # he hears the beat before the score is sure

    st["still"] = 0.0 if up else st["still"] + beats
    st["back"] += beats
    rise = w.landed or (s.drop or up and st["down"] > 0.6) and st["back"] > 12 and w.since > 12

    # He goes over when the beat does, and lies there
    flat = 0.0 if up or s.opened < 8 else min(1.0, st["still"] / 3)
    st["down"] += (flat - st["down"]) * (1 - np.exp(-beats / (0.12 if flat < st["down"] else 0.8)))
    if rise:
        st["back"] = 0.0
        st["down"], st["thud"], st["claps"] = 0.0, 0.0, 0
        st["hand"] = -st["hand"]
        st["to"] = np.array([0.75 * st["hand"], 0.66])
        st["speed"], st["lean"] = 1.6 * st["to"], 0.35 * st["to"]

    # A clap is the second and fourth beat, or anything as sharp in between
    clap = up and not held and st["wait"] > 1.4 and (ear.snap or ear.beat and ear.beats % 2 == 0)
    if clap:
        st["wait"] = 0.0
        st["claps"] += 1
        st["way"] += TAU * (0.5 if scene in (0, 3) else 0.19) + (0.35 if st["claps"] % 8 == 0 else 0)
        # From side to side, and always towards the crowd
        st["to"] = np.array([np.cos(st["way"]), 0.35 + 0.65 * abs(np.sin(st["way"]))])
        st["to"] /= np.hypot(*st["to"])
        push = (1.0 + 0.9 * (st["claps"] % 16) / 16) * (1.3 if s.drops else 0.8)
        st["speed"] += push * st["to"]
        if st["claps"] % 8 == 0:
            st["blink"] = 0.0
    # A weighted foot: a spring that swings once in about three beats, stiffer with the bass
    stiff = 3.6 + 1.6 * ear.rumble
    steps = 3
    for _ in range(steps):
        st["speed"] += (-stiff * st["lean"] - 0.75 * st["speed"]) * (beats / steps)
        st["lean"] += st["speed"] * (beats / steps)
    if held:  # leaning out over the crowd, to one post for a bar and then the other
        rock = 1 if w.since < 4 else -1
        goal = np.array([0.30 * st["hand"] * rock, 0.34])
        st["speed"] += (goal - st["lean"]) * 9 * beats
    st["round"] = (st["round"] + beats / 4) % 1.0
    coin = up and s.drops and scene == 1
    st["wide"] += (coin - st["wide"]) * (1 - np.exp(-beats / 1.5))
    turn = np.array([np.cos(TAU * st["round"]), np.sin(TAU * st["round"])])
    breath = 0.05 * np.sin(TAU * f.t / (8 * s.span))
    lean = (st["lean"] + 0.5 * st["wide"] * turn) * (1 - st["down"]) + st["to"] * (1.42 + breath) * st["down"]
    size = float(np.hypot(*lean)) + 1e-6
    tilt = min(size, 1.5)
    way = lean / size

    # His head swings over from the foot, his foot rolls a little the other way
    head = np.array([way[0] * 2.45 * np.sin(tilt), -1.25 + 2.5 * np.cos(tilt), way[1] * 2.45 * np.sin(tilt)])
    foot = np.array([way[0] * 0.38 * tilt, -1.45, way[1] * 0.38 * tilt])
    st["look"] += beats * (0.25 if up and s.drops and scene == 2 else 0.0)
    skull = ball(xyz - head.astype(np.float32), 1.47)
    base = ball(xyz - foot.astype(np.float32), 1.52 + 0.10 * ear.thump * up)

    # The shadow, long and thin, on the side he isn't
    behind = np.arctan2(1.0, -1.0 if way[0] > 0 else 1.0) / TAU  # it falls on the other front post
    gap = np.abs((st["around"] - np.float32(behind) + 0.5) % 1.0 - 0.5)
    long = np.clip(0.25 + 1.5 * tilt, 0, 2)
    if not held:
        shade = (gap < 0.075) & (xyz[:, 1] < -1.3 + 1.6 * long)
        rgb[shade] = c["shadow"] * (min(1.0, 4 * size) * (0.45 + 0.35 * s.storm) * (1 - 0.6 * st["down"]) * alive)

    # The landing: a red ring thrown out along the floor and up the posts
    if st["thud"] < 3:
        far = np.hypot(xyz[:, 0], xyz[:, 2]) + xyz[:, 1] + 1.3
        wave = np.clip((0.16 - np.abs(far - 0.9 - 1.5 * st["thud"])) * 20, 0, 1)
        rgb += c["red"] * (wave * (1 - st["thud"] / 3) * 1.1)[:, None]

    glow = (1 - 0.72 * st["down"]) * alive
    foot_on = np.flatnonzero((base < 0) & ~st["rear"])  # no shadow falls on his own foot, and the far side stays dark
    rgb[foot_on] = c["red"] * ((0.62 + 0.38 * ear.thump * up) * glow)
    # His belt: one clean line round each post, tipping with him
    level = xyz[:, 1] + 0.45 - (xyz[:, 0] * way[0] + xyz[:, 2] * way[1]) * -0.55 * np.sin(tilt)
    belt = (np.abs(level) < 0.055) * g.post * (st["down"] < 0.3)
    rgb[belt > 0.5] += c["red"] * (0.9 * glow)
    rgb *= s.light

    # The face. Along each side, two black eyes, and a mouth that opens for the voice.
    white = np.clip(-skull * 30, 0, 1) * ~st["rear"]  # the far side stays dark
    side = np.where(np.abs(xyz[:, 0]) > np.abs(xyz[:, 2]), xyz[:, 2] - head[2], xyz[:, 0] - head[0])
    look = 0.16 * np.sin(TAU * st["look"])
    lid = 0.0 if st["down"] > 0.5 or st["blink"] < 0.35 else 1.0
    st["mouth"] += (max(h.level * h.on, 0.0) - st["mouth"]) * (1 - np.exp(-beats / 0.12))
    eyes = np.abs(np.abs(side - look) - 0.36) < 0.115 * lid
    lips = np.abs(side - look) < 0.17 * st["mouth"]
    white = white * ~eyes * ~(lips & (st["mouth"] > 0.2))
    bright = (0.78 + 0.3 * h.level) * (1 - 0.65 * st["down"]) * alive * s.hero_light
    rgb *= (1 - np.clip(-skull * 30, 0, 1))[:, None]  # the head hides what's behind it
    rgb += c["chalk"] * (white * bright)[:, None]
    rgb += c["mouth"] * (lips * (st["mouth"] > 0.2) * np.clip(-skull * 30, 0, 1) * bright)[:, None]

    # Up in one move, and held: face along the front of the roof, one post white, the foot flaring under it
    if held:
        front, x, y = st["front"], xyz[:, 0], xyz[:, 1]
        fade = 1.0 if w.since < 6 else 1 - 0.25 * (w.since - 6)
        hand = st["hand"] * (1 if w.since < 4 else -1)
        jump = min(1.0, w.since * 4 + 0.35)  # a quarter of a beat from the floor to the roof
        post = front & (x * hand > 0.93) & (y < -1.35 + 2.75 * jump)
        roof = front & (y > 0.93) & ((np.abs(np.abs(x - 0.2 * hand) - 0.36) > 0.14) | (st["blink"] < 0.35))
        pulse = 0.72 + 0.28 * float(np.exp(-(w.since % 1.0) / 0.35))
        floor = front & (y < -0.93) & (np.abs(x) < 0.5 + 3.5 * w.since)
        light = pulse * fade * alive
        rgb[front & (y > 0.93)] = 0.0  # his eyes are black
        rgb[floor] = c["red"] * light
        rgb[(post & ~(y > 0.93)) | roof & (jump > 0.6)] = c["chalk"] * light
        # the other post only gets the edge of the red
        other = front & (x * hand < -0.93) & (np.abs(y) < 0.93) & (y < -0.93 + 0.9 * pulse)
        rgb[other] = c["red"] * (0.8 * light)
