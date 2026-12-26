"""The phantom traffic jam, the one with no cause. Fat cars stream round the front of the cube on a ring
road, white when they roll and red when they brake, and the hold-up itself crawls backwards through them.
Every kick shunts the queue, snares set off amber hazard lights, the distorted riff is everybody leaning
on the brakes. When the weight comes back it's total gridlock, blazing red all round, then the road clears."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justice - † - 05 - Phantom", "artist": "", "bpm": 116.99, "seconds": 262}
SWATCHES = {"brake": "#ff1206", "lamp": "#dfeaff", "hazard": "#ff8c00"}
TAU = 2 * np.pi
CARS = 12


def lap(u, v):
    """0-1 once round a square, from the bottom left corner, by where you are on the wall."""
    top = np.abs(v) >= np.abs(u)
    way = np.where(top, np.where(v < 0, (u + 1) / 2, 2 + (1 - u) / 2), np.where(u > 0, 1 + (v + 1) / 2, 3 + (1 - v) / 2))
    return (way / 4 % 1.0).astype(np.float32)


def setup(cube):
    p = Place(cube)
    front, back = p.z > 0.7, p.z < -0.7
    slip = ~front & ~back
    u, v = np.clip(p.x / 0.86, -1, 1), np.clip(p.y / 0.86, -1, 1)
    return {
        "hero": Hero("stab", 350, 2000), "score": Score(fade=False), "front": np.flatnonzero(front), "back": np.flatnonzero(back), "slip": slip,
        "loop": lap(u, v), "z": ((p.z + 1) / 2).astype(np.float32), "right": p.x > 0, "roof": p.y > 0,
        "road": 0.0, "wave": 0.0, "shove": 0.0, "side": 0.0, "lock": 0.0, "since": 99.0, "locks": 0, "riff": 0.0,
        "fast": 0.0, "slow": 0.0, "peak": 1e-3, "air": 0.0, "airpeak": 1e-3, "weight": 0.4, "hazard": 0.0, "count": 0, "bunch": 0.6,
    }


def traffic(where, road, wave, bunch, jams, length):
    """Cars on a ring. Bunched where the jam is, spread out elsewhere. Gives light, brake and nose."""
    q = np.arange(CARS) / CARS
    turn = TAU * jams * (q + wave)
    cars = (q + road + bunch * np.sin(turn) / (TAU * jams)) % 1.0
    brake = np.clip(0.5 - 0.95 * np.cos(turn), 0, 1)  # where they stand closest
    off = where[:, None] - cars[None].astype(np.float32)
    off -= np.rint(off)
    near = np.abs(off).argmin(axis=1)
    d = off[np.arange(len(where)), near]
    on = np.clip((length - np.abs(d)) * 260 + 0.5, 0, 1)
    return on, brake[near], d / length, near


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1

    # How heavy it is right now, against the heaviest lately. This song has no marked choruses to go by.
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1)
        n = len(mono) // 16
        low = float(np.sqrt(np.square(mono[:n * 16].reshape(n, 16).mean(axis=1)).mean()))
        high = float(np.sqrt(np.square(np.diff(mono)).mean()))
    else:
        low, high = f.audio.bass * 0.3, f.audio.treble * 0.1
    if f.discontinuity:
        m.update(since=99.0, lock=0.0, slow=low, fast=low)
    m["fast"] += (low - m["fast"]) * (1 - np.exp(-dt / 0.30))
    m["slow"] += (low - m["slow"]) * (1 - np.exp(-dt / 3.0))
    m["air"] += (high - m["air"]) * (1 - np.exp(-dt / 0.5))
    m["peak"] = max(m["fast"], m["peak"] * np.exp(-dt / 60), 1e-3)
    m["airpeak"] = max(m["air"], m["airpeak"] * np.exp(-dt / 60), 1e-3)
    now = np.clip(0.75 * m["fast"] / m["peak"] + 0.45 * m["air"] / m["airpeak"], 0, 1)
    m["weight"] += (now - m["weight"]) * (1 - np.exp(-dt / (0.12 if now > m["weight"] else 0.6)))
    heavy = float(np.clip((m["weight"] - 0.40) / 0.40, 0, 1))
    m["since"] = min(999.0, m["since"] + beats)
    if m["since"] > 14 and m["count"] > 16 and m["fast"] > 1.45 * m["slow"] and heavy > 0.5:
        m["since"], m["lock"] = 0.0, 1.0
        m["locks"] += 1
    if m["since"] > 8:
        m["lock"] *= np.exp(-beats / 0.8)
    lock = m["lock"]

    if ear.beat:
        m["count"] += 1
    act = m["count"] // 32
    jams = 1 + act % 2
    turned = 1 if act % 4 < 2 else -1  # every other act the traffic goes round the other way
    if ear.kick or ear.beat:
        m["shove"] += 0.030 if lock > 0.5 else 0.022
    if h.note:
        m["riff"] = 1.0
    m["riff"] = max(m["riff"] * np.exp(-beats / 0.45), 0.55 * h.level)
    m["hazard"] = 1.0 if ear.snap else m["hazard"] * np.exp(-beats / 0.30)
    go = m["shove"] * (1 - np.exp(-beats / 0.12))
    m["shove"] -= go
    m["bunch"] += ((0.25 if lock > 0.5 else 0.62) - m["bunch"]) * (1 - np.exp(-beats / 0.8))
    pace = (0.035 + 0.035 * heavy) * (1 - 0.8 * lock)
    m["road"] = (m["road"] + way * turned * (0.45 * beats * pace + go)) % 1.0
    m["wave"] = (m["wave"] + way * turned * (beats * pace + 0.6 * go)) % 1.0
    m["side"] = (m["side"] + way * (0.10 * beats * (0.4 + heavy) * (1 - 0.8 * lock) + 2 * go)) % 1.0

    front, back, slip = m["front"], m["back"], m["slip"]
    red, white, amber = c["brake"], c["lamp"], c["hazard"]
    thump, riff = ear.thump, m["riff"]
    long = 0.013 + 0.006 * heavy + 0.012 * lock

    def paint(which, road, wave_, power, ahead):
        on, brake, d, near = traffic(m["loop"][which], road, wave_, m["bunch"], jams, long)
        light = np.zeros((len(which), 3), np.float32)
        brake = np.maximum(brake, lock)
        front_end = np.clip((d * ahead - 0.15) * 6, 0, 1)  # the headlamp half of the car
        rolling = (1 - brake) * (0.35 + 0.65 * front_end)
        stopped = brake * (0.40 + 0.60 * np.maximum(riff, thump * (0.4 + 0.6 * lock)))
        shine = power * (0.35 + 0.65 * heavy + 0.25 * lock) * on
        light += (shine * rolling)[:, None] * (white * front_end[:, None] + red * 0.7 * (1 - front_end[:, None]))
        light += (shine * stopped)[:, None] * red
        blink = m["hazard"] * power * on * (np.abs(d) > 0.55) * (near % 2 == m["count"] // 2 % 2) * (0.3 + 0.7 * heavy)
        light += blink[:, None] * amber
        # Red light thrown on the road behind the queue
        light += (power * brake * (1 - on) * (0.05 + 0.05 * lock) * heavy * riff)[:, None] * red
        rgb[which] += light

    # The front ring road is the show. The far one goes the other way, dimmer.
    paint(front, m["road"], m["wave"], 1.0, turned * way)
    if heavy > 0.02:
        paint(back, 1 - m["road"], 1 - m["wave"], 0.45 * heavy, -turned * way)
    # Slip roads front to back: headlamps come at you on one side, tail lights leave on the other
    z = np.where(m["right"], m["z"], 1 - m["z"])
    d = (3 * z - 3 * m["side"] + 0.5 * m["roof"]) % 1.0
    car = np.clip((0.11 + 0.07 * heavy + 0.13 * lock - np.abs(d - 0.5)) * 24 + 0.5, 0, 1) * slip
    tint = np.where(m["right"][:, None] & (lock < 0.5), white, red)
    rgb += (car * (0.12 + 0.55 * heavy) * (0.6 + 0.4 * thump))[:, None] * tint
    rgb *= min(1.0, 4 * f.energy) * (1.0 + 0.15 * lock)
