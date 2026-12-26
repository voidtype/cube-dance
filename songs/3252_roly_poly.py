"""A roly-poly man who can't be knocked down. He is a solid too big for the cube, so the frame cuts him: a wide
pillar-box red foot on the floor square, and a chalk-white head on the top rails with two calm black eyes on every
side. Each clap shoves him, further every phrase, his long blue shadow swinging the other way, and the bass rocks
him back up. When the beat goes he lies flat out on the floor, barely breathing, eyes shut. The drop
brings him back faster than he fell, and he overshoots. Later he wobbles round like a coin, and spins on his foot.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, ball

API = 1
SONG = {"title": "MANT - Coming Back (Original Mix) [sickworldmusic]", "artist": "", "bpm": 125.0, "seconds": 340}
SWATCHES = {"red": "#ff1408", "chalk": "#fff3e2", "shadow": "#1238c8", "mouth": "#ff2a10"}


def setup(cube):
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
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
    up = s.drive > 0.5 or ear.drive > 0.7 and s.opened >= 8  # he hears the beat before the score is sure

    st["still"] = 0.0 if up else st["still"] + beats
    st["back"] += beats
    rise = (s.drop or up and st["down"] > 0.6) and st["back"] > 12

    # He goes over when the beat does, and lies there
    flat = 0.0 if up or s.opened < 8 else min(1.0, st["still"] / 3)
    st["down"] += (flat - st["down"]) * (1 - np.exp(-beats / (0.12 if flat < st["down"] else 0.8)))
    if rise:
        st["back"] = 0.0
        st["down"], st["thud"], st["claps"] = 0.0, 0.0, 0
        st["speed"] = -4.2 * st["to"]
        st["lean"] = 0.9 * st["to"]

    # A clap is the second and fourth beat, or anything as sharp in between
    clap = up and st["wait"] > 1.4 and (ear.snap or ear.beat and ear.beats % 2 == 0)
    if clap:
        st["wait"] = 0.0
        st["claps"] += 1
        st["way"] += TAU * (0.5 if scene in (0, 3) else 0.19) + (0.35 if st["claps"] % 8 == 0 else 0)
        st["to"] = np.array([np.cos(st["way"]), np.sin(st["way"])])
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
    behind = np.arctan2(-way[1], -way[0]) / TAU
    gap = np.abs((g.around - behind + 0.5) % 1.0 - 0.5)
    long = np.clip(0.25 + 1.5 * tilt, 0, 2)
    shade = (gap < 0.075) * (xyz[:, 1] < -1.3 + 1.6 * long) * np.clip(4 * size, 0, 1)
    rgb += c["shadow"] * (shade * (0.45 + 0.35 * s.storm) * (1 - 0.6 * st["down"]) * alive)[:, None]

    # The landing: a red ring thrown out along the floor and up the posts
    if st["thud"] < 3:
        far = np.hypot(xyz[:, 0], xyz[:, 2]) + xyz[:, 1] + 1.3
        wave = np.clip((0.16 - np.abs(far - 0.9 - 1.5 * st["thud"])) * 20, 0, 1)
        rgb += c["red"] * (wave * (1 - st["thud"] / 3) * 1.1)[:, None]

    glow = (1 - 0.72 * st["down"]) * alive
    body = np.clip(-base * 30, 0, 1)
    rgb *= (1 - body)[:, None]  # no shadow falls on his own foot
    red = body * (0.62 + 0.38 * ear.thump * up)
    rgb += c["red"] * (red * glow)[:, None]
    # His belt: one clean line round each post, tipping with him
    level = xyz[:, 1] + 0.45 - (xyz[:, 0] * way[0] + xyz[:, 2] * way[1]) * -0.55 * np.sin(tilt)
    belt = (np.abs(level) < 0.055) * g.post * (1 - st["down"])
    rgb += c["red"] * (belt * 0.9 * glow)[:, None]
    rgb *= s.light

    # The face. Along each side, two black eyes, and a mouth that opens for the voice.
    white = np.clip(-skull * 30, 0, 1)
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
