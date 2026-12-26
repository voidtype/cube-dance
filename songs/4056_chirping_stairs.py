"""Clap at the foot of a certain stone pyramid and it answers like a bird.

Two warm palms smack together in the middle of the front floor edge. The crack splits and climbs the steps:
out along the floor, up both front posts one hard tread at a time, and in along the roof. What comes back down
isn't a clap but a sliding chirp of kingfisher green. The singer is the bird itself, perched on the front, and every
syllable moves it on with its long tail behind. Kicks stamp the clay plaza round the foot.
In the chorus the whole plaza claps: a volley climbs all four sides at once and every side answers, and
the bird bursts from the top step as a mirrored pair with crimson breasts. The second chorus throws its volleys
down the stairs as well as up, the third has two pairs of birds. The bridge is the pyramid by moonlight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Clap Your Hands", "artist": "Sia", "bpm": 120.0, "seconds": 238}
SWATCHES = {"stone": "#ffc878", "palm": "#ff6a2a", "clay": "#c8260c", "chirp": "#00ff8c", "tail": "#00b89c",
            "breast": "#ff0a3c", "moon": "#2438c8", "white": "#fff4dc"}
TREADS = 5  # to a unit: half a floor edge is one unit, a post is two
LAST = 4 * TREADS


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = np.clip(p[np.arange(cube.n), axis], -1, 1)
    # The stair: 0 in the middle of a floor edge, 1 at its corner, 3 at the top of the post, 4 mid roof
    u = np.where(axis == 1, 2 + along, np.where(at.y < 0, np.abs(along), 4 - np.abs(along)))
    u = np.clip(u, 0, 3.999).astype(np.float32)
    step = (u * TREADS).astype(int)
    tread = ((u * TREADS) % 1.0 < 0.80).astype(np.float32)  # a dark joint between the stones
    front = at.z > 0.6
    # Once round the front face, 0-4 from the middle of the roof, for the bird
    x, y = np.clip(at.x, -1, 1), np.clip(at.y, -1, 1)
    side = np.abs(at.x) > np.abs(at.y)
    half = np.where(side, 1 + (1 - y), np.where(at.y > 0, np.abs(x), 4 - np.abs(x)))
    ring = np.where(x >= 0, half, 8 - half).astype(np.float32)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "u": u, "step": step, "tread": tread,
            "front": front, "x": at.x.astype(np.float32), "ring": ring,
            "far": np.where(front, 1.0, np.where(at.z > -0.6, 0.55, 0.3)).astype(np.float32),
            "floor": ((at.y < -0.6) & (axis != 1)).astype(np.float32),
            "palmline": front & (at.y < -0.6) & (axis == 0),
            "claps": [], "gap": 9.0, "bird": 0.0, "goal": 0.0, "stamp": 0.0, "sun": 0.0, "clapped": 0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["claps"].clear()
        q["gap"] = 9.0
    alive = min(1.0, 4 * f.energy)
    big = float(np.clip(s.storm * 1.15 - 0.45, 0, 1)) if s.since < 900 else 0.0
    if s.since < 16:
        big = 1.0
    calm = 1 - s.drive
    q["sun"] += (big - q["sun"]) * (1 - np.exp(-f.dt / (0.05 if big > q["sun"] else 0.6)))
    sun = q["sun"]
    q["gap"] += beats

    # --- the clap: heard as a snap, or taken from the beat if the snare is buried
    every = 0.9 if sun > 0.5 else 1.75
    if s.drop or ear.snap and q["gap"] > every or ear.beat and q["gap"] > every + 0.3 and s.drive > 0.4:
        q["claps"] = q["claps"][-4:] + [0.0]
        q["gap"] = 0.0
        q["clapped"] += 1
    q["claps"] = [a + beats for a in q["claps"] if a < 4]

    treads = np.arange(LAST, dtype=np.float32) / LAST
    stone = np.zeros(LAST, np.float32)
    white = np.zeros(LAST, np.float32)
    streak = np.zeros(f.cube.n, np.float32)
    stay = 0.38 - 0.08 * sun  # each tread is lit hard, then falls back into shadow
    for age in q["claps"]:
        ways = (treads,) if s.drops != 2 or sun < 0.3 else (treads, 1 - treads)
        for way in ways:
            behind = age - 0.75 * way  # three quarters of a beat to the top
            seen = behind > 0
            stone = np.maximum(stone, seen * (behind < stay) * (1 - 0.5 * behind / stay))
            white = np.maximum(white, seen * np.exp(-np.maximum(behind, 0) / 0.09))
        back = (age - 0.80) / 0.85  # and the chirp slides down, fast at first
        if 0 < back < 1.25:
            head = 4.2 - 4.4 * min(back, 1.25) ** 0.62
            d = q["u"] - head
            streak = np.maximum(streak, np.where((d > 0) & (d < 0.8), np.clip(1.3 - 1.3 * d / 0.95, 0, 1), 0) * min(1.0, 5 * (1.25 - back)))

    # --- the pyramid at rest: every other terrace catches the sun, and the sun moves on with the scene
    scene = int(s.scene)
    order = np.arange(LAST)
    lit = (order + scene) % 3 == 0
    rest = lit * (0.34 + 0.14 * sun) * (0.35 + 0.65 * s.drive)
    day = np.maximum(rest[q["step"]] * q["front"], 0.9 * stone[q["step"]])
    reach = q["far"] + (1 - q["far"]) * sun
    hold = 1.0 if s.togo > 4 else 0.45 + 0.55 * float(np.clip((s.togo - 1) / 3, 0, 1))  # the plaza hushes
    day = day * q["tread"] * reach * (0.7 + 0.3 * sun) * hold * alive
    rgb += c["stone"] * day[:, None]
    rgb += c["white"] * (white[q["step"]] * q["tread"] * reach * (0.6 + 0.4 * sun) * hold * alive)[:, None]
    if calm > 0.05:  # moonlight on the terraces that the sun leaves out
        moon = (order % 2 == scene % 2)[q["step"]] * q["tread"] * (0.12 + 0.05 * q["u"])
        rgb += c["moon"] * (moon * calm * alive * 1.5)[:, None]

    # --- the kick stamps on the plaza
    q["stamp"] = 1.0 if ear.kick else q["stamp"] * np.exp(-beats / 0.32)
    rgb += c["clay"] * (q["floor"] * np.clip(1.5 * q["stamp"] - 0.4, 0.09, 1) * reach * s.drive * alive * hold)[:, None]

    # --- two palms, opening after a clap and closing for the next one
    turn = min(1.0, q["gap"] / (1.0 if sun > 0.5 else 2.0))
    apart = 0.62 * np.sin(np.pi * turn ** 1.3) ** 0.8 if turn < 1 else 0.0
    line = q["palmline"]
    hand = np.clip((0.21 - np.abs(np.abs(q["x"][line]) - apart - 0.20)) * 25, 0, 1)
    smack = np.exp(-q["gap"] / 0.18)
    rgb[line] *= (1 - hand)[:, None]
    rgb[line] += (c["palm"] * (0.75 * alive) + c["white"] * (0.9 * smack))[None] * hand[:, None]
    rgb *= 1 - 0.3 * h.shine * (1 - 0.6 * sun)
    rgb *= s.light

    # --- the echo and the bird, the brightest things here
    rgb += c["chirp"] * (streak * np.where(q["front"], 1, 0.6 * sun) * (0.95 - 0.25 * sun) * alive * s.hero_light)[:, None]
    if s.drop:
        q["bird"], q["goal"] = 0.0, 1.0
    if h.note:
        q["goal"] += 0.75
    q["goal"] += beats * (0.10 + 0.65 * sun)
    q["goal"] = min(q["goal"], q["bird"] + 2.5)
    q["bird"] += (q["goal"] - q["bird"]) * (1 - np.exp(-beats / 0.22))
    show = min(1.0, 0.35 * sun + 0.25 * calm + h.shine) * alive * s.hero_light
    if show > 0.02:
        length = 1.2 + 0.8 * h.held
        ways = [(1, 0.0)] + ([(-1, 0.0)] if sun > 0.4 else []) + ([(1, 4.0), (-1, 4.0)] if sun > 0.4 and s.drops >= 3 else [])
        tail, body, breast = (np.zeros(f.cube.n, np.float32) for _ in range(3))
        for sign, start in ways:
            d = (start + q["bird"] - sign * q["ring"]) % 8.0
            tail = np.maximum(tail, np.clip(1 - d / length, 0, 1) ** 0.7)
            body = np.maximum(body, (d < 0.26).astype(np.float32))
            breast = np.maximum(breast, ((d >= 0.26) & (d < 0.55)).astype(np.float32))
        near = q["front"] * show
        rgb *= (1 - 0.85 * near * np.maximum(tail > 0.05, body))[:, None]
        rgb += c["tail"] * (tail * (1 - body) * (1 - breast) * near * 0.95)[:, None]
        rgb += c["breast"] * (breast * near)[:, None]
        rgb += (c["chirp"] * 0.6 + c["white"] * 0.5) * (body * near)[:, None]
