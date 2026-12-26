"""Three heads in a parked car. Three round satin silhouettes, cobalt, plum and wine, sit in a row along the top
of the front, against a strip of club-sign pink. On every beat all three jerk sideways together, always to the
same side, so hard that the last one thumps the post. Their reflections do it in the bonnet, along the bottom.

Whoever is singing gets the shine: each syllable lights a face. In a breakdown the pink goes off and they just
sway. At a chorus the whole car tips up on two wheels, heads, neon belt and all, with a spinning wheel in the air
and pink light spilling out underneath, and the middle one jerks the other way. Every four bars it drops back and
goes up on its other two wheels.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What Is Love", "artist": "", "bpm": 123.87, "seconds": 270}
SWATCHES = {"cobalt": "#0a34ff", "plum": "#8a0cc8", "wine": "#c00520", "pink": "#ff1f86", "shine": "#ffd9e4",
            "wheel": "#ffb060"}
SEATS = (-0.62, 0.0, 0.62)


def setup(cube):
    at = Place(cube)
    seen = np.flatnonzero(np.abs(at.z) > 0.7)
    front = at.z[seen] > 0
    f32 = lambda v: np.asarray(v, np.float32)
    return {
        "hero": Hero("voice", 250, 1100), "score": Score(fade=False), "seen": seen, "x": f32(at.x[seen]), "y": f32(at.y[seen]),
        "shade": f32(np.where(front, 1.0, 0.30)), "front": f32(front), "post": f32(at.post[seen] | at.corner[seen]),
        "top": f32(at.y[seen] > 0.7), "low": f32(at.y[seen] < -0.7),
        "belt": f32(np.abs(at.x[seen]) > 0.7),
        "jerk": 0.0, "tilt": 0.0, "side": 1, "bonk": 0.0, "back": 0.0, "clock": 0.0, "roll": 0.0, "sings": 0, "said": 0,
        "glow": np.zeros(3), "chorus": 0.0,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, dt = sc.ear, f.dt
    beats = dt / sc.span
    x, y, shade = s["x"], s["y"], s["shade"]
    if f.discontinuity:
        s["bonk"] = s["back"] = s["jerk"] = s["tilt"] = s["chorus"] = 0.0
        s["glow"][:] = 0
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    going = float(np.clip((sc.drive - 0.3) / 0.3, 0, 1))
    up = sc.storm > 0.6 and going > 0.3 or sc.since < 4
    s["chorus"] += (up - s["chorus"]) * (1 - np.exp(-beats / (0.25 if up else 1.0)))
    chorus = s["chorus"]
    # The last bar before a chorus: the sign and the reflections go out and the heads sink
    hold = float(np.clip(sc.togo / 4, 0.0, 1.0)) if sc.togo < 4 else 1.0

    # --- the jerk: there on the beat, back by the next -------------------------------------------
    s["bonk"] *= np.exp(-beats / 0.45)
    s["back"] *= np.exp(-beats / 0.5)
    if sc.drop:
        s["side"] = 1 if sc.drops % 2 else -1
    if ear.beat:
        if not up and ear.beats % 32 == 0 or up and sc.since > 8 and ear.beats % 16 == 0:
            s["side"] = -s["side"]
        s["bonk"] = 1.0
        if ear.beats % 2:
            s["back"] = 1.0
    there = (0.36 - 0.10 * chorus) * s["bonk"] ** 0.7 * going + (1 - going) * 0.24 * np.sin(s["clock"] * np.pi / 4)
    s["jerk"] += (there - s["jerk"]) * (1 - np.exp(-dt / 0.028))
    jerk = s["jerk"] * (s["side"] if going > 0.3 else 1)

    # --- the car: up on two wheels in a chorus -------------------------------------------------------
    lean = s["side"] * (0.38 * chorus + 0.03 * s["bonk"] * going) * hold
    s["tilt"] += (lean - s["tilt"]) * (1 - np.exp(-beats / 0.22))
    co, si = np.float32(np.cos(s["tilt"])), np.float32(np.sin(s["tilt"]))
    u, v = co * x - si * y, si * x + co * y               # where each light is, as the car sees it
    seat = 0.85 - 0.05 * abs(s["tilt"]) / 0.38 - 0.10 * (1 - hold)

    # --- club-sign pink ---------------------------------------------------------------------------------
    sign = s["top"] * shade * np.float32((0.30 + 0.45 * ear.air + 0.25 * s["back"]) * going * hold * (1 - 0.75 * chorus))
    tail = np.zeros_like(x)
    car = np.zeros((len(x), 3), np.float32)             # everything the crowd sees, added in one go at the end
    for sx, col, k in zip(SEATS, ("cobalt", "plum", "wine"), range(3)):
        way = -1.0 if k == 1 and chorus > 0.5 else 1.0
        off = u - np.float32(sx + way * jerk)
        far = np.sqrt(off * off + np.square(v - np.float32(seat)))
        sign *= far > 0.31                               # a dark outline
        s["glow"][k] *= np.exp(-beats / 0.9)
        face = np.clip((0.255 - far) / 0.03, 0, 1) * shade
        satin = np.clip(1 - np.abs(off + np.float32(0.09 * way * np.sign(jerk or 1) - 0.4 * jerk)) / 0.07, 0, 1) * face
        lit = 0.75 + 0.25 * s["bonk"] + 0.35 * chorus
        car += face[:, None] * (c[col] * np.float32(lit)) \
            + satin[:, None] * (c["shine"] * np.float32(0.35 + 0.3 * s["bonk"])) \
            + (face * np.float32(s["glow"][k] * h.level))[:, None] * (c["shine"] * 0.8)
        # The same head in the bonnet, thinner and darker. It's gone while the car is in the air.
        if chorus < 0.9:
            near = (np.abs(off) < 0.17) * s["low"] * s["front"]
            car += (near * np.float32((0.35 + 0.3 * s["bonk"]) * (1 - chorus) * hold))[:, None] * c[col]
    tail += sign

    # The outer head thumps the post, and it rings down from the top
    end = np.sign(s["side"])
    thump = s["bonk"] ** 1.3 * going * hold * (1 - 0.5 * chorus)
    ring = (x * end > 0.7) * (y > 1 - np.float32(1.5 * (1 - s["bonk"]) + 0.25)) * (y < 0.75) * s["front"]
    car += (ring * np.float32(thump))[:, None] * c["wine" if end > 0 else "cobalt"]

    # The neon belt round the doors, level with the car and not with the ground
    belt = (np.abs(v + 0.12) < np.float32(0.085 + 0.05 * chorus)) * s["belt"] * shade
    tail += belt * np.float32((0.35 + 0.65 * s["back"]) * going * hold)
    if chorus > 0.05:                                      # the light underneath, wide on the two and four
        wide = np.float32(0.62 + 0.38 * s["back"])
        under = s["low"] * (np.abs(x) < wide) * s["shade"]
        sill = (np.abs(v + 0.62) < 0.10) * s["belt"] * shade
        door = (np.abs(v + 0.37) < 0.16) * s["belt"] * shade     # the doors take the kick
        tail += np.float32(chorus) * (under * np.float32(0.6 + 0.4 * s["back"]) + sill)
        car += (door * np.float32(chorus * (0.25 + 0.75 * s["bonk"])))[:, None] * c["plum"]
        # Two wheels: one on the road, one spinning in the air
        s["roll"] += beats * 0.5
        for wx in (-0.86, 0.86):
            du, dv = u - np.float32(wx), v + np.float32(0.86)
            aloft = wx * s["side"] > 0
            ids = np.flatnonzero((du * du + dv * dv < 0.32**2) & (s["front"] > 0))
            lit = np.full(len(ids), chorus * (0.55 + 0.45 * s["bonk"]), np.float32)
            if aloft:
                turn = np.arctan2(dv[ids], du[ids]) / np.pi + s["roll"]
                lit = (np.abs(turn % 1.0 - 0.5) < 0.30) * np.float32(chorus)
            tail[ids] = 0
            car[ids] = lit[:, None] * c["wheel"]
    car += tail.astype(np.float32)[:, None] * c["pink"]

    # --- the singer: one of the three gets the shine, and passes it on every few words ------------------
    if h.note:
        s["said"] += 1
        if s["said"] % 3 == 0:
            s["sings"] = (s["sings"] + 1) % 3
        s["glow"][s["sings"]] = 1.0
    elif h.on:
        s["glow"][s["sings"]] = max(s["glow"][s["sings"]], 0.6)
    rgb[s["seen"]] += car * np.float32(alive * (0.55 + 0.45 * hold))
