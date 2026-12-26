"""A parked car with the coast cranked past behind it on a painted scroll. Two fat whitewall tyres stand
dead still in the two bottom corners at the front. Behind them hand-drawn terracotta hills, a pale jade ridge and
the odd palm slide from right to left, and every wah of the bass makes the crank slip, so it all jolts.

The intro draws the scenery one layer at a time. A breakdown stops the crank: one bare pencil horizon, and a small
sun going down on it. The drop rips the scroll along a jagged line with white paper edges and real gold sun
pours sideways through the hole, the tyres throwing long shadows. Then palms cross the sun as black shapes, the
car hops on its hydraulics, and the sea comes up in jade. The second drop has the sun low in the middle and the crank
run backwards.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "California", "artist": "Alex Senna & Flexb & Shapeless", "bpm": 124.0, "seconds": 340}
SWATCHES = {"clay": "#e8481a", "jade": "#5fe0a8", "gold": "#ffb01c", "white": "#fff0dc"}
TABLE = 1024  # steps in one length of scroll, 64 to a half cube


def hard(d, w=0.04):
    """1 where d is negative, with a hard side."""
    return np.minimum(np.maximum(0.5 - d * (1 / w), 0), 1)


def wrap(a, n=1.0):
    return a - n * np.floor(a * (1 / n))


def far(a, b):
    return np.sqrt(a * a + b * b)


def painted(rng, waves):
    """A hand-drawn line that joins up with itself, -1 to 1."""
    x = np.arange(TABLE) / TABLE * 2 * np.pi
    line = sum(np.sin(x * n + rng.uniform(0, 6.28)) * a for n, a in waves)
    return (line / np.abs(line).max()).astype(np.float32)


def setup(cube):
    x, y, z = (cube.xyz / 1.33).T.astype(np.float32)
    rng = cube.rng
    # the scroll is one strip wrapped round the cube: -1 to 1 is the front, then down the sides to the back
    side = np.where(x >= 0, 1, -1)
    v = np.where(z >= np.abs(x) - 0.02, x, np.where(np.abs(x) >= np.abs(z), side * (2 - z), side * (4 - np.abs(x)))).astype(np.float32)
    # brush strokes: uneven dabs with dry gaps between
    dabs, at = np.zeros(TABLE, np.float32), 0
    while at < TABLE:
        on, off = int(rng.integers(14, 40)), int(rng.integers(8, 26))
        dabs[at:at + on] = rng.uniform(0.55, 1.0)
        at += on + off
    return {"hero": Hero("bass", 45, 240), "score": Score(), "v": v, "y": y,
            "mid": np.clip(v, -1, 1), "on": False, "hits": 0.0, "snap": 0.0,
            "hubs": [((x + 1) ** 2 + (z - 1) ** 2, -1.0), ((x - 1) ** 2 + (z - 1) ** 2, 1.0)],
            "near": painted(rng, ((5, 1.0), (9, 0.7), (17, 0.35), (33, 0.18))),
            "ridge": painted(rng, ((4, 1.0), (7, 0.6), (13, 0.4))),
            "rip": painted(rng, ((11, 1.0), (23, 0.8), (47, 0.7), (90, 0.5))), "dabs": dabs,
            "crank": 0.0, "slip": 0.0, "jolt": 0.0, "roll": 0.0, "hop": [0.0, 0.0], "fall": [0.0, 0.0], "tear": 0.0,
            "age": 0.0, "kick": 0.0, "low": 0.0, "side": 0}


def render(f, rgb):
    k, c, dt = f.state, f.colour, f.dt
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear, v, y = s.ear, k["v"], k["y"]
    beats = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        k["age"], k["tear"] = 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    k["age"] += beats * (f.energy > 0.1)
    drive = float(s.drive)
    calm = min(1.0, max(0.0, (s.calm - 4) / 6)) if s.storm < 0.5 and not k["on"] else 0.0
    late = s.drops >= 2
    # full power long after the marked chorus too, so go by the beat itself
    # two kicks close together after a short gap count at once, before the level has caught up
    k["hits"] = k["hits"] * math.exp(-beats / 3) + (ear.kick and ear.rumble > 0.5)
    if (drive > 0.6 or k["hits"] > 1.4) and s.drops or s.storm > 0.6:
        k["on"] = True
    elif drive < 0.35 and s.storm < 0.5 and k["hits"] < 0.8:
        k["on"] = False
    storm = k["on"]
    way = (-1 if f.reverse else 1) * (-1 if late and storm else 1)

    # the crank: steady, but each wah makes it slip a cog
    if h.note:
        k["slip"], k["jolt"] = 1.0, 1.0
    k["slip"] *= math.exp(-beats / 0.16)
    k["jolt"] *= math.exp(-beats / 0.28)
    k["crank"] += way * beats * (0.10 + 0.9 * k["slip"]) * (1 - 0.88 * calm)
    k["kick"] = 1.0 if ear.beat else k["kick"] * math.exp(-beats / 0.35)
    k["snap"] = 1.0 if ear.snap else k["snap"] * math.exp(-beats / 0.3)
    if s.drop:
        k["tear"] = 0.0
    k["tear"] += beats
    k["low"] = min(1.0, k["low"] + beats / 40) if calm > 0.5 else 0.0
    shake = 0.10 * k["jolt"] * (1 - calm)

    def paper(name, speed, offset=0.0):
        """What is painted behind each light, on a layer that moves at this speed."""
        at = (v + (k["crank"] * speed + offset) % 16) * 64
        return k[name].take(at.astype(np.int32) & (TABLE - 1))

    clay, jade, gold, white = (np.zeros_like(v) for _ in range(4))
    scene = s.scene % 4 if storm else -1
    act = "" if not storm else (("sun", "sea", "hop", "palms") if late else ("sun", "palms", "hop", "sea"))[scene]
    hill = -0.45 + 0.42 * paper("near", 1.0) + shake
    keep = None  # where the scroll is still in one piece

    if storm:
        # ------------------------------------------------- the hole in the scroll, and what is behind it
        open_ = 0.62 * (1 - math.exp(-k["tear"] / 0.5)) + 0.10 * k["jolt"]
        if act == "sea":
            open_ = 0.45 + 0.10 * k["jolt"]
        middle = 0.12 + 0.25 * k["mid"] * (1 if late else -1)
        edge = np.abs(y - middle - 0.20 * paper("rip", 0.25)) - open_
        hole, keep = hard(edge), hard(-edge + 0.10)
        white += hard(np.abs(edge - 0.05) - 0.045 - 0.045 * k["snap"]) * (0.55 + 0.4 * k["snap"])  # the torn paper edge
        sun_v, sun_y = (0.0, -0.95) if late else (0.98, 0.10)
        pulse = 0.55 + 0.45 * k["kick"]
        if act == "sun":
            # bars of low sun, streaming out sideways from the hole's bright end
            off = np.abs(v - sun_v)
            reach = min(2.4, k["tear"] * 1.4)
            row = wrap(y * 2.6 + 0.35 * off * (y - sun_y) + 0.12 * math.sin(k["age"] * 0.4))
            beam = hole * hard(np.abs(row - 0.5) - 0.31, 0.08) * hard(off - reach)
            run = 0.45 + 0.55 * wrap(k["age"] * 0.5 % 1 - off * 0.8)  # brightness travels away from the sun
            gold += beam * run * 1.15
            disc = hard(far(off * 1.35, y - sun_y) - 0.34 - 0.06 * k["kick"])
            gold += disc * pulse
            white += disc * 0.15 * k["kick"]
            # light on the ground, with the tyres' long shadows cut out of it
            ground = hard(y + 0.86)
            long_ = 0.75 + 0.35 * math.sin(k["age"] * math.pi / 8)
            lit = np.ones_like(v)
            for _, at in k["hubs"]:
                to = -1 if at > 0 else 1
                gone = (v - at) * to
                lit *= 1 - hard(gone - long_) * hard(-gone)
            gold += ground * lit * 0.8 * pulse
        elif act == "palms":
            # one huge sun goes across and black palms go the other way in front of it
            over = 0.9 * math.sin(k["age"] * math.pi / 32)
            disc = hard(far((v - over) * 1.2, y - 0.1) - 1.28 - 0.08 * k["kick"])
            lines = hard(0.18 + 0.12 * (y + 0.5) - np.abs(wrap(y * 3.2) - 0.5) * 0.9, 0.08)  # striped towards the bottom
            step = wrap(v + (k["crank"] * 2.2) % 0.62, 0.62) - 0.31
            trunk = np.maximum(hard(np.abs(step) - 0.085), hard(np.abs(step) - 0.2) * hard(0.72 - y))
            gold += disc * np.where(y < 0.1, 1 - 0.85 * lines, 1.0) * (1 - trunk) * (0.6 + 0.4 * k["kick"])
            clay += disc * trunk * 0.05
            clay += hard(y + 0.86) * (1 - disc) * paper("dabs", 2.2) * (0.5 + 0.5 * k["jolt"])
            keep = keep * 0.0
            white *= 0.0
            white += trunk * hard(np.abs(np.abs(v - over) - 1.0) - 0.75) * k["snap"] * 0.8
        elif act == "hop":
            keep = keep * hard(0.5 - np.abs(y)) * 0.8
            gold += hard(np.abs(y - 0.97) - 0.2) * hard(np.abs(wrap(v * 1.5 - k["crank"] * 2) - 0.5) - 0.13) * 0.9
            white *= 0.4
            # chrome bars sliding up the posts, and the road rushing by between the tyres
            chrome = hard(np.abs(wrap(y * 1.3 - k["crank"] * 1.6 % 1) - 0.5) - 0.17, 0.08) * hard(np.abs(y) - 0.84)
            jade += chrome * (0.35 + 0.65 * k["kick"])
            clay += hard(y + 0.86) * hard(np.abs(wrap(v * 1.5 + k["crank"] * 3 % 1) - 0.5) - 0.3) * (0.5 + 0.5 * k["snap"])
        else:
            # the sea: jade swells sliding under a line of sun on the water
            swell = -0.35 + 0.30 * paper("ridge", 2.5) + 0.16 * k["kick"]
            jade += hard(np.abs(y - swell) - 0.10) * 1.0 + hard(np.abs(y - swell + 0.38) - 0.05) * 0.6
            jade += hard(y + 0.86) * (paper("dabs", 3.0) > 0.7) * 0.9
            gold += hard(np.abs(v - sun_v * 0.6 - 0.06 * np.sin(y * 14 + k["age"] * 2)) - 0.12) * hard(y - 0.65) * pulse
            gold += hard(far(v - sun_v * 0.6, y - 0.98) - 0.32) * pulse
            keep = keep * 0.0
            white *= 0.0
            white += hard(0.86 - y) * (paper("dabs", -3.0) > 0.72) * (0.45 + 0.55 * k["snap"])  # spray along the top

    # ------------------------------------------------------------------ the painted scroll
    seen = 1.0 if keep is None else keep
    stage = 9.0 if s.drops else k["age"] / 12  # one layer more every three bars
    if act not in ("palms", "sea"):
        wet = (1 - calm) * (0.35 + 0.65 * alive)
        line = hard(np.abs(y - hill) - 0.055)
        drawn = hard(-(v + 1.1 - k["age"] / 5)) if not s.drops and k["age"] < 14 else 0.0  # the pencil runs in from the left
        clay += line * (1 - drawn) * seen * (0.75 + 0.45 * k["jolt"]) * max(wet, 0.3)
        if stage > 1:
            fill = hard(y - hill + 0.10) * paper("dabs", 1.0)
            clay += fill * seen * wet * min(1.0, stage - 1) * (0.55 + 0.25 * k["jolt"] + 0.20 * k["kick"])
        if stage > 2:
            ridge = 0.72 + 0.34 * paper("ridge", 0.45) + 0.5 * shake
            jade += hard(np.abs(y - ridge) - 0.07) * seen * wet * min(1.0, stage - 2) * 0.75
        if stage > 3:
            step = wrap(v + (k["crank"] * 1.7) % 1.7, 1.7) - 0.85
            palm = np.maximum(hard(np.abs(step) - 0.055) * hard(hill - y), hard(np.abs(step) - 0.27) * hard(0.84 - y))
            jade += palm * seen * wet * min(1.0, stage - 3) * 0.95
    if calm > 0:
        # crank stopped: a bare horizon, and the sun going down behind it
        gold += hard(far(v * 1.35, y - 0.85 + 1.2 * k["low"]) - 0.27) * hard(-0.42 - y) * calm * (0.65 + 0.35 * h.level)
        for side in (-1, 1):  # the two rollers the scroll is wound on
            white += hard(np.abs(v - side) - 0.02) * hard(np.abs(wrap(y * 1.5 + k["crank"] * 3 % 1) - 0.5) - 0.06) * hard(-0.35 - y) * calm * 0.6

    # ------------------------------------------------------------------ the car: two tyres, never moving
    if act == "hop" and ear.beat:
        k["fall"][k["side"]] = 2.5
        k["side"] = 1 - k["side"]
    for i, (flat, _) in enumerate(k["hubs"]):
        k["fall"][i] -= 7.0 * min(beats, 0.2)
        k["hop"][i] = max(0.0, k["hop"][i] + k["fall"][i] * min(beats, 0.2))
        if k["hop"][i] == 0:
            k["fall"][i] = 0.0
        up = y + 0.98 - k["hop"][i]
        r = np.sqrt(flat + up * up)
        body = 1 - hard(r - 0.72)
        for ink in (clay, jade, gold, white):
            ink *= body
        shown = min(1.0, k["age"] / 3) if not s.drops else 1.0
        tyre = hard(np.abs(r - 0.50) - 0.075 - 0.06 * k["kick"])
        white += (tyre * (0.70 + 0.30 * k["kick"]) + hard(r - 0.17) * 0.6) * shown * (0.45 + 0.55 * alive)
        if k["hop"][i] > 0.02:  # the strut that throws it up
            gold += hard(flat - 0.03) * hard(up + 0.60) * (0.6 + 0.4 * k["kick"])

    ink = np.stack((clay, jade, gold, white), 1)
    rgb += ink @ np.stack([c[n] for n in ("clay", "jade", "gold", "white")]).astype(np.float32)
    rgb *= s.hero_light if calm > 0.5 else s.light
    np.clip(rgb, 0, 1, out=rgb)
