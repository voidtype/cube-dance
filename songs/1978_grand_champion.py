"""The grand champion of sumo, in a ring of straw at the front of the cube.

A vast plum boulder of a body with a pale belt fills the front. It leans over one foot, lifts the other leg up the far
post, holds it, and stamps on the bar: the straw-gold ring leaves the floor and jumps up all four posts. Every kick
gives the ring a smaller hop, every clap throws a handful of white salt across the roof and down the other side.
The drop is the charge. A teal boulder comes in from the right, they meet with a crack of light, grind, and the teal
one is walked backwards out of the ring in four steps; then the winner stamps left and right, and the next one comes.
Each bout changes sides. After the second drop the teal one shoves him back twice before he gets going.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Real Don", "artist": "David Zowie", "bpm": 125, "seconds": 263}
SWATCHES = {"plum": "#780a72", "belt": "#ff9ad8", "teal": "#00a893", "sash": "#b8fff0", "straw": "#ffb626", "salt": "#f2f6ff"}
KNOBS = {"weight": Knob(1.0, 0.7, 1.3), "salt": Knob(1.0, 0.0, 1.5)}
PADS = {"stamp": Pad("fire", "straw"), "throw": Pad("fire", "salt")}
STEPS = (((4, 0.38), (6, 0.38), (8, 0.38), (10, 0.42)),
         ((2, -0.28), (3, -0.28), (5, 0.50), (7, 0.50), (8, 0.50), (10, 0.60)))


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    turn = np.where(np.abs(z) > np.abs(x), x, z)          # along each floor edge, for the bales of straw
    floor = np.flatnonzero(y < -0.68)
    man = np.flatnonzero(z > -0.45)
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "x": x, "y": y, "z": z,
            "floor": floor, "bale": turn[floor] * 3.0, "near": np.clip(0.12 + 0.88 * np.clip(z + 0.35, 0, 1), 0, 1),
            "poles": np.flatnonzero(at.post | at.corner), "roof": np.flatnonzero((y > -0.2) & (z > -0.5) & ((y > 0.68) | (np.abs(x) > 0.68))),
            "man": man, "mx": x[man], "my": y[man], "deep": 0.8 * (z[man] - 0.62) ** 2,
            "legs": [np.flatnonzero((z > 0.5) & (x * d > 0.68)) for d in (-1, 1)], "grain": at.grain,
            "pos": 0.0, "stamp": 9.0, "hop": 9.0, "size": 0.0, "salt": [], "side": 1, "hit": 0.0,
            "slap": 0.0, "roll": 0.0}


def _ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def _body(st, rgb, where, high, size, skin, belt, power, shine):
    """A boulder of a man: hard-edged, brighter at the rim, with a belt round the middle."""
    x, y = st["mx"] - where, st["my"] - high
    far = np.sqrt(x * x + y * y + st["deep"])
    near = np.flatnonzero(far < size)
    if not len(near):
        return
    here, deep = st["man"][near], size - far[near]
    fill = np.clip(deep * 26, 0, 1) * (0.62 + 0.38 * np.clip(1 - deep * 5, 0, 1))
    band = np.abs(y[near] + 0.16) < 0.13
    rgb[here] *= (1 - 0.85 * power * fill)[:, None]
    rgb[here] += np.where(band[:, None], belt * (0.45 + 0.55 * shine), skin) * (fill * power)[:, None]


def _leg(st, rgb, side, lift, skin, power):
    """A leg held out to the side: a block that climbs one front post."""
    here = st["legs"][side > 0]
    foot = -0.95 + 1.45 * lift
    y = st["y"][here]
    on = np.clip((0.27 - np.abs(y - foot - 0.20)) * 24, 0, 1)
    rgb[here] += skin * (on * power)[:, None]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["salt"].clear()
        st["pos"] = 0.0
    if s.drop:
        st["pos"] = 0.0
    before = st["pos"]
    st["pos"] = max(0.0, st["pos"] + way * beats)
    if ear.beat and not s.drop:                       # keep the feet on the beat
        st["pos"] += 0.35 * (round(st["pos"]) - st["pos"])
    pos = st["pos"]
    busy = np.clip(s.drive * 1.4 - 0.2, 0, 1) * alive
    fight = s.storm > 0.5 and s.drops > 0
    st["stamp"] += beats
    st["hop"] += beats
    st["hit"] *= np.exp(-beats / 0.5)
    st["slap"] = 1.0 if h.note else st["slap"] * np.exp(-beats / 0.6)
    st["size"] += (ear.rumble - st["size"]) * min(1.0, beats * 4)
    weight = f.knob["weight"] * (1 + 0.05 * st["size"] + 0.03 * h.level)

    # --- where everybody is
    other = None
    lift, leg = 0.0, 1
    if fight:
        bout, p = int(pos // 16), pos % 16
        hand = 1 if (bout + s.drops) % 2 else -1
        plan = STEPS[(s.drops - 1) % 2]
        push = sum(size * _ease((p - at) / 0.4) for at, size in plan)
        for at, _ in ((1, 0),) + plan:
            if (before % 16) < at <= p:
                st["hit"] = 1.0
        rush = min(1.0, p) ** 2
        start = -1.9 if bout == 0 else -0.2
        me = start + (-0.62 - start) * rush + push
        other = 1.9 - 1.28 * rush + push + (1.2 * _ease((p - 10.4) / 0.8))
        if 1 < p < 11:                                 # they shake against each other
            grind = 0.07 * ear.thump
            me, other = me + grind, other + grind
        if p > 11:
            back = _ease((p - 11) / 0.8)
            me *= 1 - back
            if p >= 12:
                leg = 1 if p < 14 else -1
                lift = _ease((p % 2) / 0.9) * (1 - np.clip((p % 2 - 1.8) / 0.2, 0, 1))
                me = -0.42 * leg * _ease((p % 2) / 0.5)
        if p >= 14 > before % 16 or p < 1 and before % 16 > 15:
            st["stamp"] = 0.0
        me, other, leg = me * hand, other * hand, leg * hand
    else:
        long = 4 if busy > 0.4 else 8                  # one leg, then the other
        p = pos % long / long
        leg = 1 if int(pos // long) % 2 else -1
        lift = _ease(p / 0.45) * (1 - np.clip((p - 0.94) / 0.06, 0, 1))
        me = -0.42 * leg * _ease(p / 0.2) + 0.42 * leg * (1 - _ease(p / 0.2))
        if int(pos // long) != int(before // long):
            st["stamp"] = 0.0
    if f.pad["stamp"].pressed or s.drop:
        st["stamp"] = 0.0
    if ear.kick:
        st["hop"] = 0.0

    # --- the ring of straw, and its jumps
    st["roll"] += way * beats / 8 * busy
    air = 0.0
    for since, high, last in ((st["stamp"], 1.45 if busy > 0.3 else 0.8, 1.7), (st["hop"], 0.50 * busy, 0.9)):
        u = since / last
        if u < 1 and high > 0.02:
            air = max(air, high * 4 * u * (1 - u))
    here = st["floor"]
    straw = np.clip((0.36 - np.abs((st["bale"] + st["roll"]) % 1.0 - 0.5)) * 14, 0, 1)
    down = 1 - 0.65 * min(1.0, air * 2.5)
    rgb[here] += c["straw"] * (straw * st["near"][here] * alive * (0.45 + 0.35 * busy) * down)[:, None]
    if air > 0.04:
        here = st["poles"]
        hoop = np.clip((0.13 + 0.05 * busy - np.abs(st["y"][here] + 0.86 - air)) * 24, 0, 1)
        rgb[here] += c["straw"] * (hoop * st["near"][here] * alive)[:, None]
    if st["stamp"] < 1.2:                              # the whole front edge jolts under the foot
        here = st["floor"]
        jolt = (st["near"][here] > 0.95) * (np.abs(st["x"][here]) < 0.2 + 1.4 * st["stamp"])
        rgb[here] += c["straw"] * (jolt * (1 - st["stamp"] / 1.2) * alive)[:, None]
    rgb *= s.light

    # --- the men
    glow = alive * s.hero_light
    shine = max(st["slap"], h.level * 0.6)
    size = (0.94 if not fight else 0.90) * weight
    if other is not None and abs(other) < 2.0:
        _body(st, rgb, other, 0.0, size * 0.92, c["teal"], c["sash"], glow, 0.4 + 0.6 * ear.crack)
    _body(st, rgb, me, 0.06 * lift - 0.05 * np.exp(-st["stamp"] * 3), size, c["plum"], c["belt"],
          glow * (0.75 + 0.25 * max(ear.thump, shine)), shine)
    if lift > 0.01:
        _leg(st, rgb, leg, lift, c["plum"] * 0.7 + c["belt"] * 0.3, glow)
    if st["hit"] > 0.03 and fight and other is not None:   # the crack where they meet
        middle = 0.5 * (me + other)
        for here in (st["roof"], st["floor"]):
            gap = np.abs(st["x"][here] - middle)
            on = np.clip((0.06 + 0.22 * st["hit"] - gap) * 24, 0, 1) * (st["z"][here] > 0.6)
            rgb[here] = np.maximum(rgb[here], c["salt"] * (on * st["hit"] * glow)[:, None])

    # --- salt over the roof
    if (ear.snap and busy > 0.3 and (not st["salt"] or st["salt"][-1][0] > 0.9)) or f.pad["throw"].pressed or \
            busy <= 0.3 and st["stamp"] == 0.0:
        st["side"] = -st["side"]
        st["salt"] = st["salt"][-2:] + [[0.0, st["side"], f.cube.rng.random()]]
    here = st["roof"]
    for salt in st["salt"]:
        salt[0] += beats / (1.0 if busy > 0.3 else 3.0)
        path = st["x"][here] * salt[1] + np.maximum(0, 0.72 - st["y"][here])
        gone = salt[0] * 1.9 - 1.0 - path
        cloud = np.clip(gone * 12, 0, 1) * np.clip((0.75 - gone) * 3, 0, 1)
        fine = ((st["grain"][here] * 7 + salt[2]) % 1.0) < 0.42
        edge = (st["y"][here] > 0.68) | (st["x"][here] * salt[1] > 0.68)
        rgb[here] = np.maximum(rgb[here], c["salt"] * (cloud * fine * edge * glow * min(1.0, f.knob["salt"]))[:, None])
    st["salt"] = [v for v in st["salt"] if v[0] < 2.2]
    np.clip(rgb, 0, 1, out=rgb)
