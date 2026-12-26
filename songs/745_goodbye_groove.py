"""The last dance before the hall closes. A couple, one plum and one amber, turn round a single
post: the post is split down its length into her side and his, and as they come round their feet
swing across the two floor rails beside it. Every stab of the groove shunts the turn along and
wears the floor where the feet really touched. The other three posts are strings of hall lamps,
and one by one they're switched off.

At the drop they let go. Each streaks away along a ceiling rail to opposite corners and spins
there alone, moving on one corner every eight bars and never meeting, while the worn groove in the
floor lights up and keeps turning without them. In the second drop the groove itself lifts off the
floor and rides up and down the dark posts, looking for them. In a breakdown they're back at the
post, closer and slower, over the faint mark they left.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "5279706_Goodbye_Groove_Original_Mix", "artist": "", "bpm": 126.0, "seconds": 419}
SWATCHES = {"plum": "#c01088", "amber": "#ff8c10", "lamp": "#ffc070", "worn": "#ff4a0c", "heel": "#ffe6c0"}
KNOBS = {"couple": Knob(1.0, 0.2, 1.5), "groove": Knob(1.0, 0.2, 1.5), "lamps": Knob(1.0, 0, 1.5)}
PADS = {"let go": Pad("fire", "plum"), "lamps on": Pad("hold", "lamp")}
POST = np.array([1.15, 1.15], np.float32)  # the post they dance round, x and z
CEILING = np.array([[-1.15, 1.15], [-1.15, -1.15], [1.15, -1.15], [1.15, 1.15]], np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    ours = (x > 0.9) & (z > 0.9)
    away = np.hypot(x - POST[0], z - POST[1])
    floor = np.flatnonzero(y < -0.93)
    lamps = [np.flatnonzero((x * a > 0.9) & (z * b > 0.9) & (np.abs(y) < 0.93) & (np.abs((y * 5.2) % 1 - 0.5) < 0.17))
             for a, b in ((-1, -1), (1, -1), (-1, 1))]
    # Metres round the square, so a mark keeps its length on the way past a corner
    sq = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    u, v = x / sq, z / sq
    loop = np.where(np.abs(v) >= np.abs(u), np.where(v > 0, 1 - u, 5 + u), np.where(u > 0, 7 + v, 3 - v)) / 8 % 1
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "ours": np.flatnonzero(ours), "face": np.arctan2(-(z - POST[1]), -(x - POST[0]))[ours],
            "floor": floor, "away": away, "lamps": lamps, "lamp_on": np.ones(3), "loop": loop.astype(np.float32),
            "wear": np.zeros(len(floor), np.float32), "turn": 0.0, "push": 0.0, "click": 0.0, "groove": 0.0,
            "spin": 0.0, "free": 0.0, "place": 0.0, "lift": 0.0}


def near(v, px, py, pz, r):
    d = np.sqrt((v["x"] - px) ** 2 + (v["y"] - py) ** 2 + (v["z"] - pz) ** 2)
    return np.clip((r - d) / 0.05, 0, 1)


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["wear"][:] = 0
        v["lamp_on"][:] = 1
        v["place"] = v["free"] = 0.0
    alive = min(1.0, 0.25 + 2.5 * f.energy) if f.energy > 0.01 else 0.12
    if f.pad["let go"].pressed:
        v["free"], v["place"] = 1.0, 0.0
    if s.drop:
        v["place"] = 0.0
    want = float(s.storm > 0.45)
    v["free"] = max(want, v["free"] - beats / 6) if want < 0.5 else 1.0
    free = v["free"] > 0.5
    if h.note:
        v["push"] += 0.36
        v["click"] = 1.0
    v["click"] *= np.exp(-beats / 0.45)
    step = v["push"] * (1 - np.exp(-beats / 0.16))
    v["push"] -= step
    way = -1 if f.reverse else 1
    slow = 0.5 if s.calm > 4 else 1.0
    v["turn"] += way * slow * (beats * TAU / 12 + step)
    v["spin"] += way * (beats * TAU / 3 + 1.4 * step)
    v["groove"] += way * (beats / 20 + 0.045 * step + 0.022 * beats * ear.rumble)

    # --- the lamps in the hall, one fewer every so often
    gone = 3 if s.drops else min(3, s.opened // 40)
    for i, spot in enumerate(v["lamps"]):
        to = 1.0 if i >= gone or f.pad["lamps on"].held else 0.0
        v["lamp_on"][i] += (to - v["lamp_on"][i]) * (1 - np.exp(-beats / 0.7))
        if v["lamp_on"][i] > 0.01:
            rgb[spot] += c["lamp"] * (0.42 * v["lamp_on"][i] * k["lamps"] * alive)

    # --- the groove they wore
    floor, rut = v["floor"], v["wear"]
    if free:
        rut += (0.8 - rut) * (1 - np.exp(-beats / 0.8))
        kick = 0.80 + 0.45 * ear.thump
        # Four worn strokes with hard fronts and fading tails, going round the floor
        up = s.drops >= 2 or s.scene % 3 == 2  # it lifts off the floor to look for them
        start = 0.72 if up else 0.40
        behind = (v["loop"][floor] * 4 - v["groove"] * 4) % 1.0
        stroke = np.clip((behind - start) / (1 - start), 0, 1) ** 0.7
        rgb[floor] += c["worn"] * (stroke * kick * k["groove"] * rut * 1.5)[:, None]
        rgb[floor] += c["heel"] * ((behind > 0.94) * (0.55 + 0.4 * h.level) * k["groove"])[:, None]
        if up:
            v["lift"] += beats / 16
            level = -np.cos(TAU * v["lift"]) * 1.12
            tilt = 0.28 * np.sin(TAU * v["groove"] * 2)
            ring = np.abs(v["y"] - level - tilt * v["x"]) < 0.13
            trail = (v["loop"] * 2 + v["groove"] * 3) % 1.0
            rgb += c["worn"] * (ring * (trail > 0.35) * (0.35 + 0.95 * trail) * kick * k["groove"])[:, None]
    else:
        v["lift"] = 0.0
        rut *= np.exp(-beats / 400)
        rgb[floor] += c["worn"] * (rut * (0.22 + 0.10 * ear.thump) * k["groove"] * alive)[:, None]
    rgb *= s.light * (1 - 0.25 * h.shine)

    # --- the couple
    power = k["couple"] * alive * s.hero_light
    tones = (c["plum"], c["amber"])
    if free:
        v["place"] += beats
        n = v["place"]
        # First flight takes two beats from the post. Then on by a corner every eight bars.
        legs = int(n // 32)
        go = np.clip((n % 32) / 2.0, 0, 1)
        go = go * go * (3 - 2 * go)
        for i, tone in enumerate(tones):
            home = 0 if i == 0 else 2
            a = CEILING[3] if legs == 0 else CEILING[(home + legs - 1) % 4]
            b = CEILING[(home + legs) % 4]
            here = a + (b - a) * go
            size = 0.82 + 0.16 * v["click"]
            dx, dz = v["x"] - here[0], v["z"] - here[1]
            dy = v["y"] - 1.15
            close = np.sqrt(dx * dx + dy * dy + dz * dz) < size
            if go >= 1:  # a pirouette: a two-armed skirt whirling round the corner
                a_ = v["spin"] * (1 if i else -1)
                arm = np.cos(np.arctan2(dz, dx) - a_ + 2.2 * dy)
                shape = close * np.where(np.abs(arm) > 0.55, 1.0, 0.22)
            else:
                along = b - a
                q = ((v["x"] - a[0]) * along[0] + (v["z"] - a[1]) * along[1]) / float(along @ along)
                side = np.abs((v["x"] - a[0]) * along[1] - (v["z"] - a[1]) * along[0]) / float(np.hypot(*along))
                streak = (side < 0.25) * (v["y"] > 0.93) * (q < go) * np.clip(1 - (go - q) / 0.9, 0, 1) ** 1.5
                shape = np.maximum(close, 0.8 * streak)
            rgb *= (1 - np.clip(shape, 0, 1) * 0.8)[:, None]
            rgb += tone * (shape * (0.85 + 0.55 * v["click"]) * power)[:, None]
    else:
        v["place"] = 0.0
        ours = v["ours"]
        reach = 0.52 if s.calm > 4 else 0.78
        facing = np.cos(v["face"] - v["turn"])
        high = v["y"][ours]
        # Two backs pressed to one post, she a little shorter than he is
        for i, tone in enumerate(tones):
            sign = 1 - 2 * i
            tall = 0.25 + 0.22 * i + 0.10 * v["click"]
            head = np.abs(high - tall - 0.17) < 0.10
            body = (high < tall - 0.02) * (0.34 + 0.30 * v["click"])
            rgb[ours] += tone * ((facing * sign > 0.12) * (body + head * 1.1) * power)[:, None]
            turn = v["turn"] + i * np.pi
            px, pz = POST[0] - reach * np.cos(turn), POST[1] - reach * np.sin(turn)
            foot = near(v, px, -1.15, pz, 0.40 + 0.09 * v["click"])
            rgb *= (1 - 0.85 * foot)[:, None]
            rgb += tone * (foot * (0.75 + 0.6 * v["click"]) * power)[:, None]
            rgb += c["heel"] * (near(v, px, -1.15, pz, 0.16) * v["click"] * 0.8 * power)[:, None]
            if s.drive > 0.3 or h.on:
                np.maximum(rut, np.minimum(1, rut + foot[floor] * beats * 0.12), out=rut)
    f.light("let go", c["plum"], 0.3 + 0.7 * s.storm)
