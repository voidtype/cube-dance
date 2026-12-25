"""A steel oil drum, beaten until it glows.

The hero is the hammer. Each stab it hears knocks a dent in one place on the frame: white in the
middle, then hard rings of yellow, orange, cherry, and last the purple and blue that steel turns as
it cools. The metal remembers, so a busy bar leaves the struck corners hot and the rest black. Kicks
make the rim ring: bright arcs with dead spots between them, which swap places on every kick and
die away. Snares throw sparks up the posts, and they fall, bounce on the base and go out.
The intro is one corner being tapped. In a breakdown the drum hangs in the dark, cooling, with its
rim slowly turning, until a fire is lit under it and tongues climb the posts. The first drop is one huge blow
to the lid: a hot front bursts from the lid down the posts and leaves the steel cooling behind it.
The second hits both ends at once, the fronts meet in the middle, and the drum goes over and rolls.
The third lands on one top corner, and the heat runs right through to the opposite foot.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "HOT DRUM", "artist": "JOYRYDE", "bpm": 125, "seconds": 266}
SWATCHES = {"white": "#fff1c8", "yellow": "#ffb400", "orange": "#ff5200", "cherry": "#c40a00",
            "purple": "#4a0a78", "blue": "#0a2c9c", "steel": "#7fb4d8"}
PADS = {"strike": Pad("fire", "yellow"), "quench": Pad("hold", "blue")}
SPARKS = 64
# heat at which the steel turns each colour, and how bright that is
BANDS = ((0.07, "blue", 0.45), (0.13, "purple", 0.65), (0.21, "cherry", 0.75), (0.42, "orange", 0.95),
         (0.70, "yellow", 1.0), (0.98, "white", 1.0))


def setup(cube):
    at = Place(cube)
    c = cube.corner_xyz
    mids = [(c[i] + c[i ^ b]) / 2 for i in range(8) for b in (4, 2, 1) if i < i ^ b]
    points = np.concatenate((c, np.array(mids)))
    p = cube.xyz / 1.3
    upright = np.flatnonzero((np.abs(p[:, 0]) > 0.86) & (np.abs(p[:, 2]) > 0.86))
    xs, zs = p[:, 0], p[:, 2]
    lids = {"lid": p[:, 1] > 0.93, "ends": np.abs(xs) > 0.93}
    angle = {"lid": np.arctan2(zs, xs) / (2 * np.pi), "ends": np.arctan2(p[:, 1], zs) / (2 * np.pi)}
    return {"hero": Hero("stab", 330, 1300), "score": Score(), "at": at, "rng": cube.rng,
            "points": points, "far": np.linalg.norm(cube.xyz[:, None] - points[None], axis=2).astype(np.float32),
            "high": np.flatnonzero(points[:, 1] > 1), "low": np.flatnonzero(points[:, 1] < -1),
            "lids": lids, "angle": angle,
            "lid_far": np.linalg.norm(cube.xyz - np.array([0, 1.3, 0]), axis=1),
            "end_far": np.linalg.norm(np.abs(cube.xyz) * [1, 0, 0] + cube.xyz * [0, 1, 1] - np.array([1.3, 0, 0]), axis=1),
            "upright": upright, "leg": at.quarter[upright], "y": p[upright, 1],
            "heat": np.zeros(cube.n, np.float32), "ring": 0.0, "swap": 0.0, "turn": 0.0, "roll": 0.0, "goal": 0.0,
            "hits": 0, "front": 99.0, "fire": 0.0, "rib": np.zeros(4), "kicks": 0,
            "sy": np.zeros(SPARKS), "sv": np.zeros(SPARKS), "sl": np.zeros(SPARKS, int), "life": np.zeros(SPARKS),
            "next": 0, "leg_hit": 0, "flick": 0.0}


def ramp(heat, f):
    """Heat to colour in hard steps."""
    table = np.zeros((len(BANDS) + 1, 3), np.float32)
    for i, (_, name, bright) in enumerate(BANDS):
        table[i + 1] = f.colour[name] * bright
    return table[np.searchsorted([b[0] for b in BANDS], heat, side="right")]


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["heat"][:] = 0
        m["life"][:] = 0
        m.update(front=99.0, ring=0.0, fire=0.0, hits=0)
    storm = s.storm > 0.4
    blow = (s.drops - 1) % 3 if s.drops else 0
    second = blow == 1
    act = (("beat", "ribs", "roll", "forge"), ("roll", "beat", "forge", "ribs"),
           ("forge", "roll", "ribs", "beat"))[blow][s.scene % 4]
    if not storm:
        act = "beat" if s.drive > 0.4 else "hang"
    heat = m["heat"]

    # --- the steel cools, slower when it hangs ---
    cool = 2.6 if act == "hang" else 0.55 if m["front"] < 3.5 else 1.5
    heat *= np.exp(-beats / cool * (6 if f.pad["quench"].held else 1))

    # --- the blow that starts a drop: a hot front runs away from it ---
    if s.drop:
        m["front"] = 0.0
        m["fire"] = 0.0
        heat[:] = 0
    if m["front"] < 5:
        far = (m["lid_far"], m["end_far"], m["far"][:, 7])[blow]
        reach = (1.50 + 0.75 * m["front"], 1.50 + 0.5 * m["front"], 0.8 + 1.1 * m["front"])[blow]
        edge = (far < reach) & (far > reach - 0.36)
        heat[edge] = np.maximum(heat[edge], np.where(far[edge] > reach - 0.14, 1.15, 0.85))
        m["front"] += beats

    # --- the hammer ---
    if (h.note and s.since > 1.5) or f.pad["strike"].pressed:
        n = m["hits"]
        m["hits"] += 1
        if act == "beat" and not storm:
            where, size = [(6, 3, 5, 0)[n // 8 % 4]], 0.62          # one corner, eight taps
        elif act == "beat":
            a = (0, 6, 3, 5)[n % 4]
            where, size = [a, 7 - a], 0.62 + 0.25 * h.level         # opposite corners, two hammers
        elif act == "forge":
            where, size = [m["high"][n * 3 % len(m["high"])]], 0.8  # all blows land on the lid
        elif act == "hang":
            where, size = [m["low"][n * 5 % len(m["low"])]], 0.8
        else:
            where, size = [8 + n * 5 % 12], 0.75                    # the middles of the edges
        for w in where:
            d = m["far"][:, w] / size
            np.maximum(heat, 1.3 * np.clip(1 - d * d, 0, 1), out=heat)
        m["leg_hit"] = int(np.argmin(m["far"][m["upright"], where[0]]))
    if ear.beat:
        m["kicks"] += 1
        m["swap"] = 0.5 - m["swap"]
        m["ring"] = 1.0
        m["goal"] += 0.125
        m["rib"][m["kicks"] % 4] = 1.0
    m["ring"] *= np.exp(-beats / 0.75)
    m["rib"] *= np.exp(-beats / 0.6)
    m["turn"] += beats / 32
    m["roll"] += (m["goal"] - m["roll"]) * (1 - np.exp(-beats / 0.13))

    # --- the rim rings: arcs with dead spots between them ---
    side = "ends" if act == "roll" or second and act == "beat" else "lid"
    ring, theta = m["lids"][side], m["angle"][side]
    if act == "hang":
        arc = np.abs((theta * 3 + m["turn"] * 3) % 1 - 0.5) < 0.15
        rgb[ring & arc] += c["steel"] * 0.75 * min(1, 3 * f.energy)
    elif act == "roll":
        # Three hot staves on both ends, going over an eighth of a turn with each kick
        arc = (theta - m["roll"]) * 3 % 1
        rgb[ring & (arc < 0.34)] += c["orange"] * (0.5 + 0.5 * m["ring"])
        rgb[ring & (arc < 0.07)] += c["steel"] * 0.9
    elif s.opened > 8 or storm:
        lobes = 6 if act == "ribs" else 4
        arc = np.abs((theta * lobes + m["swap"]) % 1 - 0.5) < 0.33 * m["ring"]
        rgb[ring & arc] += c["steel"] * (0.25 + 0.65 * m["ring"])

    # --- the two ribs pressed into the drum's side, knocked out of line by the kicks ---
    up, leg, y = m["upright"], m["leg"], m["y"]
    if act == "ribs":
        kick = m["rib"][leg]
        for mid in (-0.36, 0.36):
            on = np.abs(y - mid * (1 + 1.0 * kick)) < 0.07 + 0.05 * kick
            rgb[up[on]] += c["steel"] * (0.4 + 0.6 * kick[on])[:, None]

    # --- the fire under it ---
    build = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 32 else 0.0
    want = max(0.35 + 0.4 * ear.thump if act == "forge" else 0.0, 0.15 + 0.75 * build if build and not storm else 0.0,
               0.7 * ear.lift * (not storm))
    m["fire"] += (want - m["fire"]) * (1 - np.exp(-beats / (0.12 if want > m["fire"] else 0.6)))
    m["flick"] += beats
    if m["fire"] > 0.03:
        # Each leg has its own tongue, and a piece breaks off the top of it
        lick = 0.75 + 0.35 * np.sin(m["flick"] * np.array([2.1, 2.9, 1.7, 2.5]) * 2 + np.array([0, 2, 4, 5]))
        top = (m["fire"] * lick)[leg] * 2 - 1
        body, tip = y < top - 0.12, (y > top) & (y < top + 0.12)
        rgb[up[body]] += c["cherry"] * 0.85
        rgb[up[(y > top - 0.34) & body]] += c["orange"] * 0.7
        rgb[up[tip]] += c["yellow"]

    # --- sparks ---
    if ear.snap and act != "hang":
        ids = (m["next"] + np.arange(12)) % SPARKS
        m["next"] = (m["next"] + 12) % SPARKS
        first = leg[m["leg_hit"]]
        m["sl"][ids] = (first + (np.arange(12) % 3 == 0) * 2) % 4
        m["sy"][ids] = y[m["leg_hit"]] * 0.8
        m["sv"][ids] = m["rng"].uniform(0.3, 2.6, 12)
        m["life"][ids] = m["rng"].uniform(1.2, 2.6, 12)
    m["life"] -= beats
    m["sv"] -= 2.4 * beats
    m["sy"] += m["sv"] * beats
    under = m["sy"] < -1
    m["sy"][under] = -1
    m["sv"][under] = np.abs(m["sv"][under]) * 0.55
    live = np.flatnonzero(m["life"] > 0)
    if len(live):
        near = np.abs(y[:, None] - m["sy"][live]) < 0.03 + 0.03 * np.abs(m["sv"][live])
        glow = (near & (leg[:, None] == m["sl"][live])) * np.clip(m["life"][live], 0, 1)
        rgb[up] += glow.max(axis=1)[:, None] * c["yellow"]

    rgb *= s.light
    # --- the hero last: hot steel hides whatever is behind it ---
    hot = ramp(heat, f) * s.hero_light
    rgb *= np.where(heat > 0.21, 0.1, 1.0)[:, None]
    rgb *= 1 - 0.45 * h.level
    rgb += hot
    np.clip(rgb, 0, 1, out=rgb)
