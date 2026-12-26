"""A yo-yo. A glossy scarlet disc hangs on a thin white string from a top corner of the cube. It
falls down the post, sleeps humming just above the floor with its spokes spinning, and climbs home.
Nothing else is lit: one corner of the frame is the whole stage, and the string is as long as it is.

The verses are lazy throws, one to every two bars, soon from two hands across from each other. Each
note of the tune plucks a white bead down the string and puts a glint on the disc. The builds wind it
tight: it shivers at the roof, coil upon coil of string round the post, the spokes turning quicker.
The drop lets it go. It hits the floor on the beat, twice the size, and hard red rings leave the
corners and climb across the whole cube, and it's back in the hand for the next pair of corners, every
bar. Then come the tricks: walking the dog, rolling round the floor square with its string laid out
behind, quick snaps every other beat, and round the world, a full circle over a face. The second time
there are four, and the pairs answer each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Drop Et Agen", "artist": "Ookay", "bpm": 130.0, "seconds": 280}
SWATCHES = {"scarlet": "#ff0c18", "string": "#fff6ea"}
KNOBS = {"size": Knob(1.0, 0.6, 1.5)}
PADS = {"throw": Pad("fire", "scarlet"), "wind": Pad("hold", "string")}
HAND, SLEEP = 1.22, -1.02  # heights in metres: held at the roof, asleep above the floor
POSTS = ((-1, -1), (1, 1), (1, -1), (-1, 1))
ROUND = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def setup(cube):
    at = Place(cube)
    half = float(np.abs(cube.corner_xyz).max())
    xyz = cube.xyz.astype(np.float32)
    post = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1) == 1
    side = [post & (xyz[:, 0] * a > 0) & (xyz[:, 2] * b > 0) for a, b in POSTS]
    # The string is one strip wide: of each post, the lights nearest its outside corner
    away = np.hypot(np.abs(xyz[:, 0]) - half, np.abs(xyz[:, 2]) - half)
    thin = []
    for m in side:
        near = np.quantile(away[m], 0.34)
        thin.append(np.flatnonzero(m & (away <= near + 0.004)))
    floor = np.flatnonzero(~post & (xyz[:, 1] < 0))
    # distance round the floor square, 0 to 4, corners at whole numbers, in ROUND's order
    fx, fz = xyz[floor, 0] / half, xyz[floor, 2] / half
    on_x = np.abs(fz) > np.abs(fx)
    lap = np.where(on_x, np.where(fz < 0, (fx + 1) / 2, 2 + (1 - fx) / 2), np.where(fx > 0, 1 + (fz + 1) / 2, 3 + (1 - fz) / 2)) % 4
    st = {"hero": Hero("lead", 300, 1100), "score": Score(), "xyz": xyz, "cols": [np.ascontiguousarray(v) for v in xyz.T], "half": half, "thin": thin,
            "wound": [np.flatnonzero(m) for m in side], "floor": floor, "low": xyz[floor, 1] < -half + 0.10,  "lap": lap.astype(np.float32),
            "clock": 0.0, "bar": 0, "turn": 0.0, "beads": [], "rings": [], "glint": 0.0, "wind": 0.0,
            "was": [HAND] * 4, "roll": 0.0, "hit": 0.0,
            "far": [np.linalg.norm(xyz - np.array([a * half, SLEEP, b * half], np.float32), axis=1) for a, b in POSTS]}
    st["near"] = [d[floor] for d in st["far"]]
    return st


def paint(rgb, k, tone, amount):
    lit = np.flatnonzero(amount > 0.004)
    rgb[k[lit]] += tone * amount[lit].astype(np.float32)[:, None]


def disc(rgb, st, c, at, r, turn, glow, glint, face=None):
    """A flat-sided disc: hard rim, spokes, and a glint that stays put while it spins."""
    x, y, z = st["cols"]
    k = np.flatnonzero(np.abs(y - float(at[1])) < r)  # the few it could reach, before anything dear
    k = k[np.abs(x[k] - float(at[0])) < r]
    k = k[np.abs(z[k] - float(at[2])) < r]
    p = st["xyz"][k] - np.asarray(at, np.float32)
    d = np.sqrt((p * p).sum(axis=1)) / r
    k, p, d = k[d < 1], p[d < 1], d[d < 1]
    flat = p[:, 0] * np.sign(at[0] or 1) - p[:, 2] * np.sign(at[2] or 1) if face is None else p[:, face]
    angle = np.arctan2(p[:, 1], flat) / (2 * np.pi)
    spoke = (angle * 3 + turn) % 1.0 < 0.5
    body = np.where(d > 0.80, 1.0, np.where(spoke, 0.85, 0.12))
    paint(rgb, k, c["scarlet"], body * glow)
    shine = (d < 0.72) * (np.abs((angle - 0.12 + 0.5) % 1 - 0.5) < 0.09) + (d < 0.22)
    paint(rgb, k, c["string"], np.minimum(shine, 1) * glint * glow)


def height(b, long):
    """Where it is, b beats into a throw that lasts this many: drops like a stone, sleeps, climbs home."""
    if b < 1:
        return HAND + (SLEEP - HAND) * b * b
    up = long - 1.0
    if b < up:
        return SLEEP + 0.10 * abs(np.sin(np.pi * (b - 1) * 1.5)) * np.exp(-(b - 1) / 0.5)
    u = min(1.0, (b - up) / 0.9)
    return SLEEP + (HAND - SLEEP) * (1 - (1 - u) ** 2)


def render(f, rgb):
    st, c, half = f.state, f.colour, f.state["half"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["beads"].clear(), st["rings"].clear()
        st.update(clock=0.0, wind=0.0, was=[HAND] * 4)
    storm = s.storm > 0.5
    if s.drop or f.pad["throw"].pressed:
        st["clock"], st["wind"] = 1.0, 0.0  # it reaches the floor on the beat
        st["bar"] += 1
        st["was"] = [HAND] * 4
    scene = s.scene % 4 if storm else -1
    dog, world = scene == 1, scene == 3
    two = storm and s.drops >= 2
    hands = 4 if two else 2 if storm or s.drops or s.opened > 32 else 1

    # --- the throw's own clock, in beats, nudged to stay on the music's ---
    long = 8.0 if not storm else 2.0 if scene == 2 else 4.0  # again, and again
    st["clock"] += beats
    if ear.beat and not s.drop:
        off = st["clock"] - round(st["clock"])
        st["clock"] -= 0.5 * off
    winding = not storm and s.togo < 17 or f.pad["wind"].held
    if st["clock"] >= long:
        st["clock"] -= long
        st["bar"] += 1
    st["wind"] += ((1.0 - 0.6 * min(1.0, s.togo / 17) if winding else 0.0) - st["wind"]) * (1 - np.exp(-beats / (1.5 if winding else 0.2)))
    wind = st["wind"]
    spin = 0.35 + 0.9 * storm + 2.2 * wind ** 2 + 0.4 * ear.rumble
    spin *= 1 - 0.25 * two
    st["turn"] += spin * beats * (-1 if f.reverse else 1)
    st["glint"] = 1.0 if h.note else st["glint"] * np.exp(-beats / 0.45)
    st["hit"] *= np.exp(-beats / 0.5)
    if h.note:
        st["beads"] = st["beads"][-2:] + [0.0]
    st["beads"] = [b + 1.4 * beats for b in st["beads"] if b < 1]

    size = f.knob["size"] * f.size
    r = (0.50 + 0.32 * storm + 0.05 * ear.thump * s.drive) * size
    glow = (0.62 + 0.38 * max(ear.thump * s.drive, h.level)) * alive

    # --- the hard red ring a throw sends across the cube ---
    for ring in st["rings"]:
        ring[1] += beats
        wide = 0.34 if ring[2] else 0.22
        d = st["far"][ring[0]] - (0.3 + 1.5 * ring[1])
        k = np.flatnonzero(np.abs(d) < wide)
        paint(rgb, k, c["scarlet"], np.full(len(k), (1.1 if ring[2] else 0.8) * np.exp(-ring[1] / 2.4) * alive))
    st["rings"] = [q for q in st["rings"] if q[1] < 2.6]

    strings = []  # (lights, amount), drawn last with the tune's beads on them
    if dog:
        # round the floor, half a side to a beat, its string laid out along the way it came
        st["roll"] = (st["roll"] + 0.5 * beats) % 4
        for i in range(hands):
            on = i < 2  # the second pair comes the other way
            where = (st["roll"] + 2 * i) % 4 if on else (2 * i + 0.5 - st["roll"]) % 4
            a, b = ROUND[int(where)], ROUND[(int(where) + 1) % 4]
            u = where % 1
            at = ((a[0] + (b[0] - a[0]) * u) * half, -half + 0.30, (a[1] + (b[1] - a[1]) * u) * half)
            disc(rgb, st, c, at, r, 3 * where, glow, 0.25 + 0.75 * st["glint"], face=0 if a[1] == b[1] else 2)
            back = ((where - st["lap"]) if on else (st["lap"] - where)) % 4
            strings.append((st["floor"], (back < 1.6) * st["low"] * 0.9, back / 1.6))
    elif world:
        # a full circle over one face in a bar, and another face the next time
        q = st["clock"] / long
        for i in range(hands):
            on = i < 2
            a = 2 * np.pi * (q if on else 0.5 - q) + np.pi / 2
            along, up = 1.30 * half * np.cos(a), 1.30 * half * np.sin(a)
            m = max(abs(along), abs(up), 1e-6)
            along, up = along * min(1, half / m), up * min(1, half / m)  # it follows the square frame
            turned_ = (st["bar"] + i // 2) % 2
            out = half * (1 if i % 2 else -1)
            at = (along, up, out) if turned_ else (out, up, along)
            disc(rgb, st, c, at, r, st["turn"], glow, 0.25 + 0.75 * st["glint"], face=0 if turned_ else 2)
            # its string sweeps the frame like a hand: a thin line on the far side of the circle too
            sees = np.flatnonzero(np.abs(st["cols"][2 if turned_ else 0] - out) < 0.10)
            p = st["xyz"][sees]
            ang = np.arctan2(p[:, 1], p[:, 0 if turned_ else 2])
            behind = ((a - ang) if on else (ang - a)) % (2 * np.pi)
            strings.append((sees, (behind < 1.5) * (1 - behind / 1.5) * 0.9, behind / 1.5))
    else:
        for i in range(hands):
            n = i if two else 2 * (st["bar"] % 2) + i
            b = (st["clock"] + (long / 2 if i > 1 and s.since > 4 else 0)) % long
            y = HAND + (height(b, long) - HAND) * (1 - min(1.0, 1.6 * wind))
            y += 0.05 * wind * np.sin(23 * st["turn"])
            corner = (POSTS[n][0] * half, y, POSTS[n][1] * half)
            if st["was"][i] > SLEEP + 0.15 >= y and (storm or s.drive > 0.5):  # it lands
                big = storm and (s.since < 3 or s.since % 16 < 3)
                st["rings"] = st["rings"][-3:] + [[n, 0.0, big]]
                st["hit"] = 1.0
            st["was"][i] = y
            if y < SLEEP + 0.2:  # asleep, it hums out along the floor
                k = st["floor"]
                d = st["near"][n]
                on = (d < 1.45) & ((d * 5 - 2 * st["turn"]) % 1 < 0.4)
                paint(rgb, k, c["scarlet"], on * (0.35 + 0.45 * ear.rumble) * glow)
            hum = 0.03 * np.sin(2 * np.pi * 2 * st["clock"]) * (y < SLEEP + 0.2)
            disc(rgb, st, c, corner, r * (1 + hum + 0.35 * st["hit"]), st["turn"], glow, 0.25 + 0.75 * st["glint"])
            k = st["thin"][n]
            ky = st["xyz"][k, 1]
            strings.append((k, (ky > y + 0.7 * r) * (0.65 + 0.25 * s.drive), (half - ky) / max(half - y, 0.2)))
            if wind > 0.02:  # coils of string, packed on from the roof down
                k = st["wound"][n]
                ky = half - st["xyz"][k, 1]
                coil = (ky > 0.42) & (ky < 0.42 + 2.0 * wind) & ((ky * 9 + 0.5 * st["turn"]) % 1 < 0.42)
                strings.append((k, coil * (0.55 + 0.45 * st["glint"]), ky / 2.6))
    if s.light < 0.999:
        rgb *= s.light
    # --- the string and the tune on it, last ---
    for k, amount, way in strings:
        lit = np.flatnonzero(amount > 0.004)
        k, amount, way = k[lit], amount[lit], way[lit]
        for b in st["beads"]:
            amount = amount + 1.3 * (np.abs(way - (1 - b)) < 0.07)
        paint(rgb, k, c["string"], amount * alive * s.hero_light)
    np.minimum(rgb, 1, out=rgb)
    f.light("throw", c["scarlet"], 0.3 + 0.7 * st["hit"])
    f.light("wind", c["string"], 0.2 + 0.8 * wind)
