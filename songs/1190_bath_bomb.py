"""The other kind of bomb. A chalky ball, half lemon and half fuchsia, rocks on a roof corner, drops down the post and
plops into a flat turquoise bath. The taps are running: the water climbs the posts act by act and heaves on every kick.
The ball skates the front of the bath spinning on its own fizz, dyes the water in curly tails and shrinks to a pip,
while every brass stab sends a ripple out of it and every clap throws foam up the posts. Then the plug is pulled. The drop finds what was baked in the middle:
gold foil stars bob up through the surface and hop higher on each horn note. The second drop splits the ball: lemon
skates the bath, fuchsia the ceiling, the other way round, and the stars rain down and bounce on the water."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Bomb! (These Sounds Fall Into My Mind) (Radio Edit)",
        "artist": 'Kenny "Dope" presents the Bucketheads', "bpm": 125.89, "seconds": 204}
SWATCHES = {"bath": "#00c8b4", "deep": "#006a78", "lemon": "#ffe21a", "fuchsia": "#ff0f8c", "gold": "#ffa716",
            "foil": "#fff0b0", "fizz": "#e8fffa"}
FLOOR = -1.17
STARS = 64


def lap(u):
    """A place on the square, u in edges, starting from the front right corner."""
    k, a = int(u % 4), (u % 1) * 2.4 - 1.2
    return ((-a, 1.2), (-1.2, -a), (a, -1.2), (1.2, a))[k]


def skate(p):
    """To and fro along the front, and a little way round each corner."""
    return 0.5 + 0.8 * np.sin(p)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = (np.abs(x) > 0.94) & (np.abs(z) > 0.94)
    # Eight lanes up each post, two stars in each
    where = np.round((np.abs(x) - 0.95) / 0.13).astype(int) * 4 + np.round((np.abs(z) - 0.95) / 0.13).astype(int)
    who = (x > 0) * 32 + (z > 0) * 16 + where
    column = np.flatnonzero(post)
    lane = np.unique(who[column], return_inverse=True)[1] % (STARS // 2)
    low, roof = np.flatnonzero(y < -0.94), np.flatnonzero(y > 0.94)
    run = np.where(np.abs(z) > np.abs(x), x, z)
    curl = lambda i: (np.sin(run[i] * 8 + 5 * (np.abs(x[i]) + np.abs(z[i])) + 4 * y[i]) > -0.15).astype(np.float32)
    rng = cube.rng
    return {"hero": Hero("stab", 450, 1800), "score": Score(), "column": column, "lane": lane, "y": y[column],
            "side": (np.sin(3 * x[column]) * np.cos(2 * z[column])), "low": low, "roof": roof,
            "curl": [curl(low), curl(roof)], "dye": [np.zeros((len(low), 2), np.float32), np.zeros((len(roof), 2), np.float32)],
            "shine": (run[low] * 5 + 7 * np.abs(x[low]) + 3 * y[low]).astype(np.float32), "run": run[low] * 3.3 + z[low],
            "grain": rng.random(cube.n).astype(np.float32), "rng": rng,
            "h": rng.uniform(-1.3, -0.8, STARS), "v": np.zeros(STARS), "on": np.zeros(STARS, bool),
            "u": 0.0, "way": 1.0, "spin": 0.0, "age": 0.0, "fall": 0.0, "sit": 3.0, "slosh": 0.0, "clock": 0.0,
            "dust": None, "rings": [], "level": -0.72, "heave": 0.0, "foam": 0.0,
            "swirl": (9 * y[column] + 5 * x[column] + 4 * z[column]).astype(np.float32),
            "fx": x[roof] * 2.6, "crest": (np.abs(x[roof]) * 1.0 + np.abs(z[roof] - 1.2)).astype(np.float32), "flare": 0.0, "was": False}


def bomb(f, rgb, index, centre, size, spin, halves, bright):
    """The ball, cut into its two colours, lit where the frame passes through it."""
    p = f.cube.xyz[index] - np.asarray(centre, np.float32)
    far = np.sqrt((p * p).sum(1))
    body = np.clip((size - far) / 0.03, 0, 1)
    half = (p[:, 0] + p[:, 2]) * np.cos(spin) + p[:, 1] * 1.4 * np.sin(spin) > 0
    if halves == 2:
        rgb[index] = rgb[index] * (1 - body)[:, None] + (bright * body)[:, None] * np.where(
            half[:, None], f.colour["lemon"], f.colour["fuchsia"])
    else:
        rgb[index] = rgb[index] * (1 - body)[:, None] + (bright * body * (0.35 + 0.65 * half))[:, None] * f.colour[
            ("lemon", "fuchsia")[halves]]
    return far, half


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    m["clock"] += beats
    now = m["clock"]
    big = s.storm > 0.7 or s.since < 24
    split = big and s.drops > 0 and s.drops % 2 == 0
    if f.discontinuity:
        m["dye"][0][:] = m["dye"][1][:] = 0
        m["rings"], m["on"][:] = [], False
        m["age"], m["fall"], m["sit"], m["u"] = 0.0, 0.0, 3.0, 0.0
    if m["was"] and not big:  # the stars are over: the next bomb goes up on the roof
        m["age"], m["fall"], m["sit"], m["u"] = 0.0, 0.0, 3.0, 0.0
    m["was"] = big
    if s.drop:
        m["fall"], m["sit"], m["slosh"], m["age"] = 99.0, 0.0, 1.0, 999.0
        m["rings"].append([0.0, 2.0, lap(skate(m["u"]))])
        m["on"][:], m["h"][:], m["v"][:] = True, m["rng"].uniform(-1.9, -1.1, STARS), 1.0
    if h.note:
        m["flare"] = 1.0
    m["flare"] *= np.exp(-beats / 0.4)
    m["slosh"] *= np.exp(-beats / 3.0)
    m["heave"] = 1.0 if s.ear.beat or s.ear.kick else m["heave"] * np.exp(-beats / 0.45)
    m["foam"] = 1.0 if s.ear.snap else m["foam"] * np.exp(-beats / 0.5)
    drive, heave = s.drive, m["heave"] * s.drive

    # Rock on the roof, then fall, plop
    afloat = m["fall"] > 50
    if not afloat:
        m["sit"] -= beats
        if m["sit"] <= 0:
            m["fall"] += beats
        height = 1.17 - 1.05 * m["fall"] ** 2
        if height < FLOOR:
            m["fall"], m["slosh"], height, afloat = 99.0, 1.0, FLOOR, True
            m["rings"].append([0.0, 1.6, lap(skate(m["u"]))])
    else:
        height = FLOOR
        m["age"] += beats
        m["way"] += ((1 if s.scene % 2 == 0 else -1) - m["way"]) * (1 - np.exp(-beats / 0.8))
        push = 0.22 + 0.30 * s.ear.thump
        m["u"] += beats * push * m["way"]
        m["spin"] += beats * (2.2 + 2.5 * s.ear.thump) * m["way"]
    size = 0.78 - 0.40 * min(1, m["age"] / 150) if not big else (0.55 if split else 0.0)
    x, z = lap(skate(m["u"]))
    if not afloat:
        m["spin"] = 0.5 * np.sin(now * 3)
    if h.note and afloat and len(m["rings"]) < 5 and not split:
        m["rings"].append([size, 0.85, (x, z)])

    # The bath: a dim floor with moving threads of light, and a bright waterline on each post
    i, y = m["low"], m["y"]
    drain = min(1.0, s.togo / 10)  # the plug is out just before a drop
    full = -0.3 if big else -0.72 + 0.16 * min(4, s.opened // 32) * (0.4 + 0.6 * drive)
    full = -1.0 + (full + 1.0) * drain
    m["level"] += (full - m["level"]) * (1 - np.exp(-beats / (0.3 if s.since < 2 else 2.5)))
    level = m["level"] + 0.16 * heave
    if m["dust"] is None:
        m["dust"] = m["grain"][m["column"]]
        m["front"] = (f.cube.xyz[m["column"], 2] > 0).astype(np.float32)
    post, floor = np.zeros((len(y), 3), np.float32), np.zeros((len(i), 3), np.float32)
    calm = np.clip(np.sin(m["shine"] + now * 0.9) * np.sin(m["run"] - now * 0.6) * 5 - 2.2, 0, 1)
    swell = np.sin(m["shine"] * 0.55 - now * 0.7) > 0.25
    floor += ((0.10 + (0.25 * drive + 0.5 * heave) * swell) * drain)[:, None] * c["deep"] + (0.5 * drain * calm)[:, None] * c["bath"]
    wave = level + 0.03 * np.sin(now * 1.7 + 6 * m["side"]) + 0.30 * m["slosh"] * np.sin(now * 6 + 4 * m["side"])
    line = np.clip(1.6 - np.abs(y - wave) / 0.035, 0, 1)
    under = (y < wave) & (y > -0.95)
    post += line[:, None] * c["bath"] + ((0.12 + (0.2 * drive + 0.5 * heave) * m["front"]) * drain * under)[:, None] * c["deep"]
    # The dye has got into it: curls of both colours turn slowly up the posts, brighter as the water heaves
    curl = np.sin(m["swirl"] + 2.2 * np.sin(4 * y - now * 0.5) - now * 0.8)
    stained = under * drain * (0.35 + 0.65 * heave) * drive * m["front"] * min(1.0, m["age"] / 24 if not big else 1.0)
    post += (0.6 * stained * (curl > 0.45))[:, None] * c["fuchsia"] + (0.6 * stained * (curl < -0.55))[:, None] * c["lemon"]
    # Claps throw foam above the water
    reach = 0.75 * (1 - m["foam"]) + 0.12
    spray = (y > wave) & (y < wave + reach) & ((m["dust"] + 0.02 * now) % 1 < 0.3)
    post += (0.75 * spray * m["foam"] * drive * drain)[:, None] * c["fizz"]

    # Rings on the water, one for each brass stab
    for ring in m["rings"]:
        ring[0] += beats * 1.7
        far = np.hypot(f.cube.xyz[i, 0] - ring[2][0], f.cube.xyz[i, 2] - ring[2][1])
        floor += (np.clip(1.5 - np.abs(far - ring[0]) / 0.07, 0, 1) * min(1, ring[1]) * np.exp(-ring[0] * 0.5))[:, None] * c["fizz"]
    m["rings"] = [r for r in m["rings"] if r[0] < 3.4]

    # Curly tails of dye where it has been
    fade = np.exp(-beats / 5.0)
    for k, dye in enumerate(m["dye"]):
        dye *= fade
        if k == 0 or split:
            j = (m["low"], m["roof"])[k]
            light = floor if k == 0 else np.zeros((len(j), 3), np.float32)
            light += (0.55 * m["curl"][k] * np.minimum(dye[:, 0], 1))[:, None] * c["lemon"]
            light += (0.55 * (1 - m["curl"][k]) * np.minimum(dye[:, 1], 1))[:, None] * c["fuchsia"]
            if k:
                rgb[j] += light
    rgb[m["column"]] += post
    rgb[i] += floor
    rgb *= s.light
    post[:] = 0

    # The bomb itself
    glow = (0.72 + 0.4 * m["flare"]) * s.hero_light
    if split:
        far, half = bomb(f, rgb, m["low"], (x, FLOOR, z), size, m["spin"], 0, glow)
        m["dye"][0][far < size] = (1, 0.0)
        a, b = lap(skate(-m["u"]))
        far, half = bomb(f, rgb, m["roof"], (a, 1.17, b), size, -m["spin"], 1, glow)
        m["dye"][1][far < size] = (0.0, 1)
    elif size > 0:
        index = m["low"] if afloat else np.flatnonzero(np.abs(f.cube.xyz[:, 1] - height) < size)
        far, half = bomb(f, rgb, index, (x, height, z), size, m["spin"], 2, glow)
        if afloat:
            m["dye"][0][far < size] = 1
        # It fizzes: bubbles race up the nearest frame
        up = f.cube.xyz[m["column"]] - np.array((x, height, z), np.float32)
        close = (np.hypot(up[:, 0], up[:, 2]) < size) & (up[:, 1] > size * 0.8) & (up[:, 1] < size + 0.5 + 0.5 * m["flare"])
        bub = close & ((m["dust"] * 0.3 + up[:, 1] * 3 - now * 2) % 1 < 0.16)
        post += (0.8 * bub * s.hero_light)[:, None] * c["fizz"]

    # Gold foil stars, up through the surface to the horns
    v, hh, on = m["v"], m["h"], m["on"]
    if big:
        if s.ear.beat or h.note:
            idle = np.flatnonzero(~on)
            new = idle[m["rng"].random(len(idle)) < (0.6 if h.note else 0.3)]
            on[new], hh[new], v[new] = True, 1.4 if split else -1.3, 0.2
        if h.note:
            v[on] += (0.9 if split else 0.75) * m["rng"].uniform(0.4, 1.3, int(on.sum()))
        if split:  # they rain, and bounce on the water
            v -= 1.0 * beats
            hit = (hh < level) & (v < 0)
            v[hit] = np.abs(v[hit]) * 0.55 + 0.25
            on[hit & (m["rng"].random(STARS) < 0.12)] = False
        else:
            v += (0.22 - v) * (1 - np.exp(-beats / 0.5))
            on[hh > 1.42] = False
    else:  # afterwards the last few float on the surface
        v += ((level - hh) * 0.8 - v) * (1 - np.exp(-beats / 1.0))
        on &= m["rng"].random(STARS) > beats * 0.05
    hh += v * beats
    if on.any():
        lane, col, half = m["lane"], m["column"], STARS // 2
        for part in (0, half):
            gap = np.abs(y - hh[lane + part])
            core = np.clip(1.6 - gap / 0.07, 0, 1) * on[lane + part]
            tail = np.clip(1 - gap / 0.26, 0, 1) * on[lane + part]
            shine = min(1.0, 0.75 + 0.5 * m["flare"]) * s.hero_light
            post += (0.45 * tail)[:, None] * c["gold"] * s.hero_light
            post += (core * shine)[:, None] * (c["gold"] + (c["foil"] - c["gold"]) * m["flare"])
    if big:  # those that reach the roof run together there, and open out from the middle of the front on each horn note
        j = m["roof"]
        leaf = np.sin(m["fx"] * 4 + now * 1.5) + np.sin(m["fx"] * 2.3 - now * 1.1 + 2) > 0.45
        wide = (0.5 + 2.6 * (1 - m["flare"])) if m["flare"] > 0.02 else 3.1
        edge = np.clip(1.5 - np.abs(m["crest"] - wide) / 0.12, 0, 1) * (m["flare"] > 0.05)
        if not split:
            rgb[j] += ((0.30 + 0.45 * heave + 0.25 * m["flare"]) * leaf * s.hero_light)[:, None] * c["gold"]
        rgb[j] += (edge * s.hero_light)[:, None] * c["foil"]
    if s.since < 3:  # the pip bursts: a gold hoop runs up the whole frame behind the stars
        up = np.abs(y - (-1.2 + 1.3 * s.since))
        post += np.clip(1.5 - up / 0.08, 0, 1)[:, None] * c["foil"]
    rgb[m["column"]] += post
