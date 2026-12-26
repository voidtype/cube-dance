"""Berlin in July. One gold post is the Victory Column, the angel on the corner above it. Flatbed trucks, hot
pink and white with dark gaps between the speakers, crawl round its foot, and the crowd is a line of dots
bobbing on the other three posts. Every stab runs a gold ring up the column, one drum at a time. At the drop
the angel opens: gold wings unfold, feather by feather, along both upper edges and beat with the music while
the trucks sound their horns. Second time she takes off and flies the upper square, wings behind her."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Love Parade", "artist": "MARK BLAIR", "bpm": 138, "seconds": 344}
SWATCHES = {"gold": "#ffb000", "pink": "#ff0f7b", "white": "#fff4ea", "crowd": "#22c8ff", "bronze": "#6b3200"}
FOOT, ANGEL = 5, 7                       # the nearest post: its bottom and its top corner
FLOOR, SKY = (5, 1, 0, 4), (7, 3, 2, 6)  # the bottom and the top square, going round
DRUMS = 6


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit if where is None else where[lit]] += much[lit, None].astype(np.float32) * tone


def lap(cube, corners):
    """All the lights of a square and how far round it each one is, 0 to 4."""
    spots, far = [], []
    for k, a in enumerate(corners):
        idx, along = cube.route(a, corners[(k + 1) % 4])
        mine = (along >= 0.06) & (along < 0.94) | np.isin(idx, cube.corner[a])
        spots.append(idx[mine]), far.append(k + np.where(np.isin(idx[mine], cube.corner[a]), np.minimum(along[mine], 0.06), along[mine]))
    return np.concatenate(spots), np.concatenate(far).astype(np.float32)


def setup(cube):
    at = Place(cube)
    post = np.flatnonzero(at.post & (at.x > 0.8) & (at.z > 0.8))
    others = np.flatnonzero(at.post & ~((at.x > 0.8) & (at.z > 0.8)))
    trucks, sky = lap(cube, FLOOR), lap(cube, SKY)
    wing = (sky[1] + 2) % 4 - 2  # from the angel: ahead of her is above 0, the other way below
    rank = at.quarter[others] * 2 + (at.lane[others] > 0.5)  # two rows of people on every post
    return {"hero": Hero("stab", 320, 1600), "score": Score(), "at": at, "column": post, "up": at.up[post],
            "angel": cube.corner[ANGEL], "foot": cube.corner[FOOT], "others": others, "high": at.up[others], "rank": rank,
            "trucks": trucks, "sky": sky[0], "wing": wing, "round": sky[1],
            "drive": 0.0, "rings": [], "horn": 0.0, "span": 0.0, "flap": 0.0, "fly": 0.0, "hop": np.zeros(2), "glory": 0.0,
            "fall": 0.0, "since": 9.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["rings"], st["span"], st["fly"], st["horn"] = [], 0.0, 0.0, 0.0
    alive, storm = min(1.0, 3 * f.energy), s.storm
    calm, raging, second = 1 - storm, storm > 0.55, s.drops >= 2
    act = s.scene % 4
    st["since"] += beats

    # --- the crowd: dots that hop on the beat, one row and then the other ---------------------------
    st["hop"] *= np.exp(-beats / 0.45)
    if ear.kick and s.drive > 0.4:
        st["hop"][int(ear.beats) % 2] = 1.0
    if ear.snap:
        st["hop"][1 - int(ear.beats) % 2] = .94
    crowd = (0.25 + 0.55 * s.drive) * alive * (1 - 0.35 * storm)
    if raging and act == 2:
        crowd *= 1.7
    row = st["rank"] % 2
    lift = 0.075 * st["hop"][row] + 0.012 * np.sin(np.pi / 4 * s.ear.beats)
    tall = 0.42 if not raging else 0.95 if act == 2 else 0.55  # the crowd climbs the lamp posts
    place = (st["high"] - lift) * 7 + 0.5 * row
    dots = np.clip((0.20 - np.abs(place % 1.0 - 0.5)) * 14, 0, 1) * (st["high"] < tall)
    near_pink = (np.floor(place) + st["rank"]) % 3 == 0
    add(rgb, c["crowd"], dots * ~near_pink * crowd * 0.75, st["others"])
    add(rgb, c["pink"], dots * near_pink * crowd * 0.75, st["others"])

    # --- the trucks: blocks of speakers with gaps between them ----------------------------------------
    st["drive"] = (st["drive"] + beats * (0.04 + 0.05 * s.drive + 0.05 * storm + 0.14 * ear.thump)) % 4
    st["horn"] *= np.exp(-beats / 0.8)
    if s.drop or raging and ear.beat and (ear.beats - s._began) % 16 == 0:
        st["horn"] = 1.0
    spots, far = st["trucks"]
    many = 3 if s.opened < 64 and not s.drops else 4
    place = (far - st["drive"]) % (4 / many)
    long = 0.31 + 0.38 * ear.rumble
    stack = np.floor(place / long * 5)
    on = (place < long) * (place / long * 5 % 1.0 > 0.22)
    white = stack % 2 == 1
    boom = 0.40 + 0.60 * ear.thump
    haul = alive * (0.45 + 0.35 * s.drive)
    add(rgb, c["pink"], on * ~white * haul * boom, spots)
    add(rgb, c["white"], on * white * haul * (0.30 + 0.35 * ear.thump + 0.5 * st["horn"]), spots)
    head = np.abs(place - long - 0.05) < 0.035  # headlights, and the horn sounding out in front
    add(rgb, c["white"], head * haul, spots)
    blast = np.abs(place - long - 0.05 - 0.30 * (1 - st["horn"])) < 0.05
    add(rgb, c["gold"], blast * st["horn"] * storm, spots)

    # --- a breakdown: paper hearts and confetti coming down past the column -------------------------------
    st["fall"] += beats * 0.10
    if s.calm > 4:
        bits = (st["high"] * 1.5 + st["fall"] + st["at"].lane[st["others"]] * 1.5) % 0.75 < 0.05
        add(rgb, c["pink"], bits * (st["high"] > 0.42) * 0.7 * alive * min(1.0, (s.calm - 4) / 8), st["others"])

    # --- the angel's wings, along both upper edges ----------------------------------------------------------
    if s.drop:
        st["flap"], st["fly"] = 0.0, 0.0
    st["flap"] += beats
    flying = raging and second and act % 2 == 0
    st["fly"] = (st["fly"] + beats / 8) % 4 if flying else st["fly"] * np.exp(-beats / 1.5) if st["fly"] < 2 else 4 - (4 - st["fly"]) * np.exp(-beats / 1.5)
    if st["fly"] >= 4:
        st["fly"] -= 4
    beat = 0.5 + 0.5 * np.cos(np.pi * st["flap"])  # one stroke every two beats
    if raging:
        reach = (0.95, 0.55, 0.80, 1.0)[act] * (1.0 if act % 2 else 0.72 + 0.28 * beat)
    else:
        reach = 0.16 * s.drive if s.opened > 32 else 0.0  # folded, but you can tell
    st["span"] += (reach - st["span"]) * (1 - np.exp(-beats / (0.35 if reach > st["span"] else 1.0)))
    span = st["span"] * (1 - 0.67 * ear.crack)
    if span > 0.02:
        wing = (st["round"] - st["fly"] + 2) % 4 - 2 if st["fly"] > 0.01 else st["wing"]
        out = np.abs(wing)
        feather = out / 0.125 - 0.45 * ear.air * np.sign(wing)
        blade = feather % 1.0 < 0.72 - 0.30 * np.clip(out / max(span, 0.1), 0, 1)  # thinner towards the tip
        inside = out < span
        ripple = 0.55 + 0.45 * np.cos(np.pi * (st["flap"] - 1.6 * out))
        glow = np.clip(1.25 * storm + 0.5 * calm, 0, 1) * alive
        add(rgb, c["gold"], inside * blade * glow * (0.40 + 0.60 * ripple), st["sky"])
        add(rgb, c["bronze"], inside * ~blade * glow * 0.26, st["sky"])
        tip = np.abs(out - span) < 0.045
        add(rgb, c["white"], tip * glow, st["sky"])
        if act == 3 and raging:  # and she lets the feathers go, down the far posts
            drop = (st["high"] + st["flap"] * 0.12 + st["at"].lane[st["others"]]) % 0.5 < 0.06
            add(rgb, c["gold"], drop * storm * 0.8, st["others"])

    rgb *= s.light * (1 - 0.20 * h.shine)

    # --- the column: dim bronze drums, and a gold ring for every stab ---------------------------------------
    up = st["up"]
    drum = up * DRUMS % 1.0 > 0.16
    st["glory"] += (storm - st["glory"]) * (1 - np.exp(-beats / 0.5))
    rgb[st["column"]] += c["gold"] * ((0.16 + 0.22 * st["glory"] + 0.20 * h.level) * drum * max(alive, 0.15) * s.hero_light)[:, None].astype(np.float32)
    if h.note and st["since"] > 0.20:
        st["since"] = 0.0
        st["rings"] = st["rings"][-5:] + [0.0]
    st["rings"] = [r + beats / 0.9 for r in st["rings"] if r < 1.15]
    for r in st["rings"]:
        step = np.floor(r * DRUMS)
        gap = step - np.floor(up * DRUMS)
        light = np.where(gap == 0, 1.0, np.where((gap > 0) & (gap < 3), 0.35 / np.maximum(gap, 1), 0)) * drum
        add(rgb, c["white"], light * 0.55 * alive * s.hero_light, st["column"])
        add(rgb, c["gold"], light * 0.9 * alive * s.hero_light, st["column"])
    # The angel herself: always lit, brightest when a ring reaches her
    got = max((1 - abs(r - 1.05) * 6 for r in st["rings"]), default=0.0)
    here = np.clip(0.20 + 0.45 * st["glory"] + 0.6 * max(got, 0), 0, 1) * max(alive, 0.15) * s.hero_light
    rgb[st["angel"]] += c["gold"] * np.float32(here) * np.float32(0.25 if flying else 1.0)
    rgb[st["foot"]] += c["gold"] * np.float32(0.20 * alive * s.hero_light)
