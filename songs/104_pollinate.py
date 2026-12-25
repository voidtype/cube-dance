"""Pollen season, for InsideInfo's Pollinate. The corners are flowers, the bass is what shakes them.

Flowers: a few corners bloom, each with a black eye, a gold ring of anthers and hard-edged petals reaching
down its three arms. Every bass note flexes the petals and knocks a puff of gold specks off the anthers.
Pollen: the specks fly along the frame, slow down, ride a turning wind and stick, dim, where they land.
Every eight bars the corners that caught the most become the next flowers, in the colour of the parent, so
the bass really does decide where the garden grows.
The air starts almost clean, and there is more of it about with every act.
Intro: one stem draws itself up a post to a single flower. Breakdown: bee's-eye view. The flowers shut to
ultraviolet bullseyes and the loose pollen floats. Drop: the flowers burst, and round shells of gold swell
from each of them and cut through one another. Later in it a lone bee
turns up, and every drop after brings another. A bee is two fat gold bands with ice-white wings between and
a dark gap around it. It walks from flower to flower, and each landing throws a shell of its own.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "21. InsideInfo - Pollinate", "artist": "", "bpm": 172.01, "seconds": 336}
SWATCHES = {"pollen": "#ff9a00", "petal": "#ff0a6c", "iris": "#7a12ff", "bee": "#ffd21a", "wing": "#b8f4ff",
            "leaf": "#08a02c", "ultraviolet": "#3a14ff"}
KNOBS = {"pollen": Knob(1.0, 0.2, 1.5), "wind": Knob(1.0, 0.0, 2.5)}
PADS = {"burst": Pad("fire", "pollen"), "bees": Pad("hold", "petal")}
MANY, BINS = 170, 104
BIT = np.array([4, 2, 1])


def setup(cube):
    g, rng = Place(cube), cube.rng
    p = np.stack((g.x, g.y, g.z), 1)
    axis, high = np.abs(p).argmin(axis=1), (p > 0) @ BIT
    along = np.clip(cube.xyz01[np.arange(cube.n), axis], 0, 0.9999)
    home = high & ~BIT[axis]  # an edge is its low corner and its axis
    corners = np.array([(c > 0) @ BIT for c in cube.corner_xyz])
    gaps = np.empty((cube.n, 8), np.float32)
    gaps[:, corners] = g.gaps
    sites = np.empty((8, 3), np.float32)
    sites[corners] = cube.corner_xyz
    k = rng.integers(0, 3, MANY)
    return {
        "hero": Hero("bass"), "score": Score(), "xyz": cube.xyz.astype(np.float32), "gaps": gaps, "sites": sites,
        "axis": axis, "near": gaps.argmin(axis=1), "dist": gaps.min(axis=1), "up": g.up, "rng": rng,
        "slot": (home * 3 + axis) * BINS + (along * BINS).astype(int), "thin": g.lane < 0.5,
        # pollen: low corner, axis, place on the edge, speed in edges a beat, beats since it was shaken, colour
        "c": rng.integers(0, 8, MANY) & ~BIT[k], "k": k, "t": rng.random(MANY), "v": np.zeros(MANY),
        "age": rng.random(MANY) * 30, "stuck": np.ones(MANY, bool), "kind": np.zeros(MANY, int),
        "bloom": np.eye(8)[6], "open": np.zeros(8), "hue": np.zeros(8), "tint": np.zeros(8),
        "dust": np.zeros(8), "from": np.zeros(8), "flex": np.zeros(3), "arm": 0, "beats": 0.0,
        "shells": [], "act": -1, "stem": 0.0, "bees": [[6, 1, 0.0], [1, 0, 0.5], [4, 2, 0.8]], "swarm": 0.0, "crop": 14.0,
    }


def garden(s, count):
    """The corners with the most pollen flower next, in the colour that was brought to them."""
    old, score = s["bloom"] > 0, s["dust"] + 0.5 * s["rng"].random(8)
    score[old] *= 0.25
    new = np.argsort(-score)[:count]
    for i in new:
        if not old[i]:
            s["hue"][i] = 1 - s["hue"][old][0] if s["rng"].random() < 0.5 and old.any() else round(s["from"][i])
    if count > 1 and np.ptp(s["hue"][new]) == 0:
        s["hue"][new[-1]] = 1 - s["hue"][new[-1]]
    s["bloom"] = np.isin(np.arange(8), new).astype(float)
    s["dust"][:] = 0


def puff(s, count, fast):
    """The specks that have lain longest are the next to leave the flowers."""
    rng, homes = s["rng"], np.flatnonzero(s["bloom"])
    who = np.argsort(-(s["age"] + 100 * s["stuck"])[:int(s["crop"])])[:count]
    q, k = homes[np.arange(len(who)) % len(homes)], rng.integers(0, 3, len(who))
    far = (q & BIT[k]) > 0
    s["c"][who], s["k"][who], s["t"][who] = q & ~BIT[k], k, np.where(far, 0.93, 0.07)
    s["v"][who] = np.where(far, -1, 1) * fast * rng.uniform(0.35, 1.0, len(who))
    s["age"][who], s["stuck"][who], s["kind"][who] = 0, False, s["hue"][q]


def drift(s, beats, wind, floating):
    rng, fly = s["rng"], ~s["stuck"]
    s["age"] += beats
    b = s["beats"]
    blow = np.array([np.sin(b / 9), 0.6 * np.sin(b / 13 + 1), np.cos(b / 9)]) * wind * 0.10
    s["v"] *= np.exp(-beats / 2.5)
    own = 0.05 * np.sin(b / 3 + np.arange(MANY))
    s["t"] += fly * (s["v"] + blow[s["k"]] + own) * beats
    for i in np.flatnonzero(fly & ((s["t"] > 1) | (s["t"] < 0))):
        q = s["c"][i] | (BIT[s["k"][i]] if s["t"][i] > 1 else 0)
        if s["age"][i] > 1 and rng.random() < (0.15 if floating else 0.45):
            s["stuck"][i], s["age"][i] = True, 0
            s["t"][i] = abs((s["t"][i] > 1) - 0.02 - 0.2 * rng.random())
            s["from"][q] += (s["kind"][i] - s["from"][q]) * 0.3
            s["dust"][q] += 1
        else:
            k = (s["k"][i] + rng.integers(1, 3)) % 3
            far = (q & BIT[k]) > 0
            s["c"][i], s["k"][i], s["t"][i] = q & ~BIT[k], k, 1.0 if far else 0.0
            s["v"][i] = abs(s["v"][i]) * (-1 if far else 1)
    s["t"] = np.clip(s["t"], 0, 1)
    if not floating:
        s["stuck"] |= (s["age"] > 5) & (np.abs(s["v"]) < 0.1)


def specks(s, who, size):
    """Draw chosen specks into one strip per edge, then read every light out of it."""
    at = np.clip((s["t"][who] * BINS).astype(int), size, BINS - 1 - size)
    base = (s["c"][who] * 3 + s["k"][who]) * BINS + at
    strip = np.zeros(24 * BINS, np.float32)
    for j in range(-size, size + 1):
        strip[base + j] = 1.0
    return strip[s["slot"]]


def render(f, rgb):
    st, h, c, rng = f.state, f.state["hero"], f.colour, f.state["rng"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    st["beats"] += beats
    if f.discontinuity:
        st["shells"].clear()
        st["stem"], st["act"], st["bloom"], st["crop"] = 0.0, -1, np.eye(8)[6], 14.0
        st["stuck"][:] = True
    calm = s.drive < 0.5 and s.since > 20
    second = s.drops >= 2
    alive = min(1.0, 3 * f.energy)

    # --- the garden: who is in flower ---------------------------------------
    if s.drop or f.pad["burst"].pressed:
        st["crop"] = 120.0
        if s.drop:
            garden(st, 4 if second else 3)
            st["act"] = s.scene
        st["shells"] += [[i, 0.0, 1.0] for i in np.flatnonzero(st["bloom"])]
        st["open"][st["bloom"] > 0] = 1.6
        puff(st, 60, 1.3)
    elif s.scene != st["act"]:
        if st["act"] >= 0 and s.opened >= 24:
            garden(st, (4 if second else 3) if s.storm > 0.5 else 2)
        st["act"] = s.scene
    goal = st["bloom"] * (0.42 if calm else 0.75 + 0.25 * s.storm) * alive
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / np.where(goal > st["open"], 0.8, 2.0)))
    st["tint"] += (st["hue"] - st["tint"]) * (1 - np.exp(-beats))

    # --- the bass shakes it ----------------------------------------------------
    st["flex"] *= np.exp(-beats / 0.35)
    if h.note:
        st["arm"] = (st["arm"] + 1) % 3
        st["flex"][st["arm"]] = 1.0
        puff(st, int((3 if calm else 5 + 5 * s.storm) * f.knob["pollen"]), 0.25 if calm else 0.6 + 0.5 * h.pitch)
    crop = 40 if calm else 14 + min(40, s.opened / 3) + (90 if second else 70) * s.storm
    st["crop"] += (crop - st["crop"]) * (1 - np.exp(-beats / (0.5 if crop > st["crop"] else 8)))
    drift(st, beats, f.knob["wind"], calm)

    # stems: one thin green line up the post of each high flower
    st["stem"] = min(1.0, st["stem"] + beats / 48 * (alive > 0.3))
    near, dist = st["near"], st["dist"]
    if s.storm < 0.6:
        rooted = (st["bloom"][near | 2] > 0) & ((near | 2) & 2 > 0) & (st["axis"] == 1) & st["thin"]
        rgb += (rooted & (st["up"] < st["stem"]))[:, None] * c["leaf"] * (0.55 * (1 - s.storm) * (0.4 if calm else 1))

    # pollen, lying and flying
    loose = np.arange(MANY) < st["crop"]
    lying = specks(st, st["stuck"] & loose, 1)
    flying = specks(st, ~st["stuck"] & loose, 1 if calm else 2)
    rgb += lying[:, None] * c["pollen"] * (0.16 + 0.25 * ear.thump * s.drive) * alive

    # shells: only where the frame cuts the skin of each growing ball
    for shell in st["shells"]:
        shell[1] += beats * 0.42 * shell[2]
        r = shell[1]
        edge = np.abs(st["gaps"][:, shell[0]] - r) < 0.035 + 0.035 * r
        rgb[edge] = c["pollen"] * max(0.0, 1 - r / 1.75) ** 0.7
    st["shells"] = [x for x in st["shells"] if x[1] < 1.7][-8:]
    rgb *= s.light

    # --- the hero: petals and what comes off them -------------------------------
    reach = (0.10 + 0.25 * st["open"][near]) * (0.82 + 0.40 * st["flex"][st["axis"]] + 0.10 * h.level)
    live = st["open"][near] > 0.06
    glow = (0.45 + 0.55 * h.level) * s.hero_light * alive
    if calm:  # what a bee sees: rings
        rings = live & (dist < reach * 1.4) & ((dist / 0.055 - st["beats"] * 0.12) % 1 < 0.45)
        rgb += rings[:, None] * c["ultraviolet"] * (0.35 + 0.65 * h.level) * s.hero_light * alive
    else:
        petal = live & (dist > 0.105) & (dist < reach)
        mix = st["tint"][near][:, None]
        rgb[live & (dist < reach + 0.05)] *= 0.15
        rgb += petal[:, None] * (c["petal"] * (1 - mix) + c["iris"] * mix) * glow
        anther = live & (dist > 0.055) & (dist < 0.088)
        rgb += anther[:, None] * c["pollen"] * (0.35 + 0.65 * st["flex"].max()) * s.hero_light
    rgb[flying > 0] = c["pollen"] * (0.55 if calm else 1.0) * s.hero_light * alive

    # --- the bees ---------------------------------------------------------------
    want = f.pad["bees"].held or (second or s.scene >= 4 and s.drops) and s.storm > 0.5 and s.since > 4
    st["swarm"] += (want - st["swarm"]) * (1 - np.exp(-beats / 0.7))
    if st["swarm"] > 0.05:
        for bee in st["bees"][:3 if f.pad["bees"].held else max(1, min(3, s.drops))]:
            bee[2] += beats * (0.22 + 0.22 * ear.thump)
            if bee[2] >= 1:
                bee[0] ^= int(BIT[bee[1]])
                if st["bloom"][bee[0]] and want:
                    st["shells"].append([bee[0], 0.0, 1.3])
                turns = [k for k in range(3) if k != bee[1]]
                to = [k for k in turns if st["bloom"][bee[0] ^ int(BIT[k])]]
                bee[1], bee[2] = int(rng.choice(to or turns)), 0.0
            a, b = st["sites"][bee[0]], st["sites"][bee[0] ^ int(BIT[bee[1]])]
            off = st["xyz"] - (a + (b - a) * bee[2])
            nose = off[:, bee[1]] * np.sign((b - a)[bee[1]])
            far = np.sqrt(np.square(off).sum(axis=1))
            rgb[far < 0.8] *= 1 - st["swarm"]
            # two fat gold bands with the wings between them
            rgb[(far < 0.55) & (np.abs(np.abs(nose) - 0.36) < 0.13)] = c["bee"] * st["swarm"] * s.hero_light
            rgb[np.abs(nose) + 9 * (far > 0.55) < 0.12] = c["wing"] * st["swarm"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
