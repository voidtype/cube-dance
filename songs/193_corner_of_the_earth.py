"""One corner of the cube is the corner of the earth, and a garden grows out of it in time-lapse.

Moss creeps along the edges from that one corner, in little jumps on the beat, and is bright green only
where the sun reaches: a gold ball that crosses the cube every sixteen bars and drags a hard shadow behind it.
The voice is the hero. Each syllable opens a blossom, yellow heart and pink petals, on a corner or half way
along an edge, and it lets go and drops a petal when it's done. Amber bees fly from flower to flower in hops,
one on each beat. When the band thins out it's night: dew hangs on the moss as cold points, then runs
down the posts. The chorus is one giant flower whose six petals unfold from the garden's corner and turn round
the cube's long diagonal. The second time another grows from the opposite corner, and the two
turn against each other like cogs, with a swarm around them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, skin

API = 1
SONG = {"title": "Corner of the Earth", "artist": "Jamiroquai", "bpm": 158.89, "seconds": 338}
SWATCHES = {"moss": "#0B7A16", "leaf": "#6CFF1E", "petal": "#FF2C8C", "coral": "#FF5A3A", "heart": "#FFD21A",
            "sun": "#FFA51E", "bee": "#FF9A00", "dew": "#8FE8FF", "soil": "#1B1260"}
KNOBS = {"growth": Knob(1.0, 0.4, 1.6), "bees": Knob(0.5, 0.0, 1.0)}
PADS = {"bloom": Pad("fire")}

HOME = 5       # a bottom corner: the garden's own
SLOTS = 4      # blossoms open at once
PETALS = 10    # petals in the air at once


def setup(cube):
    at, corner = Place(cube), np.asarray(cube.corner_xyz, np.float32)
    xyz = np.asarray(cube.xyz, np.float32)
    home = corner[HOME]
    # How far moss has to creep, in edges, 0 at home and 3 at the far corner. Every strip is a bit ahead or behind.
    creep = np.abs(xyz - home).sum(axis=1) / 2.6
    cell = np.floor((xyz + 2) / 0.11).astype(int)
    leaf = np.sin(cell @ np.array([127.1, 311.7, 74.7])) * 43758.5
    leaf = (leaf - np.floor(leaf)).astype(np.float32)
    # Round the long diagonal the frame has threefold symmetry, so a flower fits it
    axis = -home / np.linalg.norm(home)
    side = np.cross(axis, [0, 1, 0])
    side /= np.linalg.norm(side)
    turn = np.arctan2(xyz @ np.cross(axis, side), xyz @ side).astype(np.float32)
    mids = [(corner[a] + corner[a ^ b]) / 2 for a in range(8) for b in (1, 2, 4) if not a & b]
    sites = np.concatenate((corner * 0.97, np.array(mids, np.float32))).astype(np.float32)
    far = np.abs(sites - home).sum(axis=1) / 2.6
    posts = corner[[0, 1, 4, 5]][:, [0, 2]]
    near = []
    for there in sites:
        d = np.linalg.norm(xyz - there, axis=1)
        idx = np.flatnonzero(d < 0.7)
        near.append((idx, d[idx].astype(np.float32)))
    pillars = []
    for x, z in posts:
        idx = np.flatnonzero(np.hypot(xyz[:, 0] - x, xyz[:, 2] - z) < 0.2)
        pillars.append((idx, xyz[idx]))
    return {"near": near, "pillars": pillars, "site": np.zeros(SLOTS, int), "hero": Hero("voice", 280, 1100), "score": Score(fade=False), "at": at, "xyz": xyz, "creep": creep,
            "ragged": creep + 0.22 * (at.lane - 0.5), "leaf": leaf, "turn": turn, "sites": sites, "far": far,
            "posts": posts, "bees": Walkers(cube, 9), "hop": 0.0, "reach": 0.25, "grow": 0.0, "day": 0.12,
            "where": np.zeros((SLOTS, 3), np.float32), "age": np.full(SLOTS, 99.0), "kind": np.zeros(SLOTS, int),
            "slot": 0, "last": -1, "fall": np.full((PETALS, 3), -9.0, np.float32), "drip": 0, "spin": 0.0,
            "open": 0.0, "night": 0.0, "dew": np.full(4, 9.0), "step": 0, "rng": cube.rng}


def add(rgb, mask, tint):
    """Add a colour only where there's something to add: most of the cube is dark."""
    at = np.flatnonzero(mask > 0.004)
    rgb[at] += np.asarray(mask, np.float32)[at, None] * np.asarray(tint, np.float32)


def blossom(st, pitch):
    """Open the next flower on the garden, high notes high up."""
    ok = np.flatnonzero(st["far"] <= max(1.0, st["reach"] + 0.35))
    ok = ok[ok != st["last"]]
    height = st["sites"][ok, 1] / 1.3
    pick = ok[int(np.argmin(np.abs(height - (2 * pitch - 1)) + 0.9 * st["rng"].random(len(ok))))]
    k = st["slot"] = (st["slot"] + 1) % SLOTS
    if st["age"][k] < 6:
        shed(st, st["where"][k])
    st["last"], st["age"][k], st["where"][k] = pick, 0.0, st["sites"][pick]
    st["site"][k] = pick
    st["kind"][k] += 1


def shed(st, there):
    """A petal comes loose and falls down the nearest post."""
    post = np.argmin(np.square(st["posts"] - there[[0, 2]]).sum(axis=1))
    st["drip"] = (st["drip"] + 1) % PETALS
    st["fall"][st["drip"]] = post, max(there[1], 0.2), 0


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, at, xyz = s.ear, st["at"], st["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["age"][:], st["fall"][:], st["dew"][:] = 99.0, -9.0, 9.0
        st["reach"] = 0.5
    alive = min(1.0, f.energy * 4)
    st["night"] += ((s.drive < 0.45) - st["night"]) * (1 - np.exp(-beats / 5))
    night, storm = st["night"], float(np.clip(s.storm * 2 - 0.85, 0, 1))
    if s.since < 24:
        storm = 1.0
    if s.drop:
        st["open"], st["reach"] = 0.0, 0.3
        st["age"][:] = 99.0  # every small flower goes, to make room for the big one

    # The day goes by. Every new one lets the moss start again from its corner.
    before = st["day"]
    st["day"] = (st["day"] + beats / 64) % 1.0
    day = st["day"]
    if day < before:
        st["reach"] = 0.2
        st["step"] += 1
    if ear.beat:
        st["grow"] += 0.055 * f.knob["growth"]
        st["hop"] = 1.0
    push = st["grow"] * (1 - np.exp(-beats * 4))
    st["grow"] -= push
    st["reach"] = min(3.2, st["reach"] + push)

    # The sun, a ball on an arc. What it can't see is in shadow, with a hard line between.
    arc, lean = np.pi * (day * 1.3 - 0.15), st["step"] * 1.1 + 0.5
    across = np.array([np.cos(lean), 0, np.sin(lean)])
    sun = across * 1.45 * np.cos(arc) + np.array([0, 2.5 * np.sin(arc) - 1.1, 0])
    toward = sun / (np.linalg.norm(sun) + 1e-6)
    lit = np.clip((xyz @ toward.astype(np.float32) - 0.05) / 0.05, 0, 1) * (1 - night)

    # Moss: a bright growing tip, leaves behind it, old growth dying back to soil
    behind = st["reach"] - st["ragged"]
    here = (behind > 0) & (behind < 0.95)
    body = here * (st["leaf"] > 0.5 + 0.35 * np.clip(behind, 0, 1))
    tip = (behind > 0) & (behind < 0.07)
    quiet = (1 - 0.75 * storm) * alive
    add(rgb, body * (0.10 + 0.05 * ear.thump) * quiet, c["moss"])
    add(rgb, body * lit * (0.62 + 0.3 * ear.thump) * quiet, c["leaf"])
    add(rgb, tip * (0.75 - 0.3 * night) * quiet, c["leaf"])
    root = np.clip(1.4 - st["creep"] / 0.1, 0, 1) * (0.25 + 0.5 * ear.thump) * alive
    add(rgb, root, c["moss"])
    disc = skin(ball(xyz - sun.astype(np.float32), 0.75), 0.12)
    add(rgb, disc * 0.95 * (1 - night) * (1 - storm) * alive, c["sun"])

    # Night: dew on the leaves, and a drop runs down a post on each snap
    if night > 0.02:
        glint = (st["leaf"] > 0.93) * (0.5 + 0.5 * np.sin(6.28 * (f.t / s.span / 8 + st["leaf"] * 40)))
        add(rgb, glint * 0.6 * night * alive, c["dew"])
    if ear.snap and night > 0.3 or ear.beat and night > 0.5 and ear.beats % 4 == 0:
        st["dew"][ear.beats // 4 % 4] = 0.0
    st["dew"] += beats
    for k in np.flatnonzero(st["dew"] < 5):
        y = 1.3 - 0.13 * st["dew"][k] ** 2
        idx, place = st["pillars"][k]
        up = place[:, 1] - y
        trail = (up > -0.05) * np.clip(1 - up / 0.45, 0, 1) ** 2
        rgb[idx] += (trail * 0.8 * night * alive)[:, None] * c["dew"]

    # The chorus: a giant flower unfolding round the long diagonal, then turning a sixth on every bar
    if storm > 0.01:
        st["open"] += beats
        st["spin"] += beats * (0.05 + 0.5 * np.exp(-3 * (st["open"] % 8) / 2)) * np.pi / 3
        phase = st["open"] % 32
        size = 3.1 * (1 - np.exp(-(phase + 0.7) / 1.8)) * np.clip((32 - phase) / 3, 0, 1)
        twice = s.drops > 1
        for k in range(2 if twice else 1):
            g = 3 - st["creep"] if k else st["creep"]
            size_k = min(size, 1.62) if twice else size
            wave = np.cos(3 * (st["turn"] + (-1 if k else 1) * st["spin"]))
            wide = np.sin(np.pi * np.clip(g / max(size_k, 0.05), 0, 1)) ** 0.6
            petal = (g < size_k) & (wave > 1 - 0.95 * wide)
            rim = petal & (wave < 1 - 0.95 * wide + 0.22)
            glow = storm * alive * (0.42 + 0.25 * ear.thump + 0.5 * np.exp(-phase / 2))
            tint = c["coral"] if k else c["petal"]
            add(rgb, petal * glow * (0.35 + 0.65 * (st["leaf"] > 0.25)), tint)
            add(rgb, rim * glow * 0.8, (0.6 * tint + 0.4))
            heart = np.clip((0.3 + 0.08 * ear.thump - g) / 0.03, 0, 1)
            core = np.flatnonzero(heart)
            rgb[core] *= 1 - heart[core, None]
            add(rgb, heart * storm * alive * (0.6 + 0.4 * ear.thump), c["heart"])

    # Bees go in hops, and stop on the way
    st["hop"] *= np.exp(-beats * 2.2)
    st["bees"].move(beats * (0.04 + 0.75 * st["hop"]) * np.linspace(0.6, 1.2, 9))
    many = int(round((3 + 6 * storm) * 2 * f.knob["bees"])) if s.drops > 1 or st["step"] % 2 or night > 0.4 else 2
    dots = st["bees"].light(0.17)[:, :min(9, many)]
    if dots.shape[1]:
        bee = np.minimum(1, dots.max(axis=1) * 2)
        on = np.flatnonzero(bee)
        rgb[on] *= 1 - 0.9 * bee[on, None]
        add(rgb, bee * (0.85 - 0.35 * night) * alive, c["bee"])

    # The hero: a blossom for every syllable
    if h.note or f.pad["bloom"].pressed:
        blossom(st, float(np.clip(h.pitch * 1.3, 0, 1)))
    st["fall"][:, 1] -= beats * 0.28
    for k in np.flatnonzero(st["fall"][:, 1] > -1.35):
        idx, place = st["pillars"][int(st["fall"][k, 0])]
        y = st["fall"][k, 1]
        flake = np.abs(place[:, 1] - y - 0.05 * np.sin(y * 9)) < 0.08
        rgb[idx[flake]] += 0.65 * alive * c["petal"]
    was = st["age"].copy()
    st["age"] += beats
    for k in range(SLOTS):
        age = st["age"][k]
        if was[k] < 6 <= age:
            shed(st, st["where"][k])
        if age > 8:
            continue
        idx, d = st["near"][st["site"][k]]
        newest = k == st["slot"]
        full = 0.46 * (1 - np.exp(-(age + 0.15) * 2.2)) * np.clip((8 - age) / 3, 0, 1)
        r = d / max(full * (1 + 0.25 * h.level * newest), 0.02)
        on = r < 1.2
        idx, r = idx[on], r[on]
        shine = (0.75 + 0.5 * np.exp(-age) if newest else 0.5 * np.exp(-age / 9)) * alive
        tint = c["coral"] if st["kind"][k] % 3 == 2 else c["petal"]
        flower = ((r > 0.42) & (r < 1))[:, None] * tint + 0.45 * ((r > 0.86) & (r < 1))[:, None]
        rgb[idx] = rgb[idx] * 0.08 + shine * (flower + (r < 0.3)[:, None] * c["heart"])
    np.clip(rgb, 0, 1, out=rgb)
