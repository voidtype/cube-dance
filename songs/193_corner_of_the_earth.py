"""One corner of the cube is the corner of the earth, and a garden grows out of it in time-lapse.

The voice is the hero. Each syllable opens a blossom, yellow heart and pink petals, on a corner or half way
along an edge, high notes high up, and it drops a petal when it's done. Amber bees hop between them on the beat.
The verses are days of sixteen bars, no two in a row alike. Morning: moss creeps out from the corner, bright only
where a gold ball of sun reaches. Vine: all dark but one stem that draws itself round the frame, sap
running up it, flowers only where it has been. Night: a cold crescent moon, dew running down the posts, pale
flowers. Leaf: one big green blade turns through the sun and burns pink where they cross.
Before a chorus the garden goes black but for a bud, and the chorus is that bud bursting: a giant
three-petalled flower round the cube's long diagonal. The second chorus grows another from the opposite corner.
They mesh like cogs, gold where they overlap, then the far one takes the whole cube, then both are
only outlines sliding through each other, with a swarm around them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Corner of the Earth", "artist": "Jamiroquai", "bpm": 158.89, "seconds": 338}
SWATCHES = {"moss": "#0B7A16", "leaf": "#6CFF1E", "petal": "#FF2C8C", "coral": "#FF5A3A", "heart": "#FFD21A",
            "sun": "#FFA51E", "bee": "#FF9A00", "dew": "#8FE8FF", "soil": "#1B1260"}
KNOBS = {"growth": Knob(1.0, 0.4, 1.6), "bees": Knob(0.5, 0.0, 1.0)}
PADS = {"bloom": Pad("fire")}

HOME = 5       # a bottom corner: the garden's own
SLOTS = 4      # blossoms open at once
PETALS = 10    # petals in the air at once
MORNING, VINE, NIGHT, LEAF = range(4)
STEM = (5, 7, 3, 2, 0, 4, 6)  # the corners the vine visits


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
    # How far along the vine each light is, in edges. -9 is off it.
    def along(points, wide):
        best, where = np.full(len(points), wide), np.full(len(points), -9.0)
        for k, (a, b) in enumerate(zip(STEM, STEM[1:])):
            way = (corner[b] - corner[a]) / 2.6
            step = np.clip((points - corner[a]) @ way / 2.6, 0, 1)
            off = np.linalg.norm(points - corner[a] - step[:, None] * way * 2.6, axis=1)
            closer = off < best - 1e-4
            best[closer], where[closer] = off[closer], k + step[closer]
        return where.astype(np.float32)
    near = []
    for there in sites:
        d = np.linalg.norm(xyz - there, axis=1)
        idx = np.flatnonzero(d < 0.7)
        near.append((idx, d[idx].astype(np.float32)))
    pillars = []
    for x, z in posts:
        idx = np.flatnonzero(np.hypot(xyz[:, 0] - x, xyz[:, 2] - z) < 0.2)
        pillars.append((idx, xyz[idx]))
    return {"stem": along(xyz, 0.3), "knots": along(sites, 0.2), "blade": 0.0, "gate": 0.0, "near": near, "pillars": pillars, "site": np.zeros(SLOTS, int), "hero": Hero("voice", 280, 1100), "score": Score(fade=False), "at": at, "xyz": xyz, "creep": creep,
            "ragged": creep + 0.22 * (at.lane - 0.5), "leaf": leaf, "turn": turn, "sites": sites, "far": far,
            "posts": posts, "bees": Walkers(cube, 9), "hop": 0.0, "reach": 0.25, "grow": 0.0, "day": 0.12,
            "where": np.zeros((SLOTS, 3), np.float32), "age": np.full(SLOTS, 99.0), "kind": np.zeros(SLOTS, int),
            "slot": 0, "last": -1, "fall": np.full((PETALS, 3), -9.0, np.float32), "drip": 0, "spin": 0.0,
            "open": 0.0, "night": 0.0, "dew": np.full(4, 9.0), "step": 0, "rng": cube.rng}


def add(rgb, mask, tint):
    """Add a colour only where there's something to add: most of the cube is dark."""
    at = np.flatnonzero(mask > 0.004)
    rgb[at] += np.asarray(mask, np.float32)[at, None] * np.asarray(tint, np.float32)


def blossom(st, pitch, vine):
    """Open the next flower on the garden, high notes high up."""
    ok = np.flatnonzero(st["far"] <= max(1.0, st["reach"] + 0.35))
    if vine:  # only where the stem has been
        ok = np.flatnonzero((st["knots"] >= 0) & (st["knots"] <= max(1.0, st["reach"] * 2)))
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
    day_kind = st["step"] % 4
    st["night"] += ((s.drive < 0.45 or day_kind == NIGHT) - st["night"]) * (1 - np.exp(-beats / 4))
    # The big flower belongs to the chorus alone. With no deck to say so, it takes every fourth sixteen bars.
    storm = float(np.clip(s.storm * 3 - 1.7, 0, 1))
    if not (f.track and f.track.phrase):
        storm *= ear.beats // 64 % 4 == 3
    if s.since < 24:
        storm = 1.0
    st["gate"] = 1.0 if s.drop else st["gate"] + (storm - st["gate"]) * (1 - np.exp(-beats / 1.5))
    storm = st["gate"] if st["gate"] > 0.02 else 0.0
    night = st["night"] * (1 - storm)
    hush = s.togo < 3 and s.since > 20  # the last beats before a chorus: only a bud
    if s.drop:
        st["open"], st["reach"], st["spin"] = 0.0, 0.3, 0.0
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
    quiet = (1 - storm) * alive
    if quiet > 0.02 and day_kind == VINE:
        head = 0.35 + st["reach"] * 1.95
        stem = (st["stem"] >= 0) & (st["stem"] < head)
        sap = stem & ((st["stem"] - st["grow"] * 2 - ear.beats * 0.25 + 0.25 * st["hop"]) % 1.0 < 0.17)
        add(rgb, stem * (at.lane > 0.45) * 0.22 * quiet, c["moss"])
        add(rgb, sap * 0.8 * quiet, c["leaf"])
        add(rgb, (stem & (st["stem"] > head - 0.12)) * 1.0 * quiet, c["leaf"])
    elif quiet > 0.02:
        behind = st["reach"] - st["ragged"]
        here = (behind > 0) & (behind < 0.95)
        body = here * (st["leaf"] > 0.5 + 0.35 * np.clip(behind, 0, 1))
        tip = (behind > 0) & (behind < 0.07)
        moss = quiet * (1 - 0.6 * night) * (0.0 if day_kind == LEAF else 1.0)
        add(rgb, body * (0.10 + 0.05 * ear.thump) * moss, c["moss"])
        add(rgb, body * lit * (0.62 + 0.3 * ear.thump) * moss, c["leaf"])
        add(rgb, tip * 0.75 * moss, c["leaf"])
        near_sun = xyz - sun.astype(np.float32)
        globe = ball(near_sun, 0.85 if day_kind == LEAF else 0.75)
        if day_kind == LEAF:
            # A blade of grass as big as the cube. Where it slices the sun it burns.
            st["blade"] += beats * (0.03 + 0.22 * st["hop"])
            blade = inside(slab(turned(xyz, st["blade"], 0.95, 0.3), 0.15), 0.012)
            disc = inside(globe, 0.012)
            both = blade * disc
            add(rgb, (blade - both) * 0.8 * quiet, c["leaf"])
            add(rgb, (skin(globe, 0.12) * (1 - blade)) * 0.95 * quiet, c["sun"])
            add(rgb, both * quiet, c["petal"] * 0.8 + 0.2)
        else:
            add(rgb, skin(globe, 0.12) * 0.95 * (1 - night) * quiet, c["sun"])
        if night > 0.02:
            # The moon is a ball with a bite out of it
            bite = across.astype(np.float32) * 0.45 + np.array([0, 0.2, 0], np.float32)
            moon = inside(np.maximum(ball(near_sun, 1.0), -ball(near_sun - bite, 1.0)), 0.012)
            add(rgb, moon * 0.75 * night * quiet, c["dew"])
    root = np.clip(1.4 - st["creep"] / 0.1, 0, 1) * (0.25 + 0.5 * ear.thump) * quiet
    add(rgb, root, c["moss"])

    # Night: dew on the leaves, and a drop runs down a post on each snap
    if night > 0.02:
        st["glint"] = (st.get("glint", 0.0) + beats / 8) % 1.0
        glint = (st["leaf"] > 0.93) * (0.5 + 0.5 * np.sin(6.28 * (st["glint"] + st["leaf"] * 40)))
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

    # The chorus: the bud bursts, all at once, then the flower turns a notch on every bar
    if storm > 0.01:
        st["open"] += beats
        st["spin"] += beats * (0.05 + 0.85 * np.exp(-1.5 * (st["open"] % 4))) * np.pi / 3
        phase, twice = st["open"] % 32, s.drops > 1
        act = int(st["open"] // 32) % 4 if twice else -1  # -1 one flower, 0 cogs, 1 the far one, 2 outlines, 3 cogs
        full = 1.72 if act in (0, 3) else 3.1
        size = full * (1 - 0.15 * np.exp(-phase / 0.8)) * np.clip((32 - phase) / 2, 0, 1)
        burst = np.exp(-phase / 2.5)
        glow = storm * alive * (0.55 + 0.2 * ear.thump + 0.45 * burst)
        pair, hearts = [], np.zeros(len(xyz), np.float32)
        for k in {-1: (0,), 1: (1,)}.get(act, (0, 1)):
            g = 3 - st["creep"] if k else st["creep"]
            # Half a tooth apart, so one fills the edges as the other leaves them
            wave = np.cos(3 * (st["turn"] + (-1 if k else 1) * st["spin"])) * (-1 if k else 1)
            edge = 1 - 0.95 * np.maximum(np.sin(np.pi * np.clip(g / max(size, 0.05), 0, 1)), 0) ** 0.45
            petal = (g < size) & (wave > edge)
            rim = petal & (wave < edge + 0.25)
            tint = c["coral"] if (k == 1) != (act == 3) else c["petal"]
            if act == 2:
                petal = petal & (wave < edge + 0.6)
            pair.append(petal)
            add(rgb, petal * glow, tint)
            add(rgb, rim * glow * 0.5, (0.8, 0.8, 0.8))
            hearts = np.maximum(hearts, g < 0.34 + 0.1 * ear.thump + 0.2 * burst)
        if len(pair) == 2:  # gold where one flower lies over the other
            over = np.flatnonzero(pair[0] & pair[1])
            rgb[over] = rgb[over] * (1 - storm) + storm * alive * c["heart"]
        core = np.flatnonzero(hearts)
        rgb[core] *= 1 - storm
        add(rgb, hearts * storm * alive * (0.7 + 0.3 * ear.thump), c["heart"])

    # Bees go in hops, and stop on the way
    st["hop"] *= np.exp(-beats * 2.2)
    st["bees"].move(beats * (0.04 + 0.75 * st["hop"]) * np.linspace(0.6, 1.2, 9))
    many = int(round((3 + 6 * storm * (s.drops > 1)) * 2 * f.knob["bees"]))
    many = many if storm > 0.5 or day_kind == VINE else min(many, 2)
    dots = st["bees"].light(0.17)[:, :min(9, many)]
    if dots.shape[1]:
        bee = np.minimum(1, dots.max(axis=1) * 2)
        on = np.flatnonzero(bee)
        rgb[on] *= 1 - 0.9 * bee[on, None]
        add(rgb, bee * (0.85 - 0.35 * night) * alive, c["bee"])

    # The hero: a blossom for every syllable
    if hush:
        rgb *= 0.0
        bud = st["creep"] < 0.10 + 0.03 * s.togo + 0.04 * ear.thump
        add(rgb, bud * 0.8 * alive, c["heart"])
    if h.note or f.pad["bloom"].pressed:
        blossom(st, float(np.clip(h.pitch * 1.3, 0, 1)), day_kind == VINE and storm < 0.5)
    st["fall"][:, 1] -= beats * 0.28
    for k in np.flatnonzero(st["fall"][:, 1] > -1.35):
        idx, place = st["pillars"][int(st["fall"][k, 0])]
        y = st["fall"][k, 1]
        flake = np.abs(place[:, 1] - y - 0.05 * np.sin(y * 9)) < 0.08
        rgb[idx[flake]] += 0.65 * alive * (not hush) * c["petal"]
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
        shine = (0.75 + 0.5 * np.exp(-age) if newest else 0.38 * np.exp(-age / 9)) * alive
        if hush:
            shine *= 0.5 * (s.togo > 1.2)
        # Pale at night, gold against the big pink flower, so the voice always stands out
        tint = c["heart"] if storm > 0.5 else c["dew"] if night > 0.5 else c["coral"] if st["kind"][k] % 3 == 2 else c["petal"]
        middle = c["petal"] if storm > 0.5 or night > 0.5 else c["heart"]
        flower = ((r > 0.42) & (r < 1))[:, None] * tint + 0.45 * ((r > 0.86) & (r < 1))[:, None]
        rgb[idx] = rgb[idx] * 0.08 + shine * (flower + (r < 0.3)[:, None] * middle)
    np.clip(rgb, 0, 1, out=rgb)
