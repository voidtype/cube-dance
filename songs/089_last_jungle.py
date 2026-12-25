"""The last tree in the city. A dead steel scaffold, one living corner.

1. THE VINE. Everything green grows out of a single root corner and climbs by twining: a hard
   diagonal stripe screwing its way round each truss edge, lunging forward on every kick. The
   intro is one shoot on black, and every eight bars another sets off by a different way.
2. THE LEAF (hero). Each note of the lead snaps open a pointed leaf on a vine, low notes by the
   root and high ones out at the tips. It opens white-lime, holds with the note, and shrivels.
3. THE JUNGLE. First drop: all the vines burst from the root at once and take the cube in two bars,
   with magenta flowers popping at each corner they reach. Later scenes strangle a few edges,
   put yellow eyes in the dark, and swing a machete on the snare that cuts a black slot.
4. THE FIRE. Second drop: an ember at the corner furthest from the root eats back along the vines,
   green in front, a white-orange lip, black char and rising sparks behind. The root shoots
   again and burns again. In a breakdown only fireflies and one leaf by the root are left.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, skin, slab, turned

API = 1
SONG = {"title": "Last Jungle", "artist": "Sub Focus", "bpm": 145, "seconds": 219}
SWATCHES = {"vine": "#0ac22a", "moss": "#00502c", "leaf": "#d8ff6a", "flower": "#ff1a8c", "eye": "#ffc800",
            "flame": "#ff5a00", "coal": "#b01000", "steel": "#3a5a78", "lip": "#ffe2a0"}
KNOBS = {"growth": Knob(1.0, 0.3, 2.0), "leaves": Knob(1.0, 0.0, 1.4)}
PADS = {"burst": Pad("fire", "vine"), "burn": Pad("hold", "flame")}
# Turns each vine takes from the root: which axis bit of the corner number to flip next
WAYS = ((2, 4, 1, 2, 4), (4, 1, 2, 4, 2), (1, 2, 4, 1, 2), (2, 1, 4, 2, 1))
ROOT = 5


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "lane", "gaps"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    corners = np.asarray(cube.corner_xyz)
    dist = np.full((len(WAYS), cube.n), 99.0, np.float32)
    twist = np.zeros((len(WAYS), cube.n), np.float32)
    stops = []
    for v, way in enumerate(WAYS):
        here, seen = ROOT, [ROOT]
        for k, bit in enumerate(way):
            there = here ^ bit
            pixels, along = cube.route(here, there)
            fresh = dist[v, pixels] > 90
            px, al = pixels[fresh], along[fresh]
            axis = (4, 2, 1).index(bit)
            side = [j for j in range(3) if j != axis]
            off = cube.xyz[px][:, side]
            strip = off - np.median(cube.xyz[pixels][:, side], axis=0)
            dist[v, px] = k + al
            twist[v, px] = np.arctan2(strip[:, 1], strip[:, 0])
            here = there
            seen.append(here)
        stops.append(seen)
    # How far a flame has to creep along the frame from the root's far corner
    far = np.abs(cube.xyz - corners[7 - ROOT]).sum(axis=1) / 2.6
    return {"hero": Hero("lead", 370, 950), "score": Score(), "at": at, "dist": dist, "twist": twist, "coil": twist - np.float32(9.425) * dist,
            "stops": stops, "far": far.astype(np.float32), "flies": Walkers(cube, 5),
            "lick": (0.10 * np.sin(9 * at.x + 5 * at.z) + 0.12 * at.lane).astype(np.float32),
            "grown": np.zeros(len(WAYS)), "leaf": [], "turn": 0.0, "burn": 0.0, "puff": 0.0, "slash": 9.0,
            "cut": 0, "count": 0, "bloom": np.zeros(8), "rise": 0.0, "eyes": 0.0, "pair": 0, "act": -1, "storms": 0}


def stem(st, v, grown, fat, turn):
    """One twining vine up to its growing tip, and how close each light is to that tip."""
    d = st["dist"][v]
    here = np.flatnonzero(d < grown)
    body = np.zeros(len(d), np.float32)
    body[here] = np.cos(st["coil"][v][here] + np.float32(turn % 6.2832)) > 1 - 2 * fat
    return body, np.clip(1 - np.abs(d - grown + 0.07) / 0.09, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["leaf"].clear()
        st["grown"][:] = 0
        st["bloom"][:] = 0
        st["act"], st["burn"], st["slash"] = -1, 0.0, 9.0
    alive = min(1.0, 3 * f.energy)
    storming = s.drops > 0 and (s.storm > 0.6 or s.drive > 0.5)  # loose until the next breakdown
    st["storms"] += s.drop
    fire = (storming and st["storms"] % 2 == 0) or f.pad["burn"].held
    scene = s.scene % 4
    burst = s.drop or f.pad["burst"].pressed

    # --- growing ---------------------------------------------------------------
    act = s.opened // 32
    if act != st["act"]:  # a new shoot leaves the root, the one before it starts to fade
        st["act"] = act
        if not storming:
            st["grown"][act % 4] = 0.25
    if burst:
        st["grown"][:] = 0.35 if not fire else 3.0  # the second time the jungle is there already, to burn
        st["bloom"][:] = 0.0
        st["bloom"][ROOT if not fire else 7 - ROOT] = 1.0
        st["burn"] = 1.5  # already well alight as it lands
    lunge = (0.25 + 2.2 * ear.thump) * f.knob["growth"]
    if storming:
        old = st["grown"].copy()
        st["grown"] += beats * (lunge * 0.4 + 2.2 * np.exp(-s.since / 0.7))
    else:
        old = st["grown"].copy()
        st["grown"][act % 4] += beats * lunge * 0.17 * (s.drive > 0.4)
    st["grown"] = np.minimum(st["grown"], 5.0)
    for v in range(4):
        for k in range(1, 6):
            if old[v] < k <= st["grown"][v]:
                st["bloom"][st["stops"][v][k]] = 1.0
    st["bloom"] *= np.exp(-beats / 2.5)
    st["turn"] += beats * (0.25 + 1.6 * ear.rumble * storming)
    st["rise"] += beats * 0.35

    # --- the steel it climbs on: joints only, one per beat ---------------------------
    if ear.beat:
        st["count"] += 1
    if not storming and s.drive > 0.4:
        joint = (st["count"] * 3) % 8
        rgb += c["steel"] * ((g.gaps[:, joint] < 0.13) * ear.thump * 0.9 * alive)[:, None]

    # the seed: the root's own lacing never quite goes out until the jungle is loose
    if not storming:
        rgb += c["vine"] * ((g.gaps[:, ROOT] < 0.14) * (0.22 + 0.5 * ear.thump) * min(1.0, 8 * f.energy))[:, None]

    # --- the vines ------------------------------------------------------------------------
    green = np.zeros(f.cube.n, np.float32)
    tips = np.zeros(f.cube.n, np.float32)
    fat = 0.24 + 0.16 * ear.rumble
    for v in range(4):
        if storming:
            power = 1.0
            if scene == 1 and not fire:  # strangle: two vines at a time swap on the bar
                power = float((st["count"] // 4 + v) % 2 == 0)
            elif scene == 2 and not fire:
                power = 0.35
        else:
            age = (act - v) % 4
            power = (1.0, 0.30, 0.12, 0.0)[age] * (0.25 + 0.75 * s.drive)
        if power <= 0 or st["grown"][v] <= 0:
            continue
        body, tip = stem(st, v, st["grown"][v], fat, st["turn"] * (1 if v % 2 else -1))
        np.maximum(green, body * power, out=green)
        if st["grown"][v] < 4.95:
            np.maximum(tips, tip * power, out=tips)
    level = (0.5 + 0.5 * ear.thump + 0.4 * np.exp(-s.since / 3)) * alive * (1 - 0.55 * h.shine)

    # --- the machete: a slanted sheet that swings through on the snare and leaves a slot -----
    st["slash"] += beats
    if ear.snap and st["slash"] > 0.9:
        st["slash"], st["cut"] = 0.0, st["cut"] + 1
    if storming and not fire and scene >= 2 and st["slash"] < 1.0:
        blade = turned(f.cube.xyz, 1.57 * st["cut"], 0.0, 0.75 * (-1) ** st["cut"],
                       (0, 1.5 - 3.0 * min(1.0, st["slash"] * 1.6), 0))
        d = slab(blade, 0.0)
        green *= d > 0.38
        rgb += c["leaf"] * (skin(d, 0.09) * (1 - st["slash"]) * alive)[:, None]

    # --- fire: the lip creeps back to the root, char behind it ---------------------------------
    if fire:
        st["burn"] += beats * (0.03 + 0.22 * ear.thump)
        if st["burn"] > 3.5:  # burnt out. The root shoots again
            st["burn"], st["grown"][:] = 0.0, 0.0
        front = st["burn"] + st["lick"] + 0.05 * np.sin(5 * st["rise"] + 20 * g.lane) - st["far"]
        green *= front < 0
        tips *= front < 0
        hot = np.clip(1.25 - front / 0.9, 0, 1) * (front > 0)
        tongue = (np.sin(14 * g.up - 6.3 * st["rise"] * 2 + 9 * g.lane) > 0.1 - 0.9 * hot)
        rgb += c["flame"] * (hot * tongue * (0.7 + 0.5 * ear.thump) * alive)[:, None]
        rgb += c["lip"] * ((np.abs(front - 0.05) < 0.05) * 0.95 * alive)[:, None]
        climb = (g.up * 1.2 - st["rise"] * (0.6 + 0.7 * g.lane) + 7 * g.lane) % 1.0
        rgb += c["coal"] * ((front > 0.7) * (climb < 0.13) * (g.lane < 0.7) * alive)[:, None]
    rgb += c["vine"] * (green * level * (0.5 if fire else 1.0))[:, None]
    rgb += c["leaf"] * (tips * (0.35 + 0.65 * ear.thump) * alive * (1 - 0.4 * h.shine))[:, None]

    # --- flowers where a vine reaches a corner: a ring that opens ----------------------------
    if storming and not fire:
        for k in np.flatnonzero(st["bloom"] > 0.05):
            b = st["bloom"][k]
            ring = np.abs(g.gaps[:, k] - 0.30 * (1 - b)) < 0.05 + 0.03 * b
            rgb += c["flower"] * (ring * b**0.6 * alive)[:, None]

    # --- eyes in the undergrowth: a pair of dots, looking, blinking, somewhere else ---------
    watching = (storming and not fire and scene == 2) or (not storming and act % 4 == 3 and s.drive > 0.4)
    st["eyes"] += beats
    if st["eyes"] > 4:
        st["eyes"], st["pair"] = 0.0, (st["pair"] + 5) % 8
    if watching and (st["eyes"] < 3.4) and not 1.9 < st["eyes"] < 2.1:
        k = st["pair"]
        for bit in (4, 1):  # one eye on each side of the corner, along the rails
            other = f.cube.corner_xyz[k ^ bit]
            spot = f.cube.corner_xyz[k] * 0.74 + other * 0.26
            rgb += c["eye"] * ((np.linalg.norm(f.cube.xyz - spot, axis=1) < 0.17) * alive)[:, None]

    # --- quiet: fireflies ---------------------------------------------------------------
    st["flies"].move(beats * 0.12)
    calm = (1 - s.drive) * (1 - s.storm)
    if calm > 0.05:
        glow = st["flies"].light(0.16) * (0.5 + 0.5 * np.sin(st["rise"] * 4 + np.arange(5) * 1.9))
        rgb += c["eye"] * (glow.max(axis=1) * calm * 0.8)[:, None]
        rgb += c["moss"] * ((g.gaps[:, ROOT] < 0.22) * calm)[:, None]
    rgb *= s.light

    # --- the hero: a leaf for each note ---------------------------------------------------
    if h.note:
        ways = [v for v in range(4) if st["grown"][v] > 0.3] or [0]
        v = ways[st["count"] % len(ways)]
        reach = max(0.5, st["grown"][v])
        spot = 0.15 + (reach - 0.2) * float(np.clip(h.pitch, 0, 1))
        st["leaf"] = st["leaf"][-3:] + [[v, spot, 0.0, 1.0]]
    for i, leaf in enumerate(st["leaf"]):
        leaf[2] += beats
        newest = i == len(st["leaf"]) - 1
        if not (newest and h.on):
            leaf[3] *= np.exp(-beats / 0.8)
        if leaf[3] < 0.04:
            continue
        v, spot, age, bright = leaf
        size = 0.30 * min(1.0, 0.35 + age * 4) * (0.5 + 0.5 * bright)
        near = np.flatnonzero(np.abs(st["dist"][v] - spot) < size)
        u = (st["dist"][v][near] - spot) / size
        # pointed at both ends: wide across the truss in the middle, one strip at the tips
        blade = np.cos(st["twist"][v][near] - 0.8) > 2.2 * np.abs(u) - 1.2
        vein = np.clip(1.2 - np.abs(u), 0, 1)
        tone = c["vine"] + (c["leaf"] - c["vine"]) * min(1.0, bright * 1.3)
        lit = blade * vein * bright * s.hero_light * f.knob["leaves"]
        rgb[near] = rgb[near] * (1 - 0.8 * blade * min(1.0, bright))[:, None] + tone * (1.25 * lit)[:, None]
