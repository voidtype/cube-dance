"""An old windmill at night, and the tune inside it that winds up the weather.

The tune is the crank. Every note ratchets the sails on by one notch and lights the next sail
lantern gold. Higher notes make that sail deeper, reaching back along the cube. The wind takes a spark
off each lit sail and carries it away along the frame. Between notes the mill is only thin moonlit spars, and the millstone turns on the floor against it, a notch a beat.
Rain runs down the posts on a slant and rings out where it lands. It thickens as the storm winds up.

Alone, the tune has one sail to turn. The beat brings a second, then a third, and the storm all four. In a breakdown the
rain turns to beads that climb, and the well fills, standing solid in two opposite posts. After the second storm the millstone lies drowned in it,
violet, turning over. Every other scene of a verse the cloth is furled and
the millstone tips up off the floor, a tilted slab cutting the frame, gold where a spar crosses it.

The drop is the strike: lightning in a black cube, the mill burnt white and stopped dead for one beat, a ring
of thunder leaving the place it hit, and then the sails tear loose. Four storms take turns. The first is
one bolt and lit sails. In the second two bolts fall, the sky itself is lit and the sails are shadows chopping
through it. In the third two bolts fall again and the full well goes up as two waterspouts, leaning funnels that walk round the mill
and turn gold where they meet a sail, white where they cross. In the last two bolts fall together, two more walk round to the other corners a beat apart, and two
mills turn against each other, one before a violet sky and one before a red one.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Song of Storms", "artist": "VGR", "bpm": 128, "seconds": 320}
SWATCHES = {"lantern": "#ffb02e", "timber": "#c8431a", "moon": "#9fc4d8", "rain": "#1f6fd0",
            "well": "#00a884", "sky": "#4a22b8", "bolt": "#e6dcff"}
KNOBS = {"rain": Knob(1.0, 0, 1.6), "wind": Knob(1.0, 0.2, 2.0)}
PADS = {"strike": Pad("fire", "bolt"), "flood": Pad("hold", "well")}
NOTCH = np.pi / 12  # six notes bring the next sail to where this one was


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "around", "lane"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {"hero": Hero("lead", 280, 1000), "score": Score(), "at": at,
            "upright": at.post | at.corner,
            "ground": at.up < 0.07,
            "pace": 0.75 + 0.5 * cube.rng.random(len(cube.runs))[at.run],
            "goal": 0.35, "turn": 0.35, "rush": 0.0, "yaw": 0.0, "face": 0, "scene": 0,
            "glow": np.zeros(4), "deep": np.zeros(4), "next": 0, "stone": 0.0, "stone_to": 0.0, "fall": 0.0,
            "water": 0.0, "wind": 0.0, "splashes": [], "bolts": [], "ripple": 0.0,
            "sparks": [], "reel": 0.0,
            "xyz": cube.xyz.astype(np.float32), "flare": at.up ** 1.4}


def roof(cube):
    """The four top corners, in order round the cube."""
    top = [i for i in range(8) if cube.corner_xyz[i][1] > 0]
    return sorted(top, key=lambda i: np.arctan2(cube.corner_xyz[i][2], cube.corner_xyz[i][0]))


def strike(cube, s, size=1.0, at=None, wait=0.0, rail=None):
    """A bolt down from the roof, along two rails and a post, with one fork."""
    if at is None:
        at = roof(cube)[int(cube.rng.integers(4))]
    first, second = (4, 1) if (cube.rng.random() < 0.5 if rail is None else rail) else (1, 4)
    path = [(at, at ^ first, 0), (at ^ first, at ^ first ^ 2, 1), (at ^ first ^ 2, at ^ first ^ 2 ^ second, 2)]
    if size > 0.9:
        path.append((at ^ first ^ 2, at ^ 2, 2))
    hit = cube.corner_xyz[at ^ first ^ 2]
    far = np.linalg.norm(cube.xyz - hit, axis=1) / 2.6
    s["bolts"] = s["bolts"][-3:] + [[-wait, [(*cube.route(a, b), n) for a, b, n in path], far, size]]


def mill(g, yaw, turn, count, side=1):
    """The sails on the face the mill looks out of: cloth, spar, and which sail each light is in."""
    yaw, turn = float(yaw), float(turn)  # plain numbers keep the arrays small and quick
    cos, sin = float(np.cos(yaw)), float(np.sin(yaw))
    depth = side * (g.x * sin + g.z * cos)
    u, v = g.x * cos - g.z * sin, g.y
    ang = (np.arctan2(v, u) - side * turn) % (2 * np.pi)
    which = (ang / (np.pi / 2)).astype(int) % 4
    off = (ang % (np.pi / 2)) * np.hypot(u, v)  # how far behind its spar
    there = (which % 2 == 0) if count == 2 else (which < count)
    return depth, which, off, there


def fling(cube, s, calm):
    """The wind takes a spark off the tip of the sail that was just lit."""
    way = s["face"] * np.pi / 2
    tip = s["goal"] + (s["next"] + 0.5) * np.pi / 2
    side = 1.3 * np.sign(np.cos(tip))
    here = np.array([1.3 * np.sin(way) + side * np.cos(way), 1.3 * np.sign(np.sin(tip)),
                     1.3 * np.cos(way) - side * np.sin(way)])
    a = int(np.linalg.norm(cube.corner_xyz - here, axis=1).argmin())
    back = 4 if abs(np.sin(way)) > 0.5 else 1
    if calm > 0.6:  # no wind: it climbs a post
        a = a if cube.corner_xyz[a][1] < 0 else a ^ 2
        legs = [(a, a ^ 2)]
    else:
        legs = [(a, a ^ back), (a ^ back, a ^ 5)]
    s["sparks"] = s["sparks"][-4:] + [[0.0, [cube.route(m, n) for m, n in legs]]]


def add(rgb, tone, much):
    """Most of the cube is dark, so only touch the lights that are on."""
    on = np.flatnonzero(much > 0.003)
    rgb[on] += tone * much[on, None]


def render(f, rgb):
    s, c, g, dt = f.state, f.colour, f.state["at"], f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, dt / q.span
    if f.discontinuity:
        s["splashes"], s["bolts"], s["sparks"], s["scene"], s["water"] = [], [], [], 0, 0.0
        s["glow"][:] = 0
    alive = min(1.0, 4 * f.energy)
    storm, calm = q.storm, 1 - min(1.0, q.drive * 1.6)
    way = 0 if f.freeze else -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))
        s[name] = float(s[name])

    # The tune winds the weather up. It takes a while to blow out again.
    ease("wind", max(storm, 0.45 * h.held + 0.3 * q.drive, ear.lift * 0.8), 6, 14)
    wind = float(s["wind"] * f.knob["wind"])
    tale = (q.drops - 1) % 4 if q.drops else 0  # storms take turns
    shadows = storm if tale % 2 else 0.0
    if q.drop or f.pad["strike"].pressed:
        first = int(f.cube.rng.integers(4))
        corners, rail = roof(f.cube), bool(f.cube.rng.random() < 0.5)  # the same way round, so two bolts take two posts
        for k, wait in {0: [(0, 0)], 1: [(0, 0), (2, 0)], 2: [(0, 0), (2, 0)], 3: [(0, 0), (2, 0), (1, 1), (3, 2)]}[tale]:
            strike(f.cube, s, 1.0, corners[(first + k) % 4], wait, rail)
        s["scene"] = q.scene
        s["rush"] = 1.0
    elif q.scene != s["scene"]:
        s["scene"] = q.scene
        s["face"] += 1
        if storm > 0.6:
            strike(f.cube, s, 0.7)

    # --- the tune turns the sails --------------------------------------------
    if h.note:
        s["goal"] -= NOTCH * way
        s["next"] = (s["next"] + 1) % 4
        s["glow"][s["next"]], s["deep"][s["next"]] = 1.0, h.pitch
        fling(f.cube, s, calm)
    elif h.on:
        s["glow"][s["next"]] = max(s["glow"][s["next"]], 0.85)
    s["glow"] *= np.exp(-beats / 0.55)
    s["rush"] *= np.exp(-beats / 5)
    s["goal"] -= way * beats * wind * (q.since > 1) * (0.03 + 0.17 * storm + 0.55 * s["rush"])
    s["turn"] += (s["goal"] - s["turn"]) * (1 - np.exp(-beats / 0.10))
    s["yaw"] += (s["face"] * np.pi / 2 - s["yaw"]) * (1 - np.exp(-beats / 0.8))

    # --- rain, down the posts. In a breakdown it goes back up -----------------
    s["fall"] += way * beats * (0.55 + 0.6 * wind if calm < 0.6 else -0.22)
    slant = g.up + 0.22 * wind * (g.x * float(np.cos(s["yaw"])) - g.z * float(np.sin(s["yaw"])))
    trail = (slant * 1.1 + float(s["fall"]) * s["pace"] + g.lane * 7) % 1.0
    many = np.clip(0.25 + 0.5 * wind + 0.2 * ear.air, 0, 0.8)
    if calm > 0.6:  # beads, climbing
        drops = (trail < 0.05) * (g.lane * 13 % 1 < 0.6) * s["upright"]
    else:
        drops = np.clip(1 - trail / (0.16 + 0.20 * wind), 0, 1) * (g.lane * 13 % 1 < many) * s["upright"]
    add(rgb, c["moon"] * 0.9 if calm > 0.6 else c["rain"], drops * f.knob["rain"] * alive * (0.75 + 0.25 * ear.air))
    if ear.snap or ear.beat and q.drive > 0.4 and ear.beats % 2 == 0:
        foot = f.cube.corner_xyz[[0, 5, 1, 4][int(f.cube.rng.integers(4))]]
        s["splashes"] = s["splashes"][-3:] + [[0.0, np.hypot(f.cube.xyz[:, 0] - foot[0], f.cube.xyz[:, 2] - foot[2])]]
    for one in s["splashes"]:
        one[0] += beats
        ring = np.clip(1.5 - np.abs(one[1] - 1.5 * one[0]) / 0.06, 0, 1) * s["ground"]
        add(rgb, c["moon"], ring * np.exp(-one[0] / 0.7) * 0.8 * alive)
    s["splashes"] = [one for one in s["splashes"] if one[0] < 2]

    # --- the millstone: two worn slabs on the floor, one heave a beat --------
    if ear.beat:
        s["stone_to"] += way / 16
    s["stone"] += (s["stone_to"] - s["stone"]) * (1 - np.exp(-beats / 0.12))
    tipped = storm < 0.4 and q.drive > 0.5 and q.scene % 2 == 1
    if tipped:
        lean = slab(turned(f.cube.xyz, s["stone"] * 2 * np.pi, 0.75), 0.22) < 0
        add(rgb, c["timber"], lean * (0.45 + 0.7 * ear.thump) * q.drive * alive)
    worn = np.abs((g.around - s["stone"]) * 2 % 1.0 - 0.5) < 0.13
    add(rgb, c["timber"], worn * s["ground"] * (not tipped) * q.drive * (0.35 + 0.9 * ear.thump) * alive)

    # --- the well fills in a breakdown and drains when the wind is back ------
    lull = tale == 2 and storm > 0.1 and calm > 0.5  # the waterspouts lose their wind and drop back into the well
    flood = f.pad["flood"].held or lull or calm > 0.6 and q.calm > 4
    ease("water", 0.62 if flood else 0.0, 1.5 if f.pad["flood"].held or lull else 8, 1.2)
    pillar = None
    if s["water"] > 0.02:
        s["ripple"] += beats
        ripple = float(s["ripple"])
        top = float(s["water"] * (0.94 + 0.10 * h.level)) + 0.035 * np.sin(2.6 * g.x + 0.8 * ripple) \
            + 0.03 * np.sin(3.1 * g.z - 0.6 * ripple)
        deep = top - g.up
        caustic = np.sin(9 * g.x + 5 * g.up + 0.5 * ripple) * np.sin(8 * g.z - 6 * g.up - 0.4 * ripple) > 0.55
        add(rgb, c["well"], alive * ((np.abs(deep) < 0.03) * 1.3 + (deep > 0) * (0.035 + 0.6 * caustic)))
        # Two posts, across from each other, stand full of water to the brim, and a swell climbs them
        pillar = g.post & (deep > 0) & ((g.x * g.z > 0) == (q.scene % 2 == 0))
        swell = (1.6 * g.up - 0.25 * ripple) % 1.0 < 0.3
        pillar = pillar * (0.7 + 0.6 * swell) * alive
        if q.drops >= 2:  # the storm took the millstone: it turns over slowly at the bottom of the well
            sunk = (deep > 0.03) & (slab(turned(f.cube.xyz, 0.20 * ripple, 0.95), 0.24) < 0)
            add(rgb, c["sky"], sunk * (0.55 + 0.6 * h.level) * alive * min(1.0, 1.6 * s["water"]))

    # --- the mill -------------------------------------------------------------
    count = 4 if storm > 0.4 or f.pad["strike"].active \
        else 1 if q.drive < 0.5 else 4 if q.drops else 2 + (q.opened > 64)
    rgb *= 1 - 0.5 * h.shine
    both = storm > 0.4 and (tale == 3 or q.scene % 2 == 1)  # a second mill at the back, turning against the first
    depth, which, off, there = mill(g, s["yaw"], s["turn"], count)
    parts = [(depth, which, off, there)] + ([mill(g, s["yaw"], s["turn"], count, -1)] if both else [])
    back = 0.86 - (0.86 if both else 1.2) * float(max(storm, 0.5 * q.drive))  # how deep the sails reach into the cube
    if tale == 3:
        back = max(back, 0.75)  # two flat skies facing each other, and black between them
    settle = float(np.clip(q.since / 1.0 - 0.6, 0, 1))
    width = 0.5 + 0.12 * float(storm)
    funnel = None
    if tale == 2 and storm > 0.1:  # the well goes up as two waterspouts that walk round the mill
        s["reel"] = reel = float(s["reel"] + way * beats * (0.5 + 0.5 * wind))
        walk = 0.35 * reel + 1.1 * g.up
        cos, sin = 0.95 * np.cos(walk), 0.95 * np.sin(walk)
        throat, spouts = 0.30 + 0.85 * s["flare"], []
        for side in (1, -1):  # a pair, always on opposite sides
            x, z = s["xyz"][:, 0] - side * cos, s["xyz"][:, 2] - side * sin
            gone = np.hypot(x, z) - throat
            twist = (np.arctan2(z, x) / np.pi + side * (1.6 * g.up - 0.5 * reel)) % 1.0 < 0.7
            spouts.append((np.abs(gone) < 0.30) & twist)
            funnel = gone if funnel is None else np.minimum(funnel, gone)
        spout = spouts[0] | spouts[1]
        rgb[np.flatnonzero(spout)] = 0
        add(rgb, c["well"], spout * float(np.clip(4 * storm - 0.4, 0, 0.95)) * settle * (0.95 + 0.5 * ear.thump) * alive)
        add(rgb, c["moon"], (spouts[0] & spouts[1]) * storm * settle * alive)
    if pillar is not None:
        add(rgb, c["well"], pillar)
    if shadows > 0.02:  # the sky lights up behind the mill, and the sails are cut out of it
        for n, (depth, which, off, there) in enumerate(parts):
            sky = (depth > back) * (off > 0.62)
            edge = (depth > back) * (np.abs(off - 0.66) < 0.05)
            rgb[np.flatnonzero((depth > back) & (off <= 0.62))] = 0
            tone = c["timber"] * 1.4 if tale == 3 and n else c["sky"]
            add(rgb, tone, sky * shadows * settle * (0.42 + 0.5 * ear.thump) * alive)
            add(rgb, c["bolt"], edge * shadows * settle * 0.7 * alive)
    for depth, which, off, there in parts:
        # In a gale the whole cloth shows, timber red, and heaves with the kick
        sail = (depth > back) & there & (off < width) & ((off / width * 3) % 1.0 < 0.78)
        red = max(0.0, max(storm, 0.7 * q.drive) - shadows)
        if red > 0.02:
            add(rgb, c["timber"], sail * red * settle * (0.42 + 0.5 * ear.thump) * alive
                * (not tipped) * (1 - 0.85 * storm if funnel is not None else 1))
        if funnel is not None:
            add(rgb, c["lantern"], (sail & spout) * storm * settle * alive)
        spar = (depth > min(back, 0.5)) * there * (off < 0.12)
        if tipped:
            add(rgb, c["lantern"], (spar & lean) * 1.0 * alive)
        add(rgb, c["moon"], spar * (0.75 + 0.25 * ear.thump) * settle * alive * (1 - 0.5 * calm))
    rgb *= q.light

    if q.since < 2.5:  # the mill burnt white, stopped dead for a beat
        burn = 1.0 if q.since < 0.8 else np.exp(-(q.since - 0.8) / 0.4)
        if tale == 2:
            flat = funnel < 0 if funnel is not None else np.zeros(g.n, bool)
        else:
            flat = np.zeros(g.n, bool)
            for depth, which, off, there in parts:
                flat |= (off < 0.34) & (depth > (-0.1 if tale == 0 else -1.1))
        rgb *= 1 - 0.8 * burn
        add(rgb, c["bolt"] if q.since < 0.8 else c["lantern"], flat * burn * 0.9)
    # --- lightning, only at the peaks -----------------------------------------
    for bolt in s["bolts"]:
        bolt[0] += beats
        age, legs, far, size = bolt
        if age < 0:
            continue
        if q.since > 2.5 or tale == 3 and age < q.since - 0.5:  # the drop has made its own dark
            rgb *= 1 - 0.6 * size * np.exp(-age / 0.5)
        ring = np.clip(1.4 - np.abs(far - 0.75 * age) / 0.07, 0, 1) * np.exp(-age / 1.3)
        add(rgb, c["sky"], ring * 1.5 * size * (age > 0.1))
        for idx, along, n in legs:
            come = np.clip((age * 14 - along - n) * 6, 0, 1)
            jag = 0.35 + 0.65 * (np.sin(23 * along + 5 * n) + np.sin(57 * along) > -0.3)
            rgb[idx] += c["bolt"] * (come * jag * size * (np.exp(-age / 0.35) * 1.3 + 0.35 * np.exp(-age / 1.4)))[:, None]
    s["bolts"] = [b for b in s["bolts"] if b[0] < 5]

    # --- the note, last: one whole sail in lantern light ----------------------
    for depth, which, off, there in parts:
        glow = s["glow"].astype(np.float32)[which] if count == 4 else np.where(there, s["glow"].max(), 0.0)
        reach = 0.86 - 1.5 * (s["deep"].astype(np.float32)[which] if count == 4 else h.pitch) * (0.4 + 0.6 * glow)
        cloth = (off < width) * (depth > (reach if not both else 0.86))
        lattice = np.where((off / width * 3) % 1.0 < 0.78, 1.0, 0.15)  # laths across the sail
        hot = cloth * lattice * glow * alive * q.hero_light
        on = np.flatnonzero(hot > 0.004)
        hot, gold = hot[on, None], np.clip(1.5 * glow[on, None] - 0.2, 0, 1)
        rgb[on] = rgb[on] * (1 - 0.9 * np.minimum(hot, 1)) \
            + (c["timber"] + (c["lantern"] - c["timber"]) * gold) * hot * 1.25
    # --- the sparks the wind took ---------------------------------------------
    for spark in s["sparks"]:
        spark[0] += beats * (0.35 if calm > 0.6 else 0.75)
        leg = int(spark[0])
        if leg < len(spark[1]):
            idx, along = spark[1][leg]
            gap = spark[0] - leg - along
            lit = np.flatnonzero((gap > -0.02) & (gap < 0.09))
            rgb[idx[lit]] = c["lantern"] * 1.2 * alive * q.hero_light
    s["sparks"] = [one for one in s["sparks"] if one[0] < len(one[1])]
    f.light("strike", c["bolt"], 0.2 + 0.8 * storm)
    f.light("flood", c["well"], 0.2 + 0.8 * s["water"])
