"""A square of origami paper, vermilion on one side and cream on the other, folded out of light.

THE CREASE is the lead: every note presses a hard cream V into the frame, two edges ruled outwards from
one corner, high notes at the top. THE SHEET is the verse: a single face hinged on an edge of the cube,
tucking in a quarter turn at a time and landing flat. THE FALLING LEAF is the breakdown: the sheet lets go
and rocks its way down through the dark. THE PLANE is the drop: the sheet snaps shut down the middle and a
dart shoots off round the frame, looping the loop and leaving a dashed line behind it like in a comic.
Behind it the paper keeps being folded: wings that beat on the kick, then a pleated fan, then a paper
fortune teller whose mouth opens one way on the kick and the other on the snare. The second drop starts
with the fortune teller and throws two planes, the third three.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Paper Planes", "artist": "Virtual Riot", "bpm": 175.14, "seconds": 229}
SWATCHES = {"red": "#ff2208", "cream": "#ffe9c4", "sky": "#1668ff", "ink": "#1a16b0"}
KNOBS = {"crease": Knob(1.0, 0, 1.5), "paper": Knob(1.0, 0.2, 1.5), "speed": Knob(1.0, 0.25, 2.0)}
PADS = {"throw": Pad("fire", "cream"), "open": Pad("hold", "red")}

FLIGHT = (0, 4, 6, 2, 0, 1, 5, 7, 3, 1)  # corners: a loop on one side, across, a loop on the other
HINGES = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], np.float32)


def ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def setup(cube):
    # A crease is two edges leaving one corner
    creases = []
    for c in range(8):
        for skip in (4, 2, 1):
            far = np.full(cube.n, 9.0, np.float32)
            for bit in (4, 2, 1):
                if bit != skip:
                    lights, along = cube.route(c, c ^ bit)
                    far[lights] = np.minimum(far[lights], along)
            creases.append(far)
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "xyz": np.asarray(cube.xyz, np.float32),
            "corner": np.asarray(cube.corner_xyz), "creases": creases, "marks": [], "turn": 0,
            "fly": 0.0, "stamp": np.zeros(cube.n, np.float32), "ink": np.zeros(cube.n, np.float32),
            "tuck": 0.0, "fall": 0.0, "sway": 0.0, "kick": 0.0, "mouth": 0.0, "goal": 0.0, "throw": 99.0, "calm": 0.0}


def flight(corner, u, other=0):
    """Where a plane is after ``u`` edges, and which way it's pointing."""
    i = int(np.floor(u))
    a, b, c = (corner[FLIGHT[(i + k) % len(FLIGHT)] ^ other] for k in range(3))
    v = u - i
    ahead, then = (b - a) / 2.6, (c - b) / 2.6
    lean = ease((v - 0.7) / 0.3) * 0.5
    nose = ahead * (1 - lean) + then * lean
    return a + (b - a) * v, nose / (np.linalg.norm(nose) + 1e-6), then


def dart(xyz, spot, nose, then):
    """A paper dart: two swept wings and a keel."""
    side = np.cross(nose, then)
    side = side / (np.linalg.norm(side) + 1e-6)
    top = np.cross(side, nose)
    p = xyz - spot.astype(np.float32)
    z, x, y = p @ nose.astype(np.float32), p @ side.astype(np.float32), p @ top.astype(np.float32)
    back = 0.40 - z  # from the tip
    body = (back > 0) & (back < 1.5)
    wing = body & (np.abs(y - 0.25 * np.abs(x)) < 0.17) & (np.abs(x) < 0.17 + 0.6 * back)
    keel = body & (np.abs(x) < 0.18) & (y < 0.18) & (y > -0.08 - 0.45 * back)
    return wing | keel, x


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = dt / s.span
    if f.discontinuity:
        st["marks"].clear()
        st["ink"][:] = 0
        st["throw"] = 99.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    calm = float(np.clip((s.calm - 3) / 4, 0, 1))
    st["calm"] += (calm - st["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = st["calm"]
    st["throw"] += beats
    if s.drop or f.pad["throw"].pressed:
        st["throw"] = 0.0
        st["fly"] = np.floor(st["fly"])
        st["ink"][:] = 0
    fresh = st["throw"]
    st["kick"] = 1.0 if ear.kick or ear.beat else st["kick"] * np.exp(-beats / 0.45)
    if ear.kick or ear.beat:
        st["goal"] = 0.0
    if ear.snap:
        st["goal"] = 1.0
    st["mouth"] += (st["goal"] - st["mouth"]) * (1 - np.exp(-beats / 0.12))
    dim = 1 - 0.45 * h.shine
    paper = k["paper"] * alive

    # --- the verse: one face, tucked in along an edge and laid flat ----------
    quiet = (1 - calm) * (1 - storm)
    st["tuck"] += beats / 4 * (0.3 + 0.7 * s.drive)
    if quiet > 0.02:
        turn = int(st["tuck"])
        q = ease((st["tuck"] - turn) * 1.6)  # fold, then rest flat
        flat = (xyz[:, 0], xyz[:, 1]) if turn // 4 % 2 == 0 else (xyz[:, 2], xyz[:, 1])
        hinge = HINGES[turn % 4]
        before = HINGES[(turn - 1) % 4] - hinge
        after = HINGES[(turn + 1) % 4] - hinge
        way = (before * np.cos(q * np.pi / 2) + after * np.sin(q * np.pi / 2)) / 2
        u, v = flat[0] - hinge[0] * 1.22, flat[1] - hinge[1] * 1.22
        off = np.abs(u * way[1] - v * way[0])
        on = inside(off - 0.075) * (u * way[0] + v * way[1] > -0.12)
        moving = 4 * q * (1 - q)
        ink = c["sky"] * (1 - moving) * (0.2 + 0.3 * st["kick"] * s.drive) + c["red"] * moving
        rgb += (on * quiet * paper * dim)[:, None] * ink

    # --- the breakdown: the sheet falls like a leaf --------------------------
    st["fall"] += beats / 16
    st["sway"] += beats / 8
    if calm > 0.02:
        down = st["fall"] % 1.0
        swing = np.sin(2 * np.pi * st["sway"])
        lift = 1.7 - 3.4 * down + 0.22 * np.cos(4 * np.pi * st["sway"])
        p = turned(xyz, yaw=2.4 * st["fall"], roll=0.55 * swing, at=(0.5 * swing, lift, 0))
        leaf = inside(np.abs(p[:, 1]) - 0.07)
        edge = np.clip(p[:, 0] * 6, -1, 1)[:, None] * 0.5 + 0.5
        ends = np.sin(np.pi * down) ** 0.5
        rgb += (leaf * calm * paper * 0.8 * ends * dim)[:, None] * (c["sky"] * (1 - edge) + c["cream"] * 0.7 * edge)

    # --- the drop: the paper is folded behind the planes ---------------------
    if storm > 0.02 or f.pad["open"].held:
        x, y, z = xyz.T
        kind = (s.scene + (2 if s.drops == 2 else 1 if s.drops > 2 else 0)) % 3
        if f.pad["open"].held:
            kind = 2
        if fresh < 4:  # the sheet snaps shut down its middle
            shut = ease(fresh / 1.0)
            tilt = 0.05 + 1.12 * shut
            off = (y - 1.0 * shut) * np.cos(tilt) + np.abs(x) * np.sin(tilt)
            on, side = inside(np.abs(off) - 0.34), x
            on = on * np.clip(4 - fresh, 0, 1)
        elif kind == 0:  # wings
            tilt = 0.62 - 0.85 * st["kick"]
            p = turned(xyz, yaw=np.pi / 4 * ((ear.beats // 8) % 2) * 2)
            off = (p[:, 1] - 0.1) * np.cos(tilt) - np.abs(p[:, 0]) * np.sin(tilt)
            on, side = inside(np.abs(off) - 0.18), p[:, 0]
        elif kind == 1:  # pleats, squeezed by the kick
            along = x if (ear.beats // 16) % 2 == 0 else z
            wide = 0.88 - 0.26 * st["kick"]
            fold = (along / wide + 0.5) % 2.0
            zig = np.abs(fold - 1) * 2 - 1
            high = 0.35 + 0.65 * st["kick"]
            off = (y - high * zig) / np.hypot(1, 2 * high / wide)
            on, side = inside(np.abs(off) - 0.15), fold - 1
        else:  # the fortune teller
            m = st["mouth"]
            ax, az = 0.35 + 0.75 * (1 - m), 0.35 + 0.75 * m
            q = np.maximum(np.abs(np.abs(x) - ax), np.abs(np.abs(z) - az))
            off = (y - (1.15 - 2.2 * q)) / 2.4
            on, side = inside(np.abs(off) - 0.13), x * z
        two = (side > 0)[:, None]
        rgb += (on * storm * paper * (1 - 0.25 * h.shine))[:, None] * np.where(two, c["red"], c["cream"] * 0.5) * (0.65 + 0.35 * st["kick"])

    # --- the planes and their dashed lines -----------------------------------
    before = st["fly"]
    fast = 2.0 if fresh < 4 else 1.0
    st["fly"] += beats * fast * k["speed"] * (0 if f.freeze else 1)
    st["ink"] *= np.exp(-beats / 3.5)
    count = (1 if s.drops < 2 else min(3, s.drops)) if storm > 0.3 else 0
    if fresh < 16:
        count = max(count, 1)
    craft = np.zeros(g.n, bool)
    wing = np.zeros(g.n, np.float32)
    for i in range(count):
        u, other = (st["fly"], (0, 7, 2)[i])
        spot, nose, then = flight(st["corner"], u, other)
        shape, x = dart(xyz, spot, nose, then)
        wing[shape] = x[shape]
        craft |= shape
        gone = xyz - (spot - 0.85 * nose).astype(np.float32)
        near = np.square(gone).sum(axis=1) < 0.36 ** 2
        st["stamp"][near] = u + (gone[near] @ nose.astype(np.float32)) / 2.6
        st["ink"][near] = 1.0
    if before != st["fly"] or f.freeze:
        dash = (st["stamp"] * 5 % 1.0 < 0.55) * st["ink"] * (st["ink"] > 0.08)
        rgb += (dash * 0.9 * alive * dim)[:, None] * c["sky"]
    if craft.any():
        rgb[craft] = np.where((np.abs(wing[craft]) < 0.05)[:, None], c["red"], c["cream"]) * alive * (1 - 0.25 * h.shine)
    rgb *= s.light

    # --- the lead: every note presses a crease -------------------------------
    if h.note:
        st["turn"] += 1
        top = 2 if h.pitch > 0.45 else 0
        around = (0, 4, 5, 1)[(st["turn"] * 3 + (st["turn"] // 4)) % 4]
        for m in st["marks"]:
            m[2] = True
        st["marks"] = st["marks"][-2:] + [[(around | top) * 3 + st["turn"] % 3, 0.0, False, 1.0]]
    for m in st["marks"]:
        m[1] += beats
        going = m[2] or not h.on
        m[3] *= np.exp(-beats / ((0.3 if going else 2.5) * (1 - 0.65 * storm)))
        far = st["creases"][m[0]]
        reach = 0.18 + (0.62 - 0.17 * storm) * ease(m[1] / 0.5)  # shorter in the drop, to leave the planes room
        on = far < reach
        tip = on & (far > reach - 0.12) & (m[1] < 0.6)
        power = m[3] * k["crease"] * s.hero_light * alive
        if power > 0.02:
            rgb[on] = np.maximum(rgb[on] * (1 - min(1, power)), c["cream"] * min(1.0, power))
            rgb[tip] += c["cream"] * power * 0.4
    st["marks"] = [m for m in st["marks"] if m[3] > 0.03]
    np.clip(rgb, 0, 1, out=rgb)
