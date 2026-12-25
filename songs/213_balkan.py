"""A brass band on a runaway cart. The left and right sides of the cube are its two wheels: hard red
spokes that turn with the beat, coast in a breakdown and wind up again before the drop. Under them
the rail joints go clickety-clack, front sleeper, back sleeper.

The brass is the hero. Every note is a trumpet laid along one edge: a thin gold tube from the
mouthpiece, a white-hot slug of breath that shoots down it, and at the far corner a bell that swells
open along the other two edges as the note does. Low notes lie on the floor, middle ones point up a
post, high ones run along the roof. On the snare a china plate is
thrown over the top of one side and smashes into blue and white shards at the corner where it lands.

The intro is one wheel with one spoke. The breakdown is a held horn over a wheel that's rolling
to a stop, with lanterns swinging. Two black beats, then every drop lands its own way: one giant
tuba blown from a floor corner up through the cube, two great wheels crossing at right angles and
white where their spokes cut each other, a china shop going over, two fluted tubas blown at each
other. Then a wheel comes off its axle and rolls through, breaking plates at the floor corners.
Each chorus starts at a different one of four turns: both wheels, the plate throwers, the bucking
cart with a wheel through its planks, and two bands answering each other over a single fat spoke.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, inside, skin, turned

API = 1
SONG = {"title": "Balkan", "artist": "Omiki", "bpm": 140, "seconds": 387}
SWATCHES = {"red": "#e0100c", "gold": "#ff9a10", "hot": "#fff0c0", "china": "#3f7dff", "wine": "#5a0626"}
KNOBS = {"brass": Knob(1.0, 0, 1.5), "wheels": Knob(1.0, 0.2, 2.0)}
PADS = {"plate": Pad("fire", "china"), "runaway": Pad("fire", "red")}
RING = (0, 1, 5, 4)  # bottom corners going round; +2 is the corner above
TAU = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    horns = {}
    for a in range(8):
        for d in (4, 2, 1):
            b = a ^ d
            way = (corner[b] - corner[a]) / np.linalg.norm(corner[b] - corner[a])
            off = cube.xyz - corner[a]
            along = (off @ way).astype(np.float32) / 2.6
            out = np.linalg.norm(off - np.outer(off @ way, way), axis=1).astype(np.float32)
            open_ = 0.24 + 1.8 * np.clip((along - 0.72) / 0.28, 0, 1) ** 2  # as wide as a bell gets
            near = np.flatnonzero(out < open_ + 0.03)
            horns[a, b] = near, along[near], out[near]
    at = Place(cube)
    tubas = []
    for a in (0, 7):  # blown from here through to the opposite corner
        way = -corner[a] / np.linalg.norm(corner[a])
        off = cube.xyz - corner[a]
        flat = off - np.outer(off @ way, way)
        side = np.cross(way, (0, 1, 0))
        side /= np.linalg.norm(side)
        tubas.append(((off @ way).astype(np.float32), np.linalg.norm(flat, axis=1).astype(np.float32),
                      (np.arctan2(flat @ np.cross(way, side), flat @ side) / TAU).astype(np.float32)))
    gaps, lane = (at.gaps * 2.6).astype(np.float32), at.lane
    return {
        "hero": Hero("stab", 380, 1600), "score": Score(), "at": at,
        "horns": horns, "side": [z > 1.02, z < -1.02],
        "angle": (np.arctan2(y, x) / TAU).astype(np.float32),
        "cross": (np.arctan2(y, z) / TAU).astype(np.float32), "tubas": tubas, "far": gaps, "hit": 9.0,
        "sleeper": [(y < -1.1) & (x > 1.1), (y < -1.1) & (x < -1.1)],
        "near": [(i, gap[i], lane[i]) for gap in gaps.T for i in [np.flatnonzero(gap < 1.5)]],
        "pos": np.asarray(cube.xyz, np.float32),
        "turn": 0.0, "speed": 0.1, "clack": np.zeros(2), "half": 0.0, "step": 0, "blown": [],
        "kind": 0, "plates": [], "smashes": [], "thrown": 0, "wait": 0.0, "sway": 0.0, "loose": 9.0,
    }


def spin(angle, turn, count, share):
    """Fat spokes with hard sides: this many, filling this share of the circle."""
    return np.clip((share / 2 - np.abs((angle - turn) * count % 1.0 - 0.5)) * 30, 0, 1)


def land(v, c, kind, u, rgb):
    """The first two beats of a drop, u beats in. Whole at once, then eaten from where it began."""
    front = 4.7 * (0.8 + 0.2 * min(1.0, u / 0.25))
    tail = 4.7 * np.clip((u - 0.9) / 1.1, 0, 1)
    if kind == 0:  # one tuba
        along, out, _ = v["tubas"][0]
        edge = 0.64 * along - out
        horn = np.clip(edge * 40, 0, 1) * (along < front) * (along > tail)
        lip = horn * ((edge < 0.20) | (along > front - 0.5))
        rgb += c["gold"] * (horn * 1.2)[:, None] + c["hot"] * (lip * 0.9)[:, None]
    elif kind == 1:  # two great wheels, one across the other
        share = 0.23 * min(1.0, (2 - u) / 1.1)
        step = 0.09 * np.floor(u * 2) + 0.03 * u
        one, two = spin(v["angle"], step, 4, share), spin(v["cross"], 0.125 - step, 4, share)
        both = one * two
        rgb += (c["gold"] * (one * 1.2)[:, None] + c["red"] * ((two - both) * 1.2)[:, None]
                + c["hot"] * (both * 1.0)[:, None])
    elif kind == 2:  # the china shop: big pieces flying out of one roof corner
        off, lane = v["far"][:, 7], v["at"].lane
        reach, gone = 0.66 * front, 0.66 * tail
        piece = (np.floor(off * 2.6 + 2 * lane - 1.2 * u) % 2 == 0) & (off < reach) & (off > gone)
        rgb += (c["china"] * 1.2 + c["hot"] * (0.55 if u < 1 else 0.15)) * piece[:, None]
    else:  # two tubas, fluted, blown at each other
        horns = []
        for i, (along, out, around) in enumerate(v["tubas"]):
            flutes = spin(around, (0.05 if i else -0.05) * np.floor(u * 2), 5, 0.36)
            horns.append(flutes * (out < 1.0 * along) * (along < front) * (along > tail))
        both = horns[0] * horns[1]
        rgb += (c["gold"] * (horns[0] * 1.2)[:, None] + c["red"] * ((horns[1] - both) * 1.2)[:, None]
                + c["hot"] * both[:, None])


def render(f, rgb):
    v, c, k, cube = f.state, f.colour, f.knob, f.cube
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["blown"].clear(), v["plates"].clear(), v["smashes"].clear()
        v["loose"] = v["hit"] = 9.0
    alive = min(1.0, 3 * f.energy)
    late = s.drops >= 2
    raging = s.storm > 0.5
    scene = (s.scene + max(0, s.drops - 1)) % 4 if raging else 0
    build = s.togo < 26 and not raging  # hold something back for what's coming
    dim = 1 - 0.55 * h.shine

    # --- the wheels: a cart that coasts when the beat goes and winds up before a drop
    wind = np.clip(1 - s.togo / 24, 0, 1) if s.togo < 90 else 0.0
    goal = (0.045 + 0.075 * s.drive + 0.07 * s.storm + 0.16 * wind) * k["wheels"]
    v["speed"] += (goal - v["speed"]) * (1 - np.exp(-beats / 5))
    way = 0 if f.freeze else -1 if f.reverse else 1
    v["turn"] += way * v["speed"] * beats * (0.55 + 0.9 * ear.thump)  # each kick shoves it on
    act = 3 if s.drops else min(3, s.opened // 32)
    spokes = (1 if scene == 3 else 3) if raging else 1 + (act >= 2)
    wide = (0.085 if scene == 3 else 0.045) if raging else 0.036
    for i, side in enumerate(v["side"]):
        if i and act == 0 or i != s.scene % 2 and s.drive < 0.5:
            continue
        if raging and (scene == 2 or scene == 1 and i != ear.beats // 8 % 2):
            continue  # the cart has the stage, or the plates do and one wheel keeps time
        turn = v["turn"] * (-1 if i and late and scene != 2 else 1) + i * 0.5 / spokes
        far = np.abs((v["angle"] - turn) * spokes % 1.0 - 0.5) / spokes
        spoke = np.clip((wide - far) * 90, 0, 1) * side
        rgb += c["red"] * (spoke * alive * dim * (0.6 + 0.6 * ear.thump * s.drive))[:, None]

    # --- clickety-clack along the rails
    v["clack"] *= np.exp(-beats / 0.22)
    if ear.beat and s.drive > 0.3:
        v["clack"][0], v["half"] = 1.0, 0.5
    elif v["half"] > 0:
        v["half"] -= beats
        if v["half"] <= 0:
            v["clack"][1] = 0.8
    for hit, bar in zip(v["clack"], v["sleeper"]):
        rgb += c["gold"] * (bar * hit * s.drive * 0.55 * dim)[:, None]

    # --- a breakdown: lanterns swinging from the roof of the cart
    float_ = np.clip(s.calm / 6, 0, 1) * (1 - s.storm) * alive
    v["sway"] += way * beats / 8
    if float_ > 0.01:
        for i in range(4):
            swing = 0.85 * np.sin(TAU * (v["sway"] + i * 0.13))
            across = g.x if i < 2 else g.z
            line = (g.y > 0.86) & ((g.z if i < 2 else g.x) * (1 if i % 2 else -1) > 0.86)
            rgb += c["red"] * (line * np.clip((0.17 - np.abs(across - swing)) * 40, 0, 1) * float_ * 1.1)[:, None]
        rgb += c["wine"] * ((g.y < -0.86) * float_ * 0.35)[:, None]

    # --- plates: over the top of a side and down onto a floor corner
    v["wait"] -= beats
    due = ear.snap and s.drive > 0.5 and (act >= 2 or raging) and v["wait"] <= 0
    if due or f.pad["plate"].pressed:
        v["wait"] = 1.8 if scene == 1 else 3.5
        v["thrown"] += 1
        q = v["thrown"] * 3 % 4
        for turn in ((0, 2) if scene == 1 else (0,)):
            v["plates"].append([0.0, RING[(q + turn) % 4], RING[(q + turn + 1) % 4]])
    for plate in v["plates"][:]:
        plate[0] += beats / 2
        go, a, b = plate
        if go >= 1:
            v["plates"].remove(plate)
            v["smashes"].append([0.0, b])
            continue
        here = cube.corner_xyz[a] * (1 - go) + cube.corner_xyz[b] * go
        here = here + np.array([0, 2.75 * 4 * go * (1 - go), 0])
        off = np.linalg.norm(v["pos"] - here.astype(np.float32), axis=1)
        rgb += c["china"] * (inside(off - 0.5) * 1.1)[:, None]
        rgb += c["hot"] * (skin(off - 0.5, 0.09) * 0.9)[:, None]
    for smash in v["smashes"][:]:
        smash[0] += beats
        if smash[0] > 2:
            v["smashes"].remove(smash)
            continue
        near, off, lane = v["near"][smash[1]]
        reach = 1.5 * (1 - np.exp(-smash[0] * 1.8))
        shard = (np.floor(off * 9 + 3 * lane) % 2 == 0) & (off < reach) & (off > reach - 0.75)
        fade = np.exp(-smash[0] / 1.0)
        rgb[near] += (c["china"] * 1.3 + c["hot"] * 0.6 * fade) * (shard * fade ** 0.7)[:, None]

    # --- the third eight bars: the cart itself, bucking on the rails
    if raging and scene == 2:
        buck = 0.32 * np.sin(TAU * v["sway"] * 2) + 0.10 * ear.thump
        p = turned(v["pos"], roll=buck)
        planks = inside(np.abs(np.abs(p[:, 1] + 0.35) - 0.42) - 0.09)
        rgb += c["red"] * (planks * dim * (0.6 + 0.6 * ear.thump))[:, None]
        for sign in ((1, -1) if late else (1,)):  # and a wheel come up through the planks
            at = (sign * 1.0 * np.sin(TAU * v["sway"] / 2), 0.0, sign * 0.5)
            q = turned(v["pos"], pitch=np.pi / 2, yaw=sign * TAU * v["sway"] / 4, at=at)
            hoop = inside(donut(q, 1.35, 0.17))
            rgb += (c["gold"] * (hoop * (1 - planks) * 0.7)[:, None] + c["hot"] * (hoop * planks * 1.1)[:, None]) * dim

    # --- the drop: a wheel off its axle rolls through
    if s.drop or f.pad["runaway"].pressed:
        v["loose"], v["hit"] = -1.75, 0.0
        v["kind"] = max(0, s.drops - 1) % 4
        v["blown"].clear(), v["plates"].clear(), v["smashes"].clear()
    if v["loose"] < 0:
        v["loose"] += beats
    elif v["loose"] < 8:
        was = v["loose"]
        v["loose"] += beats
        for mark, corners in ((2, (4,)), (4, (1, 5))):
            if was < mark <= v["loose"]:
                v["smashes"] += [[0.0, q] for q in corners]
        roll = v["loose"] / 4
        for sign in ((1, -1) if late else (1,)):
            place = sign * (2.1 * np.sin(np.pi * (roll - 0.5)))  # through, and back again
            p = turned(v["pos"], pitch=np.pi / 2, yaw=sign * 0.6 * np.sin(roll * 2), at=(place, 0.0, sign * 0.9))
            rim = inside(donut(p, 1.42, 0.30))
            cut = np.abs((np.arctan2(p[:, 2], p[:, 0]) / TAU - sign * roll) * 6 % 1 - 0.5) > 0.10
            tint = c["red"] if sign > 0 else c["gold"]
            rgb += (tint * 1.1 + c["hot"] * 0.35 * ear.thump) * (rim * cut)[:, None]

    np.clip(rgb, 0, 1.2, out=rgb)
    rgb *= s.light
    dark = s.togo < 2 and s.since > 19
    if dark or v["hit"] < 1.75:
        rgb[:] = 0
    if v["hit"] < 2:
        land(v, c, v["kind"], v["hit"], rgb)
        v["hit"] += beats

    # --- the band
    if h.note:
        v["step"] += 1
        n = v["step"]
        q = n if raging else n // 4
        low, nxt = RING[q % 4], RING[(q + 1) % 4]
        if s.drive < 0.5 or 0.35 < h.pitch < 0.62:
            a, b = low, low + 2
        else:
            a, b = (low, nxt) if h.pitch < 0.5 else (low + 2, nxt + 2)
        v["blown"] = v["blown"][-3:] + [[0.0, a, b, 0.25, 0.0]]
        if raging and (late or scene == 3):  # the other half of the band answers from across
            v["blown"].append([0.0, a ^ 7, b ^ 7, 0.25, 0.0])
    fresh = 2 if raging and (late or scene == 3) else 1
    loud = k["brass"] * alive * s.hero_light * (0.0 if dark or v["hit"] < 1 else 0.75 if build else 1.0)
    for i, horn in enumerate(v["blown"]):
        horn[4] += beats
        playing = h.on and i >= len(v["blown"]) - fresh
        horn[0] = 0.0 if playing else horn[0] + beats
        glow = np.exp(-horn[0] / 0.45)
        if glow < 0.03:
            continue
        horn[3] += ((0.35 + 0.75 * h.level if playing else 0.2) - horn[3]) * (1 - np.exp(-beats / 0.35))
        near, along, out = v["horns"][horn[1], horn[2]]
        bell = 0.24 + horn[3] * 1.6 * np.clip((along - 0.72) / 0.28, 0, 1) ** 2
        body = np.clip((bell - out) * 40, 0, 1)
        lip = body * np.clip((out - bell + 0.17) * 25, 0, 1) * (along > 0.86)
        slug = body * (np.abs(along - horn[4] / 0.4) < 0.10)  # the breath going down the pipe
        lip = np.maximum(lip * (1.0 if horn[4] > 0.35 else 0.4), slug)
        light = glow * loud
        rgb[near] = rgb[near] * (1 - 0.8 * body * min(1.0, light))[:, None] + c["gold"] * (body * light * (0.65 + 0.45 * (along > 0.72)))[:, None] + c["hot"] * (lip * light)[:, None]
    f.light("plate", c["china"], 0.3 + 0.7 * bool(v["plates"]))
    f.light("runaway", c["red"], 0.2 + 0.8 * s.storm)
