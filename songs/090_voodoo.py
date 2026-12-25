"""The cube is a voodoo doll. A bone-white pin slides down one edge into a corner, and the corner
furthest away, which nobody touched, jerks in blood red for as long as the bass growls. The pain gets
there straight through the doll: a thin sheet square to the body diagonal, so the frame shows a
triangle, then a hexagon, then a triangle upside down.

Intro: one violet thread sews itself round the frame in stitches, with a lone pin now and then.
Breakdown: the pins ease back out and tremble, and two crossed-stitch eyes open and look about.
First drop: a giant needle goes in at one corner and out at the other, and the far side splinters.
Then the scenes: single stabs, a pin and its mirrored edge, four pins at once, stitches and eyes.
Second drop: the curse comes back. Two giant needles cross, one far corner
splinters red and the other green, stabs come in pairs, and red turns to poison green.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Voodoo - Waeys Remix", "artist": "Noisia/Waeys", "bpm": 174.06, "seconds": 209}
SWATCHES = {"bone": "#ffe9c4", "blood": "#ff0a1e", "thread": "#7a18ff", "poison": "#58ff12"}

STABS = (0, 6, 3, 5, 1, 7, 2, 4)            # which corner is pricked next; its far corner is 7 minus it
SEAM = (0, 1, 3, 2, 6, 7, 5, 4)             # the way the thread goes: every corner once, then home
LOOKS = ((1, 5), (3, 7), (1, 3), (5, 7))    # pairs of corners that are the eyes


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    away = np.abs(xyz[:, None] - corner[None])
    size = float(np.ptp(corner[:, 0]))
    diag = np.zeros((4, 3), np.float32)
    for i in range(4):
        diag[i] = corner[i] / np.linalg.norm(corner[i])
    axial = xyz @ diag.T                                     # metres along each body diagonal
    off = np.sqrt(np.maximum(np.square(xyz).sum(1)[:, None] - axial**2, 0))
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    crossed = np.asarray(cube.diagonals)
    near = np.linalg.norm(xyz[:, None] - corner[None], axis=2).argmin(1)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube),
            "trek": away.sum(2) / size,                      # 0 at a corner, 3 at the far one, by the edges
            "limb": away.argmax(2),                          # which of a corner's three arms
            "axial": axial / float(axial.max()), "off": off,
            "thin": run % 2 == 0, "run": run, "fray": np.full(len(cube.runs), 0.6),
            "eye": [np.flatnonzero(crossed & (near == i)) for i in range(8)],
            "pins": [], "winces": [], "turn": 0, "jerk": np.zeros(3), "tick": 0.0, "rng": cube.rng,
            "hurt": np.zeros(8), "sewn": 0.0, "last": 9.0, "clock": 0.0, "blink": 0.0}


def far_way(i, scale=1):
    """The body diagonal through corner i: which of the four, and which end."""
    return (i, 1) if i < 4 else (7 - i, -1)


def pin(rgb, cube, s, c, home, neighbour, tip, long=0.62, power=1.0):
    """A rigid needle on one edge: thin shaft, fat round head. The short ones of the breakdown are thick."""
    idx, go = cube.route(neighbour, home)
    back = tip - go
    shaft = (back > 0) & (back < long) & (s["thin"][idx] | (long < 0.6))
    head = np.abs(back - long) < 0.055
    rgb[idx] += c["bone"] * (np.where(head, 1.0, 0.85 * shaft) * power)[:, None]


def twitch(s, i, reach):
    """The three arms of a corner as frayed nerves: every strip is solid, and stops at its own ragged length."""
    d = s["trek"][:, i]
    limb = s["limb"][:, i]
    ragged = (s["fray"][s["run"]] + 0.6 * s["jerk"][limb]).clip(0.12, 1.3)
    return d < reach * ragged


def render(f, rgb):
    s, c, cube, dt = f.state, f.colour, f.cube, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, dt / sc.span
    if f.discontinuity:
        s["pins"].clear(), s["winces"].clear()
        s["hurt"][:] = 0
        s["last"] = 9.0
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    s["last"] += beats
    storm, calm = sc.storm, sc.calm > 6
    cursed = sc.drops >= 2
    pain = c["poison"] if cursed else c["blood"]
    scene = sc.scene % 4 if storm > 0.4 else -1
    if cursed and scene >= 0:
        scene = (0, 1, 3, 2)[scene]

    # The spasm snaps to a new pose a few times a beat, and never glides there
    s["tick"] += beats * (4 if storm > 0.4 else 2)
    if s["tick"] >= 1:
        s["tick"] %= 1
        s["jerk"] = s["rng"].uniform(-0.55, 0.55, 3)
        s["fray"] = s["rng"].uniform(0.25, 1.15, len(s["fray"]))
    s["hurt"] *= np.exp(-beats / 0.8)

    # --- a pin goes in ----------------------------------------------------------------
    due = h.note and s["last"] > (0.7 if storm > 0.4 else 1.8)
    due = due or (ear.kick or ear.snap) and s["last"] > (0.9 if storm > 0.4 else 3.6)
    if due and not calm and alive > 0.2 or sc.drop:
        home = STABS[s["turn"] % 8]
        s["turn"] += 1
        s["last"] = 0.0
        axis = (1, 2, 4)[s["turn"] % 3]
        if scene == 2:                                       # four at once, all the same way
            homes = [i for i in range(8) if (i & axis) == (home & axis)]
        elif cursed and storm > 0.4:
            homes = [home, home ^ 3]
        else:
            homes = [home]
        s["pins"] = s["pins"][-3:] + [[0.0, i, i ^ axis] for i in homes]
        s["pins"] = s["pins"][-6:]
        for i in homes:
            s["hurt"][7 - i] = 1.0
        s["winces"] = s["winces"][-1:] + [[0.0, home]]

    # --- the thread, sewing its way round ------------------------------------------------
    sewing = (1 - storm) * (not calm) + 0.8 * (scene == 3)
    s["sewn"] += beats * (0.5 if scene == 3 else 0.125) * alive
    if sewing > 0.05:
        for back in range(3):
            leg = int(s["sewn"]) - back
            if leg < 0:
                continue
            idx, go = cube.route(SEAM[leg % 8], SEAM[(leg + 1) % 8])
            done = go < (s["sewn"] % 1 if back == 0 else 1)
            stitch = done & (go * 7 % 1 < 0.55) & (go > 0.02)
            rgb[idx] += c["thread"] * (stitch * sewing * alive * (0.75, 0.4, 0.16)[back])[:, None]
            if back == 0:
                rgb[idx] += c["bone"] * ((np.abs(go - s["sewn"] % 1) < 0.03) * sewing * alive)[:, None]

    # --- pain crossing the doll: triangle, hexagon, triangle ------------------------------
    for w in s["winces"]:
        w[0] += beats / (0.9 if storm > 0.4 else 1.8)
        way, end = far_way(w[1])
        if w[0] < 1:
            sheet = np.abs(s["axial"][:, way] * end - (1 - 2 * w[0])) < 0.045
            rgb += pain * (sheet * (0.25 + 0.75 * storm) * alive)[:, None]

    # --- eyes: crossed stitches that open, look, and blink ---------------------------------
    s["blink"] = max(0.0, s["blink"] - beats * 1.5)
    if ear.snap and scene == 3:
        s["blink"] = 1.0
    watching = min(1.0, (sc.calm - 6) / 6) if calm else 1.0 if scene == 3 else 0.0
    if watching > 0:
        pair = LOOKS[int(s["clock"] / 8) % 4]
        shut = max(s["blink"], np.clip(1 - 2.5 * abs(s["clock"] / 8 % 1 - (s["clock"] / 8 % 1 > 0.5)) * 4, 0, 1))
        for i in pair:
            idx = s["eye"][i]
            height = np.abs(cube.xyz[idx, 1] - cube.corner_xyz[i][1])
            lid = height < (1 - shut) + 0.02
            glow = 0.45 + 0.55 * max(h.level, ear.voice)
            rgb[idx] += (c["poison"] if calm or cursed else c["blood"]) * (lid * glow * watching * alive)[:, None]
    if calm:                                                 # the pins ease out again, shaking harder and harder
        fear = min(1.0, sc.calm / 60)
        # A held breath: the slice through the doll drifts from end to end and back
        breath = np.sin(s["clock"] * 2 * np.pi / 32)
        way = int(s["clock"] / 32 + 0.25) % 4
        slice_ = np.abs(s["axial"][:, way] - 0.8 * breath) < 0.04 + 0.04 * h.level
        rgb += c["thread"] * (slice_ * 0.65 * watching * alive)[:, None]
        for k in range(2 + int(2.9 * fear)):
            home = (0, 6, 3, 5)[k]
            out = min(1.0, max(0.0, sc.calm - 6 - 7 * k) / 16)
            shake = 0.035 * fear * np.sin(s["clock"] * (9 + 2 * k))
            pin(rgb, cube, s, c, home, home ^ (1, 2, 4, 1)[k], 1 - 0.36 * out + shake, 0.5, 0.65 * alive * watching)

    rgb *= sc.light

    # --- the drop: a needle as big as the doll ---------------------------------------------
    if sc.since < 7:
        ways = ((0, 1), (3, 1)) if cursed else ((0, 1),)
        for way, end in ways:
            tip = -0.75 + 0.85 * sc.since
            behind = (tip + s["axial"][:, way] * end) * 2.25  # metres back from the tip
            fat = np.clip(0.7 * behind, 0, 1.25)
            wall = (behind > 0) & (behind < 3.0) & (np.abs(s["off"][:, way] - fat) < 0.2)
            rgb += c["bone"] * wall[:, None]
            out = 7 if way == 0 else 4
            d = s["trek"][:, out]                           # the far side splinters, running outwards
            front = 0.55 + 0.45 * sc.since
            shard = (d < front) & (d > front - (0.7 if cursed else 1.1)) & ((d * 3 - 1.35 * sc.since + s["fray"][s["run"]] * 0.5) % 1 < 0.6)
            rgb += (c["blood"] if way == 0 else c["poison"]) * (shard * max(0.0, 1 - sc.since / 7))[:, None]

    # --- the hero: the untouched corner jerks, then the pin on top -----------------------------
    push = sc.hero_light * alive
    growl = 0.5 + 0.5 * h.level
    dim = 0.35 if sc.since < 3 else 1.0
    for i in np.flatnonzero(s["hurt"] > 0.06):
        hurt = s["hurt"][i]
        lit = twitch(s, i, (0.45 + storm * (0.35 + 0.7 * h.level)) * (0.4 + 0.6 * hurt))
        rgb += pain * (lit * min(1.0, 1.6 * hurt) * growl * push * dim)[:, None]
    for p in s["pins"]:
        p[0] += beats
        if p[0] > 2.2:
            continue
        tip = min(1.0, 0.45 + 1.6 * p[0])                    # already moving when it's heard, in by a third of a beat
        power = min(1.0, 2.2 - p[0]) * push * dim
        pin(rgb, cube, s, c, p[1], p[2], tip, power=power)
        if scene == 1:                                       # its mirror image across the doll is torn up instead
            idx, go = cube.route(7 - p[2], 7 - p[1])
            torn = np.abs(go - 0.5 - 0.3 * s["jerk"][p[1] % 3]) < 0.5 * s["fray"][s["run"][idx]] * (0.4 + 0.6 * h.level)
            rgb[idx] += pain * (torn * growl * power)[:, None]
    s["pins"] = [p for p in s["pins"] if p[0] <= 2.2]
