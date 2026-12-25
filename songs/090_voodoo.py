"""The cube is a voodoo doll. A bone-white pin slides down one edge into a corner, and the corner
furthest away, which nobody touched, jerks in blood red for as long as the bass growls. The pain gets
there straight through the doll: a thin sheet square to the body diagonal, so the frame shows a
triangle, then a hexagon, then a triangle upside down.

Intro: one violet thread sews itself round the frame in stitches, with a lone pin now and then.
Build: the pins ease back out and tremble, and two crossed-stitch eyes open and look about.
First drop: out of the dark a bone claw shuts on one corner and a blood claw on the far one, and the
middle of the doll is black. On each beat both are hammered inwards: they meet as a violet hexagon,
pass through each other and leave by the other end.
Then a nail as long as a post is hammered down one corner of the cube, a blow a beat, and the post
across from it fills with blood from the floor by as much. After that the scenes: single stabs, a pin and its mirrored edge, four pins and one screaming corner, stitches
and eyes, a pincushion that fills up and is emptied at once, two sheets that turn bone where they cross.
Breakdown: only the eyes, and two leaning loops of thread that swing and close up on each other.
Second drop: the curse comes back. Two needles go in, meet, and are torn out again the way they came;
stabs come in pairs, and one far corner is poison green while the other bleeds. And the poison takes
hold: every bar it eats further into the doll from one corner, solid green with a clean edge, until
half of it has gone and it breaks out somewhere else.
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
            "hurt": np.zeros(8), "tint": np.zeros(8, bool), "xyz": xyz, "sewn": 0.0, "last": 9.0, "clock": 0.0, "blink": 0.0}


def far_way(i, scale=1):
    """The body diagonal through corner i: which of the four, and which end."""
    return (i, 1) if i < 4 else (7 - i, -1)


def pin(rgb, cube, s, c, home, neighbour, tip, long=0.62, power=1.0):
    """A rigid needle on one edge: thin shaft, fat round head. The short ones of the breakdown are thick."""
    idx, go = cube.route(neighbour, home)
    back = tip - go
    shaft = (back > 0) & (back < long) & (s["thin"][idx] | (long < 0.6))
    head = np.abs(back - long) < 0.055
    rgb[idx] *= 1 - (head | shaft)[:, None] * min(1.0, power)     # bone covers what it goes through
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
    scene = sc.scene % 6 if storm > 0.4 else -1
    if cursed and scene >= 0:
        scene = (0, 4, 5, 2, 1, 3)[scene]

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
        if scene == 4:                                       # they stay in, until the doll is full of them
            s["pins"] = s["pins"] if len(s["pins"]) < 5 + cursed else []
        else:
            s["pins"] = s["pins"][-1:] if scene == 5 else s["pins"][-2:]
        s["pins"] = s["pins"] + [[0.0, i, i ^ axis] for i in homes]
        for i in homes[:1 if scene == 2 and not cursed else 2]:
            s["hurt"][7 - i] = 1.0
            s["tint"][7 - i] = cursed and i != homes[0]      # the second of a pair still bleeds red
        if scene != 5:
            s["winces"] = s["winces"][-1:] + [[0.0, home]]
        elif len(s["winces"]) < 2:
            s["winces"].append([0.0, home])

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
    sheets = []
    for w in s["winces"]:
        w[0] += beats / (3.5 if scene == 5 else 0.9 if storm > 0.4 else 1.8)
        way, end = far_way(w[1])
        if w[0] < 1:
            sheets.append(np.abs(s["axial"][:, way] * end - (1 - 2 * w[0])) < (0.1 if scene == 5 else 0.08 if scene == 0 else 0.045))
    s["winces"] = [w for w in s["winces"] if w[0] < 1]
    if sc.since > 5:
        for k, sheet in enumerate(sheets):
            rgb += (c["thread"] if scene == 5 and k else pain) * (sheet * (0.25 + 0.75 * storm) * alive)[:, None]
        if scene == 5 and len(sheets) > 1:                   # where the two cut each other it's bone
            rgb[sheets[0] & sheets[1]] = c["bone"] * alive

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
        if sc.drops:                                         # two loops of thread, closing up before the drop
            gap = 0.12 + 0.75 * min(1.0, sc.togo / 40)
            turn = s["clock"] * 2 * np.pi / 64
            loops = []
            for side in (-1, 1):
                a = turn + side * gap
                n = np.array([0.8 * np.cos(a), 0.6, 0.8 * np.sin(a)], np.float32)
                loops.append(np.abs(s["xyz"] @ n - 0.25 * breath) < 0.07 + 0.05 * h.level)
            rgb += c["thread"] * ((loops[0] | loops[1]) * watching * alive)[:, None]
            rgb[loops[0] & loops[1]] = c["bone"] * watching * alive
        else:
            rgb += c["thread"] * (slice_ * 0.65 * watching * alive)[:, None]
        for k in range(0 if sc.drops else 2 + int(1.9 * fear)):
            home = (0, 6, 3, 5)[k]
            out = min(1.0, max(0.0, sc.calm - 6 - 7 * k) / 16)
            shake = 0.035 * fear * np.sin(s["clock"] * (9 + 2 * k))
            pin(rgb, cube, s, c, home, home ^ (1, 2, 4, 1)[k], 1 - 0.36 * out + shake, 0.5, 0.65 * alive * watching)

    rgb *= sc.light

    # --- the drop: a needle as big as the doll, hammered in a blow at a time ------------------
    if sc.since < 5:
        blow = max(0.0, sc.since - 1)
        blow = int(blow) + min(1.0, 4 * (blow % 1)) if sc.since > 1 else 0.0
        if cursed:
            blow = 2 - abs(blow - 2)                         # in, through, and torn back out
        thick = (0.78 if cursed else 1.0) - (0.46 if cursed else 0.5) * min(1.0, blow)
        head = (0.8 if cursed else 1.0) + (0.95 if cursed else 0.75) * blow - (0.2 * max(0.0, blow - 1) if cursed else 0)
        ragged = 0.3 * (1.15 - s["fray"][s["run"]])          # bone is cut clean, flesh is torn
        bone, flesh = np.zeros(cube.n, bool), []
        for home in (0, 3) if cursed else (0,):
            d = s["trek"][:, home]
            bone |= (d < head) & (d >= head - thick)
            d = s["trek"][:, 7 - home]
            flesh.append((d < head - ragged) & (d >= head - thick))
        torn = flesh[0] | flesh[-1]
        rgb *= 0.0
        rgb[flesh[0]] = c["blood"]
        if cursed:
            rgb[flesh[1] & ~flesh[0]] = c["poison"]
        rgb[bone] = c["bone"]
        rgb[bone & torn] = c["thread"]                       # they go through each other in violet

    # --- what stays in the doll between the stabs: a nail and the blood it draws, later the poison ---
    if sc.drops and scene >= 0 and sc.since >= 4 + cursed:
        bar, beat = int(sc.since / 4), sc.since % 4
        hold = min(1.0, 2 * storm) * alive * sc.hero_light
        if cursed:
            step = bar % 4 + min(1.0, 4 * beat) - 1          # a jump at the top of the bar, then it holds
            front = 0.95 + 0.25 * max(0.0, step)
            rgb[s["trek"][:, 7 - STABS[bar // 4 % 8]] < front] = c["poison"] * 0.8 * hold
        elif scene == 0:
            deep = 0.4 + 0.2 * (int(beat) + min(1.0, 4 * (beat % 1)))
            top = (2, 3)[bar % 2]                            # corners 2, 3, 6, 7 are the upper ones
            idx, go = cube.route(top, top ^ 2)
            rgb[idx[go < deep]] = c["bone"] * hold
            idx, go = cube.route(top ^ 7, top ^ 5)
            rgb[idx[go < deep]] = c["blood"] * hold

    # --- the hero: the untouched corner jerks, then the pin on top -----------------------------
    push = sc.hero_light * alive
    growl = 0.5 + 0.5 * h.level
    dim = 0.0 if sc.since < 4 + cursed else 1.0              # nothing else until the needle is through
    for i in np.flatnonzero(s["hurt"] > (0.2 if storm > 0.4 else 0.06)) if dim else ():
        hurt = s["hurt"][i]
        lit = twitch(s, i, (0.45 + storm * (0.2 + 0.7 * h.level)) * (0.4 + 0.6 * hurt))
        lit &= s["trek"][:, i] < (0.5 if scene in (3, 4, 5) else 0.97)       # its own three arms and no more
        rgb[lit] = 0                                         # red and green never mix
        rgb += (c["blood"] if s["tint"][i] else pain) * (lit * min(1.0, 2.4 * hurt) * growl * push)[:, None]
    for p in s["pins"]:
        p[0] += beats
        stay = 9.0 if scene == 4 else 2.2
        if p[0] > stay or not dim:
            continue
        tip = min(1.0, 0.45 + 1.6 * p[0])                    # already moving when it's heard, in by a third of a beat
        power = min(1.0, stay - p[0]) * push
        pin(rgb, cube, s, c, p[1], p[2], tip, 0.32 if scene == 4 else 0.62, power)
        if scene == 1:                                       # its mirror image across the doll is torn up instead
            idx, go = cube.route(7 - p[2], 7 - p[1])
            torn = np.abs(go - 0.5 - 0.3 * s["jerk"][p[1] % 3]) < 0.5 * s["fray"][s["run"][idx]] * (0.4 + 0.6 * h.level)
            rgb[idx] += pain * (torn * growl * power)[:, None]
    s["pins"] = [p for p in s["pins"] if p[0] <= (9.0 if scene == 4 else 2.2)]
