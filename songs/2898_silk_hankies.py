"""Silk hankies out of a sleeve, and no end to them. A white cuff sits round the top front corner, and two white
fingertips tug out a string of squares, peach, sky, mint and cherry: each one fills a whole post or a whole edge
in one flat colour, with a hard white knot between it and the next. In the intro there is one, then one more. The
drop rips the string round all twelve edges in a bar, a new colour landing on every beat, the front first. Then it
jumps on an edge with every kick, a silk sheet as big as the cube is shaken out and tumbles in four solid blocks,
and hankies are snapped open edge by edge. Each snare shoots white cuffs out of the four front corners. A breakdown
is one hankie falling like a leaf. Every sung syllable is a tug: a white crease runs back along the silk.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Piri & Tommy - On & On (Extended Mix)", "artist": "", "bpm": 174.0, "seconds": 213}
SWATCHES = {"peach": "#ff6420", "sky": "#1884ff", "mint": "#0cf070", "cherry": "#ff0836", "glove": "#fff4e6"}
KNOBS = {"silk": Knob(1.0, 0.2, 1.2), "tug": Knob(1.0, 0.4, 2.0)}
PADS = {"tug": Pad("fire", "glove"), "sheet": Pad("hold", "sky")}
# Every edge once, from corner to corner: down the front post, along the floor, up, back over the top, then the rest
STRING = ((7, 5), (5, 1), (1, 3), (3, 7), (7, 6), (6, 4), (4, 5), (3, 2), (2, 0), (0, 1), (0, 4), (6, 2))
LANDS = (0, 1, 0, 1, 2, 3, 1, 2, 3, 3, 2, 2)  # which beat of the drop each one lands on: both front posts, then both front rails
SCENES = ((0, 1, 2, 1), (1, 0, 3, 1), (1, 3, 0, 1))  # string, sheet, snapped edges, two strings
SNAPS = (3, 1, 0, 5, 2, 3, 8, 1, 2, 4, 0, 7)
TAU = 2 * np.pi


def setup(cube):
    at, xyz = Place(cube), np.asarray(cube.xyz, np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    # The edge each light belongs to, and how far along it that light is
    off, along = np.zeros((12, cube.n), np.float32), np.zeros((12, cube.n), np.float32)
    for k, (a, b) in enumerate(STRING):
        way = (corner[b] - corner[a]) / 2.6
        t = np.clip((xyz - corner[a]) @ way, 0, 2.6)
        along[k], off[k] = t / 2.6, np.linalg.norm(xyz - corner[a] - t[:, None] * way, axis=1)
    off[0] -= 0.02  # corners go to the front edges
    off[1:4] -= 0.01
    which = off.argmin(axis=0)
    u = along[which, np.arange(cube.n)]
    cuff = np.linalg.norm(xyz - corner[7], axis=1)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "which": which, "u": u,
            "knot": np.minimum(u, 1 - u) < 0.055, "cuff": np.flatnonzero((cuff > 0.36) & (cuff < 0.54)),
            "corners": at.gaps[:, [1, 3, 5, 7]].min(axis=1).astype(np.float32), "shot": 9.0,
            "lands": np.array(LANDS)[which], "out": 0.0, "goal": 0.9, "tugs": [], "snaps": [], "last": 0,
            "turn": 0.0, "shake": 0.0, "leaf": 0.0, "wave": 0.0, "beats": 0, "colour": 0}


def _string(rgb, st, head, long, loop, silk, light, white, shift=0):
    """A run of hankies, each as long as an edge, its head this many edges along. Short loops stay at the front."""
    q = (head - st["which"] - st["u"]) % loop
    i = np.flatnonzero((q < long) & (st["which"] < loop) if loop < 6 else q < long)
    q = q[i]
    cell = np.floor(q)
    w = q - cell
    number = (cell.astype(int) + 2 * (st["which"][i] >= 6) + shift) % 4
    crease = np.zeros(len(i), bool)
    for age in st["tugs"]:
        crease |= np.abs(q - 1.6 * age) < 0.08
    knot = np.minimum(w, 1 - w) < 0.05
    rgb[i] = np.where((crease | knot)[:, None], white * min(1.0, light), silk[number] * light)


def _sheet(cube, rgb, silk, white, yaw, pitch, at, wave, light, half, one=None):
    """Silk in the air, lit where the frame cuts it. Four blocks with a white seam, or one."""
    p = turned(cube.xyz, yaw, pitch, 0.35, at)
    p[:, 1] += 0.13 * np.sin(2.6 * p[:, 0] + wave)
    d = slab(p, half)
    i = np.flatnonzero(d < 0.0)
    p, d = p[i], d[i]
    if one is None:
        which = (p[:, 0] > 0) * 1 + (p[:, 2] > 0) * 2
        seam = np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2]))
        tone = silk[which] * light
        tone[seam < 0.17] = 0  # a hard gap, and the knots in the middle of it
        tone[seam < 0.055] = white * min(1.0, light)
        rgb[i] = tone
    else:
        rgb[i] = np.where((d > -0.05)[:, None], white * 0.6, silk[one % 4]) * light


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, cube = s.ear, min(f.dt / s.span, 0.5), f.cube
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(out=0.0, goal=0.9, tugs=[], snaps=[], beats=0, shot=9.0)
    alive = min(1.0, 3 * f.energy)
    silk = np.stack((c["peach"], c["sky"], c["mint"], c["cherry"])) * k["silk"]
    white, held = c["glove"], f.pad["sheet"].held
    note = h.note or f.pad["tug"].pressed
    # Full power is full power, whether or not it's the marked chorus
    raging = s.drops > 0 and (s.storm > 0.5 or s.drive > 0.6)
    playing = alive > 0.2 and (s.drive > 0.4 or not s.drops)

    # --- the pulling: a whole hankie at a time, and still in between ---
    st["tugs"] = [a + beats for a in st["tugs"] if a < 2.5][-3:]
    if note:
        st["tugs"].append(0.0)
    st["shake"] = 1.0 if ear.beat and playing else st["shake"] * np.exp(-beats / 0.4)
    if ear.beat and playing:
        st["beats"] += 1
        every = 1 if raging else 4 if st["beats"] < 34 else 2
        if st["beats"] % every == 0:
            st["goal"] += 1.0
    st["out"] += way * (st["goal"] - st["out"]) * (1 - np.exp(-beats * k["tug"] / (0.16 if raging else 0.35)))
    st["wave"] += way * beats * (1.2 if raging else 0.35)
    st["shot"] = 0.0 if ear.snap else st["shot"] + beats
    head = st["out"]
    order = SCENES[(max(1, s.drops) - 1) % 3]
    scene = 1 if held else order[s.scene % 4] if raging else 0
    ripping = raging and s.since < 6 and not held
    rest = float(np.clip((s.calm - 2) / 4, 0, 1)) * alive * (s.drops > 0) * (not raging)
    glow = (0.72 + 0.20 * st["shake"] + 0.10 * h.shine if raging else 0.50) * alive * (1 - rest)

    # --- the silk ---
    if ripping:  # the drop: round the whole frame, one more colour on each beat, then off again the same way
        shown = np.minimum(np.clip((s.since - st["lands"]) * 5, 0, 1), np.clip((6 - s.since - 0.5 * st["lands"]) * 3, 0, 1))
        i = np.flatnonzero(st["u"] < shown * 1.001 - 1e-6)
        now = (st["lands"][i] > s.since - 1)[:, None]
        rgb[i] = silk[(st["which"][i] + s.drops - 1) % 4] * np.where(now, 1.0, 0.72).astype(np.float32) * alive
        rgb[i[st["knot"][i]]] = white * (0.9 * alive)
    elif scene in (0, 3):
        if raging:  # the front four edges nearly always have some of it
            _string(rgb, st, head, 2.0, 6, silk, glow, white, st["beats"] // 8)
            if scene == 3:  # and one coming the other way
                _string(rgb, st, -head, 1.0, 6, silk, glow, white, st["beats"] // 8 + 2)
        else:
            _string(rgb, st, head, min(head, 1 + st["beats"] // 24, 2), 4, silk, glow, white)
    elif scene == 1:
        st["turn"] += way * beats * (0.06 + 0.34 * st["shake"])
        _sheet(cube, rgb, silk, white, 0.4 * st["turn"], 1.1 + 0.8 * st["turn"], (0, 0, 0.25), 2 * st["wave"],
               min(1.15, glow * 1.3), 0.56 + 0.10 * ear.thump)
    else:
        if ear.beat or note:  # another one, snapped open on an edge by itself
            st["last"] = (st["last"] + 1) % 12
            st["colour"] += 1
            st["snaps"] = [x for x in st["snaps"] if x[1] != SNAPS[st["last"]]][-3:] + [[0.0, SNAPS[st["last"]], st["colour"]]]
        for one in st["snaps"]:
            one[0] += beats
            i = np.flatnonzero(st["which"] == one[1])
            arm = np.abs(st["u"][i] - 0.5) * 2
            half = min(1.0, one[0] * 5)
            i, arm = i[arm < half], arm[arm < half]
            rgb[i] = np.where((arm > half - 0.09)[:, None], white, silk[one[2] % 4]) * (glow * 1.1 * max(0.0, 1 - 0.09 * one[0]))

    # --- a breakdown: one of them, falling like a leaf ---
    if rest > 0.01:
        st["leaf"] += way * beats / 16
        n, down = divmod(st["leaf"], 1.0)
        sway = np.sin(TAU * 2 * down)
        _sheet(cube, rgb, silk, white, 0.8 * n + 0.5 * sway, 0.42 * sway, (0.3 * sway, 1.5 - 3.0 * down, 0),
               2 * st["wave"], (0.5 + 0.4 * h.level) * rest, 0.26, int(n) % 4)

    # --- the sleeves ---
    if not raging:
        rgb[st["cuff"]] = white * (0.55 * alive * (0.6 + 0.4 * st["shake"]))
    elif st["shot"] < 1.2 and not ripping:
        rgb[np.abs(st["corners"] - 0.14 - 0.33 * st["shot"]) < 0.05] = white * (alive * min(1.0, 1.3 - st["shot"]))
    rgb *= s.light

    # --- the hero: two fingertips, tugging ---
    if scene in (0, 3) and not ripping:
        loop = 6 if raging else 4
        pinch = 1 - min(1.0, st["tugs"][-1] * 1.5) if st["tugs"] else 0.0
        ahead = (st["which"] + st["u"] - head + loop / 2) % loop - loop / 2
        on = np.abs(np.abs(ahead) - 0.07 - 0.09 * (1 - pinch)) < 0.045
        rgb[on & (st["which"] < loop)] = white * ((0.65 + 0.35 * h.shine) * alive * s.hero_light)
    f.light("tug", white, 0.3 + 0.7 * h.shine)
    np.clip(rgb, 0, 1, out=rgb)
