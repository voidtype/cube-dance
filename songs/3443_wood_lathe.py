"""A square beam of honey-yellow timber spins in the frame, its corners sweeping round the ends once
a beat. Every robot syllable pushes a cold steel gouge into it: a hard white slice, a hot edge, a
notch that stays cut, and a long curly shaving that winds up a post. When there's hardly any wood
left a new beam is fed in from one end. On the drop the blade bites too far, the cut howls red and
the beam bursts in two, and the halves go on spinning, away through opposite faces. For the second
drop the lathe stands on end: the posts are the timber and it breaks to the roof and the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Benny Benassi, David Guetta - Satisfaction (Extended Mix)", "artist": "", "bpm": 126.0, "seconds": 293}
SWATCHES = {"honey": "#ffab2e", "pale": "#ffe08a", "steel": "#cfe9ff", "howl": "#ff1a06", "ember": "#ff5a10"}
CELLS = 54  # slices along the beam


def lathe(cube, axis):
    """Everything about the frame as seen by a beam that lies along one axis."""
    a, b = [k for k in range(3) if k != axis]
    along, p, q = cube.xyz[:, axis], cube.xyz[:, a], cube.xyz[:, b]
    beam = np.flatnonzero((np.abs(p) > 0.95) & (np.abs(q) > 0.95) & (np.abs(along) < 0.96))
    ends = np.flatnonzero(np.abs(along) > 0.95)
    radius = np.hypot(p, q)[beam]
    layer = np.argsort(np.argsort(radius)) / len(beam)  # 0 for the innermost strips, 1 the outermost
    # shavings wind along the edges that stand across the beam
    across = 1 if axis != 1 else 2
    other = [k for k in range(3) if k not in (axis, across)][0]
    curls = []
    for one in (1, -1):
        for two in (1, -1):
            idx = np.flatnonzero((cube.xyz[:, axis] * one > 0.95) & (cube.xyz[:, other] * two > 0.95))
            turn = np.arctan2(cube.xyz[idx, axis] - 1.17 * one, cube.xyz[idx, other] - 1.17 * two) / TAU
            curls.append((idx, cube.xyz[idx, across], turn))
    return {"beam": beam, "z": along[beam], "layer": layer, "turn": (np.arctan2(q, p) / TAU)[beam],
            "cell": np.clip(((along[beam] / 2.7 + 0.5) * CELLS).astype(int), 0, CELLS - 1),
            "ends": ends, "p": p[ends], "q": q[ends], "side": along[ends] > 0, "curls": curls}


def setup(cube):
    return {"voice": Hero("voice", 260, 1500), "bass": Hero("bass", 45, 240), "score": Score(), "at": Place(cube),
            "lathes": (lathe(cube, 2), lathe(cube, 1)), "cut": np.zeros(CELLS), "hot": np.zeros(CELLS),
            "angle": 0.0, "whine": 0.0, "feed": 9.0, "tool": 0.3, "stab": 9.0, "step": 0, "shavings": [],
            "up": 0, "burst": 99.0, "scene": 0, "gap": 0.0, "bite": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    v = s["voice"]
    m = s["score"].follow(f, v)
    ear, span, storm = m.ear, m.span, m.storm
    s["bass"].hear(f.audio, ear, dt, span)
    beats = dt / span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["cut"][:] = s["hot"][:] = 0
        s["shavings"].clear()
        s.update(feed=9.0, burst=99.0, gap=0.0, up=0)
    if m.drop:
        s["up"] = (m.drops - 1) % 2
        s["cut"][:] = 0
        s["burst"], s["feed"] = 0.0, 9.0
        s["shavings"].clear()
    elif m.scene != s["scene"] and storm > 0.6 and m.since > 8:
        s["burst"] = 0.0  # another beam, another break
        s["cut"][:] = 0
    s["scene"] = m.scene
    if s["up"] and m.calm > 12:
        s["up"] = 0
    way = s["lathes"][s["up"]]
    before = s["burst"]
    s["burst"] += beats
    broken = storm > 0.5 and s["burst"] < 90

    # --- turning: a quarter turn a beat, square with the frame as the beat lands -----------------------
    pace = 0.35 + 0.65 * m.drive
    s["angle"] += beats * pace * np.pi / 2
    if m.drive > 0.5 and f.audio.bpm:
        off = (f.audio.beat * np.pi / 2 - s["angle"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        s["angle"] += off * (1 - np.exp(-beats / 0.5))
    s["whine"] += beats * (0.8 + 1.7 * m.drive)
    s["feed"] += beats

    # --- the gouge ----------------------------------------------------------------------------------------
    s["stab"] += beats
    cut, hot = s["cut"], s["hot"]
    hot *= np.exp(-beats / 0.8)
    if v.note:
        s["step"] += 1
        s["tool"] = ((s["step"] * 0.382) % 1.0 - 0.5) * 1.55
        s["stab"] = 0.0
        if not broken:
            middle = (s["tool"] / 2.7 + 0.5) * CELLS
            near = np.abs(np.arange(CELLS) + 0.5 - middle) < 2.6
            cut[near] = np.minimum(1.0, cut[near] + 0.55)
            hot[near] = 1.0
        s["shavings"] = s["shavings"][-3:] + [[0.0, s["step"] % 4]]
    if cut[6:-6].mean() > 0.52 and not broken:  # all but gone: feed a new beam in
        cut[:] = 0
        hot[:] = 0
        s["feed"] = 0.0

    # --- where there's wood ---------------------------------------------------------------------------------
    z, cell = way["z"], way["cell"]
    wood = way["layer"] < 1.02 - 0.95 * cut[cell]
    raw = np.zeros(len(z))
    spin = 1.0
    if broken:
        t = s["burst"]
        bite = np.clip(t, 0, 1)
        if t < 1.0:
            gap = 0.02
            raw = np.clip(1.25 - np.abs(z) / (0.10 + 0.75 * bite), 0, 1)
        else:
            # The halves shoot apart, and each bass note kicks what's left wider
            ride = (t - 1.0) % 16
            away = 0.18 + 1.0 * np.clip(ride / 14, 0, 1) ** 1.2
            gap = away + 0.24 * s["bass"].level
            raw = np.clip(1 - (np.abs(z) - gap) / 0.13, 0, 1)
            if m.scene % 2:  # the next eight bars they're turned spindles: beads that run outward
                wood = wood & ((np.abs(z) * 2.6 - 0.5 * s["whine"]) % 1.0 < 0.56)
        s["gap"] = gap
        wood = wood & (np.abs(z) > gap)
        spin = np.where(z > 0, 1.0, -1.0)
    feed = -1.0 + 0.55 * s["feed"]
    wood = wood & (z < feed)

    # --- the timber: long grain winding round as it spins ------------------------------------------------------
    grain = (way["turn"] * 2 + 0.33 * z - spin * s["whine"] * 0.5) % 1.0
    glow = np.where(grain < 0.42, 0.72, 0.13) * (0.55 + 0.45 * storm) * (1 - 0.35 * v.shine * (1 - storm))
    beam = c["honey"] * (wood * glow * alive)[:, None]
    beam += c["howl"] * (wood * raw * (0.9 + 0.3 * ear.thump) * alive)[:, None]
    # freshly cut wood glows at its edges and cools
    beam += c["ember"] * (0.75 * hot[cell] * wood * alive)[:, None]
    fresh = np.abs(z - feed) < 0.07
    beam += c["pale"] * (0.9 * fresh * alive)[:, None]
    rgb[way["beam"]] += beam

    # --- the square ends, corners sweeping round the frame --------------------------------------------------------
    turn = np.where(way["side"], s["angle"], -s["angle"] if broken else s["angle"])
    cs, sn = np.cos(turn), np.sin(turn)
    p, q = way["p"] * cs + way["q"] * sn, way["q"] * cs - way["p"] * sn
    square = np.maximum(np.abs(p), np.abs(q))
    size = 1.20
    if broken and s["burst"] > 1:
        size = 1.20 + 0.10 * s["bass"].level
    line = np.abs(square - size) < 0.055
    corner = line & (np.minimum(np.abs(p), np.abs(q)) > 0.62)
    there = np.where(way["side"], 1.0 if s["feed"] > 4 else 0.0, 1.0)
    rgb[way["ends"]] += c["honey"] * ((0.34 * line + 0.65 * corner) * there * (0.45 + 0.55 * m.drive) * alive)[:, None]

    # --- shavings --------------------------------------------------------------------------------------------------
    for one in s["shavings"]:
        one[0] += beats
        idx, y, wind = way["curls"][one[1]]
        head = -1.2 + 1.9 * one[0]
        long = min(1.1, 0.25 + 0.8 * one[0])
        on = (y < head) & (y > head - long) & ((y * 2.1 + wind - 1.3 * one[0]) % 1.0 < 0.46)
        fade = np.clip(2.2 - one[0], 0, 1)
        rgb[idx] += c["pale"] * (1.0 * on * fade * alive)[:, None]
    s["shavings"] = [one for one in s["shavings"] if one[0] < 2.2]
    rgb *= m.light

    # --- the blade, on top of everything ------------------------------------------------------------------------------
    push = np.exp(-s["stab"] / 0.55) * (0.35 + 0.65 * v.level)
    if push > 0.02 and not (broken and s["burst"] < 1):
        slab = np.abs(z - s["tool"]) < 0.10
        edge = ~slab & (np.abs(z - s["tool"]) < 0.17)
        blade = c["steel"] * (1.25 * slab * push)[:, None] + c["ember"] * (1.0 * edge * push)[:, None]
        keep = 1 - np.minimum(1, (slab | edge) * push * 1.5)
        rgb[way["beam"]] *= keep[:, None]
        rgb[way["beam"]] += blade * (alive * m.hero_light)
