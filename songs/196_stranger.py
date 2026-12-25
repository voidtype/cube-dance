"""A stranger on a train platform. One top corner is a face: warm coral, and it never moves.
Every syllable opens its eyes wider and sends one ring down the three edges that meet there.
Everything else is trains: cold lit windows with hard sides, rushing past in a set of carriages.

Intro: an empty platform, only its yellow line and a red signal that swaps ends with the kick.
Verse: one slow train low on the far side, a window a beat, then the empty gap behind it.
Breakdown: the train has gone. A reflection of the face hangs in one drifting pane of glass, and
before the drop two headlamps come down the line.
First drop: the express. Trains tear past the face in opposite directions, near and far, then
cross on the other axis, then stop dead with the doors sliding on each beat.
Second drop: now you're aboard. Tunnel lamps whip by as leaning hoops, and there's a second face in the
opposite corner, looking back. The two take turns, and a train runs between them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "Stranger (with KillaGraham and Sam Dew)", "artist": "Skrillex", "bpm": 127.99, "seconds": 289}
SWATCHES = {"face": "#ff5a2c", "blush": "#ff2a6e", "glass": "#7fe4ff", "tube": "#b9ffd2",
            "tail": "#ff0a12", "line": "#ffc400", "tunnel": "#3a3cff"}
KNOBS = {"face": Knob(1.0, 0.2, 1.5), "speed": Knob(1.0, 0.3, 2.0), "windows": Knob(1.0, 0.2, 1.4)}
PADS = {"other face": Pad("hold", "blush"), "all stop": Pad("hold", "tube")}
PITCH = 0.92  # metres from one window to the next
CAR = 4       # three windows and a door


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    me = int(np.argmax(cube.corner_xyz @ np.array([1.0, 1.0, 1.0])))
    far = lambda c: np.linalg.norm(p - c, axis=1).astype(np.float32)
    # Tracks: how far along, and which lights the side of the train covers
    tracks = {
        "low": (x, (y < 0.1) & (z < 0)), "near": (x, (y < 0.1) & (z > 0)),
        "high": (-x, (y > 0.1) & (z < 0)),
        "cross": (z, (y < 0.1) & (x < 0)), "over": (-z, (y > 0.1) & (x < 0)),
    }
    return {"hero": Hero("voice", 280, 1250), "score": Score(), "at": Place(cube), "p": p,
            "tracks": tracks, "me": far(cube.corner_xyz[me]), "you": far(-cube.corner_xyz[me]),
            "go": 0.0, "pace": 0.0, "rings": [], "turn": 0, "kick": 0.0, "eyes": [0.0, 0.0],
            "drift": 0.0, "stop": 0.0, "beats": 0, "tunnel": 0.0}


def train(track, go, open_=0.62, cars=3, gap=2):
    """Windows and tail lamps of a train that has gone this many windows down the line."""
    along, side = track
    u = go - along / PITCH
    seat = u % CAR
    here = side & (np.floor(u / CAR) % (cars + gap) < cars)
    window = here & (seat < 3) & (np.abs(seat % 1 - 0.5) < open_ / 2)
    last = np.floor(u / CAR) % (cars + gap) == cars - 1
    tail = side & last & (np.abs(seat - 3.5) < 0.2)
    return window, tail, np.floor(u / CAR) % 2 == 0


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["kick"] = 0.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["beats"] += bool(ear.beat)
    kick, n = st["kick"], st["beats"]
    storm, drive = s.storm, s.drive
    raging = storm > 0.6
    aboard = raging and s.drops >= 2
    scene = (s.scene + 2 * (s.drops >= 3 and s.drops % 2)) % 4  # a later ride starts with both trains
    stopped = f.pad["all stop"].held or raging and not aboard and scene == 3
    # The engine: a window a beat in the verse, two and a bit in the drop, and it lurches on the kick
    want = 0.0 if stopped else (0.25 + 0.75 * drive + 1.25 * storm) * (0.75 + 0.6 * kick) * k["speed"]
    st["pace"] += (want - st["pace"]) * (1 - np.exp(-beats / (0.12 if raging else 0.6)))
    st["go"] += way * st["pace"] * beats
    st["tunnel"] += way * beats * 0.5 * k["speed"]
    st["drift"] += way * beats / 16
    go, bright = st["go"], np.zeros(g.n, np.float32)

    def put(name, power, shift=0.0, ratio=1.0, open_=0.62, cars=3, gap=2):
        window, tail, odd = train(st["tracks"][name], go * ratio + shift, open_, cars, gap)
        rgb[window & odd] += c["glass"] * power
        rgb[window & ~odd] += c["tube"] * power
        rgb[tail] += c["tail"] * power

    glow = alive * k["windows"] * (0.65 + 0.35 * kick)
    empty = s.opened < 24 and not s.drops
    quiet = drive < 0.5 and not raging
    line = (g.y < -0.9) & (g.z > 0.9)
    if raging and aboard:
        # Tunnel lamps: leaning hoops that whip past, one every other beat
        q = turned(st["p"], 0.0, 0.0, np.pi / 2 + (0.35 if scene % 2 else -0.35))
        for i in range(2):
            where = ((st["tunnel"] + i / 2) % 1) * 5.0 - 2.5
            rgb += c["tunnel"] * (skin(q[:, 1] - where, 0.26) * glow * 1.2)[:, None]
        put(("near", "cross", "low", "over")[scene], glow * 0.8, ratio=(1, -1)[scene % 2], cars=4, gap=1)
        if scene >= 2:
            put(("high", "near")[scene - 2], glow * 0.6, 7, ratio=-0.5, cars=4, gap=1)
    elif raging:
        doors = 0.25 + 0.65 * kick if stopped else 0.62
        if scene != 2:
            put("near", glow * 1.1, open_=doors, cars=4, gap=1)
        if scene != 2:
            put("high", glow * 0.9, 6, ratio=(1, -1)[scene % 2], open_=1.0 - doors if stopped else 0.62, cars=4, gap=1)
        if scene == 2:
            put("cross", glow, cars=4, gap=1)
            put("over", glow * 0.9, 9, cars=4, gap=1)
        # The blast of the express arriving: its headlamp crosses in the first beat
        if s.since < 1.5:
            lamp = skin(g.x * 1.3 + 1.8 - 3.6 * s.since, 0.5)
            rgb += c["tube"] * lamp[:, None]
    elif quiet:
        # A pane of glass drifts along the far side with the face's reflection in it
        pane = np.abs(g.x - 1.25 * np.sin(2 * np.pi * st["drift"])) < 0.3
        far_side = g.z < -0.8
        rgb[pane & far_side] += c["glass"] * (0.65 * max(alive, 0.4))
        rgb[pane & far_side & (g.y > 0)] += c["blush"] * (0.3 + 0.7 * h.level)
        other = np.abs(g.z + 1.25 * np.sin(2 * np.pi * st["drift"])) < 0.2  # and a fainter pane, side on
        rgb[other & (g.x < -0.8)] += c["tunnel"] * 0.6
        rgb[line] += c["line"] * (0.3 * max(alive, 0.4))
        if s.togo < 16:
            # Two headlamps come down the line
            near = 1 - s.togo / 16
            for yy in (-1, 1):
                lamp = np.hypot(g.x - (2 * near - 1), g.y - yy) + (g.z > 0) * 9
                rgb += c["tube"] * (np.clip((0.10 + 0.25 * near - lamp) * 12, 0, 1) * (0.3 + 0.7 * near))[:, None]
    else:
        # The platform's edge, broken into paving, and a signal that swaps ends
        rgb[line & (np.floor((g.x + 1) * 5) % 2 == 0)] += c["line"] * (alive * (0.25 + 0.4 * kick))
        end = 1 if n % 2 else -1
        rgb[g.post & (g.z < 0) & (g.x * end > 0) & (np.abs(g.y) < 0.3)] += c["tail"] * (kick * alive)
        if not empty:
            put("low", glow * 0.75, cars=2, gap=1)
            if s.opened // 32 % 2:
                put("over", glow * 0.5, 5, ratio=0.5, cars=2, gap=1)

    rgb *= s.light
    # --- the face. The trains go dark behind it, and it never moves. ---------------------------
    two = aboard or f.pad["other face"].held
    if h.note:
        st["turn"] ^= 1
        who = st["turn"] if two else 0
        st["eyes"][who] = 1.0
        st["eyes"][1 - who] = max(st["eyes"][1 - who], 0.5)  # the other one blinks back
        st["rings"] = st["rings"][-4:] + [[0.0, who, h.pitch]]
    st["eyes"] = [e * np.exp(-beats / 0.6) for e in st["eyes"]]
    for who, gap in enumerate((st["me"], st["you"])):
        if who and not two:
            continue
        rgb *= np.clip((gap - 0.75) * 12, 0.0, 1)[:, None]
        size = 0.24 + 0.14 * h.level + 0.16 * st["eyes"][who]
        warm = c["face"] if not who else c["blush"]
        live = (0.28 + 0.4 * h.level + 0.6 * st["eyes"][who]) * max(alive, 0.25)
        rgb += warm * (np.clip((size - gap) * 14, 0, 1) * live * k["face"] * s.hero_light)[:, None]
    for ring in st["rings"]:
        ring[0] += beats
        gap = st["you"] if ring[1] else st["me"]
        fade = max(0.0, 1 - ring[0] / 2) * k["face"] * s.hero_light
        tint = c["blush"] + (c["line"] - c["blush"]) * float(np.clip(ring[2], 0, 1))
        rgb += tint * (skin(gap - 0.35 - 0.95 * ring[0], 0.16) * fade * 1.1)[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2]
