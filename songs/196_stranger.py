"""A stranger on a train platform. One top corner is a face: warm coral, and it never moves.
Every syllable opens its eyes wider and sends a ring down all three edges that meet there; outside the
drops it also draws one of the three as a solid line, a different one each time. Everything else is trains: cold lit windows with hard sides.

Intro: an empty platform, only its yellow line and a red signal that swaps ends with the kick.
Verse: one slow train low on the far side, a window a beat, then the empty gap behind it.
Breakdown: the train has gone. A pane of glass turns like a slow revolving door with the face's
reflection in it, over the two yellow platform edges; later there are two panes, and they go yellow where they cross.
First drop: the express slams in broadside, a whole side at once, and tears away with its red tail. Then
trains in opposite directions, two carriages that cut through each other and go yellow where they meet,
doors sliding on the beat, and at the end the night train: only the gaps between its windows are lit.
Second drop: now you're aboard. A second face opens in the far corner and the two stares burst out
until they meet, then tunnel lamps whip by as leaning hoops while the faces take turns.
Third drop: two trains collide around one post and pass through each other, and the hoops cross.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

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
        # Escalators, full height: the steps climb the posts as they cross the rails
        "up": (0.7 * (x + y), z > 0.9), "down": (0.7 * (z - y), x < -0.9),
    }
    # The three edges that meet at a face, so a syllable can take just one
    off = np.abs(p - cube.corner_xyz[me]), np.abs(p + cube.corner_xyz[me])
    arms = [[(np.delete(o, j, axis=1) < 0.4).all(axis=1) for j in range(3)] for o in off]
    return {"hero": Hero("voice", 280, 1250), "score": Score(), "at": Place(cube), "p": p,
            "tracks": tracks, "me": far(cube.corner_xyz[me]), "you": far(-cube.corner_xyz[me]),
            "go": 0.0, "pace": 0.0, "rings": [], "turn": 0, "count": 0, "kick": 0.0, "eyes": [0.0, 0.0],
            "drift": 0.0, "stop": 0.0, "beats": 0, "tunnel": 0.0, "land": 99.0, "since": 0.0, "arms": arms}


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


def carriages(p, go, ratio=1.0):
    """Two full-height trains on sides that share a post: one along x, one along z."""
    out = []
    for along, side in ((p[:, 0], p[:, 2] > 0.9), (-p[:, 2], p[:, 0] < -0.9)):
        u = go * ratio - along / PITCH
        out.append(side & (u % CAR < 2.6))
    return out


def arrive(rgb, p, st, c, kind, t):
    """The first two beats of a drop, t in beats. Each kind of drop has its own."""
    x, y, z = p.T
    if kind == 0:  # the express, broadside: a whole side, then its red tail wipes it away
        rear = -1.7 + 3.4 * max(0.0, t - 0.45) / 0.8
        rgb[(z > 0.9) & (x > rear)] = c["tube"]
        rgb[(z > 0.9) & (np.abs(x - rear) < 0.2)] = c["tail"]
    elif kind == 1:  # two stares burst out of opposite corners and go yellow where they meet
        r = 2.15 + 1.5 * t
        thick = max(0.6, 1.5 - t)
        a, b = ((gap < r) & (gap > r - thick) for gap in (st["me"], st["you"]))
        rgb[a] = c["face"]
        rgb[b] = c["blush"]
        for gap, on in ((st["me"], a), (st["you"], b)):
            rgb[on & (gap > r - 0.35)] = c["tube"]  # each has a white-hot front
        rgb[a & b] = c["line"]
    else:  # two trains hit each other around one post, then each goes on through
        a = (z > 0.9) & (x > -1.7 + 3.0 * max(0.0, t - 0.4)) & (x < 0.75 + 2.0 * t)
        b = (x < -0.9) & (z < 1.7 - 3.0 * max(0.0, t - 0.4)) & (z > -0.75 - 2.0 * t)
        rgb[a] = c["glass"]
        rgb[b] = c["blush"]
        rgb[a & b] = c["line"]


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
    held = f.pad["all stop"].held
    roll = 0.0 if held else beats * k["speed"]  # the pad stops everything that moves, the knob paces it
    st["tunnel"] += way * roll * 0.5
    st["drift"] += way * roll / 16
    if f.discontinuity or not -0.01 < s.since - st["since"] < 2:  # a drop, or a jump
        st["land"] = s.since
    else:
        st["land"] += abs(way) * roll
    st["since"] = s.since
    go, p = st["go"], st["p"]
    landing = st["land"] < 1.5 and s.since < 8

    def put(name, power, shift=0.0, ratio=1.0, open_=0.62, cars=3, gap=2):
        window, tail, odd = train(st["tracks"][name], go * ratio + shift, open_, cars, gap)
        rgb[window & odd] += c["glass"] * power
        rgb[window & ~odd] += c["tube"] * power
        rgb[tail] += c["tail"] * power

    glow = alive * k["windows"] * (0.65 + 0.35 * kick)
    empty = s.opened < 24 and not s.drops
    quiet = drive < 0.5 and not raging
    line = (g.y < -0.9) & (g.z > 0.9)
    if raging and landing:
        arrive(rgb, p, st, c, (s.drops - 1) % 3 if s.drops else 0, st["land"])
        rgb *= min(1.0, k["windows"])
    elif raging and aboard:
        # Tunnel lamps: leaning hoops that whip past, one every other beat. On the last ride they cross.
        last = s.drops % 2 == 1
        hoops = []
        for i in range(2):
            lean = (0.4 if scene % 2 else -0.4) * (-1 if last and i else 1)
            way_ = -1 if last and i else 1
            where = ((st["tunnel"] + i / 2) % 1) * 5.0 - 2.5
            d = (p[:, 0] * np.cos(lean) + p[:, 1] * np.sin(lean)) * way_ - where
            hoops.append(np.abs(d) < 0.32)
            rgb[hoops[i]] = c["blush" if last and i else "tunnel"] * min(1.0, 1.2 * glow)
            rgb[hoops[i] & (d > 0.14)] = c["tube"] * min(1.0, 1.1 * glow)  # a hard bright front
        rgb[hoops[0] & hoops[1]] = c["line"]
        put(("near", "cross", "low", "over")[scene], glow, ratio=(1, -1)[scene % 2], cars=4, gap=1)
        if scene or last:
            put(("high", "high", "high", "near")[scene], glow * 0.8, 7, ratio=-0.5, cars=4, gap=1)
    elif raging and s.scene % 5 == 4:
        # The night train: the rails glow pink and the windows go by as holes in them
        for name, way_ in (("near", 1), ("high", -1)):
            along, side = st["tracks"][name]
            hole = np.abs((go * way_ - along / PITCH) % 1 - 0.5) < 0.3
            rgb[side & ~hole] += c["blush"] * glow
            rgb[side & ~hole & ((go * way_ - along / PITCH) % CAR < 1)] = c["tube"] * glow
    elif raging and scene == 2:
        # Two carriages cut through each other at the post they share
        one, two_ = carriages(p, go)
        rgb[one] = c["glass"] * glow
        rgb[two_] = c["tunnel"] * min(1.0, 1.3 * glow)
        rgb[one & two_] = c["line"]
    elif raging and scene == 1 and not stopped:
        # Down to the platforms: one escalator climbs, the one beside it goes the other way
        for name, tint in (("up", "line"), ("down", "tube")):
            along, side = st["tracks"][name]
            u = go - along / PITCH
            rgb[side & (u % 1 < 0.42) & (u % 5 < 4)] = c[tint] * glow
    elif raging:
        doors = 0.25 + 0.65 * kick if stopped else 0.62
        put("near", glow * 1.1, open_=doors, cars=4, gap=1)
        put("high", glow * 0.9, 6, open_=1.0 - doors if stopped else 0.62, cars=4, gap=1)
    elif quiet:
        # Both platform edges, one solid line each
        rgb[(g.y < -0.9) & (np.abs(g.z) > 0.9) & (np.abs(g.x) < 0.85)] = c["line"] * (0.4 + 0.25 * kick)
        # A pane of glass turns like a revolving door, the face's reflection in its upper half
        power = 0.75 * max(alive, 0.4) * min(1.0, 0.25 + s.togo / 20)  # it dims as the train comes
        turn = 2 * np.pi * st["drift"]
        pane = np.abs(p[:, 0] * np.cos(turn) + p[:, 2] * np.sin(turn)) < 0.24
        rgb[pane] = c["glass"] * power
        rgb[pane & (g.y > 0)] = c["blush"] * (power * (0.3 + h.level))
        if s.drops:  # later there's a second one the other way, off centre
            other = np.abs(p[:, 0] * np.cos(1.5 * turn) - p[:, 2] * np.sin(1.5 * turn) - 0.5) < 0.2
            rgb[other] = c["tunnel"] * power
            rgb[other & pane] = c["line"] * power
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

    if held:  # every signal goes red: the two posts beside the face
        rgb[g.post & (g.x * g.z < 0) & (np.abs(g.y) < 0.6)] = c["tail"]

    rgb *= s.light
    # --- the face. The trains go dark behind it, and it never moves. ---------------------------
    two = aboard or f.pad["other face"].held
    if h.note:
        st["turn"] ^= 1
        who = st["turn"] if two else 0
        st["eyes"][who] = 1.0
        st["eyes"][1 - who] = max(st["eyes"][1 - who], 0.5)  # the other one blinks back
        st["rings"] = st["rings"][-4:] + [[0.0, who, h.pitch, None if raging else st["count"] % 3]]
        st["count"] += 1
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
        ink = np.clip((0.13 - np.abs(gap - 0.35 - 0.95 * ring[0])) * 25, 0, 1) * (fade * 1.1)
        if ring[3] is not None:
            # The line this syllable draws, solid from the face to its ring
            drawn = st["arms"][ring[1]][ring[3]] & (gap > 0.45) & (gap < 0.35 + 0.95 * ring[0])
            ink = np.maximum(ink, drawn * (0.7 * fade))
        on = np.flatnonzero(ink)
        rgb[on] += tint * ink[on, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2]
