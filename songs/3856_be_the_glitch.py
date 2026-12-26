"""One dead pixel that likes it. A prim grid of slate-green dots blinks together in time, and one hot
magenta dot on the front left post blinks when the voice does. The grid rubs it out, then nudges it along,
then clamps it between two grey jaws. The drop is its answer: rows catch the colour one after another and
slip sideways by hard steps, then the frame's outline is torn into pieces that turn up on the wrong edges,
then everything is inside out and the dots are holes. Through all of it one grey dot on the right post,
alone in the dark, keeps perfect time. The second drop starts torn, with its colours split into cyan ghosts.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "BE THE GLITCH", "artist": "SICARIA/Lou Nour", "bpm": 140.0, "seconds": 200}
SWATCHES = {"slate": "#3f7a66", "good": "#b8ffe0", "hot": "#ff0f78", "core": "#ff8fc4", "ghost": "#00c8ff"}
STEP = 0.371       # metres between dots, so eight fit an edge with one in each corner
HOME, GOOD = 2, 4  # the front left post, and the right post where the obedient one lives


def setup(cube):
    at = Place(cube)
    axis = np.abs(cube.xyz).argmin(axis=1)
    along = cube.xyz[np.arange(cube.n), axis] / STEP
    others = np.array([(1, 2), (0, 2), (0, 1)])[axis]
    sides = cube.xyz[np.arange(cube.n)[:, None], others] > 0
    return {"voice": Hero("voice", 280, 1100), "bass": Hero("bass", 45, 260), "score": Score(),
            "row": at.edge, "along": along.astype(np.float32), "axis": axis,
            "which": sides[:, 0] * 2 + sides[:, 1],               # one of the four edges that run the same way
            "piece": np.clip((along + 4) // 2, 0, 3).astype(int),  # four pieces to an edge
            "shift": np.zeros(12), "goal": np.zeros(12), "torn": np.ones((3, 4), int),
            "whole": np.zeros(12, bool), "wait": 0.0, "clock": 0.0, "blink": 0.0, "place": 0.0, "goto": 0,
            "erased": False, "kickback": 0.0, "last": -1}


def dots(u, size):
    """Hard dots, ``size`` is the share of a step that is lit."""
    return np.abs(u % 1.0 - 0.5) < size / 2


def render(f, rgb):
    g, c = f.state, f.colour
    s = g["score"].follow(f, g["bass"])
    voice = g["voice"].hear(f.audio, s.ear, f.dt, s.span)
    bass, rng = g["bass"], f.cube.rng
    beats = f.dt / s.span
    if f.discontinuity:
        g["goal"][:] = g["shift"][:] = 0
        g.update(clock=0.0, erased=False, place=0.0, goto=0, last=-1)
    g["clock"] += beats
    g["wait"] += beats
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    row, u = g["row"], g["along"]
    wild = s.storm > 0.4 and s.drops > 0
    phase = f.audio.beat % 1.0
    proper = phase < 0.5                                  # on for half a beat, off for half a beat
    slow = proper or s.ear.beats % 2 == 0                 # the grid's own blink, every other beat
    g["blink"] = 1.0 if voice.note else g["blink"] * np.exp(-beats / 0.45)
    spark = max(g["blink"], 0.9 * voice.level if voice.on else 0.0)
    if wild:                                              # now the bass is its voice as well
        spark = max(spark, 0.55 + 0.45 * g["kickback"])
    lit = np.zeros(len(u), np.float32)
    ghost = None

    if not wild:
        g["goal"][:] = 0
        act = int(g["clock"] // 32) % 3 if s.drops == 0 else 2 - int(s.calm // 32) % 3
        turn = g["clock"] % 8
        # The prim grid. It thins to alternate rows when the beat has gone.
        on = dots(u + g["shift"][row], 0.24) * (1.0 if slow else 0.12)
        near = (row == HOME) & (np.abs(u - g["place"] + 0.5) < 1.6)
        if s.drive < 0.3:
            on = on * ((row + int(g["clock"] // 4)) % 3 == 0)
        rgb += c["slate"] * (on * ~near * (0.46 + 0.2 * s.ear.lift) * alive)[:, None]
        mine = row == HOME
        jaws = np.zeros(len(u), bool)
        if act == 0:                                      # a grey rubber comes down the post and wipes it out
            rubber = 4.2 - (turn - 4) * 2.4 if turn > 4 else 9.0
            jaws = mine & (np.abs(u - rubber) < 0.5)
            if turn > 4 and rubber < g["place"] - 0.5:
                g["erased"] = True
            if turn < 4 and voice.note or turn < 1:
                g["erased"] = False
        elif act == 1:                                    # nudged along by a grey block, and it slides back
            g["erased"] = False
            g["goto"] = (0, 1, 2, 0)[int(turn // 2)]
            jaws = mine & (np.abs(u - g["place"] + 1.15 + 0.5) < 0.3) & (2 < turn < 6)
        else:                                             # clamped from both ends
            g["erased"], g["goto"] = False, 0
            close = min(1.0, (g["clock"] % 32) / 24)
            jaws = mine & (np.abs(u + 0.5 - g["place"]) > 4.2 - 3.4 * close)
        rgb += c["good"] * (jaws * 0.42 * alive)[:, None]
    else:
        # --- its answer. One jump at a time, so it stutters and never strobes ---
        scene = (s.scene + (1 if s.drops >= 2 else 0)) % 3
        if scene != g["last"]:
            g["last"] = scene
            g["whole"][:] = False
            g["whole"][rng.choice(12, 4, replace=False)] = True
            g["torn"][:] = rng.integers(0, 4, (3, 4))
        jump = s.drop or (bass.note or s.ear.snap) and g["wait"] > 0.9 or s.ear.beat and g["wait"] > 1.9
        if jump:
            g["wait"], g["kickback"] = 0.0, 1.0
            some = rng.choice(12, 4, replace=False)
            g["goal"][some] += rng.choice([-1.5, -0.5, 0.5, 1.5], 4)
            pick = rng.integers(0, 3, 4), rng.integers(0, 4, 4)
            g["torn"][pick] = (g["torn"][pick] + rng.integers(1, 4, 4)) % 4
            if scene == 2:
                off, on = rng.choice(np.flatnonzero(g["whole"])), rng.choice(np.flatnonzero(~g["whole"]))
                g["whole"][off], g["whole"][on] = False, True
            g["goto"] = int(rng.integers(-2, 3))
        v = u + g["shift"][row]
        if scene == 0:                                    # rows catch it one by one, and slip to line up with it
            order = (row - HOME) % 12
            caught = order < 4 + s.since * 0.75
            size = 0.34 + 0.34 * g["kickback"]
            lit += caught * dots(v, size)
            rgb += c["slate"] * (~caught * dots(u, 0.24) * (0.4 if proper else 0.05))[:, None]
            if s.drops >= 2:
                ghost = caught * dots(v + 0.42, 0.2)
        elif scene == 1:                                  # the outline in pieces, each on the wrong edge
            here = g["torn"][g["axis"], g["piece"]] == g["which"]
            lit += here * (np.abs((u + 4) / 2 % 1 - 0.5) < 0.47)
            back = (g["torn"][g["axis"], g["piece"]] ^ 1) == g["which"]
            if s.drops >= 2:
                ghost = back * dots(u * 2, 0.45)
            else:
                rgb += c["slate"] * (back * dots(u, 0.24) * 0.4)[:, None]
        else:                                             # inside out: solid edges, the dots are holes
            lit += g["whole"][row] * ~dots(v, 0.34)
            if s.drops >= 2:
                ghost = g["whole"][row] * dots(v, 0.16)
        push = 0.55 + 0.22 * s.ear.rumble + 0.35 * g["kickback"]
        lit *= push * (1 - 0.25 * voice.shine)
        # The good one's post stays clear
        clear = (row == GOOD) & (np.abs(u) < 2.0)
        lit[clear] = 0
        rgb += c["hot"] * lit[:, None]
        if ghost is not None:
            rgb += c["ghost"] * (ghost * ~clear * 0.6)[:, None]

    g["kickback"] *= np.exp(-beats / 0.35)
    g["shift"] += (g["goal"] - g["shift"]) * (1 - np.exp(-beats / 0.05))
    g["place"] += (g["goto"] - g["place"]) * (1 - np.exp(-beats / 0.06))
    rgb *= s.light

    # The one that still behaves
    if s.drops:
        there = (row == GOOD) & (np.abs(u - 0.5) < 0.22)
        rgb[there] = c["good"] * (0.95 if proper else 0.06) * s.light
    # And the one that doesn't
    if not g["erased"]:
        gap = np.abs(u - g["place"] + 0.5) * (row == HOME) + 9.0 * (row != HOME)
        size = (0.34 + 0.2 * spark) * (1.5 if wild else 1.0) * f.size
        ring = (gap < size + 0.35) & (gap >= size)
        rgb[ring] = 0
        core = gap < size
        rgb[core] = (c["hot"] * (0.12 + 0.6 * spark) + c["core"] * 0.7 * spark**2) * s.hero_light * alive
