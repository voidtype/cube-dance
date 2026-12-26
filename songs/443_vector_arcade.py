"""An arcade screen from 1981: nothing but thin green lines on black glass, with the glow a real tube
leaves behind them. The intro draws the cabinet one edge at a time while square frames fly down a tunnel,
one for each bar. A big wedge turns in clicks, and the lead fires it: every note is a white shot drawn
along one edge, low notes low and high notes high. In the breakdown the engine is off and it just drifts.

On the drop every rock splits. Five great hollow boxes drift along the frame, wrap round the screen,
crack in halves, then halves again and again until the cube is full of rubble, and then hyperspace: it all
stretches into lines and the screen goes blank but for one dot. The next wave is a race down the tunnel,
and in later drops the rocks are amber and the tunnel falls from the roof.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "1981 (Adam K Remix)", "artist": "Deadmau5", "bpm": 130, "seconds": 365}
SWATCHES = {"beam": "#14ff3c", "shot": "#e6ffe0", "amber": "#ff9a00"}
KNOBS = {"glow": Knob(0.45, 0.1, 1.0), "speed": Knob(1.0, 0.3, 2.0)}
PADS = {"split": Pad("fire", "beam"), "hyperspace": Pad("fire", "shot")}
EDGES = [(a, a ^ d) for d in (4, 2, 1) for a in range(8) if not a & d]
# Edges from the floor up, for the notes, going round so that neighbours in pitch are neighbours in space
SHOTS = [(1, 5), (5, 4), (4, 0), (0, 1), (1, 3), (5, 7), (4, 6), (0, 2), (3, 7), (7, 6), (6, 2), (2, 3)]
DRAWN = [(5, 7), (7, 3), (3, 1), (1, 5), (5, 4), (4, 6), (6, 7), (6, 2), (2, 3), (2, 0), (0, 1), (0, 4)]
HALF = (0.40, 0.20, 0.10, 0.05)                         # half a rock's length at each size, in edges


def setup(cube):
    outer = (np.abs(cube.xyz) > 1.2).sum(axis=1) >= 2     # one hairline along each edge
    p = (cube.xyz / 1.3).astype(np.float32)
    faces = [[np.flatnonzero(outer & (p[:, ax] * side > 0.9)) for side in (-1, 1)] for ax in range(3)]
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "p": p, "outer": outer, "faces": faces,
            "tube": np.zeros(cube.n, np.float32), "warm": np.zeros(cube.n, np.float32), "rocks": [], "size": 0,
            "wave": -1, "frames": [], "shots": [], "hits": 9.0, "clock": 0.0, "turn": 0.0, "jump": 9.0, "drawn": 0}


def new_wave(st, rng, many=5):
    st["size"] = 0
    pick = rng.permutation(12)[:many]
    pick[0] = 7 if 7 not in pick else pick[0]              # always one on a post
    st["rocks"] = [[*EDGES[int(e)], float(rng.uniform(0.35, 0.65)), float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.09)), 0]
                   for e in pick]


def split(st, rng):
    if st["size"] >= 3 or not st["rocks"]:
        return
    st["size"] += 1
    halves = []
    for a, b, at, pace, size in st["rocks"]:
        for way in (-1, 1):
            halves.append([a, b, at + way * HALF[size] / 2, way * (abs(pace) * 1.25 + 0.03 * rng.random()), size + 1])
    st["rocks"] = halves
    st["hits"] = 0.0


def a_beat(f, st):
    """Where we are in the beat, 0 to 1."""
    return f.audio.beat if f.audio.bpm else st["clock"] % 1.0


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, p, rng = s.ear, f.dt, st["p"], cube.rng
    beats = dt / s.span * k["speed"] * (0 if f.freeze else 1)
    if f.discontinuity:
        for name in ("rocks", "frames", "shots"):
            st[name] = []
        st["tube"][:], st["warm"][:], st["wave"], st["jump"] = 0, 0, -1, 9.0
    alive = min(1.0, 3 * f.energy)
    run, storm = s.drive, s.storm
    thump = ear.thump * run
    st["clock"] += beats
    beam, amber = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32)
    late = s.drops % 2 == 0 and s.drops > 0

    # --- which level of the game it is ------------------------------------------------
    since = ear.beats - s._began
    playing = storm > 0.5
    race = playing and s.scene % 2 == 1
    step = since % 32
    if s.drop:
        if len(st["rocks"]) < 5 or st["size"]:
            new_wave(st, rng)
        st["frames"].clear()
        st["wave"], st["jump"] = 0, 9.0
        split(st, rng)
    elif playing and s.scene != st["wave"]:
        st["wave"] = s.scene
        st["rocks"] = []
        if not race:
            new_wave(st, rng)
            split(st, rng)
    elif playing and not race and ear.beat and step in (8, 16):
        split(st, rng)
    if f.pad["split"].pressed:
        if not st["rocks"]:
            new_wave(st, rng)
        split(st, rng)
    if playing and not race and ear.beat and step == 29 or f.pad["hyperspace"].pressed:
        st["jump"] = 0.0
    if not playing:
        st["wave"] = -1
        if st["size"] or s.opened < 64 and not s.drops:
            st["rocks"], st["size"] = [], 0
        elif not st["rocks"] and (s.togo < 40 or s.opened >= 64 or s.drops):
            new_wave(st, rng, 1 if run > 0.5 else 5)            # one lonely rock drifts in and waits
    st["jump"] += beats
    st["hits"] += beats
    jump = st["jump"]

    # --- the cabinet: one hairline drawn for each beat of the intro ----------------------
    if not playing and not s.drops and run > 0.5:
        if ear.beat:
            st["drawn"] += 1
        n = st["drawn"]
        for back in range(min(n, 4)):                             # the pen never lifts, but old lines fade
            idx, along = cube.route(*DRAWN[(n - 1 - back) % 12])
            pen = float(a_beat(f, st)) * 1.6 if back == 0 else 2.0
            beam[idx] = np.maximum(beam[idx], st["outer"][idx] * (along < pen) * (0.6 - 0.16 * back))
            if pen < 1:
                beam[idx] = np.maximum(beam[idx], np.abs(along - pen) < 0.03)

    # --- the tunnel: a square frame leaves the far end and flies at you --------
    axis = 1 if late else (2, 0)[(s.scene // 2) % 2] if playing else 2
    open_ = race or not playing
    if ear.beat and open_ and (race or ear.beats % 4 == 0):
        st["frames"] = st["frames"][-5:] + [[0.0, axis, -1 if axis == 1 else 1]]
    trip = 2.0 if race else 4.0
    for frame in st["frames"]:
        frame[0] += beats * (1.0 if run > 0.5 else 0.4)
        gone, ax, way = frame[0] / trip, frame[1], frame[2]
        if gone > 1.35:
            continue
        depth = -1.0 + 2.0 * min(1.0, gone) ** 1.6                    # it speeds up as it nears
        power = 0.45 + 0.55 * min(1.0, gone)
        wide = 0.03 + (0.07 if race else 0.035) * min(1.0, gone)
        if gone < 1:
            ring = np.abs(p[:, ax] * way - depth) < wide
            beam = np.maximum(beam, ring * power * (0.95 if race else 0.75))
        near = st["faces"][ax][(1 + way) // 2]
        if gone > 0.95:
            beam[near] = np.maximum(beam[near], np.clip((1.12 - gone) / 0.1, 0, 1) * (1.0 if race else 0.7))

    # --- the wedge: three straight sides, turning in clicks --------------------------------
    st["turn"] += beats * (0.5 if run > 0.5 else 0.12)
    if race or not playing and (s.opened >= 32 or s.drops or run < 0.5):
        clicks = float(np.floor(st["turn"] * 2)) / 16 if run > 0.5 else st["turn"] / 8
        q = turned(p, yaw=2 * np.pi * clicks, roll=0.5 + 0.9 * clicks, at=(0.25, 0, 0.1))
        side = np.maximum(np.maximum(0.80 * q[:, 0] + 0.60 * q[:, 1], -0.80 * q[:, 0] + 0.60 * q[:, 1]), -q[:, 1]) - 0.62
        beam = np.maximum(beam, (np.abs(side) < 0.055) * (0.45 + 0.35 * thump + 0.2 * race))

    # --- the rocks: hollow boxes that wrap round the screen ------------------------------------
    into = amber if late else beam
    speed = 1.0 + 0.5 * thump
    stretch = 1 + 14 * np.clip(jump, 0, 1) ** 2 if jump < 1.2 else 1.0
    if jump > 0.95 and jump < 2:
        st["rocks"], st["size"] = [], 0
    crack = float(max(np.exp(-st["hits"] / 0.8), 0.85 * thump * playing))
    for rock in st["rocks"]:
        rock[2] += beats * rock[3] * speed
        half = HALF[rock[4]]
        if rock[2] > 1 + half or rock[2] < -half:                   # off the glass, and in again elsewhere
            a, b = EDGES[int(rng.integers(12))]
            rock[0], rock[1], rock[2] = a, b, -half if rock[3] > 0 else 1 + half
        idx, along = cube.route(rock[0], rock[1])
        gap = np.abs(along - rock[2])
        size = half * 0.82 * stretch
        if stretch > 1.05:
            shape = st["outer"][idx] & (gap < size)
        else:
            wall = 0.045 if rock[4] < 2 else 0.03 if rock[4] < 3 else 0.022
            shape = (np.abs(gap - size) < wall) | st["outer"][idx] & (gap < size)
        into[idx] = np.maximum(into[idx], shape * (0.85 + 0.15 * thump))
        if crack > 0.05:                                            # filled as it cracks and on each kick, then hollow
            into[idx] = np.maximum(into[idx], (gap < size) * crack)
    if 1.0 < jump < 2.6:                                            # hyperspace: a blank screen and one dot
        st["tube"] *= 0.5
        st["warm"] *= 0.5
        beam[:] = amber[:] = 0.0
        idx, along = cube.route(5, 7)
        beam[idx] = np.abs(along - 0.5) < 0.03

    # --- the glass: whatever was drawn glows on for a moment -----------------------------------
    keep = float(np.exp(-dt / (0.30 * k["glow"] * s.span)))
    for tube, drawn, swatch in ((st["tube"], beam, "beam"), (st["warm"], amber, "amber")):
        tube *= keep
        np.maximum(tube, drawn, out=tube)
        ghost = np.where(drawn > 0.02, tube, 0.45 * tube)
        rgb += c[swatch] * (ghost * alive)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the shots: the lead, one white line for each note ----------------------------------------
    if h.note:
        where = min(11, int(h.pitch * 11.99))
        if st["shots"] and st["shots"][-1][1] == where:
            where = (where + 1) % 12 if where % 4 != 3 else where - 3   # the same note again: the next edge round
        st["shots"] = st["shots"][-3:] + [[0.0, where]]
    for shot in st["shots"]:
        shot[0] += beats
        age, last = shot[0], shot is st["shots"][-1]
        idx, along = cube.route(*SHOTS[shot[1]])
        tip = age / 0.22
        back = 0.0 if last and h.on else max(0.0, (age - 0.35) / 0.35)   # its tail catches up when the note ends
        line = (along < tip) & (along >= back)
        head = np.abs(along - min(tip, 0.97)) < 0.035
        hair = st["outer"][idx] | (np.abs(cube.xyz[idx]) < 1.1).sum(axis=1) == 1
        glow = (line & hair) * 0.95 + (head & (tip < 3)) * 0.6
        rgb[idx] += c["shot"] * (glow * alive * s.hero_light * (0.6 + 0.4 * h.level))[:, None]
    st["shots"] = [x for x in st["shots"] if x[0] < 0.75 or x is st["shots"][-1] and h.on]
    f.light("hyperspace", c["shot"], 0.2 + 0.8 * storm)
