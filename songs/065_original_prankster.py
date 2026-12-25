"""A halfpipe. Two opposite sides of the cube are the walls, the ground between them is the flat,
and the top rails are the air above the lip.

THE SKATER is a white-hot board rolling on a real pendulum: he hangs at the lip, spins the corner
he's hanging from, and tears through the flat. THE CANS are the guitars: every chord sprays a hard
blot of graffiti where the board is, with an outline, and the paint drips down the wall. THE PRANK is
that the pipe won't stay put: it turns a quarter round, and later hangs upside down.

Intro: one board, one side, dark concrete. Verse: he rides one side and a small coloured echo follows
him on the other, with a clink on the coping. Every chord stretches the board. In between, his trail
is a sequence photo: hard frozen frames of the same trick, left hanging where he was.
Before a chorus he stalls on the lip and the lights go. The drop is a skateboard deck as big as the
cube, a thick sheet that shows only where the frame cuts it: it stands up as one stark white wall, the
rest black, falls over and slams into the flat. Four wheels, one of each colour, shoot off up the four
posts. Then it ollies and kickflips in the dark, a colour on each face, repainted by every chord. The
second drop is upside down with two decks, half the cube each, toppling at each other and flipping
opposite ways, and they come back for a second go. The third is two whole decks crossed in an X that
scissor shut on the flat, then flip through each other, white where they cut; that chorus ends every
phrase with another trick. In between he rides one half of the pipe and his rival the other. When the
drums stop it's slow motion, all air.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Original Prankster", "artist": "The Offspring/Redman", "bpm": 146.69, "seconds": 220}
SWATCHES = {"pink": "#ff127e", "lime": "#a4ff00", "cyan": "#00c4ff", "orange": "#ff5a00",
            "concrete": "#3a34a8", "chalk": "#fff3e0"}
KNOBS = {"paint": Knob(1.0, 0, 1.5), "trail": Knob(1.0, 0.3, 2)}
PADS = {"drop in": Pad("fire", "pink"), "flip": Pad("toggle", "lime"), "stall": Pad("hold", "cyan")}
CANS = ("pink", "lime", "cyan", "orange")
LIP = 1.0  # the flat is -1/3 to 1/3, a wall is a third to 1, and beyond 1 is the air


def _pipe(a, w, y):
    """How far along the U each light is. Runs up both walls, over the lip and in along the top."""
    side = np.where(a >= 0, 1.0, -1.0).astype(np.float32)
    wall = side * (2 + y) / 3
    p = np.where(np.abs(a) > -y, wall, a / 3)
    air = (y > 0.8) & (np.abs(a) < 0.8)
    p = np.where(air, side * (1 + (1 - np.abs(a)) / 3), p)
    lip = (y > 0.85) & (np.abs(a) > 0.85)
    return {"p": p.astype(np.float32), "far": np.abs(p).astype(np.float32), "side": side, "w": w,
            "lip": lip.astype(np.float32), "frame": (p * 9 % 1 < 0.42).astype(np.float32), "air": air, "flat": (y < -0.85).astype(np.float32),
            "bare": (~air * (0.045 + 0.05 * (y < -0.85))).astype(np.float32)[:, None],
            "a": a, "y": y, "half": (w > 0).astype(np.float32),
            "front": (0.5 + 0.5 * np.clip(w * 6, -1, 1)).astype(np.float32)}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    local = cube.xyz - cube.corner_xyz[at.near]
    return {"hero": Hero("stab", 250, 1500), "score": Score(), "at": at,
            # the same pipe four ways: across, turned, and both upside down
            "pipes": [_pipe(x, z, y), _pipe(z, -x, y), _pipe(x, z, -y), _pipe(z, -x, -y)],
            "turn": (np.arctan2(local[:, 2], local[:, 0]) + 2.5 * local[:, 1]).astype(np.float32),
            "lane": at.lane.astype(np.float32), "roll": 0.0, "lap": 8, "blots": [], "can": 0, "stall": 0.0, "clink": 0.0, "clack": 0.0,
            "pour": 99.0, "from": 1.0, "five": 0.0, "gap": 1.0, "tall": 0.9, "last": 9.0, "drops": 0, "way": 0,
            "trick": 1, "ends": 9.5}


def _add(rgb, ink, much):
    """Add a colour only where there's any of it."""
    hit = np.flatnonzero(much > 0.004)
    rgb[hit] += much[hit, None].astype(np.float32) * ink


def _snap(t):
    """0 to 1 a turn at a time: whips round, then holds."""
    whole = np.floor(t)
    return whole + min(1.0, (t - whole) * 1.6) ** 2 * (3 - 2 * min(1.0, (t - whole) * 1.6))


def _deck(pipe, beat, wall, spin, crossed):
    """How far each light is through the giant deck, along its upward side. Close to 0 is inside it."""
    a, y = pipe["a"] * wall, pipe["y"]
    if beat < 1 and crossed:    # one arm of an X, closing like scissors on the flat
        shut = beat ** 2.2
        lean = 0.25 * np.pi * (1 - shut)
        return (y + 0.93 * shut) * np.cos(lean) + a * np.sin(lean)
    if beat < 1:    # it stands on the wall, hinged at the foot, and falls faster and faster
        lean = 0.5 * np.pi * beat ** 2.2
        return (a - 0.93) * np.cos(lean) + (y + 0.93) * np.sin(lean)
    air = beat - 1.5
    if air < 0:     # flat on the ground
        return y + 0.93
    hop = (air % 4) / 4
    high = -0.93 + 1.5 * 4 * hop * (1 - hop)
    roll = spin * np.pi * _snap(air / 2)                       # half a flip in every two beats
    nose = 0.55 * np.sin(TAU * hop) * (1 if air < 4 else -1)     # nose up, then nose down
    return ((y - high) * np.cos(roll) + pipe["w"] * np.sin(roll)) * np.cos(nose) - a * np.sin(nose)


def _passed(pipe, phase, tall, lap):
    """Beats since the board last went over each light. It swings like a pendulum."""
    turn = np.arccos(np.clip(pipe["p"] / tall, -1, 1))
    ago = np.minimum((phase - turn) % TAU, (phase + turn) % TAU) * lap / TAU
    return np.where(pipe["far"] > tall + 0.03, 99.0, ago)


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        v["blots"].clear()
        v.update(pour=99.0, stall=0.0, drops=0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm * alive
    peak = float(np.clip((storm - 0.55) * 2.5, 0, 1))  # a chorus, not the verse after it
    slow = 1 - min(1.0, s.drive * 1.5) if s.calm > 3 else 0.0

    if s.drop or f.pad["drop in"].pressed:
        v["from"] = 1.0 if np.cos(TAU * v["roll"] / v["lap"]) >= 0 else -1.0
        v["pour"], v["roll"], v["stall"] = 0.0, 0.0, 0.0
        v["drops"] += 1
        v["blots"].clear()
        v["trick"] = min(3, v["drops"])
        v["ends"] = 17.5 if v["trick"] == 3 else 9.5
    elif v["drops"] >= 2 and peak > 0.5 and 15 < s.since < 100 and v["pour"] > v["ends"]:
        # the later choruses land another trick as each phrase turns over
        if s.since // 16 != (s.since - beats) // 16:
            turn = int(s.since // 16)
            v["from"] = -v["from"]
            v["trick"] = 2 if v["drops"] == 2 else (1, 2, 3)[turn % 3]
            v["pour"], v["ends"] = 0.0, 7.5
            v["blots"].clear()
    v["pour"] += beats

    # --- which way the pipe is, and how he rides it ------------------------------
    raging, scene = s.since < 900 and storm > 0.4, s.scene
    if raging:
        order = (0, 1, 2, 3) if v["drops"] < 2 else (2, 1, 3, 0) if v["drops"] == 2 else (3, 0, 2, 1)
        way = order[scene % 4]
    else:
        way = scene % 2
    v["way"] = way = way ^ 2 if f.pad["flip"].active else way
    pipe = v["pipes"][way]

    before = v["roll"]
    v["roll"] += beats * (1 - 0.97 * v["stall"]) * (-1 if f.reverse else 0 if f.freeze else 1)
    if f.audio.bpm and v["stall"] < 0.3 and s.drive > 0.4:  # he touches the lip on a beat
        v["roll"] += ((f.audio.beat - v["roll"] + 0.5) % 1 - 0.5) * (1 - np.exp(-dt / 0.4))
    if s.drop or before // 8 != v["roll"] // 8:
        v["lap"] = 4 if raging and scene % 2 else 16 if slow > 0.5 else 8
    lap = v["lap"]
    phase = TAU * v["roll"] / lap
    tall = 0.88 + 0.12 * min(1, s.opened / 32) + 0.30 * storm + 0.30 * slow
    v["tall"] += (tall - v["tall"]) * (1 - np.exp(-beats / 3))
    tall = v["tall"]
    stall = f.pad["stall"].held or s.togo < 3.5 and s.since > 16 and alive > 0.3
    v["stall"] += (float(stall) - v["stall"]) * (1 - np.exp(-dt / (0.18 if stall else 0.03)))
    hush = v["stall"]
    board = tall * np.cos(phase)
    board += (np.sign(board or 1) * LIP - board) * hush
    rival = raging and (v["drops"] >= 2 and peak > 0.3 or scene % 4 == 3)

    # --- concrete: the bare pipe, with a gleam where the wheels clack ----------------
    v["clack"] = 1.0 if ear.kick else v["clack"] * np.exp(-beats / 0.35)
    v["clink"] = 1.0 if ear.snap else v["clink"] * np.exp(-beats / 0.45)
    decked = v["pour"] < v["ends"]  # the giant deck has the cube to itself
    rgb += pipe["bare"] * (c["concrete"] * np.float32((0.5 + 0.5 * alive) * (1 - peak) * (1 - 0.8 * slow) * (not decked)))
    slabs = (np.floor(pipe["p"] * 12 + 0.5) % 2) * pipe["flat"]
    near = pipe["side"] * np.sign(board or 1) > 0
    if not decked:
        _add(rgb, c["concrete"], slabs * near * v["clack"] * s.drive * 0.75 * alive)
    # the coping rings on the snare, on the side he's on
    if not decked:
        _add(rgb, c[CANS[(v["can"] + 2) % 4]], pipe["lip"] * near * v["clink"] * s.drive * alive * 0.7)

    # --- paint: every chord is a blot under the board ----------------------------------
    v["last"] += beats
    if h.note and hush < 0.5 and v["last"] > 0.45 and alive > 0.2:
        v["can"] += 1
        v["last"] = 0.0
        pool = CANS if storm > 0.4 else (CANS[scene % 4], CANS[(scene + 1) % 4])
        size = (0.08 + 0.06 * storm) * (0.8 + 0.5 * h.level)
        mine = scene % 2 if raging else v["can"] % 2  # which half of the pipe gets the paint
        if not decked:
            v["blots"] = v["blots"][-5:] + [[0.0, board, size, c[pool[v["can"] % len(pool)]], way, mine]]
        if rival and not decked:
            v["blots"] = v["blots"][-5:] + [[0.0, -board, size, c[pool[(v["can"] + 1) % len(pool)]], way, 1 - mine]]
    lasts = 1.3 + 0.7 * peak + 2.5 * slow
    for blot in v["blots"]:
        blot[0] += beats
        age, spot, size, ink, where, half = blot
        if age > 2.5 * lasts:
            continue
        on = v["pipes"][where]
        grow = size * (1 - 0.6 * np.exp(-age / 0.12))
        gap = np.abs(on["p"] - spot)
        # only the lights it can reach: the blot, and the wall its drips run down
        reach = grow * 1.25 + 0.04 + 0.11 * age
        hit = np.flatnonzero(gap < reach)
        lane, gap = v["lane"][hit], gap[hit]
        edge = grow * (0.75 + 0.5 * lane) - gap
        fill = np.clip(edge * 40, 0, 1)
        rim = np.clip(1 - np.abs(edge - 0.012) * 55, 0, 1) * np.exp(-age / 0.9)
        below = abs(spot) - on["far"][hit]
        run = (below > 0) * (below < grow + 0.11 * age * lane) * (lane > 0.45)
        half = on["half"][hit] if half else 1 - on["half"][hit]
        half = half if storm > 0.4 else 0.15 + 0.85 * half
        fade = max(0.0, 1 - age / (2.5 * lasts)) ** 1.5 * f.knob["paint"] * half
        # fresh paint covers what's under it, so the colours stay clean
        cover = np.maximum(fill, 0.6 * run)
        rgb[hit] *= (1 - cover * np.minimum(fade * 1.6, 1))[:, None]
        rgb[hit] += ink * (cover * fade * (0.5 + 0.6 * np.exp(-age / 0.5)))[:, None]
        rgb[hit] += c["chalk"] * (rim * fade * 0.7)[:, None]

    rgb *= np.float32(s.light * (1 - 0.93 * hush) * (1 - 0.25 * h.shine))

    # --- the skater -------------------------------------------------------------------
    riders = [(phase, 1.0)]
    if rival:
        riders.append((phase + np.pi, 0.9))
    solo = s.opened < 60 and s.since > 900
    sides = 0.06 + 0.94 * pipe["front"] if solo else 1.0
    show = s.hero_light * min(1.0, 0.25 + 1.5 * alive)
    # half a beat of black before a trick in the middle of a chorus
    if v["drops"] >= 2 and peak > 0.5 and 15.4 < s.since < 100 and s.since % 16 > 15.4:
        rgb *= np.float32(0.1)
        show *= 0.12

    # --- the drop: he's riding a deck as big as the cube ---------------------------------
    pour = v["pour"]
    if decked:
        trick = v["trick"]
        two, crossed = trick >= 2, trick == 3
        gone = np.clip((v["ends"] - pour) * 2, 0, 1) * show
        # thick and white as it hits, then the colours eat in from its edges
        first = max(0.0, 1 - pour)
        slam = np.exp(-(pour - 1) / 0.45) if pour >= 1 else 0.0
        thick = 0.17 + 0.08 * h.level + (-0.04 if crossed else 0.33) * first ** 0.5
        white = 0.035 + (0.06 if crossed else 0.17) * first ** 0.7 + 0.12 * slam
        ply_in = []
        for n in range(1 + two):
            deep = _deck(pipe, pour, v["from"] * (1 - 2 * n), 1 - 2 * n, crossed)
            own = (pipe["half"] if n == 0 else 1 - pipe["half"]) if two and not crossed else 1.0
            ply_in.append(np.abs(deep) < thick)
            other = ~ply_in[0] if n and crossed else 1.0
            # a colour on each face of the ply, and every chord repaints them
            for face, ply in enumerate(((deep >= 0) & (deep < thick), (deep < 0) & (deep > -thick))):
                _add(rgb, c[CANS[(v["can"] + 2 * face + n) % 4]], ply * own * other * gone * 0.95)
            _add(rgb, c["chalk"], (np.abs(deep) < white) * own * gone * (0.35 + 0.65 * max(slam, first > 0)))
        if crossed and pour >= 1:  # white where one deck cuts the other
            _add(rgb, c["chalk"], (ply_in[0] & ply_in[1]) * gone * (0.8 if pour > 1.5 else 0.6))
        if 1 <= pour < 5:  # it lands, and the wheels come off
            rolled = (pour - 1) * 0.45
            behind = rolled - pipe["far"]
            quarter = (pipe["side"] > 0) * 2 + pipe["half"].astype(int)
            wheel = (np.abs(behind) < 0.055) * 1.0
            streak = np.clip(1 - behind / 0.28, 0, 1) * (behind > 0) * 0.6
            for n, name in enumerate(CANS):
                _add(rgb, c[name], streak * (quarter == n) * show)
            _add(rgb, c["chalk"], wheel * show)

    v["hang"] = (v.get("hang", 0.0) + 0.6 * f.dt * hush) % 1.0
    for swing, much in () if decked else riders:
        if raging:  # one half each
            sides = pipe["half"] if (scene % 2 == 1) == (much == 1) else 1 - pipe["half"]
        elif not solo:
            sides = pipe["half"] if scene % 2 else 1 - pipe["half"]
        ago = _passed(pipe, swing, tall, lap)
        speed = abs(np.sin(swing))
        length = lap * (0.08 + 0.02 * peak + 0.05 * slow) * f.knob["trail"] * (1 if much == 1 else 0.5)
        tail = np.clip(1 - ago / length, 0, 1)
        if slow > 0.4 or not solo and peak < 0.3 and scene % 2:  # a sequence photo: frozen frames, no blur
            tail = pipe["frame"] * np.clip(1.15 - ago / (0.55 * lap), 0, 1)
        tail = tail * (1 - hush) * sides * much * show
        # a new colour for every run across, and what he laid on the last one keeps its own
        this = int((swing + 1e-6) // np.pi)
        old = ago > (swing - this * np.pi) * lap / TAU
        for ago_run, where in ((0, ~old), (1, old)):
            floats = ("cyan", "pink")[(this - ago_run) % 2]  # slow motion keeps to two colours
            _add(rgb, c[floats if slow > 0.4 else CANS[(this - ago_run + (2 if much < 1 else 0)) % 4]], tail * where * (0.5 + 0.4 * h.level))
        ink = CANS[(this + (2 if much < 1 else 0)) % 4]
        spot = tall * np.cos(swing)
        spot += (np.sign(spot or 1) * LIP - spot) * hush
        # a hard little plank, and every chord stretches it
        plank = (0.045 + 0.03 * speed + 0.03 * peak) * (0.45 + 0.85 * h.level) * f.size
        deck = np.clip(1 + (plank - np.abs(pipe["p"] - spot)) * 50, 0, 1)
        _add(rgb, c["chalk"], deck * sides * much * show * (0.95 + 0.35 * h.level))
        # hanging at the lip he spins, and the lacing in those corners goes round with him
        hang = np.clip((abs(spot) - 0.80) * 6, 0, 1) * (1 - 0.5 * speed)
        if hang > 0.02:
            spin = np.cos(v["turn"] * 2 - TAU * (0.5 * v["roll"] + v["hang"])) > 0.25
            _add(rgb, c["cyan" if slow > 0.5 else ink], spin * g.corner * pipe["lip"] * (pipe["side"] * spot > 0)
                 * hang * sides * much * show * 0.95)
    if not (decked or rival or solo or slow > 0.4) and hush < 0.5:
        # his echo on the other side of the pipe: half a beat late, or in a chorus coming the other way
        late = tall * np.cos(phase - TAU * 0.5 / lap + (np.pi if peak > 0.3 else 0))
        here = np.clip(1 + (0.05 + 0.05 * peak - np.abs(pipe["p"] - late)) * 50, 0, 1)
        half = 1 - pipe["half"] if scene % 2 else pipe["half"]
        _add(rgb, c[CANS[(int(phase // np.pi) + 2) % 4]], here * half * show * 0.95)
    # two boards slap hands as they cross the flat
    v["five"] *= np.exp(-beats / 0.4)
    if rival and not decked and int((phase - np.pi / 2) // np.pi) != int((phase - np.pi / 2 - TAU * beats / lap) // np.pi):
        v["five"] = 1.0
    if v["five"] > 0.02:
        _add(rgb, c["chalk"], pipe["flat"] * np.clip(1.3 - pipe["far"] * 4, 0, 1) * v["five"])
    f.light("drop in", c["pink"], 0.3 + 0.7 * hush)
    f.light("stall", c["cyan"], 0.3 + 0.7 * hush)
