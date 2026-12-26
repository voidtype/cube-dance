"""A red drawing toy with two knobs. One silver line, never lifted, sets off from the same front corner and
turns square on every beat, up a post, along the roof, down again, while the knobs in the two bottom corners spin.
Every sixteen beats somebody shakes it: the whole picture lets go as silver dust, falls down the front and piles
up on the floor, where the bass tips it from side to side, and the line starts again. The drop is the biggest
shake. After that the line draws mirrored pairs, a skyline of towers that jumps a building a beat, and square
frames that shoot off backwards. For the last drop it's the other way round: silver everywhere, a black line cut through it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Start Again", "artist": "Nu:Logic, S.P.Y", "bpm": 175, "seconds": 341}
SWATCHES = {"toy": "#ff0a18", "silver": "#c6d2e6", "white": "#ffffff", "dust": "#8494b8", "window": "#ffb030"}
ONE = [[1, 3, 7, 5, 1, 0, 2, 6, 4, 5]]  # corners: 1 and 3 are front left, 5 and 7 front right
TWO = [[1, 5, 7, 3, 1, 0, 4, 6, 2], [5, 1, 3, 7, 5, 4, 0, 2, 6]]
PAIR = [[1, 3, 7, 6, 4], [5, 7, 3, 2, 0]]


def _drawing(cube, lines):
    """For every light, how many edges the line has gone when it gets there."""
    when = np.full(cube.n, 99.0, np.float32)
    for line in lines:
        for i, (a, b) in enumerate(zip(line, line[1:])):
            idx, along = cube.route(a, b)
            when[idx] = np.minimum(when[idx], i + along)
    return when


def at_run(cube):
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    return run


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    dials = []
    for cx in (-1.2, 1.2):
        near = np.flatnonzero((np.abs(x - cx) < 0.36) & (y < -0.84) & (z > 0.84))
        dials.append((near, np.arctan2(y[near] + 1.2, x[near] - cx).astype(np.float32)))
    return {"hero": Hero("lead", 280, 900), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "plans": [_drawing(cube, p) for p in (ONE, TWO, PAIR)],
            "clump": cube.rng.random(997).astype(np.float32)[(np.floor((x + y + z + 4) * 13).astype(int) + at_run(cube) * 53) % 997],
            "fine": (cube.normals[:, 2] > 0.5) & (z > 0.9), "front": (z > 0.95).astype(np.float32),
            "towers": cube.rng.random(64).astype(np.float32), "dials": dials, "turns": [0.0, 0.0],
            "head": 0.0, "goal": 0.0, "count": 0, "plan": 0, "fell": 99.0, "knock": 0.0, "side": 1, "bang": 0.0,
            "tilt": 0.0, "roll": 0.0, "ring": 9.0, "loud": 0.0, "note": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = float(f.dt / s.span)
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(head=0.0, goal=0.0, count=0, fell=99.0, knock=0.0, bang=0.0, ring=9.0)
    alive = float(min(1.0, 3 * f.energy))
    storm, drive = float(s.storm), float(s.drive)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0
    going = drive > 0.45
    act = (s.scene + (2 if s.drops >= 3 else 0)) % 4 if storm > 0.5 else 0
    inside_out = storm > 0.5 and s.drops >= 2 and s.scene % 4 == 0

    # --- shake it, and start again from the same corner ----------------------------------------
    st["count"] += ear.beat
    every = 16 if storm > 0.5 else 32
    if s.drop or ear.beat and going and st["count"] >= every:
        st.update(head=0.0, goal=0.0, count=0, fell=0.0)
        st["plan"] = 2 if act == 1 else (st["plan"] + 1) % 2
    st["fell"] = min(99.0, st["fell"] + beats)
    if ear.beat and going:  # a square turn on every beat, or every other one before the drop
        st["goal"] += 1.0 if storm > 0.5 else 0.5
    if not going:
        st["goal"] += 0.035 * beats + (0.10 if h.note else 0.0)
        if st["goal"] > 5.5:
            st.update(head=0.0, goal=0.0, fell=0.0, count=0)
    was = st["head"]
    st["head"] += (st["goal"] - st["head"]) * (1 - float(np.exp(-beats * (5 if going else 1.5))))
    moved = st["head"] - was
    st["turns"][int(st["head"]) % 2] += 5.0 * max(0.0, moved)

    if ear.beat:
        st["bang"] = 1.0
        if st["count"] % 2 == 0:
            st["ring"] = 0.0
    st["bang"] *= float(np.exp(-beats / 0.55))
    st["ring"] += beats
    if ear.snap:
        st["knock"], st["side"] = 1.0, -st["side"]
    st["knock"] *= float(np.exp(-beats / 0.6))
    if h.note:
        st["note"] = 1.0
    st["note"] *= float(np.exp(-beats / 0.8))
    st["roll"] += beats

    # --- the toy: a thin red surround ------------------------------------------------------------
    red = 0.24 + 0.16 * drive + 0.25 * (1 - drive) * float(h.level)
    rgb += c["toy"] * (st["fine"] * (red * alive * (1 - 0.6 * hold)))[:, None]

    # --- the picture ---------------------------------------------------------------------------
    when, head = st["plans"][st["plan"]], st["head"]
    age = head - when
    drawn = np.clip(age * 14, 0, 1)
    fresh = np.clip(3.2 - age * 1.25, 0, 1) * drawn  # about two and a half edges of line, then the toy's red again
    ink = fresh * (0.50 + 0.35 * storm) + drawn * st["fine"] * 0.07
    if inside_out:
        plate = st["front"] * (0.50 + 0.16 * ear.rumble)
        cut = np.clip(np.clip(1.6 - age / 2.2, 0, 1) * drawn * 1.6, 0, 1)
        ink = plate * (1 - cut) + 0.55 * fresh * (1 - st["front"])
        rgb += c["toy"] * (cut * st["fine"] * 0.35)[:, None]
    if storm > 0.5 and act == 2:
        # A skyline going past, one tower further on every beat. A post shows the tower that's behind it.
        step = st["roll"] // 1 + min(1.0, (st["roll"] % 1) * 5)
        place = np.floor((x + 1.31) * 2.3 + step).astype(int)
        tall = -1.25 + 2.7 * st["towers"][place % 64]
        body = (y < tall) * st["front"]
        roof = (np.abs(y - tall) < 0.13) * st["front"]
        panes = (np.sin(y * 21) > 0.35) & (np.sin(x * 21 + z * 9) > -0.2)
        ink = 0.22 * body + 0.95 * roof + 0.25 * fresh * (1 - st["front"])
        rgb += c["window"] * (body * panes * (0.45 + 0.4 * st["note"]))[:, None]
    ink *= alive * (0.75 + 0.25 * drive) * (1 - 0.75 * hold)
    keep = 1 - np.clip(ink * 2, 0, 1)
    rgb *= keep[:, None]
    rgb += c["silver"] * ink[:, None]
    if storm > 0.5 and act == 3 and st["ring"] < 2.2:  # square frames leave the front and fly off backwards
        edge = np.abs(z - (1.25 - 1.35 * st["ring"])) < 0.20
        rgb += c["white"] * (edge * (0.75 - 0.25 * st["ring"]) * alive)[:, None]
    # The snare knocks the toy on one side, then the other
    hit = np.clip((x * st["side"] - 0.55) * 6, 0, 1) * (0.4 + 0.6 * st["front"]) * (y > -0.8)
    rgb += c["silver"] * (hit * (st["knock"] * drive * alive * (0.20 + 0.35 * storm) * (1 - hold)))[:, None]

    # --- dust: it falls when it's shaken, and the bass tips the heap ------------------------------
    st["tilt"] = 0.35 * float(np.sin(st["roll"] * np.pi / 4))
    if drive > 0.2:
        heap = -1.32 + (0.22 + 0.75 * float(ear.rumble) * (0.5 + 0.5 * storm)) * (1 - hold) + st["tilt"] * x
        grit = 0.35 + 0.65 * (st["clump"] > 0.45)
        rgb += c["dust"] * ((y < heap) * grit * (0.55 * drive * alive))[:, None]
    if st["fell"] < 5:
        t = st["fell"]
        top = 1.5 - 0.72 * t + 0.5 * (at.lane - 0.5)
        thin = st["clump"] > 0.35 + 0.12 * t
        glow = (0.95 if storm > 0.5 else 0.45) * (1 - t / 5) * (0.35 + 0.65 * st["front"])
        rgb += c["silver"] * ((y < top) * thin * glow * alive)[:, None]
    rgb *= float(s.light)

    # --- the pen and the two knobs: the riff is in the hand that turns them ------------------------
    lamp = float(s.hero_light) * alive
    if not (act == 2 and storm > 0.5):
        pen = np.clip(1.5 - np.abs(age) / (0.07 + 0.07 * st["note"]), 0, 1)
        rgb += c["white"] * (pen * lamp * (0.6 + 0.6 * float(h.level)))[:, None]
    for k, (near, angle) in enumerate(st["dials"]):
        half = np.cos(angle - st["turns"][k] - 0.25 * st["roll"]) > 0
        rgb[near] = (c["white"] * (half * (0.45 + 0.55 * st["note"]))[:, None]
                     + c["toy"] * (~half * 0.45)[:, None]) * lamp * (1 - 0.5 * hold)
