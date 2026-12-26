"""Keep the front, gut the rest. A plum brick terrace face stands alone on the front of the cube, course by
course, with a row of arched windows that show only night. Raking steel props flash in its corners on the snare.
Behind it the old house is torn out a floor at a time, every kick knocking out a puff of buff dust.

The drop shoves a block of ice-green glass in from the back in one hard push, and the arches light up gold from
inside. From then on every kick is another shove, back to front, that lands on the brick, and every snare throws
the arches open. Later scenes run lifts up the glass, swap brick and glass, and drop the block in from above.
In the breakdown only the shell is left, with somebody carrying a lamp from window to window.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rework", "artist": "Culture Shock/Brookes Brothers", "bpm": 174, "seconds": 332}
SWATCHES = {"plum": "#a3154f", "buff": "#e09a4a", "ice": "#4dffc0", "gold": "#ffb02e", "steel": "#e4ecff",
            "night": "#1838d0"}
STOREYS = 6
# The twelve windows round the front, clockwise from the bottom left, as (across, up)
WINDOWS = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0)]


def setup(cube):
    x, y, z = cube.xyz.T
    u, v = (x + 1.35) / 2.7, (y + 1.35) / 2.7
    face = z > 1.0
    course = np.floor(v * 16).astype(int)
    across = u * 8 + 0.5 * (course % 2)
    tone = cube.rng.random((20, 12))[course, np.floor(across).astype(int)]
    brick = face * ((v * 16 % 1) > 0.2) * ((across % 1) > 0.12) * (0.45 + 0.55 * tone)
    # Arches: four across and four up, centred so that the frame runs through the middle of them
    iu, iv = np.clip(np.floor(u * 3 + 0.5), 0, 3).astype(int), np.clip(np.floor(v * 3 + 0.5), 0, 3).astype(int)
    cu, cv = ((u * 3 + 0.5) % 1 - 0.5) * 2, (v * 3 + 0.5) % 1
    arch = 0.55 + 0.33 * np.sqrt(np.clip(1 - np.square(cu / 0.6), 0, 1))
    opening = face & (np.abs(cu) < 0.6) & (cv > 0.1) & (cv < arch)
    number = np.zeros((4, 4), int)
    for i, (a, b) in enumerate(WINDOWS):
        number[a, b] = i
    p = np.abs(cube.xyz)
    axis = p.argmin(axis=1)  # the way each edge runs
    along = (np.take_along_axis(cube.xyz, axis[:, None], 1)[:, 0] + 1.35) / 2.7
    back = ~face
    return {
        "hero": Hero("stab"), "score": Score(), "at": Place(cube),
        "v": v, "z": z, "x": x, "face": face, "back": back, "brick": (brick * ~opening).astype(np.float32),
        "opening": opening, "window": number[iu, iv], "along": along,
        "pane": back * ((along * 9 % 1) < 0.26), "storey": np.minimum((v * STOREYS).astype(int), STOREYS - 1),
        "props": face & np.asarray(cube.diagonals), "grain": cube.rng.random(cube.n),
        "kick": 9.0, "snare": 9.0, "torn": 0, "kicks": 0, "snares": 0, "built": 0.0, "arrived": 99.0, "arrivals": 0,
        "rest": 0.0, "lamps": np.zeros(12), "left": np.array([a < 2 for a, b in WINDOWS]), "low": np.array([b < 2 for a, b in WINDOWS]),
        "walker": 0, "dust": 0.0, "work": 0.0,
    }


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(kick=9.0, snare=9.0, arrived=99.0, rest=0.0, built=0.0, torn=0)
        q["lamps"][:] = 0
    for name in ("kick", "snare", "arrived"):
        q[name] += beats
    v, z, drive = q["v"], q["z"], s.drive
    alive = min(1.0, 3 * f.energy)

    # --- what's heard: one kick and one snare, however busy the break is
    if (ear.kick and q["kick"] > 0.8 or ear.beat and q["kick"] > 2.4) and drive > 0.3:
        q["kick"], q["kicks"] = 0.0, q["kicks"] + 1
    elif (ear.snap and q["snare"] > 1.4 or ear.beat and q["snare"] > 2.4) and drive > 0.3 and q["kick"] > 0.4:
        q["snare"], q["snares"] = 0.0, q["snares"] + 1
    q["rest"] = q["rest"] + beats if drive < 0.5 else q["rest"]
    back_again = q["arrivals"] > 0 and q["rest"] > 40 and drive > 0.85 and ear.beat and s.togo > 60
    if s.drop or back_again:
        q["arrived"], q["rest"] = 0.0, 0.0
        q["arrivals"] += 1
    if q["arrivals"] and drive > 0.6:
        q["built"] += (1 - q["built"]) * (1 - np.exp(-beats / 0.5))
    else:
        q["built"] *= np.exp(-beats / 4)
    built = q["built"]
    thump, crack = np.exp(-q["kick"] / 0.45), np.exp(-q["snare"] / 0.55)
    hold = np.clip(s.togo / 8, 0, 1) if s.togo < 8 else 1.0  # the site goes quiet before the drop
    scene = int(q["arrived"] // 32) % 4 if q["arrivals"] else 0
    swap = scene == 2 and built > 0.3
    second = q["arrivals"] >= 2

    # --- the face that was kept: each kick runs up its courses
    climb = np.clip(1.4 - np.abs(v - (q["kick"] * 1.25)) / (0.11 + 0.08 * built), 0, 1) * (q["kick"] < 1.0) * drive
    wall = q["brick"] * (0.36 - 0.25 * built + (0.85 + 0.35 * built) * climb) * alive * (0.35 + 0.65 * hold)
    rgb += (c["ice"] if swap else c["plum"]) * wall[:, None]
    rgb += c["steel"] * (q["props"] * crack * drive * 0.75 * (1 - built))[:, None]

    # --- the old house behind it: kicks take out one floor at a time
    old = (1 - built) * drive * alive * hold
    if old > 0.02:
        q["work"] += beats * (drive > 0.6)
        torn = int(q["work"] // 28) % (STOREYS + 1)
        level = STOREYS - 1 - torn
        standing = q["back"] * (q["storey"] < level) * ((q["along"] * 18 % 1) < 0.5)
        rgb += c["buff"] * (standing * 0.20 * old)[:, None]
        at = (max(level, 0) + 0.5) / STOREYS
        size = 0.07 + 0.30 * min(q["kick"], 1.5)
        puff = np.clip((size - np.abs(v - at + 0.12 * q["kick"])) * 12, 0, 1) * (q["grain"] > 0.25 + 0.4 * min(q["kick"], 1.5))
        rgb += c["buff"] * (q["back"] * puff * thump * old * 1.1)[:, None]
        # and rubble falls behind the face
        fall = (v + q["dust"] + q["grain"] * 0.25) * 2 % 1
        rgb += c["buff"] * (q["back"] * (fall < 0.16) * (v < at) * 0.5 * old)[:, None]
    q["dust"] += beats * (0.05 + 0.25 * drive)

    # --- the new block
    if built > 0.02:
        new = c["gold"] if swap else c["ice"]
        # it slides in once, from behind or, the second time, from above
        way = -(v * 2.7 - 1.35) if second else z
        push = -1.5 + 2.9 * (1 - (1 - min(q["arrived"] / 0.9, 1.0)) ** 2)
        there = way < push
        if scene == 1:  # lifts: every storey's panes run the other way from the last
            turn = np.where(q["storey"] % 2, 1, -1) * q["dust"] * 2.5
            panes = q["back"] * (((q["along"] * 4 + turn) % 1) < 0.28)
        else:
            panes = q["pane"]
        rgb += new * (panes * there * built * hold * alive * (0.20 + 0.35 * ear.rumble))[:, None]
        # every kick is another shove, and it lands on the front
        front = -1.5 + 3.1 * min(q["kick"] / 0.75, 1.3)
        gap = front - (z if (scene % 2 == 0) != second else -(v * 2.7 - 1.35))
        shove = (gap > 0) * np.clip(1 - gap / 0.6, 0, 1)
        rgb += new * (shove * built * drive * hold * 1.1)[:, None]
        first = np.exp(-q["arrived"] / 1.2)
        rgb += c["ice"] * (there * q["back"] * first * 0.55)[:, None]

    rgb *= (1 - 0.35 * h.shine * (drive < 0.5)) * s.light

    # --- the windows, last
    q["lamps"] *= np.exp(-beats / (0.8 if drive > 0.5 else 2.5))
    if h.note:  # somebody carries the lamp on to the next window
        q["walker"] = (q["walker"] + 1) % 12
        q["lamps"][q["walker"]] = 1.0
        if drive > 0.5:
            q["lamps"][(q["walker"] + 6) % 12] = 1.0
    # each snare throws half of the arches open: left or right, top or bottom, every other one, or a run going round
    n = np.arange(12)
    side = (q["left"], q["low"], n % 2 == 0, (n - 3 * q["snares"]) % 12 < 6)[scene]
    open_now = side if scene == 3 or q["snares"] % 2 else ~side
    glow = built * (0.06 + 1.05 * crack * open_now) + 1.1 * np.exp(-q["arrived"] / 1.5) * (q["arrived"] < 12)
    lamp = np.maximum(q["lamps"] * (0.8 if built > 0.3 else 1.0), glow * hold)
    shut = c["night"] * ((1 - built) * alive * (0.13 + 0.40 * crack * drive) * hold)
    light = np.minimum(lamp, 1.2)[q["window"]] * q["opening"] * s.hero_light
    rgb *= (1 - q["opening"] * np.minimum(1, 2 * light))[:, None]
    rgb += shut * (q["opening"] * s.light)[:, None]
    rgb += (c["ice"] * 0.6 + c["steel"] * 0.4 if swap else c["gold"]) * light[:, None]
