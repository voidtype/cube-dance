"""Stubby carrots that won't come up. A feathery green tuft pokes out of the top of a front post and gets
yanked on every kick, then a second on the other post, while the ground, brown clods packed into the frame,
bulges and holds on. Each stab of the riff whips one tuft's leaves out along the rails and sends a hot ring
down its root. In a breakdown the carrots glow underground and pale root hairs creep along the floor to meet.
The drop tears both out through the roof, short fat orange cones that leave carrot-shaped holes, and four
beats later they crash back down, tip first. After that they're loose: hopping round the corners, seesawing
on the two front posts, or jumping in a row, and every snare throws dirt. Before the next drop the ground
swallows them again. That one pulls up the whole row one by one, and the last pulls all four at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stubby - Original Mix", "artist": "Tyler Michaud/Mat Zo", "bpm": 128, "seconds": 472}
SWATCHES = {"root": "#ff5a00", "shoulder": "#ff9a1c", "leaf": "#2fd01a", "tip": "#c9ff4a",
            "soil": "#7a3208", "hair": "#ffd9a0"}
KNOBS = {"soil": Knob(1.0, 0, 1.6), "leaves": Knob(1.0, 0, 1.5)}
PADS = {"yank": Pad("fire", "leaf"), "loose": Pad("hold", "root")}
LONG = 1.75      # tip to shoulder
GROUND = 0.62    # where the soil stops
HOME = 1.14      # the carrots stand this far out, on the posts
ROUND = ((HOME, HOME), (-HOME, HOME), (-HOME, -HOME), (HOME, -HOME))   # the first two are at the front
PLANTED = GROUND - LONG
H = np.arange(125) / 100                                   # a carrot's outline, from its tip up
ROOF = np.sqrt(np.clip((1.16 - H) / 0.16, 0, 1))           # a round shoulder
THIN = (0.16 * ROOF).astype(np.float32)
WIDE = (1.15 * np.clip(H, 0, 1) ** 1.3 * ROOF).astype(np.float32)


def about(st, spot):
    """Distance from a carrot's axis, the longer way along the rails, and whether that's the front rail."""
    if spot in st["known"]:
        return st["known"][spot]
    a, b = np.abs(st["x"] - spot[0]), np.abs(st["z"] - spot[1])
    return np.sqrt(a * a + b * b), np.maximum(a, b), a > b


def setup(cube):
    p = cube.xyz
    cell = np.floor((p + 2) / 0.17).astype(int)
    clod = np.sin(cell @ np.array([12.9898, 78.233, 37.719])) * 43758.5453 % 1.0
    st = {"hero": Hero("stab", 200, 1100), "score": Score(), "known": {},
          "x": p[:, 0].astype(np.float32), "y": p[:, 1].astype(np.float32), "z": p[:, 2].astype(np.float32),
          "clod": clod.astype(np.float32), "tug": 0.0, "speed": 0.0, "loose": 0.0, "whip": 0.0, "side": 1,
          "ring": 9.0, "hops": 0.0, "waves": [], "dirt": 9.0, "sway": 0.0, "grow": 0.0, "crash": False}
    st["known"] = {spot: about(st, spot) for spot in ROUND}
    # along the floor or the roof from the nearer front corner
    st["creep"] = (np.abs(np.abs(st["x"]) - HOME) + np.abs(st["z"] - HOME)).astype(np.float32)
    return st


def carrot(st, spot, tip, fat=1.0):
    """How much each light is in a carrot whose tip is at that height, and how far up it."""
    h = (st["y"] - tip) / LONG
    i = np.clip(h * 100, 0, 124).astype(np.intp)
    body = np.clip((THIN[i] + fat * WIDE[i] - about(st, spot)[0]) * 33, 0, 1) * (h > 0)
    return body, h


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    y, clod = st["y"], st["clod"]
    if f.discontinuity:
        st["waves"].clear()
        st.update(loose=0.0, tug=0.0, speed=0.0, grow=0.0, ring=9.0, dirt=9.0)
    alive = float(min(1.0, 3 * f.energy))
    thump, drive = float(ear.thump), float(s.drive)
    way = 0 if f.freeze else 1

    swallowed = s.togo < 16 and s.since > 24                       # the ground takes them back before a drop
    out = s.since < 24 or s.storm > 0.42 and s.drops > 0 and not swallowed or f.pad["loose"].held
    st["loose"] = 1.0 if out else 0.0 if swallowed else st["loose"] * float(np.exp(-beats))
    loose = st["loose"] > 0.5
    if s.drop:
        st["hops"], st["dirt"], st["crash"] = 0.0, 0.0, False
        st["waves"] = [[0.0, 0], [0.0, 1]]
    # The yank: a spring the kick stretches and the ground pulls back
    if (ear.beat and drive > 0.4) or f.pad["yank"].pressed:
        st["speed"] += 1.8
        if not s.drop:
            st["waves"] = st["waves"][-2:] + [[0.0, 0], [0.0, 1]]
    if ear.snap and drive > 0.4 and st["dirt"] > 0.8:
        st["dirt"] = 0.0
    st["speed"] += (-60 * st["tug"] - 9 * st["speed"]) * min(beats * 0.45, 0.05)
    st["tug"] = float(np.clip(st["tug"] + st["speed"] * beats * 0.9, -0.08, 0.45))
    st["sway"] += beats * way * 0.12
    st["ring"] += beats * 1.5
    st["dirt"] += beats
    st["whip"] *= float(np.exp(-beats / 0.45))
    if h.note:
        st["whip"], st["side"], st["ring"] = 0.85, -st["side"], 0.0
    st["grow"] = min(1.0, st["grow"] + beats / 40) if s.calm > 2 else st["grow"] * float(np.exp(-beats / 2))
    grow, night = st["grow"], 1 - drive
    sway = float(0.10 * np.sin(6.283 * st["sway"]))

    # Where the carrots are: (spot, tip, fatness)
    t, fresh = s.since, s.since < 8
    if not loose:                                    # planted, and staying that way
        both = s.opened >= 24 or s.drops > 0 or s.calm > 8
        tip = PLANTED - 0.05 + st["tug"]
        carrots = [(ROUND[i], tip, 1.0) for i in range(2 if both else 1)]
    elif fresh:                                      # the drop: out through the roof, then back down, tip first
        kind = 1 if s.drops < 2 else 2 + s.drops % 2
        carrots = []
        for i in range(2 if kind == 1 else 4):
            u = t - (i * 0.5 if kind == 2 else 0.0)
            if u < 0:
                tip = PLANTED + 0.12
            elif t < 4:
                tip = PLANTED + 0.55 + 0.35 * min(1, u * 5) + 0.16 * u + 0.12 * thump
            else:
                tip = -1.3 + 1.1 * max(0.0, 1 - (t - 4) * 5) + 0.18 * thump
            carrots.append((ROUND[i], tip, 0.85 if kind == 1 else 0.7))
        if t >= 4 and not st["crash"]:
            st["crash"], st["dirt"] = True, 0.0
    else:                                            # loose
        st["hops"] += beats * way * 0.5
        n, part = int(st["hops"]), st["hops"] % 1.0
        go = min(1.0, max(0.0, (part - 0.35) / 0.65))
        scene = (s.scene + s.drops - 1) % 3
        if scene == 0:                               # two, hopping round the corners, one always at the front
            carrots = []
            for j in (0, 2):
                a, b = ROUND[(n + j) % 4], ROUND[(n + j + 1) % 4]
                spot = a if go == 0 else (a[0] + (b[0] - a[0]) * go, a[1] + (b[1] - a[1]) * go)
                carrots.append((spot, -1.25 + 5.0 * go * (1 - go), 0.75))
        elif scene == 1:                             # the front posts seesaw, the back ones the other way
            e = min(1.0, part * 3)
            lift = 0.5 - 0.5 * float(np.cos(np.pi * (n % 2 + e)))
            carrots = [(ROUND[i], -1.3 + 1.3 * (lift if i % 2 else 1 - lift), 0.6) for i in range(4)]
        else:                                        # a row, left and right jumping in turn, one a beat
            who, u = int(st["hops"] * 2) % 2, st["hops"] * 2 % 1.0
            jump = 1.3 * float(np.sin(np.pi * u))
            carrots = [(ROUND[i], -1.45 + (jump if i % 2 == who else 0.0), 0.5) for i in range(4)]

    # The soil: clods with gaps between. It bulges on the kick, and a snare throws it up the frame
    hump = np.zeros_like(y)
    for w in st["waves"]:
        w[0] += beats
        if w[0] < 1.5:
            far = st["known"][ROUND[w[1]]][0]
            hump = np.maximum(hump, np.clip(1 - np.abs(far - 2.4 * w[0]) * 4.5, 0, 1) * (1 - w[0] / 1.5))
    build = min(1.0, max(0.25, s.togo / 12)) if s.since > 24 else 1.0         # thins out before a drop
    packed = (0.20 + 0.09 * drive + 0.06 * (loose and fresh)) * build
    top = (-0.35 if loose and not fresh else GROUND) + 0.35 * hump
    soil = (y < top) * ((clod < packed) * (0.42 + 0.9 * clod) + (hump > 0.08) * (clod < 0.6) * hump * 1.1)
    soil *= 0.55 + 0.45 * drive + 0.35 * float(ear.rumble)
    if st["dirt"] < 1.6:                             # flung up with a hard front, then falling back
        u, tall = st["dirt"] / 1.6, 2.5 if fresh else 1.7
        high = -1.2 + tall * 4 * u * (1 - u)
        soil = np.maximum(soil, (np.abs(y - high) < 0.32) * (clod > 0.50) * (1.5 - 0.8 * u))

    root, gold, hot, leaf, tips = (np.zeros_like(y) for _ in range(5))
    lead = 1.1 - st["ring"]
    for j, (spot, tip, fat) in enumerate(carrots):
        body, up = carrot(st, spot, tip, fat)
        soil *= 1 - body
        if fresh and loose and t < 4:                # the hole it left
            soil *= 1 - carrot(st, spot, PLANTED)[0]
        if not loose:                                # only the crown is out, and at night the rest glows below
            shown = np.clip((y - GROUND + 0.22) * 33, 0, 1)
            glow = np.clip((grow * 1.25 - up) * 12, 0, 1) * (night * 0.75) * ((up * 9) % 1 < 0.6)
            body = body * np.maximum(shown, glow)
        body *= (up * 7) % 1 > 0.27                                           # a carrot's dark creases
        root = np.maximum(root, body)
        gold = np.maximum(gold, body * np.clip(up * 1.5 - 0.7, 0, 1))
        if j % 2 == (st["side"] < 0) or len(carrots) == 1:
            hot = np.maximum(hot, body * np.clip(1 - np.abs(up - lead) * 9, 0, 1))
        crown = tip + LONG
        if crown < 1.27:                             # the tuft: slanted barbs, bright at their ends
            _, d, front = about(st, spot)
            mine = st["whip"] if j % 2 == (st["side"] < 0) or len(carrots) == 1 else 0.0
            reach = 0.55 + mine + np.where(front, sway, -sway)
            over = y - crown
            on = (over > 0) * (d < 0.12 + reach * np.clip(over * 3, 0, 1))
            leaf = np.maximum(leaf, on * ((d + 0.55 * y) * 7.5 % 1 < 0.62))
            tips = np.maximum(tips, on * np.clip(1 - (reach - d) * 5.5, 0, 1) * (0.35 + 1.6 * mine))
    if loose and fresh:                              # leaves dragged through the roof streak along the top
        r = t % 4 * 2.6 - st["creep"]
        leaf = np.maximum(leaf, (y > 1.2) * (1 - root) * np.clip(r * 9, 0, 1) * np.clip(1 - r / 3, 0, 1)
                          * ((st["creep"] * 5) % 1 < 0.65))
    hair = np.zeros_like(y)
    if grow > 0.02 and not loose:                    # root hairs feel their way along the floor
        r = 3.6 * grow - st["creep"]
        hair = (y < -1.05) * (r > 0) * np.clip(1 - r / 0.9, 0.15, 1) * night * 0.7

    world, star = alive * float(s.light), alive * float(s.hero_light)
    power = star * (0.75 + 0.25 * thump)
    green = star * float(k["leaves"]) * 0.9
    amounts = np.stack((soil * (world * float(k["soil"])), root * power, gold * power, leaf * green, tips * green,
                        hot * (power * 0.8) + hair * world), 1).astype(np.float32)
    paint = np.stack((c["soil"], c["root"], c["shoulder"] - c["root"], c["leaf"], c["tip"], c["hair"]))
    rgb += amounts @ paint.astype(np.float32)
    f.light("yank", c["leaf"], 0.3 + 0.7 * thump)
