"""A funk switchboard. The eight corners are big coloured buttons and one cream finger slides along the
frame between them: it slides on one beat and pushes on the next. A push never lights its own neighbourhood
for long, it switches on a machine somewhere else in the button's colour (a VU needle, a marquee, a tilted
record, faders, a tumbling die, a searchlight, level meters, a bouncing ball), and the oldest machine clicks off.

Intro: a dark board, the finger, and faint collars on the three buttons it could slide to next.
Voice (the hero): it is the electricity. Each sung note pushes cream current out of the pushed button and
knocks a packet loose that runs on round the frame. The machines dim for it.
Drop: a beat with only the finger, then the master switch is thrown: a hard-sided half of the cube in
mustard, and the block clunks across the frame a beat at a time. Then the machines start.
Every eight bars the fuse goes and the power is thrown another way (corner to corner, both ends at once,
floor to roof, side to side) into a board with its own two colours and its own machines: solo, night shift,
short circuit, loose wires, party line, the big two, loose machines, everything with two fingers.
The two boards with a second finger blow again half way and are thrown back from the opposite corner.
A quiet part runs on one searchlight. The outro starts with every button lit and the finger switches them off.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Turns Me On", "artist": "Big Boi/Sleepy Brown/Joi", "bpm": 107.37, "seconds": 183}
SWATCHES = {"tangerine": "#ff5a00", "pink": "#ff0f6a", "mustard": "#ffb400", "teal": "#00c8a0",
            "grape": "#6a1cff", "cream": "#ffe9c4"}
KNOBS = {"machines": Knob(1.0, 0.2, 1.3), "voice": Knob(1.0, 0, 1.4)}
PADS = {"master": Pad("fire", "mustard"), "fuse": Pad("hold", "grape")}
PAINT = ("tangerine", "teal", "pink", "mustard", "grape", "tangerine", "teal", "pink")
# Each board: its two button colours, the colour where machines overlap, the throw's first colour,
# the machines it has, how many run at once
BOARDS = (("tangerine", "teal", "cream", "mustard", (0, 1, 2, 3, 4, 5, 6, 7), 2),
          ("grape", "teal", "cream", "teal", (0, 6), 1),
          ("pink", "mustard", "teal", "mustard", (3, 7, 4), 2),
          ("teal", "tangerine", "cream", "teal", (), 0),
          ("pink", "tangerine", "mustard", "mustard", (2, 1, 7, 0, 3), 3),
          ("mustard", "grape", "pink", "mustard", (2, 4), 2),
          ("teal", "pink", "mustard", "pink", (5, 7), 1),
          (None, None, "cream", "mustard", (0, 1, 2, 3, 4, 5, 6, 7), 3))
QUIET = ("grape", "grape", "grape", "grape", (5,), 1)
WALKS = ((4, 2, 4, 1, 4, 2, 4, 1), (1, 4, 1, 2, 1, 4, 1, 2), (2, 1, 2, 4, 2, 1, 2, 4))  # each visits all eight


def setup(cube):
    at, home = Place(cube), np.asarray(cube.corner_xyz)
    gap = np.abs(cube.xyz[:, None] - home[None]).astype(np.float32)
    return {"hero": Hero("voice", 330, 1000), "score": Score(fade=False), "at": at, "home": home, "xyz": cube.xyz.astype(np.float32),
            "far": (gap.sum(2) / 2.6).T.copy(), "big": gap.max(2).T.copy(),   # cable length from each button, in edges
            "collar": ((gap.max(2) < 0.31) & (gap.max(2) > 0.24)).T.astype(np.float32),
            "cables": [[cube.route(c, c ^ b) for b in (4, 2, 1)] for c in range(8)],
            "here": 0, "next": 4, "slide": 1.0, "step": 0, "idle": 0.0, "push": 9.0, "on": [], "cable": 0,
            "surge": 99.0, "scene": 0, "count": 0, "live": False, "way": 0, "ebb": "", "off": set(), "dots": [], "sung": 0.0, "master": 0, "board": 0, "turn": 0.0, "hop": 0.0, "hops": 0, "swing": 0.0, "last": 0.0}


def machine(k, s, f, ear):
    """What button k switches on: how bright each light is."""
    xyz, g = s["xyz"], s["at"]
    ease = 1 - (1 - min(1.0, s["hop"] * 1.8)) ** 3      # everything mechanical moves in clicks
    clicks = s["hops"] - 1 + ease
    if k == 0:    # VU needle: a sheet hinged on the floor, thrown over by the bass
        p = xyz - np.array([0, -1.3, 0])
        lean = 1.05 - 2.1 * s["swing"]
        return inside(np.maximum(np.abs(p[:, 0] * np.cos(lean) + p[:, 1] * np.sin(lean)) - 0.18, -p[:, 1] - 0.1))
    if k == 1:    # marquee bulbs, on the half of the top and bottom that is having its turn
        half = (g.around - clicks * 0.125) % 1 < 0.5
        lane = (g.around * 24 + clicks * 0.5) % 1
        return ((lane < 0.5) & (np.abs(g.y) > 0.8) & half).astype(np.float32)
    if k == 2:    # a record on a tilted spindle
        p = turned(xyz, s["turn"] * np.pi / 4, 0.62)
        return inside(slab(p, 0.15))
    if k == 3:    # faders: two sheets that slide to a new mark on each beat
        marks = np.array([-0.9, 0.5, -0.2, 0.95, 0.1, -0.6])
        a, b = marks[(s["hops"] - 1) % 6], marks[s["hops"] % 6]
        x = a + (b - a) * ease
        return np.maximum(inside(np.abs(xyz[:, 0] - x) - 0.15) * (xyz[:, 2] > 0),
                          inside(np.abs(xyz[:, 0] + x) - 0.15) * (xyz[:, 2] <= 0))
    if k == 4:    # a die that tumbles an eighth at a time
        p = turned(xyz, clicks * np.pi / 4, 0.6, clicks * np.pi / 8)
        return skin(box(p, 1.05, 1.05, 1.05), 0.22)
    if k == 5:    # searchlight from a top corner
        lamp, way = s["home"][(s["master"] ^ 7) | 2], s["turn"] * np.pi / 8
        aim = np.array([1.5 * np.cos(way), -1.3, 1.5 * np.sin(way)]) - lamp      # it walks round the floor
        p = xyz - lamp.astype(np.float32)
        deep = p @ (aim / np.linalg.norm(aim)).astype(np.float32)
        wide = np.sqrt(np.maximum(np.square(p).sum(axis=1) - deep * deep, 0))
        return inside(wide - 0.27 * deep) * (deep > 0.4)
    if k == 6:    # level meters on two far posts, in blocks
        rung = np.floor(g.up * 9) / 9
        return ((g.up * 9 % 1 < 0.7) & g.post & (g.x * g.z > 0) & (rung < 0.15 + 0.85 * s["swing"])).astype(np.float32)
    up = np.abs(np.sin(np.pi * min(1.0, s["hop"])))     # a ball that bounces from side to side
    side = -1 if s["hops"] % 2 else 1
    p = xyz - np.array([side * 1.3 * np.cos(np.pi * min(1.0, s["hop"])), -1.0 + 1.6 * up, 0.9])
    return inside(ball(p, 0.95))


def across(way, st):
    """How far every light is from the switch as the power is thrown, 0 to 3."""
    m, xyz = st["master"], st["xyz"]
    if way == 1:
        return np.minimum(st["far"][m], st["far"][m ^ 7]) * 2
    if way == 2:
        return 1.5 - xyz[:, 1] / 0.88 * (1 if m & 2 else -1)
    if way == 3:
        return 1.5 - xyz[:, 0] / 0.88 * (1 if m & 4 else -1)
    return st["far"][m]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(on=[], dots=[], surge=99.0, board=0, scene=0, count=0, push=9.0, live=False, ebb="", off=set())
    alive = min(1.0, 4 * f.energy)
    started = s.drops > 0 or s.opened > 20 or f.track is not None and s.storm > 0.6
    part = f.track.phrase.kind if f.track and f.track.phrase else ""
    ebb = part if started and part in ("down", "outro") else ""

    for name in ("push", "surge", "hop", "idle"):
        st[name] = min(99.0, st[name] + beats)
    st["turn"] += beats
    st["swing"] += (min(1.0, 0.2 + 0.8 * max(ear.thump, 0.6 * ear.rumble)) * alive - st["swing"]) * (1 - np.exp(-beats / 0.12))
    if ear.beat:
        st["hop"], st["hops"], st["count"] = 0.0, st["hops"] + 1, st["count"] + 1

    # --- a new board: the fuse goes for a beat, then the switch is thrown ---
    new_board = s.scene != st["scene"]
    throw = s.drop or f.pad["master"].pressed or started and (not st["live"] or new_board and not ebb and s.since > 8)
    if new_board or s.drop:
        st["scene"], st["count"] = s.scene, 0
    if throw:
        st.update(board=s.scene % 8, on=[], dots=[], master=st["here"], surge=0.0, push=0.0, off=set())
        st["way"] = st["board"] % 4
    st["live"] = started
    if ebb != st["ebb"]:
        st.update(ebb=ebb, on=[], dots=[], surge=99.0, off=set())
    b = st["board"]
    one, two, both, first, pool, keep = QUIET if ebb == "down" else BOARDS[b]
    paint = PAINT if one is None else tuple((one, two)[k.bit_count() % 2] for k in range(8))
    twin = started and not ebb and b in (4, 7)            # a second finger on the opposite button
    fuse = f.pad["fuse"].held or s.togo < 1.05 and s.since > 19 or started and not ebb and st["count"] == 31

    if twin and st["count"] in (15, 16):              # the big boards blow again half way, thrown from the other side
        fuse = fuse or st["count"] == 15
        if st["count"] == 16 and ear.beat:
            st.update(on=[], dots=[], master=st["here"] ^ 7, way=(b + 2) % 4, surge=0.0, push=0.0)

    # --- the finger: slide on one beat, push on the next ---
    pushed = False
    if (ear.beat or h.note and st["idle"] > 1.6) and st["idle"] > 0.5:
        st["idle"] = 0.0
        if st["slide"] >= 1 and st["here"] != st["next"]:
            st["here"], pushed = st["next"], True
        else:
            st["next"] = st["here"] ^ WALKS[b % 3][st["step"] % 8]
            st["step"] += 1
            st["slide"] = 0.0
    st["slide"] = min(1.0, st["slide"] + beats / 0.85)
    here = st["here"]
    if pushed:
        st["push"] = 0.0
        st["off"].add(here)
        if started and pool and st["surge"] > 3 and ebb != "outro":
            k = pool[here % len(pool)] if len(pool) > 2 else pool[st["hops"] // 2 % len(pool)]
            st["on"] = ([m for m in st["on"] if m[0] != k] + [(k, paint[here])])[-keep:]
        if started and not ebb and b in (3, 6) and st["surge"] > 2:   # loose wires: three sparks run for it
            st["dots"] += [[here, j, 0.1, 3.0, paint[here ^ (4 * (j == 1))]] for j in range(3)]
    if started and not st["on"] and pool and st["surge"] > 2.9 and (ebb != "outro" or len(st["off"]) < 8):
        st["on"] = [(2, "tangerine")] if ebb == "outro" else [(pool[-1 - i], paint[here ^ i]) for i in range(min(2, keep))]
    if ebb == "outro" and len(st["off"]) >= 8:
        st["on"] = []

    def lay(mask, tint, bright=1.0):                  # paint over, so colours keep hard sides
        idx = np.flatnonzero(mask)
        m = mask[idx, None].astype(np.float32)
        rgb[idx] = rgb[idx] * (1 - m) + m * (tint * np.float32(bright))

    # --- machines, the newest on top, and another colour where two of them meet ---
    dim = (1 - 0.45 * h.shine) * alive * f.knob["machines"]
    throwing = st["surge"] < 3
    if not fuse and not throwing:
        under = None
        for i, (k, tint) in enumerate(st["on"]):
            newest = i == len(st["on"]) - 1
            glow = (1.0 if newest else 0.6) * dim
            if newest and st["push"] < 0.25 and b != 5:   # a stutter as the tube catches
                glow *= 0.25
            shape = machine(k, st, f, ear)
            lay(shape, c[tint], glow)
            if under is not None:
                lay(np.minimum(under, shape), c[both], dim)
            under = shape if under is None else np.maximum(under, shape)

    # --- the throw: one hard block that clunks across the frame, a beat in each place ---
    if throwing and not fuse:
        beat, inside_beat = int(st["surge"]), st["surge"] % 1
        way = across(st["way"], st)
        near, end = ((-0.1, 1.45), (1.45, 2.2), (2.2, 3.2))[beat]
        end = near + (end - near) * min(1.0, inside_beat / 0.12 + 0.3)
        tint = first if beat == 0 else paint[beat]
        lay(((way >= near) & (way < end)).astype(np.float32), c[tint], alive * (1.0 if inside_beat < 0.8 else 0.35))

    # --- buttons ---
    big = st["big"]
    for k in range(8):
        lit, size = 0.0, 0.36
        if ebb == "outro" and k not in st["off"]:
            lit, size = 0.8, 0.5
        if (k == here or twin and k == here ^ 7) and st["push"] < 2:
            lit, size = max(lit, 1 - 0.35 * st["push"]), 0.36 + 0.3 * np.exp(-st["push"] / 0.25)
        if fuse or throwing:
            continue
        if lit:
            lay((big[k] < size).astype(np.float32), c[paint[k]], lit * alive)
        elif (k ^ here) in (1, 2, 4) and ebb != "down":   # where the finger could go next
            lay(st["collar"][k], c[paint[k]], 0.3 * alive)

    # --- the voice is the current: it fills a cable, and every note knocks a packet loose ---
    if h.note:                                        # the tune going up or down picks the cable
        st["cable"] = (st["cable"] + (1 if h.pitch >= st["sung"] else 2)) % 3
        st["sung"] = h.pitch
        st["dots"].append([here, st["cable"], 0.2, 2.2, "cream"])
        if twin:
            st["dots"].append([here ^ 7, st["cable"], 0.2, 2.2, "cream"])
    pull = h.level * h.shine * f.knob["voice"] * alive
    if pull > 0.05 and not fuse:
        for k in (here, here ^ 7) if twin else (here,):
            idx, along = st["cables"][k][st["cable"]]
            length = 0.12 + 0.6 * min(1.0, h.level)
            m = np.clip((length - along) / 0.02, 0, 1)[:, None] * min(1.0, 1.5 * h.shine)
            rgb[idx] = rgb[idx] * (1 - m) + m * c["cream"] * (0.55 + 0.45 * min(1.0, pull))

    # --- everything loose on the wires ---
    loose = [d for d in st["dots"] if d[3] > 0]
    st["dots"] = [d for d in loose if d[4] != "cream"][-12:] + [d for d in loose if d[4] == "cream"][-(4 if twin else 3):]
    for d in st["dots"]:
        pace = beats * (1.5 if d[4] == "cream" else 1.0)
        d[2] += pace
        d[3] -= pace
        if d[2] >= 1:                                 # through the button and round the corner
            d[0] ^= (4, 2, 1)[d[1]]
            d[1] = (d[1] + 1 + d[0].bit_count() % 2) % 3
            d[2] -= 1
        if fuse:
            continue
        idx, along = st["cables"][d[0]][d[1]]
        hit = idx[np.abs(along - d[2]) < (0.05 if d[4] == "cream" else 0.06 + 0.07 * ear.thump)]
        rgb[hit] = c[d[4]] * np.float32(alive * (f.knob["voice"] if d[4] == "cream" else 1.0))

    # --- the finger, always on top ---
    a, z = st["home"][here], st["home"][st["next"]]
    e = st["slide"] ** 2 * (3 - 2 * st["slide"])
    for way in (1, -1) if twin else (1,):
        spot = np.abs(st["xyz"] - (a + (z - a) * e) * way).max(axis=1)
        lay(np.clip((0.17 - spot) / 0.03, 0, 1).astype(np.float32), c["cream"], alive)
