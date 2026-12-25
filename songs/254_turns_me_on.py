"""A funk switchboard. The eight corners are big coloured buttons and one cream finger slides along the
frame between them: it slides on one beat and pushes on the next. A push never lights its own neighbourhood
for long, it switches on a machine somewhere else in the button's colour (a VU needle, a marquee, a tilted
record, faders, a tumbling die, a searchlight, level meters, a bouncing ball), and the oldest machine clicks off.

Intro: a dark board, faint button collars and the finger, trying buttons that do nothing yet.
Voice (the hero): it is the electricity. Each sung note pushes cream current out of the pushed button, down
one of its three cables, as far as the note is loud, and the machines dim for it.
Drop: the finger finds the master switch. Hard blocks of current race from that corner through all the
cables to the far one, clicking on each button they reach. Then the machines start.
Every eight bars the fuse goes: a beat of nothing but the finger, and power comes back by another way. From
the fifth board on, current runs in from both ends and three machines always run at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, cone, inside, skin, slab, turned

API = 1
SONG = {"title": "Turns Me On", "artist": "Big Boi/Sleepy Brown/Joi", "bpm": 107.37, "seconds": 183}
SWATCHES = {"tangerine": "#ff5a00", "pink": "#ff0f6a", "mustard": "#ffb400", "teal": "#00c8a0",
            "grape": "#6a1cff", "cream": "#ffe9c4"}
KNOBS = {"machines": Knob(1.0, 0.2, 1.3), "voice": Knob(1.0, 0, 1.4)}
PADS = {"master": Pad("fire", "mustard"), "fuse": Pad("hold", "grape")}
PAINT = ("tangerine", "teal", "pink", "mustard", "grape", "tangerine", "teal", "pink")
WALKS = ((4, 2, 4, 1, 4, 2, 4, 1), (1, 4, 1, 2, 1, 4, 1, 2), (2, 1, 2, 4, 2, 1, 2, 4))  # each visits all eight


def setup(cube):
    at, home = Place(cube), np.asarray(cube.corner_xyz)
    gap = np.abs(cube.xyz[:, None] - home[None]).astype(np.float32)
    return {"hero": Hero("voice", 330, 1000), "score": Score(fade=False), "at": at, "home": home, "xyz": cube.xyz.astype(np.float32),
            "far": gap.sum(2) / 2.6, "big": gap.max(2).T.copy(),   # cable length from each button, in edges
            "collar": ((gap.max(2) < 0.31) & (gap.max(2) > 0.24)).T.astype(np.float32),
            "cables": [[cube.route(c, c ^ b) for b in (4, 2, 1)] for c in range(8)],
            "here": 0, "next": 4, "slide": 1.0, "step": 0, "idle": 0.0, "push": 9.0, "on": [], "cable": 0,
            "surge": 99.0, "master": 0, "board": 0, "turn": 0.0, "hop": 0.0, "hops": 0, "swing": 0.0, "last": 0.0}


def machine(k, s, f, ear):
    """What button k switches on: how bright each light is."""
    xyz, g = s["xyz"], s["at"]
    ease = 1 - (1 - min(1.0, s["hop"] * 1.8)) ** 3      # everything mechanical moves in clicks
    clicks = s["hops"] - 1 + ease
    if k == 0:    # VU needle: a sheet hinged on the floor, thrown over by the bass
        p = xyz - np.array([0, -1.3, 0])
        lean = 1.05 - 2.1 * s["swing"]
        return inside(np.maximum(np.abs(p[:, 0] * np.cos(lean) + p[:, 1] * np.sin(lean)) - 0.18, -p[:, 1] - 0.1))
    if k == 1:    # marquee bulbs round the top and bottom
        lane = (g.around * 24 + clicks * 0.5) % 1
        return ((lane < 0.5) & (np.abs(g.y) > 0.8)).astype(np.float32)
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
        p = turned(xyz, np.pi / 4 + 0.7 * np.sin(s["turn"] * np.pi / 4), 2.2, at=s["home"][s["master"] ^ 7])
        return inside(cone(p, 0.25))
    if k == 6:    # level meters on two far posts, in blocks
        rung = np.floor(g.up * 9) / 9
        return ((g.up * 9 % 1 < 0.7) & g.post & (g.x * g.z > 0) & (rung < 0.15 + 0.85 * s["swing"])).astype(np.float32)
    up = np.abs(np.sin(np.pi * min(1.0, s["hop"])))     # a ball that bounces from side to side
    side = -1 if s["hops"] % 2 else 1
    p = xyz - np.array([side * 1.3 * np.cos(np.pi * min(1.0, s["hop"])), -1.0 + 1.6 * up, 0.9])
    return inside(ball(p, 0.7))


def render(f, rgb):
    st, c, ear_dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, ear_dt / s.span
    if f.discontinuity:
        st["on"], st["surge"], st["board"], st["push"] = [], 99.0, 0, 9.0
    alive = min(1.0, 4 * f.energy)
    started = s.drops > 0 or s.opened > 20 or f.track is not None and s.storm > 0.6

    for name in ("push", "surge", "hop", "idle"):
        st[name] = min(99.0, st[name] + beats)
    st["turn"] += beats
    st["swing"] += (min(1.0, 0.2 + 0.8 * max(ear.thump, 0.6 * ear.rumble)) * alive - st["swing"]) * (1 - np.exp(-beats / 0.12))
    if ear.beat:
        st["hop"], st["hops"] = 0.0, st["hops"] + 1

    # --- the finger: slide on one beat, push on the next ---
    pushed = False
    if (ear.beat or h.note and st["idle"] > 1.6) and st["idle"] > 0.5:
        st["idle"] = 0.0
        if st["slide"] >= 1 and st["here"] != st["next"]:
            st["here"], pushed = st["next"], True
        else:
            st["next"] = st["here"] ^ WALKS[st["board"] % 3][st["step"] % 8]
            st["step"] += 1
            st["slide"] = 0.0
    st["slide"] = min(1.0, st["slide"] + beats / 0.85)
    new_board = s.drops > 0 and s.scene != st["board"] and s.since > 8
    if s.drop or new_board or f.pad["master"].pressed:
        st["board"], st["on"], st["master"] = s.scene, [], st["here"]
        st["surge"] = -1.0 if new_board and not s.drop else 0.0
        st["push"] = 0.0
    if pushed:
        st["push"] = 0.0
        if started and st["surge"] > 3:
            keep = 2 if st["board"] >= 4 or st["board"] % 2 else 1
            st["on"] = [k for k in st["on"] if k != st["here"]][-keep:] + [st["here"]]
    here, late = st["here"], st["board"] >= 4
    fuse = st["surge"] < 0 or f.pad["fuse"].held

    def lay(mask, tint, bright=1.0):                  # paint over, so colours keep hard sides
        idx = np.flatnonzero(mask)
        m = mask[idx, None].astype(np.float32)
        rgb[idx] = rgb[idx] * (1 - m) + m * ((tint[idx] if tint.ndim > 1 else tint) * np.float32(bright))

    # --- machines, the newest on top ---
    dim = (1 - 0.45 * h.shine) * alive * f.knob["machines"]
    if not fuse:
        for i, k in enumerate(st["on"]):
            newest = i == len(st["on"]) - 1
            glow = (0.85 if newest else 0.6) * dim
            if newest and st["push"] < 0.25:           # a stutter as the tube catches
                glow *= 0.25
            lay(machine(k, st, f, ear), c[PAINT[k]], glow)

    # --- the surge through the cables ---
    if 0 <= st["surge"] < 4:
        front = 3.7 * (st["surge"] / 4) ** 0.7 + 0.25
        way = st["far"][:, st["master"]]
        if late:
            way = np.minimum(way, st["far"][:, st["master"] ^ 7]) * 2
        block = ((way < front) & (way > front - 0.8)).astype(np.float32)
        lay(block, np.array([c[p] for p in PAINT])[g.near], alive)

    # --- buttons ---
    big = st["big"]
    for k in range(8):
        lit, size = 0.0, 0.36
        if k in st["on"]:
            lit = 0.7
        reach = 3.7 * (max(0.0, st["surge"]) / 4) ** 0.7
        if 0 <= st["surge"] < 5 and (k ^ st["master"]).bit_count() - 0.25 < reach:
            lit = 0.9
        if k == here and st["push"] < 2:
            lit, size = max(lit, 1 - 0.35 * st["push"]), 0.36 + 0.3 * np.exp(-st["push"] / 0.25)
        if lit and not fuse:
            lay((big[k] < size).astype(np.float32), c[PAINT[k]], lit * alive)
        else:                                         # an unlit button is only its collar
            lay(st["collar"][k], c[PAINT[k]], 0.22 * alive)

    # --- the voice is the current ---
    if h.note:
        st["cable"] = (st["cable"] + 1) % 3
    pull = h.level * h.shine * f.knob["voice"] * alive
    if pull > 0.05:
        idx, along = st["cables"][here][st["cable"]]
        length = 0.15 + 0.85 * min(1.0, h.level)
        m = np.clip((length - along) / 0.03, 0, 1)[:, None] * min(1.0, 1.5 * h.shine)
        rgb[idx] = rgb[idx] * (1 - m) + m * c["cream"] * (0.55 + 0.45 * min(1.0, pull))

    # --- the finger, always on top ---
    a, b = st["home"][here], st["home"][st["next"]]
    e = st["slide"] ** 2 * (3 - 2 * st["slide"])
    spot = np.abs(f.cube.xyz - (a + (b - a) * e)).max(axis=1)
    lay(np.clip((0.17 - spot) / 0.03, 0, 1).astype(np.float32), c["cream"], alive)
