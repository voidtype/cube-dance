"""Two dancers, each a cube, share the floor inside the cube and always turn against each other.
Scarlet pivots one way on the kick, mint the other way on the snare. Sparse parts show only the marks where
their outlines touch the truss: dots that snap into whole lines when a pose squares up with the frame.
A breakdown leaves just their sixteen corners, drifting. On the drop they become solid, step round the floor in
opposite directions and pass straight through each other: the shared part goes dark and its rim burns white.
On the second drop they go head over heels, circling on crossed vertical planes. The lead strikes the sparks,
always at the places where the two outlines come closest.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, box, inside, skin, turned

API = 1
SONG = {"title": "Club Dynamics", "artist": "Breaka/BAKEY", "bpm": 150.0, "seconds": 341}
SWATCHES = {"scarlet": "#ff1c0a", "mint": "#00f59a", "spark": "#fff3c4"}
KNOBS = {"sparks": Knob(1.0, 0, 1.5), "reach": Knob(1.0, 0.8, 1.2)}
PADS = {"spark": Pad("fire", "spark"), "solid": Pad("hold", "scarlet")}
EIGHTH = np.pi / 4
# How the two are built, a scene each: squat cubes, long limbs, big and hollow, flat and wide
BUILD = ((0.72, 0.72, 0.72), (0.40, 1.50, 0.40), (0.86, 0.86, 0.86), (1.05, 0.34, 0.62))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    way = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return {"hero": Hero("lead", 300, 760), "score": Score(), "xyz": xyz, "way": way,
            "pose": np.zeros(2), "goal": np.zeros(2),  # each one's own pivot
            "walk": 0.0, "to": 0.0,                    # steps round the floor
            "tilt": 0.0, "hit": 0.0, "at": np.zeros(cube.n, np.float32), "age": 9.0,
            "stamp": np.zeros(2)}


def outline(p, lid):
    """How far each light is from a dancer's outline, cast from the middle of the cube onto the truss."""
    q = np.abs(p)
    top = q.max(axis=1)
    mid = q.sum(axis=1) - top - q.min(axis=1)
    return (top - mid) / top + 3.0 * np.clip(-lid * p[:, 1], 0, None), (top - q.min(axis=1)) / top


def render(f, rgb):
    st = f.state
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    red, mint, white = f.colour["scarlet"], f.colour["mint"], f.colour["spark"]
    if f.discontinuity:
        st["at"][:] = 0
        st["age"] = 9.0
    loud = min(1.0, f.energy * 6)
    storm = max(s.storm, float(f.pad["solid"].active))
    second = s.drops >= 2
    float_ = float(np.clip((s.calm - 6) / 8, 0, 1))

    # Steps: kick for one, snare for the other, and a quick weighty turn into each pose
    if ear.kick:
        st["goal"][0] += EIGHTH / 2
        st["stamp"][0] = 1.0
    if ear.snap:
        st["goal"][1] -= EIGHTH / 2
        st["stamp"][1] = 1.0
    if ear.beat:
        st["to"] += 1.0
    if s.drop:
        st["to"] = st["walk"] = 0.0  # both start on the same spot, so the drop opens with a collision
    st["goal"] += np.array([1, -1]) * 0.10 * beats * (0.3 + float_) * loud
    quick = 1 - np.exp(-beats / 0.16)
    st["pose"] += (st["goal"] - st["pose"]) * quick
    st["walk"] += (st["to"] - st["walk"]) * quick
    st["tilt"] += beats * 0.07 * float_
    st["stamp"] *= np.exp(-beats / 0.45)
    a, b = st["pose"]

    # The outlines. Before the first kicks there's one dancer, then the partner comes in.
    lean = 0.55 * np.sin(st["tilt"]) * float_
    solid = storm > 0.3  # they swap between drawn and solid in one cut, never a blend
    if not solid:
        pa, pb = turned(st["way"], a, lean), turned(st["way"], b, -lean, lean)
        wa, ca = outline(pa, 1)
        wb, cb = outline(pb, -1)
        partner = 1.0 if s.opened >= 32 or s.drops or float_ > 0 else 0.0
        thin = loud
        la, lb = skin(wa, 0.20), skin(wb, 0.20)
        if float_ > 0:  # only the corners are left
            la = la * (1 - float_) + float_ * np.clip(1.6 - ca / 0.16, 0, 1)
            lb = lb * (1 - float_) + float_ * np.clip(1.6 - cb / 0.16, 0, 1)
        rgb += (thin * la * (0.62 + 0.38 * max(st["stamp"][0], float_ * 0.5)))[:, None] * red
        rgb += (thin * partner * lb * (0.62 + 0.38 * max(st["stamp"][1], float_ * 0.5)))[:, None] * mint
        meet = np.abs(wa) + np.abs(wb)

    # The bodies
    else:
        scene = int(s.scene) % 4
        size = np.array(BUILD[(scene + (2 if second else 0)) % 4]) * f.knob["reach"] * (0.75 + 0.25 * storm)
        go = st["walk"] * EIGHTH + np.pi / 4
        c, d, e, g = np.cos(go), np.sin(go), np.cos(np.pi / 2 - go), np.sin(np.pi / 2 - go)
        if second:  # head over heels: one circles front to back, the other side to side
            one, two = (1.05 * c, 1.05 * d, 0.95), (-0.95, 1.05 * d, 1.05 * c)
            pa, pb = turned(st["xyz"], 0, 0, a, one), turned(st["xyz"], 0, b, 0, two)
        else:
            rise = 0.75 if scene % 2 == 0 else 0.0
            up = rise * np.cos(st["walk"] * np.pi / 4)
            one, two = (1.15 * c, up, 1.15 * d), (1.15 * e, up * (1 if scene else -1), 1.15 * g)
            pa, pb = turned(st["xyz"], a, 0, 0, one), turned(st["xyz"], b, 0, 0, two)
        da, db = box(pa, *size), box(pb, *size)
        ia, ib = inside(da), inside(db)
        hollow = scene == 2
        fill = 0.10 if hollow else 0.75
        ba = ia * (fill + 0.25 * st["stamp"][0]) + 0.75 * skin(da, 0.09)
        bb = ib * (fill + 0.25 * st["stamp"][1]) + 0.75 * skin(db, 0.09)
        both = ia * ib
        body = min(1.0, 1.5 * storm) * (0.35 + 0.65 * loud)
        rgb += (body * np.minimum(ba, 1) * (1 - both))[:, None] * red
        rgb += (body * np.minimum(bb, 1) * (1 - both))[:, None] * mint
        rim = skin(np.maximum(da, db), 0.13)          # the edge of what they share
        rim *= np.maximum(da, db) < 0.13
        rim *= (np.abs(da - db) < 0.35)
        rgb += (body * rim)[:, None] * white
        near = np.abs(da) + np.abs(db)
        meet = near

    rgb *= s.light * (1 - 0.35 * h.shine)

    # The lead strikes the sparks. They catch where the two are closest, then run out along the truss.
    st["age"] += beats
    if h.note or f.pad["spark"].pressed:
        st["at"][:] = meet - meet.min()
        st["age"], st["hit"] = 0.0, 1.0
    st["hit"] *= np.exp(-beats / (0.9 if h.on else 0.35))
    if st["hit"] > 0.02:
        grow = 0.12 + 0.38 * min(st["age"], 1.0)
        lit = np.clip((grow - st["at"]) / 0.03, 0, 1) * st["hit"]
        rgb += (lit * s.hero_light * f.knob["sparks"])[:, None] * white
    np.clip(rgb, 0, 1, out=rgb)
