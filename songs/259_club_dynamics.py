"""Two dancers, each a cube, share the floor inside the cube and always turn against each other.
Scarlet pivots one way on the kick, mint the other way on the snare. Verses only draw them: hard lines where
their outlines touch the truss, thinning to points as a chorus gets close, while their feet jump
along the frame a step at a time. A breakdown leaves just their sixteen corners, drifting, and one thin sheet
they carry between them. In a chorus they're solid and step round the floor in opposite directions, and for
eight bars at a time one of them goes back to a drawing while the other dances.
Drop one: they land huge, stacked on one post. Drop two: side by side up top, then head over heels.
Drop three: each has split into a pair, four bodies on four corners, and what they share burns white.
The lead strikes sparks where the two come closest, as high as the note, and two heads race away from each.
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
BUILD = ((0.74, 0.74, 0.74), (0.45, 1.50, 0.45), (0.92, 0.92, 0.92), (1.15, 0.50, 0.70))
SPARKS = 3


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    way = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return {"hero": Hero("lead", 300, 760), "score": Score(), "xyz": xyz, "way": way,
            "az": np.arctan2(xyz[:, 2], xyz[:, 0]).astype(np.float32), "floor": xyz[:, 1] < -1.0, "roof": xyz[:, 1] > 1.0,
            "pose": np.zeros(2), "goal": np.zeros(2),  # each one's own pivot
            "walk": 0.0, "to": 0.0,                    # steps round the floor
            "tilt": 0.0, "stamp": np.zeros(2), "solid": False,
            "gap": np.full((SPARKS, cube.n), 9.0, np.float32),  # metres from each spark
            "age": np.full(SPARKS, 99.0), "hit": np.zeros(SPARKS), "next": 0}


def outline(p, lid):
    """How far each light is from a dancer's outline, cast from the middle of the cube onto the truss."""
    q = np.abs(p)
    top = q.max(axis=1)
    low = q.min(axis=1)
    mid = q.sum(axis=1) - top - low
    return (top - mid) / top + 3.0 * np.clip(-lid * p[:, 1], 0, None), (top - low) / top


def render(f, rgb):
    st = f.state
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    red, mint, white = f.colour["scarlet"], f.colour["mint"], f.colour["spark"]
    if f.discontinuity:
        st["hit"][:] = 0
        st["solid"] = False
    loud = min(1.0, f.energy * 6)
    held = f.pad["solid"].active
    float_ = float(np.clip((s.calm - 6) / 8, 0, 1))
    act = max(1, s.drops)
    # The landing: two beats at full size and full light, then they snap down and start to step
    land = 1.0 if s.since < 2 else float(np.exp(-(s.since - 2) / 0.35)) if s.since < 5 else 0.0

    # Steps: kick for one, snare for the other, and a quick weighty turn into each pose
    if ear.kick:
        st["goal"][0] += EIGHTH / 2
        st["stamp"][0] = 1.0
    if ear.snap:
        st["goal"][1] -= EIGHTH / 2
        st["stamp"][1] = 1.0
    if ear.beat and s.since > 1.5:
        st["to"] += 1.0
    if s.drop:
        st["to"] = st["walk"] = 0.0
        st["goal"] = np.round(st["goal"] / (2 * EIGHTH)) * 2 * EIGHTH  # they land square with the frame
        st["pose"] = st["goal"].copy()
        st["hit"][:] = 0
    st["goal"] += np.array([1, -1]) * 0.10 * beats * (0.3 + float_) * loud * (1 - land)
    quick = 1 - np.exp(-beats / 0.16)
    st["pose"] += (st["goal"] - st["pose"]) * quick
    st["walk"] += (st["to"] - st["walk"]) * quick
    st["tilt"] += beats * 0.07 * float_
    st["stamp"] *= np.exp(-beats / 0.45)
    a, b = st["pose"]

    # Solid in a chorus, drawn everywhere else. One cut, never a blend.
    song = f.track if f.track and f.track.phrase else None
    if song:
        st["solid"] = s.since < 8 or song.phrase.kind == "chorus" and s.calm < 24 and s.drops > 0
    else:
        st["solid"] = s.since < 8 or s.storm > (0.3 if st["solid"] else 0.5)
    solid = st["solid"] or held
    scene = int(s.scene) % 4
    # Every second scene of a chorus, one of them is only a drawing
    drawn = (not solid or scene == 1 and not held, not solid or scene == 3 and not held)
    da = db = None

    if any(drawn):
        lean = 0.55 * np.sin(st["tilt"]) * float_
        if not solid and s.drops:  # they've learnt to lean since the first drop
            lean += 0.30 * (1 if s.drops % 2 else -1) * (1 - float_)
        near = float(np.clip(s.togo / 16, 0, 1)) if not solid else 1.0
        wide = 0.05 + 0.15 * near  # lines wear down to points before a chorus
        partner = 1.0 if solid or s.opened >= 32 or s.drops or float_ > 0 else 0.0
        for k, (turn, col, lid) in enumerate(((a, red, 1), (b, mint, -1))):
            if not drawn[k]:
                continue
            w, c = outline(turned(st["way"], turn, -lean if k else lean, lean if k else 0.0), lid)
            line = np.clip((wide - w) / 0.03, 0, 1)
            if float_ > 0:  # only the corners are left
                line = line * (1 - float_) + float_ * np.clip((0.34 - c) / 0.04, 0, 1)
            rgb += (loud * (partner if k else 1.0) * line * (0.55 + 0.45 * max(st["stamp"][k], float_ * 0.8)))[:, None] * col
            # Its feet: hard dots that jump along the far ring with every step, two at first, then four.
            # After the last drop they stride up the posts as well.
            if not solid and s.opened >= (32 if k else 16) or not solid and s.drops:
                part = np.pi / 2 if s.drops else np.pi
                gone = np.abs((st["az"] - (-turn if k else turn) * 2 + part / 2) % part - part / 2)
                foot = np.clip((0.10 + 0.05 * st["stamp"][k] - gone) / 0.015, 0, 1)
                if s.drops < 3:
                    foot = foot * st["roof" if k else "floor"]
                rgb += (loud * (1 - float_) * foot)[:, None] * col
            if k:
                db = w
            else:
                da = w

        if float_ > 0:  # and the one thin sheet they carry between them, an end each, slowly turning
            t = 3.0 * st["tilt"]
            c, d = np.cos(t), np.sin(t)
            sheet = np.clip((0.10 - np.abs(st["xyz"] @ np.array((c, 0.55 * np.sin(0.7 * t), d), np.float32))) / 0.02, 0, 1)
            hers = st["xyz"] @ np.array((-d, 0, c), np.float32) > 0
            rgb += (loud * float_ * sheet * hers)[:, None] * red
            rgb += (loud * float_ * sheet * ~hers)[:, None] * mint

    if solid:
        go = st["walk"] * EIGHTH + np.pi / 4
        c, d, e, g = np.cos(go), np.sin(go), np.cos(np.pi / 2 - go), np.sin(np.pi / 2 - go)
        xyz = st["xyz"]
        build = np.array(BUILD[(scene + (2 if act == 2 else 0)) % 4])
        big = np.array((0.74, 0.74, 0.74)) * (1.55, 1.45, 1.30)[min(act, 3) - 1]
        size = (build * (1 - land) + big * land) * f.knob["reach"]
        if act == 1:
            up = 0.0 if scene == 1 else 0.78 * np.cos(st["walk"] * EIGHTH)
            one, two = (1.15 * c, up, 1.15 * d), (1.15 * e, -up, 1.15 * g)
            ta, tb = (a, 0, 0), (b, 0, 0)
        else:  # head over heels: one circles front to back, the other side to side
            one = (1.05 * c, 1.05 * d, 0.95)
            two = (-0.95, 1.05 * d, 1.05 * c)
            ta, tb = (0, 0, a), (0, b, 0)
        fill = max(land, 0.72)
        ds = [da, db]
        ins = [None, None]
        for k, (turn, at, col) in enumerate(((ta, one, red), (tb, two, mint))):
            if drawn[k]:
                continue
            p = xyz
            if act >= 3:  # a pair each, mirrored through the middle
                p = xyz * np.where(xyz @ np.array(at, np.float32) < 0, -1, 1).astype(np.float32)[:, None]
            ds[k] = box(turned(p, *turn, at), *(size * (1 + 0.08 * st["stamp"][k] * (1 - land))))
            ins[k] = inside(ds[k])
        power = max(land, 0.35 + 0.65 * loud)
        if ins[0] is not None and ins[1] is not None:
            both = ins[0] * ins[1]
            deep = np.maximum(*ds)
            # Dark where they overlap with a burning rim, until the third drop fills it in
            shared = np.maximum(both * max(land, float(act >= 3)), skin(deep, 0.12) * (np.abs(ds[0] - ds[1]) < 0.35))
            rgb += (power * shared)[:, None] * white
            clear = 1 - np.maximum(both, shared)
        else:
            clear = 1.0
        for k, col in enumerate((red, mint)):
            if ins[k] is not None:
                lit = np.minimum(ins[k] * (fill + 0.28 * st["stamp"][k]) + 0.75 * skin(ds[k], 0.08), 1)
                rgb += (power * lit * clear)[:, None] * col
        da, db = ds

    rgb *= s.light * (1 - 0.35 * h.shine * (1 - land))

    # The lead strikes a spark on the truss: where the two are closest, at the height of the note.
    # Its two heads race away along the frame and the middle goes out behind them.
    st["age"] += beats
    if h.note or f.pad["spark"].pressed:
        k = st["next"]
        st["next"] = (k + 1) % SPARKS
        meet = np.abs(da) + np.abs(db) + 0.8 * np.abs(st["xyz"][:, 1] - (2.4 * h.pitch - 1.2))
        there = st["xyz"][int(meet.argmin())]
        st["gap"][k] = np.sqrt(np.square(st["xyz"] - there).sum(axis=1))
        st["age"][k], st["hit"][k] = 0.0, 1.0
    st["hit"] *= np.exp(-beats / (1.4 if h.on else 0.6))
    for k in range(SPARKS):
        if st["hit"][k] > 0.03:
            run = 0.16 + 0.75 * (1 - np.exp(-st["age"][k] / 0.9))
            gap = st["gap"][k]
            lit = np.clip((run - gap) / 0.03, 0, 1) * np.clip((gap - run + 0.30) / 0.03, 0, 1) * min(1.0, 1.6 * st["hit"][k])
            rgb *= (1 - 0.9 * lit)[:, None]
            rgb += (lit * s.hero_light * f.knob["sparks"])[:, None] * white
    np.clip(rgb, 0, 1, out=rgb)
