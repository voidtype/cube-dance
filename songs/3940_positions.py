"""An anglepoise lamp that can't get comfortable. Three plum bars, jointed like a leg, stand on a front
corner with a cone of peach light at the tip, and the singer opens and closes that cone. On each finger-snap
the lamp folds into another pose: upright, craning, crouched, stretched along the floor, bent over backwards.
The pool of peach slides to wherever it now points. The chorus goes through every pose it knows, one a beat,
the old ones left standing in lilac so a fan of bent lamps hangs there. Before it, the lamp bows its head.
Later a second lamp stands on the other corner and does it all in the mirror.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "positions", "artist": "Ariana Grande", "bpm": 144.0, "seconds": 172}
SWATCHES = {"plum": "#a3158f", "peach": "#ff7d42", "lilac": "#9a6cff", "joint": "#ffe3cf"}

E = 1.18
# foot, knee, elbow, head, and the point the head looks at
POSES = np.array([
    [(-E, -E, E), (-E, -.4, E), (-E, .4, E), (-E, E, E), (E, -.5, E)],     # upright, looking across
    [(-E, -E, E), (-E, E, E), (0, E, E), (E, E, E), (E, -E, E)],           # craning right over
    [(-E, -E, E), (-E, -.2, E), (-E, -E, E), (0, -E, E), (.9, E, E)],      # crouched, looking up
    [(-E, -E, E), (-E, .2, E), (-E, E, E), (0, E, E), (.2, -E, E)],        # chin on its knee, looking down
    [(-E, -E, E), (0, -E, E), (E, -E, E), (E, 0, E), (-.6, E, E)],         # along the floor and up
    [(-E, -E, E), (-E, E, E), (-E, E, 0), (-E, E, -E), (E, .2, E)],        # bent over backwards
], np.float32)
WALK = [0, 3, 1, 4, 2, 5, 1, 2]
BOW = 2


def gap2(x, y, z, p):
    """Squared distance from every light to a point."""
    out, part = x - p[0], y - p[1]
    out *= out
    part *= part
    out += part
    np.subtract(z, p[2], out=part)
    part *= part
    out += part
    return out


def bars(p, joints, thick=0.24):
    """The three bars, and the knuckles between them. ``p`` is x, y and z of the lights."""
    x, y, z = p
    j = [[float(v) for v in q] for q in joints]
    ends = [gap2(x, y, z, q) for q in j[:4]]
    best = np.minimum(ends[0], ends[1])
    for k in range(3):
        a, b = j[k], j[k + 1]
        d = [b[i] - a[i] for i in range(3)]
        size = max(d[0] ** 2 + d[1] ** 2 + d[2] ** 2, 1e-4)
        # Distance to the end, less what lies along the bar
        along = x * d[0] + y * d[1] + z * d[2]
        along -= a[0] * d[0] + a[1] * d[1] + a[2] * d[2]
        np.clip(along, 0, size, out=along)
        base = float(sum(a[i] * d[i] for i in range(3)))
        dot = x * d[0] + y * d[1] + z * d[2] - base
        gap = ends[k] + along * (along / size - 2 * dot / size)
        np.minimum(best, gap, out=best)
    near = np.minimum(np.minimum(ends[1], ends[2]), ends[3])
    best, near = np.sqrt(np.maximum(best, 0)), np.sqrt(near)
    return np.clip((thick - best) * 25, 0, 1), np.clip((0.26 - near) * 25, 0, 1)


def cone(p, head, look):
    """How far each light is from the lamp's head, and the cosine of its angle off the beam."""
    aim = look - head
    aim = aim / max(float(np.linalg.norm(aim)), 1e-3)
    far = np.sqrt(gap2(*p, [float(v) for v in head])) + 1e-3
    ahead = p[0] * float(aim[0]) + p[1] * float(aim[1]) + p[2] * float(aim[2]) - float(head @ aim)
    return far, ahead / far


def setup(cube):
    x, y, z = (np.ascontiguousarray(v, np.float32) for v in cube.xyz.T)
    xyz, other = (x, y, z), (-x, y, z)
    still = [[(*bars(p, pose), *cone(p, pose[3], pose[4])) for pose in POSES] for p in (xyz, other)]
    fan = np.array([[pose[0] for pose in side] for side in still], np.float32)
    return {"hero": Hero("voice"), "score": Score(), "xyz": (xyz, other), "fan": fan, "still": still,
            "foot": [np.sqrt(gap2(*p, (-E, -E, E))) for p in (xyz, other)],
            "from": POSES[0].copy(), "now": POSES[0].copy(), "to": 0, "step": 0, "age": 9.0,
            "ghost": np.zeros(len(POSES)), "here": np.array([1.0, 0.0]), "open": 0.4, "stamp": 0.0, "level": 0.6}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["ghost"][:] = 0.0
    alive = min(1.0, 4 * f.energy)
    chorus = s.storm > 0.75
    bowing = s.togo < 8 and s.since > 8
    parade = s.since < 32 or chorus and s.since % 64 < 32

    # Fold into the next pose
    st["age"] += beats
    go = s.drop or parade and ear.beat and st["age"] > 0.6
    go = go or not parade and (ear.snap and st["age"] > 1.6 or ear.beat and st["age"] > 3.8)
    if bowing and not s.drop:
        go = st["to"] != BOW and st["age"] > 0.8
    if go:
        st["ghost"][st["to"]] = 1.0
        st["from"] = st["now"].copy()
        st["step"] += 1
        st["to"] = BOW if bowing and not s.drop else WALK[st["step"] % len(WALK)]
        st["age"] = 0.0
    st["ghost"] *= np.exp(-beats / (5.0 if parade else 1.2))
    q = min(1.0, st["age"] / 0.45)
    ease = 1 + 2.2 * (q - 1) ** 3 + 1.2 * (q - 1) ** 2  # a little past, then back
    st["now"] = st["from"] + (POSES[st["to"]] - st["from"]) * ease

    # Which corners have a lamp: one, the other, or a pair
    pair = s.drops >= 2 and (s.since < 64 or s.scene % 2 == 1)
    turn = s.scene % 2 if s.drops else s.opened // 32 % 2
    want = np.array([1.0, 1.0]) if pair else np.array([1.0 - turn, float(turn)])
    st["here"] += (want - st["here"]) * (1 - np.exp(-beats / 0.25))
    st["open"] += (0.34 + 0.32 * h.level - st["open"]) * (1 - np.exp(-beats / 0.2))
    st["stamp"] = 1.0 if ear.beat or ear.kick else st["stamp"] * np.exp(-beats / 0.5)
    goal = 0.38 if bowing else 1.0 if s.since < 32 else 0.66 + 0.24 * s.storm
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / (0.05 if s.since < 1 else 1.0)))

    folding = st["age"] < 0.45
    wide = float(np.cos(st["open"]))
    lamp, pool, fan = (np.zeros(len(rgb), np.float32) for _ in range(3))
    knob = np.zeros(len(rgb), np.float32)
    for side in (0, 1):
        there = float(st["here"][side])
        if there < 0.03:
            continue
        p = st["xyz"][side]
        if folding:
            (bar, joint), (far, angle) = bars(p, st["now"]), cone(p, st["now"][3], st["now"][4])
        else:
            bar, joint, far, angle = st["still"][side][st["to"]]
        np.maximum(lamp, bar * there, out=lamp)
        np.maximum(knob, joint * there, out=knob)
        beam = np.clip((angle - wide) * 50, 0, 1) * np.clip((far - 0.3) * 20, 0, 1)
        np.maximum(pool, beam * (1.05 - 0.12 * far) * there, out=pool)
        for k in np.flatnonzero(st["ghost"] > 0.08):
            np.maximum(fan, st["fan"][side][k] * float(st["ghost"][k] * there), out=fan)
        # The foot stamps on the beat: light jumps out along the floor and up the post
        stamp = np.clip((0.3 + 1.5 * st["stamp"] - st["foot"][side]) / 0.05, 0, 1)
        np.maximum(fan, stamp * there * 0.55 * s.drive * st["stamp"], out=fan)

    level = st["level"] * alive
    dark = (1 - lamp) * (1 - 0.85 * pool)
    rgb += np.multiply.outer(fan * dark * (0.6 if parade else 0.4) * level, c["lilac"])
    rgb += np.multiply.outer(lamp * (1 - 0.6 * pool) * (0.75 + 0.25 * st["stamp"]) * level, c["plum"])
    rgb *= s.light
    glow = pool * (0.55 + 0.45 * h.level) * level * s.hero_light
    rgb += np.multiply.outer(glow, c["peach"])
    rgb += np.multiply.outer(knob * 0.6 * level * s.hero_light, c["joint"])
