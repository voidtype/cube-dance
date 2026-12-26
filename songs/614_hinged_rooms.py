"""Dead black, then a doorway in chalk: two posts and a lintel, drawn one stroke to a note. The next one is
drawn at right angles to it, thinner, and the next thinner still, down to a dotted line. All that gives the
rooms away is a hair of cobalt under the door, a little longer with every room. At the drop the walls come
round on their hinges: a post stays white while its wall sweeps the far rails, and the light from behind is
let through as one hard strip of cobalt that slides over the frame and burns down a post as it passes.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "in white rooms", "artist": "Booka Shade", "bpm": 124.65, "seconds": 412}
SWATCHES = {"chalk": "#f4f6ff", "cobalt": "#0026ff"}
RING = (0, 4, 5, 1)  # the foot of each post, going round. The top of it is 2 more


def setup(cube):
    p = cube.xyz.astype(np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    sign = np.sign(corner)

    def rods(a, b):
        """The lights along an edge and how far along, from all four rods to a dotted one."""
        axis = int(np.argmax(np.abs(corner[a] - corner[b])))
        q, w = [k for k in range(3) if k != axis]
        out = []
        off = [np.hypot(p[:, q] * sign[a][q] - m, p[:, w] * sign[a][w] - n)
               for m, n in ((1.34, 1.34), (1.34, 1.0), (1.0, 1.34), (1.0, 1.0))]
        along = (p[:, axis] - corner[a][axis]) / (corner[b][axis] - corner[a][axis])
        fits = (along > -0.03) & (along < 1.03)
        for use in ((0, 1, 2, 3), (0, 1), (0,), (0, 1, 2)):
            on = fits & (np.min([off[k] for k in use], axis=0) < 0.07)
            if len(out) == 3:
                on &= along * 7 % 1 < 0.5
            idx = np.flatnonzero(on)
            out.append((idx, np.clip(along[idx], 0, 0.999)))
        return out

    doors, sills, posts = [], [], []
    for k in range(4):
        a, b = RING[k], RING[(k + 1) % 4]
        up, over, down = rods(a, a + 2), rods(a + 2, b + 2), rods(b + 2, b)
        doors.append([(np.concatenate([e[n][0] for e in (up, over, down)]),
                       np.concatenate([e[n][1] + i for i, e in enumerate((up, over, down))])) for n in range(4)])
        sills.append(rods(a, b)[2])
        posts.append(up)
    # Each wall as seen from its hinge: 0 when shut against one side of the cube, 1 against the other
    flat = np.flatnonzero(np.abs(p[:, 1]) > 0.94)
    turn, reach = [], []
    for k in range(4):
        h, on, back = corner[RING[k]] * 0.9, corner[RING[(k + 1) % 4]] * 0.9, corner[RING[(k + 3) % 4]] * 0.9
        q = p - h
        u, w = q @ (on - h) / 2.34, q @ (back - h) / 2.34
        turn.append((np.arctan2(w, u) / (np.pi / 2)).astype(np.float32))
        reach.append(np.hypot(u, w).astype(np.float32))
    return {"hero": Hero("lead", 310, 900), "score": Score(), "doors": doors, "sills": sills, "posts": posts,
            "turn": turn, "reach": reach, "flat": flat, "low": p[:, 1] < 0, "x": p[:, 0], "z": p[:, 2],
            "y": p[:, 1], "room": 0, "strokes": 0, "age": np.full(6, 99.0), "old": [], "hinge": 0, "swing": 0.0,
            "open": 0.0, "slam": 0.0, "knock": 0.0, "wall": 0.0, "still": 0.0, "count": 0, "rooms": 0}


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    chalk, cobalt = c["chalk"], c["cobalt"]
    if f.discontinuity:
        v["old"].clear()
        v["age"][:] = 99
        v.update(strokes=0, open=0.0, rooms=0)
    alive = min(1.0, 5 * f.energy)
    if s.drop:
        v["open"], v["slam"], v["swing"], v["hinge"] = 1.0, 1.0, 0.0, 0
    go = 1.0 if s.since < 999 and (s.drive > 0.4 or s.since < 16) else 0.0
    v["open"] += (go - v["open"]) * (1 - np.exp(-b / (0.5 if go else 3)))
    v["slam"] *= np.exp(-b / 1.0)
    v["knock"] = 1.0 if ear.beat and s.drive > 0.4 else v["knock"] * np.exp(-b / 0.28)
    v["age"] += b
    v["still"] = 0.0 if h.note else v["still"] + b
    opened = v["open"]
    act = min(3, (s.opened + 32) // 64) if s.since == 999 else 1 + s.scene % 2

    # --- light under the door -----------------------------------------------------------------------
    face, thin = v["room"] % 4, v["room"] % 4
    idx, along = v["sills"][face]
    length = min(0.46, 0.05 + 0.022 * v["rooms"]) + 0.03 * v["knock"]
    rgb[idx] += cobalt * ((np.abs(along - 0.5) < length) * alive * (0.75 + 0.4 * v["knock"]) * (1 - opened))[:, None]

    # --- a wall that crosses the room, a step to a beat -----------------------------------------------------
    if ear.beat:
        v["count"] += 1
    if act >= 2 and opened < 0.5 and s.drive > 0.3:
        goal = (v["count"] % 8) / 7 * 2 - 1
        v["wall"] += (goal - v["wall"]) * (1 - np.exp(-b / 0.10))
        r = v["flat"]
        for axis, way in (("x", 1), ("z", -1))[:act - 1]:
            on = (np.abs(v[axis][r] - way * v["wall"] * 0.92) < 0.045)
            rgb[r] += chalk * (on * 0.55 * alive * (1 - opened))[:, None]

    # --- the walls come round on their hinges ------------------------------------------------------------------
    if opened > 0.02:
        # Pushed by each kick, a quarter turn in four beats. Then it shuts and another post is the hinge.
        push = 0.45 + 1.5 * v["knock"]
        v["swing"] += b / 4 * push * 1.12
        if v["swing"] >= 1:
            v["swing"] -= 1.0
            v["hinge"] = (v["hinge"] + (1 if s.scene % 2 == 0 else 3)) % 4
        at = v["swing"]
        many = (4, 1, 2, 1)[s.scene % 4]
        for n in range(many):
            k = (v["hinge"] + n * (4 // many)) % 4
            turn, reach = v["turn"][k], v["reach"][k]
            far = reach > 0.5
            # The strip behind the wall, wider when there's only one
            half = {4: 0.05, 2: 0.08, 1: 0.13}[many] * (1 + 0.8 * v["slam"])
            strip = far & (turn < at - 0.02) & (turn > at - 0.02 - 2 * half)
            rgb += cobalt * (strip * opened * (0.95 + 0.35 * v["knock"]))[:, None]
            wall = far & (np.abs(turn - at) * reach * 1.57 < 0.05)
            rgb[wall] = np.maximum(rgb[wall], chalk * opened)
            idx, _ = v["posts"][k][1 if many > 1 else 0]
            rgb[idx] = np.maximum(rgb[idx], chalk * (opened * (0.65 + 0.5 * v["knock"])))
    rgb *= s.light

    # --- the riff draws the doorways ------------------------------------------------------------------------------
    drawn = h.note or v["still"] > 3 and ear.beat and f.energy > 0.05
    if drawn:
        if v["strokes"] >= 6:
            v["old"] = v["old"][-1:] + [[0.0, v["room"]]]
            v["room"] += 1
            v["rooms"] += 1
            v["strokes"] = 0
            v["age"][:] = 99
        v["age"][v["strokes"]] = 0.0
        v["strokes"] += 1
        face = thin = v["room"] % 4
    drawing = np.where(np.arange(6) < v["strokes"], 0.26 + 1.1 * np.exp(-v["age"] / 0.7), 0.0)
    if v["strokes"]:
        newest = v["strokes"] - 1
        drawing[newest] = max(drawing[newest], 1.2 * h.level * h.on)
    drawing *= alive * s.hero_light * (1 - 0.25 * opened)
    pairs = [(face, False)]
    if act >= 1:
        pairs.append(((face + 3) % 4, True))  # it shares a jamb with the first, at right angles
    if act >= 3 and opened < 0.5:
        pairs.append(((face + 2) % 4, False))  # and a third straight opposite
    for k, flip in pairs:
        idx, u = v["doors"][k][thin if opened < 0.5 else 2]
        u = 3 - u if flip else u
        rgb[idx] = np.maximum(rgb[idx], chalk * drawing[np.clip((u * 2).astype(int), 0, 5)][:, None])
    for one in v["old"]:  # the last room is rubbed out from the floor up
        one[0] += b / 3
        idx, u = v["doors"][one[1] % 4][one[1] % 4 if opened < 0.5 else 2]
        left = np.minimum(u, 3 - u) > one[0] * 1.5
        rgb[idx] = np.maximum(rgb[idx], chalk * (left * 0.24 * alive * s.hero_light * (1 - opened))[:, None])
    v["old"] = [one for one in v["old"] if one[0] < 1]
