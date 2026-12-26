"""A perfect city plan, seen from above: a star-shaped fortress town in white and lemon on the front of the
cube. Every street is mirrored left and right, and the ramparts fold open point by point, a pair per beat. The
hook is the town crier: each note throws a white block into both halves of the plan at once, high notes at the top.
In the breakdown only the surveyor's pegs are left, with a compass drawing the arc between them.
The drop bends one street. An orange wedge with no twin wanders through the plan, leaning as it goes back into
the cube, and the whole star turns inside out on every beat to make room for it: walls become gates, gates walls.
The next drops bend a second street, and the colours turn inside out too.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Idealistic", "artist": "Digitalism", "bpm": 128.98, "seconds": 250}
SWATCHES = {"chalk": "#f4f6ff", "lemon": "#ffdc1e", "bent": "#ff4a08"}
ORDER = (2, 1, 3, 0, 4)  # the points of half the star: posts first, then corners, then the gates top and bottom


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": at,
            "half": (np.arctan2(np.abs(at.x), at.y) / np.pi).astype(np.float32),        # 0 top, 1 bottom, both sides alike
            "turn": (np.arctan2(at.x, at.y) / (2 * np.pi) % 1.0).astype(np.float32),    # once round the plan
            "deep": ((1 - at.z) / 2).astype(np.float32),                                # 0 at the crowd, 1 at the back
            "front": (at.z > 0.7).astype(np.float32), "back": (at.z < -0.7).astype(np.float32),
            "street": ((np.abs(at.z) < 0.72)).astype(np.float32),
            "near": np.clip(np.rint(np.arctan2(np.abs(at.x), at.y) / np.pi * 4), 0, 4).astype(int),
            "open": np.zeros(5), "goal": np.zeros(5), "slide": 0.0, "slid": 0.0, "wide": 0.5, "bend": 0.62,
            "arc": 0.0, "notes": [], "count": 0, "calm": 0.0}


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, half, front = s.ear, st["half"], st["front"]
    beats = dt / s.span
    if f.discontinuity:
        st["notes"] = []
        st["open"][:] = st["goal"][:] = 0
    alive = float(min(1.0, 0.15 + 3 * f.energy))
    storm, quiet = float(np.clip((s.storm - 0.58) / 0.3, 0, 1)), 1.0 if s.drive < 0.45 else 0.0
    st["calm"] += (quiet - st["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = float(st["calm"] * (1 - storm))
    plain = float((1 - storm) * (1 - st["calm"]))
    dim = float(1 - 0.45 * h.shine * (1 - 0.6 * storm))
    white, lemon, orange = np.zeros((3, len(half)), np.float32)  # painted at the end, all at once

    # --- the plan is drawn: a pair of points a beat, folding outward, then shut again
    if ear.beat:
        n = ear.beats % 8
        if n < 5:
            st["goal"][ORDER[n]] = 1.0
        elif n == 7:
            st["goal"][:] = 0.0
        st["slide"] += 0.5
    st["open"] += (st["goal"] - st["open"]) * (1 - np.exp(-beats / 0.22))
    if plain > 0.01:
        near = st["near"]
        gap = np.abs(half * 4 - near) * 2                       # 0 on the point, 1 halfway to the next
        reach = (st["open"][near] * (0.40 + 0.08 * ear.thump)).astype(np.float32)
        wall = np.clip((reach - gap) * 14, 0, 1)
        rim = wall * (gap > reach - 0.20)
        lemon += wall * front * 0.42 * plain * alive * dim
        white += rim * (0.75 * front + 0.30 * st["back"]) * plain * alive * dim

    # --- the main streets run out of the square towards the crowd, one block a beat
    run = np.clip(2.2 - np.abs(st["deep"] - (1 - a.beat)) / 0.07, 0, 1) * st["street"]
    white += run * (0.55 * plain + 0.45 * storm) * alive * dim

    # --- a breakdown: pegs in the ground, and a compass drawing the arc between them
    if calm > 0.01:
        st["arc"] = (st["arc"] + beats / 16) % 1.0
        pen = 1 - abs(2 * st["arc"] - 1)                        # down and back up in four bars
        peg = np.clip((0.17 - np.abs((half * 8 + 0.5) % 1 - 0.5)) * 16, 0, 1)
        lemon += peg * front * (0.22 + 0.55 * (half < pen)) * calm * alive * dim
        white += np.clip(2 - np.abs(half - pen) / 0.022, 0, 1) * front * calm * alive

    # --- the drop: the star turns inside out round one street that won't be straight
    if storm > 0.01:
        st["slid"] += (st["slide"] - st["slid"]) * (1 - np.exp(-beats / 0.16))
        late, scene = s.drops >= 2, s.scene % 3
        points = (2, 4, 3)[scene]
        wide = (0.54, 0.16 + 0.17 * (ear.beats % 4), 0.40)[scene]  # the second eight bars push the walls out over a bar
        st["wide"] += (wide - st["wide"]) * (1 - np.exp(-beats / 0.14))
        push = float(st["slid"] % 1.0) if scene != 1 else 0.0
        side = 0.5 * st["back"] if scene == 2 else 0.0          # front and back walls take turns
        wide = float(st["wide"])
        gap = np.abs((half * points - push + side + 0.5) % 1 - 0.5) * 2
        wall = np.clip((wide - gap) * (36 / points), 0, 1)
        rim = wall * (gap > wide - 0.055 * points)
        st["bend"] = (st["bend"] + beats / 24) % 1.0
        lean = float(0.31 * np.sin(2 * np.pi * st["bend"]))        # over the top, from one post to the other and back
        bent = np.zeros_like(half)
        for k in range(2 if late else 1):
            way = 1 - 2 * k
            mid = way * lean + way * 0.22 * st["deep"]
            off = np.abs((st["turn"] - mid + 0.5) % 1 - 0.5)
            bent = np.maximum(bent, np.clip((0.105 - off) * 40, 0, 1) + np.clip((0.068 - off) * 60, 0, 1))
        room = 1 - np.clip(bent, 0, 1)                          # a dark ditch either side of it
        body, line = (white, lemon) if late else (lemon, white)
        beat = float(0.95 + 0.35 * ear.thump)
        body += wall * room * front * ((0.60 if late else 0.85) * storm * beat * dim)
        line += rim * room * (0.95 * front + 0.32 * st["back"]) * (storm * beat * dim)
        orange += np.clip(bent - 1, 0, 1) * (1.15 * front + 0.6 * (1 - front)) * storm
        if s.since < 1.5:                                       # the bend itself: a crack from the top gate down
            crack = np.clip((2.4 * s.since - half) * 9, 0, 1)
            for paint in (white, lemon, orange):
                paint *= 0.05 + 0.95 * crack
            orange += np.clip(1 - np.abs(half - 2.4 * s.since) / 0.07, 0, 1) * front * 1.2
    for paint in (white, lemon, orange):
        paint *= s.light

    # --- the hook: one white block in each half of the plan, exact twins
    if h.note:
        st["count"] += 1
        slot = np.floor((1 - np.clip(h.pitch, 0, 1)) * 6.99) + 0.5 * (st["count"] % 2)
        st["notes"] = st["notes"][-3:] + [[0.0, 0.05 + 0.9 * slot / 6.5]]
    for one in st["notes"]:
        one[0] += 0.0 if h.on and one is st["notes"][-1] else beats
        glow, tail = float(np.exp(-one[0] / 0.35)), float(np.exp(-one[0] / 0.9))
        if tail < 0.04:
            continue
        block = np.clip((0.052 * f.size - np.abs(half - one[1])) * 90, 0, 1) * front
        block = block * float(alive * s.hero_light)
        white += block * (1.25 * glow)
        lemon += block * (0.45 * tail * (1 - glow))
    rgb += np.outer(white, c["chalk"]) + np.outer(lemon, c["lemon"]) + np.outer(orange, c["bent"])
