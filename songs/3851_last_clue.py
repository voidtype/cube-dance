"""The last clue in the crossword. The frame is ruled into squares, some of them black. In the quiet
parts a soft pencil fills the white ones a letter at a time, stalls, rubs two out and tries again,
while one long column, the front right post, stays empty with a cursor blinking in it.
The drop is the answer. It falls down that post in ink blue, a square for every hit, and each letter
sends its own crossing word shooting sideways round the frame. When the column is full it starts again
on the other post. Then every eight bars another way to solve it: kicks write across while snares write
down, a chequerboard that flips on the kick, and columns of ink stacked up by the bass.
The second time the empty column is the front left one, and the crossing words are in highlighter.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Answer", "artist": "Klinical", "bpm": 140.0, "seconds": 198}
SWATCHES = {"pencil": "#b9b2a4", "paper": "#fff4dc", "ink": "#0a26ff", "marker": "#ccff00"}
N = 9  # squares to an edge, a corner piece is one of them


def setup(cube):
    g = Place(cube)
    where = np.stack((g.x, g.y, g.z), 1)
    inner = np.abs(where) < 0.75  # past that it's a corner piece, or the thickness of the truss
    place = (where + 0.75) / 1.5 * (N - 2)
    grid = np.where(inner, 1 + np.clip(place.astype(int), 0, N - 3), np.where(where > 0, N - 1, 0))
    ids, first, cell = np.unique(grid @ np.array([81, 9, 1]), return_index=True, return_inverse=True)
    x, y, z = grid[first].T
    k = len(ids)
    axis = inner.argmax(axis=1)  # the way this light's edge runs
    lone = inner.any(axis=1)
    u = place[np.arange(cube.n), axis] % 1.0
    front, post = z == N - 1, ((x == 0) | (x == N - 1)) & ((z == 0) | (z == N - 1))
    corner = post & ((y == 0) | (y == N - 1))
    # Squares from each front post's top or bottom: along the edge, then along the far post, and down the side
    far = {}
    for side in (0, 1):
        out = N - 1 - x if side else x
        for end in (0, 1):
            on = y == (N - 1 if end else 0)
            d = np.where(on & front, out, np.where(on & (out == 0), N - 1 - z, 99))
            other = front & (out == N - 1)
            d = np.where(other & ~on, N - 1 + np.abs(y - (N - 1 if end else 0)), d)
            far[side, end] = np.where(on & (z == 0) & (out > 0), N - 1 + out, d).astype(np.float32)
    black = (cube.rng.random(k) < 0.24) & ~corner & ~(front & post)
    # The order the pencil works in: along the top, down the left, along the bottom, back along both sides
    order = []
    for words in ((front & (y == N - 1), x), (front & (x == 0), N - y), (front & (y == 0), x),
                  ((x == 0) & (y == N - 1), N - z), ((x == N - 1) & (y == N - 1), N - z), (front & (x == N - 1), N - y)):
        idx = np.flatnonzero(words[0] & ~black)
        order += [i for i in idx[np.argsort(words[1][idx])] if i not in order]
    return {
        "hero": Hero("bass", 50, 380), "score": Score(), "cell": cell.reshape(-1), "u": np.where(lone, u, 0.5).astype(np.float32),
        "box": np.where(lone, (u > 0.09) & (u < 0.91), True).astype(np.float32),
        "rule": (lone & ((u < 0.10) | (u > 0.90))).astype(np.float32),
        "x": x, "y": y, "z": z, "k": k, "front": front, "post": post, "corner": corner, "black": black, "far": far,
        "order": np.array(order), "depth": np.where(front, 1.0, 0.5).astype(np.float32),
        "side": (~front & (z > 0)), "luck": cube.rng.random((16, k)),
        "fill": np.zeros(k, np.float32), "goal": np.zeros(k, np.float32), "at": 0, "wrote": 0, "stall": 0.0, "tick": 0.0,
        "column": 1, "letters": 0, "shots": [], "since_hit": 9.0, "across": 9.0, "down": 9.0, "flip": 0, "snaps": 0,
        "full": 0.0, "solved": 9.0, "stamp": 99.0,
    }


def pencil(st, s, h, ear, beats, empty):
    """One letter at a time, with second thoughts."""
    st["tick"] += beats
    st["stall"] -= beats
    pace = 0.45 if ear.lift > 0.5 else 0.9
    if st["stall"] <= 0 and (h.note and st["tick"] > 0.4 or st["tick"] > pace):
        st["tick"] = 0.0
        st["wrote"] += 1
        order = st["order"]
        if st["wrote"] % 9 == 0:  # no, that's not it
            st["goal"][order[[(st["at"] - 1) % len(order), (st["at"] - 2) % len(order)]]] = 0
            st["at"], st["stall"] = (st["at"] - 2) % len(order), 1.5
        else:
            for _ in range(len(order)):  # the answer's own squares are left empty
                here = order[st["at"]]
                st["at"] = (st["at"] + 1) % len(order)
                if not empty[here]:
                    break
            st["goal"][here] = 1
            st["goal"][order[(st["at"] - 36) % len(order)]] = 0  # and the oldest guess goes
    grow = beats / 0.6
    st["fill"] += np.clip(st["goal"] - st["fill"], -grow, grow)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, front, post, depth, white = st["x"], st["y"], st["front"], st["post"], st["depth"], ~st["black"]
    if f.discontinuity:
        st["shots"].clear()
        st["letters"], st["stamp"] = 0, 99.0
        st["fill"][:] = st["goal"][:] = 0
    alive = min(1.0, 3 * f.energy)
    # The bass leaves gaps in a half-time drop. While the chorus is still loud, keep going at full tilt.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    full = 0.9 if chorus and s.drops and f.energy > 0.3 else 0.0
    st["full"] += (full - st["full"]) * (1 - np.exp(-beats / (0.5 if full > st["full"] else 1.5)))
    storm = max(s.storm, st["full"])
    busy = max(s.drive, 0.5 * s.storm, st["full"]) * alive
    second = s.drops > 0 and s.drops % 2 == 0
    act = s.scene % 4
    cross = c["marker"] if second else c["paper"]
    squares = np.zeros((st["k"], 3), np.float32)

    def put(weight, tint):
        np.maximum(squares, np.asarray(weight, np.float32)[:, None] * tint, out=squares)

    # --- hits ------------------------------------------------------------------------
    st["since_hit"] += beats
    for name in ("across", "down", "solved", "stamp"):
        st[name] += beats
    kick, snap = ear.kick, ear.snap
    if kick:
        st["across"], st["flip"] = 0.0, st["flip"] + 1
    if snap:
        st["down"], st["snaps"] = 0.0, st["snaps"] + 1
    hit = s.drop or (kick or snap or h.note) and st["since_hit"] > 0.4 and busy > 0.3
    if s.drop:
        st["column"], st["letters"], st["stamp"] = (0 if second else 1), 0, 0.0
        st["goal"][:] = 0
    if hit:
        st["since_hit"] = 0.0
        if st["letters"] >= N:
            st["letters"], st["column"] = 0, 1 - st["column"]
        st["letters"] += 1
        if st["letters"] == N:
            st["solved"] = 0.0
        st["shots"] = st["shots"][-3:] + [[0.0, st["column"], st["letters"] % 2]]
        if s.drop:
            st["shots"].append([0.0, st["column"], 0])
    column = front & (x == (N - 1) * st["column"])

    # --- the quiet: a pencil, and the column nobody can get --------------------------------
    calm = np.clip(1 - 1.4 * storm, 0, 1) * alive
    wanted = front & (x == (0 if s.drops % 2 else N - 1))
    pencil(st, s, h, ear, beats, wanted)
    if calm > 0.01:
        put(white * depth * calm * 0.55 * (st["fill"] > 0) * ~wanted, c["pencil"])
        newest = st["order"][(st["at"] - 1) % len(st["order"])]
        tip = np.zeros(st["k"])
        tip[newest] = st["fill"][newest]
        put(tip * calm * s.hero_light, c["paper"])
        cursor = wanted & (y == N - 1 - (ear.beats // 4) % N)
        put(cursor * calm * (0.15 + 0.85 * ear.thump) * 0.9, c["ink"])
        if s.drive > 0.2 and storm < 0.6:  # the drums under it press harder
            put(front & (y == 0) & (np.abs(x - 4) < 4.6 * ear.thump) * True, c["ink"] * 0.6 * s.drive * calm)
            put((st["luck"][st["snaps"] % 16] < 0.3) * white * depth * ear.crack * s.drive * calm, c["paper"])

    # --- the answer ----------------------------------------------------------------------------
    if storm > 0.05:
        on = storm * busy
        glow = 0.70 + 0.30 * h.level
        if act == 0:
            done = N - 1 - y < st["letters"]
            landing = y == N - st["letters"]
            put(column * done * glow * on, c["ink"])
            put(column * landing * np.exp(-st["since_hit"] / 0.5) * on, c["paper"])
            last = front & post & ~column  # the bass counts the squares left on the other post
            put(last * (y < 8.0 * h.level) * 0.75 * on, c["ink"])
            put(column * np.clip(1 - st["solved"] / 1.5, 0, 1) * on, cross)
        elif act == 1:
            head = 11 * st["across"]
            hold = np.clip((3.2 - st["across"]) / 1.6, 0, 1)
            rails = ((y == 0) | (y == N - 1)) & ~st["side"]
            way = np.where(y == 0, N - 1 - x, x)
            put(rails * (way < head) * hold * depth * on, c["ink"])
            head = 11 * st["down"]
            put(post * (N - 1 - y < head) * np.clip((3.0 - st["down"]) / 1.6, 0, 1) * depth * on, cross)
            put(st["side"] * ~post * white * (st["z"] > 8 - 8 * h.level) * 0.7 * on, c["ink"])
        elif act == 2:
            odd = (x + y + st["z"] + st["flip"]) % 2 == 0
            put(odd * depth * (0.55 + 0.45 * h.level) * on, c["ink"])
            put(~odd * front * (st["luck"][st["snaps"] % 16] < 0.6) * ear.crack * on, cross)
        else:
            stack = np.where((x == 0) == (st["z"] == 0), y, N - 1 - y)  # up one post, down the next
            put(post * (stack < 1 + 8.5 * h.level) * depth * on, c["ink"])
            head = 10 * st["across"]
            middle = np.abs(x - 4)  # two words that start in the middle and part
            put(front * ~post * (middle < head) * (middle > head - 3) * on, c["paper"])
            put(front * ~post * white * (y == N - 1) * np.clip(1 - st["down"], 0, 1) * on, cross)
        for shot in st["shots"]:
            shot[0] += beats
            gap = 10 * shot[0] - st["far"][shot[1], shot[2]]
            strong = 1.0 if act in (0, 3) else 0.0
            put((gap > 0) * (gap < 5) * depth * strong * on, cross)
            put((gap >= 5) * (gap < 9) * depth * strong * 0.8 * on, c["ink"])
        st["shots"] = [shot for shot in st["shots"] if shot[0] < 2.8]
        if st["stamp"] < 5:  # solved: ink runs through the whole puzzle from that column
            reach = np.minimum(st["far"][st["column"], 0], st["far"][st["column"], 1])
            wet = np.where(column, 0, reach) < 9 * st["stamp"]
            put(wet * depth * np.clip((4 - st["stamp"]) / 2, 0, 1), c["ink"])
            put(column * np.clip(1 - st["stamp"] / 2, 0, 1), c["paper"])

    # --- on to the frame, with gaps between the squares ------------------------------------------
    cell = st["cell"]
    written = np.where(st["fill"][cell] >= 1, 1.0, np.clip((st["fill"][cell] - st["u"]) * 12, 0, 1))
    shape = st["box"] * (written * calm + 1 - calm) if calm > 0.01 else st["box"]
    if calm > 0.01:  # only the pencil is hand-written
        shape = np.where((wanted | front & (y == 0) & (s.drive > 0.2))[cell], st["box"], shape)
    rgb += squares[cell] * shape[:, None]
    ruled = st["rule"] * (front & white)[cell] * (0.10 + 0.25 * calm + 0.30 * wanted[cell] * calm)
    rgb += c["pencil"] * (ruled * max(alive, 0.15))[:, None]
    rgb *= max(s.light, 0.25 * s.hero_light)
