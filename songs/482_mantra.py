"""Cat's cradle. One closed loop of two-ply saffron string is hooked over the corners and lifted into the same
four figures, over and over, twisted tighter each time. The bass is the hands: a pair of crossed strings that
scissor open and shut across the front. Kicks pinch every edge from both hooks to its middle, snares pluck the
front posts. Before a drop the string is drawn thin. On the drop a finger pulls free: no knot any more, only one
plain straight line that is whipped from side to side of the cube, a side a beat. The next drop has two of them,
tearing apart from the middle."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mantra - Mat Zo Remix", "artist": "Noisia/Mat Zo", "bpm": 172, "seconds": 265}
SWATCHES = {"saffron": "#ff9a00", "kumkum": "#e0002e", "bone": "#fff0c8"}
# Corner numbers: 4 is right, 2 is top, 1 is front. Each figure is a closed walk, and all of them use the front.
FIGURES = ((1, 3, 7, 5), (1, 3, 2, 6, 7, 5), (3, 7, 6, 4, 5, 1), (1, 3, 2, 0, 4, 6, 7, 5))


def setup(cube):
    place = Place(cube)
    along, inside, middle = [], [], []
    for walk in FIGURES:
        pos, best = np.zeros(cube.n, np.float32), np.full(cube.n, 9.0, np.float32)
        for leg, start in enumerate(walk):
            idx, gone = cube.route(start, walk[(leg + 1) % len(walk)])
            off = np.abs(gone - 0.5)
            closer = off < best[idx]
            pos[idx[closer]] = (leg + gone)[closer]
            best[idx[closer]] = off[closer]
        along.append(pos)
        inside.append((best < 9).astype(np.float32))
        middle.append(np.where(best < 9, best * 2, 9.0).astype(np.float32))  # 1 at a hook, 0 half way
    front = (place.z > 0.75).astype(np.float32)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": place, "along": along, "in": inside,
            "mid": middle, "paint": np.array([[0.0] * 3] * 3, np.float32), "front": front, "front_posts": front * (np.abs(place.x) > 0.75),
            "run": 0.0, "angle": 0.8, "aim": 0.8, "figure": 0, "was": 0, "change": 9.0, "count": 0,
            "pinch": 9.0, "pluck": 9.0, "whip": 9.0, "way": 0, "ply": 0.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(figure=0, was=0, change=9.0, count=0, pinch=9.0, pluck=9.0, whip=9.0, ply=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    for name in ("change", "pinch", "pluck", "whip"):
        st[name] = min(9.0, st[name] + beats)

    # --- the hands -------------------------------------------------------------------------
    if ear.beat:
        st["count"] += 1
        st["whip"], st["way"] = 0.0, st["way"] + 1
        if st["count"] % 16 == 0:  # the next figure, a little tighter
            st["was"], st["figure"], st["change"] = st["figure"], (st["figure"] + 1) % 4, 0.0
            st["ply"] = (st["ply"] + 0.25) % 2.0
    if ear.kick:
        st["pinch"] = 0.0
    if ear.snap and st["pluck"] > 0.7:
        st["pluck"] = 0.0
    if s.drop:
        st["whip"], st["way"] = 0.0, 0
    if h.note:
        st["aim"] = 0.25 + 1.05 * h.pitch if st["aim"] > 0.75 else 1.32 - 0.5 * h.pitch
    st["angle"] += (st["aim"] - st["angle"]) * (1 - np.exp(-beats / 0.22))
    st["run"] += beats * (0.12 + 0.55 * drive + 0.5 * ear.rumble * drive)

    # The straight line has the drop, then knot and line take turns every eight bars
    line = s.storm * (1.0 if s.since < 32 or s.scene % 2 == 0 else 0.0)
    knot = 1.0 - 0.9 * line
    tight = np.clip(s.togo / 14, 0.0, 1.0) if s.togo < 90 else 1.0  # drawn thin before a drop

    amber, red, white = (np.zeros(at.n, np.float32) for _ in range(3))  # how much of each colour, mixed once below

    # --- the string ------------------------------------------------------------------------
    drawn = min(1.0, st["change"] / 2.0)
    turns = 3.0 + 2.0 * st["ply"]
    for which, there in ((st["figure"], drawn), (st["was"], 1.0 - drawn)):
        if there < 0.02:
            continue
        pos, on, mid = st["along"][which], st["in"][which], st["mid"][which]
        shown = on * np.clip((mid - 1.0 + there * 1.1) * 12, 0, 1)  # new string leaves the hooks and meets half way
        twist = np.sin(2 * np.pi * (turns * pos - st["run"] * 2))
        light = shown * knot * alive * (0.35 + 0.65 * tight)
        amber += (light * np.clip(4 * twist - 1.6, 0, 1) * (0.5 + 0.4 * drive))
        red += (light * np.clip(-4 * twist - 2.6, 0, 1) * (0.35 + 0.5 * drive))
        if st["pinch"] < 1.2 and drive > 0.3:  # pinched from both hooks to the middle of every edge
            band = np.clip(1.8 - np.abs(mid - (1.0 - st["pinch"] / 0.7)) * 16, 0, 1)
            white += light * band * drive * 1.1

    # A plucked post shivers: a standing wave with fewer and fewer bumps lit
    if st["pluck"] < 1.5:
        fade = np.exp(-st["pluck"] / 0.35)
        wave = np.abs(np.cos(np.pi * 2.5 * at.y)) > 0.95 - 0.95 * fade
        red += st["front_posts"] * wave * fade * 1.3 * (0.3 + 0.7 * drive) * tight

    # --- the pull ----------------------------------------------------------------------------
    if line > 0.02:
        way = st["way"] % 4
        axis = at.y if way % 2 == 0 else at.x
        axis = axis if way < 2 else -axis
        two = s.drops % 2 == 0
        head = min(1.0, st["whip"] / 0.45)
        head = head * (2 - head)
        if two:
            axis, front = np.abs(axis), head  # torn apart from the middle
        else:
            front = -1.0 + 2.0 * head
        gap = front - axis
        rope = np.clip(2.0 - np.abs(gap) * 9, 0, 1)
        flat = way % 2 == 0  # a level line is white with an amber tail, an upright one amber with a red tail
        lead, after = (white, amber) if flat else (amber, red)
        lead += rope * line * alive * (1.0 + 0.5 * np.exp(-st["whip"] / 0.4))
        tail = np.clip(gap * 12, 0, 1) * np.clip(1.0 - gap / 0.95, 0, 1) * np.exp(-st["whip"] / 0.7)
        after += tail * line * alive * 1.1

    dim = s.light * (0.55 + 0.45 * tight) * (1 - 0.3 * h.shine * drive * (1 - line))
    amber *= dim
    red *= dim
    white *= dim

    # --- the crossing: the bass opens and shuts it ----------------------------------------------
    a, b = np.sin(st["angle"]), np.cos(st["angle"])
    cross = np.minimum(np.abs(at.x * b - at.y * a), np.abs(at.x * b + at.y * a))
    wide = 0.04 + 0.05 * h.level * drive
    mark = np.clip(1.8 - cross / wide, 0, 1) * st["front"]
    white += (mark * (0.3 + 0.9 * h.level) * (1 - 0.65 * line) * alive * s.hero_light * (0.4 + 0.6 * tight))
    st["paint"][:] = c["saffron"], c["kumkum"], c["bone"]
    rgb += np.stack((amber, red, white), 1) @ st["paint"]
