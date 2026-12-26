"""The scorer's chart of an afternoon he only pretends to dislike. A lone cream dot walks the floor
of the cube, a step for each sung word, trailing the beads of a silver chain that glint on the
backbeat. Four long indigo shadows climb down the corner posts and stroll along the floor towards
him, very friendly. Then someone mentions cricket. In the chorus every line he sings is hit from the
dot, along the floor, up a post and round to the boundary at the top, bottle green for four and
cherry for six. Each one leaves its mark top and bottom, until the cube is a spoked wheel of runs
and the shadows are fielders, running after the ball. In the second chorus the wheel turns.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dreadlock Holiday", "artist": "10cc", "bpm": 105.13, "seconds": 267}
SWATCHES = {"cream": "#fff1cf", "silver": "#c9dcea", "shadow": "#3a22c8", "four": "#0a9a4a", "six": "#e3123a"}
SPOKES = 12
KEEP = 7  # marks on the chart at once, so the wheel stays open


def wrap(d):
    return (d + 2.0) % 4.0 - 2.0


def setup(cube):
    at = Place(cube)
    x, z, y = at.x, at.z, at.up
    front = np.abs(z) >= np.abs(x)
    # once round the four sides, 0 to 4. The posts are at 0.5, 1.5, 2.5 and 3.5
    w = np.where(front, np.where(z > 0, x / 2, 2 - x / 2), np.where(x > 0, 1 - z / 2, 3 + z / 2)) % 4.0
    pole = at.post | at.corner
    floor, top = np.flatnonzero((y < 0.10) & ~at.post), np.flatnonzero((y > 0.90) & ~at.post)
    posts = [np.flatnonzero(pole & (np.abs(wrap(w - k - 0.5)) < 0.25)) for k in range(4)]
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "w": w.astype(np.float32), "y": y.astype(np.float32),
            "floor": floor, "top": top, "posts": posts, "him": 0.12, "him_to": 0.12, "near": 0.0, "glint": 0.0,
            "shots": [], "marks": [], "count": 0, "wait": 9.0, "field": np.array([0.5, 1.5, 2.5, 3.5]),
            "field_to": np.array([0.5, 1.5, 2.5, 3.5]), "match": False, "turned": 0.0, "turn_to": 0.0}


def hit(st, way, post, past, six):
    """A new line from him, going ``way`` round to a post, up it, and ``past`` a side along the top."""
    corner = post + 0.5
    ground = (way * (corner - st["him"])) % 4.0
    spoke = int(np.floor(((corner + way * past) % 4.0) * SPOKES / 4))
    past = float((way * ((spoke + 0.5) * 4 / SPOKES - corner)) % 4.0)
    st["shots"] = st["shots"][-5:] + [{"from": st["him"], "way": way, "post": post, "ground": ground,
                                       "past": past, "six": six, "spoke": spoke, "gone": 0.0, "down": False}]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, w, y = st["hero"], st["w"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, dt / s.span, f.cube.rng
    if f.discontinuity:
        st["shots"], st["marks"] = [], []
        st.update(near=0.0, match=False, turned=0.0, turn_to=0.0)
    awake = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    floor, top = st["floor"], st["top"]

    # --- he walks. A word is a step
    match = s.drops > 0 and s.storm > (0.35 if st["match"] else 0.6)
    st["wait"] += beats
    if h.note and not match:
        st["him_to"] += 0.09 * way
    st["him_to"] += way * beats * 0.012
    st["him"] += (st["him_to"] - st["him"]) * (1 - np.exp(-beats / 0.15))
    st["glint"] = 1.0 if ear.snap else st["glint"] * np.exp(-beats / 0.45)

    # --- cricket is mentioned
    if s.drop or match and not st["match"]:
        st["marks"], st["shots"], st["wait"] = [], [], 0.0
        first = int(np.floor((st["him"] + 0.5) % 4.0))  # one to every post at once, both ways round
        hit(st, 1, first % 4, 0.5, True)
        hit(st, -1, (first - 1) % 4, 0.5, True)
        hit(st, 1, (first + 1) % 4, 0.2, False)
        hit(st, -1, (first - 2) % 4, 0.2, False)
        match = True
    elif match and h.note and st["wait"] > 0.9:
        st["count"] += 1
        st["wait"] = 0.0
        side = 1 if rng.random() < 0.5 else -1
        near = int(np.floor((st["him"] + 0.5) % 4.0)) - (side < 0)
        six = h.pitch > 0.55 or st["count"] % 4 == 0
        hit(st, side, (near + side * int(rng.random() < 0.35)) % 4, 0.15 + 0.7 * rng.random(), bool(six))
    if st["match"] and not match:
        st["near"] = 0.01  # stumps: the shadows go back to their corners
        st["him_to"] = st["him"] % 4.0
        st["him"] = st["him_to"]
    st["match"] = match

    # --- the shadows: tall on the posts, then long on the floor, one behind the other
    if not match:
        st["marks"] = st["marks"] if ear.beats % 4 else st["marks"][1:] if ear.beat else st["marks"]
        if s.opened > 12 or s.drops:
            st["near"] += beats * (0.4 + 1.2 * ear.thump) * max(0.5, s.drive) / 44
        if st["near"] > 1.25:  # he slips off, and they start again
            st["near"] = 0.15
            st["him_to"] += 2.0 * way
        posts = 0.5 + np.arange(4)
        gap = wrap(st["him"] - posts)
        order = np.argsort(np.argsort(np.abs(gap)))
        sway = 0.03 * np.sin(np.pi * (ear.beats % 2 + min(1.0, 1 - ear.thump)))
        shade = c["shadow"] * ((0.75 + 0.35 * ear.thump * s.drive) * (1 - 0.4 * h.shine) * awake)
        fw = w[floor]
        for k in range(4):
            # they set off one after the other, the last one still up its post when the first is beside him
            if st["near"] <= 0:
                continue
            own = st["near"] * 1.4 - 0.15 * order[k]
            near = float(np.clip(own, 0, 1))
            tall = 0.93 * (1 - near) ** 0.7 * float(np.clip(0.85 + 1.5 * own, 0.18, 1))
            post = st["posts"][k]
            rgb[post[(y[post] < tall)]] = shade
            stop = max(0.0, abs(gap[k]) - 0.24 - 0.16 * order[k])
            tip = stop * near + sway * (near > 0.05)
            tail = max(0.0, tip - 0.55)
            along = np.sign(gap[k]) * wrap(fw - posts[k])
            rgb[floor[(along > tail) & (along < tip)]] = shade

    # --- the chart
    if match:
        if s.drops > 1 or s.scene >= 2:
            st["turn_to"] += (ear.beat and ear.beats % 2 == 0) * way * 4 / SPOKES
        st["turned"] += (st["turn_to"] - st["turned"]) * (1 - np.exp(-beats / 0.18))
    for m in st["marks"]:
        m[2] += beats
        middle = (m[0] + 0.5) * 4 / SPOKES + st["turned"]
        tone = c["six"] if m[1] else c["four"]
        glow = (0.62 + 0.9 * np.exp(-m[2] / 0.5) + 0.25 * ear.thump * s.drive) * (1 - 0.25 * h.shine)
        for ring in (floor, top):
            rgb[ring[np.abs(wrap(w[ring] - middle)) < 0.105]] = tone * glow
    # the shadows are fielders now, and the nearest one goes after the ball
    if match:
        st["field"] += wrap(st["field_to"] - st["field"]) * (1 - np.exp(-beats / 0.7))
        for q in st["field"]:
            rgb[floor[np.abs(wrap(w[floor] - q)) < 0.07]] = c["shadow"] * 0.95
    rgb *= s.light

    # --- the runs, drawn as they're sung
    for shot in st["shots"]:
        whole = shot["ground"] + 1.0 + shot["past"]
        pace = 2.6 if shot["six"] else 2.0  # sides a beat
        before = shot["gone"]
        shot["gone"] += beats * pace
        if before < whole <= shot["gone"]:
            base = int(round(st["turn_to"] * SPOKES / 4))
            spoke = (shot["spoke"] - base) % SPOKES
            st["marks"] = [m for m in st["marks"] if m[0] != spoke][-(KEEP - 1):] + [[spoke, shot["six"], 0.0]]
            who = int(np.argmin(np.abs(wrap(st["field"] - (shot["spoke"] + 0.5) * 4 / SPOKES))))
            st["field_to"][who] = ((shot["spoke"] + 0.5) * 4 / SPOKES) % 4.0
        head = min(shot["gone"], whole)
        fade = float(np.exp(-max(0.0, shot["gone"] - whole) / pace / 0.9))
        if fade < 0.04:
            continue
        tone = c["six"] if shot["six"] else c["four"]
        post = st["posts"][shot["post"]]
        turn = shot["post"] + 0.5
        legs = ((floor, (shot["way"] * (w[floor] - shot["from"])) % 4.0, shot["ground"], 0.0),
                (post, y[post], 1.0, shot["ground"]),
                (top, (shot["way"] * (w[top] - turn)) % 4.0, shot["past"], shot["ground"] + 1.0))
        for idx, v, ends, start in legs:
            on = (v <= ends) & (v + start <= head)
            rgb[idx[on]] = np.maximum(rgb[idx[on]], tone * (1.15 * fade * s.hero_light))
            ball = (v <= ends) & (np.abs(v + start - head) < 0.07) & (shot["gone"] < whole + 0.4)
            rgb[idx[ball]] = c["cream"] * (1.2 * s.hero_light)
    st["shots"] = [q for q in st["shots"] if q["gone"] < q["ground"] + 1 + q["past"] + 8]

    # --- him and his chain, on top of everything
    off = wrap(w[floor] - st["him"])
    size = 0.095 + 0.045 * h.level * h.on
    chain = -way * off
    bead = (chain > 0.13) & (chain < 0.62) & (chain * 13.0 % 1.0 < 0.34)
    shine = 0.22 + 1.0 * st["glint"] * np.clip(1.2 - np.abs(chain - 0.13 - 0.5 * (1 - st["glint"])) / 0.22, 0, 1)
    if not match:
        rgb[floor[bead]] = c["silver"] * (shine[bead] * s.hero_light * awake)[:, None]
    rgb[floor[np.abs(off) < size + 0.045]] = 0.0  # a dark edge round him
    rgb[floor[np.abs(off) < size]] = c["cream"] * ((0.8 + 0.5 * h.level * h.on) * awake * s.hero_light)
