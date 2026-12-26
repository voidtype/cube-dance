"""A cinema full of the same bottle-blond head. Maroon tip-up seats line the floor ring with a peroxide dot on each.
At every "please stand up" one of them springs up a post: yellow hair, white T-shirt, blue jeans, talking with the
voice, swearing it's him. His seat has clapped shut behind him. After four beats somebody else jumps up instead, and
with every chorus gone by one more of them is up at once, arguing in turns.

The drop has the whole house on its feet: four clones jumping against each other on the posts, and a balcony of blond
heads along the top ring that shove their neighbours on every beat, white where the elbows meet. Only one dot at the
back stays in its seat, acid green-white, not moving. Then the row does a wave round the posts, and at last
everybody ducks, the heads crowd over to one corner to stare, and the quiet one stands up, twice as tall as the rest."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Real Slim Shady", "artist": "Eminem", "bpm": 104.48, "seconds": 284}
SWATCHES = {"seat": "#8c0016", "blond": "#ffd91a", "shirt": "#f4f6ff", "jeans": "#1238e0", "acid": "#b8ff1c"}
SIDE, LAP = 2.7, 10.8
SITTING, WAIST = -0.92, 0.22
REAL = 10  # the seat of the one who says nothing, in the middle of the back row
ORDER = (0, 2, 3, 1, 3, 0, 1, 2)  # who thinks it's his turn


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    # metres round a ring: side 0 is x+, then z+, x-, z-. Post k stands where side k ends.
    flat = np.abs(x) >= np.abs(z)
    side = np.where(flat, np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, (z, -x, -z, x))
    u = side * SIDE + along + SIDE / 2
    floor, top = np.flatnonzero(y < -0.94), np.flatnonzero(y > 0.94)
    posts = []
    for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        posts.append(np.flatnonzero((x * sx > 0.94) & (z * sz > 0.94)))
    seats = np.array([k * SIDE + v for k in range(4) for v in (0.62, 1.35, 2.08)])
    gap = np.abs((u[floor, None] - seats + LAP / 2) % LAP - LAP / 2)
    near = gap.argmin(axis=1)
    alone = np.minimum(gap[:, REAL], 9)
    return {"hero": Hero("voice"), "score": Score(), "at": Place(cube), "floor": floor, "top": top, "posts": posts,
            "tall": [y[p] for p in posts], "utop": u[top].astype(np.float32), "near": near,
            "gap": gap[np.arange(len(floor)), near], "cushion": y[floor] < -1.15, "T": np.full(4, SITTING), "V": np.zeros(4),
            "alone": alone, "shut": np.zeros(12), "clap": np.zeros(12), "heads": np.arange(8) * LAP / 8 + 0.68, "speed": np.zeros(8),
            "elbow": 0.0, "say": 0.0, "talker": 0, "count": 0, "nod": 0.0, "real": SITTING, "realv": 0.0, "breath": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def person(rgb, idx, y, top, colours, bright, shirt, legs):
    """Hair, T-shirt and jeans down to the floor, with hard gaps between."""
    d = top - y
    hair = ramp(d * 30) * ramp((0.36 - d) * 30)
    tee = ramp((d - 0.42) * 30) * ramp((0.92 - d) * 30)
    leg = ramp((d - 0.98) * 30)
    rgb[idx] = (hair * bright)[:, None] * colours[0] + (tee * shirt)[:, None] * colours[1] + (leg * legs)[:, None] * colours[2]


def spring(at, speed, goal, beats, stiff=95.0, loose=9.5):
    for _ in range(3):
        speed = speed + (stiff * (goal - at) - loose * speed) * beats / 3
        at = at + speed * beats / 3
    return at, speed


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["T"][:], st["V"][:], st["shut"][:] = SITTING, 0, 0
        st["real"], st["realv"] = SITTING, 0.0
    party = s.storm > 0.62 and s.drops > 0
    scene = (s.scene + 1 + (s.drops - 1) % 2) % 3 if party else -1  # every other chorus begins with the wave
    st["breath"] += beats
    st["nod"] *= np.exp(-beats / 0.3)
    st["say"] *= np.exp(-beats / 0.35)
    st["elbow"] *= np.exp(-beats / 0.3)
    if ear.beat:
        st["count"] += 1
        st["nod"] = 1.0
    n = st["count"]
    if h.note:
        st["say"] = 1.0

    # --- who is on his feet
    up, goal = np.zeros(4, bool), np.full(4, SITTING)
    if scene == 0:
        up[:] = True
        hop = (np.arange(4) + n) % 2 == 0
        goal = np.where(hop, 0.98, 0.10)
    elif scene == 1:  # the wave, one post a beat, each down again after three
        up[[n % 4, (n - 1) % 4, (n - 2) % 4]] = True
        goal[(n - 2) % 4], goal[(n - 1) % 4], goal[n % 4] = -0.2, 0.75, 1.3
    elif scene == 2:
        goal[:] = -0.62  # everybody ducks
        up[:] = True
        up[3] = False
    else:
        turn = n // 4
        for k in range(min(3, 1 + s.drops)):
            i = ORDER[(turn + 3 * k) % 8]
            up[i] = True
            goal[i] = WAIST + (0.16 * st["say"] if k == turn % 2 or s.drops == 0 else 0)
        if h.note and h.since == 0:
            st["talker"] += 1
    st["T"], st["V"] = spring(st["T"], st["V"], goal, beats)

    # --- the seats: open and maroon with a head on each, or clapped shut
    empty = np.zeros(12, bool)
    empty[np.arange(4) * 3 + 2] = up
    if scene == 0:
        empty[:] = True
    elif scene == 1:
        empty[np.arange(4) * 3 + 1] = up
        empty[(np.arange(4) * 3 + 3) % 12] = up
    empty[REAL] = scene == 2
    now = st["shut"] + (empty - st["shut"]) * (1 - np.exp(-beats / 0.10))
    st["clap"] = np.where(empty & (st["shut"] < 0.5) & (now >= 0.5), 1.0, st["clap"] * np.exp(-beats / 0.25))
    st["shut"] = now
    near, gap = st["near"], st["gap"]
    wide = (0.31 - 0.27 * now)[near]
    seat = ramp((wide - gap) * 40)
    lamp = (0.0 if party else 0.42) * (1 - 0.35 * now) + 1.1 * st["clap"]
    lamp[REAL] = 0
    rgb[st["floor"]] = (seat * lamp[near] * np.where(st["cushion"], 1, st["clap"][near]))[:, None] * c["seat"]
    sway = 0.07 + 0.05 * st["nod"] * ((np.arange(12) + n) % 2)
    head = ramp((sway[near] - gap) * 40) * (1 - now[near]) * (near != REAL) * (not party or st["alone"] > 0.7)
    dim = 0.25 if scene == 2 else 0.6
    rgb[st["floor"]] = np.maximum(rgb[st["floor"]], (head * dim)[:, None] * c["blond"])

    # --- the balcony: blond heads on the top ring, shoving on the beat
    if party:
        p, v = st["heads"], st["speed"]
        k = np.arange(8)
        if scene == 2:  # all crowd over the corner where he stands
            aim = 3 * SIDE + SIDE + (k - 3.5) * 0.36
            pull = 14.0
        else:
            aim, pull = k * LAP / 8 + 0.68, 30.0
            if ear.beat:
                lurch = 2.9 if scene == 0 else 1.9
                v = v + (np.where((k + n) % 2, lurch, -lurch) if scene == 0 else lurch * (1 if n // 4 % 2 else -1))
                st["elbow"] = 1.0 if scene == 0 else 0.0
        off = (aim - p + LAP / 2) % LAP - LAP / 2
        for _ in range(2):
            v = v + (pull * off - 5.0 * v) * beats / 2
            p = p + v * beats / 2
            off = (aim - p + LAP / 2) % LAP - LAP / 2
        st["heads"], st["speed"] = p % LAP, v
        d = np.abs((st["utop"][:, None] - st["heads"].astype(np.float32) + LAP / 2) % LAP - LAP / 2)
        d = d.min(axis=1)
        blond = ramp((0.15 - d) * 40)
        arms = ramp((d - 0.19) * 40) * ramp((0.27 + 0.30 * st["elbow"] - d) * 40)
        rgb[st["top"]] = (blond * (0.95 if scene != 2 else 0.6))[:, None] * c["blond"] \
            + (arms * (0.25 + 0.6 * st["elbow"]) * (scene != 2))[:, None] * c["shirt"]
    # --- the clones on the posts
    rgb *= s.light
    loud = s.hero_light
    trio = (c["blond"], c["shirt"], c["jeans"])
    for i in range(4):
        if scene == 2 and i == 3 or st["T"][i] < SITTING + 0.06:
            continue
        mine = party or st["talker"] % max(1, min(3, 1 + s.drops)) == [j for j in range(4) if up[j]].index(i) if up[i] else False
        hair = 0.75 + 0.25 * (h.level if mine else 0)
        tee = (0.55 if party else 0.22) + 0.75 * (st["say"] if mine else 0) * (0.5 if party else 1)
        if scene == 2:
            hair, tee = 0.5, 0.12
        person(rgb, st["posts"][i], st["tall"][i], st["T"][i], trio, hair * loud, min(1, tee) * loud, (0.6 if party else 0.45) * loud)

    # --- the real one: a still dot at the back, until he stands up himself
    st["real"], st["realv"] = spring(st["real"], st["realv"], 1.36 if scene == 2 else SITTING, beats, 28.0, 7.5)
    acid = c["acid"] * 0.55 + 0.45
    if party and scene != 2:
        d = st["alone"]
        rgb[st["floor"]] += (ramp((0.18 - d) * 40) * loud)[:, None] * acid \
            + (ramp((d - 0.24) * 40) * ramp((0.66 - d) * 40) * 0.8 * loud)[:, None] * c["acid"]
    elif not party:
        d = st["alone"]
        glow = 0.42 + 0.10 * np.sin(0.4 * st["breath"])
        rgb[st["floor"]] += (ramp((0.12 - d) * 40) * glow * loud)[:, None] * acid
    if st["real"] > SITTING + 0.08:
        y, idx = st["tall"][3], st["posts"][3]
        d = st["real"] - y
        body = ramp(d * 30)
        hair = body * ramp((0.55 - d) * 30)
        rest = ramp((d - 0.63) * 30) * (0.65 + 0.35 * st["say"])
        rgb[idx] = ((hair * loud)[:, None] * acid + (rest * loud)[:, None] * c["acid"])
