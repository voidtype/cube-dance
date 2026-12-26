"""Bulbs that never stay gone. A dim brown layer of soil lies along the floor with cream dots asleep in
it. Every note sung sends up a snowdrop: a thin green stalk on one strip of a post, with a white
bell and a green mark on its lip. They nod on the beat, die back after eight bars, and a crust of blue
frost shuts over the ground from the corners. Each round there are twice as many dots below.

The breakdown is only soil, frost and dots breathing. Before the drop the dots double and double again
until the ice is all that holds them down. The drop throws the crust up the posts in splinters, every
stalk punches up behind it, and the ground turns white from underneath. The second time the bells climb
over the top as well and hang from the whole upper frame.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We'll Be Coming Back (feat. Example)", "artist": "Calvin Harris, Example", "bpm": 128.0, "seconds": 234}
SWATCHES = {"soil": "#6b2f08", "cream": "#ffd48a", "stalk": "#2fae2a", "bell": "#f4f7ff", "frost": "#3fa4ff"}
KNOBS = {"stalks": Knob(0.6, 0.1, 1.2), "soil": Knob(0.5, 0.0, 1.0)}
PADS = {"punch": Pad("fire", "bell")}
ROUND = 32  # beats from first shoot to frost


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T
    rows = [r for r in cube.runs if cube.posts[r.start]]
    stem = np.full(cube.n, -1)
    for i, r in enumerate(rows):
        stem[r] = i
    posts = np.flatnonzero(stem >= 0)
    n = len(rows)
    quarter = np.array([at.quarter[r.start] for r in rows])
    # tall and short next to each other, so the heads never line up
    tall = 0.75 + 1.55 * ((np.arange(n) * 0.618 + 0.13 * quarter) % 1.0)
    # one on each post in turn
    place = np.array([np.count_nonzero(quarter[:i] == quarter[i]) for i in range(n)])
    order = np.lexsort(((quarter * 2) % 4 + quarter // 2, place))
    side = (np.abs(x) > np.abs(z)).astype(int)
    lap = np.where(side, np.where(x > 0, 0, 2) + (np.sign(x) * z / 1.35 + 1) / 2,
                   np.where(z > 0, 1, 3) + (-np.sign(z) * x / 1.35 + 1) / 2) / 4 % 1.0  # once round the floor
    floor = np.flatnonzero(y < -0.95)
    roof = np.flatnonzero(y > 0.95)
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "posts": posts, "stem": stem[posts], "h": (y[posts] + 1.3),
            "n": n, "tall": tall, "order": order, "quarter": quarter, "goal": np.zeros(n), "g": np.zeros(n),
            "v": np.zeros(n), "flare": np.zeros(n), "floor": floor, "lap": lap[floor], "crust": y[floor] > -1.15,
            "grain": at.grain[floor], "arm": np.abs(np.where(side, z, x))[floor] / 1.35, "roof": roof,
            "rlap": lap[roof], "rarm": np.abs(np.where(side, z, x))[roof] / 1.35, "low": y[roof] < 1.15,
            "next": 0, "age": 0.0, "round": 0, "frost": 1.0, "white": 0.0, "nod": 0.0, "burst": 99.0, "over": 0.0,
            "lift": 0.0, "splinter": rng.random(n), "count": 1.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    n = st["n"]
    if f.discontinuity:
        st["goal"][:], st["g"][:], st["v"][:] = 0, 0, 0
        st.update(age=0.0, burst=99.0, white=0.0, next=0, round=0)
    if s.drop or f.pad["punch"].pressed:
        st.update(burst=0.0, age=0.0, frost=0.0, white=1.0, next=0)
        st["goal"][:] = st["tall"]
        st["flare"][:] = 1.0
    st["burst"] += beats
    beating = s.drive > 0.4
    storm = s.storm > 0.5

    # --- the round: shoots, then nothing, then frost ------------------------------------
    st["age"] += beats * beating
    if st["age"] >= ROUND:
        st["age"] = 0.0
        st["round"] += 1
        st["next"] = 0
        if storm:  # they come straight back, all at once
            st["goal"][:] = st["tall"]
            st["burst"], st["white"] = 1.0, 0.7
    dying = st["age"] > ROUND - 5 or not beating and s.calm > 3
    dots = 2 ** min(5, st["round"] + 2)
    if s.togo < 16 and s.calm > 4:
        dots = 2 ** int(np.clip(6 - s.togo / 3.2, 1, 5))
    elif not beating:
        dots = 4
    elif storm:
        dots = 32
    if h.note or ear.beat and ear.beats % 2 == 0 and st["next"] < dots and not storm:
        i = st["order"][st["next"] % n]
        st["next"] += 1
        st["flare"][i] = 1.0
        if storm:
            st["flare"][st["quarter"] == st["quarter"][i]] = 1.0  # the whole clump answers
        if not dying and (storm or st["next"] <= dots) and beating:
            st["goal"][i] = st["tall"][i]
    if dying:
        st["goal"][:] = 0.0
    st["frost"] += ((1.0 if dying or not beating else 0.0) - st["frost"]) * (1 - np.exp(-beats / 1.3))
    if ear.beat:
        st["nod"] = 1.0
    st["nod"] *= np.exp(-beats / 0.4)
    st["flare"] *= np.exp(-beats / 0.6)
    st["white"] += ((0.32 if storm and not dying else 0.0) - st["white"]) * (1 - np.exp(-beats / 3))
    # stalks spring up past their height and settle
    step = min(beats, 0.12)
    push = 42.0 if storm else 14.0
    st["v"] += (push * (st["goal"] - st["g"]) - 7.0 * st["v"]) * step
    st["g"] = np.clip(st["g"] + st["v"] * step, 0, 2.62)

    # --- under the ground ------------------------------------------------------------------
    fl, lap = st["floor"], st["lap"]
    soil = (0.16 + 0.22 * st["grain"]) * ~st["crust"] * f.knob["soil"] * (1.6 - 0.8 * st["white"])
    rgb[fl] += c["soil"] * (soil * alive * 2)[:, None]
    gap = np.abs((lap * dots) % 1.0 - 0.5) / dots * 10.8  # metres from the nearest bulb
    size = 0.085 + 0.9 * st["white"] ** 2
    breath = 0.7 + 0.45 * st["nod"] * s.drive + 0.35 * h.shine
    bulb = np.clip((size - gap) * 25, 0, 1) * (~st["crust"] | (st["white"] > 0.3))
    tone = c["cream"] + (c["bell"] - c["cream"]) * min(1.0, 1.5 * st["white"])
    rgb[fl] += tone * (bulb * min(1.0, breath) * alive * (0.85 - 0.25 * (st["white"] > 0.3)))[:, None]
    # the crust closes from the corners, and it trembles when they push from below
    shut = np.clip((st["arm"] - (1 - 1.05 * st["frost"])) * 14, 0, 1) * st["crust"]
    press = np.clip(1 - s.togo / 12, 0, 1) if s.calm > 4 else 0.0
    cracked = st["grain"] > 0.12 + 0.55 * press
    rgb[fl] += c["frost"] * (shut * cracked * alive * (0.45 + 0.5 * press * st["nod"]))[:, None]

    # --- snowdrops ------------------------------------------------------------------------
    p, k, hh = st["posts"], st["stem"], st["h"]
    sway = 0.10 * st["nod"] * ((ear.beats + st["quarter"]) % 2 if s.scene % 2 else 1.0) * s.drive
    top = (st["g"] - sway * (st["g"] > 0.5))[k]
    up = top > 0.08
    under = top - hh
    stalk = up * (under > 0.40) * (0.5 + 0.3 * st["flare"][k])
    bell = up * (under > 0.0) * (under < 0.36)
    lip = up * (under > 0.27) * (under < 0.36)
    rgb[p] += c["stalk"] * (stalk * f.knob["stalks"] * alive)[:, None]
    shine = 0.50 + 0.5 * np.maximum(st["flare"][k], 0.35 * st["nod"])
    rgb[p] += c["bell"] * (bell * ~lip * shine * alive)[:, None]
    rgb[p] += c["stalk"] * (lip * shine * alive)[:, None]

    # --- the second spring hangs over the top ------------------------------------------------
    hang = 1.0 if s.drops >= 2 and storm and not dying else 0.0
    st["over"] += (hang - st["over"]) * (1 - np.exp(-beats / 1.5))
    if st["over"] > 0.02:
        r = st["roof"]
        cell = (st["rlap"] * 24) % 1.0
        head = np.abs(cell - 0.5) < 0.26
        mark = head & st["low"] & (np.abs(cell - 0.5) < 0.10)
        reach = st["rarm"] > 1 - 1.05 * st["over"]
        turn = 0.45 + 0.55 * (((st["rlap"] * 24).astype(int) + ear.beats) % 3 == 0) * st["nod"]
        rgb[r] += c["bell"] * (head * ~mark * reach * turn * alive)[:, None]
        rgb[r] += c["stalk"] * (mark * reach * turn * alive)[:, None]
    rgb *= s.light

    # --- the punch: splinters of ice thrown up the posts -----------------------------------------
    if st["burst"] < 3:
        b = st["burst"]
        for lag in (0.0, 0.33, 0.6):
            high = 3.4 * np.maximum(0, b * (0.8 + 0.7 * ((st["splinter"] + lag) % 1.0)) - 0.3 * lag)
            chip = np.abs(hh - high[k]) < 0.09
            rgb[p] = rgb[p] * (1 - chip)[:, None] + c["frost"] * (chip * min(1.0, 1.5 - b / 2))[:, None]
    f.light("punch", c["frost"], 0.2 + 0.8 * st["frost"])
