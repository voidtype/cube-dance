"""A message in knots that nobody left can read. One thick madder-red cord is twisted along the top
front edge, and strings of undyed wool, ochre and indigo hang from it down the posts and trail over
the floor, each tied with its own numbers: one, four, a gap, seven.

A fingertip of light reads them to the singer. Every syllable moves it one knot further down a string;
at the end it starts the next, none the wiser. When the beat plays, each kick plucks the cord and a
pulse runs down every string while the knots jump like valves. The drop makes the whole thing speak:
all the knots run at once, by turns pumping, rolling and streaming down one post and up the other, the
numbers retie themselves every two bars, and at the end of each phrase it stops dead, unexplained.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What is the meaning", "artist": "", "bpm": 174, "seconds": 228}
SWATCHES = {"madder": "#ff1a14", "wool": "#ffd9a0", "ochre": "#ff8a00", "indigo": "#2338ff", "finger": "#fff6e0"}
LONG, FINE = 1.5, 240  # a string is a post and half the floor; marks per post length


def tie(rng):
    """New numbers for all sixteen strings: groups of knots with gaps. Returns the picture and the knots."""
    cloth, knots = np.zeros((16, int(LONG * FINE)), np.float32), []
    along = np.arange(cloth.shape[1]) / FINE
    for i in range(16):
        at, mine = 0.10 + 0.08 * rng.random(), []
        while at < LONG - 0.08:
            for _ in range(int(rng.choice([1, 2, 3, 4, 5]))):
                if at < LONG - 0.05:
                    mine.append(at)
                at += 0.085
            at += 0.15 + 0.10 * rng.random()
        for k in mine:
            np.maximum(cloth[i], np.clip(2.0 - np.abs(along - k) / 0.016, 0, 1), out=cloth[i])
        knots.append(mine)
    return cloth, knots


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    post, floor, cord = flat == 1, (flat == 0) & (y < 0), (flat == 0) & (y > 0) & (z > 0)
    # Four strings to a post, one on each of its corners. The floor carries on the nearest two.
    outer = np.where(post, np.abs(x) > 0.87, True)
    deep = np.abs(z) > 0.87
    string = (z < 0) * 8 + (x > 0) * 4 + outer * 2 + deep
    along = np.where(post, (1 - y) / 2, 1 + (1 - np.abs(x)) / 2)
    hung = np.flatnonzero(post | floor)
    rope = np.flatnonzero(cord)
    round_ = np.arctan2(y[rope] - 0.87, z[rope] - 0.87)
    cloth, knots = tie(cube.rng)
    return {
        "hero": Hero("voice", 280, 1100), "score": Score(), "rng": cube.rng, "cloth": cloth, "knots": knots,
        "hung": hung, "string": string[hung], "along": np.clip(along[hung], 0, LONG - 0.01).astype(np.float32),
        "front": np.where(z[hung] > 0, 1.0, 0.0).astype(np.float32), "rope": rope,
        "rope_x": x[rope].astype(np.float32), "round": round_.astype(np.float32),
        "ends": np.flatnonzero(at.corner & (y > 0) & (z > 0)),
        "read": 0, "knot": 0, "finger": 0.0, "read_at": np.zeros(16), "shift": np.zeros(16), "goal": np.zeros(16),
        "run": 0.0, "pluck": 9.0, "snare": 0.0, "count": 0, "twist": 0.0,
    }


ORDER = (3, 7, 1, 5, 2, 6, 0, 4)  # the strings nearest the crowd first, left and right in turn


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["pluck"], st["snare"] = 9.0, 0.0
        st["read_at"][:] = 0
    alive = min(1.0, 4 * f.energy)
    loud = max(s.drive, s.storm)
    big = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    hush = 0.35 if s.togo < 4 and s.since > 8 else 1.0
    turn = (s.scene + s.drops) % 3 if big > 0.3 else 0
    stopped = big > 0.5 and (ear.beats - s._began) % 32 >= 30  # the message breaks off

    # --- the beat: pluck the cord, press the valves, tie new numbers
    st["snare"] *= np.exp(-beats / 0.4)
    if ear.beat and loud > 0.4:
        st["count"] += 1
        n = st["count"]
        if not stopped:
            st["pluck"] = 0.0
            sides = (np.arange(16) // 4 + np.arange(16) + n) % 2
            st["goal"] = np.where(sides, 1.0, -1.0) * (0.09 + 0.10 * big)
        if big > 0.5 and n % 8 == 0 or n % 32 == 0:
            st["cloth"], st["knots"] = tie(st["rng"])
    if ear.snap and loud > 0.4:
        st["snare"] = 1.0
    if s.drop:
        st["cloth"], st["knots"] = tie(st["rng"])
        st["pluck"], st["snare"] = 0.0, 1.0
    st["pluck"] += beats * 1.5
    if loud < 0.3:
        st["goal"] = st["goal"] * np.exp(-beats)
    if not stopped:
        st["run"] += beats * 0.42 * big
    ways = np.where(np.arange(16) // 4 % 2, 1.0, -1.0)
    if turn == 1:
        goal = 0.26 * np.sin(np.pi * st["run"] * 1.2 + np.arange(16) * 0.8) * big
    elif turn == 2:
        goal = st["run"] * ways
    else:
        goal = st["goal"]
    gap = goal - st["shift"]
    gap = (gap + LONG / 2) % LONG - LONG / 2  # the shortest way round
    if not stopped:
        st["shift"] = (st["shift"] + gap * (1 - np.exp(-beats / 0.12))) % LONG

    # --- the fingertip: one syllable, one knot
    if h.note:
        st["knot"] += 1
        if st["knot"] >= len(st["knots"][ORDER[st["read"]]]):
            st["knot"], st["read"] = 0, (st["read"] + 1) % 8
            st["finger"] = 0.0
    who = ORDER[st["read"]]
    mine = st["knots"][who]
    st["finger"] += (mine[min(st["knot"], len(mine) - 1)] - st["finger"]) * (1 - np.exp(-beats / 0.15))
    lit = st["read_at"]
    lit *= np.exp(-beats / 6.0)
    lit[who] += (1 - lit[who]) * (1 - np.exp(-beats / 0.3))

    # --- the strings
    string, along = st["string"], st["along"]
    where = (((along - st["shift"][string]) % LONG) * FINE).astype(int) % st["cloth"].shape[1]
    knot = st["cloth"][string, where]
    dye = np.stack((c["indigo"], c["ochre"], c["indigo"], c["wool"]))  # by corner of the post
    dye = np.concatenate((dye, dye[[1, 0, 3, 2]], dye[::-1], dye))
    seen = st["front"] + (1 - st["front"]) * (0.10 + 0.55 * big)
    pulse = np.clip(1.4 - np.abs(along - st["pluck"]) / 0.09, 0, 1) * loud
    thread = 0.05 + 0.13 * loud * (0.4 + 0.6 * ear.rumble) + 0.22 * lit[string] * (1 - 0.6 * big)
    if stopped:
        thread = thread * 0.2
    tied = knot * (0.20 + 0.45 * loud + 0.5 * lit[string] * (1 - big) + (0.25 + 0.2 * st["snare"]) * big)
    level = (thread + tied + 0.55 * pulse) * (0.72 + 0.28 * big) * seen * alive * hush
    colours = dye[string]
    hot = np.clip(knot * (0.08 + 0.55 * st["snare"] * loud), 0, 1)[:, None]
    light = (colours + (c["finger"] - colours) * hot) * level[:, None]

    # --- the cord: two strands of madder, twisted, tightening as the bass pulls
    st["twist"] += beats * (0.05 + 0.35 * loud)
    strand = np.sin(st["rope_x"] * 13 + st["round"] - st["twist"] * 2)
    tug = np.clip(1.4 - np.abs(np.abs(st["rope_x"]) - st["pluck"] * 1.6) / 0.16, 0, 1) * loud
    ply = np.clip(strand * 4 + 0.4 + 2.0 * big, 0.0, 1)
    rgb[st["rope"]] += c["madder"] * (ply * (0.28 + 0.3 * loud * ear.rumble + 0.35 * big) * alive * hush)[:, None]
    rgb[st["rope"]] += c["finger"] * (tug * (0.4 + 0.3 * big) * hush)[:, None]
    # where the outer strings are tied on
    rgb[st["ends"]] += c["madder"] * ((0.12 + 0.75 * st["snare"] * loud) * alive * hush)
    rgb *= s.light

    # --- the reading, on top
    here = string == who
    tip = here * np.clip(1.6 - np.abs(along - st["finger"]) / 0.075, 0, 1) * (0.35 + 0.65 * h.level)
    passed = here * (along < st["finger"]) * 0.22 * (0.4 + 0.6 * h.level)
    keep = 1.0 - 0.45 * tip[:, None]
    light = light * s.light * keep + (c["finger"] * tip[:, None] + colours * passed[:, None]) * alive * s.hero_light
    rgb[st["hung"]] += light
    np.minimum(rgb, 1.0, out=rgb)
