"""Temple builders dropping stones. The cube is cut into blocks with dark joints between them. Four-block
pieces in cyan, orange and violet come down the posts a notch at a time, twist a quarter turn halfway and
lock into the floor, until everything is full but one long gap that blinks and waits. At the drop the
straight piece lands and four full rows burn white and vanish from the middle outwards. Then the game runs
fast: every growl throws a stone, rows clear every two bars, and gravity turns on its side. In the second
half of a long drop the stones fall both ways at once, onto the floor and the ceiling.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tetris", "artist": "Doctor P", "bpm": 140.0, "seconds": 219}
SWATCHES = {"cyan": "#00d8ff", "orange": "#ff6a00", "violet": "#8a14ff", "white": "#fff4e0"}
KNOBS = {"blocks": Knob(1.0, 0.3, 1.4), "floor": Knob(1.0, 0.2, 1.4)}
PADS = {"tetris": Pad("fire", "white"), "stone": Pad("fire", "cyan")}
ROWS, CELL = 10, 0.27
# rows from the bottom up, left and right half of the post; and its colour
SHAPES = [([(1, 1), (1, 1), (1, 1), (1, 1)], 0),   # the straight one
          ([(1, 1), (1, 0), (1, 0)], 1), ([(1, 0), (1, 1), (0, 1)], 2), ([(1, 1), (1, 1)], 0),
          ([(1, 1), (0, 1), (0, 1)], 2), ([(0, 1), (1, 1), (0, 1)], 1)]
FALLS = [(1, 1, 0), (0, 1, 0), (1, 1, 1), (2, -1, 0), (1, -1, 0), (0, 0, 1)]  # axis, which end is down, both ends


def setup(cube):
    p = cube.xyz.astype(np.float32)
    ways = []
    for axis, sign, both in FALLS:
        a, b = [i for i in range(3) if i != axis]
        u = p[:, axis] * (sign or 1) + 1.35
        if both:
            u = np.minimum(u, 2.7 - u)
        row = np.clip((u / CELL).astype(int), 0, ROWS - 1)
        lane = (np.abs(p[:, a]) > 0.94) & (np.abs(p[:, b]) > 0.94)
        which = (p[:, a] > 0) * 2 + (p[:, b] > 0) * 1
        quad = (np.abs(p[:, a]) > 1.15) * 2 + (np.abs(p[:, b]) > 1.15) * 1
        on_a = np.abs(p[:, a]) > np.abs(p[:, b])             # this rail is on an a side
        along = np.where(on_a, p[:, b], p[:, a]) + 1.35
        side = np.where(on_a, (p[:, a] > 0) * 2, (p[:, b] > 0) * 2 + 1)
        cell = np.clip((along / CELL).astype(int), 0, ROWS - 1)
        floor, roof = ~lane & (u < 0.42), ~lane & (u > 2.28)
        post_seam = np.abs(u / CELL % 1.0 - 0.5) < 0.40
        rail_seam = np.abs(along / CELL % 1.0 - 0.5) < 0.40
        # one table for everything: posts first, then the floor, then the roof, then nothing
        pick = np.full(cube.n, 240)
        pick[lane] = (row * 16 + which * 4 + quad)[lane]
        pick[floor] = 160 + (side * 10 + cell)[floor]
        pick[roof] = 200 + (side * 10 + cell)[roof]
        ways.append((pick, np.where(lane, post_seam, rail_seam).astype(np.float32)))
    st = {"hero": Hero("bass", 60, 420), "score": Score(), "ways": ways, "fall": 0, "clock": 0.0,
          "clear": 9.0, "gapped": True, "land": 9.0, "big": 0.0, "wait": 0.0, "was": 0, "round": 0.0}
    empty(st)
    st.update(stones=[], next=1, lane=0)
    return st


def empty(st):
    st["ring"] = np.full((4, ROWS), -1)
    st["pile"] = np.full((ROWS, 4), -1)
    st["fresh"] = np.zeros((4, ROWS), np.float32)
    st["laid"] = 0


def lay(st, stone, hold):
    """A stone locks: four blocks of floor by its post, then the posts themselves."""
    st["laid"] += 1
    st["land"] = 0.0
    lane = stone["lane"]
    first = 0 if lane in (0, 1) else 5
    order = [(side, x) for side in (lane & 2, (lane & 1) * 2 + 1, (lane & 2) ^ 2, ((lane & 1) * 2 + 1) ^ 2)
             for x in (range(ROWS) if first == 0 else range(ROWS - 1, -1, -1))]
    put = 0
    for side, x in order:
        if put < (4 if hold else 6) and st["ring"][side, x] < 0 and not (hold and side == 2 and 3 <= x <= 6):
            st["ring"][side, x], st["fresh"][side, x] = stone["tone"], 1.0
            put += 1
    high = int((st["pile"][:, lane] >= 0).sum())
    top = 4 if hold else 6
    st["pile"][high:min(top, high + (1 if hold else 2)), lane] = stone["tone"]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    rng = f.cube.rng
    if f.discontinuity:
        empty(st)
        st.update(stones=[], clear=9.0)
    alive = min(1.0, 3 * f.energy)
    fast = s.drops > 0 and s.storm > 0.35
    tones = np.stack((c["cyan"], c["orange"], c["violet"], c["white"]))

    # --- four full rows go at once
    turn = s.scene % 3 + (3 if s.drops > 1 else 0) if fast else 0
    due = fast and (ear.beat and st["round"] > 7.5 and st["laid"] > 7 or turn != st["was"])
    if s.drop or due or f.pad["tetris"].pressed:
        st["clear"], st["big"] = 0.0, 1.0 if s.drop or f.pad["tetris"].pressed else 0.45
        st["gone"] = (st["ring"].copy(), st["pile"].copy())
        if st["big"] == 1.0:
            for table, rows in zip(st["gone"], (4, 4)):
                table[:rows][table[:rows] < 0] = 0        # the straight piece fills what was missing
        keep = np.full((ROWS, 4), -1)
        if st["big"] < 1:  # two rows go and the rest drops, onto the new floor if gravity has just turned
            keep[:4] = st["pile"][2:6]
            st["gone"][1][2:] = -1
        empty(st)
        st["pile"] = keep
        st["round"] = 0.0
        st["stones"].clear()
        st["old"], st["fall"], st["was"] = (0 if s.drop else st["fall"]), turn, turn
    st["clear"] += step
    st["round"] += step
    st["land"] += step
    st["wait"] -= step

    # --- the game
    pace = 7.0 if fast else 2.0 if s.drive > 0.4 or not s.drops else 1.0
    st["clock"] += step * pace * (alive > 0.15)
    tick = st["clock"] >= 1
    st["clock"] %= 1.0
    ready = st["clear"] > (1.3 if st["big"] == 1.0 else 0.4)
    stones = st["stones"]
    if fast:
        throw = (h.note or ear.kick or ear.snap) and st["wait"] < 0 and len(stones) < 7
    else:
        throw = tick and (not stones or stones[-1]["row"] < 3)
    if ready and (throw or f.pad["stone"].pressed):
        blocks, tone = SHAPES[st["next"]]
        for lane in ((st["lane"], 3 - st["lane"]) if fast else (st["lane"],)):  # fast ones come in pairs, on opposite posts
            stones.append({"blocks": blocks, "tone": tone, "row": ROWS, "lane": lane, "flip": False, "new": 1.0})
        st["next"] = int(rng.integers(1, len(SHAPES))) if not fast else int(rng.integers(0, len(SHAPES)))
        st["lane"] = (0, 3, 1, 2)[((0, 3, 1, 2).index(st["lane"]) + 1) % 4]
        st["wait"] = 0.45
    down = tick or not fast and h.note and s.drive > 0.4    # a growl knocks it down one more
    for one in stones:
        one["new"] *= np.exp(-step / 0.4)
        if down:
            one["row"] -= 1
            one["flip"] = one["row"] < 6
        high = int((st["pile"][:, one["lane"]] >= 0).sum())
        if one["row"] < min(high, 6 if fast else 3):
            lay(st, one, not fast)
            one["done"] = True
    st["stones"] = stones = [one for one in stones if "done" not in one]
    st["fresh"] *= np.exp(-step / 0.5)

    # --- paint the table of blocks
    table = np.zeros((241, 3), np.float32)
    posts, floor, roof = table[:160].reshape(ROWS, 4, 4, 3), table[160:200].reshape(4, ROWS, 3), table[200:240].reshape(4, ROWS, 3)
    thud = np.exp(-st["land"] / 0.35)
    glow = k["floor"] * alive * ((0.24 + 0.25 * thud) if not fast else (0.60 + 0.40 * max(h.level, thud)))
    filled = st["ring"] >= 0
    floor[filled] = tones[st["ring"][filled]] * glow
    floor += c["white"] * (st["fresh"] * 0.8 * alive)[..., None]
    built = st["pile"] >= 0
    posts[built] = (tones[st["pile"][built]] * glow)[:, None]
    if not fast and st["laid"] >= 7:  # the long gap, waiting
        blink = 0.75 * (0.5 + 0.5 * np.cos(2 * np.pi * f.audio.beat)) + 0.08
        floor[2, 3:7] = c["cyan"] * blink * alive
    if not fast and s.calm < 4:  # what's coming next, up on the roof
        side = (0, 1, 3, 2)[st["lane"]]
        roof[side, 3:3 + len(SHAPES[st["next"]][0])] = tones[SHAPES[st["next"]][1]] * 0.22 * alive
    hero = max(s.hero_light, s.light)
    table *= s.light
    for one in stones:
        tone = tones[one["tone"]] + (1 - tones[one["tone"]]) * 0.7 * one["new"]
        for up, (left, right) in enumerate(one["blocks"]):
            r = one["row"] + up
            if 0 <= r < ROWS:
                for half, there in enumerate((left, right)):
                    if there:  # which half of the post, and which way round it has been turned
                        posts[r, one["lane"], [half, half + 2] if one["flip"] else [2 * half, 2 * half + 1]] = tone * k["blocks"] * hero * max(alive, 0.15)
    pick, seam = st["ways"][st["fall"]]
    rgb += table[pick] * seam[:, None]

    # --- the rows going, from the middle outwards
    age, big = st["clear"], st["big"]
    length = 2.4 if big == 1.0 else 0.8
    if age < length and "gone" in st:
        ring, pile = st["gone"]
        gone = np.zeros((241, 3), np.float32)
        hot = np.clip(1.25 - age / (0.3 * length), 0, 1)
        burn = np.clip(tones, 0, 1) + (c["white"] - tones) * hot
        full = np.where(ring >= 0, ring, 0)
        open_ = np.abs(np.arange(ROWS) - 4.5) > 5.5 * np.clip(age / length * 1.7 - 0.55, 0, 1.2)
        gone[160:200] = (burn[full] * (open_ & (ring >= 0))[..., None]).reshape(-1, 3)
        rows = np.arange(ROWS) < 6
        left = rows & (np.arange(ROWS) >= 5 * np.clip(age / length * 2 - 1, 0, 1))
        gone[:160].reshape(ROWS, 4, 4, 3)[:] = (burn[np.where(pile >= 0, pile, 0)] * (left[:, None] & (pile >= 0))[..., None])[:, :, None]
        if big == 1.0:  # the straight piece comes in from the top in one go
            bar = np.abs(np.arange(ROWS) - (9 - 22 * age)) < 2.1
            gone[:160].reshape(ROWS, 4, 4, 3)[bar] = c["cyan"]
        pick, seam = st["ways"][st.get("old", 0)]
        rgb += gone[pick] * (seam * 1.1 * (0.55 + 0.45 * big))[:, None]
    f.light("tetris", c["white"], 0.2 + 0.8 * min(1.0, st["laid"] / 12))
    f.light("stone", tones[SHAPES[st["next"]][1]], 0.9)
