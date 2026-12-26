"""Ninety-nine dots where a hundred should be. The intro counts them in, one a beat: each new dot runs white
along the brass row to its place, while the front posts keep the score like an abacus, ones on the right and
tens on the left. It stops at ninety-nine, nine blocks and nine, with one black gap. From then on the
neighbours shuffle over to fill it, four a beat, which only moves the gap. Every chop of the sample
shoves the whole row from the gap outwards. In a breakdown the gap yawns open and the missing one drifts about in it.

At the drop the hundredth falls down the front post, hot white, and everything locks tight. The knock runs through the
row and pops one out at the far end, which falls down the same post and knocks again: a machine that needed exactly a hundred.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "99 (Tim Green Remix)", "artist": "Cassius", "bpm": 125.98, "seconds": 426}
SWATCHES = {"brass": "#f09a12", "hot": "#fffaf0", "patina": "#0c8f78"}
ROW = 100
# The row starts under the front right post, goes right round the back and ends on top of that post
PATH = (5, 1, 0, 4, 6, 2, 3, 7)
FRONT = np.r_[np.arange(86, 100), np.arange(0, 14)]      # the slots the crowd is nearest to


def bar(v, low, high, side=0.012):
    return np.clip((v - low) / side + 0.5, 0, 1) * np.clip((high - v) / side + 0.5, 0, 1)


def setup(cube):
    g = Place(cube)
    xyz = np.stack((g.x, g.y, g.z), 1)
    path = np.full(cube.n, -1.0, np.float32)
    for leg, (a, b) in enumerate(zip(PATH[:-1], PATH[1:])):
        ends = [np.array([1 if n & bit else -1 for bit in (4, 2, 1)]) for n in (a, b)]
        axis = int(np.flatnonzero(ends[0] != ends[1])[0])
        rest = [k for k in range(3) if k != axis]
        on = (path < 0) & np.all(xyz[:, rest] * ends[0][rest] > 0.70, axis=1)
        path[on] = leg + np.clip((1 + xyz[on, axis] * ends[1][axis]) / 2, 0, 0.9999)
    front_post = (np.abs(g.x) > 0.70) & (g.z > 0.70)
    row = np.flatnonzero((path >= 0) & ~(front_post & (np.abs(g.y) < 0.70)))
    spot = path[row] / 7 * ROW
    slot = spot.astype(int)
    near = np.full(ROW, 0.22)
    near[FRONT] = 1.0
    near[84:86] = 1.0           # the far top corner
    order = np.stack((np.arange(50), 99 - np.arange(50)), 1).ravel()   # filled from the front, both ends at once
    posts = []
    for way in (-1, 1):
        idx = np.flatnonzero((g.x * way > 0.70) & (g.z > 0.70) & (np.abs(g.y) < 0.72))
        h = np.clip((g.y[idx] / 0.70 + 1) / 2, 0, 0.9999)
        posts.append((idx, h, (h * 10).astype(int), ((h * 10) % 1 < 0.74).astype(np.float32)))
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "row": row, "slot": slot, "near": near,
            "part": spot - slot, "order": order, "posts": posts, "heat": np.zeros(ROW), "blocks": np.zeros((2, 10)),
            "count": 0, "gap": 0, "way": 1, "todo": 0, "step": 0.0, "ones": 9, "tens": 9, "runner": None,
            "waves": [], "pulses": [], "locked": False, "ball": 9.0, "beat": 0, "yawn": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(count=0, runner=None, waves=[], pulses=[], locked=False, ball=9.0, yawn=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    st["clock"] += beats
    heat, blocks = st["heat"], st["blocks"]
    heat *= np.exp(-beats / (0.10 if st["locked"] else 0.55))
    blocks *= np.exp(-beats / (0.18 if st["locked"] else 0.5))
    here = np.arange(ROW)

    # --- where we are ------------------------------------------------------------------
    if s.drop:
        st.update(locked=True, count=100, ball=9.0, pulses=[0.0], beat=0, waves=[], yawn=0.0, runner=None)
        blocks[:] = 1.0
    elif st["locked"] and s.calm > 6:
        st.update(locked=False, count=99, gap=8, ones=9, tens=9)      # one has gone missing again
    locked, count = st["locked"], st["count"]
    quiet = s.calm > 6 and not locked
    st["yawn"] += ((1.0 if quiet else 0.0) - st["yawn"]) * (1 - np.exp(-beats / (6.0 if quiet else 0.8)))
    yawn = st["yawn"]

    if ear.beat:
        st["beat"] += 1
        if locked and not s.drop:
            st["ball"] = 0.0
            st["pulses"] = st["pulses"][-3:] + [0.0]
        elif not locked and count < 99:
            st["count"] = count = count + 1
            st["runner"] = [0.0, int(st["order"][count - 1])]
            blocks[1, (count - 1) % 10] = 1.0
            if count % 10 == 0:
                blocks[0, count // 10 - 1] = 1.0
        elif not locked and not quiet:
            st["todo"] = 4
            for name, side in (("ones", 1), ("tens", 0)):
                if side or st["beat"] % 4 == 0:     # a block shuffles over, and the gap is next door
                    old = st[name]
                    step = 1 if (st["beat"] // (4 if side == 0 else 1)) // 9 % 2 else -1
                    new = old + step if 0 <= old + step <= 9 else old - step
                    st[name], blocks[side, old] = new, 1.0
    level = np.zeros(ROW)

    # --- the row ---------------------------------------------------------------------------
    if not locked:
        level[st["order"][:count]] = 1.0
        if st["runner"]:
            run = st["runner"]
            run[0] += beats / 0.8
            level[run[1]] = run[0] >= 1
            to = run[1] if run[1] < 50 else run[1] - 99
            at = to * min(1.0, run[0]) ** 0.8
            place = at if to >= 0 else 99 + at
            heat[:] = np.maximum(heat, np.clip(1.6 - np.abs(here - place), 0, 1))
            if run[0] >= 1:
                st["runner"] = None
        elif count >= 99:
            st["step"] -= beats
            if st["todo"] and st["step"] <= 0:
                st["todo"] -= 1
                st["step"] = 0.13
                old = st["gap"]
                if not 0 <= old + st["way"] < len(FRONT):
                    st["way"] = -st["way"]
                st["gap"] = old + st["way"]
                heat[FRONT[old]] = 1.0
            gap = FRONT[st["gap"]]
            level[:] = 1.0
            level[gap] = heat[gap] = 0.0
            if yawn > 0.02:
                far = np.abs((here - 93 + 50) % ROW - 50)       # it opens in the middle of the roof beam
                mouth = 6.4 * yawn
                level *= far > mouth
                level[(far > mouth) & (far < mouth + 1.0)] = 2.2
                level *= 1 - 0.35 * yawn * (0.5 + 0.5 * np.sin(TAU * (here / 25 - st["clock"] / 8)))
        # A chop of the sample shoves everybody, from the gap outwards
        if h.note and count > 4:
            st["waves"] = st["waves"][-3:] + [0.0]
        centre = FRONT[st["gap"]] if count >= 99 else 0
        away = np.abs((here - centre + 50) % ROW - 50)
        for k, age in enumerate(st["waves"]):
            heat[:] = np.maximum(heat, np.clip(1.3 - np.abs(away - 26 * age) / 1.6, 0, 1) * (level > 0) * 0.9 * np.exp(-age))
        st["waves"] = [age + beats for age in st["waves"] if age < 2]
        level *= 0.62
    else:
        act = (int(s.scene) + max(0, s.drops - 1)) % 4
        for age in st["pulses"]:        # the knock, going through at fifty dots a beat
            behind = 52 * age - here
            hot = np.where(behind >= 0, np.clip(1.4 - behind / 6, 0, 1), 0)
            level[:] = np.maximum(level, np.where(behind >= 0, np.clip(1.3 - behind / 16, 0, 1), 0))
            heat[:] = np.maximum(heat, hot)
            if s.drops >= 2:            # later on there's one coming the other way too
                heat[:] = np.maximum(heat, 0.8 * hot[::-1])
        st["pulses"] = [age + beats for age in st["pulses"] if age < 2.3]
        if act == 0:
            level[:] = np.maximum(level, 0.95 if s.since < 3 else 0.26)
        elif act == 1:                  # in tens, marching a place a beat
            level[:] = np.maximum(level * 0.6, ((here - st["beat"] * 2) % 10 < 5) * 0.8)
        elif act == 2:                  # roof and floor by turns
            level[FRONT[:14] if st["beat"] % 2 else FRONT[14:]] = 0.95
        else:                           # only the knock
            level[:] = np.maximum(level, 0.10)

    row, slot, near = st["row"], st["slot"], st["near"]
    dots = 1.0 if locked else (st["part"] < 0.66)
    white = np.clip(heat, 0, 1)
    glow = level * near * (1 - white)
    tone = (c["brass"][None] * (glow * (near > 0.5))[:, None] + c["patina"][None] * (glow * (near < 0.5) * (1.6 if not locked else 2.2 * (level > 0.5)))[:, None]
            + c["hot"][None] * (white * (0.35 + 0.65 * near))[:, None])
    rgb[row] += tone[slot].astype(np.float32) * (np.asarray(dots, np.float32) * alive)[..., None]

    # --- the abacus on the front posts --------------------------------------------------------
    for side, (idx, tall, block, solid) in enumerate(st["posts"]):
        if locked:
            on = np.ones(10) * (0.0 if side else 0.75 if s.since < 3 else 0.28)
            if not side and s.since > 1:    # the knock comes up through the tens as well
                blocks[0] = np.maximum(blocks[0], np.clip(1.5 - np.abs(np.arange(10) - 11 * st["ball"]), 0, 1))
            if act == 1:
                on *= (np.arange(10) + st["beat"]) % 5 < 3
            elif act == 3:
                on *= 0.25
            shine = blocks[side] * (side == 0)
        else:
            many = count // 10 if side == 0 else count % 10
            if count >= 99:
                on = np.ones(10)
                on[st["tens"] if side == 0 else st["ones"]] = 0
                # It loses count in a breakdown, and counts back up when the next drop is near
                keep = 10 * max(np.clip(1 - s.calm / 40, 0, 1), ear.lift) if quiet else 10
                on *= np.arange(10) < max(keep, 1 + (st["beat"] // 2) % 2 if quiet else 1)
            else:
                on = (np.arange(10) < many).astype(float)
            shine = blocks[side] * (on > 0)
            on = on * 0.6
        lit = c["brass"][None] * (on * (1 - shine))[:, None] + c["hot"][None] * shine[:, None]
        rgb[idx] += lit[block].astype(np.float32) * (solid * alive)[:, None]
        empty = 0.0 if locked else 0.20
        rgb[idx] += c["patina"] * ((on[block] == 0) * solid * (tall * 10 % 0.74 < 0.16) * empty * 2 * alive)[:, None]

    rgb *= s.light

    # --- the hundredth -----------------------------------------------------------------------------
    st["ball"] += beats
    idx, tall = st["posts"][1][:2]
    falls = []
    if locked:
        if st["ball"] < 1.0:
            falls.append((1, 1.05 - 1.1 * st["ball"] ** 1.5, 1.0))
            if s.drops >= 2:
                falls.append((0, -0.05 + 1.1 * st["ball"] ** 0.7, 1.0))
    elif s.togo < 4:                    # all dark, and here it comes
        falls.append((1, 1.0 - max(0.0, 1.3 - s.togo) ** 2 / 1.5, 1.0))
    elif yawn > 0.3:                    # it hasn't found the way in yet
        wander = 93 + 4.6 * yawn * np.sin(TAU * st["clock"] / 16) + 0.8 * np.sin(TAU * st["clock"] / 5)
        size = 0.8 + 0.7 * h.level
        blob = np.clip((size - np.abs(st["part"] + slot - wander)) * 4, 0, 1)
        rgb[row] += c["hot"] * (blob * yawn * s.hero_light * alive)[:, None]
    for side, at, power in falls:
        idx, tall = st["posts"][side][:2]
        back = (tall - at) * (1 if side else -1)
        trail = np.where(back > 0, np.clip(1 - back / 0.38, 0, 1) ** 2 * 0.8, 0)
        rgb[idx] += c["brass"] * (trail * power * alive)[:, None]
        rgb[idx] += c["hot"] * (bar(tall, at - 0.07, at + 0.07) * power * alive)[:, None]
