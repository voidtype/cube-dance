"""A robot darning its own glove, alone. A jointed steel arm comes up a back post and along one top edge, and
works on a red woollen mitten hanging in the corner: every note weaves one more mustard row across the hole.
Two square eyes on the front rail watch the needle, stop to check the mend, and look over at the empty corner.
The ball of yarn rolls about on the front floor, swelling with the bass, and a spare arm hangs idle on the left.
At the drop it puts the mitten on, the arm shoots up under it and it waves, and from the other front corner a
second mitten, a big blue one, waves back at once. Yarn runs between them round the whole roof, stitches fly
along it with the tune, two feet stamp out the kick, and later they reach out along the front rail and clap."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "lonely robot edit", "artist": "", "bpm": 126.0, "seconds": 333}
SWATCHES = {"steel": "#5f7d9c", "rivet": "#dff0ff", "wool": "#c4141c", "cream": "#ffdfae", "mustard": "#ffae08",
            "blue": "#1450d8", "eye": "#52f0ff"}
ROWS = 9


def way(cube, a, b):
    """An edge from a to b: its lights, how far along, and which of its strips each is on, counted round it."""
    idx, along = cube.route(a, b)
    axis = int(np.flatnonzero(cube.corner_xyz[a] != cube.corner_xyz[b])[0])
    o = [j for j in range(3) if j != axis]
    mid = np.sign(cube.corner_xyz[a])[o] * 1.16
    p = cube.xyz[idx][:, o] - mid
    turn = np.arctan2(p[:, 1], p[:, 0]) / TAU % 1.0
    return {"idx": idx, "along": along.astype(np.float32), "turn": turn.astype(np.float32),
            "lane": np.floor(turn * 8 + 0.02).astype(int) % 8,
            "yarn": np.isin(np.floor(turn * 8 + 0.02).astype(int) % 8, (1, 2, 5) if {a, b} == {3, 7} else (1, 5)).astype(np.float32)}


def setup(cube):
    ways = {k: way(cube, *k) for k in ((4, 6), (6, 7), (7, 5), (7, 3), (3, 1), (1, 5), (3, 2), (6, 2))}
    inner = np.sign(cube.corner_xyz) * 1.16
    return {"hero": Hero("voice", 250, 1400), "score": Score(fade=False), "ways": ways, "inner": inner,
            "roof": np.flatnonzero(cube.xyz[:, 1] > -0.1), "xyz": cube.xyz[cube.xyz[:, 1] > -0.1].astype(np.float32), "feet": (cube.corner[5], cube.corner[1]), "ball": 0.0, "stamp": [9.0, 9.0], "snap": 9.0,
            "rows": 0, "row_age": 9.0, "check": 0.0, "holes": 0, "reach": 0.4, "look": 0.2, "turned": 0.0,
            "low": 0.0, "hush": 0.0, "rested": 0.0, "bare": 0.0, "mass": 0.0, "sure": True, "lone": 0.0, "on": False, "big": 0.0, "since": 999.0, "times": 0, "kick": 0.0,
            "stitches": [], "side": 0, "glow": 0.0, "idle": 0.0, "blink": 9.0}


def arm(rgb, w, tip, strong, joint, c, dim=0.40, every=2):
    """Steel bones with a bright ring at each joint, up to ``tip`` along the edge."""
    a = w["along"]
    bone = (a < tip) * (w["lane"] % every == 0)
    rings = np.abs(a[:, None] - np.array([0.30, 0.68, 1.0], np.float32) * tip).min(axis=1)
    rgb[w["idx"]] += c["steel"] * (bone * (rings > 0.045) * dim * strong)[:, None]
    rgb[w["idx"]] += c["rivet"] * ((rings < 0.024) * (0.35 + 0.65 * joint) * strong)[:, None]


def mitten(rgb, st, at, thumb, tone, trim, strong):
    """A striped woollen fist with a thumb."""
    p, roof = st["xyz"], st["roof"]
    dist = np.square(p - at.astype(np.float32)).sum(axis=1)
    near = np.flatnonzero(dist < 1.0)
    stripe = np.sqrt(dist[near]) * 4.2 % 1.0 < 0.34
    rgb[roof[near]] = np.where(stripe[:, None], trim * 0.9, tone) * strong
    small = roof[np.square(p - thumb.astype(np.float32)).sum(axis=1) < 0.07]
    rgb[small] = tone * strong


def render(f, rgb):
    st, c, w = f.state, f.colour, f.state["ways"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stitches"].clear()
        st.update(on=False, big=0.0, since=999.0, low=0.0, hush=0.0, rested=0.0, bare=0.0, mass=0.0, idle=0.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)

    # This one has no phrases on the deck, so listen for the bass: gone for a few beats, then back at full weight
    wave = f.audio.wave
    low = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        n = len(total) // 16
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["low"] += (low - st["low"]) * (1 - np.exp(-f.dt / (0.05 if low > st["low"] else 0.25)))
    st["since"] = min(999.0, st["since"] + beats)
    st["mass"] += (low - st["mass"]) * (1 - np.exp(-f.dt / 0.8))
    st["hush"] = st["hush"] + beats if st["low"] < 0.20 else 0.0
    st["bare"] = st["bare"] + beats if st["low"] < 0.13 else 0.0
    st["rested"] = 3.0 if st["bare"] > 1.2 and not st["on"] else max(0.0, st["rested"] - beats)
    if not st["on"] and (s.drop or st["rested"] > 0 and st["low"] > 0.36):
        st["on"], st["since"], st["sure"] = True, 0.0, s.drop
        st["times"] += 1
        st["stitches"].clear()
    if st["on"] and not st["sure"] and st["since"] > 6:  # one boom isn't a drop
        st["sure"] = True
        if st["mass"] < 0.30:
            st["on"], st["times"] = False, st["times"] - 1
    if st["on"] and st["hush"] > 3 and st["since"] > 3:
        st["on"] = False
        st["rows"], st["check"] = 0, 0.0
    lone = st["lone"] = st["lone"] + ((st["hush"] > 2) - st["lone"]) * (1 - np.exp(-beats / 1.0))
    st["big"] += (st["on"] - st["big"]) * (1 - np.exp(-f.dt / (0.03 if st["on"] else 0.6)))
    big, small = st["big"], 1 - st["big"]
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.45)
    st["glow"] = 1.0 if h.note else st["glow"] * np.exp(-beats / 0.8)
    st["row_age"] += beats
    st["idle"] += beats
    st["blink"] = st["blink"] + beats if st["blink"] < 11 else 0.0

    # --- the ball of yarn on the front floor, and the feet: the bass and the kick, whatever else goes on
    if ear.beat:
        st["stamp"][ear.beats % 2] = 0.0
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["stamp"] = [a + beats for a in st["stamp"]]
    st["ball"] += beats * (0.35 + 0.65 * big) * max(0.15, s.drive)
    g = w[1, 5]
    u = g["along"]
    spot = 0.5 + 0.30 * np.sin(st["ball"] * TAU / 8)
    fat = 0.07 + (0.10 + 0.08 * big) * min(1.0, 1.6 * st["low"]) * max(0.2, s.drive)
    wound = (u * 26 + g["lane"] * 0.25 - st["ball"] * 2) % 1 < 0.72
    yarn = (np.abs(u - spot) < fat) * wound + 0.45 * ((u > spot) & (g["lane"] % 2 == 1))
    rgb[g["idx"]] += c["mustard"] * (np.minimum(yarn, 1) * (0.55 + 0.45 * big) * alive * (1 - 0.6 * lone))[:, None]
    if s.drive > 0.3 or big > 0.5:
        for k, age in enumerate(st["stamp"]):  # a stamp shivers out along the floor from under each arm
            if age < 0.9:
                reach = (1 - u if k == 0 else u) - 0.10 - 0.42 * age
                shiver = (np.abs(reach) < 0.07) * (1 - age / 0.9) * (0.45 + 0.55 * big)
                rgb[g["idx"]] += c["rivet"] * (shiver * alive)[:, None]

    # --- alone, darning --------------------------------------------------------------------
    if small > 0.02:
        checking = st["rows"] >= ROWS
        if checking:
            st["check"] += beats
            if st["check"] > 8:  # good. There's always another hole
                st["rows"], st["check"] = 0, 0.0
                st["holes"] += 1
        elif f.energy > 0.05 and (h.note and st["row_age"] > 0.9 or ear.beat and st["row_age"] > 3.6):
            st["rows"] += 1
            st["row_age"] = 0.0
        sew = np.clip(st["row_age"] / 0.7, 0, 1)
        goal = 0.50 if checking else 0.94 - 0.26 * np.clip((st["row_age"] - 0.7) / 0.8, 0, 1)
        st["reach"] += np.clip(goal - st["reach"], -beats * 0.55, beats * 0.55)  # a motor: one speed, then stop
        lit = small * alive
        busy = s.drive * (1 - lone)
        arm(rgb, {**w[3, 1], "along": 1 - w[3, 1]["along"]}, 0.72, lit * (0.25 + 0.75 * busy), st["kick"], c, 0.55 + 0.45 * st["kick"])
        arm(rgb, w[4, 6], 1.0, lit * 0.7 * (1 - 0.6 * lone), 0.4 * st["kick"] * s.drive, c, 0.55)
        arm(rgb, w[6, 7], st["reach"], lit * (1 - 0.5 * lone), st["glow"], c, 0.80)
        g = w[7, 5]
        a, lane = g["along"], g["lane"]
        low = 0.20 + 0.07 * (st["holes"] % 3)
        body = (a < 0.72) & ~((a > low - 0.03 + 0.02 * (lane % 3)) & (a < low + 0.30 - 0.02 * (lane % 2)))
        knit = 0.35 + 0.65 * (a * 32 % 1.0 < 0.6)
        cuff = (a > 0.64) & (a < 0.72)
        wool = (body & ~cuff) * knit * (0.55 + 0.20 * s.drive) * (1 - 0.4 * lone)
        rgb[g["idx"]] += (c["wool"] * wool[:, None] + c["cream"] * (cuff * 0.55)[:, None]) * lit
        t = w[7, 3]
        rgb[t["idx"]] += c["wool"] * ((t["along"] > 0.12) * (t["along"] < 0.25) * 0.60 * lit)[:, None]
        # The mend: rows over and under, the newest drawn by the needle
        row = np.floor((a - low) / 0.030).astype(int)
        thread = ((a - low) / 0.030 % 1.0 < 0.62) & (row >= 0) & (row < st["rows"])
        newest = row == st["rows"] - 1
        order = g["turn"] if st["rows"] % 2 else 1 - g["turn"]
        drawn = np.where(newest, order < sew * 1.02, True)
        over = np.where((lane + row) % 2 == 0, 1.0, 0.45)
        beam = np.clip(1 - np.abs((a - low) - 0.32 * (st["check"] / 3 % 1.0)) / 0.05, 0, 1) if checking else 0.0
        rgb[g["idx"]] += c["mustard"] * (thread * drawn * over * (0.55 + 0.45 * np.maximum(newest * st["glow"], beam)) * lit)[:, None]
        if sew < 1 and st["rows"]:
            tip = thread & newest & (np.abs(order - sew) < 0.13)
            rgb[g["idx"]] += c["rivet"] * (tip * 1.1 * lit)[:, None]
        # Eyes on the front rail: at the work, then over to the corner where nobody is
        away = checking and st["check"] > 3.5 or s.drive < 0.35 and st["idle"] % 16 > 8
        st["look"] += np.clip((0.74 if away else 0.36) - st["look"], -beats * 0.16, beats * 0.16)
        shut = st["blink"] < 0.22 or 0.45 < st["blink"] < 0.62
        d = np.abs(np.abs(t["along"] - st["look"]) - 0.075)
        rgb[t["idx"]] += c["eye"] * ((d < 0.036) * (0.08 if shut else 0.60 + 0.40 * h.shine) * lit)[:, None]

    # --- somebody waves back -----------------------------------------------------------------
    if big > 0.02:
        now, act = st["since"], int(st["since"] // 32) % 3
        if st["times"] % 2 == 0:
            act = (act + 2) % 3  # another time they start by clapping
        inner = st["inner"]
        up = min(1.0, 0.35 + now / 0.6)
        flick = float(np.tanh(2.2 * np.sin(np.pi * now)))  # there and back in two beats, with a stop at each end
        turn = int(now // 4) % 4
        first, second = (turn in (0, 2, 3)), (turn in (0, 1, 3))
        for g in (w[7, 5], w[3, 1]):  # an arm under each, both up from the first beat
            arm(rgb, {**g, "along": 1 - g["along"]}, up, big, st["kick"], c, 0.85, 1 if now < 8 else 2)
        a, b = inner[7].copy(), inner[3].copy()
        clap = 0.0
        if act == 2:  # they slide along the front rail and meet in the middle, every four beats
            t4 = now % 4
            go = np.clip(t4 / 2.0, 0, 1) ** 2 * np.clip((3.8 - t4) / 1.3, 0, 1)
            a[0] -= 0.72 * go * 1.16
            b[0] += 0.72 * go * 1.16
            clap = float(np.exp(-(t4 - 2) / 0.9)) if t4 >= 2 else 0.0
        else:
            for p, moving, sign in ((a, first, 1), (b, second, 1 if act else -1)):
                if moving:  # mirrored at first, together the next time
                    p[0] -= np.sign(p[0]) * 0.42 * (1 + flick * sign)
        # The yarn that joins them: a single strand each way round the roof, and a stitch for every note
        if h.note:
            st["side"] ^= 1
            st["stitches"] = st["stitches"][-5:] + [[0.0, st["side"]]]
        for k, legs in enumerate((((7, 3),), ((6, 7), (6, 2), (3, 2)))):
            for j, key in enumerate(legs):
                g = w[key]
                along = 1 - g["along"] if key in ((6, 7), (3, 2)) else g["along"]
                far = (along + j) / len(legs)
                spun = 0.2 + now / 2 if act == 0 and now < 2 else 1.0  # the first wave carries the yarn across
                yarn = g["yarn"] * (far < spun) * (0.55 + 0.45 * np.exp(-st["snap"] / 0.4))
                for one in st["stitches"]:
                    if one[1] == k and j / len(legs) - 0.1 < one[0] / 3.0 < (j + 1) / len(legs) + 0.1:
                        yarn = np.maximum(yarn, 1.1 * (np.abs(far - one[0] / 3.0) < 0.075))
                rgb[g["idx"]] += np.outer(yarn * big, c["mustard"])
                if clap > 0.03:  # it bursts from the middle of the front rail all the way round the roof
                    gap = np.abs(far - 0.5) * 2 if k == 0 else 1.0 + 3.0 * np.minimum(far, 1 - far)
                    behind = 0.35 + 3.4 * (1 - clap) - gap
                    ray = (behind > 0) & (behind < 1.3)
                    rgb[g["idx"]] += c["cream"] * (ray * min(1.0, 1.3 * clap) * big)[:, None]
        for one in st["stitches"]:
            one[0] += beats
        st["stitches"] = [one for one in st["stitches"] if one[0] < 3.2]
        pop = big * min(1.0, 0.75 + 0.25 * st["glow"] + 0.3 * clap)
        mitten(rgb, st, a, a - np.array([1.22, 0, 0]), c["wool"], c["mustard"], pop)
        mitten(rgb, st, b, b + np.array([1.22, 0, 0]), c["blue"] * 1.25, c["cream"], pop)
        for foot, age in zip(st["feet"], st["stamp"]):  # two left feet, stamping
            rgb[foot] += c["rivet"] * (np.exp(-age / 0.4) * big)
    rgb *= s.light
