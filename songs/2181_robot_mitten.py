"""A robot darning its own glove, alone. A jointed steel arm comes up a back post and along one top edge, and
works on a red woollen mitten hanging in the corner: every note weaves one more mustard row across the hole.
Two square eyes on the front rail watch the needle, stop to check the mend, and look over at the empty corner.
At the drop it puts the mitten on, the arm shoots up under it and it waves, and from the opposite corner a
second mitten, a blue one, waves back. Stitches of yarn run between them with the tune, and later they
reach out along the roof and clap."""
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
            "lane": np.floor(turn * 8 + 0.02).astype(int) % 8}


def setup(cube):
    ways = {k: way(cube, *k) for k in ((4, 6), (6, 7), (7, 5), (7, 3), (2, 0), (3, 2), (6, 2))}
    inner = np.sign(cube.corner_xyz) * 1.16
    return {"hero": Hero("voice", 250, 1400), "score": Score(fade=False), "ways": ways, "inner": inner,
            "roof": np.flatnonzero(cube.xyz[:, 1] > 0.2), "xyz": cube.xyz[cube.xyz[:, 1] > 0.2].astype(np.float32), "feet": (cube.corner[5], cube.corner[0]),
            "rows": 0, "row_age": 9.0, "check": 0.0, "holes": 0, "reach": 0.4, "look": 0.2, "turned": 0.0,
            "low": 0.0, "hush": 0.0, "rested": False, "lone": 0.0, "on": False, "big": 0.0, "since": 999.0, "times": 0, "kick": 0.0,
            "stitches": [], "side": 0, "glow": 0.0, "idle": 0.0, "blink": 9.0}


def arm(rgb, w, tip, strong, joint, c, dim=0.40):
    """Steel bones with a bright ring at each joint, up to ``tip`` along the edge."""
    a = w["along"]
    bone = (a < tip) * (w["lane"] % 2 == 0)
    rings = np.abs(a[:, None] - np.array([0.30, 0.68, 1.0], np.float32) * tip).min(axis=1)
    rgb[w["idx"]] += c["steel"] * (bone * (rings > 0.045) * dim * strong)[:, None]
    rgb[w["idx"]] += c["rivet"] * ((rings < 0.024) * (0.35 + 0.65 * joint) * strong)[:, None]


def mitten(rgb, st, at, thumb, tone, trim, strong):
    """A striped woollen fist with a thumb."""
    p, roof = st["xyz"], st["roof"]
    dist = np.square(p - at.astype(np.float32)).sum(axis=1)
    near = np.flatnonzero(dist < 0.66**2)
    stripe = np.sqrt(dist[near]) * 6.5 % 1.0 < 0.36
    rgb[roof[near]] = np.where(stripe[:, None], trim * 0.9, tone) * strong
    small = roof[np.square(p - thumb.astype(np.float32)).sum(axis=1) < 0.05]
    rgb[small] = tone * strong


def render(f, rgb):
    st, c, w = f.state, f.colour, f.state["ways"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stitches"].clear()
        st.update(on=False, big=0.0, since=999.0, low=0.0, hush=0.0, rested=False, idle=0.0)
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
    st["hush"] = st["hush"] + beats if st["low"] < 0.22 else 0.0
    st["rested"] = st["rested"] or st["hush"] > 2.5
    if not st["on"] and (s.drop or st["rested"] and st["low"] > 0.36):
        st["on"], st["since"], st["rested"] = True, 0.0, False
        st["times"] += 1
        st["stitches"].clear()
    if st["on"] and (st["hush"] > 3 or s.calm > 8):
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
        arm(rgb, w[4, 6], 1.0, lit * 0.7 * (1 - 0.6 * lone), 0.4 * st["kick"] * s.drive, c, 0.35)
        arm(rgb, w[6, 7], st["reach"], lit * (1 - 0.5 * lone), st["glow"], c, 0.50)
        g = w[7, 5]
        a, lane = g["along"], g["lane"]
        low = 0.20 + 0.07 * (st["holes"] % 3)
        body = (a < 0.72) & ~((a > low - 0.03 + 0.02 * (lane % 3)) & (a < low + 0.30 - 0.02 * (lane % 2)))
        knit = 0.35 + 0.65 * (a * 32 % 1.0 < 0.6)
        cuff = (a > 0.64) & (a < 0.72)
        wool = (body & ~cuff) * knit * (0.34 + 0.10 * s.drive) * (1 - 0.4 * lone)
        rgb[g["idx"]] += (c["wool"] * wool[:, None] + c["cream"] * (cuff * 0.30)[:, None]) * lit
        t = w[7, 3]
        rgb[t["idx"]] += c["wool"] * ((t["along"] > 0.12) * (t["along"] < 0.25) * 0.36 * lit)[:, None]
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
        up = min(1.0, now / 0.8)
        flick = float(np.tanh(2.2 * np.sin(np.pi * now)))  # there and back in two beats, with a stop at each end
        turn = int(now // 4) % 4
        first, second = (turn in (0, 2, 3)), (turn in (1, 2, 3))
        met = now >= 4 or act != 0
        arm(rgb, {**w[7, 5], "along": 1 - w[7, 5]["along"]}, up, big, st["kick"], c, 0.95)
        if met:
            arm(rgb, {**w[2, 0], "along": 1 - w[2, 0]["along"]}, min(1.0, (now - 4) / 0.8) if act == 0 and now < 5 else 1.0, big, st["kick"], c, 0.95)
        a, b = inner[7].copy(), inner[2].copy()
        side = 0 if int(now // 8) % 2 == 0 else 1  # 0 is corner 3, 1 is corner 6
        meet = inner[3] if side == 0 else inner[6]
        clap = 0.0
        if act == 2:
            t8 = now % 8
            go = np.clip((t8 - 1.0) / 3.0, 0, 1) ** 2 * np.clip((7.4 - t8) / 2.4, 0, 1)
            a, b = a + (meet - a) * 0.80 * go, b + (meet - b) * 0.80 * go
            clap = float(np.exp(-(t8 - 4) / 0.8)) if t8 >= 4 else 0.0
        else:
            for p, moving, sign in ((a, first, 1), (b, second, -1)):
                if moving:
                    e = flick * sign
                    p[0 if e > 0 else 2] -= np.sign(p[0 if e > 0 else 2]) * abs(e) * 0.55
        # The yarn that joins them: a single strand each way round the roof, and a stitch for every note
        if h.note:
            st["side"] ^= 1
            st["stitches"] = st["stitches"][-5:] + [[0.0, st["side"]]]
        for k, legs in enumerate((((7, 3), (3, 2)), ((6, 7), (6, 2)))):
            for j, key in enumerate(legs):
                g = w[key]
                along = 1 - g["along"] if key == (6, 7) else g["along"]
                far = (along + j) / 2
                spun = now / 4 if act == 0 and now < 4 else 1.0  # the first wave carries the yarn across
                rgb[g["idx"]] += c["mustard"] * ((g["lane"] % 4 == 1) * (far < spun) * 0.55 * big)[:, None]
                for one in st["stitches"]:
                    if one[1] == k:
                        rgb[g["idx"]] += c["mustard"] * ((np.abs(far - one[0] / 3.0) < 0.055) * 1.1 * big)[:, None]
                if clap > 0.03 and k == side:
                    gap = np.abs(far - 0.5) * 2
                    ray = np.abs(gap - 0.35 - 0.6 * (1 - clap)) < 0.07
                    rgb[g["idx"]] += c["cream"] * (ray * clap * big)[:, None]
        for one in st["stitches"]:
            one[0] += beats
        st["stitches"] = [one for one in st["stitches"] if one[0] < 3.2]
        pop = big * min(1.0, 0.75 + 0.25 * st["glow"] + 0.3 * clap)
        lift = np.array([0, -0.30, 0])
        mitten(rgb, st, a, a + lift + np.array([-0.50, 0, 0]), c["wool"], c["mustard"], pop)
        if met:
            mitten(rgb, st, b, b + lift + np.array([0.50, 0, 0]), c["blue"], c["cream"], pop)
        foot = st["feet"][ear.beats % 2]  # two left feet, tapping
        rgb[foot] += c["steel"] * (1.1 * st["kick"] * big * (met or ear.beats % 2 == 0))
    rgb *= s.light
