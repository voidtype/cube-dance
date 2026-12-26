"""A host who won't let the party end. One gold platter lies across the cube at waist height, seen only
where it cuts the four posts, and every kick tips it towards another corner. Three cocktails, plum and
scarlet, stand on it at three of the posts. Each word sung throws one over the top rail to the empty
post. Guests' hands reach up from the floor on the claps and never get there. On the drop the platter is
flung up like a hat, stalls flat against the ceiling as a spinning scalloped ring, then falls back and
spins twice as fast, throwing gleams on the floor and ceiling. The second drop has a second platter
coming up from below to meet it, and the third spins it on its edge like a coin."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Party All The Time - Fedde Le Grand Remix", "artist": "Sharam/Fedde Le Grand", "bpm": 128, "seconds": 386}
SWATCHES = {"gold": "#ffa510", "flash": "#ffe9b0", "plum": "#c410b8", "scarlet": "#ff1428", "hands": "#5a18d8"}
TAU = 2 * np.pi
POSTS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)     # going round, x and z


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    which = ((np.arctan2(p[:, 2], p[:, 0]) / (np.pi / 2) + 2) % 4).astype(int)     # nearest of POSTS
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "p": p, "az": (at.around * TAU).astype(np.float32),
            "which": which, "upright": np.abs(p[:, [0, 2]]).min(axis=1) > 1.12, "level": np.abs(p[:, 1]) > 1.1,
            "slots": [0, 1, 2], "empty": 3, "last": 0, "hops": [],
            "spin": 0.0, "lean": 0.12, "want": 0.12, "way": 0.6, "goal": 0.6, "corner": 0, "bump": 0.0,
            "reach": np.zeros(4), "flick": 0, "roll": 0.0, "throw": 99.0, "scene": 0}


def flung(t):
    """Height of the platter t beats after it was thrown: up fast, hang, fall, one bounce."""
    if t < 1.5:
        return 1.27 * (1 - (1 - t / 1.5) ** 2.5)
    if t < 5:
        return 1.27
    if t < 6.5:
        return 1.27 - 1.27 * ((t - 5) / 1.5) ** 2
    return 0.35 * np.sin(np.pi * (t - 6.5) / 1.5) if t < 8 else 0.0


def lit(rgb, tone, power):
    on = np.flatnonzero(power > 0.004)
    rgb[on] += np.outer(power[on], tone).astype(np.float32)


def render(f, rgb):
    st, h, c, p = f.state, f.state["hero"], f.colour, f.state["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    y, az, which, upright = p[:, 1], st["az"], st["which"], st["upright"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["hops"].clear()
        st["throw"] = 99.0
    act = 3 if s.drops else min(3, s.opened // 32)
    turn = (s.drops - 1) % 3 if s.drops else 0          # which kind of party trick

    # --- where the platter is ----------------------------------------------------------------
    if s.drop or (s.storm > 0.7 and s.scene != st["scene"] and s.since > 20):
        st["throw"] = 0.0                                 # up it goes, and again each eight bars
    st["scene"] = s.scene
    st["throw"] += beats
    high = flung(st["throw"])
    flying = high > 0.9
    if ear.beat:
        st["corner"] = (st["corner"] + (1 if s.opened % 16 < 12 else 2)) % 4
        st["goal"] += ((np.pi / 4 + st["corner"] * np.pi / 2 - st["goal"] + np.pi) % TAU) - np.pi
        st["want"], st["bump"] = 0.20 + 0.10 * act, 1.0
    if s.drive < 0.4:                                     # with no kick it rolls round its rim, slow and shallow
        st["goal"] += beats * 0.45
        st["want"] = 0.30
    elif s.scene % 2 == 1 and s.storm > 0.5:              # like a dropped plate settling
        st["goal"] += beats * np.pi / 2
        st["want"] = 0.60
    st["bump"] *= np.exp(-beats / 0.4)
    st["way"] += (st["goal"] - st["way"]) * (1 - np.exp(-beats / 0.22))
    st["lean"] += ((0.0 if st["throw"] < 6.5 else st["want"]) - st["lean"]) * (1 - np.exp(-beats / 0.35))
    st["spin"] += beats * TAU * (0.06 + 0.065 * s.drive * (s.drops > 0) + (0.12 if st["throw"] < 8 else 0))
    lean = st["lean"]
    if turn == 2 and st["throw"] >= 8 and s.storm > 0.3:  # spun on its edge
        st["roll"] += (1 - st["roll"]) * (1 - np.exp(-beats / 1.0))
    else:
        st["roll"] *= np.exp(-beats / 0.6)
    lean += (np.pi / 2 - lean) * st["roll"]
    way = st["way"] + st["roll"] * st["spin"] * 1.0

    def platter(height, lean, way):
        side = np.sin(lean)
        return np.cos(lean) * (y - height) - (side * np.cos(way)) * p[:, 0] - (side * np.sin(way)) * p[:, 2]

    d = platter(high, lean, way)
    # Where the top of it is on each post, for the glasses and the hands
    tops = high + np.tan(min(lean, 0.7)) * 1.25 * (POSTS @ np.array([np.cos(way), np.sin(way)]))
    tops = np.clip(tops, -1.1, 1.2)

    # --- the guests' hands ---------------------------------------------------------------------
    st["reach"] *= np.exp(-beats / 0.9)
    if ear.snap and act >= 1:
        st["flick"] += 1
        a = st["flick"] % 4
        st["reach"][[a, (a + 2) % 4] if s.storm > 0.5 else [a]] = 1.0
    if st["reach"].max() > 0.03 and not flying:
        r = st["reach"][which]
        tip = -1.3 + (tops[which] + 1.3 - 0.22) * r
        arm = upright * (y < tip)
        lit(rgb, c["hands"], arm * (0.25 + 0.75 * (tip - y < 0.16)) * r ** 0.5 * alive * 0.9)

    # --- gleams thrown off it, once it's spinning --------------------------------------------------
    calmer = max(0.0, s.storm - 0.3) / 0.7
    if calmer > 0.02 and not flying and turn != 2:
        lobe = ((az / TAU * 2 - st["spin"] / TAU * 2 * np.sign(y)) % 1.0) < 0.36
        lit(rgb, c["scarlet"], lobe * st["level"] * (y < 0) * calmer * (0.55 + 0.75 * st["bump"]) * alive)
        lit(rgb, c["plum"], lobe * st["level"] * (y > 0) * calmer * (0.55 + 0.75 * st["bump"]) * alive)

    # --- the platter ----------------------------------------------------------------------------------
    thick = (0.075 + 0.04 * st["bump"] + 0.10 * s.storm) * f.size
    round_ = (az - st["spin"]) / TAU % 1.0
    gleam = round_ < 0.30
    glow = (0.42 + 0.5 * s.drive * st["bump"] + 0.45 * s.storm)
    band = np.abs(d) < thick
    if flying:                                            # flat on the ceiling: a scalloped ring with drinks on it
        ring = band | (np.abs(y - high) < 0.14)
        cell = (round_ * 12) % 1.0
        third = (round_ * 12).astype(int) % 4
        beat = 0.8 + 0.6 * st["bump"]
        lit(rgb, c["gold"], ring * (third % 2 == 0) * (cell < 0.92) * 1.3 * beat * alive)
        lit(rgb, c["plum"], ring * (third == 1) * (cell < 0.75) * 1.2 * beat * alive)
        lit(rgb, c["scarlet"], ring * (third == 3) * (cell < 0.75) * 1.2 * beat * alive)
        # spilt drops running down the posts from it
        fall = (y + 1.6 * st["throw"] + which * 0.65) % 1.3 / 1.3
        lit(rgb, c["gold"], upright * (y < high) * (fall < 0.45) * (1 - fall / 0.6) * 1.0 * alive)
    else:
        lit(rgb, c["gold"], band * np.where(gleam | (st["roll"] > 0.5), 1.0, 0.45) * glow * alive * 1.25)
        lit(rgb, c["flash"], band * gleam * (0.15 + 0.6 * st["bump"] * s.drive) * alive)
        if s.storm > 0.3 and st["roll"] < 0.3:             # spinning so fast it leaves itself behind
            for k in (1, 2):
                late = np.abs(platter(high, lean, way - 0.75 * k)) < thick * 0.6
                lit(rgb, c["scarlet"], late * ~band * (0.95 - 0.3 * k) * s.storm * alive)
        streak = (st["throw"] < 1.5) * upright * (y < high) * (y > high - 1.3)
        if st["throw"] < 1.5:                             # the throw leaves a tail down the posts
            lit(rgb, c["gold"], streak * np.clip(1 - (high - y) / 1.3, 0, 1) * 1.1)
    if turn == 1 and s.storm > 0.3 and st["throw"] >= 6:
        meet = 0.5 + 0.45 * np.cos(np.pi * (ear.beats % 2 + f.audio.beat))
        low = platter(-0.25 - 0.8 * meet, -0.6 * lean, way)
        lit(rgb, c["plum"], (np.abs(low) < thick) * (0.5 + 0.7 * st["bump"]) * s.storm * alive)
    if st["roll"] > 0.3:                                  # the other face of the coin
        coin = platter(0.0, lean, way + np.pi / 2)
        lit(rgb, c["scarlet"], (np.abs(coin) < thick) * st["roll"] * (0.4 + 0.7 * st["bump"]) * alive)

    rgb *= (1 - 0.45 * h.shine) * s.light

    # --- the cocktails, thrown by the voice -----------------------------------------------------------
    if h.note:
        near = [i for i, k in enumerate(st["slots"]) if (k - st["empty"]) % 4 in (1, 3)]
        i = next((i for i in near if i != st["last"]), near[0])
        start, st["slots"][i] = st["slots"][i], st["empty"]
        st["hops"] = [hop for hop in st["hops"] if hop[0] != i] + [[i, start, st["empty"], 0.0]]
        st["empty"], st["last"] = start, i
    away, power = set(), alive * s.hero_light
    tones = (c["plum"], c["scarlet"], c["plum"])
    for hop in st["hops"]:
        hop[3] += beats / 0.8
        i, a, b, t = hop
        if t >= 1.35:
            continue
        if t < 1:
            away.add(i)
        ends = 1.27 - tops[a], 1.27 - tops[b]
        whole = ends[0] + 2.6 + ends[1]
        A, B = POSTS[a] * 1.27, POSTS[b] * 1.27
        glint = np.zeros(len(p), np.float32)
        for k in range(6):
            go = t - 0.055 * k
            if not 0 <= go <= 1:
                continue
            far = (0.5 - 0.5 * np.cos(np.pi * go)) * whole
            if far < ends[0]:
                spot = (A[0], tops[a] + far, A[1])
            elif far < ends[0] + 2.6:
                m = A + (B - A) * (far - ends[0]) / 2.6
                spot = (m[0], 1.27, m[1])
            else:
                spot = (B[0], 1.27 - (far - ends[0] - 2.6), B[1])
            gap = np.square(p - np.array(spot, np.float32)) @ np.ones(3, np.float32)
            np.maximum(glint, (gap < (0.25 - 0.022 * k) ** 2) * (1 - 0.15 * k), out=glint)
        lit(rgb, tones[i], glint * 1.5 * power)
        lit(rgb, c["flash"], (glint > 0.95) * 0.55 * power)
    st["hops"] = [hop for hop in st["hops"] if hop[3] < 1.35]
    if not flying:
        for i, k in enumerate(st["slots"]):
            if i in away:
                continue
            above = y - tops[k]
            glass = upright * (which == k) * (above > thick + 0.05) * (above < thick + 0.36)
            lit(rgb, tones[i], glass * (0.60 + 0.35 * st["bump"] * s.drive + 0.35 * h.shine) * power)
