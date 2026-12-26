"""A sage grouse showing off at sunrise. A fan of spiky brown feathers stands up across the back of the cube, and
in front two olive-yellow air sacs swell out either side of a white chest and go bloop, one then the other, on
each bass note. Every eight bars he struts two steps and turns to face another side, to nobody much. The drop
blows both sacs up until they press on the side faces; they slap together, barrump, and shake frost off the
floor. After the second drop he turns every two bars. When it goes quiet he lets himself down, folds his tail
to three feathers, and a thin rose dawn climbs the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Barrump", "artist": "Claude VonStroke", "bpm": 124.0, "seconds": 362}
SWATCHES = {"feather": "#a8400c", "tip": "#ffd3a0", "sac": "#8f9200", "shine": "#fff36b", "frost": "#e4f3ff", "dawn": "#ff4f6d"}
FEATHERS = 11


def setup(cube):
    return {
        "hero": Hero("bass", 45, 200), "score": Score(fade=False), "xyz": cube.xyz.astype(np.float32),
        "grain": cube.rng.random(cube.n).astype(np.float32), "post": np.flatnonzero(cube.posts | cube.corners),
        "r": np.array([0.5, 0.5]), "vr": np.zeros(2), "x": 0.80, "vx": 0.0, "side": 0,
        "yaw": 0.0, "facing": 0, "fan": 0.2, "frost": 0.0, "fall": 0.0, "big": 0.0, "shiver": 0.0, "sun": 0.0, "clap": 0.0,
        "full": 1e-3, "gone": 0.0, "since": 999.0, "drops": 0, "heard": 0.0,
    }


def landed(st, s, f, db):
    """True as the low end comes back after two bars without it. No deck data to lean on here."""
    st["since"] = min(999.0, st["since"] + db)
    wave = f.audio.wave
    if wave is None or len(wave) < 64 or db <= 0:
        go = s.drop
    else:
        run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(run) // 16
        now = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        st["full"] = max(st["full"] * np.exp(-db / 600), st["full"] + (now - st["full"]) * (1 - np.exp(-db / 3)), 1e-3)
        st["heard"] += db
        go = s.drop or st["gone"] > 5.5 and st["heard"] > 24 and now > 0.75 * st["full"]
        st["gone"] = st["gone"] + db if now < 0.5 * st["full"] else max(0.0, st["gone"] - 4 * db)
    if not go or st["since"] < 24:
        return False
    st["since"], st["gone"] = 0.0, 0.0
    st["drops"] += 1
    return True


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    db = 0.0 if f.freeze else min(0.5, f.dt / s.span)
    if f.discontinuity:
        st.update(r=np.array([0.5, 0.5]), vr=np.zeros(2), x=0.80, vx=0.0, frost=0.0, big=0.0, clap=0.0, sun=0.0,
                  full=1e-3, gone=0.0, since=999.0, drops=0, heard=0.0)
    alive = min(1.0, 0.25 + 3 * f.energy)
    drop = landed(st, s, f, db)
    calm = s.drive < 0.5 and st["since"] > 8
    puffed = st["drops"] > 0 and st["since"] < 130 and not calm
    st["big"] += (float(puffed) - st["big"]) * (1 - np.exp(-db / (0.25 if puffed else 2.0)))
    big = st["big"]
    st["shiver"] *= np.exp(-db / 0.4)
    st["frost"] *= np.exp(-db / 1.1)
    st["clap"] *= np.exp(-db / 0.3)
    st["fall"] += db

    # --- strut two steps, then turn ----------------------------------------------------
    in_act = ear.beats % (8 if puffed and st["drops"] >= 2 else 32)
    last = 8 if puffed and st["drops"] >= 2 else 32
    lurch = 0.0
    if not calm:
        if last - 4 <= in_act < last - 2:
            lurch = 0.26
        elif in_act >= last - 2:
            lurch = -0.26
        if ear.beat:
            if in_act == 0 and ear.beats:
                st["facing"] += 1
                st["shiver"] = 1.0
            elif in_act in (last - 4, last - 2):
                st["shiver"] = 1.0
    st["yaw"] += (st["facing"] * np.pi / 2 + lurch - st["yaw"]) * (1 - np.exp(-db / 0.28))
    p = turned(st["xyz"], yaw=st["yaw"])
    px, py, pz = p.T

    # --- the sacs are springs; the bass blows them up ---------------------------------------
    if drop:
        st["r"][:], st["vr"][:], st["fan"], st["frost"], st["clap"] = 0.45, 12.0, 0.1, 1.0, 1.0
    if h.note:
        hit = st["side"]
        st["side"] = 1 - hit
        st["vr"][hit] += 3.0 + 1.0 * big
        st["vr"][1 - hit] += 0.6 + 2.2 * big
        if big > 0.5 and st["since"] > 1.5:
            st["vx"] -= 5.0
    rest = (0.42 if calm else 0.62) + 0.10 * h.level + big * 0.50
    if calm:
        rest += 0.06 * np.sin(np.pi * st["fall"] / 4)
    n = max(1, int(np.ceil(db / 0.04)))
    e = db / n
    for _ in range(n):
        st["vr"] += e * (45 * (rest - st["r"]) - 5.0 * st["vr"])
        st["r"] = np.clip(st["r"] + e * st["vr"], 0.2, 1.5)
        home = 0.80 + 0.08 * big
        st["vx"] += e * (38 * (home - st["x"]) - 4.5 * st["vx"])
        st["x"] += e * st["vx"]
        if st["x"] < 0.42:  # slap!
            if st["vx"] < -1.0 and st["clap"] < 0.2:
                st["clap"], st["frost"] = 1.0, 1.0
            st["x"], st["vx"] = 0.42, abs(st["vx"]) * 0.7

    # --- the tail: spiky feathers across the back ------------------------------------------
    want = 0.32 if calm else 1.0 if st["drops"] or s.opened >= 32 else 0.35 + 0.65 * s.opened / 32
    st["fan"] += (want - st["fan"]) * (1 - np.exp(-db / (0.6 if st["since"] < 4 else 1.5)))
    back = np.flatnonzero((pz < -0.93) & (py > -1.02))
    bx, by = px[back], py[back]
    angle = np.arctan2(bx, by + 1.15) / (1.62 * max(0.05, st["fan"]))  # -1 to 1 across the open fan
    angle = angle + 0.035 * st["shiver"] * np.sin(38 * st["fall"])
    place = (angle + 1) / 2 * FEATHERS
    off = np.abs(place % 1.0 - 0.5) * 2  # 0 on the quill
    reach = np.maximum(np.abs(bx), by)
    out = np.clip((reach - 0.97) / 0.36, 0, 1)
    quill = (np.abs(angle) < 1) & (off < 0.78 - 0.50 * out)
    tail = (0.62 + 0.38 * st["shiver"]) * (1 - 0.35 * h.shine) * alive * (0.6 if calm else 1.0)
    rgb[back[quill & (out < 0.8)]] = c["feather"] * tail
    rgb[back[quill & (out >= 0.8)]] = c["tip"] * tail

    # --- dawn, when it's quiet: a thin line that climbs --------------------------------------
    st["sun"] += (min(1.0, s.calm / 48) * calm - st["sun"]) * (1 - np.exp(-db / (4.0 if calm else 1.0)))
    if st["sun"] > 0.02:
        post = st["post"]
        level = -1.28 + 1.9 * st["sun"]
        y = st["xyz"][post, 1]
        rgb[post[np.abs(y - level) < 0.05]] = c["dawn"] * (0.9 * alive * min(1.0, 4 * st["sun"]))
        under = post[(y < level - 0.12) & ((y * 5.0) % 1.0 < 0.18)]
        rgb[under] = c["dawn"] * (0.35 * alive)

    # --- the white chest, between the sacs ----------------------------------------------------
    front = pz > 0.93
    fluff = front & (np.abs(px) < 0.36 + 0.06 * np.sin(9 * pz + 30 * py)) & (py < -0.9) & (st["grain"] > 0.25)
    rgb[fluff] = c["frost"] * (0.62 * alive)

    # --- frost off the floor --------------------------------------------------------------------
    if st["frost"] > 0.04:
        lift = 1 - (1 - st["frost"]) ** 2
        high = -1.3 + 2.0 * (1 - st["frost"]) * np.sqrt(st["frost"]) * 2.2
        g = st["grain"]
        y = st["xyz"][:, 1]
        speck = (g > 0.80) & (y < high + 0.5 * (g - 0.9) * 10 * 0.6) & (y > high - 0.7)
        floor = (y < -1.24) & (g < 0.9 * st["frost"])
        rgb[speck | floor] = c["frost"] * (alive * min(1.0, 0.25 + lift))

    # --- the sacs, last and brightest ---------------------------------------------------------------
    for k, way in enumerate((-1, 1)):
        r = float(st["r"][k])
        wob = 0.05 * float(np.clip(st["vr"][k], -3, 3))  # taller, then wider
        cx, cy, cz = way * st["x"], -0.50 + 0.28 * big, 1.02
        dx, dy, dz = (px - cx) * (1 + wob), (py - cy) * (1 - wob), pz - cz
        d = np.sqrt(dx * dx + dy * dy + dz * dz) - r
        lit = np.flatnonzero(d < 0)
        if not len(lit):
            continue
        power = (0.55 + 0.45 * h.shine) * alive * s.hero_light
        tone = np.where((d[lit] > -0.07)[:, None], c["shine"], c["sac"]) * power
        # a wet highlight, up and to one side
        gleam = np.square(px[lit] - cx - 0.30 * r) + np.square(py[lit] - cy - 0.42 * r) < (0.34 * r) ** 2
        tone[gleam] = c["shine"] * power
        rgb[lit] = tone
    if st["clap"] > 0.05:  # where they meet
        seam = front & (np.abs(px) < 0.10 + 0.12 * st["clap"])
        rgb[seam] = np.maximum(rgb[seam], c["frost"] * (st["clap"] * alive))
    np.clip(rgb, 0, 1, out=rgb)
