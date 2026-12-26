"""Knife work in four strokes: a long orange carrot with a leafy green tip lies across the front chopping
board while a gleaming chrome cleaver takes three quick thin slices and one huge slow cut — da da da dum
— answered from the opposite side by a second blade. On the drop both chefs chop at once: twin chrome
cleavers slash across the front face while crisp orange carrot coins rain straight down all four posts
and side rails in strict classical marching ranks. Four-on-the-floor kicks march the orange coin ranks,
claps flash chrome blades on the corners, and Beethoven synth stabs slice vertical chrome strokes down
the front."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wolfgang's 5th Symphony", "artist": "Wolfgang Gartner", "bpm": 128.0, "seconds": 450}
SWATCHES = {
    "carrot": "#ff5e08",
    "coin": "#ffa624",
    "leaf": "#2bd947",
    "chrome": "#e8f5ff",
    "board": "#8f5b30",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.58
    back = pz < -0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Long orange carrot lying along front_floor (x < 0.65) with leafy green top on right (x >= 0.65)!
    ff_x = np.ascontiguousarray(px[front_floor])
    carrot_body = (ff_x < 0.65).astype(np.float32)
    carrot_leaf = (ff_x >= 0.65).astype(np.float32)

    return {
        "hero": Hero("stab", 300, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y01": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": np.where(pz[posts] > 0.55, 1.20, 0.50).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "carrot_body": carrot_body,
        "carrot_leaf": carrot_leaf,
        "front_roof": front_roof,
        "phase": 0.0,
        "chop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "stab_t": 9.0,
        "stab_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["chop_t"] = st["kick_t"] = st["snare_t"] = st["stab_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["chop_t"] = 0.0
    st["chop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    rain = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - rain
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: LONG ORANGE CARROT & FOUR-STROKE CHROME CLEAVER (DA-DA-DA-DUM!) ------
    if calm > 0.03:
        c_g = (0.62 + 0.20 * drive) * vis * calm * narrow
        paint(rgb, c["carrot"], st["carrot_body"] * np.float32(c_g), st["front_floor"])
        paint(rgb, c["leaf"], st["carrot_leaf"] * np.float32(c_g), st["front_floor"])

        # 4-stroke rhythm: da-da-da-DUM from left, answered next bar from right!
        bar_idx = int(st["phase"] / 4.0) % 2
        b_u = st["phase"] % 4.0
        sgn = -1.0 if bar_idx == 0 else 1.0
        if b_u < 1.5:
            # Three quick thin slices!
            sl_i = int(b_u * 2.0)
            cx = sgn * (0.75 - 0.22 * sl_i)
            width = 7.5
        elif b_u < 3.2:
            # ONE HUGE SLOW CUT (DUM!)
            cx = sgn * 0.12
            width = 3.2
        else:
            cx, width = sgn * 0.92, 6.0

        cleaver = np.clip(1.0 - np.abs(f_px - np.float32(cx)) * np.float32(width), 0.0, 1.0)
        paint(rgb, c["chrome"], cleaver * np.float32((0.80 + 0.25 * drive) * vis * calm * narrow), st["front_all"])

    # --- 2. THE DROP & STORM: BOTH CHEFS AT ONCE & ORANGE COINS RAINING IN CLASSICAL RANKS! -----
    if rain > 0.03:
        burst = math.exp(-st["chop_t"] / 1.4) if st["chop_t"] < 4.5 else 0.0
        r_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * rain * alive

        # Strict classical marching ranks of orange carrot coins raining straight DOWN all 4 posts!
        fall = (st["phase"] * 0.65) % 1.0
        coins = np.clip(np.sin((st["p_y01"] + np.float32(fall)) * np.float32(25.13)) - np.float32(0.05), 0.0, 1.0) * np.float32(1.15)
        paint(rgb, c["carrot"], coins * st["p_front"] * np.float32(1.05 * r_pow), st["posts"])
        paint(rgb, c["coin"], np.clip((coins - 0.50) * 2.0, 0.0, 1.0) * st["p_front"] * np.float32(0.85 * r_pow), st["posts"])

        # Both chefs' twin chrome cleavers chopping symmetrically from left & right!
        chop_x = 0.22 + 0.68 * abs(math.sin(st["phase"] * math.pi * 0.5))
        twin = np.clip(1.0 - np.abs(np.abs(f_px) - np.float32(chop_x)) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["chrome"], twin * np.float32(0.95 * r_pow), st["front_all"])

        # Raining carrot coins spilling off the board in crisp ranks along the side rails too!
        s_coins = np.clip(np.sin((st["s_z01"] - np.float32(fall)) * np.float32(18.85)) - np.float32(0.20), 0.0, 1.0) * np.float32(1.25)
        paint(rgb, c["coin"], s_coins * np.float32(0.82 * rain * alive), st["side_all"])
        if second:
            paint(rgb, c["leaf"], 0.65 * rain * alive * (0.5 + 0.5 * ear.thump), st["front_corners"])

    # --- 3. FULL-POWER 128 BPM ELECTRO-HOUSE DRUMS & BASS (whenever s.drive is high) ------------
    go = drive * alive * (0.18 + 0.94 * rain) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: crisp downward cleaver-march wave dropping down both front posts!
    if st["kick_t"] < 1.0 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.45 * st["kick_t"]) - (np.float32(1.0) - st["fp_y01"])
        drop_w = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["carrot"], drop_w * np.float32(1.12 * go * k_env), st["front_posts"])
        paint(rgb, c["coin"], drop_w * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE / CLAP: gleaming chrome cleaver flash across front corners & roof!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["chrome"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["chrome"], 0.72 * go * s_env, st["front_roof"])

    # BASS: warm butcher-block chopping board glowing under the carrot rain
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["board"] if rain > 0.4 else c["carrot"], 0.75 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: BEETHOVEN'S 5TH ELECTRO STABS (stays on top via s.hero_light) -------------
    if h.note:
        st["stab_t"] = 0.0
        st["stab_x"] = (h.pitch - 0.5) * 1.55
    st["stab_t"] += beats

    if st["stab_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        s_env = math.exp(-st["stab_t"] / 0.46) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        blade = np.clip(1.0 - np.abs(f_px - np.float32(st["stab_x"])) * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["chrome"], blade * np.float32(s_env * 0.95), st["front_all"])
        paint(rgb, c["coin"], np.clip((blade - 0.5) * 2.0, 0.0, 1.0) * np.float32(s_env * 0.60), st["front_all"])
