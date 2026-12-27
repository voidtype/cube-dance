"""A tin mug along the cell bars: seven black-and-white striped uprights stand across the front and a
silver dot rattles over them, each bar ringing as it's struck. The next cell answers from the back.
At the chorus the bars go loose at the knees and swing their hips, with a yellow guard-tower lamp
keeping time."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Jailhouse Rock",
    "artist": "Elvis Presley",
    "bpm": 165.21,
    "seconds": 149,
}
SWATCHES = {
    "stripe": "#eaf0fa",
    "mug": "#aee2ff",
    "cell": "#4678b0",
    "guard": "#ffd824",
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

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    front_posts = np.flatnonzero(at.post & front)
    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    back_posts = np.flatnonzero(at.post & (pz < -0.58))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    bp_y = np.ascontiguousarray(((py[back_posts] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])

    # 7 cell bar x-positions across the front width
    bars_x = np.linspace(-0.84, 0.84, 7, dtype=np.float32)
    # Precompute 7-bar comb along front floor & roof
    bar_comb_f = np.zeros(ff_x.size, dtype=np.float32)
    bar_comb_r = np.zeros(fr_x.size, dtype=np.float32)
    for bx in bars_x:
        bar_comb_f = np.maximum(bar_comb_f, np.clip(1.0 - np.abs(ff_x - bx) / np.float32(0.09), 0.0, 1.0))
        bar_comb_r = np.maximum(bar_comb_r, np.clip(1.0 - np.abs(fr_x - bx) / np.float32(0.09), 0.0, 1.0))

    return {
        "hero": Hero("lead", 398, 1209),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "back_posts": back_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "fp_y": fp_y,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "bp_y": bp_y,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "bar_comb_f": bar_comb_f,
        "bar_comb_r": bar_comb_r,
        "phase": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    swing = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - swing
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: 7 BLACK-AND-WHITE STRIPED BARS + RATTLING SILVER TIN MUG -----------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Crisp black-and-white prison stripes on the front posts + 7 bar marks along roof & floor
        stripes_p = (np.sin(st["fp_y"] * np.float32(28.0)) > 0.15).astype(np.float32)
        paint(rgb, c["stripe"], stripes_p * np.float32((0.46 + 0.18 * drive) * sc), st["front_posts"])
        paint(rgb, c["stripe"], st["bar_comb_f"] * np.float32(0.45 * sc), st["front_floor"])
        paint(rgb, c["stripe"], st["bar_comb_r"] * np.float32(0.42 * sc), st["front_roof"])

        # Call-and-response every 4 beats: front cell rattles tin mug (even bars), back cell answers (odd bars)!
        bar4 = int(st["phase"] // 4.0) % 2
        if bar4 == 0:
            # Silver tin mug rattles left->right across the 7 front bars, each bar ringing as struck!
            mug_x = -0.90 + 1.80 * ((st["phase"] % 4.0) / 4.0)
            mug_f = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(mug_x)) / np.float32(0.20), 0.0, 1.0)
            ring_f = np.clip(1.0 - (np.float32(mug_x) - st["ff_x"]) / np.float32(0.55), 0.0, 1.0) * (st["ff_x"] <= np.float32(mug_x)).astype(np.float32)
            paint(rgb, c["mug"], (mug_f + st["bar_comb_f"] * ring_f * np.float32(0.75)) * np.float32(1.05 * sc), st["front_floor"])
            paint(rgb, c["mug"], np.clip(1.0 - np.abs(st["fr_x"] - np.float32(mug_x)) / np.float32(0.24), 0.0, 1.0) * np.float32(0.85 * sc), st["front_roof"])
        else:
            # The next cell answers from the back!
            ans_y = (st["phase"] % 4.0) / 4.0
            ans_m = np.clip(1.0 - np.abs(st["bp_y"] - np.float32(ans_y)) / np.float32(0.32), 0.0, 1.0)
            paint(rgb, c["cell"], ans_m * np.float32(0.78 * sc), st["back_posts"])

    # --- 2. THE CHORUS: BARS GO LOOSE AT THE KNEES & SWING HIPS + YELLOW GUARD-TOWER LAMP! -----
    if swing > 0.03:
        # Loose-at-the-knees hip-swinging black-and-white stripes alternating left & right posts!
        hip_l = math.sin(st["phase"] * 1.57)
        hip_r = -hip_l
        sw_l = np.clip(np.sin(st["lp_y"] * np.float32(22.0) + np.float32(hip_l * 2.4)) * np.float32(0.75) + np.float32(0.35), 0.0, 1.0)
        sw_r = np.clip(np.sin(st["rp_y"] * np.float32(22.0) + np.float32(hip_r * 2.4)) * np.float32(0.75) + np.float32(0.35), 0.0, 1.0)
        # Knee-waist kick boost around y ~ 0.45
        knee_l = 0.65 + 0.50 * max(0.0, hip_l)
        knee_r = 0.65 + 0.50 * max(0.0, hip_r)

        c_pow = (0.78 + 0.32 * drive) * swing * vis
        paint(rgb, c["stripe"], sw_l * np.float32(knee_l * c_pow), st["left_post"])
        paint(rgb, c["stripe"], sw_r * np.float32(knee_r * c_pow), st["right_post"])

        # Yellow guard-tower searchlight sweeping smoothly across the roof keeping rock-and-roll time!
        lamp_x = math.sin(st["phase"] * 1.57) * 0.88
        beam = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(lamp_x)) / np.float32(0.46), 0.0, 1.0)
        paint(rgb, c["guard"], beam * np.float32(1.22 * swing * vis), st["front_roof"])
        paint(rgb, c["guard"], (0.35 + 0.45 * abs(math.sin(st["phase"] * 1.57))) * swing * vis, st["front_corners"])

        # Silver tin mug still rattling brightly along the bottom bars
        mug_x = math.sin(st["phase"] * 0.95) * 0.85
        mug_f = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(mug_x)) / np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["mug"], (st["bar_comb_f"] * np.float32(0.55) + mug_f * np.float32(0.85)) * np.float32(swing * vis), st["front_floor"])

    # --- 3. 165 BPM ROCK-AND-ROLL DRUMS & WALKING BASS -----------------------------------------
    go = drive * alive * (0.24 + 0.86 * swing) * narrow
    if st["kick_t"] < 0.80 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.25)
        paint(rgb, c["guard"] if swing > 0.35 else c["mug"], 0.78 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.62 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["guard"] if swing > 0.35 else c["stripe"], 0.92 * go * s_env, st["front_corners"])

    rgb *= s.light

    # --- 4. HERO LEAD (Elvis vocal & guitar): rides on top via s.hero_light --------------------
    if h.level > 0.22 and (swing > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * swing)
        paint(rgb, c["guard"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["mug"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
