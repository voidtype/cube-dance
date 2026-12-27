"""Butterflies drinking a turtle's tears: a mossy dome rests on the floor, two wet silver eyes
blinking slowly, and thin flame-orange wings come down one at a time to sip and open and close.
The drop has the old turtle sigh; every wing lifts at once in a tall orange column with black
veins, and one silver drop falls through the middle."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Julia",
    "artist": "RL Grime",
    "bpm": 168.0,
    "seconds": 301,
}
SWATCHES = {
    "moss": "#3c8836",
    "tear": "#eaf6ff",
    "wing": "#ff6208",
    "amber": "#ffba24",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    sp_y = np.ascontiguousarray(((py[side_posts] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])

    # Two wet silver turtle eyes resting symmetrically on the mossy dome on front_floor
    eyes_m = np.maximum(
        np.clip(1.0 - np.abs(ff_x + np.float32(0.46)) / np.float32(0.18), 0.0, 1.0),
        np.clip(1.0 - np.abs(ff_x - np.float32(0.46)) / np.float32(0.18), 0.0, 1.0),
    ).astype(np.float32)

    return {
        "hero": Hero("lead", 344, 538),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "fp_y": fp_y,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "sp_y": sp_y,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "eyes_m": eyes_m,
        "phase": 0.0,
        "sigh_t": 9.0,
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
        st["sigh_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    sigh = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - sigh
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["sigh_t"] = 0.0
    st["sigh_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: MOSSY DOME, SLOW-BLINKING SILVER EYES & SIPPING FLAME WINGS --------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Mossy turtle dome resting on the floor & lower 40% of front posts + side moss edges
        paint(rgb, c["moss"], (0.56 + 0.20 * bass) * sc, st["front_floor"])
        paint(rgb, c["moss"], (0.36 + 0.16 * bass) * sc, st["side_floor"])
        dome_p = np.clip((np.float32(0.42) - st["fp_y"]) / np.float32(0.28), 0.0, 1.0)
        paint(rgb, c["moss"], dome_p * np.float32(0.58 * sc), st["front_posts"])
        # Waiting butterflies hovering softly along the canopy roof
        paint(rgb, c["wing"], (0.28 + 0.16 * drive) * sc, st["front_roof"])

        # Two wet silver eyes blinking slowly every 8 beats
        blink_u = (st["phase"] % 8.0) / 8.0
        eye_open = 0.15 if (0.78 < blink_u < 0.90) else 1.0
        paint(rgb, c["tear"], st["eyes_m"] * np.float32(1.12 * eye_open * sc), st["front_floor"])

        # Thin flame-orange wings come down one at a time on alternating posts, then open & close to sip!
        cyc8 = st["phase"] % 8.0
        left_turn = (int(st["phase"] // 8.0) % 2 == 0)
        post = st["left_post"] if left_turn else st["right_post"]
        py_v = st["lp_y"] if left_turn else st["rp_y"]

        if cyc8 < 3.0:
            # Descending gracefully from the roof down toward the turtle's eyes
            wy = 0.94 - 0.72 * (cyc8 / 3.0)
            flap = 0.55 + 0.45 * abs(math.sin(st["phase"] * 2.6))
        else:
            # Perched by the eye sipping, wings opening and closing!
            wy = 0.22
            flap = 0.32 + 0.68 * abs(math.sin(st["phase"] * 1.8))

        wing_m = np.clip(1.0 - np.abs(py_v - np.float32(wy)) / np.float32(0.20 * (0.65 + 0.55 * flap)), 0.0, 1.0)
        paint(rgb, c["wing"], wing_m * np.float32(1.18 * sc), post)
        paint(rgb, c["amber"], wing_m * np.float32(0.45 * flap * sc), post)

    # --- 2. THE DROP: EVERY WING LIFTS AT ONCE IN A TALL BLACK-VEINED ORANGE COLUMN + 1 TEAR! --
    if sigh > 0.03:
        # Towering flame-orange wing column lifting upward on ALL front & side posts, carved by crisp BLACK VEINS!
        lift_h = min(1.0, 0.35 + st["sigh_t"] * 0.65)
        in_col = (st["fp_y"] <= np.float32(lift_h)).astype(np.float32)
        veins_f = (np.sin(st["fp_y"] * np.float32(24.0) - np.float32(st["phase"] * 3.8)) > -0.45).astype(np.float32)
        veins_s = (np.sin(st["sp_y"] * np.float32(24.0) - np.float32(st["phase"] * 3.8)) > -0.38).astype(np.float32)

        w_pow = (0.95 + 0.35 * drive + 0.28 * bass) * sigh * vis
        paint(rgb, c["wing"], in_col * veins_f * np.float32(1.22 * w_pow), st["front_posts"])
        paint(rgb, c["amber"], in_col * veins_f * np.float32(0.42 * w_pow), st["front_posts"])
        paint(rgb, c["wing"], veins_s * np.float32(0.68 * sigh * vis), st["side_posts"])
        paint(rgb, c["moss"], (0.42 + 0.28 * bass) * sigh * vis, st["side_floor"])

        # Canopy of flame-orange wings fluttering across the roof
        roof_vein = (np.sin(st["fr_x"] * np.float32(14.0) + np.float32(st["phase"] * 2.4)) > -0.35).astype(np.float32)
        paint(rgb, c["wing"], roof_vein * np.float32((0.78 + 0.30 * h.level) * sigh * vis), st["front_roof"])
        # Mossy turtle dome still resting calmly on the floor beneath the orange storm
        paint(rgb, c["moss"], (0.48 + 0.35 * bass) * sigh * vis, st["front_floor"])

        # One bright silver teardrop falls cleanly through the middle every 4 beats!
        u4 = (st["sigh_t"] % 4.0) / 4.0
        tear_y = 0.96 - 0.94 * (u4 ** 1.35)
        tear_p = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(tear_y)) / np.float32(0.14), 0.0, 1.0)
        paint(rgb, c["tear"], tear_p * np.float32(1.30 * sigh * vis), st["front_posts"])
        # Silver ripple when the teardrop lands at the center of the floor!
        if u4 > 0.82:
            rip = (u4 - 0.82) / 0.18
            rip_m = np.clip(1.0 - np.abs(np.abs(st["ff_x"]) - np.float32(0.55 * rip)) / np.float32(0.18), 0.0, 1.0)
            paint(rgb, c["tear"], rip_m * np.float32(1.18 * (1.0 - 0.5 * rip) * sigh * vis), st["front_floor"])

    # --- 3. 168 BPM RL GRIME 808 & TRAP-DNB DRUMS ----------------------------------------------
    go = drive * alive * (0.20 + 0.90 * sigh) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["wing"] if sigh > 0.35 else c["moss"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["tear"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["amber"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (RL Grime soaring synth): rides on top via s.hero_light ------------------
    if h.level > 0.22 and (sigh > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * sigh)
        paint(rgb, c["amber"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["tear"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
