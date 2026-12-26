"""How hard is it, really? A steel ball on a thick ram comes down on a flat plate of dull bronze at
knee height, leans, holds, lifts, and leaves one round dimple ringed in pale heat. The next plate is
brass, then iron, then something nearly black, and every dimple is smaller, though the ram shoves
harder and its shaft goes plum with the strain. At the drop it meets a plate that takes no mark at
all: the ball itself squashes flat, the ram buckles sideways, and the untouched plate rings out in
hard, clean emerald sheets."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Like It Hard",
    "artist": "Wilkinson",
    "bpm": 174.0,
    "seconds": 226,
}
SWATCHES = {
    "bronze": "#9c5c26",
    "brass": "#c8962c",
    "iron": "#707a8a",
    "plum": "#a82482",
    "heat": "#ffe8b2",
    "steel": "#d8e8f8",
    "emerald": "#14f088",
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

    front_all = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)
    # Knee-height lower plate zone (floor + bottom 30% of front posts)
    knee_plate = np.flatnonzero(front & (py < -0.35))
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.25))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    af_x = np.ascontiguousarray(np.abs(fx))
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    ff_ax = np.ascontiguousarray(np.abs(px[front_floor]))
    fr_ax = np.ascontiguousarray(np.abs(px[front_roof]))

    return {
        "hero": Hero("lead", 376, 1033),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "knee_plate": knee_plate,
        "side_floor": side_floor,
        "fx": fx,
        "fy": fy,
        "af_x": af_x,
        "fp_y": fp_y,
        "ff_ax": ff_ax,
        "fr_ax": fr_ax,
        "phase": 0.0,
        "squash_t": 9.0,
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
        st["squash_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    ringing = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - ringing
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["squash_t"] = 0.0
    st["squash_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES / BUILD: HARDNESS PRESS ON BRONZE -> BRASS -> IRON -> DARK PLATE ----
    if calm > 0.03:
        # Cycle through the 4 plates every 16 beats; each plate gets harder & leaves a smaller dimple!
        plate_idx = int(st["phase"] // 16.0) % 4
        if plate_idx == 0:
            plate_col, plate_amp, dimple_r, strain = c["bronze"], 0.65, 0.48, 0.35
        elif plate_idx == 1:
            plate_col, plate_amp, dimple_r, strain = c["brass"], 0.62, 0.36, 0.55
        elif plate_idx == 2:
            plate_col, plate_amp, dimple_r, strain = c["iron"], 0.55, 0.25, 0.78
        else:
            # Nearly-black hardened plate, maximum plum strain!
            plate_col, plate_amp, dimple_r, strain = c["iron"], 0.24, 0.16, 1.00

        # Flat metal plate sitting at knee height
        paint(rgb, plate_col, plate_amp * (0.65 + 0.35 * drive) * vis * calm * narrow, st["knee_plate"])

        # 8-beat hydraulic ram cycle:
        # 0.00..0.32: descends down the posts/roof
        # 0.32..0.68: leans & holds on the plate, shaft goes deep plum with strain
        # 0.68..1.00: lifts back up, revealing the pale-heat ringed dimple in the plate!
        cyc = (st["phase"] % 8.0) / 8.0
        if cyc < 0.32:
            ram_y = 1.0 - (cyc / 0.32) * 0.92
            press_hold = 0.2
            dimple_vis = 0.15
        elif cyc < 0.68:
            ram_y = 0.08
            press_hold = 1.0
            dimple_vis = 0.55
        else:
            lift_u = (cyc - 0.68) / 0.32
            ram_y = 0.08 + lift_u * 0.92
            press_hold = 0.35 * (1.0 - lift_u)
            dimple_vis = 1.0 - 0.35 * lift_u

        # Thick hydraulic ram shaft along the top & upper front posts (goes plum with strain!)
        shaft = (st["fp_y"] > np.float32(ram_y - 0.05)).astype(np.float32)
        plum_lvl = (0.30 + 0.70 * strain * press_hold) * vis * calm * narrow
        paint(rgb, c["plum"], shaft * np.float32(0.88 * plum_lvl), st["front_posts"])
        paint(rgb, c["plum"], (0.45 + 0.55 * strain * press_hold) * vis * calm * narrow, st["front_roof"])

        # Steel ball tip at ram_y
        ball = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(ram_y)) / np.float32(0.14), 0.0, 1.0)
        paint(rgb, c["steel"], ball * np.float32(0.95 * vis * calm * narrow), st["front_posts"])

        # Pale-heat ring outlining the round dimple left on the center of the knee-height plate
        dimple_ring = np.clip(1.0 - np.abs(st["ff_ax"] - np.float32(dimple_r)) / np.float32(0.14), 0.0, 1.0)
        paint(rgb, c["heat"], dimple_ring * np.float32(0.92 * dimple_vis * vis * calm * narrow), st["front_floor"])

    # --- 2. THE DROP: BALL SQUASHES FLAT, RAM BUCKLES SIDEWAYS, EMERALD SHEETS RING OUT! -------
    if ringing > 0.03:
        # Clean standing emerald sheets radiating upward from the untouched floor plate!
        ring_wave = np.clip(
            np.sin(st["fp_y"] * np.float32(11.5) - np.float32(st["phase"] * 3.8)) * np.float32(0.65) + np.float32(0.42),
            0.0, 1.0,
        )
        em_pow = (0.72 + 0.38 * drive + 0.30 * bass) * ringing * vis
        paint(rgb, c["emerald"], ring_wave * np.float32(em_pow), st["front_posts"])
        paint(rgb, c["emerald"], (0.68 + 0.32 * bass) * ringing * vis, st["front_floor"])
        paint(rgb, c["emerald"], (0.55 + 0.35 * ear.thump) * ringing * vis, st["front_roof"])
        paint(rgb, c["emerald"], (0.35 + 0.35 * bass) * ringing * vis, st["side_floor"])

        # Ram buckles sideways onto alternating left/right post in strained hot plum!
        buckle_left = (int(st["phase"] // 4.0) % 2 == 0)
        b_post = st["left_post"] if buckle_left else st["right_post"]
        b_env = 0.45 + 0.55 * math.exp(-((st["phase"] % 4.0) / 1.4))
        paint(rgb, c["plum"], 0.85 * b_env * ringing * vis, b_post)

        # Steel ball squashes flat across the floor on drop impact and every 8-beat slam!
        sq_cyc = st["phase"] % 8.0
        sq_env = max(math.exp(-st["squash_t"] / 1.2), math.exp(-sq_cyc / 0.9) * 0.75)
        if sq_env > 0.04:
            flat_ball = np.clip(1.0 - st["ff_ax"] / np.float32(0.88), 0.0, 1.0)
            paint(rgb, c["steel"], flat_ball * np.float32(1.05 * sq_env * ringing * vis), st["front_floor"])

    # --- 3. 174 BPM WILKINSON DRUMS & SUB (punchy even in high-drive bridges!) -----------------
    go = drive * alive * (0.28 + 0.85 * ringing) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["emerald"] if ringing > 0.35 else c["plum"], 0.85 * go * k_env, st["front_floor"])
        paint(rgb, c["emerald"] if ringing > 0.35 else c["heat"], 0.58 * go * k_env, st["front_posts"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["steel"] if ringing > 0.35 else c["heat"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["emerald"] if ringing > 0.35 else c["heat"], 0.72 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Wilkinson vocal/synth hook): rides on top via s.hero_light --------------
    if h.level > 0.22 and (ringing > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * ringing)
        paint(rgb, c["emerald"] if ringing > 0.35 else c["heat"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["steel"], 0.55 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
