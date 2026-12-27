"""Two grebes before the dance: a pair of slim necks, chestnut and black, rise on opposite posts,
shake their heads, bow and offer each other a trailing green weed. At the drop both rear up and
sprint side by side across the floor frame, tearing two white wakes out of slate water."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Overture",
    "artist": "Mind Vortex",
    "bpm": 174.0,
    "seconds": 320,
}
SWATCHES = {
    "chestnut": "#d4541e",
    "weed": "#38d456",
    "slate": "#2e648c",
    "wake": "#f2fbff",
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
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 344, 785),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "fp_y": fp_y,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "fr_x": fr_x,
        "ff_x": ff_x,
        "phase": 0.0,
        "rush_t": 9.0,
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
        st["rush_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    rush = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - rush
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["rush_t"] = 0.0
    st["rush_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / COURTSHIP: TWO CHESTNUT NECKS RISE, SHAKE HEADS, BOW & OFFER GREEN WEED ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Calm slate lake water across the floor
        paint(rgb, c["slate"], (0.34 + 0.18 * bass) * sc, st["front_floor"])

        # 16-beat grebe courtship dance: rise (0..4) -> shake heads (4..8) -> bow (8..12) -> offer weed (12..16)
        cyc16 = st["phase"] % 16.0
        shake = 0.0
        weed_vis = 0.0
        if cyc16 < 4.0:
            neck_h = 0.28 + 0.58 * (cyc16 / 4.0)
        elif cyc16 < 8.0:
            neck_h = 0.86
            shake = 1.0
        elif cyc16 < 12.0:
            u = (cyc16 - 8.0) / 4.0
            neck_h = 0.86 - 0.50 * math.sin(math.pi * u)
        else:
            neck_h = 0.82
            weed_vis = math.sin(math.pi * (cyc16 - 12.0) / 4.0)
        if pre_drop:
            neck_h = 0.25 + 0.35 * narrow
            weed_vis = 0.0

        # Two slim chestnut necks rising on opposite posts (with dark-black crown contrast)
        nl = (st["lp_y"] < np.float32(neck_h)).astype(np.float32) * np.clip(st["lp_y"] / np.float32(0.18), 0.25, 1.0)
        nr = (st["rp_y"] < np.float32(neck_h)).astype(np.float32) * np.clip(st["rp_y"] / np.float32(0.18), 0.25, 1.0)
        paint(rgb, c["chestnut"], nl * np.float32((0.88 + 0.20 * drive) * sc), st["left_post"])
        paint(rgb, c["chestnut"], nr * np.float32((0.88 + 0.20 * drive) * sc), st["right_post"])

        # Head-shake ruff flare at the top of each slim neck
        if shake > 0.2:
            sh_l = 0.5 + 0.5 * math.sin(st["phase"] * 4.5)
            sh_r = 0.5 - 0.5 * math.sin(st["phase"] * 4.5)
            hl = np.clip(1.0 - np.abs(st["lp_y"] - np.float32(neck_h)) / np.float32(0.12), 0.0, 1.0)
            hr = np.clip(1.0 - np.abs(st["rp_y"] - np.float32(neck_h)) / np.float32(0.12), 0.0, 1.0)
            paint(rgb, c["wake"], hl * np.float32(0.95 * sh_l * sc), st["left_post"])
            paint(rgb, c["wake"], hr * np.float32(0.95 * sh_r * sc), st["right_post"])

        # Trailing green weed offered gracefully between them across the roof!
        if weed_vis > 0.04:
            weed_span = np.clip(1.0 - np.abs(st["fr_x"]) / np.float32(0.85 * weed_vis + 0.15), 0.0, 1.0)
            paint(rgb, c["weed"], weed_span * np.float32(1.08 * weed_vis * sc), st["front_roof"])

    # --- 2. THE DROP: BOTH REAR UP & SPRINT SIDE BY SIDE, TEARING TWO WHITE WAKES! -------------
    if rush > 0.03:
        # Churning slate lake water across floor & sides
        paint(rgb, c["slate"], (0.52 + 0.36 * bass) * rush * vis, st["front_floor"])
        paint(rgb, c["slate"], (0.38 + 0.28 * bass) * rush * vis, st["side_floor"])

        # 4-beat rushing sprint back and forth across the floor frame!
        bar_dir = 1.0 if (int(st["rush_t"] // 4.0) % 2 == 0) else -1.0
        u4 = (st["rush_t"] % 4.0) / 4.0
        gx = bar_dir * (-0.90 + 1.80 * u4)

        # Two side-by-side grebe bodies (chestnut breast + green weed glint) tearing TWO white wakes behind them!
        g1 = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(gx)) / np.float32(0.26), 0.0, 1.0)
        behind = (np.float32(gx) - st["ff_x"]) * np.float32(bar_dir)
        wake_f = np.clip(1.0 - behind / np.float32(1.15), 0.0, 1.0) * (behind > 0.0).astype(np.float32)

        paint(rgb, c["wake"], wake_f * np.float32(1.18 * rush * vis), st["front_floor"])
        paint(rgb, c["chestnut"], g1 * np.float32(1.22 * rush * vis), st["front_floor"])
        paint(rgb, c["wake"], (0.45 + 0.45 * u4) * rush * vis, st["side_floor"])

        # Both grebes reared up tall on the front posts with white spray kicking up!
        rear_wave = np.clip(np.sin(st["fp_y"] * np.float32(10.0) - np.float32(st["phase"] * 3.8)) * np.float32(0.55) + np.float32(0.55), 0.0, 1.0)
        paint(rgb, c["chestnut"], rear_wave * np.float32((0.78 + 0.32 * drive) * rush * vis), st["front_posts"])
        spray = np.clip((np.float32(0.45 + 0.35 * ear.thump) - st["fp_y"]) / np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["wake"], spray * np.float32(0.95 * rush * vis), st["front_posts"])
        paint(rgb, c["weed"], (0.42 + 0.34 * h.level) * rush * vis, st["front_roof"])

    # --- 3. 174 BPM MIND VORTEX DRUMS & SUB ----------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * rush) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["wake"] if rush > 0.35 else c["slate"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["wake"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["weed"] if rush > 0.35 else c["chestnut"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Mind Vortex orchestral strings & synth): rides on top via s.hero_light --
    if h.level > 0.22 and (rush > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * rush)
        paint(rgb, c["wake"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["chestnut"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
