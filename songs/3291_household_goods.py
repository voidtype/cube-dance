"""A sofa that will not go up the stairs: one long mustard slab with stubby feet is wedged slantwise
in the frame, one end jammed under a top edge, the other on the floor. It's lifted, tipped, turned
on its end, set down, tried again the other way, a polite thump on each kick, with a lampshade and
a rolled mint rug waiting behind on the bottom step. The drop finds the angle: the slab spins on
one corner, shoots up through the roof, and the whole houseful goes up after it, lamp, rug, chair, pan."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Household Goods",
    "artist": "TEED",
    "bpm": 128.0,
    "seconds": 214,
}
SWATCHES = {
    "sofa": "#f2ba18",
    "lamp": "#ffeca6",
    "rug": "#38ea9a",
    "pan": "#ff5c38",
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

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])

    return {
        "hero": Hero("lead", 312, 624),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "fp_y": fp_y,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "phase": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    # Household Goods has no labeled drops; pivot triggers cleanly on high drive or storm!
    pivot = max(
        float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0)),
        float(np.clip((drive - 0.68) / 0.20, 0.0, 1.0)),
    )
    calm = 1.0 - pivot

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]
    fr_x = st["fr_x"]
    fp_y = st["fp_y"]

    # --- 1. QUIET / VERSES: MUSTARD SOFA WEDGED SLANTWISE + LAMP & MINT RUG ON BOTTOM STEP -----
    if calm > 0.03:
        sc = vis * calm
        # Lampshade & rolled mint rug waiting patiently on the bottom step (front_floor)!
        lamp_m = np.clip(1.0 - np.abs(ff_x + np.float32(0.55)) / np.float32(0.32), 0.0, 1.0)
        rug_m = np.clip(1.0 - np.abs(ff_x - np.float32(0.55)) / np.float32(0.32), 0.0, 1.0)
        paint(rgb, c["lamp"], lamp_m * np.float32(0.95 * sc), st["front_floor"])
        paint(rgb, c["rug"], rug_m * np.float32(1.05 * sc), st["front_floor"])

        # Mustard sofa wedged slantwise, lifted, tipped, tried the other way every 4 beats!
        try_dir = 1.0 if (int(st["phase"] // 4.0) % 2 == 0) else -1.0
        jiggle = 0.08 * math.sin(st["phase"] * 3.14)
        # Jammed under one top edge & resting on the opposite post/floor!
        if try_dir > 0:
            paint(rgb, c["sofa"], (st["lp_y"] > np.float32(0.28 + jiggle)).astype(np.float32) * np.float32(1.12 * sc), st["left_post"])
            paint(rgb, c["sofa"], np.clip((np.float32(0.15) - fr_x) / np.float32(0.55), 0.0, 1.0) * np.float32(1.05 * sc), st["front_roof"])
            paint(rgb, c["sofa"], (st["rp_y"] < np.float32(0.35 - jiggle)).astype(np.float32) * np.float32(0.85 * sc), st["right_post"])
        else:
            paint(rgb, c["sofa"], (st["rp_y"] > np.float32(0.28 + jiggle)).astype(np.float32) * np.float32(1.12 * sc), st["right_post"])
            paint(rgb, c["sofa"], np.clip((fr_x + np.float32(0.15)) / np.float32(0.55), 0.0, 1.0) * np.float32(1.05 * sc), st["front_roof"])
            paint(rgb, c["sofa"], (st["lp_y"] < np.float32(0.35 - jiggle)).astype(np.float32) * np.float32(0.85 * sc), st["left_post"])

    # --- 2. FULL GROOVE: FOUND THE ANGLE! SOFA, LAMP, RUG & PAN SHOOT UP THROUGH THE ROOF! -----
    if pivot > 0.03:
        # 4 household items shooting briskly UP both front posts and out through the roof!
        items = (c["sofa"], c["lamp"], c["rug"], c["pan"])
        p_pow = (0.92 + 0.30 * drive + 0.24 * bass) * pivot * vis
        for idx_i, col in enumerate(items):
            iy = (st["phase"] * 0.24 + idx_i * 0.25) % 1.0
            dy = np.abs(((fp_y - np.float32(iy) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
            band = np.clip(1.0 - dy / np.float32(0.13), 0.0, 1.0)
            paint(rgb, col, band * np.float32(1.18 * p_pow), st["front_posts"])

        # Top roof lights in whichever household item is currently shooting through the ceiling!
        top_idx = int((st["phase"] * 0.96) % 4.0)
        paint(rgb, items[top_idx], (0.78 + 0.30 * h.level) * pivot * vis, st["front_roof"])
        # Floor step stays lively with the next item queuing up
        bot_idx = (top_idx + 2) % 4
        paint(rgb, items[bot_idx], (0.62 + 0.32 * bass) * pivot * vis, st["front_floor"])

    # --- 3. 128 BPM TEED HOUSE DRUMS & SUB -----------------------------------------------------
    go = drive * alive * (0.20 + 0.72 * pivot)
    if st["kick_t"] < 1.05 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.40)
        paint(rgb, c["sofa"], 0.58 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.85 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.32)
        paint(rgb, c["lamp"], 0.72 * go * s_env, st["front_corners"])
        paint(rgb, c["rug"], 0.46 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (TEED bouncy synth & vocal): rides on top via s.hero_light ---------------
    if h.level > 0.22 and (pivot > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.70 * pivot)
        paint(rgb, c["lamp"], 0.65 * h_pow, st["front_roof"])
        paint(rgb, c["pan"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
