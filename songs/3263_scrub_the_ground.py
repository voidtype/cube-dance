"""A dust devil sent to scrub the yard: bare red dirt round the bottom edges, a hot tan sky, and one
skinny twisting column that wobbles in on tiptoe, never leaving the ground. Where its foot goes it
grinds the dirt in tight fast circles and leaves a pale swept ring. It drops low and wide when the
voice gives orders. The drop puts one in every bottom corner, four of them down on the floor
scouring in opposite directions, flinging grit up the posts till the boards under it shine."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Scrub The Ground",
    "artist": "Chocolate Puma, Tommie Sunshine, dj funk",
    "bpm": 127.0,
    "seconds": 168,
}
SWATCHES = {
    "dirt": "#c2361c",
    "sky": "#d8a056",
    "swept": "#f8eed6",
    "grit": "#ff9624",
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
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.45))

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_grit = (at.grain[front_posts] > 0.34).astype(np.float32)
    sp_y = np.ascontiguousarray(((py[side_posts] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 308, 667),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "fp_y": fp_y,
        "fp_grit": fp_grit,
        "sp_y": sp_y,
        "ff_x": ff_x,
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

    scour = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - scour
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]

    # --- 1. QUIET / VERSES: RED DIRT FLOOR, HOT TAN SKY & ONE SKINNY WOBBLING DUST DEVIL -------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Bare red dirt round the bottom edges & hot tan sky overhead
        paint(rgb, c["dirt"], (0.48 + 0.18 * bass) * sc, st["front_floor"])
        paint(rgb, c["dirt"], (0.32 + 0.14 * bass) * sc, st["side_floor"])
        paint(rgb, c["sky"], (0.34 + 0.16 * drive) * sc, st["front_roof"])

        # Skinny twisting dust devil wobbling on tiptoe across the floor!
        # Drops low & wide whenever the voice gives orders!
        dx = math.sin(st["phase"] * 0.46) * 0.78
        widen = 0.24 + 0.34 * h.level
        foot = np.clip(1.0 - np.abs(ff_x - np.float32(dx)) / np.float32(widen), 0.0, 1.0)
        # Pale swept ring left where its foot grinds the red dirt
        paint(rgb, c["swept"], foot * np.float32(1.18 * sc), st["front_floor"])

        # Skinny twisting grit column rising up the nearest post (drops low when voice orders!)
        col_h = 0.85 - 0.45 * h.level
        n_post = st["left_post"] if dx < 0.0 else st["right_post"]
        n_y = st["lp_y"] if dx < 0.0 else st["rp_y"]
        twist = np.clip(np.sin(n_y * np.float32(18.0) - np.float32(st["phase"] * 4.5)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        paint(rgb, c["grit"], (n_y <= np.float32(col_h)).astype(np.float32) * twist * np.float32(0.95 * sc), n_post)

    # --- 2. THE DROP: FOUR DUST DEVILS IN ALL FOUR CORNERS SCOURING & FLINGING GRIT UP POSTS! --
    if scour > 0.03:
        # Four dust devils scouring in opposite directions (left spirals up CW, right spirals CCW!)
        spin_l = np.clip(np.sin(st["lp_y"] * np.float32(20.0) - np.float32(st["phase"] * 6.0)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        spin_r = np.clip(np.sin(st["rp_y"] * np.float32(20.0) + np.float32(st["phase"] * 6.0)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        s_pow = (0.90 + 0.34 * drive + 0.30 * bass) * scour * vis

        # Flinging hot amber grit straight up all posts!
        paint(rgb, c["grit"], spin_l * np.float32(1.12 * s_pow), st["left_post"])
        paint(rgb, c["grit"], spin_r * np.float32(1.12 * s_pow), st["right_post"])
        paint(rgb, c["dirt"], (np.float32(1.0) - spin_l) * np.float32(0.48 * scour * vis), st["left_post"])
        paint(rgb, c["dirt"], (np.float32(1.0) - spin_r) * np.float32(0.48 * scour * vis), st["right_post"])
        paint(rgb, c["grit"], np.clip(np.sin(st["sp_y"] * np.float32(16.0) - np.float32(st["phase"] * 5.0)) * np.float32(0.6) + np.float32(0.45), 0.0, 1.0) * np.float32(0.58 * scour * vis), st["side_posts"])

        # Scrubbed floor boards SHINE pale cream-gold under the four scouring dust devils!
        scrub = np.float32(0.55) + np.float32(0.45) * np.sin(ff_x * np.float32(9.0) - np.float32(st["phase"] * 4.2))
        paint(rgb, c["swept"], scrub * np.float32((0.95 + 0.35 * bass) * scour * vis), st["front_floor"])
        paint(rgb, c["dirt"], (np.float32(1.0) - scrub) * np.float32(0.65 * scour * vis), st["front_floor"])
        paint(rgb, c["swept"], (0.48 + 0.32 * bass) * scour * vis, st["side_floor"])
        paint(rgb, c["sky"], (0.62 + 0.30 * h.level) * scour * vis, st["front_roof"])

    # --- 3. 127 BPM GHETTO-HOUSE DRUMS & SUB ---------------------------------------------------
    go = drive * alive * (0.18 + 0.76 * scour) * narrow
    if st["kick_t"] < 1.05 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.40)
        paint(rgb, c["swept"] if scour > 0.35 else c["dirt"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.85 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.32)
        paint(rgb, c["swept"], 0.72 * go * s_env, st["front_corners"])
        paint(rgb, c["grit"], 0.48 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (DJ Funk vocal chant): rides on top via s.hero_light ---------------------
    if h.level > 0.22 and (scour > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * scour)
        paint(rgb, c["swept"], 0.68 * h_pow, st["front_floor"])
        paint(rgb, c["grit"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
