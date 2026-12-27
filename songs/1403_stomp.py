"""A secretary bird killing a snake: a tall ash-grey bird on black-stockinged legs, orange round the
eye, struts the floor square while a thin mustard squiggle slides ahead of it through the grass.
It lifts one foot and thinks. The drop is the stamp, straight down a post, again and again, and
the squiggle jumps a little higher off the floor with each until it lies in a flat line."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Stomp",
    "artist": "Sub Focus",
    "bpm": 174.0,
    "seconds": 266,
}
SWATCHES = {
    "ash": "#b6c4d2",
    "eye": "#ff6610",
    "snake": "#f0cc14",
    "grass": "#5a7c2e",
    "stamp": "#fff2c6",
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
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 301, 662),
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
        "ff_x": ff_x,
        "phase": 0.0,
        "stomp_t": 9.0,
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
        st["stomp_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    stomp = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - stomp
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["stomp_t"] = 0.0
    st["stomp_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]

    # --- 1. QUIET / VERSES: ASH-GREY SECRETARY BIRD STRUTTING + MUSTARD SNAKE IN GRASS ---------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Savannah grass rustling along the floor square
        grass_w = np.float32(0.55) + np.float32(0.45) * np.sin(ff_x * np.float32(8.0) + np.float32(st["phase"] * 0.9))
        paint(rgb, c["grass"], grass_w * np.float32((0.46 + 0.18 * bass) * sc), st["front_floor"])
        paint(rgb, c["grass"], (0.30 + 0.14 * bass) * sc, st["side_floor"])

        # Thin mustard squiggle sliding ahead through the grass!
        sx = math.sin(st["phase"] * 0.44) * 0.78
        wriggle = np.float32(0.55) + np.float32(0.45) * np.sin(ff_x * np.float32(18.0) - np.float32(st["phase"] * 3.8))
        snake_m = np.clip(1.0 - np.abs(ff_x - np.float32(sx)) / np.float32(0.32), 0.0, 1.0) * wriggle
        paint(rgb, c["snake"], snake_m * np.float32(1.18 * sc), st["front_floor"])

        # Tall ash-grey secretary bird on black-stockinged legs (dark gap y in 0.10..0.38!), orange eye at top!
        bird_left = (int(st["phase"] // 8.0) % 2 == 0)
        b_post = st["left_post"] if bird_left else st["right_post"]
        b_y = st["lp_y"] if bird_left else st["rp_y"]
        # Upper ash-grey body (0.40..0.82), black-stockinged legs below, orange round the eye (0.82..0.96)!
        plumage = ((b_y > np.float32(0.40)) & (b_y < np.float32(0.84))).astype(np.float32)
        eye_patch = np.clip(1.0 - np.abs(b_y - np.float32(0.88)) / np.float32(0.10), 0.0, 1.0)
        paint(rgb, c["ash"], plumage * np.float32((0.88 + 0.20 * drive) * sc), b_post)
        paint(rgb, c["eye"], eye_patch * np.float32(1.22 * sc), b_post)
        # Subtle ash crest across roof
        paint(rgb, c["ash"], (0.20 + 0.14 * h.level) * sc, st["front_roof"])

    # --- 2. THE DROP: STAMP STRAIGHT DOWN A POST AGAIN & AGAIN — SNAKE JUMPS HIGHER, THEN FLAT -
    if stomp > 0.03:
        # 2-beat repeated vertical stamp straight down alternating left & right posts!
        cyc16 = st["stomp_t"] % 16.0
        stomp_idx = int(cyc16 // 2.0)
        u2 = (cyc16 % 2.0) / 2.0
        left_stomp = (stomp_idx % 2 == 0)
        act_post = st["left_post"] if left_stomp else st["right_post"]
        act_y = st["lp_y"] if left_stomp else st["rp_y"]
        opp_post = st["right_post"] if left_stomp else st["left_post"]
        opp_y = st["rp_y"] if left_stomp else st["lp_y"]

        # Fierce vertical downward stamp streak slamming 0.98 -> 0.0 in the first 0.45 of the 2-beat cycle!
        slam_y = max(0.0, 0.98 - (u2 / 0.45) * 0.98) if u2 < 0.45 else 0.0
        slam_hit = math.exp(-max(0.0, u2 - 0.40) / 0.20) if u2 >= 0.40 else 0.0
        st_pow = (0.95 + 0.35 * drive + 0.30 * bass) * stomp * vis

        leg_bolt = np.clip(1.0 - np.abs(act_y - np.float32(slam_y)) / np.float32(0.32), 0.0, 1.0)
        paint(rgb, c["stamp"], leg_bolt * np.float32(1.25 * st_pow), act_post)
        paint(rgb, c["ash"], (act_y > np.float32(slam_y)).astype(np.float32) * np.float32(0.68 * stomp * vis), act_post)
        # Orange eye-flare at the top of the stomping bird
        paint(rgb, c["eye"], np.clip(1.0 - np.abs(act_y - np.float32(0.90)) / np.float32(0.14), 0.0, 1.0) * np.float32(1.25 * stomp * vis), act_post)

        # Mustard snake jumps a little higher off the floor on each stomp (0..5), then lies flat (6..7)!
        if stomp_idx < 6:
            peak_h = 0.22 + 0.11 * stomp_idx  # Jumps progressively higher: 0.22 -> 0.77!
            jump_y = peak_h * math.sin(math.pi * u2)
            j_snake = np.clip(1.0 - np.abs(opp_y - np.float32(jump_y)) / np.float32(0.18), 0.0, 1.0)
            paint(rgb, c["snake"], j_snake * np.float32(1.22 * stomp * vis), opp_post)
        else:
            # Finally lies in a flat mustard line across the entire floor!
            paint(rgb, c["snake"], 1.10 * stomp * vis, st["front_floor"])

        # Impact dust & savannah floor tremor on every stamp!
        paint(rgb, c["grass"], (0.42 + 0.34 * bass) * stomp * vis, st["front_floor"])
        paint(rgb, c["grass"], (0.32 + 0.25 * bass) * stomp * vis, st["side_floor"])
        if slam_hit > 0.05:
            paint(rgb, c["stamp"], 0.95 * slam_hit * stomp * vis, st["front_floor"])
            paint(rgb, c["eye"], 0.72 * slam_hit * stomp * vis, st["front_corners"])

        paint(rgb, c["ash"], (0.45 + 0.32 * h.level) * stomp * vis, st["front_roof"])

    # --- 3. 174 BPM SUB FOCUS STOMPING DRUMS ---------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * stomp) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["stamp"] if stomp > 0.35 else c["grass"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["eye"], 0.94 * go * s_env, st["front_corners"])
        paint(rgb, c["stamp"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Sub Focus roaring synth): rides on top via s.hero_light -----------------
    if h.level > 0.22 and (stomp > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * stomp)
        paint(rgb, c["eye"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["stamp"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
