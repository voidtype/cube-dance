"""Smoke rings playing leapfrog: a lazy grey-green ring is puffed up from the floor, widens and slows;
a second one comes after it, shrinks, slips neatly through the middle and swells out in front, and
then the first does the same back. Rims edged with chrome, sparks winking where they brush. The drop
is one enormous sage ring, the width of the frame, rolling inside out as it climbs, and all the
small ones get drawn up through its hole one after another."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Marijuana",
    "artist": "Chrome Sparks",
    "bpm": 174.0,
    "seconds": 179,
}
SWATCHES = {
    "smoke": "#7ca68c",
    "sage": "#48d482",
    "chrome": "#dcecf8",
    "spark": "#fff2cc",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    sp_y = np.ascontiguousarray(((py[side_posts] + 1.0) * 0.5).astype(np.float32))
    fp_spark = (at.grain[front_posts] > 0.54).astype(np.float32)

    return {
        "hero": Hero("lead", 312, 689),
        "score": Score(),
        "front_posts": front_posts,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "fp_y": fp_y,
        "sp_y": sp_y,
        "fp_spark": fp_spark,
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
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    vortex = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - vortex
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fp_y = st["fp_y"]
    sp_y = st["sp_y"]

    # --- 1. QUIET / VERSES: TWO GREY-GREEN SMOKE RINGS PLAYING LEAPFROG ------------------------
    if calm > 0.03:
        y_mean = (st["phase"] * 0.075) % 1.0
        phi = st["phase"] * 0.42
        y_a = (y_mean + 0.15 * math.sin(phi)) % 1.0
        y_b = (y_mean - 0.15 * math.sin(phi)) % 1.0
        # Leading ring widens & slows; trailing ring shrinks tight to slip through!
        w_a = 0.18 + 0.07 * math.cos(phi)
        w_b = 0.18 - 0.07 * math.cos(phi)

        da = np.abs(((fp_y - np.float32(y_a) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        db = np.abs(((fp_y - np.float32(y_b) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        ring_a = np.clip(1.0 - da / np.float32(w_a), 0.0, 1.0)
        ring_b = np.clip(1.0 - db / np.float32(w_b), 0.0, 1.0)
        # Crisp chrome rims edging each smoke ring
        rim_a = np.clip(1.0 - np.abs(da - np.float32(w_a * 0.72)) / np.float32(0.05), 0.0, 1.0)
        rim_b = np.clip(1.0 - np.abs(db - np.float32(w_b * 0.72)) / np.float32(0.05), 0.0, 1.0)

        sc = (0.76 + 0.24 * drive) * vis * calm * narrow
        paint(rgb, c["smoke"], np.maximum(ring_a, ring_b) * np.float32(sc), st["front_posts"])
        paint(rgb, c["chrome"], np.maximum(rim_a, rim_b) * np.float32(0.88 * sc), st["front_posts"])

        # Winking sparks right where the two leapfrogging rings brush past each other!
        brush = ring_a * ring_b
        if np.any(brush > 0.05):
            paint(rgb, c["spark"], brush * st["fp_spark"] * np.float32(1.35 * vis * calm * narrow), st["front_posts"])

        # Gentle smoke puff bed on the floor where rings originate
        paint(rgb, c["smoke"], (0.30 + 0.24 * bass) * vis * calm * narrow, st["front_floor"])

    # --- 2. THE DROP: ENORMOUS SAGE RING ROLLING INSIDE OUT + SMALL RINGS DRAWN THROUGH! -------
    if vortex > 0.03:
        big_y = (st["phase"] * 0.13) % 1.0
        # Signed wrap distance from big_y on front & side posts
        dy_f = ((fp_y - np.float32(big_y) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5)
        dy_s = ((sp_y - np.float32(big_y) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5)

        big_env_f = np.clip(1.0 - np.abs(dy_f) / np.float32(0.32), 0.0, 1.0)
        big_env_s = np.clip(1.0 - np.abs(dy_s) / np.float32(0.32), 0.0, 1.0)
        # Rolling inside-out toroidal curl wave inside the giant sage ring!
        roll_f = np.float32(0.45) + np.float32(0.55) * np.sin(dy_f * np.float32(26.0) - np.float32(st["phase"] * 4.2))
        roll_s = np.float32(0.45) + np.float32(0.55) * np.sin(dy_s * np.float32(26.0) - np.float32(st["phase"] * 4.2))

        v_pow = (0.78 + 0.34 * drive + 0.30 * bass) * vortex * vis
        paint(rgb, c["sage"], big_env_f * roll_f * np.float32(v_pow), st["front_posts"])
        paint(rgb, c["chrome"], big_env_f * (np.float32(1.0) - roll_f) * np.float32(0.62 * v_pow), st["front_posts"])
        paint(rgb, c["sage"], big_env_s * roll_s * np.float32(0.58 * v_pow), st["side_posts"])

        # 3 small chrome-edged smoke rings drawn rapidly UP through the giant sage ring's hole!
        small_m = np.zeros(fp_y.size, dtype=np.float32)
        for k in range(3):
            sy = (st["phase"] * 0.42 + k / 3.0) % 1.0
            ds = np.abs(((fp_y - np.float32(sy) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
            np.maximum(small_m, np.clip(1.0 - ds / np.float32(0.08), 0.0, 1.0), out=small_m)

        paint(rgb, c["chrome"], small_m * np.float32(0.95 * vortex * vis), st["front_posts"])
        # Bright spark wink whenever a small ring passes right through the giant sage ring!
        paint(rgb, c["spark"], small_m * big_env_f * st["fp_spark"] * np.float32(1.30 * vortex * vis), st["front_posts"])

        # Frame-wide sage puff on floor & roof as the rings roll through
        paint(rgb, c["sage"], (0.52 + 0.38 * bass) * vortex * vis, st["front_floor"])
        paint(rgb, c["smoke"], (0.42 + 0.32 * ear.thump) * vortex * vis, st["front_roof"])

    # --- 3. 174 BPM DRUMS & SUB ----------------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * vortex) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["sage"] if vortex > 0.35 else c["smoke"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["spark"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["chrome"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Chrome Sparks dreamy synth): rides on top via s.hero_light --------------
    if h.level > 0.22 and (vortex > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * vortex)
        paint(rgb, c["chrome"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["spark"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
