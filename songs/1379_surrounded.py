"""The eye of a hurricane: a hollow wall of charcoal cloud turns slowly round all four sides, streaked
with sick green, and the middle is perfectly quiet under one round hole of stars. The bass leans the
wall inwards. At the drop the eye passes, the calm is crushed to a slot and the wind comes back the
other way."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Surrounded - Original Mix",
    "artist": "Mefjus",
    "bpm": 172.0,
    "seconds": 379,
}
SWATCHES = {
    "cloud": "#606e7e",
    "sick": "#58f244",
    "star": "#eaf4ff",
    "gale": "#d6fae8",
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

    posts = np.flatnonzero(at.post)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    p_ang = np.ascontiguousarray(at.around[posts].astype(np.float32))
    p_y = np.ascontiguousarray(((py[posts] + 1.0) * 0.5).astype(np.float32))
    p_front = np.where(pz[posts] > 0.55, 1.25, 0.55).astype(np.float32)
    p_streak = (at.grain[posts] > 0.48).astype(np.float32)

    fr_x = np.ascontiguousarray(px[front_roof])
    fr_ax = np.ascontiguousarray(np.abs(fr_x))
    fr_stars = (at.grain[front_roof] > 0.60).astype(np.float32)
    ff_x = np.ascontiguousarray(px[front_floor])
    ff_ax = np.ascontiguousarray(np.abs(ff_x))

    return {
        "hero": Hero("lead", 322, 538),
        "score": Score(),
        "posts": posts,
        "p_ang": p_ang,
        "p_y": p_y,
        "p_front": p_front,
        "p_streak": p_streak,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "fr_x": fr_x,
        "fr_ax": fr_ax,
        "fr_stars": fr_stars,
        "ff_x": ff_x,
        "ff_ax": ff_ax,
        "phase": 0.0,
        "wall_ang": 0.0,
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
        st["phase"] = st["wall_ang"] = st["bass"] = 0.0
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

    backwall = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - backwall
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    # In the eye: turns slowly clockwise (+); on the drop: REVERSES violently counter-clockwise (-)!
    ang_vel = (0.09 * calm) - ((0.36 + 0.12 * drive) * backwall)
    st["wall_ang"] = (st["wall_ang"] + dt * ang_vel) % 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / THE EYE: SLOW CHARCOAL EYEWALL STREAKED WITH SICK GREEN + HOLE OF STARS ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Hollow charcoal cloud wall turning slowly round all four posts, streaked with sick green!
        swirl = np.float32(0.45) + np.float32(0.55) * np.sin((st["p_ang"] - np.float32(st["wall_ang"])) * np.float32(12.56) + st["p_y"] * np.float32(5.5))
        paint(rgb, c["cloud"], swirl * st["p_front"] * np.float32((0.62 + 0.22 * bass) * sc), st["posts"])
        paint(rgb, c["sick"], swirl * st["p_streak"] * st["p_front"] * np.float32((0.68 + 0.28 * drive) * sc), st["posts"])

        # Round hole of crisp stars shining quietly in the center of the roof (crushed inwards by bass/build!)
        eye_r = 0.65 * narrow - 0.18 * bass
        in_eye = (st["fr_ax"] <= np.float32(max(0.15, eye_r))).astype(np.float32)
        twinkle = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(19.0) + np.float32(st["phase"] * 0.8))
        paint(rgb, c["star"], in_eye * st["fr_stars"] * twinkle * np.float32(1.12 * sc), st["front_roof"])
        # Cloud wall leaning inwards from the outer edges of roof & floor
        lean_in = np.clip((st["ff_ax"] - np.float32(max(0.20, eye_r))) / np.float32(0.25), 0.0, 1.0)
        paint(rgb, c["cloud"], lean_in * np.float32((0.52 + 0.28 * bass) * sc), st["front_floor"])

    # --- 2. THE DROP: EYE PASSES, CALM CRUSHED TO A SLOT, WIND COMES BACK THE OTHER WAY! -------
    if backwall > 0.03:
        # Violent reverse-direction hurricane spiral ripping round all four posts!
        rev_swirl = np.clip(
            np.sin((st["p_ang"] - np.float32(st["wall_ang"])) * np.float32(18.85) - st["p_y"] * np.float32(9.0)) * np.float32(0.65) + np.float32(0.45),
            0.0, 1.0,
        )
        b_pow = (0.95 + 0.35 * drive + 0.32 * bass) * backwall * vis
        paint(rgb, c["sick"], rev_swirl * st["p_front"] * np.float32(1.12 * b_pow), st["posts"])
        paint(rgb, c["gale"], rev_swirl * st["p_streak"] * st["p_front"] * np.float32(0.95 * b_pow), st["posts"])

        # Calm eye crushed to a thin dark center slot (|x| < 0.14) while howling reverse winds rip across roof & floor!
        outside_slot_r = np.clip((st["fr_ax"] - np.float32(0.12)) / np.float32(0.10), 0.0, 1.0)
        outside_slot_f = np.clip((st["ff_ax"] - np.float32(0.12)) / np.float32(0.10), 0.0, 1.0)
        gust_r = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(8.0) + np.float32(st["phase"] * 4.5))
        gust_f = np.float32(0.55) + np.float32(0.45) * np.sin(st["ff_x"] * np.float32(8.0) + np.float32(st["phase"] * 4.5))
        paint(rgb, c["gale"], outside_slot_r * gust_r * np.float32(1.05 * backwall * vis), st["front_roof"])
        paint(rgb, c["sick"], outside_slot_f * gust_f * np.float32((0.92 + 0.35 * bass) * backwall * vis), st["front_floor"])

    # --- 3. 172 BPM MEFJUS NEUROFUNK DRUMS & SUB -----------------------------------------------
    go = drive * alive * (0.18 + 0.78 * backwall) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["sick"] if backwall > 0.35 else c["cloud"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["gale"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["sick"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Mefjus tearing neuro lead): rides on top via s.hero_light ---------------
    if h.level > 0.22 and (backwall > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * backwall)
        paint(rgb, c["gale"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["sick"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
