"""A dead leaf: burnt-orange flesh shrinks back from the edges week by week until only a lace of fine
bone-coloured veins is left. The drop is a boot; the veins shatter to brown dust that hangs at knee
height and thins to nothing."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Into Dust",
    "artist": "Noisia",
    "bpm": 171.62,
    "seconds": 260,
}
SWATCHES = {
    "leaf": "#dc5414",
    "vein": "#f4edd8",
    "dust": "#b47238",
    "boot": "#fff4d6",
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
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Knee-height dust zone wrapping onto side posts & side floor when the leaf shatters!
    knee_side = np.flatnonzero((floor | (py < -0.15)) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.40))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Distance from center for burnt-orange flesh shrinking back from the outer edges!
    f_rad = np.ascontiguousarray(np.sqrt(fx * fx + fy * fy).astype(np.float32))
    # Delicate skeleton-leaf lace of branching bone-coloured veins!
    vein_rib = np.clip((np.sin((np.abs(fx) * np.float32(0.8) + fy * np.float32(0.9)) * np.float32(18.0)) - np.float32(0.38)) * np.float32(2.6), 0.0, 1.0)
    vein_cross = np.clip((np.sin((fx * np.float32(1.1) - fy * np.float32(0.7)) * np.float32(22.0)) - np.float32(0.55)) * np.float32(2.8), 0.0, 1.0)
    f_veins = np.maximum(vein_rib, vein_cross).astype(np.float32)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_dust = (at.grain[front_posts] > 0.30).astype(np.float32)
    ks_dust = (at.grain[knee_side] > 0.36).astype(np.float32)

    return {
        "hero": Hero("lead", 312, 936),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "knee_side": knee_side,
        "f_rad": f_rad,
        "f_veins": f_veins,
        "fp_y": fp_y,
        "fp_dust": fp_dust,
        "ks_dust": ks_dust,
        "phase": 0.0,
        "boot_t": 9.0,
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
        st["boot_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    crushed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - crushed
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["boot_t"] = 0.0
    st["boot_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: BURNT-ORANGE LEAF FLESH SHRINKS BACK -> FINE BONE-COLOURED VEINS ---
    if calm > 0.03:
        sc = vis * calm * narrow
        # Burnt-orange flesh shrinks progressively inward away from the outer corners over 32 beats!
        decay = 1.0 if pre_drop else ((st["phase"] % 32.0) / 32.0)
        flesh_edge = 1.48 - 0.62 * decay
        flesh_m = np.clip((np.float32(flesh_edge) - st["f_rad"]) / np.float32(0.18), 0.0, 1.0)

        paint(rgb, c["leaf"], flesh_m * np.float32((0.36 + 0.12 * drive) * (1.0 - 0.50 * decay) * sc), st["front_all"])
        # Fine bone-coloured skeleton veins emerge sharper as the orange flesh recedes!
        paint(rgb, c["vein"], st["f_veins"] * np.float32((0.26 + 0.44 * decay) * sc), st["front_all"])

    # --- 2. THE DROP: THE BOOT SLAMS DOWN -> SHATTERS TO BROWN DUST HANGING AT KNEE HEIGHT! ----
    if crushed > 0.03:
        # 8-beat boot-crunch & knee-height suspended dust cycle (synced to s.drop!)
        cyc8 = st["boot_t"] % 8.0
        if cyc8 < 1.3:
            # THE BOOT SLAMS STRAIGHT DOWN FROM ROOF TO FLOOR!
            u = cyc8 / 1.3
            slam_y = 1.0 - u
            boot_bar = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(slam_y)) / np.float32(0.28), 0.0, 1.0)
            paint(rgb, c["boot"], boot_bar * np.float32(1.30 * crushed * vis), st["front_posts"])
            paint(rgb, c["vein"], st["f_veins"] * np.float32(0.95 * (1.0 - 0.6 * u) * crushed * vis), st["front_all"])

        # Suspended brown leaf dust hanging thickly at KNEE HEIGHT (y in 0..0.68) & thinning slowly!
        thin = 1.0 - 0.32 * (cyc8 / 8.0)
        knee_band = np.clip((np.float32(0.68 + 0.18 * bass) - st["fp_y"]) / np.float32(0.24), 0.0, 1.0)
        swirl = np.float32(0.55) + np.float32(0.45) * np.sin(st["fp_y"] * np.float32(14.0) - np.float32(st["phase"] * 2.2))
        d_pow = (1.12 + 0.38 * drive + 0.35 * bass) * thin * crushed * vis

        paint(rgb, c["dust"], knee_band * swirl * st["fp_dust"] * np.float32(1.28 * d_pow), st["front_posts"])
        paint(rgb, c["dust"], (0.85 + 0.38 * bass) * thin * crushed * vis, st["front_floor"])
        paint(rgb, c["dust"], st["ks_dust"] * np.float32((0.78 + 0.32 * bass) * thin * crushed * vis), st["knee_side"])
        # Shattered bone-vein fragments glinting brightly in the dust & along the roof
        paint(rgb, c["vein"], (0.68 + 0.35 * h.level) * thin * crushed * vis, st["front_roof"])
        paint(rgb, c["leaf"], knee_band * (np.float32(1.0) - swirl) * np.float32(0.75 * crushed * vis), st["front_posts"])

    # --- 3. 172 BPM NOISIA CRUNCHING NEUROFUNK DRUMS -------------------------------------------
    go = drive * alive * (0.18 + 0.78 * crushed) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["dust"] if crushed > 0.35 else c["leaf"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["boot"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["vein"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Noisia tearing neuro bass): rides on top via s.hero_light ---------------
    if h.level > 0.22 and (crushed > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * crushed)
        paint(rgb, c["boot"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["dust"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
