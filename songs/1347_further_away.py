"""A planet on a very long ellipse: one sea-green bead crawls out to the farthest top corner, dimmer
and slower each bar, while a small gold sun sits hard in the near bottom corner. At the drop it
falls back in, whips round the sun in a white blur and is flung out further than before."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Further Away",
    "artist": "Camo & Krooked",
    "bpm": 175.0,
    "seconds": 257,
}
SWATCHES = {
    "sun": "#ffbe26",
    "planet": "#28eea8",
    "blur": "#f0fcff",
    "orbit": "#1c5686",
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


def _path_pos(u):
    """Map u in [0, 1] from bottom-left sun (-0.90, -0.90) -> top-left (-0.90, 0.90) -> top-right (0.90, 0.90)."""
    u = max(0.0, min(1.0, u))
    if u < 0.5:
        return (-0.90, -0.90 + 3.60 * u)
    return (-0.90 + 3.60 * (u - 0.5), 0.90)


def _return_pos(u):
    """Map u in [0, 1] from top-right (0.90, 0.90) -> bottom-right (0.90, -0.90) -> bottom-left sun (-0.90, -0.90)."""
    u = max(0.0, min(1.0, u))
    if u < 0.5:
        return (0.90, 0.90 - 3.60 * u)
    return (0.90 - 3.60 * (u - 0.5), -0.90)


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
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Far top-right depth rail where the planet gets flung out "further than before" on the drop!
    far_flung = np.flatnonzero(roof & (px > 0.72) & (pz <= 0.62))
    # Near bottom-left side rail catching the gold sun's slingshot corona
    sun_side = np.flatnonzero(floor & (px < -0.72) & (pz <= 0.62) & (pz > -0.30))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Distance from the small gold sun sitting hard in the near bottom-left corner (-0.90, -0.90)
    d_sun = np.ascontiguousarray(np.sqrt((fx + np.float32(0.90)) ** 2 + (fy + np.float32(0.90)) ** 2).astype(np.float32))
    sun_core = np.clip(1.0 - d_sun / np.float32(0.56), 0.0, 1.0).astype(np.float32)
    sun_halo = np.clip(1.0 - d_sun / np.float32(1.05), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 312, 936),
        "score": Score(),
        "front_all": front_all,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "far_flung": far_flung,
        "sun_side": sun_side,
        "fx": fx,
        "fy": fy,
        "d_sun": d_sun,
        "sun_core": sun_core,
        "sun_halo": sun_halo,
        "phase": 0.0,
        "sling_t": 9.0,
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
        st["sling_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    slingshot = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - slingshot
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["sling_t"] = 0.0
    st["sling_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fx = st["fx"]
    fy = st["fy"]

    # Small gold sun ALWAYS sits hard in the near bottom-left corner!
    sun_pulse = 0.85 + 0.25 * bass + 0.35 * slingshot
    paint(rgb, c["sun"], st["sun_core"] * np.float32(1.15 * sun_pulse * vis * narrow), st["front_all"])
    paint(rgb, c["sun"], st["sun_halo"] * np.float32((0.28 + 0.24 * slingshot) * vis * narrow), st["front_all"])

    # --- 1. QUIET / VERSES: SEA-GREEN BEAD CRAWLING OUT TO FARTHEST TOP CORNER -----------------
    if calm > 0.03:
        # Kepler deceleration: u = 1 - (1 - t)^2.2 -> slows down & dims as it nears aphelion!
        u_lin = (st["phase"] % 32.0) / 32.0
        u_out = 1.0 - (1.0 - u_lin) ** 2.2
        if pre_drop:
            u_out = 0.94 + 0.06 * (1.0 - narrow)  # Hanging poised at farthest top-right corner!
        px_b, py_b = _path_pos(u_out)
        d_b = np.sqrt((fx - np.float32(px_b)) ** 2 + (fy - np.float32(py_b)) ** 2)

        # Dimmer as it crawls further out, with a delicate orbital trace behind it
        dim_far = 1.0 - 0.42 * u_out
        bead = np.clip(1.0 - d_b / np.float32(0.36), 0.0, 1.0)
        sc = vis * calm * narrow
        paint(rgb, c["orbit"], (0.20 + 0.14 * drive) * sc, st["front_roof"])
        paint(rgb, c["orbit"], (0.18 + 0.12 * bass) * sc, st["front_floor"])
        paint(rgb, c["planet"], bead * np.float32(1.15 * dim_far * sc), st["front_all"])

    # --- 2. THE DROP: FALLS BACK IN, WHIPS ROUND THE SUN IN A WHITE BLUR, FLUNG FURTHER OUT! ---
    if slingshot > 0.03:
        # 8-beat slingshot cycle (synced to s.drop!):
        # 0.00..0.30: falls rapidly back in from top-right -> bottom-left sun
        # 0.30..0.52: WHIPS ROUND THE SUN IN A BLAZING WHITE BLUR!
        # 0.52..1.00: FLUNG OUT FURTHER THAN BEFORE (up left post -> top-right -> far depth rail!)
        cyc = (st["sling_t"] % 8.0) / 8.0
        if cyc < 0.30:
            u = (cyc / 0.30) ** 1.6  # Accelerating inward!
            bx, by = _return_pos(u)
            tx, ty = _return_pos(max(0.0, u - 0.18))
            d_b = np.sqrt((fx - np.float32(bx)) ** 2 + (fy - np.float32(by)) ** 2)
            d_t = np.sqrt((fx - np.float32(tx)) ** 2 + (fy - np.float32(ty)) ** 2)
            paint(rgb, c["planet"], np.clip(1.0 - d_b / np.float32(0.42), 0.0, 1.0) * np.float32(1.20 * slingshot * vis), st["front_all"])
            paint(rgb, c["blur"], np.clip(1.0 - d_t / np.float32(0.38), 0.0, 1.0) * np.float32(0.82 * slingshot * vis), st["front_all"])
        elif cyc < 0.54:
            # WHIPS ROUND THE SUN IN A BLAZING WHITE BLUR!
            whip_u = (cyc - 0.30) / 0.24
            whip_env = math.sin(math.pi * whip_u)
            blur_arc = np.clip(1.0 - st["d_sun"] / np.float32(1.35), 0.0, 1.0)
            paint(rgb, c["blur"], blur_arc * np.float32(1.25 * (0.45 + 0.75 * whip_env) * slingshot * vis), st["front_all"])
            paint(rgb, c["sun"], 0.90 * whip_env * slingshot * vis, st["sun_side"])
        else:
            # FLUNG OUT FURTHER THAN BEFORE!
            u = ((cyc - 0.54) / 0.46) ** 0.72
            bx, by = _path_pos(u)
            d_b = np.sqrt((fx - np.float32(bx)) ** 2 + (fy - np.float32(by)) ** 2)
            paint(rgb, c["planet"], np.clip(1.0 - d_b / np.float32(0.46), 0.0, 1.0) * np.float32(1.22 * slingshot * vis), st["front_all"])
            paint(rgb, c["blur"], np.clip(1.0 - d_b / np.float32(0.24), 0.0, 1.0) * np.float32(0.85 * slingshot * vis), st["front_all"])
            # When flung past u > 0.70, it shoots out onto the far top-right depth rail ("further than before"!)
            if u > 0.65:
                far_u = (u - 0.65) / 0.35
                paint(rgb, c["planet"], 0.95 * far_u * slingshot * vis, st["far_flung"])
                paint(rgb, c["blur"], 0.60 * far_u * slingshot * vis, st["far_flung"])

        # Luminous orbital ellipse frame glowing during the drop
        paint(rgb, c["orbit"], (0.38 + 0.32 * bass) * slingshot * vis, st["front_floor"])
        paint(rgb, c["orbit"], (0.36 + 0.28 * drive) * slingshot * vis, st["front_roof"])

    # --- 3. 175 BPM CAMO & KROOKED DRUMS & SUB -------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * slingshot) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["sun"], 0.84 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["blur"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["planet"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Camo & Krooked soaring synth): rides on top via s.hero_light ------------
    if h.level > 0.22 and (slingshot > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * slingshot)
        paint(rgb, c["blur"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["sun"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
