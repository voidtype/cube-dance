"""Daguerre's painted sheet with a day on each side: an alpine village hangs on the front face in deep ink
blue with tiny warm pin-prick chalet windows while behind it a pulley slowly opens rear shutters, letting
an apricot dawn glow thin the night. On the drop every shutter is thrown back and the front night cloth
disappears into backlit daybreak: glowing apricot mountain peaks along the upper posts and roof, wet
cyan-slate roofs glinting across the mid-frame, and a bright sunlit road across the floor. Kicks lift
apricot sunrise waves up the front posts, snares throw open bright skylight bursts, sub-bass shimmers
wet-blue along the floor, and Tasha Baxter's vocal hero floods the front with full morning radiance."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Daybreak feat. Tasha Baxter - Original Mix", "artist": "Brookes Brothers", "bpm": 174.0, "seconds": 256}
SWATCHES = {
    "inkblue": "#1a4db8",
    "window": "#ffd059",
    "apricot": "#ff8542",
    "wetroof": "#42c8e8",
    "road": "#fff2cf",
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
    front = pz > 0.58
    back = pz < -0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    back_roof = np.flatnonzero(back & roof)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    f_y01 = ((f_py + 1.0) * 0.5).astype(np.float32)

    # 10 tiny warm pin-prick chalet windows dotted across the front alpine village!
    win_pts = (
        (-0.95, -0.55), (-0.95, -0.10), (-0.95, 0.35),
        (0.95, -0.45), (0.95, 0.05), (0.95, 0.45),
        (-0.55, -0.95), (-0.15, -0.95), (0.25, -0.95), (0.65, -0.95),
    )
    windows = np.zeros(front_all.size, np.float32)
    for wx, wy in win_pts:
        d = np.hypot(f_px - np.float32(wx), f_py - np.float32(wy))
        windows = np.maximum(windows, np.clip(1.0 - d * np.float32(14.0), 0.0, 1.0))

    # Alpine silhouette layers on front face:
    # Apricot peaks (upper half), wet roofs (mid band), sunlit road (bottom centre)
    peaks = np.clip((f_y01 - np.float32(0.42)) * np.float32(2.4), 0.0, 1.0).astype(np.float32)
    wet_mid = np.clip(1.0 - np.abs(f_y01 - np.float32(0.38)) * np.float32(3.8), 0.0, 1.0).astype(np.float32)
    road_m = np.clip(1.0 - np.abs(px[front_floor]) * np.float32(1.4), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("voice", 320, 1150),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_y01": f_y01,
        "windows": windows,
        "peaks": peaks,
        "wet_mid": wet_mid,
        "road_m": road_m,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "back_roof": back_roof,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "dawn_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_y": 0.3,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["dawn_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["dawn_t"] = 0.0
    st["dawn_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    day = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    night = 1.0 - day
    vis = max(alive, 0.18)

    # --- 1. QUIET / NIGHT: INK-BLUE ALPINE VILLAGE, PIN-PRICK WINDOWS & REAR PULLEY SHUTTERS ----
    if night > 0.03:
        # Night thins slowly as the rear pulley opens
        pulley = min(0.85, 0.05 + 0.015 * (s.opened % 55))
        n_gain = (0.48 + 0.18 * drive) * vis * night * narrow * (1.0 - 0.35 * pulley)
        paint(rgb, c["inkblue"], st["peaks"] * np.float32(n_gain), st["front_all"])
        # Warm pin-prick chalet windows gently twinkling
        twinkle = 0.78 + 0.22 * math.sin(st["phase"] * 1.3)
        paint(rgb, c["window"], st["windows"] * np.float32(0.95 * twinkle * vis * night * narrow), st["front_all"])
        # Behind the cloth: soft apricot dawn creeping through the opening back shutters!
        if pulley > 0.12:
            paint(rgb, c["apricot"], 0.55 * pulley * vis * night * narrow, st["back_roof"])

    # --- 2. THE DROP & DAYBREAK: SHUTTERS THROWN BACK — APRICOT PEAKS, WET ROOFS & SUNLIT ROAD --
    if day > 0.03:
        burst = math.exp(-st["dawn_t"] / 1.5) if st["dawn_t"] < 4.5 else 0.0
        sun_pow = (0.88 + 0.40 * ear.thump * drive + 0.55 * burst) * day * alive

        # Apricot peaks glowing across the upper front face & roof!
        paint(rgb, c["apricot"], st["peaks"] * np.float32(1.05 * sun_pow), st["front_all"])
        # Wet cyan-slate roofs glinting across the mid-frame!
        shimmer = 0.72 + 0.28 * math.sin(st["phase"] * 0.9)
        paint(rgb, c["wetroof"], st["wet_mid"] * np.float32(0.92 * shimmer * sun_pow), st["front_all"])
        # Bright sunlit alpine road along the front floor!
        paint(rgb, c["road"], st["road_m"] * np.float32(0.95 * sun_pow), st["front_floor"])

        # Backlit diorama glow pouring forward along the side rails!
        ray_z = (st["phase"] * 0.35) % 1.0
        rays = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(ray_z)) * np.float32(3.8), 0.0, 1.0)
        paint(rgb, c["apricot"] if (act % 2 == 0) else c["wetroof"], rays * np.float32(0.75 * day * alive), st["side_all"])
        if second:
            paint(rgb, c["road"], np.clip((rays - 0.55) * 2.2, 0.0, 1.0) * np.float32(0.70 * day * alive), st["side_all"])

    # --- 3. FULL-POWER LIQUID DNB DRUMS & BASS (whenever s.drive is high) -----------------------
    go = drive * alive * (0.18 + 0.94 * day) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: radiant apricot sunrise wave climbing up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.45 * st["kick_t"]) - st["fp_y01"]
        rise = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["apricot"] if day > 0.4 else c["inkblue"], rise * np.float32(1.12 * go * k_env), st["front_posts"])
        paint(rgb, c["road"] if day > 0.4 else c["window"], rise * np.float32(0.50 * go * k_env), st["front_posts"])

    # SNARE: skylight shutter thrown wide — bright sunlit ivory flash on roof & upper corners!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["road"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["apricot"] if day > 0.4 else c["window"], 0.68 * go * s_env, st["front_roof"])

    # BASS: wet morning-dew cyan reflection along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["wetroof"] if day > 0.4 else c["inkblue"], 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: TASHA BAXTER'S SOARING VOCAL (stays on top via s.hero_light) --------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_y"] = (h.pitch - 0.5) * 1.45
    st["vox_t"] += beats

    if st["vox_t"] < 1.7 and (h.held > 0.05 or h.level > 0.16):
        v_env = math.exp(-st["vox_t"] / 0.55) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        beam = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["vox_y"])) * np.float32(5.2), 0.0, 1.0)
        if day > 0.4:
            paint(rgb, c["road"], beam * np.float32(v_env * 0.95), st["front_all"])
            paint(rgb, c["apricot"], beam * np.float32(v_env * 0.55), st["front_all"])
        else:
            paint(rgb, c["window"], beam * np.float32(v_env * 0.80), st["front_all"])
