"""A wall of tiny gold cubes and one candle: every tile along the front and side frame has its own random
3D tilt. In the intro and verses the mosaic rests in dark umber until a single warm candle drifts across
the front face, waking only the tilted tesserae that catch its flame into a trailing drift of gold glints,
with two eyes and a wing beginning to emerge as the build grows. On the drop the west doors throw open:
low sunlight pours across the cube, catching thousands of little angled faces that shiver on every kick
and flash razor-sharp specular glints on every snare, while sub-bass warms the bronze floor and the vocal
hero sweeps bright shafts of gold across the mosaic."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pure Gold", "artist": "Calyx/TeeBee/Kemo", "bpm": 172.0, "seconds": 331}
SWATCHES = {
    "umber": "#5e2d0c",
    "candle": "#ff7612",
    "gold": "#ffba1c",
    "sun": "#ffea78",
    "glint": "#fff9db",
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
    rng = cube.rng
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.55
    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (pz > -0.55))
    front_posts = np.flatnonzero(at.post & front)
    front_floor = np.flatnonzero(front & (py < -0.84))
    front_corners = np.flatnonzero(at.corner & front)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])

    # Assign each small mosaic tessera (grouped in runs of ~4 LEDs for readable sparkle from 10m)
    # its own random 3D unit normal (nx, ny, nz)
    n_f = front_all.size
    tile_id = np.arange(n_f) // 4
    n_tiles = int(tile_id.max()) + 1
    raw_n = rng.normal(0.0, 1.0, (n_tiles, 3)).astype(np.float32)
    raw_n /= np.linalg.norm(raw_n, axis=1, keepdims=True) + 1e-6
    nx = np.ascontiguousarray(raw_n[tile_id, 0])
    ny = np.ascontiguousarray(raw_n[tile_id, 1])
    nz = np.ascontiguousarray(raw_n[tile_id, 2])

    # Same for side rails (subtle reflected gold mosaic)
    n_s = side_all.size
    s_tid = np.arange(n_s) // 5
    s_raw = rng.normal(0.0, 1.0, (int(s_tid.max()) + 1, 3)).astype(np.float32)
    s_raw /= np.linalg.norm(s_raw, axis=1, keepdims=True) + 1e-6
    s_nx = np.ascontiguousarray(s_raw[s_tid, 0])
    s_ny = np.ascontiguousarray(s_raw[s_tid, 1])

    # Byzantine "eyes and a wing" motif on the front face:
    # Two eyes near upper-left & upper-right posts, plus a sweeping wing arc across top-left to mid-right
    eye_l = np.clip(1.0 - np.hypot(f_px + 0.85, f_py - 0.52) * 3.8, 0.0, 1.0)
    eye_r = np.clip(1.0 - np.hypot(f_px - 0.85, f_py - 0.52) * 3.8, 0.0, 1.0)
    wing = np.clip(1.0 - np.abs(f_py - (0.35 - 0.55 * f_px)) * 4.5, 0.0, 1.0)
    motif = np.maximum(np.maximum(eye_l, eye_r), wing * 0.85).astype(np.float32)

    return {
        "hero": Hero("voice", 260, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "side_all": side_all,
        "s_nx": s_nx,
        "s_ny": s_ny,
        "motif": motif,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_floor": front_floor,
        "front_corners": front_corners,
        "phase": 0.0,
        "doors_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_ang": 0.0,
        "shiver": 0.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["shiver"] = 0.0
        st["doors_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["doors_t"] = 0.0
    st["doors_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    sun_open = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - sun_open

    f_px, f_py = st["f_px"], st["f_py"]
    nx, ny, nz = st["nx"], st["ny"], st["nz"]

    # --- 1. QUIET / BUILD: ONE CANDLE DRIFTING ACROSS DEAD BROWN MOSAIC -------------------------
    if calm > 0.03:
        # Candle wanders smoothly across the front wireframe
        cx = 0.78 * math.sin(st["phase"] * 0.22)
        cy = 0.72 * math.cos(st["phase"] * 0.17)
        dx = f_px - np.float32(cx)
        dy = f_py - np.float32(cy)
        dist = np.sqrt(dx * dx + dy * dy + np.float32(0.08))
        # Proximity halo of the candle (wide enough to wake a rich drift of tilted tiles)
        near_c = np.clip(1.0 - dist * np.float32(0.58), 0.0, 1.0)
        # Real 3D specular glint: only tiles tilted toward the candle wake up!
        lx, ly = -dx / dist, -dy / dist
        dot = nx * lx + ny * ly + nz * np.float32(0.50)
        wake = np.clip((dot - np.float32(0.18)) * np.float32(1.8), 0.0, 1.0) * near_c

        vis = max(alive, 0.24)
        c_gain = np.float32((0.75 + 0.28 * drive) * vis * calm * narrow)
        # Warm dark umber mosaic base across the front wall so the brown cubes are always felt
        paint(rgb, c["umber"], (0.22 + 0.35 * near_c) * np.float32(vis * calm * narrow), st["front_all"])
        paint(rgb, c["gold"], wake * c_gain, st["front_all"])
        # The candle flame itself
        flame = np.clip(1.0 - dist * np.float32(3.0), 0.0, 1.0)
        paint(rgb, c["candle"], flame * np.float32(0.95 * vis * calm * narrow), st["front_all"])
        paint(rgb, c["glint"], np.clip((wake - 0.50) * 2.2, 0.0, 1.0) * c_gain, st["front_all"])
        # Soft side-rail bronze glints catching the candlelight in 3D
        s_wake = np.clip((st["s_nx"] * np.float32(math.cos(st["phase"] * 0.22)) + st["s_ny"] * np.float32(math.sin(st["phase"] * 0.17)) - np.float32(0.25)) * np.float32(2.0), 0.0, 1.0)
        paint(rgb, c["umber"], s_wake * np.float32(0.45 * vis * calm * narrow), st["side_all"])
        paint(rgb, c["gold"], s_wake * np.float32(0.32 * vis * calm * narrow), st["side_all"])

        # Halfway through the build: eyes and a wing are nearly there!
        if s.opened >= 16 and not pre_drop:
            emerge = min(1.0, (s.opened - 16) / 24.0) * 0.58 * vis * calm
            paint(rgb, c["gold"], st["motif"] * (np.float32(0.35) + wake) * np.float32(emerge), st["front_all"])

    # --- 2. THE DROP & STORM: WEST DOORS THROWN OPEN — LOW SUN HITS THOUSANDS OF ANGLES ---------
    if sun_open > 0.03:
        if ear.kick or ear.snap:
            st["shiver"] = 1.0
        st["shiver"] *= math.exp(-beats / 0.55)

        door_burst = math.exp(-st["doors_t"] / 1.5) if st["doors_t"] < 4.5 else 0.0
        sun_theta = 0.65 * math.sin(st["phase"] * 0.28 + act * 1.2) + 0.42 * st["shiver"] * math.sin(st["phase"] * 3.1)
        sx = np.float32(math.cos(sun_theta))
        sy = np.float32(math.sin(sun_theta) * 0.65 - 0.15)
        sz = np.float32(0.55)

        s_dot = nx * sx + ny * sy + nz * sz
        gold_catch = np.clip((s_dot - np.float32(0.05)) * np.float32(1.65), 0.0, 1.0)
        glint_catch = np.clip((s_dot - np.float32(0.60)) * np.float32(2.9), 0.0, 1.0)

        if st["doors_t"] < 2.0:
            sweep_x = -1.1 + 2.2 * min(1.0, st["doors_t"] / 1.1)
            west_mask = np.clip((np.float32(sweep_x) - f_px) * np.float32(3.5) + np.float32(1.0), 0.25, 1.0)
        else:
            west_mask = np.float32(1.0)

        sun_pow = np.float32((0.95 + 0.42 * ear.thump * drive + 0.55 * door_burst) * sun_open * alive)
        paint(rgb, c["umber"], np.float32(0.34 * sun_open * alive), st["front_all"])
        paint(rgb, c["gold"], gold_catch * west_mask * sun_pow, st["front_all"])
        paint(rgb, c["sun"], glint_catch * west_mask * (sun_pow * np.float32(0.95)), st["front_all"])

        # Side rails catch rich reflected low-sun mosaic glints
        s_catch = np.clip((st["s_nx"] * sx + st["s_ny"] * sy + np.float32(0.08)) * np.float32(1.8), 0.0, 1.0)
        paint(rgb, c["gold"], s_catch * np.float32(0.78 * sun_open * alive), st["side_all"])
        paint(rgb, c["sun"], np.clip((s_catch - 0.55) * 2.2, 0.0, 1.0) * np.float32(0.65 * sun_open * alive), st["side_all"])

        if second and act in (0, 2):
            paint(rgb, c["sun"], st["motif"] * np.float32((0.68 + 0.35 * ear.thump) * sun_open * alive), st["front_all"])

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.20 + 0.92 * sun_open) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_ang"] += 1.9
    else:
        st["snare_t"] += beats

    # KICK: 24k gold surge shooting up the front posts + warm gold corners
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.45 * st["kick_t"]) - st["fp_y01"]
        bolt = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["gold"], bolt * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["sun"], bolt * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: razor-sharp specular white-gold glint across a fresh subset of tilted tiles!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        sa = st["snare_ang"]
        sn_dot = nx * np.float32(math.cos(sa)) + ny * np.float32(math.sin(sa))
        spark = np.clip((sn_dot - np.float32(0.52)) * np.float32(2.8), 0.0, 1.0)
        paint(rgb, c["glint"], spark * np.float32(1.25 * go * s_env), st["front_all"])
        paint(rgb, c["sun"], 0.68 * go * s_env, st["front_corners"])

    # BASS: molten bronze & deep gold floor threshold
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["candle"], 0.78 * b_lvl, st["front_floor"])
        paint(rgb, c["gold"], 0.45 * b_lvl * ear.thump, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: KEMO VOCAL & LEAD SHAFT (stays on top via s.hero_light) -------------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_x"] = (h.pitch - 0.5) * 1.5
    st["vox_t"] += beats

    if st["vox_t"] < 1.8 and (h.held > 0.05 or h.level > 0.18):
        v_env = math.exp(-st["vox_t"] / 0.55) * (0.55 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        shaft = np.clip(1.0 - np.abs(f_px - np.float32(st["vox_x"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["sun"], shaft * np.float32(v_env * 0.90), st["front_all"])
        paint(rgb, c["glint"], np.clip((shaft - 0.5) * 2.0, 0.0, 1.0) * np.float32(v_env * 0.70), st["front_all"])
