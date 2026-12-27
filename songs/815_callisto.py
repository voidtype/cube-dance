"""Jupiter's most battered moon: a dark, slow-rolling ball across the front of the cube, where each snare
stamps a crisp frost-white crater ring over the older impacts and the lead carves a concentric ice basin.
Before a drop the crust darkens down to hairline lunar rims. At the drop the crust splits along the crater
rings and great-circle faults, and a black-blue subsurface ocean heaves out through the frame in stark bands."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Callisto", "artist": "Reso", "bpm": 174.0, "seconds": 335}
SWATCHES = {
    "crust": "#223856",
    "frost": "#f0f9ff",
    "rim": "#58beff",
    "abyss": "#0038f0",
    "surge": "#00b8ff",
    "core": "#aaf8ff",
}
KNOBS = {
    "tide": Knob(1.0, 0.2, 1.8),
    "craters": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "impact": Pad("fire", "frost"),
    "rift": Pad("hold", "surge"),
}

MOON_CENTER = np.array([0.0, 0.0, 0.38], np.float32)
MAX_CRATERS = 4


def _rot_matrix(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], np.float32)
    return (rz @ rx @ ry).astype(np.float32)


def _paint(rgb, tone, weight, where=None):
    lit = np.flatnonzero(weight > 0.03)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    v = weight[lit]
    rgb[idx, 0] += tone[0] * v
    rgb[idx, 1] += tone[1] * v
    rgb[idx, 2] += tone[2] * v


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    rel = p - MOON_CENTER
    rad = np.linalg.norm(rel, axis=1).astype(np.float32)
    u = (rel / np.maximum(rad[:, None], 1e-4)).astype(np.float32)
    # Active front+sides subset (~70% of LEDs) keeps the front bold and speeds up per-frame math
    vis = np.flatnonzero(at.z > -0.35)
    u_vis = u[vis]
    p_vis = p[vis]
    z_vis = at.z[vis].astype(np.float32)
    fw_vis = np.where(z_vis > 0.25, 1.0, 0.55).astype(np.float32)
    # Narrow crescent where the moon's front limb cuts the truss
    limb_vis = (np.clip(1.0 - np.abs(rad[vis] - 1.56) / 0.13, 0.0, 1.0) * (z_vis > 0.25)).astype(np.float32)
    front_posts = np.flatnonzero(at.post & (at.z > 0.2))
    all_posts = np.flatnonzero(at.post)
    y01_posts = ((at.y[all_posts] + 1.0) * 0.5).astype(np.float32)
    pw_posts = np.where(at.z[all_posts] > 0.2, 1.0, 0.45).astype(np.float32)
    faults = np.array([
        [0.85, 0.42, 0.31],
        [-0.34, 0.87, 0.36],
    ], np.float32)
    faults /= np.linalg.norm(faults, axis=1, keepdims=True)
    seed_dirs = np.array([
        [0.24, 0.26, 0.93],
        [-0.44, -0.22, 0.87],
    ], np.float32)
    seed_dirs /= np.linalg.norm(seed_dirs, axis=1, keepdims=True)
    craters = [
        [seed_dirs[0], 0.40, 2.0, 0.78],
        [seed_dirs[1], 0.34, 7.0, 0.65],
    ]
    return {
        "hero": Hero("lead", 260, 820),
        "score": Score(),
        "vis": vis,
        "u": u,
        "u_vis": u_vis,
        "p_vis": p_vis,
        "z_vis": z_vis,
        "fw_vis": fw_vis,
        "limb_vis": limb_vis,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "y01_posts": y01_posts,
        "pw_posts": pw_posts,
        "faults": faults,
        "craters": craters,
        "yaw": 0.0,
        "clock": 0.0,
        "tide_phase": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "note_age": 9.0,
        "heave": 99.0,
        "bass": 0.0,
        "ocean": 0.0,
        "ejecta": [],
        "basin_dir": np.array([0.0, 0.12, 0.99], np.float32),
        "basin_age": 9.0,
        "pad_cool": 9.0,
        "was_calm": False,
        "heaves": 0,
    }


def _stamp_crater(st, R, rng, radius, strength, front_bias=True):
    if front_bias:
        az = float(rng.uniform(-0.88, 0.88))
        el = float(rng.uniform(-0.72, 0.72))
        w = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], np.float32)
    else:
        az = float(rng.uniform(-1.1, 1.1))
        el = float(rng.uniform(-0.8, 0.8))
        w = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], np.float32)
    local = R.T @ w
    local /= max(float(np.linalg.norm(local)), 1e-4)
    st["craters"].append([local, float(radius), 0.0, float(strength)])
    if len(st["craters"]) > MAX_CRATERS:
        st["craters"] = st["craters"][-MAX_CRATERS:]
    return w


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    rng = f.cube.rng
    k_tide = f.knob["tide"]
    k_craters = f.knob["craters"]

    if f.discontinuity:
        st["ejecta"].clear()
        st.update(
            kick_age=9.0, snap_age=9.0, note_age=9.0, heave=99.0,
            bass=0.0, ocean=0.0, basin_age=9.0, was_calm=False,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 4.0 * f.energy) if f.energy < 0.25 else 1.0
    st["clock"] += beats * way
    st["kick_age"] += beats
    st["snap_age"] += beats
    st["note_age"] += beats
    st["heave"] += beats
    st["basin_age"] += beats
    st["pad_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))

    # Intro hold ONLY when approaching the opening Chorus (s.togo < 20), never if dropped mid-song!
    intro_hold = (s.drops == 0) and (s.togo < 20.0 or (s.opened < 12 and s.drive < 0.45))
    pre_drop = (s.togo < 8.0 and s.since > 8.0)

    # Catch both Rekordbox drops AND real audio drops after a dip/breakdown (never during intro_hold!)
    if not intro_hold and (s.calm > 1.8 or ear.drive < 0.40):
        st["was_calm"] = True
    audio_drop = (
        (not intro_hold)
        and st["was_calm"]
        and st["heave"] > 14.0
        and (ear.drop or (ear.kick and ear.rumble > 0.30 and f.energy > 0.38) or (ear.thump > 0.65 and f.energy > 0.42))
    )
    if s.drop or audio_drop:
        st["heave"] = 0.0
        st["was_calm"] = False
        st["heaves"] += 1
        st["basin_age"] = 0.0
        st["basin_dir"] = np.array([0.0, 0.08, 0.996], np.float32)

    rift_held = f.pad["rift"].held
    raging = (not intro_hold) and ((s.storm > 0.45) or (s.drive > 0.50) or (st["heave"] < 16.0))
    ocean_goal = 0.0
    if rift_held:
        ocean_goal = 1.0
    elif intro_hold or pre_drop:
        ocean_goal = 0.0
    elif st["heave"] < 14.0:
        ocean_goal = 1.0
    elif raging:
        ocean_goal = float(np.clip(0.58 + 0.42 * max(s.storm, s.drive), 0.0, 1.0))
    elif s.drive > 0.35:
        ocean_goal = 0.22 * s.drive
    st["ocean"] += (ocean_goal - st["ocean"]) * (1.0 - np.exp(-beats / (0.06 if ocean_goal > st["ocean"] else 1.4)))
    ocean = float(st["ocean"])

    roll_speed = 0.065 + 0.085 * s.drive + 0.10 * ocean
    st["yaw"] += beats * way * roll_speed
    R = _rot_matrix(st["yaw"], 0.26 * np.sin(st["clock"] * 0.045), 0.12 * np.sin(st["clock"] * 0.03))

    if ear.kick:
        st["kick_age"] = 0.0
    if ear.snap and st["snap_age"] > 0.48:
        st["snap_age"] = 0.0
        w = _stamp_crater(st, R, rng, rng.uniform(0.28, 0.46), 1.0, front_bias=True)
        st["ejecta"] = [[w, 0.0, 1.0]]
    if f.pad["impact"].pressed and st["pad_cool"] > 0.38:
        st["pad_cool"] = 0.0
        w = _stamp_crater(st, R, rng, 0.48, 1.25, front_bias=True)
        st["ejecta"] = [[w, 0.0, 1.15]]
    if h.note and st["note_age"] > 0.48:
        st["note_age"] = 0.0
        az = (h.pitch - 0.5) * 1.2
        el = float(rng.uniform(-0.38, 0.45))
        st["basin_dir"] = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], np.float32)
        st["basin_age"] = 0.0
        _stamp_crater(st, R, rng, 0.24 + 0.22 * h.pitch, 0.88, front_bias=False)

    for cr in st["craters"]:
        cr[2] += beats
    st["craters"] = [cr for cr in st["craters"] if cr[2] < 18.0]

    vis = st["vis"]
    u_vis, p_vis, fw = st["u_vis"], st["p_vis"], st["fw_vis"]
    n_vis = len(vis)
    act = (s.scene + st["heaves"]) % 4
    hold_scale = 0.28 if intro_hold else (0.38 if pre_drop else 1.0)

    w_abyss = np.zeros(n_vis, np.float32)
    w_surge = np.zeros(n_vis, np.float32)
    w_frost = np.zeros(n_vis, np.float32)
    w_core = np.zeros(n_vis, np.float32)

    # --- 1. Lunar limb & fault lines ---
    faults_w = (R @ st["faults"].T).astype(np.float32)
    min_fault = np.abs(u_vis @ faults_w).min(axis=1)
    crack_w = 0.016 + 0.068 * ocean * k_tide + 0.052 * st["bass"] * s.drive
    if st["heave"] < 14.0:
        crack_w += 0.115 * max(0.0, 1.0 - st["heave"] / 14.0)
    in_crack = np.clip((crack_w - min_fault) * 38.0, 0.0, 1.0)

    # Dark moon limb only on the front crescent when ocean is calm
    crust_w = st["limb_vis"] * (1.0 - in_crack) * (0.34 * (1.0 - 0.55 * ocean)) * hold_scale * alive
    _paint(rgb, c["crust"], crust_w, vis)

    if pre_drop or intro_hold:
        tremor = np.clip((0.018 - min_fault) * 52.0, 0.0, 1.0) * (0.20 + 0.22 * ear.thump) * fw * alive
        _paint(rgb, c["rim"], tremor * 0.42, vis)

    # --- 2. Subsurface black-blue ocean heaving out of the splits ---
    st["tide_phase"] += beats * way * (0.40 + 0.50 * s.drive + 0.45 * ocean)
    if ocean > 0.03:
        # Drop burst: bright expanding ocean sheet & blazing fault core held wide across the 4-second drop window!
        if st["heave"] < 14.0:
            b_env = float(np.clip(1.25 - st["heave"] / 14.0, 0.0, 1.0))
            sheet = np.clip((0.36 - np.abs(st["z_vis"] - (1.0 - 0.11 * st["heave"]))) * 5.0, 0.0, 1.0) * b_env
            np.maximum(w_abyss, sheet * 1.15, out=w_abyss)
            np.maximum(w_surge, in_crack * (1.05 + 0.55 * b_env), out=w_surge)
            np.maximum(w_core, np.clip((0.058 - min_fault) * 30.0, 0.0, 1.0) * (b_env * 1.30), out=w_core)

        # Abyssal ocean inside the cracks
        np.maximum(w_abyss, in_crack * (1.02 * ocean), out=w_abyss)
        np.maximum(w_surge, in_crack * ((0.35 + 0.65 * st["bass"]) * ocean) * fw, out=w_surge)

        # One focused sculptural ocean band per scene (plenty of black around it!)
        if act == 0:
            tide_y = -0.50 + 0.62 * st["bass"] * k_tide + 0.24 * np.sin(1.8 * p_vis[:, 0] - st["tide_phase"])
            d_t = np.abs(p_vis[:, 1] - tide_y)
            np.maximum(w_abyss, np.clip((0.17 - d_t) * 10.0, 0.0, 1.0) * (0.92 * ocean) * fw, out=w_abyss)
            np.maximum(w_surge, np.clip((0.055 - d_t) * 24.0, 0.0, 1.0) * (0.92 * ocean) * fw, out=w_surge)
        elif act == 1:
            plume_h = float(np.clip(0.18 + 0.78 * st["bass"] * k_tide + 0.34 * ear.thump, 0.0, 1.08))
            py = st["y01_posts"]
            jet = np.clip((plume_h - py) * 7.0, 0.0, 1.0) * np.clip((py - (plume_h - 0.42)) * 5.5, 0.0, 1.0)
            _paint(rgb, c["surge"], jet * (1.02 * ocean * alive) * st["pw_posts"], st["all_posts"])
            crest = np.clip((0.075 - np.abs(py - plume_h)) * 20.0, 0.0, 1.0)
            _paint(rgb, c["core"], crest * (1.05 * ocean * alive) * st["pw_posts"], st["all_posts"])
        elif act == 2:
            c1 = float(np.cos(((st["tide_phase"] * 0.42) % 1.0) * 2.1 + 0.16))
            r1 = np.clip((0.072 - np.abs(u_vis[:, 2] - c1)) * 18.0, 0.0, 1.0)
            np.maximum(w_abyss, r1 * (0.95 * ocean) * fw, out=w_abyss)
            np.maximum(w_surge, r1 * ((0.50 + 0.50 * st["bass"]) * ocean) * fw, out=w_surge)
        else:
            wave_c = 0.72 * p_vis[:, 1] + 0.52 * p_vis[:, 0] * np.cos(st["tide_phase"] * 0.35)
            d_w = np.abs(wave_c - 1.05 * np.sin(st["tide_phase"] * 0.65))
            np.maximum(w_abyss, np.clip((0.18 - d_w) * 10.0, 0.0, 1.0) * (0.92 * ocean) * fw, out=w_abyss)
            np.maximum(w_surge, np.clip((0.055 - d_w) * 24.0, 0.0, 1.0) * ((0.65 + 0.45 * st["bass"]) * ocean) * fw, out=w_surge)

        if st["kick_age"] < 0.90 and s.drive > 0.25:
            shock_ang = 0.22 + 2.15 * st["kick_age"]
            cos_s, sin_s = float(np.cos(shock_ang)), max(0.24, float(np.sin(shock_ang)))
            ring = np.clip((0.072 * sin_s - np.abs(u_vis[:, 2] - cos_s)) / (0.036 * sin_s), 0.0, 1.0)
            fade_k = max(0.0, 1.0 - st["kick_age"] / 0.90)
            np.maximum(w_core, ring * (fade_k * (0.65 + 0.40 * s.drive)) * fw, out=w_core)

    # --- 3. Stamped frost-white crater rings (razor-sharp on black!) ---
    if st["craters"]:
        dirs_local = np.stack([cr[0] for cr in st["craters"]], axis=1)
        dirs_world = (R @ dirs_local).astype(np.float32)
        dots = u_vis @ dirs_world
        for idx_c, (_, rad_c, age, strength) in enumerate(st["craters"]):
            fade = float(np.clip(1.0 - age / 18.0, 0.0, 1.0) ** 0.8 * strength)
            if fade < 0.04:
                continue
            r_eff = rad_c * k_craters * (1.0 + 0.06 * ear.thump)
            cos_r = float(np.cos(r_eff))
            sin_r = max(0.22, float(np.sin(r_eff)))
            col = dots[:, idx_c]
            d = np.abs(col - cos_r)
            ring = np.clip((0.034 * sin_r - d) / (0.018 * sin_r), 0.0, 1.0)
            fresh = 1.0 + 0.45 * float(np.exp(-age / 1.0))
            np.maximum(w_frost, ring * (fade * fresh * (0.65 + 0.35 * hold_scale)) * fw, out=w_frost)
            if ocean > 0.25:
                bowl = np.clip((col - (cos_r + 0.03 * sin_r)) / (0.06 * sin_r), 0.0, 1.0)
                np.maximum(w_abyss, bowl * (fade * ocean * 0.72) * fw, out=w_abyss)

    # --- 4. Snare ejecta ring ---
    for ej in st["ejecta"]:
        ej[1] += beats
        r_now = 0.20 + 1.55 * ej[1]
        cos_e, sin_e = float(np.cos(r_now)), max(0.22, float(np.sin(r_now)))
        ring = np.clip((0.058 * sin_e - np.abs(u_vis @ ej[0] - cos_e)) / (0.028 * sin_e), 0.0, 1.0)
        fade = max(0.0, 1.0 - ej[1] / 0.95) * ej[2]
        np.maximum(w_frost, ring * fade * fw, out=w_frost)
    st["ejecta"] = [ej for ej in st["ejecta"] if ej[1] < 0.95]

    # Paint accumulated layers in 4 fast vectorized passes
    _paint(rgb, c["abyss"], w_abyss * alive, vis)
    _paint(rgb, c["surge"], w_surge * alive, vis)
    _paint(rgb, c["frost"], w_frost * alive, vis)
    _paint(rgb, c["core"], w_core * alive, vis)

    rgb *= (1.0 - 0.28 * h.shine) * s.light

    # --- 5. Hero lead: crisp concentric ice basin on front face ---
    if st["basin_age"] < 2.2 or h.level > 0.25:
        dot_b = u_vis @ st["basin_dir"]
        hero_gain = 0.28 if intro_hold else (0.45 if pre_drop else 1.0)
        pulse = max(float(np.exp(-st["basin_age"] / 0.65)), 0.70 * h.level) * hero_gain
        r1 = 0.16 + 0.36 * min(1.0, st["basin_age"] / 0.85)
        r2 = r1 + 0.20
        c1, s1 = float(np.cos(r1)), max(0.22, float(np.sin(r1)))
        c2, s2 = float(np.cos(r2)), max(0.22, float(np.sin(r2)))
        ring1 = np.clip((0.038 * s1 - np.abs(dot_b - c1)) / (0.018 * s1), 0.0, 1.0)
        ring2 = np.clip((0.030 * s2 - np.abs(dot_b - c2)) / (0.016 * s2), 0.0, 1.0) * 0.60
        front_only = (st["z_vis"] > 0.20).astype(np.float32)
        h_val = np.maximum(ring1, ring2) * (pulse * alive * s.hero_light) * front_only
        _paint(rgb, c["core"], h_val * 0.95, vis)
        _paint(rgb, c["frost"], ring1 * (pulse * 0.65 * alive * s.hero_light) * front_only, vis)
