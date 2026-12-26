"""The camera over the station gates: cool grey strangers drift across the front and side rails as loose
clouds of dots while four sharp white corner marks hop from face to face, close in, scan, reject and
let go. As the beat builds the reticle grows restless and narrows; on the drop it snaps tight on one face
and floods the front with warm copper and rose while the grey crowd freezes dead on the outer frame and
the white corner marks soften into a warm gold portrait frame. Kicks pulse a copper heartbeat up the
front posts, snares flash a rose-gold shutter glint, bass warms the lower frame, and the vocal hero
lights the portrait from within."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Recognise", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 319}
SWATCHES = {
    "cctv": "#7c90a8",
    "reticle": "#eef6ff",
    "scan": "#42d4cc",
    "copper": "#eb7530",
    "rose": "#f25582",
    "goldframe": "#ffd480",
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
    front = pz > 0.55
    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero(~front)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & (py < -0.84))
    front_roof = np.flatnonzero(front & (py > 0.84))
    posts = np.flatnonzero(at.post)

    # Precomputed grain for "loose clouds of dots" (strangers drifting through station gates)
    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    f_grain = np.ascontiguousarray(at.grain[front_all])
    s_px = np.ascontiguousarray(px[side_all])
    s_py = np.ascontiguousarray(py[side_all])
    s_grain = np.ascontiguousarray(at.grain[side_all])

    # Random seeded positions for 6 drifting commuter dot-clouds
    rng = cube.rng
    cloud_x = rng.uniform(-1.0, 1.0, 6).astype(np.float32)
    cloud_y = rng.uniform(-0.85, 0.85, 6).astype(np.float32)
    cloud_v = rng.uniform(0.18, 0.36, 6).astype(np.float32) * rng.choice([-1.0, 1.0], 6).astype(np.float32)

    return {
        "hero": Hero("voice", 280, 900),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": f_grain,
        "f_r": np.hypot(f_px, f_py).astype(np.float32),
        "side_all": side_all,
        "s_px": s_px,
        "s_py": s_py,
        "s_grain": s_grain,
        "front_posts": front_posts,
        "fp_y": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "posts": posts,
        "post_y": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "cloud_x": cloud_x,
        "cloud_y": cloud_y,
        "cloud_v": cloud_v,
        "phase": 0.0,
        "ret_x": 0.0,
        "ret_y": 0.15,
        "ret_age": 0.0,
        "ret_idx": 0,
        "lock_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_y": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["ret_age"] = 0.0
        st["lock_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    st["phase"] += beats

    if s.drop:
        st["lock_t"] = 0.0
    st["lock_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Hold down before the drop so the drop snaps wide & noticeably brighter (>10% brighter!)
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0

    # --- 1. DRIFTING GREY STRANGERS (move in verses, FREEZE DEAD on the drop!) ------------------
    # Locked-on state only engages once the drop/chorus lands (storm > 0.50); verses stay pure CCTV!
    locked = float(np.clip((storm - 0.48) / 0.28, 0.0, 1.0))
    calm = 1.0 - locked
    crowd_speed = (0.35 + 0.55 * drive) * max(0.0, 1.0 - locked * 1.4)
    if crowd_speed > 0.01:
        st["cloud_x"] = ((st["cloud_x"] + st["cloud_v"] * np.float32(beats * crowd_speed) + 1.2) % 2.4) - 1.2

    f_px, f_py, f_gr = st["f_px"], st["f_py"], st["f_grain"]
    if calm > 0.03:
        # Build loose dot-clouds of grey strangers on the front face
        dots = np.zeros(f_px.size, np.float32)
        for k in range(4):
            dx = f_px - st["cloud_x"][k]
            dy = f_py - st["cloud_y"][k]
            blob = np.clip(1.0 - (dx * dx + dy * dy) * np.float32(2.6), 0.0, 1.0)
            dots = np.maximum(dots, blob)
        # Speckled dot-cloud texture so they read as clouds of dots, not solid bars
        speck = (f_gr > 0.42).astype(np.float32)
        crowd_gain = np.float32((0.40 + 0.25 * drive) * alive * calm * narrow)
        paint(rgb, c["cctv"], dots * speck * crowd_gain, st["front_all"])

        # Four sharp white corner reticle marks hopping from face to face, closing in, rejecting!
        hop_len = 2.0 if pre_drop else (3.0 if drive > 0.5 else 4.5)
        st["ret_age"] += beats
        if st["ret_age"] >= hop_len or (ear.snap and st["ret_age"] > 1.2):
            st["ret_age"] = 0.0
            st["ret_idx"] = (st["ret_idx"] + 1) % 4
            st["ret_x"] = float(st["cloud_x"][st["ret_idx"]]) * 0.72
            st["ret_y"] = float(st["cloud_y"][st["ret_idx"]]) * 0.72

        # Box closes in from wide (0.68) to tight (0.28) over the hop
        u = min(1.0, st["ret_age"] / max(0.5, hop_len))
        half_w = np.float32(0.70 - 0.40 * u)
        half_h = np.float32(0.72 - 0.42 * u)
        ax = np.abs(f_px - np.float32(st["ret_x"]))
        ay = np.abs(f_py - np.float32(st["ret_y"]))
        # Four small corner brackets (where both ax ~ half_w and ay ~ half_h, or near edges of box)
        c_x = np.clip(1.0 - np.abs(ax - half_w) * np.float32(7.0), 0.0, 1.0) * (ay <= half_h + 0.14)
        c_y = np.clip(1.0 - np.abs(ay - half_h) * np.float32(7.0), 0.0, 1.0) * (ax <= half_w + 0.14)
        # Keep only the corners of the box (not full sides)
        near_corner = ((ax > half_w * 0.45) & (ay > half_h * 0.45)).astype(np.float32)
        brackets = np.maximum(c_x, c_y) * near_corner
        ret_gain = np.float32((0.78 + 0.25 * drive) * alive * calm * narrow)
        paint(rgb, c["reticle"], brackets * ret_gain, st["front_all"])
        # Brief cyan biometric scan tick at 60-85% of hop ("a number, no")
        if 0.55 < u < 0.85:
            paint(rgb, c["scan"], brackets * np.float32(0.55 * alive * calm * narrow), st["front_all"])
    else:
        # During the drop: frozen dim grey strangers standing dead still on the outer side rails
        s_dots = np.clip(1.0 - np.abs(st["s_px"] - st["cloud_x"][0]) * np.float32(2.8), 0.0, 1.0)
        paint(rgb, c["cctv"], s_dots * (st["s_grain"] > 0.60).astype(np.float32) * np.float32(0.24 * storm * alive), st["side_all"])

    # --- 2. THE DROP & STORM: LOCKED ON — WARM COPPER & ROSE PORTRAIT + GILDED FRAME -----------
    if locked > 0.03:
        snap_env = math.exp(-st["lock_t"] / 1.4) if st["lock_t"] < 4.0 else 0.0
        pulse = 0.85 + 0.38 * ear.thump * drive + 0.55 * snap_env

        # Warm copper & rose portrait filling the front face (rich, unmistakable human warmth!)
        if act in (0, 2):
            rad = np.float32(0.95 + 0.20 * math.sin(st["phase"] * 0.4) + 0.18 * ear.thump)
            rose_m = np.clip(1.0 - np.abs(st["f_r"] - rad * np.float32(0.72)) * np.float32(2.1), 0.0, 1.0)
            cop_m = np.clip(1.0 - np.abs(st["f_r"] - rad * np.float32(1.08)) * np.float32(2.1), 0.0, 1.0)
            paint(rgb, c["rose"], rose_m * np.float32(0.95 * pulse * locked * alive), st["front_all"])
            paint(rgb, c["copper"], cop_m * np.float32(1.05 * pulse * locked * alive), st["front_all"])
        else:
            ang = 0.55 * math.sin(st["phase"] * 0.25)
            u_d = f_px * np.float32(math.cos(ang)) + f_py * np.float32(math.sin(ang))
            cop_b = np.clip(1.0 - np.abs(u_d - np.float32(0.35 * math.sin(st["phase"] * 0.5))) * np.float32(2.6), 0.0, 1.0)
            rose_b = np.clip(1.0 - np.abs(u_d + np.float32(0.45 * math.sin(st["phase"] * 0.5))) * np.float32(2.6), 0.0, 1.0)
            paint(rgb, c["copper"], cop_b * np.float32(1.05 * pulse * locked * alive), st["front_all"])
            paint(rgb, c["rose"], rose_b * np.float32(0.95 * pulse * locked * alive), st["front_all"])

        # The four white corner marks have quietly turned into a warm gilded portrait frame!
        frame_glow = (0.72 + 0.35 * snap_env + 0.22 * h.level) * locked * alive
        paint(rgb, c["goldframe"], frame_glow, st["front_corners"])

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.28 + 0.88 * storm) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: warm copper heartbeat (in storm) or slate commuter surge (in verse) up the front posts
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.40)
        gap = np.float32(1.42 * st["kick_t"]) - st["fp_y"]
        surge = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        tone = c["copper"] if storm > 0.45 else c["cctv"]
        paint(rgb, tone, surge * np.float32(1.10 * go * k_env), st["front_posts"])

    # SNARE: rose-gold shutter glint (in storm) or crisp reticle snap (in verse)
    if st["snare_t"] < 0.85 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.24)
        if storm > 0.45:
            glint = np.clip(1.0 - np.abs(f_py - np.float32(0.8 - 1.6 * st["snare_t"])) * np.float32(5.0), 0.0, 1.0)
            paint(rgb, c["goldframe"], glint * np.float32(1.05 * go * s_env), st["front_all"])
            paint(rgb, c["rose"], 0.72 * go * s_env, st["front_roof"])
        else:
            paint(rgb, c["reticle"], 0.65 * go * s_env, st["front_corners"])

    # BASS: warm copper sill (in storm) or cool station threshold (in verse)
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        b_col = c["copper"] if storm > 0.45 else c["cctv"]
        paint(rgb, b_col, 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: VOCAL RECOGNITION (stays on top via s.hero_light) -------------------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_y"] = (h.pitch - 0.5) * 1.4
    st["vox_t"] += beats

    if st["vox_t"] < 1.8 and (h.held > 0.05 or h.level > 0.18):
        v_env = math.exp(-st["vox_t"] / 0.58) * (0.55 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        band = np.clip(1.0 - np.abs(f_py - np.float32(st["vox_y"])) * np.float32(5.2), 0.0, 1.0)
        if storm < 0.45:
            paint(rgb, c["reticle"], band * np.float32(v_env * 0.65), st["front_all"])
        else:
            paint(rgb, c["rose"], band * np.float32(v_env * 0.95), st["front_all"])
            paint(rgb, c["goldframe"], np.clip((band - 0.45) * 1.8, 0.0, 1.0) * np.float32(v_env * 0.75), st["front_all"])
