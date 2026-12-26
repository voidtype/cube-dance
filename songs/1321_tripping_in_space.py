"""A spacewalker who missed the handrail: a fat white dot on a long peach cord goes slowly head over
heels round the outside of the frame, and the cord wraps a post, unwinds, wraps the next. At the
drop the cord pays out to its end, twangs straight, and hauls him back through the middle, waving."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Tripping in Space",
    "artist": "Nu:Logic",
    "bpm": 174.0,
    "seconds": 356,
}
SWATCHES = {
    "suit": "#f5f9ff",
    "cord": "#ff9866",
    "twang": "#ffd998",
    "space": "#1e4596",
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


def _square_pos(u):
    """Map perimeter parameter u in [0, 1) around the front square frame to (x, y) in [-0.90, 0.90]."""
    u = u % 1.0
    s = u * 4.0
    if s < 1.0:
        return (-0.90 + 1.80 * s, 0.90)       # top rail left -> right
    if s < 2.0:
        return (0.90, 0.90 - 1.80 * (s - 1.0))  # right post top -> bottom
    if s < 3.0:
        return (0.90 - 1.80 * (s - 2.0), -0.90)  # floor rail right -> left
    return (-0.90, -0.90 + 1.80 * (s - 3.0))    # left post bottom -> top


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
    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_rails = np.flatnonzero((roof | floor) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.25))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Perimeter angle [0, 1) clockwise starting from top-left (-1, +1)
    # Using atan2 mapped cleanly so cord trails seamlessly around the square frame
    f_ang = np.ascontiguousarray(((np.arctan2(fx, fy) / (2.0 * math.pi)) + 0.125) % 1.0).astype(np.float32)
    f_stars = (at.grain[front_all] > 0.66).astype(np.float32)
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))

    return {
        "hero": Hero("lead", 322, 1055),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_rails": side_rails,
        "fx": fx,
        "fy": fy,
        "f_ang": f_ang,
        "f_stars": f_stars,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "orbit": 0.0,
        "phase": 0.0,
        "twang_t": 9.0,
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
        st["orbit"] = st["phase"] = st["bass"] = 0.0
        st["twang_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["orbit"] = (st["orbit"] + beats * (0.042 + 0.025 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    haul = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - haul
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["twang_t"] = 0.0
    st["twang_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fx = st["fx"]
    fy = st["fy"]
    f_ang = st["f_ang"]

    # --- 1. DEEP SPACE HANDRAIL & STARFIELD (subtle orbital framing) ---------------------------
    star_twinkle = np.float32(0.45) + np.float32(0.55) * np.sin(f_ang * np.float32(25.1) + np.float32(st["phase"] * 0.8))
    paint(rgb, c["space"], st["f_stars"] * star_twinkle * np.float32((0.36 + 0.24 * bass) * vis * narrow), st["front_all"])
    paint(rgb, c["space"], (0.16 + 0.14 * bass) * vis * calm * narrow, st["front_roof"])
    paint(rgb, c["space"], (0.16 + 0.16 * bass) * vis * calm * narrow, st["front_floor"])

    # --- 2. QUIET / VERSES: SPACEWALKER TUMBLING ROUND THE OUTSIDE & CORD WRAPPING POSTS -------
    if calm > 0.03:
        u_sw = st["orbit"]
        wx, wy = _square_pos(u_sw)
        # Head-over-heels gentle tumble wobble
        tumble = 0.07 * math.sin(st["phase"] * 1.6)
        dx = fx - np.float32(wx + tumble)
        dy = fy - np.float32(wy - tumble)
        d_sw = np.sqrt(dx * dx + dy * dy)

        # Fat bright white spacewalker dot
        sw_dot = np.clip(1.0 - d_sw / np.float32(0.36), 0.0, 1.0)
        # Long peach tether cord trailing 0.34 of the perimeter behind him
        behind = (np.float32(u_sw) - f_ang) % np.float32(1.0)
        cord_len = np.float32(0.34 if not pre_drop else (0.34 - 0.18 * (1.0 - narrow)))
        cord_trail = np.clip(1.0 - behind / cord_len, 0.0, 1.0) * (behind < cord_len).astype(np.float32)

        paint(rgb, c["cord"], cord_trail * np.float32((0.68 + 0.28 * drive) * vis * calm * narrow), st["front_all"])
        paint(rgb, c["suit"], sw_dot * np.float32(1.10 * vis * calm * narrow), st["front_all"])

        # Cord wraps a post, unwinds, wraps the next!
        # Right post wraps when u_sw is in [0.22, 0.65], left post wraps in [0.72, 1.0] or [0.0, 0.15]
        r_wrap = max(0.0, math.sin(math.pi * float(np.clip((u_sw - 0.18) / 0.45, 0.0, 1.0))))
        l_wrap = max(0.0, math.sin(math.pi * float(np.clip(((u_sw + 0.32) % 1.0) / 0.45, 0.0, 1.0))))
        if r_wrap > 0.04:
            coil_r = np.clip(np.sin(st["rp_y"] * np.float32(16.0) - np.float32(st["phase"] * 2.2)) * np.float32(0.7) + np.float32(0.45), 0.0, 1.0)
            paint(rgb, c["cord"], coil_r * np.float32(0.75 * r_wrap * vis * calm * narrow), st["right_post"])
        if l_wrap > 0.04:
            coil_l = np.clip(np.sin(st["lp_y"] * np.float32(16.0) + np.float32(st["phase"] * 2.2)) * np.float32(0.7) + np.float32(0.45), 0.0, 1.0)
            paint(rgb, c["cord"], coil_l * np.float32(0.75 * l_wrap * vis * calm * narrow), st["left_post"])

    # --- 3. THE DROP: CORD PAYS OUT TO ITS END, TWANGS STRAIGHT, HAULS HIM BACK WAVING! --------
    if haul > 0.03:
        # 8-beat haul cycle:
        # 0.00..0.28: taut peach cord snaps straight & twangs with plucked gold vibration
        # 0.28..0.85: hauls the fat white spacewalker briskly back across the frame, waving!
        # 0.85..1.00: rebounds warmly onto the anchor post
        cyc = (st["phase"] % 8.0) / 8.0
        dir_flip = 1.0 if (int(st["phase"] // 8.0) % 2 == 0) else -1.0

        # Taut cord twang vibration along top & bottom handrails + anchor posts
        twang_u = min(1.0, cyc / 0.30)
        twang_amp = math.exp(-twang_u * 2.4) * (0.6 + 0.4 * abs(math.sin(st["phase"] * 6.2)))
        cord_bar = (0.48 + 0.52 * twang_amp + 0.25 * drive) * haul * vis
        paint(rgb, c["cord"], cord_bar * 0.78, st["front_roof"])
        paint(rgb, c["cord"], cord_bar * 0.72, st["front_floor"])
        paint(rgb, c["twang"], (0.55 * twang_amp + 0.35 * math.exp(-st["twang_t"] / 1.5)) * haul * vis, st["front_posts"])

        # Spacewalker hauled back across the frame, waving!
        haul_u = float(np.clip((cyc - 0.18) / 0.68, 0.0, 1.0))
        # Sweeps briskly from one side (-0.88) to the other (+0.88) along top/bottom rails & posts
        hx = dir_flip * (-0.88 + 1.76 * haul_u)
        hy = 0.88 * math.cos(haul_u * math.pi)
        # Cheerful waving oscillation perpendicular to motion
        wave = 0.20 * math.sin(st["phase"] * 4.5)
        dx = fx - np.float32(hx)
        dy = fy - np.float32(hy)
        d_h = np.sqrt(dx * dx + dy * dy)
        sw_haul = np.clip(1.0 - d_h / np.float32(0.46), 0.0, 1.0)
        # Waving arm spark offset slightly from the suit
        d_wave = np.sqrt((fx - np.float32(hx + wave)) ** 2 + (fy - np.float32(hy - wave)) ** 2)
        wave_halo = np.clip(1.0 - d_wave / np.float32(0.32), 0.0, 1.0)

        paint(rgb, c["suit"], sw_haul * np.float32(1.18 * haul * vis), st["front_all"])
        paint(rgb, c["twang"], wave_halo * np.float32(0.72 * haul * vis), st["front_all"])

        # Warm peach reel-in glow onto side rails during heavy bass in the drop
        paint(rgb, c["cord"], (0.28 + 0.32 * bass) * haul * vis, st["side_rails"])

    # --- 4. 174 BPM LIQUID DNB DRUMS -----------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * haul) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["cord"], 0.78 * go * k_env, st["front_floor"])
        paint(rgb, c["space"], 0.55 * go * k_env, st["front_posts"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["suit"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["twang"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 5. HERO LEAD (Nu:Logic soaring liquid synth): rides on top via s.hero_light -----------
    if h.level > 0.22 and (haul > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.78 * haul)
        paint(rgb, c["twang"], 0.62 * h_pow, st["front_roof"])
        paint(rgb, c["suit"], 0.55 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
