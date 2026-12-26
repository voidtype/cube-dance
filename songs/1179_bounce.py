"""Follow the bouncing ball: six plain white picture-house lyric dashes sit along the front bottom edge
while a fat tomato-red ball hops from one to the next, squashing each word orange as it lands with quick
hops on short dashes and a high slow loop on long ones. On the drop the words run out: the tomato ball
ricochets wildly across the front posts, corners and roof from underneath, leaving glowing electric-violet
and tangerine dents wherever it hits. Kicks bounce tomato waves up the front posts, snares crack impact
rings on the corners, Dub Phizix's massive sub-bass shakes the floor, and later drops unleash a second
bouncing ball across the frame."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bounce", "artist": "Dub Phizix", "bpm": 174.0, "seconds": 275}
SWATCHES = {
    "lyric": "#f5f0e6",
    "ball": "#ff2914",
    "squash": "#ff9624",
    "dent": "#b82eff",
    "sub": "#24bfff",
}

# 6 picture-house lyric dashes: (center_x, half_width)
DASHES = (
    (-0.84, 0.08),
    (-0.56, 0.08),
    (-0.20, 0.16),  # long note!
    (0.18, 0.08),
    (0.46, 0.08),
    (0.80, 0.14),   # long note!
)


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
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    ff_x = np.ascontiguousarray(px[front_floor])
    dash_masks = []
    for dx, dw in DASHES:
        m = np.clip((np.float32(dw) - np.abs(ff_x - np.float32(dx))) * np.float32(28.0), 0.0, 1.0).astype(np.float32)
        dash_masks.append(m)

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "dash_masks": dash_masks,
        "phase": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "bx": -0.84,
        "by": -0.92,
        "vx": 0.58,
        "vy": 0.74,
        "b2x": 0.80,
        "b2y": 0.50,
        "v2x": -0.52,
        "v2y": -0.66,
        # Up to 6 lingering impact dents: list of [x, y, age_beats]
        "dents": [],
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["dents"] = []
        st["bx"], st["by"] = -0.84, -0.92

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["drop_t"] = 0.0
        st["dents"] = [[0.0, 0.95, 0.0], [-0.95, 0.35, 0.0], [0.95, 0.35, 0.0]]
    st["drop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    wild = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - wild
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: PICTURE-HOUSE LYRIC DASHES & HOPPING TOMATO BALL ---------------------
    if calm > 0.03:
        # Hop from dash to dash (1 beat per dash)
        hop_pos = st["phase"] * 0.55
        d_idx = int(hop_pos) % len(DASHES)
        n_idx = (d_idx + 1) % len(DASHES)
        u = hop_pos - math.floor(hop_pos)
        x0, x1 = DASHES[d_idx][0], DASHES[n_idx][0]
        # High slow loop for long dashes (indices 2 and 5), quick low hop for short ones!
        arc_h = 1.45 if d_idx in (2, 5) else 0.65
        st["bx"] = x0 + (x1 - x0) * u
        st["by"] = -0.94 + arc_h * math.sin(u * math.pi)
        land_squash = max(0.0, 1.0 - min(u, 1.0 - u) * 5.0)

        # Draw all 6 white lyric dashes; squash the active one in bright tangerine!
        dash_g = (0.55 + 0.20 * drive) * vis * calm * narrow
        for k, dm in enumerate(st["dash_masks"]):
            if k == d_idx and land_squash > 0.1:
                paint(rgb, c["squash"], dm * np.float32((0.92 + 0.40 * land_squash) * vis * calm * narrow), st["front_floor"])
            else:
                paint(rgb, c["lyric"], dm * np.float32(dash_g), st["front_floor"])
        # Soft vintage picture-house top border so the front proscenium reads clearly
        paint(rgb, c["lyric"], 0.22 * vis * calm * narrow, st["front_roof"])

    # --- 2. THE DROP & STORM: RICOCHETING OFF POSTS, CORNERS & ROOF, LEAVING GLOWING DENTS ------
    if wild > 0.03:
        # Billiard ricochet physics on the front square [-0.96, 0.96]^2
        spd = 0.85 + 0.55 * drive + 0.35 * ear.thump
        st["bx"] += st["vx"] * beats * spd
        st["by"] += st["vy"] * beats * spd
        hit = False
        if st["bx"] > 0.96:
            st["bx"], st["vx"], hit = 0.96, -abs(st["vx"]), True
        elif st["bx"] < -0.96:
            st["bx"], st["vx"], hit = -0.96, abs(st["vx"]), True
        if st["by"] > 0.96:
            st["by"], st["vy"], hit = 0.96, -abs(st["vy"]), True
        elif st["by"] < -0.96:
            st["by"], st["vy"], hit = -0.96, abs(st["vy"]), True
        if hit:
            st["dents"] = st["dents"][-5:] + [[st["bx"], st["by"], 0.0]]

        # Second ball on 2nd+ drops or acts 1 & 3!
        if second or act in (1, 3):
            st["b2x"] += st["v2x"] * beats * spd * 1.1
            st["b2y"] += st["v2y"] * beats * spd * 1.1
            hit2 = False
            if st["b2x"] > 0.96:
                st["b2x"], st["v2x"], hit2 = 0.96, -abs(st["v2x"]), True
            elif st["b2x"] < -0.96:
                st["b2x"], st["v2x"], hit2 = -0.96, abs(st["v2x"]), True
            if st["b2y"] > 0.96:
                st["b2y"], st["v2y"], hit2 = 0.96, -abs(st["v2y"]), True
            elif st["b2y"] < -0.96:
                st["b2y"], st["v2y"], hit2 = -0.96, abs(st["v2y"]), True
            if hit2:
                st["dents"] = st["dents"][-5:] + [[st["b2x"], st["b2y"], 0.0]]

        # Draw all lingering bruised dents on posts, corners & roof!
        burst = math.exp(-st["drop_t"] / 1.4) if st["drop_t"] < 4.5 else 0.0
        dent_pow = (0.95 + 0.35 * ear.thump * drive + 0.50 * burst) * wild * alive
        for dent in st["dents"]:
            dent[2] += beats
            fade = math.exp(-dent[2] / 4.2)
            if fade > 0.04:
                dd = np.hypot(f_px - np.float32(dent[0]), f_py - np.float32(dent[1]))
                core = np.clip(1.0 - dd * np.float32(2.1), 0.0, 1.0)
                rim = np.clip(1.0 - np.abs(dd - np.float32(0.38)) * np.float32(6.5), 0.0, 1.0)
                paint(rgb, c["dent"], core * np.float32(dent_pow * fade), st["front_all"])
                paint(rgb, c["squash"], rim * np.float32(0.85 * dent_pow * fade), st["front_all"])
        st["dents"] = [d for d in st["dents"] if d[2] < 14.0]

        # Side-rail shockwave echoes of the bouncing dents!
        s_pos = (st["phase"] * 0.45) % 1.0
        s_echo = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(s_pos)) * np.float32(4.0), 0.0, 1.0)
        paint(rgb, c["dent"], s_echo * np.float32(0.75 * wild * alive), st["side_all"])

    # --- 3. FULL-POWER 1.42-LOUDNESS DUB PHIZIX DRUMS & SUB (whenever s.drive is high) ----------
    go = drive * alive * (0.18 + 0.94 * wild) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: rubbery tomato-orange bounce wave launching up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        bnc = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["ball"], bnc * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["squash"], bnc * np.float32(0.60 * go * k_env), st["front_posts"])

    # SNARE: ceiling/corner SLAM! Bright squash + white flash on front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["squash"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["lyric"], 0.72 * go * s_env, st["front_roof"])

    # BASS: Dub Phizix's massive 0.74 sub shaking the front floor in electric sub-blue & violet!
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["sub"], 0.85 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: THE FAT TOMATO BOUNCING BALL (stays on top via s.hero_light) --------------
    # Swells bigger and brighter on every bass bounce (h.level)!
    ball_r = np.float32(0.42 + 0.18 * h.level + 0.14 * wild)
    d1 = np.hypot(f_px - np.float32(st["bx"]), f_py - np.float32(st["by"]))
    b1 = np.clip((ball_r - d1) * np.float32(5.5), 0.0, 1.0)
    b_pow = (0.85 + 0.55 * h.level + 0.30 * wild) * s.hero_light * vis
    paint(rgb, c["ball"], b1 * np.float32(b_pow), st["front_all"])
    paint(rgb, c["squash"], np.clip((ball_r * np.float32(0.55) - d1) * np.float32(10.0), 0.0, 1.0) * np.float32(b_pow * 0.65), st["front_all"])

    if wild > 0.4 and (second or act in (1, 3)):
        d2 = np.hypot(f_px - np.float32(st["b2x"]), f_py - np.float32(st["b2y"]))
        b2 = np.clip((ball_r - d2) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["ball"], b2 * np.float32(b_pow * 0.92), st["front_all"])
