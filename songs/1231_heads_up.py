"""A space station going over the back garden: a scatter of small rosy dots mills about on the front floor
minding their feet until one steady, unblinking white point rises and glides smoothly across the roof.
One by one the rosy dots stop and tip upwards. On the drop every upturned dot leaves the ground, shooting
straight up the posts in starlight-cyan trails to hang clustered under the roof, staring up in pink-white
wonder as the white station orbits overhead. Kicks launch rosy levitation streams up the front posts,
snares flash orbital solar-panel glints on the upper corners, and later drops fill the whole upper frame
with levitating stargazers."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5388184_Heads_Up_Original_Mix", "artist": "", "bpm": 174.0, "seconds": 310}
SWATCHES = {
    "rosy": "#ff668c",
    "garden": "#1c543e",
    "iss": "#f7fcff",
    "trail": "#4ee0ff",
    "stare": "#ffdbf0",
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
    front = pz > 0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    roof_all = np.flatnonzero(roof)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # 8 small rosy stargazer dots milling around on the floor
    dot_x = rng.uniform(-0.88, 0.88, 8).astype(np.float32)
    dot_v = rng.uniform(0.14, 0.30, 8).astype(np.float32) * rng.choice([-1.0, 1.0], 8).astype(np.float32)

    rf_ang = (np.arctan2(pz[roof_all], px[roof_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)
    rf_front = np.where(pz[roof_all] > 0.55, 1.25, 0.55).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 900),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "roof_all": roof_all,
        "rf_ang": rf_ang,
        "rf_front": rf_front,
        "posts": posts,
        "p_y01": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": np.where(pz[posts] > 0.55, 1.20, 0.50).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x": np.ascontiguousarray(px[front_floor]),
        "front_roof": front_roof,
        "fr_x": np.ascontiguousarray(px[front_roof]),
        "dot_x": dot_x,
        "dot_v": dot_v,
        "phase": 0.0,
        "lift_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "lead_t": 9.0,
        "lead_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["lift_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["lift_t"] = 0.0
    st["lift_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    floating = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - floating
    vis = max(alive, 0.20)

    # --- 1. THE STEADY UNBLINKING WHITE ISS SPACE STATION GLIDING OVERHEAD ----------------------
    iss_orb = (st["phase"] * (0.14 if floating > 0.4 else 0.06)) % 1.0
    d_iss = np.abs(((st["rf_ang"] - np.float32(iss_orb) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    iss_pt = np.clip(1.0 - d_iss * np.float32(20.0), 0.0, 1.0)
    paint(rgb, c["iss"], iss_pt * st["rf_front"] * np.float32((0.95 + 0.45 * floating) * vis), st["roof_all"])

    # --- 2. QUIET / BUILD: ROSY DOTS MILLING ON THE BACK-GARDEN FLOOR, TIPPING UPWARDS ----------
    if calm > 0.03:
        # Midnight garden floor
        paint(rgb, c["garden"], 0.32 * vis * calm * narrow, st["front_floor"])

        # Dots slow down & stop one by one as they notice the ISS overhead!
        still_frac = 1.0 if pre_drop else min(0.9, (s.opened % 32) / 32.0)
        move_s = (1.0 - still_frac) * 0.45
        if move_s > 0.02:
            st["dot_x"] = ((st["dot_x"] + st["dot_v"] * np.float32(beats * move_s) + 0.95) % 1.90) - 0.95

        ff_x = st["ff_x"]
        dots = np.zeros(ff_x.size, np.float32)
        for k in range(8):
            dots = np.maximum(dots, np.clip(1.0 - np.abs(ff_x - st["dot_x"][k]) * np.float32(7.5), 0.0, 1.0))
        paint(rgb, c["rosy"], dots * np.float32((0.88 + 0.25 * drive) * vis * calm * narrow), st["front_floor"])

        # Subtle upward gaze glints creeping up the front posts as they tip upwards!
        gaze_h = 0.28 + 0.40 * still_frac
        gaze = np.clip((np.float32(gaze_h) - st["fp_y01"]) * np.float32(4.5), 0.0, 1.0)
        paint(rgb, c["stare"], gaze * np.float32(0.45 * vis * calm * narrow), st["front_posts"])

    # --- 3. THE DROP & STORM: EVERY DOT SHOOTS UP & HANGS UNDER THE ROOF, STARING! --------------
    if floating > 0.03:
        burst = math.exp(-st["lift_t"] / 1.4) if st["lift_t"] < 4.5 else 0.0
        f_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * floating * alive

        # Right on the drop (lift_t < 1.5): everyone shoots straight up all 4 posts!
        if st["lift_t"] < 1.6:
            shoot_y = min(1.0, st["lift_t"] / 1.1)
            streak = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(shoot_y)) * np.float32(3.6), 0.0, 1.0)
            paint(rgb, c["rosy"], streak * st["p_front"] * np.float32(1.25 * alive), st["posts"])
            paint(rgb, c["trail"], streak * st["p_front"] * np.float32(0.95 * alive), st["posts"])

        # Hanging clustered right under the roof (upper half of all 4 posts + entire roof!), staring!
        hang = np.clip((st["p_y01"] - np.float32(0.42 - 0.12 * ear.thump)) * np.float32(3.0), 0.0, 1.0)
        bob = 0.78 + 0.22 * math.sin(st["phase"] * 1.6)
        paint(rgb, c["rosy"], hang * st["p_front"] * np.float32(0.95 * bob * f_pow), st["posts"])
        paint(rgb, c["stare"], np.clip((st["p_y01"] - np.float32(0.76)) * np.float32(4.5), 0.0, 1.0) * st["p_front"] * np.float32(0.85 * f_pow), st["posts"])

        # Dotted rosy stargazer crowd hanging all along the front roof (and whole roof on 2nd+ drops!)
        crowd_rf = np.clip(np.sin(st["rf_ang"] * np.float32(38.0) - np.float32(st["phase"] * 0.6)) + np.float32(0.25), 0.0, 1.0)
        paint(rgb, c["rosy"], crowd_rf * st["rf_front"] * np.float32((0.95 if second else 0.78) * f_pow), st["roof_all"])

    # --- 4. FULL-POWER 1.52-LOUDNESS DNB DRUMS & BASS (whenever s.drive is high) ----------------
    go = drive * alive * (0.18 + 0.94 * floating) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: rosy & starlight-cyan levitation stream rocketing straight up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        lift = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["rosy"], lift * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["trail"], lift * np.float32(0.75 * go * k_env), st["front_posts"])

    # SNARE: orbital solar-panel white flash across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["iss"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["trail"], 0.72 * go * s_env, st["front_roof"])

    # BASS: deep orbital cyan & midnight garden pulse along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["trail"] if floating > 0.4 else c["garden"], 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 5. THE HERO: ORBITAL SYNTH LEAD (stays on top via s.hero_light) ------------------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        glint = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(st["lead_x"])) * np.float32(4.8), 0.0, 1.0)
        paint(rgb, c["iss"], glint * np.float32(l_env * 0.98), st["front_roof"])
        paint(rgb, c["stare"], glint * np.float32(l_env * 0.65), st["front_roof"])
