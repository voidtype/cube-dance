"""A house built across two countries: a dashed chalk-white frontier runs across the front roof and floor,
dividing warm lamplit apricot rooms on the left from cool slate-blue rooms on the right while a small
cream light paces back and forth across the line. With each piano phrase the frontier shuffles a hand's
width one way and back. On the drop the frontier lifts off like a thread: apricot and slate blue pour
freely through each other's rooms across the front and sides while the cream walker crosses at a run.
Kicks surge swapped apricot and slate waves up the posts, snares flash warm cream-lavender on the corners,
and later drops send twin cream runners racing across the vanished border."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Borderline", "artist": "Etherwood", "bpm": 175.0, "seconds": 295}
SWATCHES = {
    "frontier": "#f7f3eb",
    "apricot": "#ff9138",
    "slate": "#388bff",
    "cream": "#fff7d9",
    "mix": "#d48cff",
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
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Left & right halves of the front posts for clean architectural division
    fp_left = (px[front_posts] < 0).astype(np.float32)
    fp_right = (px[front_posts] >= 0).astype(np.float32)

    # Dashed frontier texture along front roof & front floor
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])

    return {
        "hero": Hero("lead", 280, 1050),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_px": np.ascontiguousarray(px[side_all]),
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "fp_left": fp_left,
        "fp_right": fp_right,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x": ff_x,
        "front_roof": front_roof,
        "fr_x": fr_x,
        "phase": 0.0,
        "lift_t": 9.0,
        "border_x": 0.0,
        "border_goal": 0.0,
        "walk_x": 0.0,
        "walk_dir": 1.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "piano_t": 9.0,
        "piano_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["border_x"] = st["border_goal"] = 0.0
        st["lift_t"] = st["kick_t"] = st["snare_t"] = st["piano_t"] = 9.0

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
    merged = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - merged
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # Piano shuffles the frontier line a hand's width left and right
    if h.note and calm > 0.3:
        st["border_goal"] = -0.24 if st["border_goal"] >= 0 else 0.24
    st["border_x"] += (st["border_goal"] - st["border_x"]) * (1.0 - math.exp(-beats / 1.4))

    # --- 1. QUIET / BUILD: DIVIDED HOUSE (APRICOT LEFT, SLATE RIGHT) + DASHED FRONTIER ----------
    if calm > 0.03:
        bx = np.float32(st["border_x"])
        c_g = (0.50 + 0.18 * drive) * vis * calm * narrow
        # Left rooms: warm lamplit apricot; right rooms: cool slate blue
        is_l = (f_px < bx - 0.08).astype(np.float32)
        is_r = (f_px > bx + 0.08).astype(np.float32)
        paint(rgb, c["apricot"], is_l * np.float32(c_g), st["front_all"])
        paint(rgb, c["slate"], is_r * np.float32(c_g), st["front_all"])

        # Dashed chalk-white frontier line at x = border_x on floor & roof!
        f_fl = np.clip(1.0 - np.abs(st["ff_x"] - bx) * np.float32(10.0), 0.0, 1.0)
        f_rf = np.clip(1.0 - np.abs(st["fr_x"] - bx) * np.float32(10.0), 0.0, 1.0)
        paint(rgb, c["frontier"], f_fl * np.float32(0.95 * vis * calm * narrow), st["front_floor"])
        paint(rgb, c["frontier"], f_rf * np.float32(0.95 * vis * calm * narrow), st["front_roof"])

    # --- 2. THE DROP & STORM: FRONTIER LIFTED OFF — APRICOT & SLATE POUR THROUGH EACH OTHER! ----
    if merged > 0.03:
        # Thread lifting off upward right on the drop (lift_t < 1.8 beats)!
        if st["lift_t"] < 1.8:
            ly = -0.95 + 1.95 * (st["lift_t"] / 1.8)
            thread = np.clip(1.0 - np.abs(f_py - np.float32(ly)) * np.float32(7.0), 0.0, 1.0)
            paint(rgb, c["frontier"], thread * np.float32(1.25 * (1.0 - st["lift_t"] / 1.8) * alive), st["front_all"])

        burst = math.exp(-st["lift_t"] / 1.5) if st["lift_t"] < 4.5 else 0.0
        m_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * merged * alive

        # Warm apricot & cool slate blue pouring through each other's rooms across the front face!
        flow = math.sin(st["phase"] * 0.42 + act * 1.1) * 0.95
        apr_w = np.clip(1.0 - np.abs(f_px - np.float32(flow)) * np.float32(1.45), 0.0, 1.0)
        sla_w = np.clip(1.0 - np.abs(f_px + np.float32(flow)) * np.float32(1.45), 0.0, 1.0)
        paint(rgb, c["apricot"], apr_w * np.float32(1.05 * m_pow), st["front_all"])
        paint(rgb, c["slate"], sla_w * np.float32(1.05 * m_pow), st["front_all"])
        # Luminous twilight-lavender overlap right where the two colours pour through each other!
        paint(rgb, c["mix"], (apr_w * sla_w) * np.float32(1.10 * m_pow), st["front_all"])

        # Pouring rivers continuing through the side rooms!
        s_wave = (st["phase"] * 0.40) % 1.0
        s_m = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(s_wave)) * np.float32(3.4), 0.0, 1.0)
        paint(rgb, c["apricot"], s_m * (st["s_px"] > 0).astype(np.float32) * np.float32(0.85 * merged * alive), st["side_all"])
        paint(rgb, c["slate"], s_m * (st["s_px"] < 0).astype(np.float32) * np.float32(0.85 * merged * alive), st["side_all"])

    # --- 3. FULL-POWER 1.45-LOUDNESS LIQUID DNB DRUMS & BASS (whenever s.drive is high) ---------
    go = drive * alive * (0.18 + 0.94 * merged) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: swapped apricot (right post) and slate (left post) liquid surges!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        if merged > 0.4:
            paint(rgb, c["apricot"], surge * st["fp_right"] * np.float32(1.15 * go * k_env), st["front_posts"])
            paint(rgb, c["slate"], surge * st["fp_left"] * np.float32(1.15 * go * k_env), st["front_posts"])
        else:
            paint(rgb, c["apricot"], surge * st["fp_left"] * np.float32(0.85 * go * k_env), st["front_posts"])
            paint(rgb, c["slate"], surge * st["fp_right"] * np.float32(0.85 * go * k_env), st["front_posts"])

    # SNARE: warm cream-lavender shimmer across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["cream"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["mix"], 0.70 * go * s_env, st["front_roof"])

    # BASS: smooth liquid foundation along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["mix"] if merged > 0.4 else c["frontier"], 0.55 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: THE CREAM WALKER PACING -> CROSSING AT A RUN (stays on top via hero_light) -
    spd = 0.28 if calm > 0.5 else (1.15 + 0.45 * drive)
    st["walk_x"] += beats * spd * st["walk_dir"]
    bound = 0.42 if calm > 0.5 else 0.96
    if st["walk_x"] > bound:
        st["walk_x"], st["walk_dir"] = bound, -1.0
    elif st["walk_x"] < -bound:
        st["walk_x"], st["walk_dir"] = -bound, 1.0

    w_pow = (0.78 + 0.55 * h.level + 0.35 * merged) * s.hero_light * vis
    w_m = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(st["walk_x"])) * np.float32(6.5), 0.0, 1.0)
    paint(rgb, c["cream"], w_m * np.float32(w_pow), st["front_floor"])
    # On 2nd drop or strong piano notes, a twin cream runner races along the front roof!
    if merged > 0.4 and (second or h.level > 0.35):
        w2 = np.clip(1.0 - np.abs(st["fr_x"] + np.float32(st["walk_x"])) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["cream"], w2 * np.float32(w_pow * 0.95), st["front_roof"])
