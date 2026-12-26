"""Driving the children home before dawn: pairs of pearl-white cat's-eyes wake far off along the side floor
edges, glide forward toward the crowd with a warm ivory piano note sitting on each pair, and pass behind
in the dark. On the drop the car crests a hill and the whole valley's reflectors answer at once, curving
across the front posts, roof and sides in luminous soft cherry and warm amber while pearl cat's-eyes
continue gliding through. Kicks sweep cherry-pearl waves up the front posts, snares flash bright pearl
reflectors on the corners, and every iconic piano note sparks a crisp ivory pair across the front."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Children", "artist": "Dimension", "bpm": 174.0, "seconds": 296}
SWATCHES = {
    "pearl": "#f2f6ff",
    "piano": "#ffebad",
    "cherry": "#ff2454",
    "amber": "#ff8826",
    "dawn": "#2b458a",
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
    side_floor = np.flatnonzero((~front) & (~back) & floor)
    side_all = np.flatnonzero((~front) & (~back))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    # Discrete dotted valley reflectors along the front posts & side rails!
    fp_y01 = ((py[front_posts] + 1.0) * 0.5).astype(np.float32)
    fp_studs = (np.sin(fp_y01 * np.float32(34.0)) > 0.15).astype(np.float32)

    return {
        "hero": Hero("lead", 280, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "side_floor": side_floor,
        "sf_z01": ((pz[side_floor] + 1.0) * 0.5).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "fp_studs": fp_studs,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x": np.ascontiguousarray(px[front_floor]),
        "front_roof": front_roof,
        "phase": 0.0,
        "crest_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "note_t": 9.0,
        "note_y": 0.1,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["crest_t"] = st["kick_t"] = st["snare_t"] = st["note_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["crest_t"] = 0.0
    st["crest_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    valley = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - valley
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. APPROACHING PEARL-WHITE CAT'S-EYES (ALWAYS GLIDING FORWARD z: 0 -> 1) ---------------
    # Three evenly spaced pairs gliding steadily forward along the side floor rails!
    z_scroll = (st["phase"] * (0.42 if valley > 0.4 else 0.24)) % 1.0
    sf_z = st["sf_z01"]
    eyes = np.zeros(sf_z.size, np.float32)
    for k in range(3):
        pos = (z_scroll + k / 3.0) % 1.0
        # Brighter as they draw nearer (pos -> 1.0)!
        d = np.abs(sf_z - np.float32(pos))
        eyes = np.maximum(eyes, np.clip(1.0 - d * np.float32(14.0), 0.0, 1.0) * np.float32(0.45 + 0.65 * pos))
    paint(rgb, c["pearl"], eyes * np.float32((0.92 + 0.35 * valley) * vis * narrow), st["side_floor"])

    # Front bottom pair of cat's-eyes approaching right into the crowd
    if calm > 0.03:
        pair_x = 0.32 + 0.56 * z_scroll
        f_pair = np.clip(1.0 - np.abs(np.abs(st["ff_x"]) - np.float32(pair_x)) * np.float32(9.0), 0.0, 1.0)
        paint(rgb, c["pearl"], f_pair * np.float32((0.88 + 0.25 * drive) * vis * calm * narrow), st["front_floor"])
        # Faintest pre-dawn indigo sky on front roof
        paint(rgb, c["dawn"], 0.28 * vis * calm * narrow, st["front_roof"])
        # Soft piano reflection on the front posts so calm stays safely >18% lit
        paint(rgb, c["dawn"], st["fp_studs"] * np.float32(0.32 * vis * calm * narrow), st["front_posts"])

    # --- 2. THE DROP & STORM: CRESTING THE HILL — WHOLE VALLEY ANSWERS IN SOFT CHERRY! ----------
    if valley > 0.03:
        burst = math.exp(-st["crest_t"] / 1.5) if st["crest_t"] < 4.5 else 0.0
        v_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * valley * alive

        # Curving valley of soft cherry-red reflectors answering across the front posts & face!
        curve = math.sin(st["phase"] * 0.38 + act) * 0.55
        v_wave = np.clip(1.0 - np.abs(st["fp_y01"] - np.float32(0.50 + 0.35 * curve)) * np.float32(1.8), 0.0, 1.0)
        paint(rgb, c["cherry"], (np.float32(0.35) + st["fp_studs"] * np.float32(0.85)) * v_wave * np.float32(1.05 * v_pow), st["front_posts"])

        # Sweeping cherry & warm amber motorway reflectors curving along the side rails!
        s_studs = np.clip(np.sin((st["s_z01"] - np.float32(z_scroll)) * np.float32(25.13)) - np.float32(0.15), 0.0, 1.0) * np.float32(1.2)
        paint(rgb, c["cherry"], s_studs * np.float32(0.90 * valley * alive), st["side_all"])
        paint(rgb, c["amber"], np.clip((s_studs - 0.55) * 2.2, 0.0, 1.0) * np.float32(0.75 * valley * alive), st["side_all"])

        # Distant cherry horizon curving across the front roof!
        paint(rgb, c["cherry"], 0.65 * v_pow, st["front_roof"])
        if second:
            paint(rgb, c["amber"], 0.48 * v_pow * (0.5 + 0.5 * ear.thump), st["front_roof"])

    # --- 3. FULL-POWER 174 BPM DIMENSION DRUMS & BASS (whenever s.drive is high) ----------------
    go = drive * alive * (0.18 + 0.94 * valley) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: sweeping cherry-red & pearl-white headlight surge up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        sweep = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["cherry"] if valley > 0.4 else c["pearl"], sweep * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["amber"], sweep * np.float32(0.50 * go * k_env), st["front_posts"])

    # SNARE: crisp pearl & ivory reflector flash across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["pearl"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["piano"], 0.68 * go * s_env, st["front_roof"])

    # BASS: soft cherry valley glow along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["cherry"] if valley > 0.4 else c["dawn"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: ICONIC ROBERT MILES PIANO MELODY (stays on top via s.hero_light) ----------
    if h.note:
        st["note_t"] = 0.0
        st["note_y"] = (h.pitch - 0.5) * 1.45
    st["note_t"] += beats

    if st["note_t"] < 1.6 and (h.held > 0.05 or h.level > 0.16):
        n_env = math.exp(-st["note_t"] / 0.52) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        pair = np.clip(1.0 - np.abs(f_py - np.float32(st["note_y"])) * np.float32(5.6), 0.0, 1.0)
        paint(rgb, c["piano"], pair * np.float32(n_env * 0.95), st["front_all"])
        paint(rgb, c["pearl"], np.clip((pair - 0.45) * 1.9, 0.0, 1.0) * np.float32(n_env * 0.80), st["front_all"])
