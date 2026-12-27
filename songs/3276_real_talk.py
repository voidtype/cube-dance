"""The view down a singer's throat: two pearly bands lie side by side across the roof of a dark
wine-red shaft, open in a narrow V while breath goes by as faint grey motes. For each word they
slam together and shiver, their edges rippling fast for high, slack and wide for low. At the drop
they clap shut and hold, pressure swells coral underneath, and the growl blows them apart in fat
rolling flaps, nothing between you and what's said."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Real Talk",
    "artist": "Joe Ford, Asa",
    "bpm": 125.0,
    "seconds": 387,
}
SWATCHES = {
    "wine": "#8a162c",
    "pearl": "#f4f0fa",
    "mote": "#8892a0",
    "coral": "#ff4038",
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

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_mote = (at.grain[front_posts] > 0.54).astype(np.float32)
    fr_ax = np.ascontiguousarray(np.abs(px[front_roof]))
    ff_ax = np.ascontiguousarray(np.abs(px[front_floor]))

    return {
        "hero": Hero("lead", 333, 1065),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "fp_y": fp_y,
        "fp_mote": fp_mote,
        "fr_ax": fr_ax,
        "ff_ax": ff_ax,
        "phase": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    growl = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - growl
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fp_y = st["fp_y"]
    fr_ax = st["fr_ax"]

    # Dark velvet wine-red throat shaft ALWAYS frames the posts & floor!
    paint(rgb, c["wine"], (0.42 + 0.24 * bass + 0.20 * growl) * vis * narrow, st["front_posts"])
    paint(rgb, c["wine"], (0.38 + 0.22 * bass) * vis * narrow, st["front_floor"])

    # --- 1. QUIET / VERSES: PEARLY VOCAL FOLDS IN A V + GREY BREATH MOTES + WORD SHIVER --------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Faint grey breath motes drifting smoothly upward through the dark wine-red shaft
        breath = np.clip(np.sin((fp_y - np.float32(st["phase"] * 0.25)) * np.float32(18.0)) * np.float32(0.7) + np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["mote"], breath * st["fp_mote"] * np.float32(0.65 * sc), st["front_posts"])

        # Two pearly bands across the roof: open in a narrow V while breathing, slam together & shiver on each word!
        word = float(np.clip((h.level - 0.16) * 2.2, 0.0, 1.0))
        v_gap = 0.0 if pre_drop else (0.36 * (1.0 - word))
        folds = np.clip((fr_ax - np.float32(v_gap)) / np.float32(0.14), 0.0, 1.0)
        shiver = np.float32(0.72) + np.float32(0.28 * word) * np.sin(fr_ax * np.float32(22.0) - np.float32(st["phase"] * 7.5))
        paint(rgb, c["pearl"], folds * shiver * np.float32(1.15 * sc), st["front_roof"])

        # In pre-drop, coral pressure starts swelling up underneath the clapped-shut vocal folds!
        if pre_drop:
            paint(rgb, c["coral"], (1.0 - narrow) * 0.85 * vis * calm, st["front_floor"])

    # --- 2. THE DROP: CORAL PRESSURE SWELLS UNDERNEATH & GROWL BLOWS FOLDS APART IN FAT FLAPS! -
    if growl > 0.03:
        # Subglottic coral pressure surging up from the floor & side floor through the wine shaft!
        swell_y = np.clip((np.float32(0.55 + 0.35 * bass) - fp_y) / np.float32(0.40), 0.0, 1.0)
        g_pow = (0.90 + 0.35 * drive + 0.35 * bass) * growl * vis
        paint(rgb, c["coral"], swell_y * np.float32(1.12 * g_pow), st["front_posts"])
        paint(rgb, c["coral"], (0.72 + 0.38 * bass) * growl * vis, st["front_floor"])
        paint(rgb, c["coral"], (0.45 + 0.30 * bass) * growl * vis, st["side_floor"])

        # Fat rolling pearly vocal-fold flaps blown wide apart on every growl wave!
        roll_r = np.float32(0.45) + np.float32(0.55) * np.sin(fr_ax * np.float32(8.5) - np.float32(st["phase"] * 3.8))
        open_throat = np.clip((fr_ax - np.float32(0.22 + 0.25 * bass)) / np.float32(0.18), 0.0, 1.0)
        paint(rgb, c["pearl"], open_throat * roll_r * np.float32(1.22 * growl * vis), st["front_roof"])
        # Rolling mucosal wave spilling down the upper posts
        upper_flap = np.clip((fp_y - np.float32(0.55)) / np.float32(0.35), 0.0, 1.0) * (
            np.float32(0.50) + np.float32(0.50) * np.sin(fp_y * np.float32(12.0) - np.float32(st["phase"] * 4.2))
        )
        paint(rgb, c["pearl"], upper_flap * np.float32(0.95 * growl * vis), st["front_posts"])

    # --- 3. 125 BPM JOE FORD & ASA BASS-HOUSE DRUMS --------------------------------------------
    go = drive * alive * (0.18 + 0.76 * growl) * narrow
    if st["kick_t"] < 1.05 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.40)
        paint(rgb, c["coral"] if growl > 0.35 else c["wine"], 0.65 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.85 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.32)
        paint(rgb, c["pearl"], 0.76 * go * s_env, st["front_corners"])
        paint(rgb, c["coral"], 0.48 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (growling bass & vocal): rides on top via s.hero_light -------------------
    if h.level > 0.22 and (growl > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * growl)
        paint(rgb, c["pearl"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["coral"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
