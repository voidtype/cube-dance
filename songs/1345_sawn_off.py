"""Two gunmetal barrels, side by side, run the full depth of the roof. A bright hacksaw line rasps
across them, orange filings dropping on the hats, until the ends clang to the floor. The drop fires
what's left: both stubs at once, two wide ragged cones of brass shot, then the recoil shoves them
back."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Sawn Off",
    "artist": "Calyx & TeeBee/TeeBee",
    "bpm": 172.0,
    "seconds": 226,
}
SWATCHES = {
    "barrel": "#6c7e94",
    "saw": "#eef8ff",
    "filing": "#ff6e14",
    "shot": "#ffd432",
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
    # Two parallel gunmetal barrels running the FULL DEPTH of the roof (left & right roof edges)!
    roof_barrels = np.flatnonzero(roof & (np.abs(px) > 0.78))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_grain = (at.grain[front_posts] > 0.36).astype(np.float32)
    fr_x = np.ascontiguousarray(px[front_roof])
    rb_z = np.ascontiguousarray(((0.62 - pz[roof_barrels]) / 1.62).astype(np.float32))  # 0 at front muzzle, 1 at back breech!
    ff_grain = (at.grain[front_floor] > 0.32).astype(np.float32)

    return {
        "hero": Hero("lead", 312, 645),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "roof_barrels": roof_barrels,
        "fp_y": fp_y,
        "fp_grain": fp_grain,
        "fr_x": fr_x,
        "rb_z": rb_z,
        "ff_grain": ff_grain,
        "phase": 0.0,
        "blast_t": 9.0,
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
        st["blast_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    blast = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - blast
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["blast_t"] = 0.0
    st["blast_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: TWO GUNMETAL BARRELS + RASPING HACKSAW + FALLING ORANGE FILINGS ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Two gunmetal barrels running the full depth of the roof!
        paint(rgb, c["barrel"], (0.58 + 0.18 * drive) * sc, st["roof_barrels"])
        paint(rgb, c["barrel"], (0.48 + 0.16 * drive) * sc, st["front_roof"])

        # Bright hacksaw line rasping briskly back & forth across the front roof!
        saw_x = math.sin(st["phase"] * 1.57) * 0.80
        saw_m = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(saw_x)) / np.float32(0.24), 0.0, 1.0)
        paint(rgb, c["saw"], saw_m * np.float32(1.25 * sc), st["front_roof"])

        # Hot orange metal filings showering straight down the front posts onto the floor!
        filings = np.clip(np.sin((st["fp_y"] + np.float32(st["phase"] * 0.48)) * np.float32(22.0)) * np.float32(0.75) + np.float32(0.32), 0.0, 1.0)
        paint(rgb, c["filing"], filings * st["fp_grain"] * np.float32((0.88 + 0.30 * drive) * sc), st["front_posts"])
        paint(rgb, c["filing"], (0.28 + 0.16 * bass) * sc, st["front_floor"])

    # --- 2. THE DROP: BOTH STUBS FIRE RAGGED CONES OF BRASS SHOT -> RECOIL SHOVES BARRELS BACK! -
    if blast > 0.03:
        # 4-beat double-barrel blast & recoil cycle:
        # 0.0..1.5: both stubs fire wide ragged cones of brass buckshot down posts & across floor!
        # 1.5..4.0: recoil shoves both gunmetal barrels straight backward along the roof depth!
        u4 = (st["blast_t"] % 4.0) / 4.0
        fire_env = math.exp(-u4 / 0.32)
        recoil_z = float(np.clip((u4 - 0.15) / 0.65, 0.0, 1.0))

        b_pow = (0.95 + 0.35 * drive + 0.30 * bass) * blast * vis
        # Wide ragged cones of blazing brass shot spraying straight down BOTH front posts & across floor!
        cone_y = np.clip(1.0 - st["fp_y"] * np.float32(0.55), 0.35, 1.0)
        paint(rgb, c["shot"], cone_y * st["fp_grain"] * np.float32((0.85 + 0.65 * fire_env) * b_pow), st["front_posts"])
        paint(rgb, c["filing"], (np.float32(1.0) - st["fp_grain"]) * np.float32((0.55 + 0.45 * fire_env) * blast * vis), st["front_posts"])
        paint(rgb, c["shot"], st["ff_grain"] * np.float32((0.82 + 0.55 * fire_env + 0.30 * bass) * blast * vis), st["front_floor"])
        paint(rgb, c["saw"], (0.65 + 0.55 * fire_env) * blast * vis, st["front_roof"])

        # Recoil shoving both sawn-off gunmetal barrels straight backward along roof_barrels!
        rec_wave = np.clip(1.0 - np.abs(st["rb_z"] - np.float32(recoil_z)) / np.float32(0.45), 0.0, 1.0)
        paint(rgb, c["barrel"], (np.float32(0.35) + np.float32(0.85) * rec_wave) * np.float32(blast * vis), st["roof_barrels"])
        paint(rgb, c["filing"], rec_wave * np.float32(0.65 * blast * vis), st["roof_barrels"])

    # --- 3. 172 BPM CALYX & TEEBEE NEURO-ROLLER DRUMS ------------------------------------------
    go = drive * alive * (0.18 + 0.78 * blast) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["shot"] if blast > 0.35 else c["filing"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["saw"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["shot"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Calyx & TeeBee tearing bass): rides on top via s.hero_light -------------
    if h.level > 0.22 and (blast > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * blast)
        paint(rgb, c["shot"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["saw"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
