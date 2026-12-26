"""Swinging the propeller of an old biplane by hand: a long varnished walnut blade across the front face is
heaved down a quarter turn, coughs a puff of brown smoke, kicks back, and tries again with hopeful blue
magneto sparks. On the drop the engine catches: the walnut blade blurs into a luminous see-through honey
propeller disc spinning around the front frame while crisp white airfield ground lines rush backwards
along the floor rails. Kicks throb warm honey power up the front posts, snares crack electric-blue
ignition sparks on the corners, bass roars along the runway, and later drops take off with rushing cloud
lines along the upper side rails too."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Make It Go", "artist": "Bachelors of Science, Aphonic", "bpm": 175.0, "seconds": 356}
SWATCHES = {
    "walnut": "#bf6222",
    "smoke": "#755540",
    "spark": "#38c8ff",
    "honey": "#ffd247",
    "runway": "#eef7e6",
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
    side_roof = np.flatnonzero((~front) & (~back) & roof)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    f_ang = np.arctan2(f_py, f_px).astype(np.float32)
    # Precomputed trig for 2-blade blurred honey disc spinning around the front perimeter
    disc_cos = np.cos(f_ang * 2.0).astype(np.float32)
    disc_sin = np.sin(f_ang * 2.0).astype(np.float32)

    return {
        "hero": Hero("voice", 300, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": np.ascontiguousarray(at.grain[front_all]),
        "disc_cos": disc_cos,
        "disc_sin": disc_sin,
        "side_floor": side_floor,
        "sf_z01": ((pz[side_floor] + 1.0) * 0.5).astype(np.float32),
        "side_roof": side_roof,
        "sr_z01": ((pz[side_roof] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "catch_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_ang": 0.4,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["catch_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["catch_t"] = 0.0
    st["catch_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    flying = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - flying
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: HAND-PROPPING WALNUT BLADE, BROWN SMOKE COUGH & BLUE SPARK -----------
    if calm > 0.03:
        # Every 4 beats: heave down a quarter turn, pause/cough smoke, kick back slightly!
        cyc = (st["phase"] * 0.25) % 1.0
        if cyc < 0.35:
            heave = (cyc / 0.35) * 1.45
        elif cyc < 0.65:
            heave = 1.45 - 0.35 * ((cyc - 0.35) / 0.30)  # kick back!
        else:
            heave = 1.10
        ang = 0.4 + heave + int(st["phase"] * 0.25) * 1.57
        cs, sn = np.float32(math.cos(ang)), np.float32(math.sin(ang))
        blade_d = np.abs(f_px * cs + f_py * sn)
        blade = np.clip(1.0 - blade_d * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["walnut"], blade * np.float32((0.82 + 0.22 * drive) * vis * calm * narrow), st["front_all"])

        # Brown exhaust smoke cough right after the heave (cyc 0.30..0.75)
        if 0.28 < cyc < 0.78:
            puff = math.sin((cyc - 0.28) / 0.50 * math.pi)
            smoke_m = (st["f_grain"] > 0.48).astype(np.float32) * np.clip(1.0 - (f_py + 0.3) * 0.8, 0.0, 1.0)
            paint(rgb, c["smoke"], smoke_m * np.float32(0.65 * puff * vis * calm * narrow), st["front_all"])

        # Hopeful electric-blue magneto spark flashing on the front corners as build progresses
        if (0.30 < cyc < 0.45) or pre_drop:
            paint(rgb, c["spark"], 0.78 * vis * calm * narrow, st["front_corners"])

    # --- 2. THE DROP & FLIGHT: SEE-THROUGH HONEY PROP-DISC & RUSHING BACKWARDS GROUND LINES -----
    if flying > 0.03:
        burst = math.exp(-st["catch_t"] / 1.4) if st["catch_t"] < 4.5 else 0.0
        f_pow = (0.88 + 0.40 * ear.thump * drive + 0.55 * burst) * flying * alive

        # Spinning see-through honey propeller disc blurring around the front face!
        spin = st["phase"] * 3.8
        blur = np.float32(0.55) + np.float32(0.45) * (st["disc_cos"] * np.float32(math.cos(spin)) + st["disc_sin"] * np.float32(math.sin(spin)))
        paint(rgb, c["honey"], blur * np.float32(0.88 * f_pow), st["front_all"])
        paint(rgb, c["walnut"], np.clip((blur - 0.55) * 2.2, 0.0, 1.0) * np.float32(0.55 * f_pow), st["front_all"])

        # Ground lines on the floor rushing rapidly BACKWARDS (z: 1.0 -> 0.0)!
        rush = (st["phase"] * 1.15) % 1.0
        dashes = np.clip(np.sin((st["sf_z01"] + np.float32(rush)) * np.float32(18.85)) - np.float32(0.10), 0.0, 1.0) * np.float32(1.15)
        paint(rgb, c["runway"], dashes * np.float32(0.95 * f_pow), st["side_floor"])

        # Second+ drop or acts 1 & 3: airborne! Rushing cloud lines along the upper side rails too!
        if second or act in (1, 3):
            clouds = np.clip(np.sin((st["sr_z01"] + np.float32(rush * 1.3)) * np.float32(15.7)) - np.float32(0.25), 0.0, 1.0) * np.float32(1.35)
            paint(rgb, c["runway"], clouds * np.float32(0.75 * flying * alive), st["side_roof"])

    # --- 3. FULL-POWER 175 BPM DRUMS & BASS (whenever s.drive is high) --------------------------
    go = drive * alive * (0.18 + 0.94 * flying) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: warm honey-gold engine throb surging up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        throb = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["honey"] if flying > 0.4 else c["walnut"], throb * np.float32(1.12 * go * k_env), st["front_posts"])

    # SNARE: electric-blue magneto ignition spark snapping across the front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["spark"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["runway"], 0.68 * go * s_env, st["front_roof"])

    # BASS: roaring runway foundation along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["walnut"], 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: SOULFUL VOCAL / LEAD GLINT (stays on top via s.hero_light) ----------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_ang"] = (h.pitch - 0.5) * 2.2
    st["vox_t"] += beats

    if st["vox_t"] < 1.6 and (h.held > 0.05 or h.level > 0.16):
        v_env = math.exp(-st["vox_t"] / 0.50) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        ang = st["vox_ang"]
        d = np.abs(f_px * np.float32(math.cos(ang)) + f_py * np.float32(math.sin(ang)))
        glint = np.clip(1.0 - d * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["runway"] if flying > 0.4 else c["spark"], glint * np.float32(v_env * 0.90), st["front_all"])
