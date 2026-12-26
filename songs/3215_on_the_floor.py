"""Under a glass dance floor, looking up: the roof is the dance floor and all you see of the party are the
soles. Pairs of hot-tangerine footprints step across the overhead glass — heel, toe, heel, twist —
leaving smoky magenta prints that fade behind them while the cellar posts below stay dark. More dancers
crowd onto the glass until just before the drop everyone jumps at once, emptying the ceiling to black.
On the drop the whole crowd lands: the blazing glass floor sags halfway down the front posts and springs
elastically back, driven by four-on-the-floor kick landings, corner heel-stomps on the clap, cellar sub
on the floor, and Lambada synth footprints twisting across the roof."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "On The Floor", "artist": "Jennifer Lopez, Pitbull", "bpm": 130.0, "seconds": 284}
SWATCHES = {
    "sole": "#ff6a00",
    "print": "#b8326a",
    "glass": "#8ae2ff",
    "blaze": "#fff2bd",
    "cellar": "#331f4d",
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
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    roof_all = np.flatnonzero(roof)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Roof perimeter angle 0..1 for stepping couples' soles
    rf_ang = (np.arctan2(pz[roof_all], px[roof_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)
    rf_front = np.where(pz[roof_all] > 0.55, 1.25, 0.55).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "roof_all": roof_all,
        "rf_ang": rf_ang,
        "rf_front": rf_front,
        "posts": posts,
        "p_y": np.ascontiguousarray(py[posts]),
        "p_front": np.where(pz[posts] > 0.55, 1.20, 0.45).astype(np.float32),
        "front_posts": front_posts,
        "fp_y": np.ascontiguousarray(py[front_posts]),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "fr_x": np.ascontiguousarray(px[front_roof]),
        "phase": 0.0,
        "land_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "lead_t": 9.0,
        "lead_x": 0.0,
        # Active smoky footprints on the roof: list of [ang, age_beats]
        "prints": [],
        "step_i": 0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["land_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0
        st["prints"] = []

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["land_t"] = 0.0
    st["land_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.25, 1.0)) if pre_drop else 1.0
    dropped = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    vis = max(alive, 0.20)

    # --- 1. STEPPING TANGERINE SOLES & SMOKY PRINTS ON THE GLASS CEILING ------------------------
    if ear.beat and not pre_drop:
        # Step heel-toe-heel-twist around the roof (biased toward the front roof!)
        st["step_i"] += 1
        base_a = (0.12 + 0.26 * ((st["step_i"] * 3) % 4) / 3.0) if (st["step_i"] % 3 != 0) else (0.65 + 0.25 * (st["step_i"] % 2))
        st["prints"] = st["prints"][-7:] + [[base_a, 0.0], [(base_a + 0.05) % 1.0, 0.0]]

    rf_a = st["rf_ang"]
    sole_m = np.zeros(rf_a.size, np.float32)
    print_m = np.zeros(rf_a.size, np.float32)
    for pr in st["prints"]:
        pr[1] += beats
        d = np.abs(((rf_a - np.float32(pr[0]) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        foot = np.clip(1.0 - d * np.float32(13.0), 0.0, 1.0)
        if pr[1] < 0.95:
            sole_m = np.maximum(sole_m, foot * np.float32(math.exp(-pr[1] / 0.65)))
        else:
            print_m = np.maximum(print_m, foot * np.float32(math.exp(-(pr[1] - 0.95) / 2.8)))
    st["prints"] = [pr for pr in st["prints"] if pr[1] < 7.0]

    ceil_g = (0.72 + 0.45 * dropped + 0.25 * drive) * vis * narrow
    paint(rgb, c["print"], print_m * st["rf_front"] * np.float32(0.82 * ceil_g), st["roof_all"])
    paint(rgb, c["sole"], sole_m * st["rf_front"] * np.float32(1.15 * ceil_g), st["roof_all"])

    # In loud verses before the drop: crowding dancers cast warm tangerine/plum reflections down the upper posts!
    if dropped < 0.5:
        calm_w = 1.0 - dropped
        paint(rgb, c["cellar"], 0.36 * vis * calm_w * narrow, st["front_floor"])
        upper_p = np.clip((st["fp_y"] - np.float32(0.05 - 0.35 * drive)) * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c["print"], upper_p * np.float32((0.28 + 0.35 * drive) * vis * calm_w * narrow), st["front_posts"])
        paint(rgb, c["sole"], np.clip((st["fp_y"] - np.float32(0.45)) * np.float32(3.0), 0.0, 1.0) * np.float32((0.25 + 0.45 * ear.thump * drive) * vis * calm_w * narrow), st["front_posts"])

    # --- 2. THE DROP & STORM: THE WHOLE CROWD LANDS — GLASS FLOOR SAGS & SPRINGS BACK! ----------
    if dropped > 0.03:
        # Elastic sag down the posts on the drop & on every 4-on-the-floor kick!
        land_sag = math.exp(-st["land_t"] / 1.4) * abs(math.cos(st["land_t"] * 2.4)) if st["land_t"] < 4.5 else 0.0
        kick_sag = math.exp(-st["kick_t"] / 0.45) if st["kick_t"] < 1.2 else 0.0
        depth = (1.35 if second else 1.05) * max(land_sag, 0.72 * kick_sag)
        sag_y = np.float32(0.95 - depth)

        # Glowing sagging glass sheet slicing horizontally across all 4 posts!
        sag_band = np.clip(1.0 - np.abs(st["p_y"] - sag_y) * np.float32(3.2), 0.0, 1.0)
        above_sag = np.clip((st["p_y"] - sag_y) * np.float32(3.0), 0.0, 1.0) * np.float32(0.45)
        g_pow = (0.95 + 0.40 * ear.thump * drive + 0.55 * land_sag) * dropped * alive

        paint(rgb, c["glass"], sag_band * st["p_front"] * np.float32(1.05 * g_pow), st["posts"])
        paint(rgb, c["blaze"], np.clip((sag_band - 0.55) * 2.2, 0.0, 1.0) * st["p_front"] * np.float32(1.10 * g_pow), st["posts"])
        paint(rgb, c["sole"], above_sag * st["p_front"] * np.float32(0.90 * g_pow), st["posts"])

        # Blazing overhead glass roof while the whole crowd jumps on it!
        paint(rgb, c["glass"], 0.65 * dropped * alive, st["front_roof"])
        paint(rgb, c["blaze"], (0.35 + 0.55 * land_sag) * dropped * alive, st["front_roof"])

    # --- 3. FULL-POWER 130 BPM CLUB DRUMS & BASS (whenever s.drive is high) ---------------------
    go = drive * alive * (0.18 + 0.94 * dropped) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # SNARE / CLAP: hot tangerine & white-gold heel-stomp on the front corners!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["blaze"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["sole"], 0.75 * go * s_env, st["front_roof"])

    # BASS: deep cellar magenta-plum thump resonating on the floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["print"], 0.85 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: LAMBADA HOOK & J-LO VOCAL (stays on top via s.hero_light) -----------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        twist = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(st["lead_x"])) * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["sole"], twist * np.float32(l_env * 1.05), st["front_roof"])
        paint(rgb, c["blaze"], np.clip((twist - 0.45) * 1.9, 0.0, 1.0) * np.float32(l_env * 0.85), st["front_roof"])
