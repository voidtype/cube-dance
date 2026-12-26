"""A furnace man's blue glass: a thick cobalt viewing pane sits across the front face, showing only deep
blue and gentle lilac flickers where a fire ought to be. Slowly the pane drifts off-centre, revealing a
ferocious sliver of raw flame at its exposed rim before covering it up again. On the drop the cobalt pane
whips violently aside, exposing a colossal sodium-yellow and white-hot flame leaning forward into the
crowd. Kicks lick blazing sodium tongues up the front posts, snares flare white-gold plasma on the roof
and corners, bass heats the floor, and Alice Gold's vocal hero cuts bright crests through both glass and
fire. Later drops create dramatic split-screen sweeps of cobalt glass and raw sodium flame."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Out The Blue", "artist": "Sub Focus/Alice Gold", "bpm": 174.0, "seconds": 277}
SWATCHES = {
    "cobalt": "#0a3cff",
    "lilac": "#bd66ff",
    "rim": "#ff8c00",
    "sodium": "#ffdc14",
    "flare": "#fff9c4",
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

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    # Precomputed trig for organic flame flicker without per-frame trig on full cube
    fl_a = (f_py * 4.2 + f_px * 2.5).astype(np.float32)

    return {
        "hero": Hero("voice", 350, 1150),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_y01": ((f_py + 1.0) * 0.5).astype(np.float32),
        "fl_cos": np.cos(fl_a).astype(np.float32),
        "fl_sin": np.sin(fl_a).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "whip_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_y": 0.2,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["whip_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["whip_t"] = 0.0
    st["whip_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    exposed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - exposed
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # Organic rising flame wave using precomputed cos/sin (zero per-frame trig on 11k LEDs!)
    phi = st["phase"] * 1.35
    lick = np.float32(0.55) + np.float32(0.45) * (st["fl_cos"] * np.float32(math.cos(phi)) + st["fl_sin"] * np.float32(math.sin(phi)))

    # --- 1. QUIET / BUILD: THICK COBALT GLASS + LILAC FLICKERS + FEROCIOUS RIM SLIVER -----------
    if calm > 0.03:
        # Pane drifts left & right; at its edge (|px - drift| > 0.82) a ferocious orange sliver peeks out!
        drift = 0.0 if pre_drop else (0.34 * math.sin(st["phase"] * 0.24))
        under_glass = (np.abs(f_px - np.float32(drift)) <= 0.82).astype(np.float32)
        peeking = np.float32(1.0) - under_glass

        # Deep calm cobalt glass + gentle lilac flame flickers underneath
        g_lvl = (0.44 + 0.16 * drive) * vis * calm * narrow
        paint(rgb, c["cobalt"], under_glass * np.float32(g_lvl * 0.85), st["front_all"])
        paint(rgb, c["lilac"], under_glass * np.clip((lick - 0.45) * 2.0, 0.0, 1.0) * np.float32(g_lvl * 1.15), st["front_all"])

        # Ferocious sodium-orange sliver peeking around the rim of the drifting glass!
        if not pre_drop:
            paint(rgb, c["rim"], peeking * lick * np.float32(1.10 * vis * calm), st["front_all"])
            paint(rgb, c["sodium"], peeking * lick * np.float32(0.85 * vis * calm), st["front_all"])

    # --- 2. THE DROP & STORM: GLASS WHIPPED ASIDE — COLOSSAL SODIUM-YELLOW FLAME LEANING IN! ----
    if exposed > 0.03:
        burst = math.exp(-st["whip_t"] / 1.5) if st["whip_t"] < 4.5 else 0.0
        f_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * exposed * alive

        # On 2nd+ drop in acts 1 & 3, cobalt glass sweeps partway across one side for dramatic split contrast!
        if second and act in (1, 3):
            split_x = -0.25 + 0.55 * math.sin(st["phase"] * 0.32)
            is_glass = (f_px < np.float32(split_x)).astype(np.float32)
            is_fire = np.float32(1.0) - is_glass
            paint(rgb, c["cobalt"], is_glass * np.float32(0.75 * exposed * alive), st["front_all"])
            paint(rgb, c["lilac"], is_glass * lick * np.float32(0.85 * exposed * alive), st["front_all"])
        else:
            is_fire = np.float32(1.0)

        # Colossal sodium-yellow flame leaning forward onto the front face!
        paint(rgb, c["sodium"], is_fire * lick * np.float32(1.05 * f_pow), st["front_all"])
        paint(rgb, c["flare"], is_fire * np.clip((lick - 0.58) * 2.4, 0.0, 1.0) * np.float32(0.95 * f_pow), st["front_all"])

        # Leaning forward along the side rails (z: 0 -> 1, getting hotter & brighter toward the crowd!)
        lean = np.clip((st["s_z01"] - np.float32(0.25)) * np.float32(1.4), 0.0, 1.0)
        paint(rgb, c["rim"], lean * np.float32(0.72 * exposed * alive), st["side_all"])
        paint(rgb, c["sodium"], (lean ** 2) * np.float32(0.68 * exposed * alive), st["side_all"])

    # --- 3. FULL-POWER SUB FOCUS DRUMS & BASS (whenever s.drive is high) ------------------------
    go = drive * alive * (0.18 + 0.94 * exposed) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: colossal sodium-yellow flame tongue licking straight up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        tongue = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["sodium"] if exposed > 0.4 else c["lilac"], tongue * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["flare"] if exposed > 0.4 else c["cobalt"], tongue * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: blinding sodium-white plasma flare on front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["flare"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["sodium"] if exposed > 0.4 else c["lilac"], 0.68 * go * s_env, st["front_roof"])

    # BASS: deep furnace-amber heat along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["rim"] if exposed > 0.4 else c["cobalt"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: ALICE GOLD'S SOARING VOCAL (stays on top via s.hero_light) ----------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_y"] = (h.pitch - 0.5) * 1.45
    st["vox_t"] += beats

    if st["vox_t"] < 1.7 and (h.held > 0.05 or h.level > 0.16):
        v_env = math.exp(-st["vox_t"] / 0.54) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        crest = np.clip(1.0 - np.abs(f_py - np.float32(st["vox_y"])) * np.float32(5.2), 0.0, 1.0)
        if exposed > 0.4:
            paint(rgb, c["flare"], crest * np.float32(v_env * 0.95), st["front_all"])
        else:
            paint(rgb, c["lilac"], crest * np.float32(v_env * 0.85), st["front_all"])
