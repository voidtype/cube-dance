"""Bars fighting in a barcode: a tidy UPC row of thick and thin white uprights stands across the front
frame until one fat bar shoulders its neighbour, sending a shove down the line while an angry red laser
scanner sweeps back and forth, refusing to read. On the drop the brawl breaks out: white barcode bars
swing like stools at wild angles, snapping over the front posts in bright splinters while the red laser
slashes across the chaos; kicks slam bar-shocks up the front posts, snares burst white-gold splinters,
and at the end of each brawl phrase the scanner flashes checkout-green BEEP at the last bar standing."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bar Fight", "artist": "Delta Heavy", "bpm": 174.0, "seconds": 209}
SWATCHES = {
    "bar": "#f2f6ff",
    "laser": "#ff0e22",
    "splinter": "#ffd678",
    "beep": "#1cff68",
}

# Authentic asymmetric barcode pattern: (center_x, half_width)
BARCODE = (
    (-0.92, 0.055),
    (-0.76, 0.025),
    (-0.62, 0.065),
    (-0.44, 0.025),
    (-0.30, 0.030),
    (-0.12, 0.075),  # the fat troublemaker bar!
    (0.08, 0.028),
    (0.24, 0.055),
    (0.42, 0.025),
    (0.58, 0.060),
    (0.76, 0.028),
    (0.92, 0.050),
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

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    f_grain = np.ascontiguousarray(at.grain[front_all])

    # Precompute tidy barcode mask on front_all (plus a slightly shoved copy)
    tidy = np.zeros(front_all.size, np.float32)
    for bx, bw in BARCODE:
        tidy = np.maximum(tidy, np.clip((np.float32(bw) - np.abs(f_px - np.float32(bx))) * np.float32(36.0), 0.0, 1.0))

    # Last bar standing (single bold central white upright)
    last_bar = np.clip((np.float32(0.14) - np.abs(f_px)) * np.float32(18.0), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": f_grain,
        "tidy": tidy,
        "last_bar": last_bar,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "s_grain": np.ascontiguousarray(at.grain[side_all]),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "brawl_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_y": 0.0,
        "snare_n": 0,
        "bass": 0.0,
        "swing_t": 9.0,
        "swing_ang": 0.5,
        "beep_t": 9.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["brawl_t"] = st["kick_t"] = st["snare_t"] = st["swing_t"] = st["beep_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["brawl_t"] = 0.0
    st["brawl_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    brawl = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - brawl
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: TIDY BARCODE, THE SHOVE & ANGRY RED SCANNER BEAM ---------------------
    if calm > 0.03:
        # Travelling horizontal shove ripple running down the barcode line!
        shove_x = math.sin(st["phase"] * 0.55) * 0.95
        shove_env = np.clip(1.0 - np.abs(f_px - np.float32(shove_x)) * np.float32(3.2), 0.0, 1.0)
        bar_lvl = (0.48 + 0.22 * drive) * vis * calm * narrow
        paint(rgb, c["bar"], st["tidy"] * (np.float32(1.0) + shove_env * np.float32(0.55)) * np.float32(bar_lvl), st["front_all"])

        # Red laser scanner beam squealing across the barcode horizontally, refusing to read!
        scan_y = math.sin(st["phase"] * (1.8 if pre_drop else 0.95)) * 0.85
        beam = np.clip(1.0 - np.abs(f_py - np.float32(scan_y)) * np.float32(7.5), 0.0, 1.0)
        paint(rgb, c["laser"], beam * np.float32((0.80 + 0.30 * drive) * vis * calm * narrow), st["front_all"])

    # --- 2. THE DROP & STORM: THE BARCODE BRAWL (SWUNG STOOLS, SPLINTERS & GREEN BEEP!) ---------
    if brawl > 0.03:
        # Trigger a crisp checkout-green "BEEP!" at the end of every 16-beat brawl round
        if ear.beat and (ear.beats % 16 == 15) and st["brawl_t"] > 6.0:
            st["beep_t"] = 0.0
        st["beep_t"] += beats
        beeping = math.exp(-st["beep_t"] / 0.65) if st["beep_t"] < 1.8 else 0.0

        burst = math.exp(-st["brawl_t"] / 1.4) if st["brawl_t"] < 4.0 else 0.0
        pow_b = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * brawl * alive

        if beeping > 0.35:
            # THE LAST BAR STANDING + CHECKOUT GREEN BEEP!
            paint(rgb, c["bar"], st["last_bar"] * np.float32(1.15 * brawl * alive), st["front_all"])
            paint(rgb, c["beep"], 0.95 * beeping * brawl * alive, st["front_roof"])
            paint(rgb, c["beep"], 0.85 * beeping * brawl * alive, st["front_corners"])
        else:
            # TWO BARCODE BARS SWUNG LIKE STOOLS AT WILD COLLIDING ANGLES ACROSS THE FRONT!
            a1 = st["phase"] * 1.15 + (0.6 if act % 2 else 0.0)
            a2 = -st["phase"] * 0.92 + 1.1
            d1 = np.abs(f_px * np.float32(math.cos(a1)) + f_py * np.float32(math.sin(a1)))
            d2 = np.abs(f_px * np.float32(math.cos(a2)) + f_py * np.float32(math.sin(a2)))
            stool1 = np.clip(1.0 - d1 * np.float32(2.6), 0.0, 1.0)
            stool2 = np.clip(1.0 - d2 * np.float32(3.1), 0.0, 1.0)
            paint(rgb, c["bar"], np.maximum(stool1, stool2) * np.float32(pow_b), st["front_all"])

            # Angry red laser scanner slashing diagonally through the brawl!
            l_y = math.sin(st["phase"] * 1.65) * 0.88
            laser = np.clip(1.0 - np.abs(f_py - np.float32(l_y)) * np.float32(4.5), 0.0, 1.0)
            paint(rgb, c["laser"], laser * np.float32(1.10 * pow_b), st["front_all"])

            # Flying white & splinter-gold shards hurled out along the side rails!
            shard_z = (st["phase"] * 0.55) % 1.0
            shards = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(shard_z)) * np.float32(3.0), 0.0, 1.0) * (st["s_grain"] > 0.35).astype(np.float32)
            paint(rgb, c["splinter"], shards * np.float32(0.95 * brawl * alive), st["side_all"])
            paint(rgb, c["bar"], shards * np.float32(0.65 * brawl * alive), st["side_all"])

    # --- 3. FULL-POWER DELTA HEAVY DRUMS & BASS (whenever s.drive is high) ----------------------
    go = drive * alive * (0.20 + 0.92 * brawl) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
        st["snare_y"] = (-0.52, 0.08, 0.56)[st["snare_n"] % 3]
    else:
        st["snare_t"] += beats

    # KICK: barstool slam rocketing white + laser-red up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        slam = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["bar"], slam * np.float32(1.10 * go * k_env), st["front_posts"])
        paint(rgb, c["laser"], slam * np.float32(0.65 * go * k_env), st["front_posts"])

    # SNARE: BAR SNAPPED OVER A POST! Exploding white-gold splinters across the front face!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        snap_band = np.clip(1.0 - np.abs(f_py - np.float32(st["snare_y"])) * np.float32(6.0), 0.0, 1.0)
        splinters = snap_band * (st["f_grain"] > 0.35).astype(np.float32)
        paint(rgb, c["splinter"], splinters * np.float32(1.20 * go * s_env), st["front_all"])
        paint(rgb, c["laser"], 0.78 * go * s_env, st["front_corners"])

    # BASS: stomping angry laser-red & barcode floor line
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["laser"], 0.88 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: SCREECHY SYNTH LEAD SWINGING A WHITE BAR (stays on top via s.hero_light) --
    if h.note:
        st["swing_t"] = 0.0
        st["swing_ang"] = (h.pitch - 0.5) * 2.2
    st["swing_t"] += beats

    if st["swing_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        sw_env = math.exp(-st["swing_t"] / 0.45) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        ang = st["swing_ang"]
        d = np.abs(f_px * np.float32(math.cos(ang)) + f_py * np.float32(math.sin(ang)))
        bar_hit = np.clip(1.0 - d * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["bar"], bar_hit * np.float32(sw_env * 0.95), st["front_all"])
        if brawl > 0.4:
            paint(rgb, c["splinter"], np.clip((bar_hit - 0.5) * 2.0, 0.0, 1.0) * np.float32(sw_env * 0.65), st["front_all"])
