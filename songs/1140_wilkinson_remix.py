"""A gig bill left in a sunny window for years: a four-ink CMY print glows on the front face in yellow,
magenta and cyan, then the yellow fades away, then the magenta goes, until only a thin ghostly cyan
outline is left fraying at the bottom hem while the voice hangs onto it. On the drop somebody turns the
sheet round with a crisp paper-white flip: the back never saw daylight, revealing stark pitch-black and
brand-new soaked blood-red ink blazing across the front and bleeding onto the sides. Kicks surge wet
blood-red ink up the front posts, snares snap crisp white poster edges, sub-bass pools along the floor,
and Maiday's vocal hero holds the sharpest outline through both fade and flip."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wilkinson Remix", "artist": "Jakwob/Maiday", "bpm": 174.0, "seconds": 284}
SWATCHES = {
    "yellow": "#ffe030",
    "magenta": "#ff2978",
    "cyan": "#2ee8ff",
    "blood": "#ff0a1a",
    "paper": "#fff4e4",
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
    f_grain = np.ascontiguousarray(at.grain[front_all])

    # Three CMY ink plates on the front poster (distinct typographic zones so they don't mud together)
    plate_y = np.clip(np.sin(f_py * 5.0 + 0.4), 0.0, 1.0).astype(np.float32)
    plate_m = np.clip(np.sin(f_px * 4.5 - f_py * 2.0), 0.0, 1.0).astype(np.float32)
    # Ghostly cyan outline of the singer (clean upper/mid inner rim that frays at the bottom hem)
    plate_c = (np.clip((f_py + 0.65) * 1.4, 0.0, 1.0) * (np.abs(f_px) > 0.72)).astype(np.float32)
    hem_fray = (f_grain > 0.48).astype(np.float32)

    return {
        "hero": Hero("voice", 320, 1100),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": f_grain,
        "plate_y": plate_y,
        "plate_m": plate_m,
        "plate_c": plate_c,
        "hem_fray": hem_fray,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "flip_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_y": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["flip_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["flip_t"] = 0.0
    st["flip_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    flipped = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - flipped
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: SUN-FADED FOUR-INK GIG BILL (YELLOW -> MAGENTA -> GHOSTLY CYAN) ------
    if calm > 0.03:
        # Sun-bleaching progression 0 -> 1 over the verse/build
        fade_u = 0.92 if pre_drop else min(0.90, 0.08 + 0.022 * (s.opened % 44))
        w_y = max(0.0, 1.0 - fade_u * 2.5)        # yellow goes first!
        w_m = max(0.0, 1.0 - max(0.0, fade_u - 0.28) * 2.2)  # then magenta goes!
        w_c = 0.55 + 0.35 * (1.0 - fade_u * 0.4)  # ghostly cyan clings to the end

        base_g = (0.58 + 0.20 * drive) * vis * calm * narrow
        if w_y > 0.02:
            paint(rgb, c["yellow"], st["plate_y"] * np.float32(w_y * base_g), st["front_all"])
        if w_m > 0.02:
            paint(rgb, c["magenta"], st["plate_m"] * np.float32(w_m * base_g), st["front_all"])
        # Ghostly cyan outline letting go at the hem
        cyan_m = st["plate_c"] * np.where(f_py < -0.35, st["hem_fray"], np.float32(1.0))
        paint(rgb, c["cyan"], cyan_m * np.float32(w_c * base_g), st["front_all"])

    # --- 2. THE DROP & STORM: TURNING THE SHEET ROUND — BLACK, BLOOD RED & BRAND NEW! -----------
    if flipped > 0.03:
        # Page-turn wipe right on the drop (flip_t < 1.5 beats)
        if st["flip_t"] < 1.5:
            turn_x = 1.15 - 2.30 * (st["flip_t"] / 1.5)
            crease = np.clip(1.0 - np.abs(f_px - np.float32(turn_x)) * np.float32(5.5), 0.0, 1.0)
            paint(rgb, c["paper"], crease * np.float32(1.30 * alive), st["front_all"])

        burst = math.exp(-st["flip_t"] / 1.5) if st["flip_t"] < 4.5 else 0.0
        ink_pow = (0.92 + 0.40 * ear.thump * drive + 0.55 * burst) * flipped * alive

        # Bold brand-new blood-red soaked ink graphics with stark pitch-black negative space!
        if act in (0, 2):
            # Bold vertical/arched blood-red poster print on front posts & top/bottom headers
            header = np.clip(1.0 - np.abs(f_py - np.float32(0.88 * math.sin(st["phase"] * 0.45))) * np.float32(2.4), 0.0, 1.0)
            poster = np.maximum(header, (np.abs(f_px) > 0.78).astype(np.float32) * np.float32(0.85))
            paint(rgb, c["blood"], poster * np.float32(ink_pow), st["front_all"])
        else:
            # Diagonal halftone blood-red print slashing across the front face!
            diag = np.sin((f_px * np.float32(2.4) + f_py * np.float32(2.4)) - np.float32(st["phase"] * 1.4))
            ink = np.clip((diag - np.float32(0.05)) * np.float32(1.7), 0.0, 1.0)
            paint(rgb, c["blood"], ink * np.float32(1.10 * ink_pow), st["front_all"])

        # Soaked blood-red ink bleeding through onto the side rails!
        bleed_z = (st["phase"] * 0.40) % 1.0
        bleed = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(bleed_z)) * np.float32(3.6), 0.0, 1.0)
        paint(rgb, c["blood"], bleed * np.float32(0.75 * flipped * alive), st["side_all"])
        if second:
            paint(rgb, c["paper"], np.clip((bleed - 0.6) * 2.5, 0.0, 1.0) * np.float32(0.65 * flipped * alive), st["side_all"])

    # --- 3. FULL-POWER 1.43-LOUDNESS WILKINSON DRUMS & BASS (whenever s.drive is high) ----------
    go = drive * alive * (0.18 + 0.94 * flipped) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: wet blood-red ink surge rocketing up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["blood"] if flipped > 0.4 else c["cyan"], surge * np.float32(1.15 * go * k_env), st["front_posts"])

    # SNARE: crisp white newsprint poster-edge snap across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["paper"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["blood"] if flipped > 0.4 else c["magenta"], 0.72 * go * s_env, st["front_roof"])

    # BASS: heavy soaked blood-red pool along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["blood"] if flipped > 0.4 else c["cyan"], 0.88 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: MAIDAY'S VOCAL OUTLINE (stays on top via s.hero_light) --------------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_y"] = (h.pitch - 0.5) * 1.45
    st["vox_t"] += beats

    if st["vox_t"] < 1.7 and (h.held > 0.05 or h.level > 0.16):
        v_env = math.exp(-st["vox_t"] / 0.55) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        line = np.clip(1.0 - np.abs(f_py - np.float32(st["vox_y"])) * np.float32(5.4), 0.0, 1.0)
        if flipped < 0.45:
            # Voice hangs onto the last ghostly cyan outline!
            paint(rgb, c["cyan"], line * np.float32(v_env * 0.90), st["front_all"])
        else:
            # Brand-new white-on-blood-red vocal print!
            paint(rgb, c["paper"], line * np.float32(v_env * 0.92), st["front_all"])
            paint(rgb, c["blood"], line * np.float32(v_env * 0.65), st["front_all"])
