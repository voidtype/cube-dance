"""Lightning kept in a Leyden jar: a metallic tinfoil-grey coating wraps the lower half of the front frame
while a single brass electrode knob hangs from the front roof centre. In quiet sections violet static
charge trickles down and packs against the tinfoil rim until it fizzes. When the massive neurofunk drive
hits, a fat blue-white electrostatic spark leaps from the brass knob to the foil, followed by the
surprise second spark; kicks surge violet-cobalt charge up both front posts, snares snap blinding blue-
white arcs across the front face and corners, and heavy sub-bass boils static across the lower foil."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bottled", "artist": "InsideInfo/Sw@t", "bpm": 175.0, "seconds": 277}
SWATCHES = {
    "foil": "#8b99ab",
    "brass": "#ebb334",
    "violet": "#aa38ff",
    "arc": "#d4f6ff",
    "corona": "#389cff",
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
    side_lower = np.flatnonzero((~front) & (~back) & (py < 0.08))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    fp_y = np.ascontiguousarray(py[front_posts])

    # Foil wraps the lower half of the front frame (y < 0.05) with a fizzing rim right at y = 0.0!
    foil_mask = np.clip((np.float32(0.05) - fp_y) * np.float32(8.0), 0.0, 1.0).astype(np.float32)
    rim_mask = np.clip(1.0 - np.abs(fp_y) * np.float32(7.5), 0.0, 1.0).astype(np.float32)

    # Brass electrode knob at the top-centre of front_roof (x = 0)
    knob_mask = np.clip(1.0 - np.abs(px[front_roof]) * np.float32(4.0), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 280, 950),
        "score": Score(fade=False),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": np.ascontiguousarray(at.grain[front_all]),
        "side_lower": side_lower,
        "sl_z01": ((pz[side_lower] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y": fp_y,
        "fp_y01": ((fp_y + 1.0) * 0.5).astype(np.float32),
        "foil_mask": foil_mask,
        "rim_mask": rim_mask,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "knob_mask": knob_mask,
        "phase": 0.0,
        "was_hot": False,
        "zap_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_n": 0,
        "bass": 0.0,
        "lead_t": 9.0,
        "lead_y": 0.2,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["zap_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0
        st["was_hot"] = False

    alive = min(1.0, 3.0 * f.energy)
    drive = s.drive
    act = s.scene % 4
    st["phase"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    # Key discharge off high drive OR loud energy (since Rekordbox didn't tag Chorus phrases on 2555)
    hot_now = (drive > 0.62 and f.energy > 0.52) or s.storm > 0.55
    if s.drop or (hot_now and not st["was_hot"]):
        st["zap_t"] = 0.0
    st["was_hot"] = hot_now
    st["zap_t"] += beats

    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. THE LEYDEN JAR: LOWER FOIL COATING & TOP-CENTRE BRASS KNOB --------------------------
    foil_lvl = (0.34 + 0.22 * drive) * vis
    paint(rgb, c["foil"], st["foil_mask"] * np.float32(foil_lvl), st["front_posts"])
    paint(rgb, c["foil"], foil_lvl * 0.85, st["front_floor"])
    paint(rgb, c["brass"], (0.72 + 0.45 * drive) * vis, st["front_roof"] if hot_now else st["front_roof"])
    # Specifically highlight the brass electrode knob brighter than the roof rail
    paint(rgb, c["brass"], st["knob_mask"] * np.float32(0.85 * vis), st["front_roof"])

    # --- 2. PACKING VIOLET CHARGE & FIZZING RIM (ALWAYS ACTIVE, INTENSIFIES WITH DRIVE) ---------
    fizz = 0.65 + 0.35 * math.sin(st["phase"] * 6.0)
    v_lvl = (0.52 + 0.65 * drive + 0.30 * ear.thump) * vis
    paint(rgb, c["violet"], st["rim_mask"] * np.float32(v_lvl * fizz), st["front_posts"])

    # --- 3. THE KNUCKLE DISCHARGE: FAT SPARK #1 -> BRIEF BLACK DIP -> SURPRISE SPARK #2! --------
    if st["zap_t"] < 2.4:
        if st["zap_t"] < 0.55:
            # Fat blue-white spark #1 leaping knob to foil!
            z1 = math.exp(-st["zap_t"] / 0.25)
            bolt = np.clip(1.0 - np.abs(f_px - np.float32(0.35 * math.sin(f_py.mean()))) * np.float32(2.0), 0.0, 1.0)
            paint(rgb, c["arc"], bolt * np.float32(1.40 * z1 * alive), st["front_all"])
            paint(rgb, c["corona"], 0.95 * z1 * alive, st["front_corners"])
        elif st["zap_t"] < 1.05:
            # Brief blackout right after spark #1 ("the whole jar goes black...")
            rgb *= 0.12
        elif st["zap_t"] < 1.85:
            # "...and a smaller second spark, the one nobody expects, gets them again!"
            z2 = math.exp(-(st["zap_t"] - 1.05) / 0.28)
            paint(rgb, c["arc"], 1.15 * z2 * alive, st["front_corners"])
            paint(rgb, c["corona"], st["rim_mask"] * np.float32(1.25 * z2 * alive), st["front_posts"])

    # --- 4. FULL-POWER 1.88-LOUDNESS NEUROFUNK ARCS & STATIC (whenever hot_now / drive high) ----
    go = drive * alive * (1.05 if hot_now else 0.25)
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
    else:
        st["snare_t"] += beats

    # KICK: high-voltage violet & cobalt-blue surge shooting up both front posts!
    if st["kick_t"] < 1.10 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.50 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["violet"], surge * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["corona"], surge * np.float32(0.75 * go * k_env), st["front_posts"])

    # SNARE: blinding blue-white electrostatic arc leaping diagonally across the front face!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        sgn = 1.0 if (st["snare_n"] % 2 == 0) else -1.0
        arc_d = np.abs(f_px * np.float32(0.72) + f_py * np.float32(0.68 * sgn))
        arc_m = np.clip(1.0 - arc_d * np.float32(4.8), 0.0, 1.0)
        paint(rgb, c["arc"], arc_m * np.float32(1.25 * go * s_env), st["front_all"])
        paint(rgb, c["corona"], 0.85 * go * s_env, st["front_corners"])

    # BASS: boiling static-violet charge pulsing along the lower side foil & front floor!
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["violet"], 0.85 * b_lvl, st["front_floor"])
        s_wave = np.clip(1.0 - np.abs(st["sl_z01"] - np.float32((st["phase"] * 0.55) % 1.0)) * np.float32(3.4), 0.0, 1.0)
        paint(rgb, c["corona"] if (act % 2) else c["violet"], s_wave * np.float32(0.85 * b_lvl), st["side_lower"])

    rgb *= s.light

    # --- 5. THE HERO: SURGICAL NEURO SYNTH FILAMENTS (stays on top via s.hero_light) ------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_y"] = (h.pitch - 0.5) * 1.45
    st["lead_t"] += beats

    if st["lead_t"] < 1.4 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.44) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        fil = np.clip(1.0 - np.abs(f_py - np.float32(st["lead_y"])) * np.float32(6.0), 0.0, 1.0)
        paint(rgb, c["corona"], fil * np.float32(l_env * 0.90), st["front_all"])
        paint(rgb, c["arc"], np.clip((fil - 0.5) * 2.0, 0.0, 1.0) * np.float32(l_env * 0.85), st["front_all"])
