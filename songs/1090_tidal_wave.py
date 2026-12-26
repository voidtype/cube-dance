"""The great gates across the river mouth: four metallic silver hoods glint in a row across the front over
dark river water while a flat bottle-green waterline on the back edge thickens and lifts. As the beat
builds the four gates roll up from the bed one after another, streaming silver-cyan as the sea leans on
them. On the drop a towering slab of bottle-green with a bright sea-foam crest pours over the top and
crashes forward onto the front face with the silver hoods glinting underneath; kicks drive forward tidal
swells, snares burst white-mint spray across the top front, bass churns the river bed, and the vocal
hero flashes luminous silver-blue reflections off the hoods. On the second drop a counter-undertow and
diagonal cross-swells double the surge."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tidal Wave", "artist": "Sub Focus/Alpines", "bpm": 174.0, "seconds": 226}
SWATCHES = {
    "silver": "#d2e8f7",
    "water": "#0c4b63",
    "bottle": "#00bd6b",
    "foam": "#8fffe0",
    "beacon": "#3bc7ff",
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
    front = pz > 0.55
    back = pz < -0.55
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    back_all = np.flatnonzero(back)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    side_rails = np.flatnonzero((~front) & (~back))

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])

    # Four silver hoods in a row across the front face (positions x = -0.88, -0.32, +0.32, +0.88)
    hood_xs = (-0.88, -0.32, 0.32, 0.88)
    hoods = []
    for hx in hood_xs:
        m = np.clip(1.0 - np.abs(f_px - np.float32(hx)) * np.float32(4.2), 0.0, 1.0).astype(np.float32)
        hoods.append(m)

    # Precomputed normalized height 0..1 on back and front
    b_y01 = ((py[back_all] + 1.0) * 0.5).astype(np.float32)
    f_y01 = ((f_py + 1.0) * 0.5).astype(np.float32)
    sr_z01 = ((pz[side_rails] + 1.0) * 0.5).astype(np.float32)
    sr_y01 = ((py[side_rails] + 1.0) * 0.5).astype(np.float32)

    return {
        "hero": Hero("voice", 300, 1050),
        "score": Score(),
        "px": px,
        "py": py,
        "pz": pz,
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_y01": f_y01,
        "back_all": back_all,
        "b_y01": b_y01,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "front_posts": front_posts,
        "fp_y": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "side_rails": side_rails,
        "sr_z01": sr_z01,
        "sr_y01": sr_y01,
        "hoods": hoods,
        "phase": 0.0,
        "crash_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["crash_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["crash_t"] = 0.0
    st["crash_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Hold down before the drop so the crashing green wall opens wide (>10% brighter!)
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.32, 1.0)) if pre_drop else 1.0
    surge = float(np.clip((storm - 0.45) / 0.30, 0.0, 1.0))
    calm = 1.0 - surge

    # --- 1. QUIET / BUILD: FOUR SILVER GATES ROLLING UP & GREEN WALL RISING AT THE BACK ---------
    if calm > 0.03:
        # Dark estuarine water along the front river bed
        paint(rgb, c["water"], (0.42 + 0.18 * drive) * alive * calm * narrow, st["front_floor"])

        # Back edge: flat bottle-green waterline that thickens & climbs up the back as the build rises
        rise = float(np.clip(0.18 + 0.015 * s.opened + (0.45 if pre_drop else 0.0), 0.15, 0.92))
        back_wall = np.clip((rise - st["b_y01"]) * 6.5, 0.0, 1.0) * np.clip((st["b_y01"] - (rise - 0.38)) * 6.5, 0.0, 1.0)
        paint(rgb, c["bottle"], back_wall * np.float32((0.55 + 0.30 * drive) * alive * calm * narrow), st["back_all"])

        # Four silver hoods rolling up from the bed one after another across the front face
        roll_phase = st["phase"] * (0.28 + 0.25 * drive)
        for k, h_mask in enumerate(st["hoods"]):
            # Each gate rolls up in sequence
            gate_h = 0.22 + 0.58 * (0.5 + 0.5 * math.sin(roll_phase - k * 1.15))
            # Curved streaming highlight at the gate's rising crest
            gate_band = np.clip(1.0 - np.abs(st["f_y01"] - np.float32(gate_h)) * np.float32(4.2), 0.0, 1.0)
            paint(rgb, c["silver"], h_mask * gate_band * np.float32((0.68 + 0.22 * drive) * alive * calm * narrow), st["front_all"])

    # --- 2. THE DROP & STORM: SOLID SLAB OF BOTTLE-GREEN FALLING FORWARD OVER THE HOODS ---------
    if surge > 0.03:
        # Initial drop crash: huge green wall sweeps z: -1 -> +1 over 2 beats and slams the front!
        crash_env = math.exp(-st["crash_t"] / 1.6) if st["crash_t"] < 5.0 else 0.0
        # Recurring tidal wave front rolling from back (0) to front (1) every 4 beats
        wave_z = (st["phase"] * 0.32) % 1.0 if st["crash_t"] > 2.2 else min(1.0, st["crash_t"] * 0.55)

        # Side rails show the green slab advancing forward through the 3D cube!
        side_slab = np.clip(1.0 - np.abs(st["sr_z01"] - np.float32(wave_z)) * np.float32(3.6), 0.0, 1.0)
        paint(rgb, c["bottle"], side_slab * np.float32((0.75 + 0.45 * crash_env) * surge * alive), st["side_rails"])
        # Foam crest along the top of the advancing slab
        side_crest = side_slab * np.clip((st["sr_y01"] - 0.65) * 3.5, 0.0, 1.0)
        paint(rgb, c["foam"], side_crest * np.float32(0.85 * surge * alive), st["side_rails"])

        # Front face: the towering bottle-green wave pouring down over the front!
        pour = 0.85 + 0.40 * ear.thump * drive + 0.60 * crash_env
        if act in (0, 2):
            # Falling curtain of bottle-green from the top down the front posts & rails
            fall_y = 1.0 - ((st["phase"] * 0.42) % 1.0)
            curtain = np.clip(1.0 - np.abs(st["f_y01"] - np.float32(fall_y)) * np.float32(1.9), 0.0, 1.0)
            # Keep upper crest bright even between falls
            crest_top = np.clip((st["f_y01"] - 0.52) * 2.2, 0.0, 1.0)
            green_f = np.maximum(curtain, crest_top * np.float32(0.75))
            paint(rgb, c["bottle"], green_f * np.float32(1.05 * pour * surge * alive), st["front_all"])
        else:
            # Act 1 & 3: diagonal cross-swell slashing across the front face!
            diag = (st["f_px"] * np.float32(0.65) + st["f_py"] * np.float32(0.75))
            w_pos = math.sin(st["phase"] * 0.65) * 0.75
            swell = np.clip(1.0 - np.abs(diag - np.float32(w_pos)) * np.float32(2.1), 0.0, 1.0)
            paint(rgb, c["bottle"], swell * np.float32(1.10 * pour * surge * alive), st["front_all"])

        # The four silver hoods GLINTING underneath the green wave!
        glint_band = np.clip(1.0 - np.abs(st["f_y01"] - np.float32(0.28 + 0.10 * ear.thump)) * np.float32(4.5), 0.0, 1.0)
        for k, h_mask in enumerate(st["hoods"]):
            g_mod = 0.55 + 0.45 * math.sin(st["phase"] * 0.8 + k * 1.5)
            paint(rgb, c["silver"], h_mask * glint_band * np.float32(0.90 * g_mod * surge * alive), st["front_all"])

        # Second drop: bright sea-foam undertow surging back along the front floor + top foam lip
        if second:
            paint(rgb, c["foam"], (0.45 + 0.40 * ear.thump) * surge * alive, st["front_roof"])
            paint(rgb, c["water"], 0.65 * surge * alive, st["front_floor"])

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.25 + 0.90 * surge) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: heavy bottle-green surge rocketing up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.45 * st["kick_t"]) - st["fp_y"]
        wave = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["bottle"], wave * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["foam"], wave * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: exploding sea-foam spray crashing across the front roof & upper corners!
    if st["snare_t"] < 0.85 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.24)
        splash = np.clip(1.0 - np.abs(st["f_y01"] - np.float32(0.95 - 0.85 * st["snare_t"])) * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["foam"], splash * np.float32(1.05 * go * s_env), st["front_all"])
        paint(rgb, c["silver"], 0.72 * go * s_env, st["front_corners"])

    # BASS: deep estuarine undertow roaring along the front floor & lower posts
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["water"], 0.90 * b_lvl, st["front_floor"])
        fp_h = np.clip((np.float32(0.10 + 0.55 * st["bass"]) - st["fp_y"]) * np.float32(4.0), 0.0, 1.0)
        paint(rgb, c["bottle"], fp_h * np.float32(0.65 * b_lvl), st["front_posts"])

    rgb *= s.light

    # --- 4. THE HERO: ALPINES VOCAL GLINT ON THE SILVER HOODS (stays on top via s.hero_light) ---
    if h.note:
        st["vox_t"] = 0.0
        st["vox_x"] = (h.pitch - 0.5) * 1.5
    st["vox_t"] += beats

    if st["vox_t"] < 1.8 and (h.held > 0.05 or h.level > 0.18):
        v_env = math.exp(-st["vox_t"] / 0.56) * (0.55 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        glint = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["vox_x"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["beacon"], glint * np.float32(v_env * 0.85), st["front_all"])
        paint(rgb, c["silver"], np.clip((glint - 0.45) * 1.8, 0.0, 1.0) * np.float32(v_env * 0.75), st["front_all"])
