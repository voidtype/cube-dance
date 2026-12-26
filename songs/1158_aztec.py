"""The flying men of the pole: four vermilion figures tip backwards off the top square while a fifth plays a
golden flute at the summit. Round and round the four posts they spiral downward, trailing widening ribbons
of vermilion and sacred turquoise with taut coils of hemp rope above them. Just before the drop they hang
in the last metre; on the drop all four flip upright, land running at full speed around the frame while
the golden ropes lash the floor. Kicks stomp vermilion-turquoise waves up the posts, snares crack taut
rope whips diagonally across the front, bass shakes the floor square, and the synth lead cuts bright
ceremonial ribbons across the front face."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Aztec", "artist": "Spor", "bpm": 172.02, "seconds": 345}
SWATCHES = {
    "vermilion": "#ff2814",
    "turquoise": "#00deb8",
    "rope": "#e6ae50",
    "flute": "#fff2b3",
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
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    floor_all = np.flatnonzero(floor)
    roof_all = np.flatnonzero(roof)
    front_roof = np.flatnonzero(front & roof)

    # Summit flute-player perch at top-centre of front roof (0, +1, +1)
    summit_d = np.hypot(px[front_roof], pz[front_roof] - 1.0).astype(np.float32)
    summit_mask = np.clip(1.0 - summit_d * 3.0, 0.0, 1.0).astype(np.float32)

    # Angular coordinate 0..1 around the vertical axis for the 4 spiralling Voladores!
    p_ang = np.ascontiguousarray(at.around[posts].astype(np.float32))
    p_y01 = ((py[posts] + 1.0) * 0.5).astype(np.float32)
    p_front = np.where(pz[posts] > 0.55, 1.20, 0.55).astype(np.float32)

    fl_ang = np.ascontiguousarray(at.around[floor_all].astype(np.float32))
    fl_front = np.where(pz[floor_all] > 0.55, 1.20, 0.45).astype(np.float32)
    rf_ang = np.ascontiguousarray(at.around[roof_all].astype(np.float32))
    rf_front = np.where(pz[roof_all] > 0.55, 1.20, 0.45).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "posts": posts,
        "p_ang": p_ang,
        "p_y01": p_y01,
        "p_front": p_front,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "floor_all": floor_all,
        "fl_ang": fl_ang,
        "fl_front": fl_front,
        "roof_all": roof_all,
        "rf_ang": rf_ang,
        "rf_front": rf_front,
        "front_roof": front_roof,
        "summit_mask": summit_mask,
        "phase": 0.0,
        "land_t": 9.0,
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
        st["land_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["land_t"] = 0.0
    st["land_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    landed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - landed
    vis = max(alive, 0.20)

    # --- 1. QUIET / BUILD: FOUR VOLADORES SPIRALLING DOWN THE 4 POSTS + SUMMIT FLUTE ------------
    if calm > 0.03:
        # Fifth figure playing the golden flute at the summit (top-centre front roof)
        flute_lvl = (0.48 + 0.55 * h.level) * vis * calm * narrow
        paint(rgb, c["flute"], st["summit_mask"] * np.float32(flute_lvl), st["front_roof"])

        # Four vermilion figures descending slowly in a widening helical spiral around the 4 posts!
        # Height descends from 0.92 down to 0.18 as s.opened grows (or right to 0.14 in pre_drop)
        desc_y = 0.14 if pre_drop else max(0.18, 0.90 - 0.012 * (s.opened % 60))
        orbit = (st["phase"] * 0.14) % 1.0
        p_y, p_ang = st["p_y01"], st["p_ang"]
        # Spiral height varies slightly around the 4 posts so they chase in a true 3D helix!
        helix_y = np.float32(desc_y) + np.float32(0.14) * np.sin((p_ang - np.float32(orbit)) * np.float32(6.283))
        flyer = np.clip(1.0 - np.abs(p_y - helix_y) * np.float32(5.2), 0.0, 1.0)
        # Trailing turquoise ribbon just behind/above each flyer
        ribbon = np.clip(1.0 - np.abs(p_y - (helix_y + np.float32(0.18))) * np.float32(5.8), 0.0, 1.0)

        g_calm = np.float32((0.68 + 0.25 * drive) * vis * calm * narrow)
        paint(rgb, c["vermilion"], flyer * st["p_front"] * g_calm, st["posts"])
        paint(rgb, c["turquoise"], ribbon * st["p_front"] * (g_calm * np.float32(0.85)), st["posts"])
        # Taut golden hemp rope coils above the flyers
        above = (p_y > helix_y + 0.25).astype(np.float32) * (np.sin(p_y * np.float32(42.0)) > 0.45).astype(np.float32)
        paint(rgb, c["rope"], above * st["p_front"] * np.float32(0.32 * vis * calm * narrow), st["posts"])

    # --- 2. THE DROP & STORM: ALL FOUR LAND RUNNING & ROPES LASH THE FLOOR ----------------------
    if landed > 0.03:
        burst = math.exp(-st["land_t"] / 1.4) if st["land_t"] < 4.5 else 0.0
        run_pow = (0.90 + 0.42 * ear.thump * drive + 0.55 * burst) * landed * alive

        # Four runners sprinting furiously around the floor square in vermilion & turquoise!
        run_orb = (st["phase"] * 0.34) % 1.0
        fl_a = st["fl_ang"]
        r_ver = np.zeros(fl_a.size, np.float32)
        r_tur = np.zeros(fl_a.size, np.float32)
        for k in range(4):
            pos = (run_orb + k * 0.25) % 1.0
            d = np.abs(((fl_a - np.float32(pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
            blob = np.clip(1.0 - d * np.float32(12.0), 0.0, 1.0)
            if k % 2 == 0:
                r_ver = np.maximum(r_ver, blob)
            else:
                r_tur = np.maximum(r_tur, blob)
        paint(rgb, c["vermilion"], r_ver * st["fl_front"] * np.float32(1.10 * run_pow), st["floor_all"])
        paint(rgb, c["turquoise"], r_tur * st["fl_front"] * np.float32(1.10 * run_pow), st["floor_all"])

        # Ropes lashing across the floor & posts!
        lash = np.clip(np.sin(fl_a * np.float32(12.56) - np.float32(st["phase"] * 2.4)), 0.0, 1.0)
        paint(rgb, c["rope"], lash * st["fl_front"] * np.float32(0.72 * run_pow), st["floor_all"])

        # Feathered vermilion & turquoise plumes sweeping continuously up all 4 posts!
        plume_y = (st["phase"] * 0.52) % 1.0
        p1 = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(plume_y)) * np.float32(3.2), 0.0, 1.0)
        p2 = np.clip(1.0 - np.abs(st["p_y01"] - np.float32((plume_y + 0.5) % 1.0)) * np.float32(3.2), 0.0, 1.0)
        paint(rgb, c["vermilion"], p1 * st["p_front"] * np.float32(0.95 * run_pow), st["posts"])
        paint(rgb, c["turquoise"], p2 * st["p_front"] * np.float32(0.95 * run_pow), st["posts"])

        # Second drop or acts 1 & 3: counter-rotating ribbon crown whipping around the roof!
        if second or act in (1, 3):
            c_orb = (-st["phase"] * 0.28) % 1.0
            rf_a = st["rf_ang"]
            crown = np.zeros(rf_a.size, np.float32)
            for k in range(4):
                pos = (c_orb + k * 0.25) % 1.0
                d = np.abs(((rf_a - np.float32(pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
                crown = np.maximum(crown, np.clip(1.0 - d * np.float32(11.0), 0.0, 1.0))
            paint(rgb, c["turquoise"] if act % 2 else c["vermilion"], crown * st["rf_front"] * np.float32(0.90 * run_pow), st["roof_all"])

    # --- 3. SAVAGE SPOR NEUROFUNK DRUMS & BASS (whenever s.drive is high) -----------------------
    go = drive * alive * (0.20 + 0.92 * landed) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
    else:
        st["snare_t"] += beats

    # KICK: tribal stomp launching vermilion & turquoise shockwaves up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        stomp = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["vermilion"], stomp * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["turquoise"], stomp * np.float32(0.65 * go * k_env), st["front_posts"])

    # SNARE: TAUT ROPE LASH cracking diagonally across the front face & corners!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        sgn = 1.0 if (st["snare_n"] % 2 == 0) else -1.0
        whip_d = np.abs(st["f_px"] * np.float32(0.70) + st["f_py"] * np.float32(0.70 * sgn))
        whip = np.clip(1.0 - whip_d * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["rope"], whip * np.float32(1.10 * go * s_env), st["front_all"])
        paint(rgb, c["flute"], np.clip((whip - 0.5) * 2.0, 0.0, 1.0) * np.float32(0.95 * go * s_env), st["front_all"])
        paint(rgb, c["flute"], 0.72 * go * s_env, st["front_corners"])

    # BASS: roaring Mesoamerican turquoise ground tremor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["turquoise"], st["fl_front"] * np.float32(0.68 * b_lvl), st["floor_all"])

    rgb *= s.light

    # --- 4. THE HERO: CEREMONIAL FLUTE / SYNTH LEAD (stays on top via s.hero_light) -------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_y"] = (h.pitch - 0.5) * 1.45
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.18):
        l_env = math.exp(-st["lead_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        rib = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["lead_y"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["flute"], rib * np.float32(l_env * 0.85), st["front_all"])
        if landed > 0.4:
            paint(rgb, c["turquoise"], rib * np.float32(l_env * 0.55), st["front_all"])
