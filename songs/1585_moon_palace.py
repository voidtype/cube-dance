"""A silver tree for the moon: an alchemist's dish of blue-black liquid sits at the bottom front,
and from a single bright mercury bead a trunk of cold metal needles creeps upward, forking at hard
angles with crisp white crystal tips and deep blue-black shadows behind them, building halls and
stairs along the frame as it climbs.

In the build the branches pause just short of the top corners while the dish darkens beneath them.
At the drop the branches snap together overhead into a vaulted silver palace roof, and a full
warm-pearl moon disc rises inside the front arch, swelling with the sub-bass. Later scenes spin
crystalline astrolabe vaults around the moon, carve a lunar eclipse halo, and mirror the palace
in the dish below."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {
    "title": "Moon Palace - Original Mix",
    "artist": "TeeBee, Noisia",
    "bpm": 172.0,
    "seconds": 423,
}
SWATCHES = {
    "abyss": "#0e2870",
    "quicksilver": "#68a8dc",
    "mercury": "#bcdcf6",
    "tip": "#ffffff",
    "pearl": "#f6eed8",
}
KNOBS = {
    "moon": Knob(1.0, 0.3, 1.8),
    "crystal": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "bloom": Pad("fire", "tip"),
    "eclipse": Pad("hold", "pearl"),
}


def add(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.006)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for ch in range(3):
            rgb[target, ch] += col[ch] * w


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = z > 0.25
    front_hi = z > 0.72
    posts = at.post
    rails = cube.rails

    # Crystalline dendrite growth order (0.0 at bottom-front mercury bead -> 1.0 at vaulted roof & rear forks)
    # Front-first: bottom-front center (0,-1,1) -> bottom-front corners -> front posts -> top-front arch -> side/back forks
    seed_dist = np.sqrt(
        np.square(x * 0.55)
        + np.square((y + 1.0) * 0.78)
        + np.square((1.0 - z) * 0.42)
    ).astype(np.float32)
    # Add hard angular stair/twig steps so crystal branches fork at crisp architectural angles
    twig_jitter = (0.065 * np.sign(np.sin(9.0 * y + 5.0 * x)) + 0.045 * (at.lane - 0.5)).astype(np.float32)
    branch_t = np.clip((seed_dist - 0.12) / 1.95 + twig_jitter, 0.0, 1.0).astype(np.float32)

    # Hard-edged SPARSE metallic needle twigs & stair-hall ribs (real black space between crystal branches!)
    stair_ribs = np.clip((0.12 - np.abs(((y + 1.0) * 3.5) % 1.0 - 0.5)) * 18.0, 0.0, 1.0).astype(np.float32)
    # Only ~38% of runs/facets form crystal needles so real darkness surrounds every twig
    twig_runs = (at.lane < 0.44).astype(np.float32)
    angular_cut = ((np.sin(15.0 * y + 9.0 * x + 7.0 * z) > 0.32) | (stair_ribs > 0.55)).astype(np.float32)
    needle_tex = (twig_runs * angular_cut).astype(np.float32)

    bot_front = np.flatnonzero(rails & front_hi & (y < -0.72))
    bot_all = np.flatnonzero(rails & (y < -0.72))
    top_front = np.flatnonzero(rails & front_hi & (y > 0.72))
    top_all = np.flatnonzero(rails & (y > 0.72))
    f_posts = np.flatnonzero(posts & front)
    all_posts = np.flatnonzero(posts)
    diags = np.flatnonzero(cube.diagonals)
    upper_diags = np.flatnonzero(cube.diagonals & (y > 0.0))
    front_idx = np.flatnonzero(front)

    return {
        "hero": Hero("lead", 290, 950),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain.astype(np.float32),
        "branch_t": branch_t,
        "stair_ribs": stair_ribs,
        "needle_tex": needle_tex,
        "bot_front": bot_front,
        "bot_all": bot_all,
        "top_front": top_front,
        "top_all": top_all,
        "f_posts": f_posts,
        "all_posts": all_posts,
        "diags": diags,
        "upper_diags": upper_diags,
        "front_idx": front_idx,
        # Alchemical state
        "clock": 0.0,
        "growth": 0.18,
        "moon_y": -1.35,
        "vault_snap": 99.0,
        "bloom": 99.0,
        "kick": 0.0,
        "snare": 0.0,
        "bass": 0.0,
        "lead": 0.0,
        "twig_flash": 0.0,
        "pad_cd": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    k_moon = float(f.knob["moon"])
    k_crys = float(f.knob["crystal"])

    if f.discontinuity:
        st.update(
            growth=0.18, moon_y=-1.35, vault_snap=99.0, bloom=99.0,
            kick=0.0, snare=0.0, bass=0.0, lead=0.0, twig_flash=0.0,
        )

    alive = min(1.0, 0.22 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["vault_snap"] += beats
    st["bloom"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    st["lead"] += (h.level - st["lead"]) * (1.0 - np.exp(-beats / 0.30))
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.62)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.55)
    st["twig_flash"] = 1.0 if h.note else st["twig_flash"] * np.exp(-beats / 0.50)

    nearing = 0.0 < s.togo < 12.0 and s.since > 8.0
    near_t = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0)) if nearing else 0.0
    raging = (s.storm > 0.50 and s.drops > 0) or (s.since < 28.0 and s.drops > 0)
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    drive = s.drive

    if s.drop:
        st["vault_snap"] = 0.0
        st["growth"] = 1.0
        st["moon_y"] = -1.15  # begins its majestic rise straight up inside the newly vaulted roof!

    if f.pad["bloom"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.45
        st["bloom"] = 0.0
    hold_eclipse = bool(f.pad["eclipse"].held)

    # --- Advance crystal tree growth & moon elevation ---
    if not raging:
        # Slow, majestic dendrite growth across the 89s intro (and regrows in breakdown)
        if s.calm > 12.0 and st["growth"] > 0.85:
            st["growth"] = 0.14
        if nearing:
            goal_g = 0.68 + 0.18 * near_t
        else:
            step_g = beats * (0.0022 + 0.0038 * drive) + (0.007 if h.note else 0.0)
            st["growth"] = min(0.82, st["growth"] + step_g)
            goal_g = st["growth"]
        st["growth"] += (goal_g - st["growth"]) * (1.0 - np.exp(-beats / 1.8))
        st["moon_y"] += (-1.35 - st["moon_y"]) * (1.0 - np.exp(-beats / 2.5))
    else:
        st["growth"] = 1.0
        # Pearl moon rises from floor (-1.15) into the upper palace arch (+0.32) over the first 6 beats
        rise_target = 0.30 + 0.14 * np.sin(st["clock"] * 0.35) + (0.16 if act == 2 else 0.0)
        st["moon_y"] += (rise_target - st["moon_y"]) * (1.0 - np.exp(-beats / 2.2))

    x, y, z = st["x"], st["y"], st["z"]
    abyss, quick, merc, tip, pearl = c["abyss"], c["quicksilver"], c["mercury"], c["tip"], c["pearl"]
    build_hold = 1.0 - 0.80 * near_t

    # --- 1. THE ALCHEMIST'S DISH & GROWING SILVER CRYSTAL TREE (Intro / Breakdown) ---
    if not raging and not hold_eclipse:
        # Shallow dish of deep blue-black clear liquid at bottom front + bright mercury seed bead!
        bf_x = x[st["bot_front"]]
        dish = np.clip((0.56 - np.abs(bf_x)) * 6.0, 0.0, 1.0)
        seed = np.clip((0.15 - np.abs(bf_x)) * 16.0, 0.0, 1.0)
        ripple = 0.55 + 0.45 * np.sin(7.0 * bf_x - 2.6 * st["clock"])
        add(rgb, abyss, dish * ripple * 0.72 * alive * build_hold, st["bot_front"])
        add(rgb, merc, seed * (0.80 + 0.35 * st["kick"]) * alive * (0.35 + 0.65 * build_hold), st["bot_front"])

        # Growing crystalline silver tree creeping up the FRONT frame (with real blackness behind/between twigs!)
        g = st["growth"]
        bt = st["branch_t"]
        grown = np.clip((g - bt) * 18.0, 0.0, 1.0)
        # Only keep an active crystalline trailing band + sparse needles (never flood-fill the cube!)
        near_front = np.clip((0.36 - (g - bt)) * 4.5, 0.0, 1.0)
        tip_w = 0.055 * k_crys
        tips = np.clip((tip_w - np.abs(bt - g)) / (tip_w * 0.45 + 1e-4), 0.0, 1.0)
        # Strictly crowd-side front & side forks during intro; back stays black!
        f_bias = np.where(z > 0.30, 1.0, 0.0).astype(np.float32)

        body_m = grown * (1.0 - tips) * f_bias * alive * build_hold
        # Deep blue-black only immediately behind the advancing tips
        add(rgb, abyss, body_m * near_front * (0.45 + 0.40 * drive) * (st["needle_tex"] > 0.1))
        # Cold metallic silver needles & architectural hall/stair ribs (sparse & hard-edged!)
        needle_amp = (0.42 + 0.42 * st["kick"] * drive + 0.28 * st["lead"]) * k_crys
        add(rgb, quick, body_m * st["needle_tex"] * needle_amp * 0.80)
        add(rgb, merc, body_m * st["stair_ribs"] * (st["at"].lane < 0.55) * (0.30 + 0.48 * st["bass"]) * 0.65)

        # Crisp white growing crystal tips — stay visible as build narrows, poised near the top corners!
        tip_amp = (0.78 + 0.40 * max(st["twig_flash"], st["kick"])) * alive * (0.45 + 0.55 * (1.0 - near_t * 0.55))
        add(rgb, tip, tips * f_bias * tip_amp)

        # Pre-drop snare crystal forks on front diagonals only
        if st["snare"] > 0.05 and drive > 0.22:
            d_f = (z[st["diags"]] > 0.25).astype(np.float32) * (bt[st["diags"]] <= g + 0.12)
            add(rgb, merc * 0.6 + tip * 0.4, d_f * st["snare"] * drive * 0.78 * alive * build_hold, st["diags"])

    # --- 2. THE DROP: VAULTED SILVER PALACE ROOF + RISING FULL PEARL MOON DISC! ---
    if raging or hold_eclipse:
        drop_pow = (1.0 if hold_eclipse else max(s.storm, 0.90 if s.since < 28.0 else 0.0)) * alive
        face_w = np.where(z > 0.20, 1.0, 0.48 if (second or act >= 2) else 0.30).astype(np.float32)

        # (A) THE VAULTED PALACE ROOF OVERHEAD (crisp Gothic silver ribs with dark sky gaps between them!)
        snap_boost = float(np.exp(-st["vault_snap"] / 1.4)) if st["vault_snap"] < 4.0 else 0.0
        roof_ribs = np.clip(np.sin(5.5 * x[st["top_all"]] + 3.5 * z[st["top_all"]] - 2.4 * st["clock"]) * 1.6, 0.0, 1.0)
        roof_f = np.where(z[st["top_all"]] > 0.15, 1.0, 0.52).astype(np.float32)
        roof_amp = (0.72 + 0.35 * st["kick"] + 0.38 * snap_boost) * drop_pow * k_crys
        add(rgb, quick * 0.45 + merc * 0.55, roof_ribs * roof_f * roof_amp * 0.92, st["top_all"])
        # Upper corner diagonals form the pointed vault arches!
        ud_f = np.where(z[st["upper_diags"]] > 0.10, 1.0, 0.45).astype(np.float32)
        add(rgb, merc * 0.55 + tip * 0.45, ud_f * (0.62 + 0.45 * max(st["snare"], snap_boost)) * drop_pow * k_crys, st["upper_diags"])

        # (B) ARCHITECTURAL PALACE ACTS (sculpted with real dark space between columns & ribs!)
        if act == 0 or act == 3:
            # Silver palace columns: crisp kick needle wave climbing posts + sparse stair ribs (NO full-post flood!)
            p_y = y[st["all_posts"]]
            p_f = np.where(z[st["all_posts"]] > 0.15, 1.0, 0.45).astype(np.float32)
            col_front = -0.95 + 1.95 * st["kick"]
            col_band = np.clip((0.36 - np.abs(p_y - col_front)) * 5.0, 0.0, 1.0)
            col_rib = st["stair_ribs"][st["all_posts"]] * (st["at"].lane[st["all_posts"]] < 0.60)
            add(rgb, abyss, col_rib * p_f * (0.48 + 0.45 * st["bass"]) * drop_pow, st["all_posts"])
            add(rgb, quick, (col_band * 0.85 + col_rib * 0.45) * p_f * (0.65 + 0.35 * st["kick"]) * drop_pow * k_crys, st["all_posts"])
            # Alchemist's dish reflection at bottom front rail (crisp bass wave)
            b_wave = np.clip(np.cos(4.2 * x[st["bot_front"]] - 3.2 * st["clock"]) * 1.4, 0.0, 1.0)
            add(rgb, abyss * 0.50 + quick * 0.50, b_wave * (0.55 + 0.45 * st["bass"]) * drop_pow, st["bot_front"])

        elif act == 1:
            # Rotating silver astrolabe vaults cutting crisp thin metallic arcs around the pearl moon!
            yaw = st["clock"] * 0.34
            pitch = 0.42 * np.sin(st["clock"] * 0.52)
            q1 = turned(st["xyz"], yaw=yaw, pitch=pitch, roll=0.55, at=(0.0, 0.15, 0.10))
            q2 = turned(st["xyz"], yaw=-yaw, pitch=-pitch, roll=-0.55, at=(0.0, -0.15, 0.10))
            arc1 = inside(slab(q1, 0.12 * k_crys), edge=0.02)
            arc2 = inside(slab(q2, 0.12 * k_crys), edge=0.02)
            add(rgb, quick, arc1 * face_w * (0.78 + 0.32 * st["kick"]) * drop_pow)
            add(rgb, merc, arc2 * face_w * (0.72 + 0.32 * st["bass"]) * drop_pow)

        else:
            # Act 2: Lunar Eclipse — crisp silver palace pillars alternating left/right on kick & snare!
            alt = 1.0 if (ear.beats % 2 == 0) else -1.0
            p_side = (x[st["all_posts"]] * alt > 0.0).astype(np.float32)
            p_f = np.where(z[st["all_posts"]] > 0.15, 1.0, 0.48).astype(np.float32)
            col_rib = 0.35 + 0.65 * st["stair_ribs"][st["all_posts"]]
            add(rgb, quick * 0.5 + merc * 0.5, p_side * col_rib * p_f * (0.58 + 0.48 * st["kick"]) * drop_pow, st["all_posts"])
            b_wave = np.clip(np.sin(4.0 * x[st["bot_front"]] + 2.8 * st["clock"]) * 1.4, 0.0, 1.0)
            add(rgb, abyss * 0.5 + quick * 0.5, b_wave * (0.45 + 0.55 * st["bass"]) * drop_pow, st["bot_front"])

        # (C) SNARE CRYSTAL SHATTER: crisp white-tip forks on front diagonals only!
        if st["snare"] > 0.05:
            d_m = (z[st["diags"]] > 0.15).astype(np.float32)
            add(rgb, tip * 0.65 + merc * 0.35, d_m * st["snare"] * 0.85 * drop_pow, st["diags"])

        # (D) THE FULL PEARL MOON DISC RISING INSIDE THE VAULTED PALACE (sculpted 3D sphere on the front!)
        # Tight radius (0.86..1.16m) centered on the front plane (z=0.82) so it carves a crisp circular moon
        # with dark negative space at the far corners!
        moon_r = (0.84 + 0.18 * st["bass"] + 0.14 * st["kick"]) * k_moon
        moon_pos = (0.0, float(st["moon_y"]) * 1.05, 0.82)
        d_moon = ball(st["xyz"] - np.array(moon_pos, dtype=np.float32), r=moon_r)
        front_only = (z > 0.25).astype(np.float32)
        if act == 2 and not hold_eclipse:
            corona = skin(d_moon, 0.20 * k_moon) * front_only
            core_shadow = inside(d_moon + 0.16, edge=0.05) * front_only
            rgb *= (1.0 - 0.72 * core_shadow)[:, None]
            add(rgb, pearl, corona * (0.95 + 0.30 * st["bass"]) * drop_pow)
            add(rgb, tip, skin(d_moon, 0.06) * front_only * 0.72 * drop_pow)
        else:
            disc = inside(d_moon, edge=0.04) * front_only
            rim = skin(d_moon, 0.12) * front_only
            rgb *= (1.0 - 0.75 * disc)[:, None]
            add(rgb, pearl, disc * (0.85 + 0.26 * st["bass"] + 0.20 * st["lead"]) * drop_pow)
            add(rgb, merc * 0.55 + tip * 0.45, rim * (0.62 + 0.32 * st["kick"]) * drop_pow)

    # Pad bloom: rapid white-tipped crystallization wave racing straight up the tree!
    if st["bloom"] < 2.2:
        front_b = st["bloom"] * 0.55
        b_ring = np.clip((0.12 - np.abs(st["branch_t"] - front_b)) * 14.0, 0.0, 1.0) * float(np.clip((2.2 - st["bloom"]) / 0.8, 0.0, 1.0))
        add(rgb, tip * 0.7 + merc * 0.3, b_ring * 1.15 * alive)

    # Fade world cleanly into the drop
    rgb *= s.light

    # --- 3. THE HERO: NOISIA / TEEBEE NEURO LEAD NEEDLE FORKS ON THE FRONT ARCH ---
    if h.on or st["twig_flash"] > 0.10:
        hero_pow = max(st["lead"] * 0.85, st["twig_flash"]) * alive * s.hero_light
        # Crisp white-tipped silver fork darting along the front top vault (in drop) or front posts (in intro)
        if raging:
            hx = (h.pitch * 1.6 - 0.8)
            h_band = np.clip((0.26 - np.abs(x[st["top_front"]] - hx)) * 12.0, 0.0, 1.0)
            add(rgb, tip, h_band * hero_pow * 0.95, st["top_front"])
        else:
            hy = -0.85 + 1.75 * min(1.0, st["growth"] * 1.1)
            h_band = np.clip((0.18 - np.abs(y[st["f_posts"]] - hy)) * 14.0, 0.0, 1.0)
            add(rgb, tip, h_band * hero_pow * 1.05, st["f_posts"])

    f.light("bloom", tip, 0.30 + 0.70 * (1.0 if st["bloom"] < 2.0 else st["twig_flash"]))
    f.light("eclipse", pearl, 0.30 + 0.70 * (1.0 if (raging or hold_eclipse) else st["bass"]))
