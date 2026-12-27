"""Orpheus, told not to turn round: a warm amber dot climbs out of black along the cube's front edges,
one edge at a time, while a faint silver ghost follows three steps behind—drawing close when the
voice begs him, then hanging back in doubt.

At the build Orpheus nears the top front threshold and the underworld hushes behind them. The drop is
the glance: a golden-amber beam whips backward across the front face and silver is snatched straight
down to the floor in a tearing vertical streak, opening a churning plum-and-ember abyss below while
Orpheus climbs on past an empty rail. Later scenes sweep lantern beams across the posts, tilt the
underworld rift on the bass, and repeat the snatch on every snare."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Promesses (feat. Kaleem Taylor) - Calyx & Teebee Remix",
    "artist": "Tchami, Kaleem Taylor, Calyx & TeeBee",
    "bpm": 172.0,
    "seconds": 251,
}
SWATCHES = {
    "amber": "#ff9410",
    "gold": "#ffe074",
    "silver": "#c8dcff",
    "hades": "#681688",
    "ember": "#d43400",
}
KNOBS = {
    "grief": Knob(1.0, 0.3, 1.8),
    "distance": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "glance": Pad("fire", "gold"),
    "abyss": Pad("hold", "hades"),
}

# Continuous ascending edge path prioritizing the crowd's front face (corners 1,5,7,3 are z > 0)
PATH_CORNERS = (0, 1, 5, 7, 3, 2)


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

    # Precompute the 5 continuous route segments along the ascent path
    segs = []
    for a, b in zip(PATH_CORNERS[:-1], PATH_CORNERS[1:]):
        idx, along = cube.route(a, b)
        segs.append((idx, along.astype(np.float32)))

    f_posts = np.flatnonzero(posts & front)
    b_posts = np.flatnonzero(posts & (z < -0.25))
    all_posts = np.flatnonzero(posts)
    bot_front = np.flatnonzero(rails & front_hi & (y < -0.72))
    bot_all = np.flatnonzero(rails & (y < -0.72))
    top_front = np.flatnonzero(rails & front_hi & (y > 0.72))
    diags = np.flatnonzero(cube.diagonals)
    front_idx = np.flatnonzero(front)

    return {
        "hero": Hero("voice", 260, 1200),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain.astype(np.float32),
        "segs": segs,
        "f_posts": f_posts,
        "b_posts": b_posts,
        "all_posts": all_posts,
        "bot_front": bot_front,
        "bot_all": bot_all,
        "top_front": top_front,
        "diags": diags,
        "front_idx": front_idx,
        # Narrative state
        "clock": 0.0,
        "orpheus": 1.15,   # position along PATH_CORNERS (0..5), front edges are 1.0..4.0!
        "lag": 0.85,       # how far behind Eurydice follows
        "glance": 99.0,    # beats since the fatal glance
        "snatch_y": 1.0,   # vertical drop of Eurydice being snatched to the floor
        "lost": False,     # True after glance until a calm breakdown brings her ghost back
        "kick": 0.0,
        "snare": 0.0,
        "snare_side": 0,
        "bass": 0.0,
        "voice": 0.0,
        "beg": 0.0,
        "pad_cd": 0.0,
    }


def draw_on_path(rgb, segs, pos, col, core_col, radius, power, carve=0.0):
    """Draw a glowing traveler dot along the piecewise edge route (pos in 0..len(segs))."""
    if power < 0.01:
        return
    n_seg = len(segs)
    p_clamped = max(0.0, min(n_seg - 1e-4, pos))
    for k, (idx, along) in enumerate(segs):
        # Distance in edge-units across adjacent segments
        d = np.abs((k + along) - p_clamped)
        if d.min() > radius * 1.4:
            continue
        m = np.clip((radius - d) / (radius * 0.45 + 1e-4), 0.0, 1.0)
        if carve > 0.0:
            rgb[idx] *= (1.0 - carve * m)[:, None]
        add(rgb, col, m * power, idx)
        if core_col is not None:
            core = np.clip((radius * 0.42 - d) / (radius * 0.25 + 1e-4), 0.0, 1.0)
            add(rgb, core_col, core * power * 0.75, idx)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    k_grief = float(f.knob["grief"])
    k_dist = float(f.knob["distance"])

    if f.discontinuity:
        st.update(
            orpheus=1.15, lag=0.85, glance=99.0, snatch_y=1.0, lost=False,
            kick=0.0, snare=0.0, bass=0.0, voice=0.0, beg=0.0,
        )

    alive = min(1.0, 0.20 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["glance"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-beats / 0.35))
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.50)
    if ear.snap:
        st["snare"] = 1.0
        st["snare_side"] = 1 - st["snare_side"]
    else:
        st["snare"] *= np.exp(-beats / 0.44)
    st["beg"] = 1.0 if h.note else st["beg"] * np.exp(-beats / 0.55)

    # Detect approaching glance (build) and active drop
    nearing = 0.0 < s.togo < 12.0 and s.since > 8.0
    near_t = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0)) if nearing else 0.0
    raging = (s.storm > 0.50 and s.drops > 0) or (s.since < 28.0 and s.drops > 0)
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    drive = s.drive

    # In a calm breakdown after the first drop, Eurydice's faint ghost re-emerges behind him
    if not raging and s.calm > 6.0 and st["lost"]:
        st["lost"] = False
        st["orpheus"] = 1.45

    # The Glance on drop or pad!
    if s.drop:
        st["glance"] = 0.0
        st["snatch_y"] = 0.85
        st["lost"] = True
        st["orpheus"] = 3.55  # top front rail, turning back!
    if f.pad["glance"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.45
        st["glance"] = 0.0
        st["snatch_y"] = 0.85
        st["lost"] = True

    hold_abyss = bool(f.pad["abyss"].held)

    # --- Advance Orpheus & Eurydice along the ascending front edges ---
    if not raging:
        if nearing:
            # Approaching top front threshold (3.2 -> 3.8), trembling as drop nears
            goal_o = 3.15 + 0.65 * near_t
            st["orpheus"] += (goal_o - st["orpheus"]) * (1.0 - np.exp(-beats / 1.5))
            # Eurydice creeps dangerously close behind him on the front-right post!
            goal_lag = (0.55 + 0.35 * (1.0 - near_t)) * k_dist
        else:
            # Climbs steadily edge by edge across the front (1.0 .. 3.9), looping cleanly from bottom-front
            pace = (0.045 + 0.065 * drive + 0.04 * st["voice"]) * way
            st["orpheus"] += beats * pace
            if st["orpheus"] > 3.92:
                st["orpheus"] = 1.05
            elif st["orpheus"] < 0.75:
                st["orpheus"] = 3.85
            # Close, then doubtful, then close (voice draws her near!)
            doubt = 0.5 + 0.5 * np.sin(st["clock"] * 0.48)
            goal_lag = (0.65 + 0.65 * doubt - 0.30 * st["voice"]) * k_dist
        st["lag"] += (goal_lag - st["lag"]) * (1.0 - np.exp(-beats / 1.2))
    else:
        # After the glance: he climbs relentlessly on along the top/front past an empty rail!
        st["orpheus"] += beats * way * (0.14 + 0.10 * st["kick"])
        if st["orpheus"] > 4.25:
            st["orpheus"] = 1.05
        # Snatch streak rockets straight down to the floor in the first 1.2 beats!
        if st["glance"] < 2.0:
            frac = min(1.0, st["glance"] / 1.05)
            st["snatch_y"] = 0.85 - 1.95 * (frac * frac)

    x, y, z = st["x"], st["y"], st["z"]
    amber, gold, silver, hades, ember = c["amber"], c["gold"], c["silver"], c["hades"], c["ember"]
    build_hold = 1.0 - 0.75 * near_t

    # --- 1. THE UNDERWORLD FLOOR & RISING SHADOW (subtle in intro/build, roaring in drop!) ---
    if not raging and not hold_abyss:
        # Subtle underworld glow at the bottom rail he is climbing away from
        low_m = np.clip((-0.55 - y[st["front_idx"]]) * 2.4, 0.0, 1.0)
        floor_amp = (0.14 + 0.30 * drive * (0.4 + 0.6 * st["bass"])) * alive * build_hold
        add(rgb, hades * 0.65 + ember * 0.35, low_m * floor_amp, st["front_idx"])

        # Voice begging waves: silver-tinted ripples radiating softly along the front when Kaleem sings!
        if st["voice"] > 0.15 or st["beg"] > 0.15:
            beg_amp = max(st["voice"] * 0.72, st["beg"]) * alive * (0.80 if not nearing else (0.55 - 0.35 * near_t))
            v_wave = np.clip(np.sin(4.2 * y[st["f_posts"]] - 3.0 * st["clock"]) * 1.4, 0.0, 1.0)
            add(rgb, silver * 0.65 + hades * 0.35, v_wave * beg_amp * 0.56, st["f_posts"])

        # Pre-drop drive action (e.g. 23–38s, 112–135s): kicks pulse amber up the front posts, snares glint silver
        if drive > 0.25:
            k_wave = np.clip((0.30 + 0.70 * st["kick"] - (y[st["f_posts"]] + 1.0) * 0.65) * 4.0, 0.0, 1.0)
            add(rgb, ember * 0.6 + amber * 0.4, k_wave * st["kick"] * drive * 0.68 * alive * build_hold, st["f_posts"])
            if st["snare"] > 0.05:
                d_f = (z[st["diags"]] > 0.15).astype(np.float32)
                add(rgb, silver, d_f * st["snare"] * drive * 0.75 * alive * build_hold, st["diags"])

    # --- 2. THE DROP: THE GLANCE, THE SNATCH, AND THE CHURNING UNDERWORLD ABYSS! ---
    if raging or hold_abyss or st["glance"] < 3.0:
        drop_pow = (1.0 if hold_abyss else max(s.storm, 0.90 if s.since < 28.0 else 0.0, np.exp(-st["glance"] / 1.6))) * alive * k_grief
        face_w = np.where(z > 0.15, 1.0, 0.68 if (second or act >= 2) else 0.50).astype(np.float32)

        # (A) THE GLANCE SWEEP (first 3.0 beats of drop/pad): Orpheus's golden-amber sightline whips across the front!
        if st["glance"] < 3.0:
            sweep_ang = -0.85 + 1.95 * min(1.0, st["glance"] / 1.4)
            q_g = turned(st["xyz"], yaw=0.0, pitch=0.12, roll=sweep_ang, at=(0.0, 0.35, 0.35))
            beam = inside(slab(q_g, 0.18), edge=0.025)
            g_fade = float(np.clip((3.0 - st["glance"]) / 1.2, 0.0, 1.0))
            add(rgb, amber, beam * face_w * 0.95 * g_fade * drop_pow)
            add(rgb, gold, inside(slab(q_g, 0.07), edge=0.02) * face_w * 0.80 * g_fade * drop_pow)

            # THE SNATCH: Eurydice (silver) ripped straight down the front posts into the floor!
            sy = st["snatch_y"]
            snatch_head = np.clip((0.20 - np.abs(y - sy)) * 14.0, 0.0, 1.0)
            snatch_tail = np.clip((y - sy) * 5.0, 0.0, 1.0) * np.clip((1.15 - (y - sy)) * 3.5, 0.0, 1.0)
            s_fade = float(np.clip((2.4 - st["glance"]) / 0.9, 0.0, 1.0))
            # Concentrate the snatch tear on the front posts + crashing into the bottom rails!
            add(rgb, silver, (snatch_head + 0.72 * snatch_tail)[st["f_posts"]] * 1.15 * s_fade * drop_pow, st["f_posts"])
            if st["glance"] > 0.7:
                floor_hit = np.exp(-(st["glance"] - 0.7) / 0.9)
                add(rgb, silver * 0.55 + hades * 0.45, np.ones(st["bot_all"].size, np.float32) * floor_hit * 0.95 * drop_pow, st["bot_all"])

        # (B) SUSTAINED NEUROFUNK DROP SCENES (empty upper rail + roaring underworld below + snare snatches!)
        if raging or hold_abyss:
            if act == 0 or act == 3:
                # Churning underworld chasm surging up the posts on kicks & bass, rich plum + hot ember rim
                rift_h = 0.05 + 0.78 * st["kick"] + 0.42 * st["bass"]
                wave_r = 0.24 * np.sin(3.4 * x + 2.6 * z - 3.6 * st["clock"])
                chasm_edge = np.clip(rift_h + wave_r, -0.75, 0.92)
                rift_body = np.clip((chasm_edge - y) * 5.0, 0.0, 1.0) * np.clip((y - (chasm_edge - 0.88)) * 4.0, 0.0, 1.0)
                rift_lip = np.clip((0.15 - np.abs(y - chasm_edge)) * 12.0, 0.0, 1.0)
                add(rgb, hades, rift_body * face_w * (0.88 + 0.35 * st["bass"]) * drop_pow)
                add(rgb, ember * 0.55 + amber * 0.45, rift_lip * face_w * (0.95 + 0.40 * st["kick"]) * drop_pow)
                # Surging amber kick pillar climbing both front posts
                k_col = np.clip((0.40 + 1.25 * st["kick"] - (y[st["f_posts"]] + 1.0)) * 3.5, 0.0, 1.0)
                add(rgb, amber * 0.7 + ember * 0.3, k_col * (0.45 + 0.55 * st["kick"]) * drop_pow * 0.75, st["f_posts"])
                # Bottom rails glow hot underworld plum/ember with bass wave
                b_wave = 0.55 + 0.45 * np.sin(4.0 * x[st["bot_all"]] - 3.5 * st["clock"])
                add(rgb, hades * 0.45 + ember * 0.55, np.where(z[st["bot_all"]] > 0.15, 1.0, 0.65) * b_wave * (0.55 + 0.45 * st["bass"]) * drop_pow, st["bot_all"])

            elif act == 1:
                # Searching the dark: bold sweeping amber lantern plane + deep plum underworld chasm
                yaw = 0.62 * np.sin(st["clock"] * 0.55)
                roll = 0.45 * np.cos(st["clock"] * 0.78)
                q_l = turned(st["xyz"], yaw=yaw, pitch=0.22, roll=roll, at=(0.0, 0.08, 0.18))
                lantern = inside(slab(q_l, 0.28 + 0.10 * st["kick"]), edge=0.03)
                q_h = turned(st["xyz"], yaw=-yaw, pitch=-0.25, roll=-roll + 0.7, at=(0.0, -0.25, 0.0))
                abyss_s = inside(slab(q_h, 0.30 + 0.10 * st["bass"]), edge=0.03)
                add(rgb, hades, abyss_s * face_w * 0.95 * drop_pow)
                add(rgb, amber, lantern * face_w * (0.85 + 0.35 * st["kick"]) * drop_pow)
                add(rgb, gold, inside(slab(q_l, 0.09), edge=0.025) * face_w * 0.75 * drop_pow)
                # Bass floor rumble keeps bottom grounded and heavy
                b_wave = 0.50 + 0.50 * np.cos(3.8 * x[st["bot_all"]] + 3.0 * st["clock"])
                add(rgb, hades * 0.5 + ember * 0.5, np.where(z[st["bot_all"]] > 0.15, 0.95, 0.60) * b_wave * (0.45 + 0.55 * st["bass"]) * drop_pow, st["bot_all"])

            else:
                # Act 2: Tilted underworld chasm shearing across the cube on the neuro bass
                tilt = 0.52 * np.sin(st["clock"] * 0.65)
                q_c = turned(st["xyz"], yaw=st["clock"] * 0.32, pitch=tilt, roll=0.35, at=(0.0, -0.05 + 0.25 * st["kick"], 0.0))
                chasm = inside(slab(q_c, 0.32 + 0.12 * st["bass"]), edge=0.03)
                rim = inside(np.abs(slab(q_c, 0.34)) - 0.07, edge=0.025)
                add(rgb, hades * 0.65 + ember * 0.35, chasm * face_w * 0.95 * drop_pow)
                add(rgb, amber, rim * face_w * (0.85 + 0.35 * st["kick"]) * drop_pow)
                add(rgb, ember, np.where(z[st["bot_all"]] > 0.15, 0.90, 0.55) * (0.40 + 0.60 * st["kick"]) * drop_pow, st["bot_all"])

            # SNARE SNATCH: every snare rips a bold downward silver-ghost streak down the front posts!
            if st["snare"] > 0.05:
                side_sign = 1.0 if st["snare_side"] == 0 else -1.0
                p_sel = ((x[st["f_posts"]] * side_sign > -0.1) | (act == 3) | second).astype(np.float32)
                tear_y = 0.95 - 1.95 * (1.0 - st["snare"])
                tear = np.clip((0.48 - np.abs(y[st["f_posts"]] - tear_y)) * 5.0, 0.0, 1.0)
                add(rgb, silver, p_sel * tear * st["snare"] * 1.15 * drop_pow, st["f_posts"])
                d_m = ((z[st["diags"]] > 0.10) & ((x[st["diags"]] * side_sign > -0.1) | second)).astype(np.float32)
                add(rgb, silver * 0.65 + gold * 0.35, d_m * st["snare"] * 0.95 * drop_pow, st["diags"])

            # Voice flare in drop: Kaleem Taylor's vocal hook shines warm gold along the empty top front rail!
            if st["voice"] > 0.18 or st["beg"] > 0.12:
                v_pow = max(st["voice"] * 0.92, st["beg"]) * drop_pow
                v_x = (h.pitch * 1.5 - 0.75)
                v_band = np.clip((0.40 - np.abs(x[st["top_front"]] - v_x)) * 7.0, 0.0, 1.0)
                add(rgb, gold * 0.7 + amber * 0.3, v_band * v_pow * 0.95, st["top_front"])

    # Fade world cleanly right before the drop
    rgb *= s.light

    # --- 3. THE HEROES: ORPHEUS (AMBER) AND EURYDICE (FAINT SILVER BEHIND HIM) ---
    hero_pow = alive * s.hero_light
    # Orpheus climbs on: always vivid warm amber + golden heart!
    o_pow = (0.95 + 0.35 * max(st["voice"], st["beg"], st["kick"])) * hero_pow
    draw_on_path(rgb, st["segs"], st["orpheus"], amber, gold, 0.18 if not raging else 0.22, o_pow, carve=0.85)

    # Eurydice follows three steps behind — ONLY before the glance (or once she returns in the breakdown)!
    # After the glance she is GONE: he climbs on past an empty rail!
    if not st["lost"]:
        eur_pos = st["orpheus"] - st["lag"]
        if eur_pos >= 0.0:
            # Doubtful flicker: brightens when the voice begs, dims when doubtful
            doubt_flicker = 0.50 + 0.50 * max(st["voice"], st["beg"], 0.5 + 0.5 * np.sin(st["clock"] * 2.1))
            e_pow = (0.78 * doubt_flicker) * hero_pow
            draw_on_path(rgb, st["segs"], eur_pos, silver, None, 0.15, e_pow, carve=0.80)

    f.light("glance", gold, 0.30 + 0.70 * (1.0 if st["glance"] < 2.5 else st["beg"]))
    f.light("abyss", hades, 0.30 + 0.70 * (1.0 if (raging or hold_abyss) else st["bass"]))
