"""A rose dipped in liquid nitrogen. A deep crimson bloom hangs upside down from the front roof
and lowers into a floor pool of rolling white cryogenic vapour, rising paler and stiffer each
time as its petals ring like porcelain plates on lead notes. In the build a dark fist closes
inward around the frozen pale-pink bloom. At the drop the fist crunches shut: the rose shatters
into crisp hot-pink splinters ricocheting off all four walls while the bass grinds crushed
crimson grit underfoot, churning faster in the second drop."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Crunch - Original Mix",
    "artist": "Wilkinson",
    "bpm": 174.0,
    "seconds": 249,
}
SWATCHES = {
    "rose": "#f00828",
    "frost": "#ffc6e0",
    "vapour": "#e2f4ff",
    "splinter": "#ff2e88",
    "grind": "#a80438",
}
KNOBS = {
    "chill": Knob(1.0, 0.0, 1.5),
    "shatter": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "crunch": Pad("fire", "splinter"),
    "dip": Pad("hold", "vapour"),
}

# The 12 directed edge pairs (corner_a, corner_b) for fast splinter ricochets across all 4 walls
EDGE_PAIRS = (
    (0, 1), (2, 3), (4, 5), (6, 7),  # z-edges (sides)
    (0, 2), (1, 3), (4, 6), (5, 7),  # y-edges (4 vertical posts)
    (0, 4), (1, 5), (2, 6), (3, 7),  # x-edges (front & back rails)
)
N_SHARDS = 16


def add_rgb(rgb, mask, colour, idx=None):
    lit = np.flatnonzero(mask > 0.025)
    if lit.size:
        m = mask[lit]
        t = lit if idx is None else idx[lit]
        rgb[t, 0] += m * colour[0]
        rgb[t, 1] += m * colour[1]
        rgb[t, 2] += m * colour[2]


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    p = cube.xyz.astype(np.float32)
    pn = (p / 1.3).astype(np.float32)

    routes = []
    edge_front = []
    for a, b in EDGE_PAIRS:
        idx, prog = cube.route(a, b)
        routes.append((idx, prog.astype(np.float32)))
        edge_front.append(float(pn[idx, 2].mean()) > 0.25)

    adj = [[] for _ in range(8)]
    for ei, (a, b) in enumerate(EDGE_PAIRS):
        adj[a].append((ei, 1.0))
        adj[b].append((ei, -1.0))

    front_edges = [i for i, is_f in enumerate(edge_front) if is_f]
    shard_edge = np.array(
        [front_edges[i % len(front_edges)] if i < 10 else (i % 12) for i in range(N_SHARDS)],
        np.int32,
    )
    shard_pos = rng.random(N_SHARDS).astype(np.float32)
    shard_dir = rng.choice(np.array([-1.0, 1.0], np.float32), N_SHARDS)
    shard_spd = (0.55 + 0.70 * rng.random(N_SHARDS)).astype(np.float32)
    shard_hot = (rng.random(N_SHARDS) > 0.22)  # mostly crisp hot pink splinters, some frost-pink

    floor_idx = np.flatnonzero(pn[:, 1] < -0.78)
    fposts = np.flatnonzero(at.post & (pn[:, 2] > 0.65))
    posts = np.flatnonzero(at.post)
    front_idx = np.flatnonzero(pn[:, 2] > 0.45)
    fc_a = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & ((pn[:, 0] * pn[:, 1]) < 0))
    fc_b = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & ((pn[:, 0] * pn[:, 1]) > 0))
    d_crunch = np.linalg.norm(p - np.array([0.0, 0.2, 1.15], np.float32), axis=1).astype(np.float32)

    return {
        "hero": Hero("lead", 330, 860),
        "score": Score(),
        "at": at,
        "rng": rng,
        "p": p,
        "pn": pn,
        "px": p[:, 0],
        "py": p[:, 1],
        "pz": p[:, 2],
        "crowd": np.where(pn[:, 2] > 0.0, 1.0, 0.38).astype(np.float32),
        "d_crunch": d_crunch,
        "routes": routes,
        "adj": adj,
        "s_edge": shard_edge,
        "s_pos": shard_pos,
        "s_dir": shard_dir,
        "s_spd": shard_spd,
        "s_hot": shard_hot,
        "floor": floor_idx,
        "fposts": fposts,
        "posts": posts,
        "front_idx": front_idx,
        "fc_a": fc_a,
        "fc_b": fc_b,
        "dip_phase": 0.0,
        "chill": 0.0,
        "shattered": 0.0,
        "crunch_age": 99.0,
        "ring_age": 9.0,
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_side": 1.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    at = st["at"]
    px, py, pz, crowd = st["px"], st["py"], st["pz"], st["crowd"]

    if f.discontinuity:
        st.update(
            dip_phase=0.0, chill=0.0, shattered=0.0, crunch_age=99.0,
            ring_age=9.0, clock=0.0, kick=9.0, snap=9.0, bass=0.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy)
    chill_k = f.knob["chill"]
    shat_k = f.knob["shatter"]
    dip_hold = f.pad["dip"].held

    st["clock"] += beats * way
    st["crunch_age"] += beats
    st["ring_age"] += beats

    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap"] += beats

    # Smooth bass envelope so underfoot grit grinds steadily without >3/s flashing!
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.09 if ear.rumble > st["bass"] else 0.28)))
    bass = st["bass"]

    if h.note:
        st["ring_age"] = 0.0

    raging = s.storm > 0.5 or s.since < 16.0
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # Pre-drop build: fist closes inward around the frozen rose while rest of cube holds down
    pre_drop = 0.0
    if 0.0 < s.togo < 12.0 and s.since > 8.0 and not dip_hold:
        pre_drop = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))
    build_hold = 1.0 - 0.62 * pre_drop

    # --- CRUNCH TRIGGER (Drop or Crunch Pad!) ---
    if s.drop or (f.pad["crunch"].pressed and st["crunch_age"] > 1.8):
        st["crunch_age"] = 0.0
        st["shattered"] = 1.0
        st["s_dir"] *= -1.0
        st["s_spd"] = (0.85 + 0.80 * st["rng"].random(N_SHARDS)).astype(np.float32)

    want_shat = 0.0 if dip_hold else (1.0 if (raging or st["crunch_age"] < 8.0) else 0.0)
    st["shattered"] += (want_shat - st["shattered"]) * (1.0 - np.exp(-beats / (0.30 if want_shat > st["shattered"] else 2.5)))
    shat = st["shattered"]
    whole = 1.0 - shat

    if whole > 0.8 and s.calm > 6.0:
        st["chill"] = max(0.0, st["chill"] - beats * 0.06)

    # --- 1. THE DIPPING ROSE & ROLLING LIQUID NITROGEN POOL (Intro / Build / Breakdown) ---
    if whole > 0.02:
        dip_rate = (0.12 if s.drive > 0.4 else 0.075) * way
        st["dip_phase"] += beats * dip_rate
        if dip_hold:
            dip_depth = 0.92
        elif pre_drop > 0.1:
            dip_depth = 0.40
        else:
            dip_depth = float(0.5 - 0.5 * np.cos(st["dip_phase"] * np.pi)) ** 1.35

        if dip_depth > 0.62:
            st["chill"] = min(1.0, st["chill"] + beats * 0.09 * chill_k)
        chill = float(np.clip(st["chill"] * (0.5 + 0.5 * chill_k) + 0.55 * pre_drop, 0.0, 1.0))

        # Liquid nitrogen vapour pool rolling across the front & side floor rails (dark gaps in waves!)
        fl = st["floor"]
        v_wave = (
            0.42
            + 0.34 * np.sin(px[fl] * 2.4 - st["clock"] * 0.90)
            + 0.28 * np.cos(pz[fl] * 2.1 + st["clock"] * 0.68)
        )
        boil = 1.0 + 0.45 * dip_depth
        v_str = np.clip(v_wave * 1.25 - 0.35, 0.0, 1.0) * boil * (0.55 + 0.40 * chill_k) * whole * alive * build_hold
        add_rgb(rgb, v_str * crowd[fl], c["vapour"], fl)

        # Cold vapour spilling up the lower front posts when the rose dips
        fp = st["fposts"]
        fog_h = -1.25 + (0.35 + 0.42 * dip_depth) * chill_k * (1.0 - 0.45 * pre_drop)
        fog = np.clip((fog_h - py[fp]) * 3.5, 0.0, 1.0) * (0.55 + 0.45 * np.sin(py[fp] * 5.0 - st["clock"] * 2.0))
        add_rgb(rgb, fog * 0.72 * whole * alive * build_hold, c["vapour"], fp)

        # Upside-down hanging rose: deep crimson -> pale porcelain frost-pink as it dips!
        bloom_y = np.float32(1.15 - 1.85 * dip_depth)
        fi = st["front_idx"]
        fx, fy, fz = px[fi], py[fi], pz[fi]

        petal_col = c["rose"] * (1.0 - 0.72 * chill) + c["frost"] * (0.72 * chill)
        dx = fx
        dy = fy - bloom_y
        rad = np.hypot(dx, dy)
        wobble = (1.0 - 0.85 * chill) * 0.14 * np.sin(np.arctan2(dy, dx) * 5.0 + st["clock"] * 0.85)
        r_eff = rad + wobble.astype(np.float32)
        bloom_size = np.float32(1.22 * (1.0 - 0.30 * pre_drop))
        petals = np.clip(np.sin(r_eff * 7.6) * 1.45 - 0.10, 0.0, 1.0) * np.clip((bloom_size - r_eff) * 5.0, 0.0, 1.0)
        stem = (np.abs(fx) < 0.22) & (fy > bloom_y) & (fy < 1.32) & (fz > 0.90)

        ring = float(np.exp(-st["ring_age"] / 0.55)) * (0.30 + 0.60 * chill)
        rose_pw = (1.05 + 0.25 * s.drive + 0.30 * ring) * whole * alive * (1.0 - 0.35 * pre_drop)
        add_rgb(rgb, petals * rose_pw, petal_col, fi)
        if ring > 0.10:
            add_rgb(rgb, (petals > 0.62).astype(np.float32) * ring * 0.75 * whole * alive, c["vapour"], fi)
        if np.any(stem):
            rgb[fi[stem]] += c["rose"] * (0.65 * whole * alive * build_hold)

        # The closing fist in pre-drop build converging on the frozen rose
        if pre_drop > 0.12:
            fist_x = np.float32(1.30 * (1.0 - 0.72 * pre_drop))
            jaw = np.clip(1.0 - np.abs(np.abs(fx) - fist_x) / 0.16, 0.0, 1.0) * (np.abs(fy - bloom_y) < 0.85)
            add_rgb(rgb, jaw * (0.65 + 0.55 * pre_drop) * alive, c["rose"] * 0.6 + c["splinter"] * 0.4, fi)

    # --- 2. THE DROP: 16 CRISP HOT-PINK SPLINTERS BOUNCING OFF ALL 4 WALLS + BASS GRIND ---
    if shat > 0.02:
        # Kicks accelerate shard velocity (motion energy, NOT global brightness flashing!)
        pace = beats * way * (0.72 + 0.60 * s.drive + (0.40 if second else 0.0) + 0.50 * ear.thump) * shat_k
        if st["snap"] == 0.0:
            st["s_dir"][::2] *= -1.0

        routes = st["routes"]
        adj = st["adj"]
        rng = st["rng"]
        s_edge = st["s_edge"]
        s_pos = st["s_pos"]
        s_dir = st["s_dir"]
        s_spd = st["s_spd"]
        s_hot = st["s_hot"]

        shard_w = np.float32((0.062 + 0.022 * bass) * (0.75 + 0.25 * shat_k))
        # Steady crisp brightness so moving splinters never cause whole-cube flashing!
        s_bright = 1.05 * shat * alive * build_hold

        for k in range(N_SHARDS):
            pos = float(s_pos[k] + s_dir[k] * s_spd[k] * pace)
            ei = int(s_edge[k])
            if pos >= 1.0 or pos <= 0.0:
                corner = EDGE_PAIRS[ei][1] if pos >= 1.0 else EDGE_PAIRS[ei][0]
                choices = adj[corner]
                pick = choices[int(rng.integers(len(choices)))]
                ei, d_new = pick[0], pick[1]
                s_edge[k] = ei
                s_dir[k] = d_new
                pos = 0.04 if d_new > 0 else 0.96
            s_pos[k] = pos

            idx, prog = routes[ei]
            gap = (prog - np.float32(pos)) * np.float32(s_dir[k])
            # Crisp hot-pink shard body with a sharp frost-white leading glint
            tip = np.clip(1.0 - np.abs(gap) / (shard_w * np.float32(0.45)), 0.0, 1.0)
            tail = np.clip(1.0 + gap / (shard_w * np.float32(1.85)), 0.0, 1.0) * (gap < 0.0) * (gap > -(shard_w * np.float32(1.85)))
            col_s = c["splinter"] if s_hot[k] else c["frost"]
            m_tail = tail * np.float32(1.05 * s_bright)
            m_tip = tip * np.float32(0.85 * s_bright)
            lit = np.flatnonzero((m_tail + m_tip) > 0.03)
            if lit.size:
                t = idx[lit]
                mt = m_tail[lit]
                mp = m_tip[lit]
                rgb[t, 0] += mt * col_s[0] + mp * c["frost"][0]
                rgb[t, 1] += mt * col_s[1] + mp * c["frost"][1]
                rgb[t, 2] += mt * col_s[2] + mp * c["frost"][2]

        # --- THE BASS GRINDS WHAT'S LEFT UNDERFOOT (sculpted crimson-pink grit bed on the floor!) ---
        fl = st["floor"]
        grind_shift = st["clock"] * (2.5 if act % 2 == 0 else -2.5) * shat_k
        grit = np.clip(
            np.sin(px[fl] * 5.6 + grind_shift) * np.cos(pz[fl] * 4.4 - grind_shift * 0.7) * 1.55 - 0.08,
            0.0, 1.0,
        )
        specks = (at.grain[fl] > 0.56).astype(np.float32)
        g_pow = (0.55 + 0.85 * bass) * shat * alive * build_hold
        add_rgb(rgb, grit * crowd[fl] * g_pow, c["grind"] * 1.35, fl)
        add_rgb(rgb, grit * specks * crowd[fl] * g_pow * 0.90, c["splinter"], fl)

        # In Scene 2, a ghostly frost-rose ring briefly re-forms at top front rail before crunching
        if act == 2 and (ear.beats % 16) >= 10:
            fi = st["front_idx"]
            rad_g = np.hypot(px[fi], py[fi] - np.float32(1.10))
            ghost = np.clip(1.0 - np.abs(rad_g - np.float32(0.75)) / np.float32(0.12), 0.0, 1.0)
            add_rgb(rgb, ghost * 0.70 * shat * alive, c["frost"], fi)

        # In 2nd drop (or Scene 3), cold nitrogen mist surges up the bottom front corners
        if second or act == 3:
            fp = st["fposts"]
            surge = np.clip((-0.65 + 0.40 * bass - py[fp]) * 2.5, 0.0, 1.0)
            add_rgb(rgb, surge * 0.62 * shat * alive * build_hold, c["vapour"], fp)

    # --- 3. CRUNCH EXPLOSION SHOCKWAVE (at drop or Crunch pad!) ---
    if st["crunch_age"] < 2.2:
        cf = float(np.clip((2.2 - st["crunch_age"]) / 1.3, 0.0, 1.0)) * alive
        rad_c = 0.25 + 1.75 * st["crunch_age"]
        shell_a = np.clip(1.0 - np.abs(st["d_crunch"] - rad_c) / 0.16, 0.0, 1.0)
        shell_b = np.clip(1.0 - np.abs(st["d_crunch"] - (rad_c - 0.34)) / 0.14, 0.0, 1.0)
        add_rgb(rgb, shell_a * cf * 1.15, c["splinter"])
        add_rgb(rgb, shell_b * cf * 0.85, c["frost"])

    # --- 4. KICK & SNARE (smooth envelopes so flashing stays well under 3/s!) ---
    go = s.drive * alive * build_hold
    if go > 0.12:
        # KICK: smooth pink-crimson fracture wave rising up front posts only
        if st["kick"] < 1.0:
            env_k = min(1.0, st["kick"] * 4.5) * float(np.clip((1.0 - st["kick"]) / 0.75, 0.0, 1.0))
            fp = st["fposts"]
            ky = -1.25 + 2.75 * st["kick"]
            km = np.clip(1.0 - np.abs(py[fp] - ky) / 0.20, 0.0, 1.0)
            col_k = c["splinter"] if shat > 0.5 else c["rose"]
            add_rgb(rgb, km * env_k * go * (0.65 + 0.35 * shat), col_k, fp)

        # SNARE: crisp localized porcelain-crunch on alternating front corner pair
        if st["snap"] < 0.90:
            snf = float(np.exp(-st["snap"] / 0.45)) * go * (0.65 + 0.30 * shat)
            fc = st["fc_a"] if st["snap_side"] > 0 else st["fc_b"]
            rgb[fc] += c["splinter"] * (0.65 * snf)
            rgb[fc] += c["frost"] * (0.45 * snf)

    # Pre-drop fade & gentle hero ducking
    rgb *= (s.light * (1.0 - 0.20 * h.shine * (0.20 if raging else 0.45)))

    # --- 5. HERO LAST: RINGING FROST-PINK SHARD SLASH ON LEAD NOTES ---
    if (st["ring_age"] < 1.3 or h.on) and shat > 0.25:
        ng = max(np.exp(-st["ring_age"] / 0.50), 0.45 * h.level if h.on else 0.0)
        hl = ng * s.hero_light * alive
        fp = st["fposts"]
        ny = np.float32((h.pitch * 2.0 - 1.0) * 1.05)
        slash = np.clip(1.0 - np.abs(py[fp] - ny) / np.float32(0.18), 0.0, 1.0)
        if np.any(slash > 0.04):
            idx = fp[slash > 0.04]
            sm = slash[slash > 0.04] * hl
            rgb[idx] = np.maximum(rgb[idx] * 0.4, sm[:, None] * (c["frost"] * 0.85 + c["splinter"] * 0.55))
