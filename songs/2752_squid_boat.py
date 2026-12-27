"""A squid boat burning its lamps at midnight: five fat green-white glass bulbs along the top front
edge pour hard shafts of light straight down the front posts into ink-black water. Deep by the
floor, glassy pink squid slips swim up to the rim of the glow, quiver on the edge of the light, and
jet backwards in sharp jerks on every snare. At the drop the boat's lamps snap dead and the dark
sea erupts instead: a shoal of small bioluminescent bodies flushes ruby and electric blue across
the frame in living chromatophore waves while the vocal sweeps luminous pink arcs across the front."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Bright Lights - Netsky Remix",
    "artist": "Die, Interface, William Cartwright",
    "bpm": 176.14,
    "seconds": 289,
}
SWATCHES = {
    "lamp": "#dcffea",
    "beam": "#28e884",
    "pink": "#ff6eb8",
    "ruby": "#ff1444",
    "rose": "#ff7aa8",
    "eblue": "#0e72ff",
    "aqua": "#4ce0ff",
}
KNOBS = {
    "lamps": Knob(1.0, 0.2, 1.6),
    "shoal": Knob(1.0, 0.3, 1.7),
}
PADS = {
    "blackout": Pad("hold", "ruby"),
    "jet": Pad("fire", "pink"),
}


def _add(rgb, tone, weight, where=None):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = w[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def _max(rgb, tone, weight, where=None):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = w[lit]
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * w)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Top front boat rigging bar with 5 fat glass bulbs
    top_front = np.flatnonzero((y > 0.78) & (z > 0.68))
    tf_x = x[top_front]
    bulb_x = np.array([-0.82, -0.41, 0.0, 0.41, 0.82], np.float32)
    bulb_dist = np.min(np.abs(tf_x[:, None] - bulb_x[None, :]), axis=1).astype(np.float32)
    bulbs_core = np.clip((0.105 - bulb_dist) * 24.0, 0.0, 1.0).astype(np.float32)
    bulbs_halo = np.clip((0.17 - bulb_dist) * 14.0, 0.0, 1.0).astype(np.float32)

    # Front posts (where hard green-white light shafts pour straight down into black water)
    fpost_l = np.flatnonzero(at.post & (z > 0.65) & (x < 0.0))
    fpost_r = np.flatnonzero(at.post & (z > 0.65) & (x > 0.0))
    fposts = np.flatnonzero(at.post & (z > 0.65))
    bpost_l = np.flatnonzero(at.post & (z < -0.65) & (x < 0.0))
    bpost_r = np.flatnonzero(at.post & (z < -0.65) & (x > 0.0))
    post_sets = [
        (fpost_l, y[fpost_l]),
        (fpost_r, y[fpost_r]),
        (bpost_l, y[bpost_l]),
        (bpost_r, y[bpost_r]),
    ]

    # Front bottom rail & side floor rails (deep dark sea floor where glassy pink slips gather)
    front_bot = np.flatnonzero((y < -0.78) & (z > 0.68))
    front_top = top_front
    front_mask = (z > 0.65)
    side_mask = (np.abs(z) <= 0.65)
    back_mask = (z < -0.65)
    front_idx = np.flatnonzero(front_mask)

    # Side upper rails catch a crisp water-surface reflection near the front boat lamps
    side_top = np.flatnonzero((y > 0.78) & side_mask)
    side_top_z = z[side_top]

    # Lower posts & floor paths for 8 autonomous curious glassy pink squid slips
    # 4 on front posts/corners + 2 on front floor + 2 on side floor edges
    slip_paths = [
        (fpost_l, ((y[fpost_l] + 1.0) * 0.5).astype(np.float32)),
        (fpost_r, ((y[fpost_r] + 1.0) * 0.5).astype(np.float32)),
        (front_bot, ((x[front_bot] + 1.0) * 0.5).astype(np.float32)),
        (front_bot, ((1.0 - x[front_bot]) * 0.5).astype(np.float32)),
    ]
    side_bot_l = np.flatnonzero((y < -0.78) & (x < -0.75) & (z > -0.85))
    side_bot_r = np.flatnonzero((y < -0.78) & (x > 0.75) & (z > -0.85))
    slip_paths.extend([
        (side_bot_l, ((z[side_bot_l] + 1.0) * 0.5).astype(np.float32)),
        (side_bot_r, ((z[side_bot_r] + 1.0) * 0.5).astype(np.float32)),
    ])

    # Precompute discrete bioluminescent shoal body coordinates along every edge!
    # Each edge is segmented into 6 crisp oblong squid bodies (72 small bodies round the sea!)
    abs_p = np.abs(p)
    axis = abs_p.argmin(axis=1)
    along = np.take_along_axis(p, axis[:, None], axis=1)[:, 0]  # -1..1 along edge
    # Per-body deterministic phase & colour polarity (ruby vs electric blue!)
    body_f = (along + 1.0) * 3.0  # 0..6 bodies per edge
    body_cell = np.floor(body_f).astype(np.int32)
    body_id = (at.edge * 6 + np.clip(body_cell, 0, 5)).astype(np.int32)
    rng = cube.rng
    body_phase = rng.random(72).astype(np.float32) * (2.0 * np.pi)
    body_speed = (0.75 + 0.55 * rng.random(72)).astype(np.float32)
    body_is_ruby = (np.arange(72) % 2 == 0)

    return {
        "hero": Hero("voice", 320, 920),
        "score": Score(),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "around": at.around.astype(np.float32),
        "top_front": top_front,
        "bulbs_core": bulbs_core,
        "bulbs_halo": bulbs_halo,
        "fposts": fposts,
        "fpost_y": y[fposts],
        "post_sets": post_sets,
        "front_bot": front_bot,
        "front_top": front_top,
        "front_mask": front_mask,
        "side_mask": side_mask,
        "back_mask": back_mask,
        "front_idx": front_idx,
        "side_top": side_top,
        "side_top_z": side_top_z,
        "slip_paths": slip_paths,
        "along": along.astype(np.float32),
        "body_id": body_id,
        "body_phase": body_phase[body_id],
        "body_speed": body_speed[body_id],
        "body_is_ruby": body_is_ruby[body_id],
        "edge": at.edge,
        # Dynamic state
        "clock": 0.0,
        "sea_open": 0.0,   # 0 = boat lamps on; 1 = lamps dead, bioluminescent sea alive!
        "lamp_kill": 99.0, # beats since lamps snapped dead
        "kick": 9.0,
        "kick_side": 0,
        "snare": 9.0,
        "snare_side": 0,
        "bass": 0.0,
        "voice": 0.0,
        "v_pitch": 0.5,
        "jet_cd": 0.0,
        "jet_burst": 0.0,
        # 6 curious glassy pink squid slips: [pos 0..1, vel, target_rim, quiver_phase]
        "slips": [
            [0.12, 0.0, 0.44, 0.0],
            [0.18, 0.0, 0.46, 1.7],
            [0.22, 0.0, 0.72, 3.1],
            [0.15, 0.0, 0.68, 4.5],
            [0.25, 0.0, 0.78, 2.2],
            [0.20, 0.0, 0.76, 5.1],
        ],
        "vocal_arcs": [],  # [y_target, x_pos, dir, age]
        "arc_dir": 1.0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.0 * f.energy)

    if f.discontinuity:
        st["vocal_arcs"].clear()
        st["sea_open"] = st["bass"] = st["voice"] = st["jet_burst"] = 0.0
        st["kick"] = st["snare"] = 9.0
        st["lamp_kill"] = 99.0

    st["clock"] += beats * way
    st["jet_cd"] = max(0.0, st["jet_cd"] - dt)
    st["lamp_kill"] += beats
    st["jet_burst"] *= np.exp(-beats / 0.65)

    if ear.kick and st["kick"] > 0.45:
        st["kick"] = 0.0
        st["kick_side"] = 1 - st["kick_side"]
    else:
        st["kick"] += beats

    snare_hit = False
    if ear.snap and st["snare"] > 0.45:
        st["snare"] = 0.0
        st["snare_side"] = 1 - st["snare_side"]
        snare_hit = True
    else:
        st["snare"] += beats

    # Smooth bass & voice envelopes (preventing any >3/s global strobe!)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.10 if ear.rumble > st["bass"] else 0.26)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-dt / (0.06 if h.level > st["voice"] else 0.22)))
    if h.on:
        st["v_pitch"] += (float(h.pitch) - st["v_pitch"]) * (1.0 - np.exp(-dt / 0.14))

    # Drop kills the lamps DEAD on the exact frame; breakdown brings the boat back smoothly!
    if s.drop:
        st["lamp_kill"] = 0.0
        st["sea_open"] = 1.0
    in_sea = (s.storm > 0.48 and s.drops > 0) or f.pad["blackout"].held
    sea_goal = 1.0 if in_sea else 0.0
    st["sea_open"] += (sea_goal - st["sea_open"]) * (1.0 - np.exp(-beats / (0.12 if sea_goal > st["sea_open"] else 2.2)))
    sea = st["sea_open"]
    boat = 1.0 - sea

    # Hold the build cleanly down over the last 8 beats before a drop so the bioluminescent eruption surges >2x brighter!
    pre_drop = (s.togo < 8.5 and s.since > 12 and not f.pad["blackout"].held)
    build_dim = float(0.22 + 0.78 * (np.clip((s.togo - 0.8) / 7.5, 0.0, 1.0) ** 1.45)) if pre_drop else 1.0

    # Pad: Jet startles the squid slips/shoal (rate-limited < 3/s)
    pad_jet = f.pad["jet"].pressed and st["jet_cd"] <= 0.0
    if pad_jet:
        st["jet_cd"] = 0.40
        st["jet_burst"] = 1.0

    # Hero voice notes launch luminous pink arcs sweeping across the front face
    if h.note:
        st["arc_dir"] *= -1.0
        y_aim = -0.75 + 1.50 * float(h.pitch) if sea > 0.4 else (-0.85 + 0.65 * float(h.pitch))
        st["vocal_arcs"] = st["vocal_arcs"][-3:] + [[y_aim, -1.0 if st["arc_dir"] > 0 else 1.0, st["arc_dir"], 0.0]]

    # --- PART A: THE SQUID BOAT AT MIDNIGHT (stark lonely lamps, glassy pink slips below) --------
    if boat > 0.02:
        lamp_k = float(k["lamps"])
        # 5 fat green-white glass bulbs burning cleanly along the top front rail
        bulb_glow = (0.58 + 0.22 * st["voice"]) * boat * alive * build_dim * min(1.3, lamp_k)
        _add(rgb, c["lamp"], st["bulbs_core"] * bulb_glow * 0.90, st["top_front"])
        _add(rgb, c["beam"], st["bulbs_halo"] * bulb_glow * 0.42, st["top_front"])

        # Hard green-white shafts pouring straight down the upper front posts to a sharp rim!
        rim_y = 0.22 + 0.44 * (1.0 - build_dim) - 0.14 * (lamp_k - 1.0)
        rim_y = float(np.clip(rim_y, -0.06, 0.76))
        fy = st["fpost_y"]
        in_shaft = np.clip((fy - rim_y) * 14.0, 0.0, 1.0)
        taper = np.clip(0.32 + 0.68 * (fy - rim_y) / max(0.25, 1.0 - rim_y), 0.0, 1.0)
        shaft_l = in_shaft * taper * boat * alive * build_dim * (0.48 + 0.20 * st["voice"]) * min(1.3, lamp_k)
        _add(rgb, c["beam"], shaft_l * 0.80, st["fposts"])
        _add(rgb, c["lamp"], in_shaft * (fy > 0.68) * 0.34 * boat * alive * build_dim, st["fposts"])

        # Crisp light-rim highlight right where the shaft stops in the black water
        rim_band = np.clip((0.08 - np.abs(fy - rim_y)) * 18.0, 0.0, 1.0)
        _max(rgb, c["lamp"], rim_band * (0.42 + 0.25 * st["voice"]) * boat * alive * build_dim, st["fposts"])

        # Subtle water-surface glare near the front ends of the upper side rails
        glare = np.clip((st["side_top_z"] - 0.35) * 1.45, 0.0, 1.0) * boat * alive * build_dim * 0.25 * min(1.3, lamp_k)
        _add(rgb, c["beam"], glare, st["side_top"])

        # Curious glassy pink squid slips creeping up from the floor, quivering at the rim, jerking back on snare!
        n_slips = min(6, 2 + int(s.opened // 8) + (2 if s.drive > 0.5 else 0))
        if s.calm > 6:
            n_slips = 3
        shoal_k = float(k["shoal"])
        for idx_s in range(n_slips):
            sl = st["slips"][idx_s]
            rim_target = (rim_y + 1.0) * 0.46 if idx_s < 2 else sl[2]
            if snare_hit or pad_jet:
                sl[1] = -(0.52 + 0.22 * (idx_s % 2))
            else:
                pull = (rim_target - sl[0]) * 1.45
                sl[1] += (pull - sl[1] * 3.8) * beats
            sl[0] = float(np.clip(sl[0] + sl[1] * beats, 0.04, rim_target + 0.04))
            quiver = 0.032 * np.sin(st["clock"] * (4.5 + 3.0 * s.drive) + sl[3]) if abs(sl[0] - rim_target) < 0.14 else 0.0
            pos_s = sl[0] + quiver

            path_idx, coord = st["slip_paths"][idx_s]
            half_len = (0.095 + 0.03 * st["bass"]) * shoal_k
            body_m = np.clip((half_len - np.abs(coord - pos_s)) * 22.0, 0.0, 1.0)
            tip_m = np.clip((0.038 - np.abs(coord - (pos_s + 0.035))) * 30.0, 0.0, 1.0)
            slip_pwr = (0.56 + 0.26 * st["voice"] + 0.30 * st["jet_burst"]) * boat * alive * (0.45 + 0.55 * build_dim)
            _add(rgb, c["pink"], body_m * slip_pwr, path_idx)
            _max(rgb, c["lamp"], tip_m * slip_pwr * 0.48, path_idx)

    # --- PART B: THE BIOLUMINESCENT SEA (lamps DEAD, blazing ruby & electric blue shoal!) --------
    if sea > 0.02:
        act = (s.scene + max(0, s.drops - 1)) % 4
        shoal_k = float(k["shoal"])
        clock = st["clock"]
        x, y, z = st["x"], st["y"], st["z"]

        # 72 discrete bioluminescent squid bodies along the 12 edges, flushing on-off-on in living waves
        scroll = clock * (0.60 + 0.24 * (s.drops >= 2)) * (1.0 if act % 2 == 0 else -1.0)
        pos_mod = (st["along"] * 2.5 + scroll * np.where(st["body_is_ruby"], 1.0, -1.0)) % 1.0
        body_w = float(np.clip((0.35 + 0.07 * st["bass"]) * shoal_k, 0.20, 0.46))
        body_dist = np.abs(pos_mod - 0.5)
        body_shape = np.clip((body_w - body_dist) * 26.0, 0.0, 1.0)
        core_shape = np.clip((body_w * 0.42 - body_dist) * 32.0, 0.0, 1.0)

        if act == 0:
            wave_r = 0.5 + 0.5 * np.sin(y * 3.6 - clock * 1.7 + st["body_phase"] * 0.65)
            wave_b = 0.5 + 0.5 * np.sin(y * 3.6 - clock * 1.7 + st["body_phase"] * 0.65 + np.pi)
        elif act == 1:
            wave_r = 0.5 + 0.5 * np.sin(x * 3.2 - clock * 1.9 + z * 1.4 + st["body_phase"] * 0.5)
            wave_b = 0.5 + 0.5 * np.sin(-x * 3.2 - clock * 1.9 + z * 1.4 + st["body_phase"] * 0.5)
        elif act == 2:
            helix = 2.0 * np.pi * (st["around"] * 2.0 + 0.40 * y - clock * 0.36 * (1.0 if s.drops % 2 == 1 else -1.0))
            wave_r = 0.5 + 0.5 * np.sin(helix + st["body_phase"] * 0.4)
            wave_b = 0.5 + 0.5 * np.sin(helix + np.pi + st["body_phase"] * 0.4)
        else:
            swap = np.sin(clock * (np.pi / 8.0))
            tide = np.clip(y * (1.5 if swap >= 0 else -1.5), -1.0, 1.0)
            wave_r = np.clip(0.58 - 0.52 * tide + 0.32 * np.sin(st["body_phase"] + clock * 1.6), 0.0, 1.0)
            wave_b = np.clip(0.58 + 0.52 * tide + 0.32 * np.sin(st["body_phase"] + clock * 1.6 + np.pi), 0.0, 1.0)

        # Crisp chromatophore flush with ink-black gaps between flushing squid
        flush_r = np.clip((wave_r - 0.34) * 2.3, 0.0, 1.0)
        flush_b = np.clip((wave_b - 0.34) * 2.3, 0.0, 1.0)

        # Opening drop burst boosts the bioluminescent eruption across the sea cleanly
        erupt = float(1.0 + 0.35 * np.exp(-st["lamp_kill"] / 3.0))
        depth_w = np.where(st["front_mask"], 1.15, np.where(st["side_mask"], 0.88, 0.72)).astype(np.float32)

        is_r = st["body_is_ruby"].astype(np.float32)
        is_b = (~st["body_is_ruby"]).astype(np.float32)
        sea_pwr = sea * alive * (0.95 + 0.38 * st["bass"]) * erupt

        # Vivid ruby & electric blue outer bodies + luminous rose & aqua bioluminescent cores!
        _add(rgb, c["ruby"], body_shape * is_r * flush_r * depth_w * sea_pwr)
        _max(rgb, c["rose"], core_shape * is_r * (flush_r ** 1.3) * depth_w * sea_pwr * 0.85)
        _add(rgb, c["eblue"], body_shape * is_b * flush_b * depth_w * sea_pwr)
        _max(rgb, c["aqua"], core_shape * is_b * (flush_b ** 1.3) * depth_w * sea_pwr * 0.85)

        # Drop 2+: hot glassy-pink flash inside peak front chromatophores
        if s.drops >= 2:
            glint = core_shape * (flush_r > 0.70) * st["front_mask"]
            _max(rgb, c["pink"], glint * sea * alive * 0.95)

        # Kick in the sea: rising ruby/rose jet-surge up alternating front post + diagonal rear post
        if st["kick"] < 1.15 and s.drive > 0.15:
            surge_y = -1.0 + st["kick"] * 2.15
            for pi in (st["kick_side"], 3 - st["kick_side"]):
                idx_p, py = st["post_sets"][pi]
                g = surge_y - py
                jet_k = np.clip(g * 8.0, 0.0, 1.0) * np.clip(1.0 - g / 0.58, 0.0, 1.0)
                _max(rgb, c["ruby"], jet_k * 1.10 * sea * alive, idx_p)
                _max(rgb, c["rose"], (np.abs(g - 0.10) < 0.12) * 0.95 * sea * alive, idx_p)

        # Snare in the sea: electric-blue & aqua chromatophore snap across front top or bottom rail
        if st["snare"] < 1.00 and s.drive > 0.15:
            target = st["front_top"] if st["snare_side"] == 0 else st["front_bot"]
            env_s = float(np.exp(-st["snare"] / 0.42))
            spread = 0.12 + 0.95 * min(1.0, st["snare"] * 1.9)
            snap_m = (np.abs(x[target]) < spread) & (np.abs(x[target]) > max(0.0, spread - 0.42))
            _max(rgb, c["eblue"], snap_m.astype(np.float32) * env_s * 1.10 * sea * alive, target)
            _max(rgb, c["aqua"], (np.abs(np.abs(x[target]) - spread) < 0.12).astype(np.float32) * env_s * 0.92 * sea * alive, target)

        # Jet pad burst in the sea: crisp pink-white scatter ring across the front face
        if st["jet_burst"] > 0.03:
            r_front = np.hypot(x[st["front_idx"]], y[st["front_idx"]])
            ring = np.clip((0.18 - np.abs(r_front - (1.4 * (1.0 - st["jet_burst"])))) * 14.0, 0.0, 1.0)
            _max(rgb, c["pink"], ring * st["jet_burst"] * 0.95 * alive, st["front_idx"])

    # --- PART C: PRE-DROP BLACKOUT & HERO VOCAL ARCS ON FRONT FACE -------------------------------
    rgb *= s.light

    # William Cartwright's soulful vocal: luminous pink-white arcs gliding cleanly across the front!
    next_arcs = []
    fi = st["front_idx"]
    fx, fy = st["x"][fi], st["y"][fi]
    for arc in st["vocal_arcs"]:
        arc[3] += beats
        arc[1] += arc[2] * beats * (0.95 + 0.45 * sea)
        if arc[3] < 2.4 and -1.35 <= arc[1] <= 1.35:
            next_arcs.append(arc)
            dx = (fx - arc[1]) * arc[2]
            dy = fy - arc[0]
            head = np.clip((0.26 - np.hypot(dx, dy * 1.15)) * 8.0, 0.0, 1.0)
            tail = np.clip((0.22 - np.abs(dy)) * 10.0, 0.0, 1.0) * np.clip(1.0 + dx / 0.65, 0.0, 1.0) * (dx < 0.0) * 0.60
            fade = float(np.clip((2.4 - arc[3]) / 1.0, 0.0, 1.0)) * max(alive, 0.25) * s.hero_light
            _max(rgb, c["pink"], (head * 0.95 + tail) * fade, fi)
            _max(rgb, c["lamp"], head * 0.75 * fade, fi)
    st["vocal_arcs"] = next_arcs

    f.light("blackout", c["ruby"], 0.20 + 0.80 * sea)
    f.light("jet", c["pink"], 0.25 + 0.75 * st["jet_burst"])
