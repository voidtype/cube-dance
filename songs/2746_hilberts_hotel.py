"""Hilbert's Hotel: endless amber doorways line the edges, each holding a dark sleeper, while a lone
magenta guest rings the brass bell at the front-left reception corner. Every ring sends an n -> n+1
ripple of doors snapping open and sleepers stepping one room up the façade and around the frame.
On the drop an endless coach party arrives: guests leap to double their room numbers, every odd door
flies open, and hot magenta floods every gap from the front desk outward while the lead darts across
the front face. Later drops bring twin coach streams from both front corners and an inverted hotel."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Infinity Plus 1", "artist": "Cyantific", "bpm": 174.0, "seconds": 312}
SWATCHES = {
    "amber": "#ff8c0c",
    "brass": "#ffdc78",
    "magenta": "#ff0c94",
    "orchid": "#9b0ce0",
}
KNOBS = {
    "guests": Knob(1.0, 0.2, 1.8),
    "rooms": Knob(1.0, 0.4, 1.5),
}
PADS = {
    "bell": Pad("fire", "brass"),
    "coach": Pad("hold", "magenta"),
}
ROOMS_PER_EDGE = 4  # 48 bold doorways across the 12 edges, legible from 10 m


def _paint(rgb, tone, weight, where=None):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = w[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def _maxpaint(rgb, tone, weight, where=None):
    """Blend bright accents cleanly without clipping amber+magenta into flat white."""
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

    # Identify front corners from actual geometry
    cxyz = cube.corner_xyz.astype(np.float32)
    csign = np.sign(cxyz).astype(int)
    desk_c = int(np.argmin(np.linalg.norm(csign - np.array([-1, -1, 1]), axis=1)))
    desk2_c = int(np.argmin(np.linalg.norm(csign - np.array([1, -1, 1]), axis=1)))
    top_fl = int(np.argmin(np.linalg.norm(csign - np.array([-1, 1, 1]), axis=1)))
    top_fr = int(np.argmin(np.linalg.norm(csign - np.array([1, 1, 1]), axis=1)))

    # Distance along each edge (0..1) and corridor rank climbing from front-bottom-left desk
    abs_p = np.abs(p)
    axis = abs_p.argmin(axis=1)
    along_raw = np.take_along_axis(p, axis[:, None], axis=1)[:, 0]
    u_edge = np.clip(0.5 * (along_raw + 1.0), 0.0, 0.9999).astype(np.float32)

    sx = np.where(p[:, 0] >= 0, 1, -1)
    sy = np.where(p[:, 1] >= 0, 1, -1)
    sz = np.where(p[:, 2] >= 0, 1, -1)
    edge_order = {
        (0, -1, 1): (0, False),   # front bottom rail (left -> right)
        (1, -1, 1): (1, False),   # front left post (bottom -> top)
        (1, 1, 1): (2, False),    # front right post (bottom -> top)
        (0, 1, 1): (3, True),     # front top rail (right -> left)
        (2, -1, -1): (4, True),   # left bottom rail (front -> back)
        (2, 1, -1): (5, True),    # right bottom rail (front -> back)
        (2, -1, 1): (6, True),    # left top rail (front -> back)
        (2, 1, 1): (7, True),     # right top rail (front -> back)
        (1, -1, -1): (8, False),  # back left post (bottom -> top)
        (1, 1, -1): (9, False),   # back right post (bottom -> top)
        (0, -1, -1): (10, False), # back bottom rail
        (0, 1, -1): (11, True),   # back top rail
    }
    edge_rank = np.zeros(cube.n, np.int32)
    u_dir = u_edge.copy()
    for i in range(cube.n):
        a = int(axis[i])
        key = (0, int(sy[i]), int(sz[i])) if a == 0 else ((1, int(sx[i]), int(sz[i])) if a == 1 else (2, int(sx[i]), int(sy[i])))
        rank, flip = edge_order[key]
        edge_rank[i] = rank
        if flip:
            u_dir[i] = 1.0 - u_dir[i]

    room_f = edge_rank.astype(np.float32) * ROOMS_PER_EDGE + u_dir * ROOMS_PER_EDGE
    room_f2 = np.abs(room_f - 10.0).astype(np.float32)
    room_id = np.clip(np.floor(room_f).astype(np.int32), 0, 12 * ROOMS_PER_EDGE - 1)
    loc = (room_f - np.floor(room_f)).astype(np.float32)
    center_dist = np.abs(loc - 0.5).astype(np.float32)
    is_odd = (room_id % 2 == 1)
    is_third = (room_id % 3 != 0)

    desk_d = np.linalg.norm(cube.xyz - cxyz[desk_c], axis=1).astype(np.float32) / 2.6
    desk2_d = np.linalg.norm(cube.xyz - cxyz[desk2_c], axis=1).astype(np.float32) / 2.6
    desk_both_d = np.minimum(desk_d, desk2_d)
    desk_near = np.flatnonzero(desk_d < 0.30)
    desk2_near = np.flatnonzero(desk2_d < 0.30)

    front_mask = (p[:, 2] > 0.65)
    side_mask = (np.abs(p[:, 2]) <= 0.65)
    back_mask = (p[:, 2] < -0.65)

    # Posts split into left/right front and back for smooth alternating elevator pulses
    fpost_l = np.flatnonzero(at.post & front_mask & (p[:, 0] < 0))
    fpost_r = np.flatnonzero(at.post & front_mask & (p[:, 0] > 0))
    bpost_l = np.flatnonzero(at.post & back_mask & (p[:, 0] < 0))
    bpost_r = np.flatnonzero(at.post & back_mask & (p[:, 0] > 0))
    post_sets = [
        (fpost_l, ((p[fpost_l, 1] + 1.0) * 0.5).astype(np.float32)),
        (fpost_r, ((p[fpost_r, 1] + 1.0) * 0.5).astype(np.float32)),
        (bpost_l, ((p[bpost_l, 1] + 1.0) * 0.5).astype(np.float32)),
        (bpost_r, ((p[bpost_r, 1] + 1.0) * 0.5).astype(np.float32)),
    ]
    front_top = np.flatnonzero((p[:, 1] > 0.78) & front_mask)
    front_bot = np.flatnonzero((p[:, 1] < -0.78) & front_mask)

    front_routes = [
        cube.route(desk_c, desk2_c),
        cube.route(desk_c, top_fl),
        cube.route(desk2_c, top_fr),
        cube.route(top_fl, top_fr),
    ]

    return {
        "hero": Hero("lead", 380, 1150),
        "score": Score(),
        "p": p,
        "room_f": room_f,
        "room_f2": room_f2,
        "room_id": room_id,
        "center_dist": center_dist,
        "is_odd": is_odd,
        "is_third": is_third,
        "desk_d": desk_d,
        "desk2_d": desk2_d,
        "desk_both_d": desk_both_d,
        "desk_near": desk_near,
        "desk2_near": desk2_near,
        "front_mask": front_mask,
        "side_mask": side_mask,
        "back_mask": back_mask,
        "post_sets": post_sets,
        "front_top": front_top,
        "front_bot": front_bot,
        "front_routes": front_routes,
        "around": at.around.astype(np.float32),
        # Dynamic state
        "clock": 0.0,
        "ripples": [],   # [pos_in_rooms, speed, strength, from_right]
        "darts": [],     # [route_idx, pos, dir, age, pitch]
        "bell": 0.0,
        "bell_cd": 0.0,
        "kick": 9.0,
        "kick_side": 0,
        "snare": 9.0,
        "snare_side": 0,
        "bass": 0.0,
        "drop_wave": 99.0,
        "coach_open": 0.0,
        "dart_turn": 0,
        "beats_count": 0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)

    if f.discontinuity:
        st["ripples"].clear()
        st["darts"].clear()
        st["bell"] = st["coach_open"] = st["bass"] = 0.0
        st["kick"] = st["snare"] = 9.0
        st["drop_wave"] = 99.0

    st["clock"] += beats * way
    st["bell_cd"] = max(0.0, st["bell_cd"] - dt)
    if ear.kick and st["kick"] > 0.45:
        st["kick"] = 0.0
        st["kick_side"] = 1 - st["kick_side"]
    else:
        st["kick"] += beats
    if ear.snap and st["snare"] > 0.45:
        st["snare"] = 0.0
        st["snare_side"] = 1 - st["snare_side"]
    else:
        st["snare"] += beats
    if ear.beat:
        st["beats_count"] += 1

    # Smooth bass envelope so overall cube brightness flows rather than strobing at 4-5 Hz
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.10 if ear.rumble > st["bass"] else 0.28)))
    st["bell"] *= np.exp(-beats / 0.85)
    st["drop_wave"] += beats

    raging = (s.storm > 0.50 and s.drops > 0) or f.pad["coach"].held
    coach_goal = 1.0 if raging else 0.0
    st["coach_open"] += (coach_goal - st["coach_open"]) * (1.0 - np.exp(-beats / (0.35 if coach_goal > st["coach_open"] else 2.0)))
    coach = st["coach_open"]

    # Hold the build down cleanly in the last 8 beats before a drop
    pre_drop = (s.togo < 8.5 and s.since > 12 and not f.pad["coach"].held)
    if pre_drop:
        narrow = float(np.clip((s.togo - 0.8) / 7.5, 0.0, 1.0))
        build_dim = 0.25 + 0.75 * (narrow ** 1.35)
    else:
        build_dim = 1.0

    # Drop: endless coach party bursts out of the front desk (both front corners on drop 2+)
    if s.drop:
        st["drop_wave"] = 0.0
        st["bell"] = 1.0
        st["ripples"] = [[0.0, 10.5, 1.0, False]]
        if s.drops >= 2:
            st["ripples"].append([0.0, 10.5, 1.0, True])

    # Bell pad (rate-limited < 3/s)
    if f.pad["bell"].pressed and st["bell_cd"] <= 0.0:
        st["bell_cd"] = 0.40
        st["bell"] = 1.0
        st["ripples"] = st["ripples"][-3:] + [[0.0, 9.0, 1.0, False]]

    # Regular n -> n+1 room-shift ripples every bar (4 beats) while driving
    if ear.beat and s.drive > 0.45 and st["beats_count"] % 4 == 0 and not pre_drop:
        st["bell"] = max(st["bell"], 0.80)
        from_right = bool(s.drops >= 2 and st["beats_count"] % 8 == 4)
        st["ripples"] = st["ripples"][-3:] + [[0.0, 7.5 + 2.5 * coach, 0.90, from_right]]

    # Hero (Cyantific lead): crisp magenta guest dart racing along a front face edge
    if h.note:
        st["bell"] = max(st["bell"], 0.90)
        st["dart_turn"] = (st["dart_turn"] + 1) % 4
        route_i = st["dart_turn"] if raging else (0 if h.pitch < 0.35 else (3 if h.pitch > 0.68 else 1 + (st["dart_turn"] % 2)))
        direction = 1.0 if (st["dart_turn"] % 2 == 0) else -1.0
        st["darts"] = st["darts"][-4:] + [[route_i, 0.0 if direction > 0 else 1.0, direction, 0.0]]
        if not raging and len(st["ripples"]) < 3 and not pre_drop:
            st["ripples"].append([0.0, 7.0, 0.85, False])

    # Advance ripples along the 48 numbered rooms
    ripple_field = np.zeros(st["p"].shape[0], np.float32)
    ripple_head = np.zeros(st["p"].shape[0], np.float32)
    for rip in st["ripples"]:
        rip[0] += beats * rip[1] * (0.7 + 0.3 * k["guests"])
        rf = st["room_f2"] if rip[3] else st["room_f"]
        gap = rip[0] - rf
        head = np.clip(1.0 - np.abs(gap) / 0.85, 0.0, 1.0)
        tail = np.clip((gap + 0.35) * 3.0, 0.0, 1.0) * np.clip(1.0 - gap / 2.2, 0.0, 1.0)
        fade = float(np.clip((50.0 - rip[0]) / 10.0, 0.0, 1.0)) * rip[2]
        ripple_field = np.maximum(ripple_field, (0.55 * tail + 0.90 * head) * fade)
        ripple_head = np.maximum(ripple_head, head * fade)
    st["ripples"] = [r for r in st["ripples"] if r[0] < 52.0]

    # --- 1. THE HOTEL DOORWAYS (tight amber jambs, truly black sleepers & corridor walls) --------
    room_scale = float(k["rooms"]) * (0.65 + 0.35 * build_dim)
    door_half = float(np.clip((0.205 + 0.03 * st["bass"] * s.drive + 0.025 * coach) * room_scale, 0.13, 0.30))
    sleeper_half = 0.125 * (1.0 - 0.85 * np.clip(ripple_field, 0.0, 1.0)) * (1.0 - 0.40 * coach)
    cd = st["center_dist"]
    in_door = np.clip((door_half - cd) * 38.0, 0.0, 1.0)
    sleeper_cut = np.clip((cd - sleeper_half) * 42.0, 0.0, 1.0)
    door_mask = in_door * sleeper_cut

    act = s.scene % 4
    drop_num = s.drops
    flip_parity = bool((st["beats_count"] // 8) % 2 == 1) if (raging and act in (1, 3)) else False

    if drop_num >= 2 and act in (0, 2):
        gap_rooms = st["is_third"] if not flip_parity else ~st["is_third"]
    else:
        gap_rooms = st["is_odd"] if not flip_parity else ~st["is_odd"]

    # Front façade is always hero; side & back rooms stay dark when idle in verses/breakdown and open in drops
    calm_fade = float(np.clip(1.0 - max(0.0, s.calm - 2.0) / 7.0, 0.0, 1.0))
    if not raging:
        side_w = (0.48 * calm_fade * build_dim) if s.drive > 0.35 else 0.0
        # Back wing stays dark in verses except right where an n -> n+1 ripple passes through!
        vis_weight = np.where(st["front_mask"], 1.0, np.where(st["side_mask"], side_w, 0.0)).astype(np.float32)
        vis_ripple = np.where(st["front_mask"], 1.0, np.where(st["side_mask"], 0.72, 0.55)).astype(np.float32)
    else:
        # In the drop, front + sides open wide, back opens selectively by scene so share lit stays 42-54%
        back_w = 0.55 if act in (0, 2) else 0.40
        vis_weight = np.where(st["front_mask"], 1.0, np.where(st["side_mask"], 0.78, back_w)).astype(np.float32)
        vis_ripple = vis_weight

    # Occupied amber rooms (smooth steady brightness — no 3 Hz beat strobing!)
    occ_mask = np.where(gap_rooms, 1.0 - coach, 1.0).astype(np.float32)
    amber_base = (0.46 + 0.22 * s.drive + 0.24 * coach + 0.14 * st["bass"]) * build_dim
    stir = 0.84 + 0.16 * np.sin(st["room_id"] * 1.9 + st["clock"] * 0.9)
    _paint(rgb, c["amber"], door_mask * occ_mask * vis_weight * amber_base * stir * alive)

    # Brass doorframe flare as the n -> n+1 ripple moves sleepers along
    _maxpaint(rgb, c["brass"], in_door * ripple_field * vis_ripple * (0.72 + 0.20 * coach) * alive * build_dim)

    # --- 2. THE ENDLESS COACH PARTY (magenta pouring into open odd/gap doors in the drop) --------
    if coach > 0.02:
        d_ref = st["desk_both_d"] if drop_num >= 2 else st["desk_d"]
        flood_reach = np.clip((st["drop_wave"] * 1.85 + 0.22) - d_ref, 0.0, 1.0) if st["drop_wave"] < 2.4 else 1.0

        gap_half = float(np.clip((0.205 + 0.04 * st["bass"]) * float(k["rooms"]), 0.13, 0.29))
        gap_shape = np.clip((gap_half - cd) * 34.0, 0.0, 1.0)
        if act == 0:
            flow = 0.65 + 0.35 * np.sin(st["room_f"] * 1.15 - st["clock"] * 2.4)
        elif act == 1:
            ring = 0.5 + 0.5 * np.sin((st["p"][:, 1] * 3.4 - st["clock"] * 1.8) * np.pi)
            flow = 0.30 + 0.70 * ring
        elif act == 2:
            helix = 0.5 + 0.5 * np.sin(2.0 * np.pi * (st["around"] * 2.0 + 0.45 * st["p"][:, 1] - st["clock"] * 0.35))
            flow = 0.30 + 0.70 * helix
        else:
            wing = ((st["p"][:, 0] > 0) == ((st["beats_count"] // 2) % 2 == 0)).astype(np.float32)
            flow = 0.32 + 0.68 * wing

        mag_power = coach * min(1.5, k["guests"]) * alive * (0.78 + 0.32 * st["bass"]) * flood_reach
        mag_mask = gap_shape * gap_rooms.astype(np.float32) * vis_weight * flow
        _paint(rgb, c["magenta"], mag_mask * mag_power)
        # Orchid bass core inside the centre of each open coach doorway (zero bleed onto black walls)
        core_shape = np.clip((gap_half * 0.48 - cd) * 36.0, 0.0, 1.0)
        _paint(rgb, c["orchid"], core_shape * gap_rooms.astype(np.float32) * vis_weight * (0.52 * st["bass"] * coach * alive))

        # Crisp drop arrival ring sweeping outward from front desk (narrow, non-whiteout)
        if st["drop_wave"] < 2.0:
            behind = 0.12 + 1.05 * st["drop_wave"] - d_ref
            shell = np.clip(behind * 18.0, 0.0, 1.0) * np.clip(1.0 - behind / 0.22, 0.0, 1.0)
            fade = float(np.clip((2.0 - st["drop_wave"]) / 1.0, 0.0, 1.0))
            _maxpaint(rgb, c["brass"], shell * fade * 0.85)
            _maxpaint(rgb, c["magenta"], shell * fade * 0.95)

    # --- 3. DRUMS (spatially alternating kick & snare — zero whole-cube strobing!) ---------------
    go = s.drive * alive * build_dim
    # KICK: elevator bolt up alternating front post (plus opposite back post in drop)
    if st["kick"] < 1.25 and go > 0.10:
        bolt_y = st["kick"] * 1.15
        active_posts = [st["kick_side"], 3 - st["kick_side"]] if raging else [st["kick_side"]]
        for pi in active_posts:
            idx, py = st["post_sets"][pi]
            gap_k = bolt_y - py
            bolt = np.clip(gap_k * 16.0, 0.0, 1.0) * np.clip(1.0 - gap_k / 0.32, 0.0, 1.0)
            _maxpaint(rgb, c["brass"], bolt * (0.80 + 0.15 * coach) * go, idx)

    # SNARE: crisp magenta/brass bar sliding across ONLY the front cornice or front lobby rail
    if st["snare"] < 1.05 and go > 0.12:
        snare_env = float(np.exp(-st["snare"] / 0.42))
        target = st["front_top"] if st["snare_side"] == 0 else st["front_bot"]
        spread = 0.14 + 0.92 * min(1.0, st["snare"] * 1.9)
        bar_mask = (np.abs(st["p"][target, 0]) < spread) & (np.abs(st["p"][target, 0]) > max(0.0, spread - 0.36))
        tone_s = c["brass"] if (raging and drop_num >= 3) else c["magenta"]
        _maxpaint(rgb, tone_s, bar_mask.astype(np.float32) * snare_env * (0.85 + 0.15 * coach) * go * min(1.3, k["guests"]), target)

    # --- 4. PRE-DROP FADE & HERO LAYER (always front-facing, vivid magenta & brass) --------------
    rgb *= s.light

    # Reception desk corner: the single magenta guest & brass bell (always visible at front-bottom-left)
    bell_glow = (0.55 + 0.45 * st["bell"] + 0.25 * h.level) * max(alive, 0.24) * s.hero_light
    desk_r = 0.14 + 0.08 * st["bell"]
    desk_core = np.clip((desk_r - st["desk_d"][st["desk_near"]]) * 16.0, 0.0, 1.0)
    desk_rim = np.clip((0.045 - np.abs(st["desk_d"][st["desk_near"]] - desk_r)) * 30.0, 0.0, 1.0)
    _maxpaint(rgb, c["magenta"], desk_core * bell_glow * min(1.3, k["guests"]), st["desk_near"])
    _maxpaint(rgb, c["brass"], desk_rim * (0.45 + 0.65 * st["bell"]) * max(alive, 0.22) * s.hero_light, st["desk_near"])

    # Second front corner joins as twin bell in drops 2+
    if drop_num >= 2 and coach > 0.2:
        d2_core = np.clip((desk_r - st["desk2_d"][st["desk2_near"]]) * 16.0, 0.0, 1.0)
        _maxpaint(rgb, c["magenta"], d2_core * bell_glow * coach * min(1.3, k["guests"]), st["desk2_near"])

    # Ripple's magenta guest head climbing the corridors
    if ripple_head.max() > 0.01:
        _maxpaint(rgb, c["magenta"], ripple_head * vis_ripple * 0.90 * min(1.3, k["guests"]) * alive * s.hero_light)

    # Hero darts: each lead note shoots a crisp magenta+brass guest dart along the front face
    next_darts = []
    for dart in st["darts"]:
        dart[3] += beats
        dart[1] += dart[2] * beats * (1.15 + 0.50 * coach)
        if dart[3] < 2.2 and -0.25 <= dart[1] <= 1.25:
            next_darts.append(dart)
            idx, along = st["front_routes"][dart[0]]
            gap_d = (along - dart[1]) * dart[2]
            head = np.clip((0.095 - np.abs(gap_d)) * 24.0, 0.0, 1.0)
            tail = np.clip(1.0 + gap_d / 0.30, 0.0, 1.0) * (gap_d < -0.04) * 0.55
            fade = float(np.clip((2.2 - dart[3]) / 0.9, 0.0, 1.0)) * max(alive, 0.25) * s.hero_light
            _maxpaint(rgb, c["brass"], head * 0.95 * fade, idx)
            _maxpaint(rgb, c["magenta"], (head * 0.55 + tail) * fade * min(1.3, k["guests"]), idx)
    st["darts"] = next_darts

    f.light("bell", c["brass"], 0.25 + 0.75 * st["bell"])
    f.light("coach", c["magenta"], 0.20 + 0.80 * coach)
