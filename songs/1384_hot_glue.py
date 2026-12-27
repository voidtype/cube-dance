"""A hot glue gun with a shaky hand: fat molten amber beads are pressed onto the corners and every move away
drags hair-thin shimmering strings behind, bearding the front edges. Before a drop the gun trembles tight
on the top front corners. At the drop the trigger is pulled and held: thick burnt-honey ropes flood down
the posts, then set cool cloudy-white from the bottom up, trapping each glowing snare mid-step."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hot Glue", "artist": "Neonlight/Mefjus", "bpm": 172.0, "seconds": 340}
SWATCHES = {
    "nozzle": "#fff0b8",
    "amber": "#ff7a00",
    "honey": "#c82c00",
    "string": "#ffb840",
    "cloudy": "#c4d6ec",
}
KNOBS = {
    "flow": Knob(1.0, 0.2, 1.8),
    "set": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "squeeze": Pad("hold", "amber"),
    "cool": Pad("fire", "cloudy"),
}


def _paint(rgb, tone, weight, where=None):
    lit = np.flatnonzero(weight > 0.025)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    v = weight[lit]
    rgb[idx, 0] += tone[0] * v
    rgb[idx, 1] += tone[1] * v
    rgb[idx, 2] += tone[2] * v


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    y01 = ((at.y + 1.0) * 0.5).astype(np.float32)
    c_xyz = cube.corner_xyz.astype(np.float32)
    c_near = []
    for k in range(8):
        d = np.linalg.norm(p - c_xyz[k], axis=1).astype(np.float32)
        idx = np.flatnonzero(d < 0.72)
        c_near.append((idx, d[idx]))
    front_corners = [k for k in range(8) if c_xyz[k, 2] > 0]
    top_front_corners = [k for k in range(8) if c_xyz[k, 2] > 0 and c_xyz[k, 1] > 0]
    routes = {}
    for a in range(8):
        for bit in (1, 2, 4):
            b = a ^ bit
            idx, prog = cube.route(a, b)
            routes[(a, b)] = (idx, prog.astype(np.float32), at.lane[idx].astype(np.float32), at.grain[idx].astype(np.float32))
    posts = np.flatnonzero(at.post)
    post_y = y01[posts]
    post_z = at.z[posts].astype(np.float32)
    post_lane = at.lane[posts].astype(np.float32)
    post_front = np.where(post_z > 0.2, 1.0, 0.58).astype(np.float32)
    front_rails = np.flatnonzero(cube.rails & (at.z > 0.25))
    front_bot = np.flatnonzero(cube.rails & (at.z > 0.25) & (at.y < -0.5))
    front_top = np.flatnonzero(cube.rails & (at.z > 0.25) & (at.y > 0.5))
    return {
        "hero": Hero("stab", 260, 620),
        "score": Score(),
        "at": at,
        "p": p,
        "y01": y01,
        "c_near": c_near,
        "front_corners": front_corners,
        "top_front_corners": top_front_corners,
        "routes": routes,
        "posts": posts,
        "post_y": post_y,
        "post_lane": post_lane,
        "post_front": post_front,
        "front_rails": front_rails,
        "front_bot": front_bot,
        "front_top": front_top,
        "clock": 0.0,
        "nozzle_a": top_front_corners[0],
        "nozzle_b": top_front_corners[1],
        "nozzle_u": 0.0,
        "beads": np.zeros(8, np.float32),
        "bead_heat": np.zeros(8, np.float32),
        "strands": {},
        "flood": 0.0,
        "drop_age": 99.0,
        "set_h": 0.0,
        "drips": [],
        "frozen": [],
        "whip_age": 9.0,
        "whip_side": 1.0,
        "bass": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "cool_flash": 0.0,
        "pad_cool": 9.0,
    }


def _pick_next_corner(cur, front_corners, rng):
    nbrs = [cur ^ bit for bit in (1, 2, 4)]
    front_nbrs = [n for n in nbrs if n in front_corners]
    if front_nbrs and rng.random() < 0.80:
        return int(front_nbrs[int(rng.integers(len(front_nbrs)))])
    return int(nbrs[int(rng.integers(len(nbrs)))])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    rng = f.cube.rng
    k_flow = f.knob["flow"]
    k_set = f.knob["set"]

    if f.discontinuity:
        st["beads"][:] = 0.0
        st["bead_heat"][:] = 0.0
        st["strands"].clear()
        st["drips"].clear()
        st["frozen"].clear()
        st.update(flood=0.0, drop_age=99.0, set_h=0.0, whip_age=9.0, bass=0.0, kick_age=9.0, snap_age=9.0, cool_flash=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 4.0 * f.energy) if f.energy < 0.25 else 1.0
    st["clock"] += beats * way
    st["drop_age"] += beats
    st["whip_age"] += beats
    st["kick_age"] += beats
    st["snap_age"] += beats
    st["pad_cool"] += dt
    st["cool_flash"] *= float(np.exp(-beats / 1.4))
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = (s.togo < 8.0 and s.since > 8.0)
    squeeze_held = f.pad["squeeze"].held

    if s.drop:
        st["drop_age"] = 0.0
        st["flood"] = 1.0
        st["set_h"] = 0.0
        st["drips"] = [[1.0, 0.72, 0.26], [0.68, 0.62, 0.22]]
        for k in st["top_front_corners"]:
            st["beads"][k] = 1.0
            st["bead_heat"][k] = 1.0

    raging = (s.storm > 0.50 and s.drops > 0) or (st["drop_age"] < 12.0) or squeeze_held
    flood_goal = 1.0 if raging else (0.18 * s.drive if (s.drive > 0.55 and not pre_drop and s.drops > 0) else 0.0)
    if pre_drop:
        flood_goal = 0.0
    st["flood"] += (flood_goal - st["flood"]) * (1.0 - np.exp(-beats / (0.12 if flood_goal > st["flood"] else 1.8)))
    flood = float(st["flood"])

    if f.pad["cool"].pressed and st["pad_cool"] > 0.40:
        st["pad_cool"] = 0.0
        st["cool_flash"] = 1.0
        st["frozen"] = st["frozen"][-2:] + [[max(0.28, st["set_h"]), 0.0, 1.15]]

    # --- Shaky glue gun nozzle moving corner-to-corner ---
    move_speed = (0.20 + 0.36 * s.drive + 0.28 * flood) * k_flow
    if pre_drop:
        move_speed = 0.52
    st["nozzle_u"] += beats * move_speed
    if st["nozzle_u"] >= 1.0:
        st["nozzle_u"] %= 1.0
        a, b = st["nozzle_a"], st["nozzle_b"]
        edge_key = (min(a, b), max(a, b))
        st["strands"][edge_key] = min(1.0, st["strands"].get(edge_key, 0.0) + 0.65)
        st["beads"][b] = min(1.0, st["beads"][b] + 0.70)
        st["bead_heat"][b] = 1.0
        st["nozzle_a"] = b
        st["nozzle_b"] = _pick_next_corner(b, st["front_corners"], rng)

    st["beads"] *= float(np.exp(-beats / 30.0))
    st["bead_heat"] *= float(np.exp(-beats / 4.8))
    for ek in list(st["strands"].keys()):
        st["strands"][ek] *= float(np.exp(-beats / 28.0))
        if st["strands"][ek] < 0.04:
            del st["strands"][ek]

    if ear.kick:
        st["kick_age"] = 0.0
        if flood > 0.25:
            st["drips"] = st["drips"][-3:] + [[1.05, (0.60 + 0.48 * st["bass"]) * k_flow, 0.16 + 0.12 * st["bass"]]]
        else:
            k = st["nozzle_b"]
            st["beads"][k] = min(1.0, st["beads"][k] + 0.58)
            st["bead_heat"][k] = 1.0

    # Solidification rising from floor up across each 32-beat phrase
    if flood > 0.25:
        cycle = (st["drop_age"] % 32.0) / 32.0
        target_set = np.clip((cycle * 0.88 + 0.10) * k_set, 0.0, 0.84)
        if st["drop_age"] < 2.8:
            target_set = 0.06
        st["set_h"] += (target_set - st["set_h"]) * (1.0 - np.exp(-beats / 2.0))
    else:
        st["set_h"] *= float(np.exp(-beats / 4.0))
    set_h = float(np.clip(st["set_h"] + 0.35 * st["cool_flash"], 0.0, 0.88))

    if ear.snap and st["snap_age"] > 0.42:
        st["snap_age"] = 0.0
        if flood > 0.25:
            # Caught right inside or just at the cloudy setting line!
            catch_y = float(np.clip(set_h * 0.85 + rng.uniform(-0.10, 0.14), 0.16, 0.82))
            st["frozen"] = st["frozen"][-2:] + [[catch_y, 0.0, 1.0]]
        else:
            a = st["front_corners"][int(rng.integers(len(st["front_corners"])))]
            b = _pick_next_corner(a, st["front_corners"], rng)
            st["strands"][(min(a, b), max(a, b))] = 1.0

    if h.note and st["whip_age"] > 0.38:
        st["whip_age"] = 0.0
        st["whip_side"] = -st["whip_side"]

    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    build_dim = 0.42 if pre_drop else (0.72 if (s.drops == 0 and s.drive < 0.5) else 1.0)

    # --- 1. Corner molten amber beads ---
    for k in range(8):
        b_amt = float(st["beads"][k])
        if b_amt < 0.04:
            continue
        idx, d = st["c_near"][k]
        rad = (0.14 + 0.24 * b_amt + 0.06 * ear.thump) * (1.12 if flood > 0.3 else 1.0)
        blob = np.clip((rad - d) * 14.0, 0.0, 1.0)
        heat = float(st["bead_heat"][k])
        gain = (0.70 + 0.30 * heat) * build_dim * alive
        _paint(rgb, c["honey"], blob * (0.55 * gain * (1.0 - heat)), idx)
        _paint(rgb, c["amber"], blob * (0.90 * gain), idx)
        _paint(rgb, c["nozzle"], blob * (heat * 0.55 * gain), idx)

    # --- 2. Hair-thin bearded glue strings dragged along the edges ---
    if st["strands"] and (flood < 0.85 or act == 1):
        shimmer = 0.68 + 0.32 * np.sin(st["clock"] * 4.5)
        str_scale = (0.95 if flood < 0.4 else 0.58) * build_dim * alive
        lane_cut = 0.42 if (s.drive > 0.45 and not pre_drop) else 0.32
        for (a, b), amt in st["strands"].items():
            idx, prog, lane, grain = st["routes"][(a, b)]
            beard = ((lane < lane_cut) & (grain > 0.36)).astype(np.float32)
            wisp = beard * (0.48 + 0.52 * np.sin(prog * 18.0 + st["clock"] * 2.4)) * amt * shimmer * str_scale
            _paint(rgb, c["string"], wisp * 0.92, idx)

    # Active hair string trailing behind the shaky nozzle
    idx_n, prog_n, lane_n, _ = st["routes"][(st["nozzle_a"], st["nozzle_b"])]
    shake = 0.055 * np.sin(st["clock"] * 19.0) + 0.03 * np.sin(st["clock"] * 31.0)
    u_tip = float(np.clip(st["nozzle_u"] + shake, 0.02, 0.98))
    behind = (prog_n <= u_tip) & (lane_n < 0.40)
    tail = behind.astype(np.float32) * np.clip(1.0 - (u_tip - prog_n) * 1.05, 0.30, 1.0)
    tip = np.clip((0.085 - np.abs(prog_n - u_tip)) * 18.0, 0.0, 1.0)
    _paint(rgb, c["string"], tail * (0.80 * build_dim * alive), idx_n)
    _paint(rgb, c["amber"], tip * (0.95 * alive), idx_n)
    _paint(rgb, c["nozzle"], np.clip((0.040 - np.abs(prog_n - u_tip)) * 32.0, 0.0, 1.0) * (1.10 * alive), idx_n)

    # --- 3. THE DROP: Deep honey ropes pouring down the posts + cool cloudy set front ---
    if flood > 0.03:
        posts = st["posts"]
        py = st["post_y"]
        plane = st["post_lane"]
        pfw = st["post_front"]
        pour_front = 1.0 - min(1.0, st["drop_age"] / 3.0) if st["drop_age"] < 3.8 else 0.0
        rope_select = 0.44 + 0.28 * st["bass"] * k_flow + (0.20 if st["drop_age"] < 6.0 else 0.0)
        in_rope = (plane < min(0.95, rope_select)).astype(np.float32)
        flow_wave = 0.48 + 0.52 * np.sin(py * 13.0 + st["clock"] * (2.6 * k_flow) + plane * 6.28)
        poured = np.clip((py - pour_front + 0.06) * 14.0, 0.0, 1.0)
        rope_mask = in_rope * poured * (0.45 + 0.55 * flow_wave) * flood * pfw

        is_set = np.clip((set_h - py) * 12.0, 0.0, 1.0)
        is_molten = 1.0 - is_set
        rim_front = np.clip((0.055 - np.abs(py - set_h)) * 22.0, 0.0, 1.0) * flood * pfw

        # Rich burnt-honey orange ropes above the set line (distinct from pale cloudy below!)
        _paint(rgb, c["honey"], rope_mask * is_molten * 0.90 * alive, posts)
        _paint(rgb, c["amber"], rope_mask * is_molten * (0.38 + 0.52 * st["bass"]) * alive, posts)
        # Cooled translucent milky-blue-white set glue climbing from the floor!
        cloudy_body = in_rope * is_set * (0.64 + 0.34 * st["cool_flash"]) * flood * pfw
        _paint(rgb, c["cloudy"], np.maximum(cloudy_body, rim_front * 0.90) * alive, posts)

        # Heavy molten globs dripping down the ropes on kicks
        for dr in st["drips"]:
            dr[0] -= beats * dr[1]
            blob = np.clip((dr[2] - np.abs(py - dr[0])) / (dr[2] * 0.55), 0.0, 1.0) * pfw * flood
            hot_part = blob * (1.0 - 0.68 * is_set)
            _paint(rgb, c["amber"], hot_part * 0.95 * alive, posts)
            _paint(rgb, c["nozzle"], np.clip((0.048 - np.abs(py - dr[0])) * 24.0, 0.0, 1.0) * pfw * flood * 0.85 * alive, posts)
        st["drips"] = [dr for dr in st["drips"] if dr[0] > -0.15]

        # Puddle on front bottom rail (turns cloudy as glue sets)
        fb = st["front_bot"]
        px_b = st["p"][fb, 0]
        puddle = np.clip(0.50 + 0.50 * np.sin(px_b * 3.8 - st["clock"] * 1.5), 0.0, 1.0) * flood
        if set_h > 0.24:
            _paint(rgb, c["cloudy"], puddle * 0.66 * alive, fb)
        else:
            _paint(rgb, c["amber"], puddle * 0.85 * alive, fb)

        # Second drop & scenes 1/3: molten festoon blobs sweeping top & bottom front rails
        if act in (1, 3) or second:
            ft = st["front_top"]
            px_t = st["p"][ft, 0]
            scan = 1.15 * np.sin(st["clock"] * (0.90 if not second else 1.45))
            d_t = np.abs(px_t - scan)
            bead_t = np.clip((0.36 - d_t) * 4.5, 0.0, 1.0) * flood
            _paint(rgb, c["amber"], bead_t * 0.95 * alive, ft)
            _paint(rgb, c["nozzle"], np.clip((0.11 - d_t) * 12.0, 0.0, 1.0) * flood * 0.90 * alive, ft)
            if second:
                # Second drop: counter-sweeping molten amber festoon on top & hot drips across bottom
                festoon = np.clip(np.sin(px_t * 4.5 + st["clock"] * 2.2) * 0.8 + 0.2, 0.0, 1.0) * flood
                _paint(rgb, c["honey"], festoon * 0.75 * alive, ft)
                d_b2 = np.abs(px_b + scan)
                _paint(rgb, c["amber"], np.clip((0.26 - d_b2) * 6.0, 0.0, 1.0) * flood * 0.95 * alive, fb)

        # Caught snares: vivid glowing amber-white rings frozen inside the cool cloudy lower glue!
        for fr in st["frozen"]:
            fr[1] += beats
            fade = max(0.0, 1.0 - fr[1] / 2.6) * fr[2]
            band = np.clip((0.080 - np.abs(py - fr[0])) * 18.0, 0.0, 1.0) * fade * pfw
            halo = np.clip((0.15 - np.abs(py - fr[0])) * 11.0, 0.0, 1.0) * (1.0 - band) * fade * pfw
            # Clear cloudy under the caught snare so the molten amber ring pops inside the set glue!
            rgb[posts] *= (1.0 - 0.65 * band)[:, None]
            _paint(rgb, c["amber"], band * 1.15 * alive, posts)
            _paint(rgb, c["nozzle"], np.clip((0.042 - np.abs(py - fr[0])) * 28.0, 0.0, 1.0) * fade * pfw * 0.95 * alive, posts)
            _paint(rgb, c["cloudy"], halo * 0.85 * alive, posts)
        st["frozen"] = [fr for fr in st["frozen"] if fr[1] < 2.6]

    rgb *= (1.0 - 0.28 * h.shine) * s.light

    # --- 4. Hero neuro-stab: molten amber-white whip snapping across the front rails ---
    if st["whip_age"] < 1.8 or h.level > 0.25:
        pulse = max(float(np.exp(-st["whip_age"] / 0.55)), 0.72 * h.level)
        if pre_drop:
            pulse *= 0.50
        fr = st["front_rails"]
        px = st["p"][fr, 0] * st["whip_side"]
        front_pos = -1.25 + 2.50 * min(1.0, st["whip_age"] / 0.65)
        whip = np.clip((0.28 - np.abs(px - front_pos)) * 6.0, 0.0, 1.0) * pulse * alive * s.hero_light
        core = np.clip((0.09 - np.abs(px - front_pos)) * 16.0, 0.0, 1.0) * pulse * alive * s.hero_light
        _paint(rgb, c["amber"], whip * 0.92, fr)
        _paint(rgb, c["nozzle"], core * 0.95, fr)
