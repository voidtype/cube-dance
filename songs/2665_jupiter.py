"""The moon that's plugged into Jupiter: a broad dark planetary curve sits low in the frame with a thin
violet auroral oval glowing round its pole, while a sulphur-yellow moon swings overhead on the outside.
A fine electric-blue magnetic flux arc joins the moon down the nearest post to a bright magenta footprint
sliding along the oval beneath it, keeping the slow time of the deep sub-bass. At the drop the wire
overloads into a blazing plasma rope and three more moons catch on, each dragging its own hot spot."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jupiter", "artist": "Marcus Intalex", "bpm": 169.0, "seconds": 352}
SWATCHES = {
    "planet": "#340a6e",
    "oval": "#981eff",
    "io": "#ffe800",
    "arc": "#1858ff",
    "foot": "#ff32dc",
    "overload": "#e8d8ff",
}
KNOBS = {
    "flux": Knob(1.0, 0.2, 1.8),
    "orbit": Knob(1.0, 0.2, 2.2),
}
PADS = {
    "surge": Pad("fire", "overload"),
    "moons": Pad("hold", "io"),
}

# Exact azimuths (0..1) of the 4 vertical posts: (+x,+z)=0.125, (-x,+z)=0.375, (-x,-z)=0.625, (+x,-z)=0.875
POST_ANG = np.array([0.125, 0.375, 0.625, 0.875], np.float32)


def _paint(rgb, tone, weight, where):
    lit = np.flatnonzero(weight > 0.03)
    if not lit.size:
        return
    idx = where[lit]
    v = weight[lit]
    rgb[idx, 0] += tone[0] * v
    rgb[idx, 1] += tone[1] * v
    rgb[idx, 2] += tone[2] * v


def _wrap_dist(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    y01 = ((at.y + 1.0) * 0.5).astype(np.float32)
    around = at.around.astype(np.float32)

    # 1. Tilted polar auroral oval (lower front posts + front bottom rail)
    oval_y = (-0.98 + 0.32 * at.z).astype(np.float32)
    oval_d = np.abs(at.y - oval_y).astype(np.float32)
    oval_ring_all = np.clip((0.12 - oval_d) * 14.0, 0.0, 1.0).astype(np.float32)
    oval_idx = np.flatnonzero(oval_ring_all > 0.02)
    oval_ring = oval_ring_all[oval_idx]
    oval_ang = around[oval_idx]
    oval_fw = np.where(at.z[oval_idx] > 0.2, 1.0, np.where(at.z[oval_idx] > -0.25, 0.60, 0.32)).astype(np.float32)

    # 2. Dark planetary horizon rim just beneath the auroral oval (front/sides only)
    planet_d = (at.y - (-0.90 + 0.24 * at.z - 0.14 * (at.x * at.x))).astype(np.float32)
    planet_all = (np.clip(-planet_d * 6.0, 0.0, 1.0) * np.clip((planet_d + 0.26) * 7.0, 0.0, 1.0) * (at.z > -0.1)).astype(np.float32)
    planet_idx = np.flatnonzero(planet_all > 0.03)
    planet_w = planet_all[planet_idx]

    # 3. Upper orbital perimeter where moons swing round the outside
    orbit_y = (0.94 - 0.14 * at.z).astype(np.float32)
    orbit_d_all = np.abs(at.y - orbit_y).astype(np.float32)
    orbit_idx = np.flatnonzero(orbit_d_all < 0.22)
    orbit_shape = np.clip((0.20 - orbit_d_all[orbit_idx]) * 7.5, 0.0, 1.0).astype(np.float32)
    orbit_ang = around[orbit_idx]

    # 4. Vertical posts grouped by which of the 4 posts they belong to (for blazing fast flux tubes!)
    post_idx = np.flatnonzero(at.post)
    post_y = y01[post_idx]
    post_ang = around[post_idx]
    post_id = np.argmin(np.abs(((post_ang[:, None] - POST_ANG[None, :] + 0.5) % 1.0) - 0.5), axis=1).astype(np.int32)
    post_lane = at.lane[post_idx].astype(np.float32)
    post_fw = np.where(at.z[post_idx] > 0.2, 1.0, 0.58).astype(np.float32)

    # 5. Front top rail for Scene 2 reconnection bridge
    front_top = np.flatnonzero(cube.rails & (at.z > 0.25) & (at.y > 0.5))
    ft_x = p[front_top, 0]

    return {
        "hero": Hero("lead", 300, 950),
        "score": Score(),
        "oval_idx": oval_idx,
        "oval_ring": oval_ring,
        "oval_ang": oval_ang,
        "oval_fw": oval_fw,
        "planet_idx": planet_idx,
        "planet_w": planet_w,
        "orbit_idx": orbit_idx,
        "orbit_shape": orbit_shape,
        "orbit_ang": orbit_ang,
        "post_idx": post_idx,
        "post_y": post_y,
        "post_id": post_id,
        "post_lane": post_lane,
        "post_fw": post_fw,
        "front_top": front_top,
        "ft_x": ft_x,
        # 4 moons: Io starts near front-center (0.25)
        "angles": np.array([0.25, 0.09, 0.41, 0.74], np.float64),
        "speeds": np.array([1.0, 0.72, 1.32, -0.58], np.float64),
        "moon_on": np.array([1.0, 0.0, 0.0, 0.0], np.float32),
        "clock": 0.0,
        "overload": 0.0,
        "drop_age": 99.0,
        "bass": 0.0,
        "bolt_pos": 2.0,
        "bolt_pow": 0.0,
        "hero_age": 9.0,
        "hero_moon": 0,
        "snap_age": 9.0,
        "pad_cool": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    k_flux = f.knob["flux"]
    k_orbit = f.knob["orbit"]

    if f.discontinuity:
        st["angles"][:] = [0.25, 0.09, 0.41, 0.74]
        st["moon_on"][:] = [1.0, 0.0, 0.0, 0.0]
        st.update(overload=0.0, drop_age=99.0, bass=0.0, bolt_pos=2.0, bolt_pow=0.0, hero_age=9.0, snap_age=9.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 4.0 * f.energy) if f.energy < 0.25 else 1.0
    st["clock"] += beats * way
    st["drop_age"] += beats
    st["hero_age"] += beats
    st["snap_age"] += beats
    st["pad_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))

    pre_drop = (s.togo < 12.0 and s.since > 8.0)
    moons_held = f.pad["moons"].held

    if s.drop:
        st["drop_age"] = 0.0
        st["overload"] = 1.0
        st["bolt_pos"] = 1.0
        st["bolt_pow"] = 1.25
        st["angles"][0] = 0.25
        st["angles"][1] = 0.13
        st["angles"][2] = 0.37

    raging = (s.storm > 0.50 and s.drops > 0) or (st["drop_age"] < 16.0) or moons_held
    ov_goal = 1.0 if raging else 0.0
    if pre_drop:
        ov_goal = 0.0
    st["overload"] += (ov_goal - st["overload"]) * (1.0 - np.exp(-beats / (0.14 if ov_goal > st["overload"] else 2.2)))
    ov = float(st["overload"])

    target_moons = np.array([
        1.0,
        1.0 if (ov > 0.25 or moons_held) else 0.0,
        1.0 if (ov > 0.45 or moons_held or st["drop_age"] < 2.0) else 0.0,
        1.0 if (ov > 0.65 or moons_held or st["drop_age"] < 2.0) else 0.0,
    ], np.float32)
    st["moon_on"] += (target_moons - st["moon_on"]) * float(1.0 - np.exp(-beats / 1.4))

    base_rate = (0.018 + 0.032 * st["bass"] + 0.022 * s.drive + 0.018 * ov) * k_orbit
    if pre_drop:
        diff = ((0.25 - st["angles"][0] + 0.5) % 1.0) - 0.5
        st["angles"][0] = (st["angles"][0] + diff * min(1.0, beats * 0.25)) % 1.0
    elif moons_held:
        for m in range(4):
            st["angles"][m] = 0.25 + 0.18 * np.sin(st["clock"] * 0.18 * st["speeds"][m] + m * 1.4)
    else:
        st["angles"] = (st["angles"] + way * beats * base_rate * st["speeds"]) % 1.0

    if ear.kick and s.drive > 0.35:
        st["bolt_pos"] = 1.0
        st["bolt_pow"] = max(st["bolt_pow"], 0.85 + 0.40 * ov)
    if ear.snap and st["snap_age"] > 0.45:
        st["snap_age"] = 0.0
    if h.note and st["hero_age"] > 0.38:
        st["hero_age"] = 0.0
        st["bolt_pos"] = 1.0
        st["bolt_pow"] = 1.15
        active = [m for m in range(4) if st["moon_on"][m] > 0.3]
        st["hero_moon"] = min(active, key=lambda m: float(_wrap_dist(st["angles"][m], 0.25)))
    if f.pad["surge"].pressed and st["pad_cool"] > 0.38:
        st["pad_cool"] = 0.0
        st["bolt_pos"] = 1.0
        st["bolt_pow"] = 1.30

    st["bolt_pos"] -= beats * (1.20 + 0.55 * ov)
    st["bolt_pow"] *= float(np.exp(-beats / 1.05))

    act = s.scene % 4
    build_scale = 0.45 if pre_drop else (0.72 if s.drops == 0 else 1.0)

    # --- 1. Broad dark planetary curve low in the frame ---
    _paint(rgb, c["planet"], st["planet_w"] * (0.48 + 0.32 * st["bass"]) * build_scale * alive, st["planet_idx"])

    # --- 2. Polar auroral oval + footprints (computed ONLY on oval_idx!) ---
    oval_idx = st["oval_idx"]
    oval_ring, oval_ang, oval_fw = st["oval_ring"], st["oval_ang"], st["oval_fw"]
    w_oval = oval_ring * ((0.38 + 0.30 * st["bass"] + 0.38 * ov) * build_scale) * oval_fw
    w_foot = np.zeros(len(oval_idx), np.float32)
    w_ov_hi = np.zeros(len(oval_idx), np.float32)

    # --- 3. Orbiting sulphur-yellow moons + upper wire segments (computed ONLY on orbit_idx!) ---
    orbit_idx = st["orbit_idx"]
    orbit_shape, orbit_ang = st["orbit_shape"], st["orbit_ang"]
    w_io = np.zeros(len(orbit_idx), np.float32)
    w_top_arc = np.zeros(len(orbit_idx), np.float32)

    # --- 4. Vertical magnetic flux-tube arcs down the posts (computed ONLY on post_idx!) ---
    post_idx = st["post_idx"]
    post_y, post_id, post_lane, post_fw = st["post_y"], st["post_id"], st["post_lane"], st["post_fw"]
    post_arc = np.zeros(4, np.float32)
    post_hot = np.zeros(4, np.float32)

    for m in range(4):
        vis_m = float(st["moon_on"][m])
        if vis_m < 0.03:
            continue
        ang_m = float(st["angles"][m])
        # Nearest vertical post carries this moon's magnetic flux tube down to the polar crown!
        d_posts = _wrap_dist(POST_ANG, ang_m)
        best_p = int(np.argmin(d_posts))
        post_ang_p = float(POST_ANG[best_p])
        post_arc[best_p] = max(post_arc[best_p], vis_m * (1.0 if m == 0 else 0.88))
        if ov > 0.15 or st["bolt_pow"] > 0.15:
            post_hot[best_p] = max(post_hot[best_p], vis_m * (0.28 * ov + st["bolt_pow"]))

        # Sulphur-yellow moon dot on the upper outer perimeter
        d_orb = _wrap_dist(orbit_ang, ang_m)
        dot_r = 0.030 + 0.012 * ear.thump + (0.008 if m == 0 else 0.0)
        moon_dot = np.clip((dot_r - d_orb) / 0.014, 0.0, 1.0) * orbit_shape * vis_m
        np.maximum(w_io, moon_dot * (1.18 if m == 0 else 0.94), out=w_io)

        # Fine top lead-in wire connecting the moon to the top of its nearest post!
        span_d = float(d_posts[best_p])
        if span_d > 0.015:
            # Points lying along the short arc between ang_m and post_ang_p
            mid = (ang_m + 0.5 * (((post_ang_p - ang_m + 0.5) % 1.0) - 0.5)) % 1.0
            on_wire = (_wrap_dist(orbit_ang, mid) <= span_d * 0.52).astype(np.float32) * orbit_shape
            np.maximum(w_top_arc, on_wire * vis_m * (0.42 + 0.48 * ov) * build_scale, out=w_top_arc)

        # Scene 3: glowing sulphur orbital wake (Io plasma torus)
        if ov > 0.30 and act == 3:
            wake_d = ((ang_m - orbit_ang) % 1.0) if st["speeds"][m] > 0 else ((orbit_ang - ang_m) % 1.0)
            wake = np.clip(1.0 - wake_d / 0.15, 0.0, 1.0) * orbit_shape * (vis_m * ov * 0.55)
            np.maximum(w_io, wake, out=w_io)

        # Hot magenta footprint sliding along the polar oval directly under this moon!
        d_ov = _wrap_dist(oval_ang, ang_m)
        foot_r = 0.044 + 0.026 * ov + 0.020 * st["bass"]
        foot = np.clip((foot_r - d_ov) / 0.020, 0.0, 1.0) * oval_ring * vis_m
        np.maximum(w_foot, foot * ((0.88 + 0.45 * ov + 0.35 * ear.thump) * build_scale), out=w_foot)
        np.maximum(w_ov_hi, np.clip((foot_r * 0.38 - d_ov) / 0.012, 0.0, 1.0) * oval_ring * (vis_m * (0.35 + 0.45 * ov)), out=w_ov_hi)

    # Render the flux ropes down the active posts (fine wire in intro -> thick overloaded plasma rope in drop!)
    p_power = post_arc[post_id]
    p_hot = post_hot[post_id]
    # Lane width controls how many parallel strips of the truss carry the wire (thin 0.25 in intro -> thick 0.90 in drop!)
    lane_w = float(np.clip((0.24 + 0.62 * ov + 0.18 * st["bass"] * ov) * k_flux, 0.14, 0.98))
    in_wire = (post_lane < lane_w).astype(np.float32)
    ripple = 0.60 + 0.40 * np.sin(post_y * 13.0 + st["clock"] * (3.2 + 2.6 * ov))
    rope_val = p_power * in_wire * ripple * (0.72 + 0.52 * ov) * build_scale * post_fw
    _paint(rgb, c["arc"], rope_val * alive, post_idx)

    # Traveling plasma bolt & overload core (tight thin center strip so cobalt blue stays rich, never washed white!)
    bolt_env = np.clip((0.18 - np.abs(post_y - st["bolt_pos"])) * 8.0, 0.0, 1.0)
    drop_blaze = max(0.0, 1.0 - st["drop_age"] / 4.0) * 0.85
    core_strip = (post_lane < min(0.32, lane_w * 0.45)).astype(np.float32)
    core_val = p_hot * core_strip * (0.18 * ov + bolt_env * 0.95 + drop_blaze) * post_fw
    _paint(rgb, c["overload"], core_val * alive, post_idx)

    # Scene 1: Auroral curtains rising up the posts with sub-bass
    if ov > 0.25 and act == 1:
        curt_h = 0.15 + 0.65 * st["bass"]
        curt = np.clip((curt_h - post_y) * 6.0, 0.0, 1.0) * (post_lane > 0.55).astype(np.float32)
        _paint(rgb, c["oval"], curt * (0.75 * ov * alive) * post_fw, post_idx)

    # Snare auroral ripple racing outward along the polar oval
    if st["snap_age"] < 0.72 and s.drive > 0.3:
        sn_env = max(0.0, 1.0 - st["snap_age"] / 0.72) * (0.45 + 0.65 * ov)
        d_f = np.abs(_wrap_dist(oval_ang, 0.25) - (0.06 + 0.36 * st["snap_age"]))
        spark = np.clip((0.032 - d_f) * 38.0, 0.0, 1.0) * oval_ring * sn_env
        np.maximum(w_ov_hi, spark * 0.95, out=w_ov_hi)
        np.maximum(w_foot, spark * 0.85, out=w_foot)

    # Scene 2: Magnetic reconnection bridge sweeping across front top rail
    if ov > 0.35 and act == 2:
        bridge_pos = 1.05 * np.sin(st["clock"] * 0.75)
        d_ft = np.abs(st["ft_x"] - bridge_pos)
        _paint(rgb, c["arc"], np.clip((0.40 - d_ft) * 4.0, 0.0, 1.0) * (0.85 * ov * alive), st["front_top"])
        _paint(rgb, c["overload"], np.clip((0.12 - d_ft) * 12.0, 0.0, 1.0) * (0.85 * ov * alive), st["front_top"])

    # Paint oval, footprints, upper wires, and sulphur-yellow moons
    _paint(rgb, c["oval"], w_oval * alive, oval_idx)
    _paint(rgb, c["foot"], w_foot * alive, oval_idx)
    _paint(rgb, c["overload"], w_ov_hi * alive, oval_idx)
    _paint(rgb, c["arc"], w_top_arc * alive, orbit_idx)
    _paint(rgb, c["io"], w_io * alive, orbit_idx)

    rgb *= (1.0 - 0.25 * h.shine) * s.light

    # --- 5. Hero liquid synth: bright discharge pulse on the hero moon's post & polar footprint ---
    if st["hero_age"] < 1.6 or h.level > 0.25:
        pulse = max(float(np.exp(-st["hero_age"] / 0.55)), 0.70 * h.level)
        if pre_drop:
            pulse *= 0.50
        hm = int(st["hero_moon"])
        ang_h = float(st["angles"][hm])
        best_p = int(np.argmin(_wrap_dist(POST_ANG, ang_h)))
        h_y = 1.0 - min(1.0, st["hero_age"] / 0.70)
        p_hit = (post_id == best_p).astype(np.float32) * np.clip((0.24 - np.abs(post_y - h_y)) * 5.5, 0.0, 1.0)
        _paint(rgb, c["overload"], p_hit * (pulse * 0.90 * alive * s.hero_light), post_idx)
        _paint(rgb, c["io"], p_hit * (pulse * 0.55 * alive * s.hero_light), post_idx)
        f_hit = np.clip((0.060 - _wrap_dist(oval_ang, ang_h)) * 22.0, 0.0, 1.0) * oval_ring
        _paint(rgb, c["overload"], f_hit * (pulse * 0.85 * alive * s.hero_light), oval_idx)
