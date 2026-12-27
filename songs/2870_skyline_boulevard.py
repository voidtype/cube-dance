"""A midnight ridge drive overlooking a lit valley. On the front bottom rail a distant violet and
gold valley grid glitters beneath a dark twilight ridge, while two ruby-magenta tail-light dots
wind down the front posts in lazy switchbacks and every liquid synth note flicks a pale rose-gold
reflector stud along the guardrail. Before a drop ridge fog narrows the view down to one steady
pair of ruby-magenta brake lights. At the drop the car clears the brow: twin magenta and electric
indigo freeway lanes rush outward across the front face, stepped violet skyline towers climb the
posts on the bass, and rose-pink overpass gantries whip overhead on snares. Later drops bank
through tilted switchback curves and flip into a mirrored rain-slick boulevard."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Skyline Boulevard",
    "artist": "Technicolour",
    "bpm": 177.0,
    "seconds": 374,
}
SWATCHES = {
    "indigo": "#3220ff",
    "violet": "#9e1cff",
    "magenta": "#ff127c",
    "rose": "#ff88c4",
    "gold": "#ff9e36",
}
KNOBS = {
    "skyline": Knob(1.0, 0.2, 1.6),
    "speed": Knob(1.0, 0.3, 2.0),
}
PADS = {
    "gantry": Pad("fire", "rose"),
    "brake": Pad("hold", "magenta"),
}
TAU = 2 * np.pi


def add(rgb, tone, much, where=None):
    """Add a colour only where brightness is meaningful."""
    lit = np.flatnonzero(much > 0.010)
    if lit.size:
        idx = lit if where is None else where[lit]
        m = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    floor = np.flatnonzero(y < -0.78)
    roof = np.flatnonzero(y > 0.78)
    posts = np.flatnonzero(at.post)
    front_all = np.flatnonzero(z > 0.30)
    front_floor = np.flatnonzero((y < -0.78) & (z > 0.30))
    front_roof = np.flatnonzero((y > 0.78) & (z > 0.30))
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.20))

    post_h = np.clip((y[posts] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    post_id = np.where(z[posts] > 0, np.where(x[posts] < 0, 0, 1), np.where(x[posts] > 0, 2, 3))
    post_front = (z[posts] > 0.25).astype(np.float32)
    post_outer = (np.abs(x[posts]) + np.abs(z[posts]) > 1.82).astype(np.float32)

    floor_dist = np.abs(x[floor]) + np.clip(1.0 - z[floor], 0.0, 2.0) * 0.65
    front_weight = np.where(z > 0.25, 1.0, np.where(z > -0.25, 0.38, 0.0)).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 1200),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain,
        "front_weight": front_weight,
        "floor": floor,
        "floor_dist": floor_dist.astype(np.float32),
        "floor_front": (z[floor] > 0.25).astype(np.float32),
        "floor_side": ((z[floor] <= 0.25) & (z[floor] > -0.45)).astype(np.float32),
        "floor_grain": at.grain[floor],
        "roof": roof,
        "roof_x": x[roof],
        "roof_front": (z[roof] > 0.25).astype(np.float32),
        "roof_side": ((z[roof] <= 0.25) & (z[roof] > -0.40)).astype(np.float32),
        "posts": posts,
        "post_h": post_h,
        "post_id": post_id,
        "post_front": post_front,
        "post_outer": post_outer,
        "front_all": front_all,
        "fx": x[front_all],
        "fy": y[front_all],
        "front_floor": front_floor,
        "ffx": x[front_floor],
        "front_roof": front_roof,
        "frx": x[front_roof],
        "diag_front": diag_front,
        # State
        "clock": 0.0,
        "road_pos": 0.0,
        "gantries": [],
        "studs": [],
        "crest_age": 99.0,
        "bass": 0.0,
        "rms_fast": 0.0,
        "rms_slow": 0.14,
        "rms_peak": 0.26,
        "open_state": 0.0,
        "open_count": 0,
        "was_open": False,
        "pad_cd": 0.0,
        "kick_pulse": 0.0,
    }


def render(f, rgb):
    st, c, k, pad = f.state, f.colour, f.knob, f.pad
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["gantries"].clear()
        st["studs"].clear()
        st.update(
            road_pos=0.0,
            crest_age=99.0,
            bass=0.0,
            rms_fast=0.0,
            open_state=0.0,
            was_open=False,
            kick_pulse=0.0,
        )

    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["crest_age"] += beats
    st["kick_pulse"] = max(ear.thump, st["kick_pulse"] * np.exp(-beats / 0.48))
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Raw (un-auto-levelled) waveform RMS distinguishes loud drops from mid verses & quiet breakdowns
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        raw_rms = float(np.sqrt(np.mean(np.square(np.asarray(wave, np.float32)))))
    else:
        raw_rms = float(f.audio.level) * 0.25
    st["rms_fast"] += (raw_rms - st["rms_fast"]) * (1.0 - np.exp(-dt / 0.32))
    st["rms_slow"] += (raw_rms - st["rms_slow"]) * (1.0 - np.exp(-dt / 16.0))
    st["rms_peak"] = max(st["rms_fast"], st["rms_peak"] * np.exp(-dt / 240.0), 0.24)

    rel_peak = st["rms_fast"] / st["rms_peak"]
    surge = st["rms_fast"] / max(st["rms_slow"], 0.06)

    alive = 0.26 + 0.74 * min(1.0, 3.0 * f.energy)
    sky_k = float(k["skyline"])
    spd_k = float(k["speed"])

    pre_fog = pad["brake"].held or (s.togo < 8 and s.storm < 0.5)
    # Continuous loudness-driven skyline opening: stays sleek in 0.5-0.8 builds, erupts wide on 1.2+ drops!
    loud_open = float(np.clip((st["rms_fast"] - 0.175) / 0.085, 0.0, 1.0))
    if pre_fog:
        goal_open = 0.0
    elif s.drop or (s.drops > 0 and s.since < 24 and s.drive > 0.5) or (surge > 1.28 and s.drive > 0.55 and st["rms_fast"] > 0.17):
        goal_open = 1.0
    elif loud_open > 0.55 and s.drive > 0.50:
        goal_open = 1.0
    elif s.drive > 0.45 and rel_peak > 0.42:
        goal_open = 0.22 + 0.35 * loud_open
    else:
        goal_open = 0.0

    want_full = goal_open >= 0.85
    if s.drop or (want_full and not st["was_open"] and st["crest_age"] > 12.0):
        st["crest_age"] = 0.0
        st["open_count"] += 1
        st["gantries"].append([0.0, 1.05])
    st["was_open"] = want_full

    st["open_state"] += (goal_open - st["open_state"]) * (1.0 - np.exp(-beats / (0.25 if goal_open > st["open_state"] else 1.4)))
    open_v = st["open_state"]
    raging = open_v > 0.62
    later = max(s.drops, st["open_count"]) >= 2
    act = (s.scene + st["open_count"]) % 4

    fog_dim = 0.28 if pad["brake"].held else (0.35 + 0.65 * np.clip((s.togo - 1.0) / 7.0, 0.0, 1.0) if (not raging and s.togo < 8) else 1.0)

    road_speed = (1.95 if raging else (0.95 if open_v > 0.2 else 0.36)) * spd_k * (1.0 + 0.25 * ear.thump)
    st["road_pos"] += beats * road_speed * way

    if ear.snap and (raging or open_v > 0.25):
        st["gantries"].append([0.0, 0.95 if raging else 0.50])

    if pad["gantry"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.45
        st["gantries"].append([0.0, 1.05])

    if h.note:
        sx = -0.82 + 1.64 * h.pitch
        sy = -0.78 + (1.52 * h.pitch if raging else 0.45 * h.pitch)
        st["studs"] = st["studs"][-4:] + [[float(sx), float(sy), 0.0]]

    # =====================================================================
    # 1. VALLEY GRID & RUSHING MAGENTA BOULEVARD LANES
    # =====================================================================
    fd = st["floor_dist"]
    ff = st["floor_front"]
    fs = st["floor_side"]

    if open_v < 0.85:
        twinkle = 0.45 + 0.55 * np.sin(st["floor_grain"] * 45.0 + st["clock"] * 1.8)
        grid_dots = (st["floor_grain"] > 0.68).astype(np.float32)
        val_amp = (1.0 - 0.65 * open_v) * fog_dim * (ff + 0.35 * fs) * alive
        add(rgb, c["gold"], grid_dots * twinkle * 0.72 * val_amp, st["floor"])
        curb = (st["floor_grain"] < 0.40).astype(np.float32)
        add(rgb, c["indigo"], curb * 0.48 * val_amp, st["floor"])

    if open_v > 0.08:
        lanes = np.clip(np.sin(fd * (6.2 if later else 4.6) - st["road_pos"] * 2.8) * 2.4 - 0.75, 0.0, 1.0)
        f_reach = ff + 0.80 * fs * np.clip((open_v - 0.25) / 0.75, 0.0, 1.0)
        lane_amp = open_v * f_reach * (0.82 + 0.45 * st["kick_pulse"]) * alive
        add(rgb, c["magenta"], lanes * lane_amp * 1.25, st["floor"])
        dividers = np.clip(-np.sin(fd * (6.2 if later else 4.6) - st["road_pos"] * 2.8) * 2.4 - 1.20, 0.0, 1.0)
        add(rgb, c["indigo"], dividers * open_v * f_reach * (0.62 + 0.40 * st["bass"]) * alive, st["floor"])

    ffx = st["ffx"]
    tail_sep = 0.42 if not raging else (0.58 + 0.14 * st["kick_pulse"])
    brakes = np.maximum(
        np.clip((0.12 - np.abs(ffx + tail_sep)) * 16.0, 0.0, 1.0),
        np.clip((0.12 - np.abs(ffx - tail_sep)) * 16.0, 0.0, 1.0),
    )
    brake_amp = (1.15 if pre_fog else (0.82 + 0.38 * st["kick_pulse"])) * alive
    add(rgb, c["magenta"], brakes * brake_amp, st["front_floor"])

    # =====================================================================
    # 2. SWITCHBACK TAIL-LIGHTS (RIDGE) -> STEPPED SKYLINE TOWERS (DROP)
    # =====================================================================
    ph, pid, pfront, pouter = st["post_h"], st["post_id"], st["post_front"], st["post_outer"]

    if open_v < 0.72:
        sw_y = 0.88 - (st["road_pos"] * 0.15) % 0.92
        sw_y2 = 0.88 - (st["road_pos"] * 0.15 + 0.46) % 0.92
        dot1 = np.clip((0.11 - np.abs(ph - sw_y)) * 18.0, 0.0, 1.0) * (pid == 0)
        dot2 = np.clip((0.11 - np.abs(ph - sw_y2)) * 18.0, 0.0, 1.0) * (pid == 1)
        sw_amp = (1.0 - 0.80 * open_v) * fog_dim * alive * 1.05
        add(rgb, c["magenta"], (dot1 + dot2) * sw_amp, st["posts"])

    if open_v > 0.12:
        base_heights = np.array([0.62, 0.78, 0.48, 0.58], np.float32) if raging else np.array([0.30, 0.40, 0.0, 0.0], np.float32)
        if raging and act == 2:
            base_heights = np.array([0.84, 0.94, 0.68, 0.74], np.float32)
        t_h = np.clip((base_heights[pid] + (0.34 if raging else 0.14) * st["bass"] + 0.14 * st["kick_pulse"]) * sky_k, 0.0, 0.98)
        if raging and act == 3:
            h_mir = np.minimum(ph, 1.0 - ph) * 2.0
            in_tower = np.clip((t_h - h_mir) * 9.0, 0.0, 1.0)
        else:
            in_tower = np.clip((t_h - ph) * 9.0, 0.0, 1.0)

        # Bold architectural building storeys with crisp dark window slits between floors
        storeys = np.clip(np.sin(ph * (16.0 if act == 2 else 12.0) * np.pi) * 2.2 - 0.35, 0.0, 1.0)
        p_vis = np.where(pfront > 0.5, 1.0, (0.72 if raging else 0.0) * pouter)
        tw_amp = in_tower * storeys * open_v * p_vis * (0.95 + 0.45 * st["bass"]) * alive
        add(rgb, c["violet"], tw_amp * 1.15, st["posts"])
        add(rgb, c["indigo"], in_tower * (0.28 + 0.35 * storeys) * open_v * p_vis * 0.55 * alive, st["posts"])
        crown = np.clip((0.065 - np.abs(ph - t_h)) * 20.0, 0.0, 1.0) * (pid < 2) * (t_h > 0.15)
        add(rgb, c["magenta"], crown * open_v * (0.98 + 0.35 * st["kick_pulse"]) * alive, st["posts"])

    # =====================================================================
    # 3. ACT 1 SWITCHBACK BANKING PLANE & TOP TWILIGHT CREST
    # =====================================================================
    if raging and act == 1:
        yaw = 0.55 * np.sin(st["clock"] * 0.25)
        roll = 0.48 * np.cos(st["clock"] * 0.32)
        q = turned(st["xyz"], yaw=yaw, pitch=0.18, roll=roll)
        s_d = slab(q, half=0.14)
        road_cut = inside(s_d) * st["front_weight"]
        edge_cut = np.clip((0.055 - np.abs(s_d)) * 22.0, 0.0, 1.0) * st["front_weight"]
        add(rgb, c["indigo"], road_cut * open_v * 0.65 * alive)
        add(rgb, c["magenta"], edge_cut * open_v * 1.10 * alive)

    rx = st["roof_x"]
    rf = st["roof_front"]
    rs = st["roof_side"]
    if raging:
        crest = np.clip(np.sin(rx * 5.0 + st["road_pos"] * 1.8) * 2.4 - 0.75, 0.0, 1.0)
        r_vis = rf + 0.55 * rs
        add(rgb, c["violet"], crest * r_vis * (0.82 + 0.38 * ear.thump) * alive, st["roof"])
        if later or act == 3:
            mirror_lane = np.clip(np.sin(np.abs(rx) * 7.2 - st["road_pos"] * 3.0) * 2.6 - 1.05, 0.0, 1.0)
            add(rgb, c["magenta"], mirror_lane * r_vis * (0.85 + 0.38 * st["kick_pulse"]) * alive, st["roof"])
    else:
        arch = np.clip((0.55 - np.abs(rx)) * 4.0, 0.0, 1.0) * fog_dim
        add(rgb, c["indigo"], arch * rf * 0.45 * alive, st["roof"])

    # =====================================================================
    # 4. BROW-CREST DROP SWEEP & ROSE-PINK OVERPASS GANTRIES
    # =====================================================================
    crest_age = st["crest_age"]
    if crest_age < 3.0:
        wave_y = -1.0 + crest_age * 1.05
        band = np.clip((0.24 - np.abs(st["fy"] - wave_y)) * 8.5, 0.0, 1.0)
        c_env = np.exp(-crest_age / 1.25) * alive
        add(rgb, c["magenta"], band * c_env * 1.10, st["front_all"])
        add(rgb, c["violet"], band * c_env * 0.48, st["front_all"])
        add(rgb, c["rose"], np.full(st["diag_front"].size, np.exp(-crest_age / 0.50) * 0.72 * alive, np.float32), st["diag_front"])

    keep_gan = []
    for one in st["gantries"]:
        one[0] += beats
        age = one[0]
        if age < 1.5:
            keep_gan.append(one)
            strength = one[1]
            gy = 1.0 - age * 1.60
            arch_m = np.clip((0.15 - np.abs(st["fy"] - gy)) * 11.0, 0.0, 1.0)
            fade = np.exp(-age / 0.58) * strength * alive
            add(rgb, c["rose"], arch_m * fade * 0.65, st["front_all"])
            add(rgb, c["violet"], arch_m * fade * 0.55, st["front_all"])
    st["gantries"] = keep_gan[-4:]

    rgb *= s.light

    # =====================================================================
    # 5. HERO OVERLAY: Liquid synth notes flick pale rose-gold reflector studs
    # =====================================================================
    keep_studs = []
    fx, fy = st["fx"], st["fy"]
    fi = st["front_all"]
    for one in st["studs"]:
        one[2] += beats
        age = one[2]
        if age < 1.8:
            keep_studs.append(one)
            sx, sy, _ = one
            d = np.hypot(fx - sx, fy - sy)
            core = np.clip((0.16 - d) * 14.0, 0.0, 1.0)
            ring = np.clip((0.05 - np.abs(d - (0.09 + 0.26 * age))) * 24.0, 0.0, 1.0)
            env = np.exp(-age / 0.65) * s.hero_light * alive
            rgb[fi] *= (1.0 - 0.55 * core * env)[:, None]
            add(rgb, c["rose"], (core * 0.95 + ring * 0.50) * env, fi)
            add(rgb, c["gold"], ring * env * 0.45, fi)
    st["studs"] = keep_studs[-4:]

    f.light("gantry", c["rose"], 0.3 + 0.7 * open_v)
    f.light("brake", c["magenta"], 0.3 + 0.7 * float(pre_fog))
