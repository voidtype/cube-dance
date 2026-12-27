"""Noon on Rio sand with no flip-flops. The floor ring glows hot orange-gold while pairs of
footprints cross it in panicky heel-toe hops, chasing one cool blue bar of parasol shade whose
canopy hovers on the rail overhead and shuffles away whenever they get close. Each vocal hit
makes the feet hop and scorches a bright ring in the sand. Before a drop the parasol narrows and
drifts off as the floor tightens. At the drop the shade vanishes altogether: every kick slams feet
into the baile beat across the front sand, spitting tall chilli-red spark plumes up the posts
while scorching orange heat climbs the frame. The second drop doubles the stomps with blazing
midday diagonal heat across the front corners and roof."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Essa Ta Quente",
    "artist": "Chase & Status, Skrillex",
    "bpm": 175.0,
    "seconds": 166,
}
SWATCHES = {
    "sand": "#ff6a00",
    "scorch": "#ffdf88",
    "shade": "#00a2ff",
    "chilli": "#ff0e00",
    "umber": "#6e1b00",
}
KNOBS = {
    "heat": Knob(1.0, 0.3, 1.5),
    "hops": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "stomp": Pad("fire", "chilli"),
    "shade": Pad("hold", "shade"),
}
TAU = 2 * np.pi


def add(rgb, tone, much, where=None):
    """Add a colour only where brightness is meaningful."""
    lit = np.flatnonzero(much > 0.006)
    if lit.size:
        idx = lit if where is None else where[lit]
        m = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def _ring_u(x, z):
    """Perimeter coordinate 0..1 around the horizontal square, 0.5 at front centre (+z)."""
    a = np.arctan2(x, -z)
    return (((a / TAU) + 0.5) % 1.0 + 0.5) % 1.0


def _wrap_dist(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    floor = np.flatnonzero(y < -0.78)
    roof = np.flatnonzero(y > 0.78)
    posts = np.flatnonzero(at.post)
    front_all = np.flatnonzero(z > 0.35)
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.2))

    u_all = _ring_u(x, z).astype(np.float32)
    u_floor = u_all[floor]
    u_roof = u_all[roof]

    post_id = np.where(z[posts] > 0, np.where(x[posts] < 0, 0, 1), np.where(x[posts] > 0, 2, 3))
    post_h = np.clip((y[posts] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    post_front = (z[posts] > 0.2).astype(np.float32)
    post_u = np.array([0.375, 0.625, 0.875, 0.125], np.float32)

    return {
        "hero": Hero("voice", 300, 950),
        "score": Score(),
        "at": at,
        "x": x,
        "y": y,
        "z": z,
        "floor": floor,
        "u_floor": u_floor,
        "z_floor": z[floor],
        "g_floor": at.grain[floor],
        "roof": roof,
        "u_roof": u_roof,
        "z_roof": z[roof],
        "posts": posts,
        "post_id": post_id,
        "post_h": post_h,
        "post_front": post_front,
        "post_grain": at.grain[posts],
        "post_u": post_u,
        "front_all": front_all,
        "fx": x[front_all],
        "fy": y[front_all],
        "diag_front": diag_front,
        "clock": 0.0,
        "shade_u": 0.50,
        "shade_goal": 0.50,
        "shade_open": 1.0,
        "foot_u": 0.41,
        "foot_side": 1,
        "hop_phase": 0.0,
        "hop_glow": 0.0,
        "plumes": [],
        "stomps": [],
        "vocal_hits": [],
        "kick_count": 0,
        "snap_age": 9.0,
        "drop_age": 99.0,
        "pad_cd": 0.0,
        "bass": 0.0,
        "raging_latched": False,
    }


def render(f, rgb):
    st, c, k, pad = f.state, f.colour, f.knob, f.pad
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["plumes"].clear()
        st["stomps"].clear()
        st["vocal_hits"].clear()
        st.update(
            shade_u=0.50,
            shade_goal=0.50,
            shade_open=1.0,
            foot_u=0.41,
            hop_glow=0.0,
            snap_age=9.0,
            drop_age=99.0,
            bass=0.0,
            raging_latched=False,
        )

    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["drop_age"] += beats
    st["snap_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    alive = 0.26 + 0.74 * min(1.0, 3.0 * f.energy)
    heat = float(k["heat"])
    hop_rate = float(k["hops"])

    # Latch raging across the whole chorus/drop section; only drop back to shade on a real breakdown
    chorus_phrase = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    if s.drop or (s.drops > 0 and chorus_phrase and s.togo > 12):
        st["raging_latched"] = True
    elif s.calm > 6.0 or (s.togo < 12 and not chorus_phrase) or (s.storm < 0.25 and s.drive < 0.35 and s.since > 24):
        st["raging_latched"] = False

    raging = st["raging_latched"] or (s.drops > 0 and (s.storm > 0.42 or s.since < 24))
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    build_tight = (not raging) and (s.togo < 12 or ear.lift > 0.45)

    # Pre-drop tightening so the drop always opens dramatically wider
    pre_dim = 1.0
    if not raging and s.togo < 10:
        pre_dim = 0.42 + 0.58 * np.clip((s.togo - 1.5) / 8.5, 0.0, 1.0)

    # --- Drop trigger: shade blows away, all four feet slam down ---
    if s.drop:
        st["drop_age"] = 0.0
        st["shade_open"] = 0.0
        st["stomps"].append([0.42, 0.0, 1.15, False])
        st["stomps"].append([0.58, 0.0, 1.15, False])
        for pid in (0, 1, 2, 3):
            st["plumes"].append([pid, 0.0, 1.15 if pid < 2 else 0.85])

    if pad["stomp"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.40
        st["stomps"].append([0.44, 0.0, 1.10, False])
        st["stomps"].append([0.56, 0.0, 1.10, False])
        st["plumes"].append([0, 0.0, 1.10])
        st["plumes"].append([1, 0.0, 1.10])

    # --- Parasol shade logic ---
    want_shade = 1.0 if pad["shade"].held else (0.0 if raging else (0.40 if build_tight else 1.0))
    st["shade_open"] += (want_shade - st["shade_open"]) * (1.0 - np.exp(-beats / (0.30 if want_shade < st["shade_open"] else 1.8)))

    front_spots = (0.40, 0.52, 0.60, 0.43, 0.57)
    if st["shade_open"] > 0.15 and not pad["shade"].held:
        if _wrap_dist(st["foot_u"], st["shade_u"]) < 0.055 or (ear.beat and st["kick_count"] % 8 == 0):
            nxt = front_spots[(st["kick_count"] // 4 + int(st["clock"] * 0.25)) % len(front_spots)]
            if abs(nxt - st["shade_goal"]) < 0.06:
                nxt = 0.50 + (0.10 if st["shade_goal"] <= 0.50 else -0.10)
            st["shade_goal"] = nxt
    elif pad["shade"].held:
        st["shade_goal"] = 0.50
    st["shade_u"] += (st["shade_goal"] - st["shade_u"]) * (1.0 - np.exp(-beats / 0.80))

    # --- Beat & drum events ---
    if ear.kick or (ear.beat and s.drive > 0.45):
        st["kick_count"] += 1
        st["foot_side"] *= -1
        st["hop_glow"] = 1.0
        if raging:
            if act == 0:
                pid = st["kick_count"] % 2
                st["stomps"].append([st["post_u"][pid] + (0.04 if pid == 0 else -0.04), 0.0, 1.05, False])
                st["plumes"].append([pid, 0.0, 1.15])
                if second or st["kick_count"] % 2 == 0:
                    st["plumes"].append([pid + 2, 0.0, 0.72])
            elif act == 1:
                u_pos = 0.38 + 0.24 * ((st["kick_count"] % 4) / 3.0)
                st["stomps"].append([u_pos, 0.0, 1.05, False])
                st["plumes"].append([0 if u_pos < 0.5 else 1, 0.0, 1.05])
                if second:
                    st["stomps"].append([1.0 - u_pos, 0.0, 0.85, True])
            elif act == 2:
                pid = st["kick_count"] % 4
                st["stomps"].append([st["post_u"][pid], 0.0, 0.95, False])
                st["stomps"].append([0.44 if st["foot_side"] < 0 else 0.56, 0.0, 1.0, False])
                st["plumes"].append([pid, 0.0, 0.95])
                st["plumes"].append([0 if st["foot_side"] < 0 else 1, 0.0, 1.05])
            else:
                st["stomps"].append([0.43, 0.0, 1.05, False])
                st["stomps"].append([0.57, 0.0, 1.05, False])
                st["plumes"].append([0, 0.0, 1.15])
                st["plumes"].append([1, 0.0, 1.15])
                if second:
                    st["plumes"].append([2, 0.0, 0.82])
                    st["plumes"].append([3, 0.0, 0.82])
        else:
            step = (0.045 if build_tight else 0.040) * hop_rate
            diff = st["shade_u"] - st["foot_u"]
            if abs(diff) > 0.015:
                st["foot_u"] += np.sign(diff) * min(abs(diff), step)
            else:
                st["foot_u"] += st["foot_side"] * 0.028
            st["foot_u"] = float(np.clip(st["foot_u"], 0.34, 0.66))
            st["stomps"].append([st["foot_u"], 0.0, 0.65 * pre_dim, False])
            if s.drive > 0.55:
                near_p = 0 if st["foot_u"] < 0.50 else 1
                st["plumes"].append([near_p, 0.0, 0.50 * pre_dim])

    if ear.snap:
        st["snap_age"] = 0.0
        if raging:
            u_top = 0.42 if st["foot_side"] < 0 else 0.58
            st["stomps"].append([u_top, 0.0, 1.05, True])
            st["plumes"].append([1 if st["foot_side"] < 0 else 0, 0.0, 0.95])
            if second:
                st["stomps"].append([0.50, 0.0, 0.95, True])

    if h.note:
        st["hop_glow"] = 1.0
        x_hit = (0.18 + 0.65 * h.pitch) * st["foot_side"]
        y_hit = -0.50 + 1.10 * h.pitch if raging else -0.82
        st["vocal_hits"] = st["vocal_hits"][-4:] + [[float(x_hit), float(y_hit), 0.0, st["foot_side"]]]
        if not raging:
            st["foot_u"] = float(np.clip(st["foot_u"] + np.sign(st["shade_u"] - st["foot_u"] + 1e-4) * 0.032 * hop_rate, 0.35, 0.65))

    st["hop_glow"] *= np.exp(-beats / 0.50)
    st["hop_phase"] += beats * (3.2 if raging else (2.4 if build_tight else 1.6)) * hop_rate

    # =====================================================================
    # 1. SCORCHING RIO SAND FLOOR RING (rich blazing orange + crisp blue shade)
    # =====================================================================
    uf = st["u_floor"]
    zf = st["z_floor"]
    front_bias_f = np.where(zf > 0.25, 1.0, 0.48 if raging else 0.25).astype(np.float32)
    heat_wave = 0.5 + 0.5 * np.sin(uf * 14.0 * TAU - st["clock"] * 2.2 + st["g_floor"] * 2.0)

    floor_base = (0.64 + 0.24 * ear.thump + 0.18 * st["bass"]) if raging else (0.40 + 0.14 * ear.thump) * pre_dim
    sand_bright = floor_base * front_bias_f * (0.72 + 0.28 * heat_wave) * alive * min(1.25, 0.6 + 0.4 * heat)

    shade_w = (0.088 if not build_tight else 0.048) * st["shade_open"]
    if pad["shade"].held:
        shade_w = 0.12
    shade_mask_f = np.clip((shade_w - _wrap_dist(uf, st["shade_u"])) * 40.0, 0.0, 1.0) if shade_w > 0.005 else np.zeros_like(uf)

    # Keep the sand richly ORANGE-GOLD, with only a tight scorch highlight so it never washes white
    hot_core = np.clip(heat_wave * 0.65, 0.0, 0.65)
    sand_lit = sand_bright * (1.0 - 0.96 * shade_mask_f)
    add(rgb, c["sand"], sand_lit * (1.0 - 0.25 * hot_core), st["floor"])
    add(rgb, c["scorch"], sand_lit * (0.22 * hot_core), st["floor"])

    if shade_w > 0.005:
        sh_power = (0.95 + 0.15 * np.sin(st["clock"] * 1.4)) * alive * max(0.35, pre_dim)
        add(rgb, c["shade"], shade_mask_f * sh_power, st["floor"])
        canopy_w = shade_w * 1.25
        canopy_m = np.clip((canopy_w - _wrap_dist(st["u_roof"], st["shade_u"])) * 34.0, 0.0, 1.0)
        flutter = 0.76 + 0.24 * np.sin(st["u_roof"] * 34.0 + st["clock"] * 4.5)
        add(rgb, c["shade"], canopy_m * flutter * 0.95 * sh_power, st["roof"])

    # =====================================================================
    # 2. FOOTPRINTS HOPPING ON THE SAND (distinct heel-toe cutouts + hot rims)
    # =====================================================================
    if not raging:
        fu = st["foot_u"]
        stride = 0.036
        heel_u = fu - stride * 0.5
        toe_u = fu + stride * 0.5
        heel_down = 0.55 + 0.45 * np.sin(st["hop_phase"] * TAU)
        toe_down = 0.55 - 0.45 * np.sin(st["hop_phase"] * TAU)
        d_heel = _wrap_dist(uf, heel_u)
        d_toe = _wrap_dist(uf, toe_u)
        print_in = np.maximum(np.clip((0.017 - d_heel) * 85.0, 0.0, 1.0) * heel_down,
                              np.clip((0.015 - d_toe) * 85.0, 0.0, 1.0) * toe_down)
        rim = np.maximum(np.clip((0.009 - np.abs(d_heel - 0.019)) * 110.0, 0.0, 1.0) * heel_down,
                         np.clip((0.009 - np.abs(d_toe - 0.017)) * 110.0, 0.0, 1.0) * toe_down)
        rgb[st["floor"]] *= (1.0 - 0.88 * print_in)[:, None]
        add(rgb, c["umber"], print_in * 0.90 * alive, st["floor"])
        add(rgb, c["scorch"], rim * (0.85 + 0.30 * st["hop_glow"]) * alive, st["floor"])
    else:
        n_feet = 6 if second else 4
        phase_shift = (st["kick_count"] * 0.125 + 0.04 * np.sin(st["hop_phase"] * TAU)) % 1.0
        grid = ((uf * n_feet + phase_shift) % 1.0) - 0.5
        stamp = np.maximum(
            np.clip((0.085 - np.abs(grid + 0.10)) * 28.0, 0.0, 1.0),
            np.clip((0.075 - np.abs(grid - 0.09)) * 28.0, 0.0, 1.0),
        )
        core = np.maximum(
            np.clip((0.05 - np.abs(grid + 0.10)) * 40.0, 0.0, 1.0),
            np.clip((0.045 - np.abs(grid - 0.09)) * 40.0, 0.0, 1.0),
        )
        slap_amp = (0.50 + 0.55 * ear.thump) * front_bias_f * alive
        rgb[st["floor"]] *= (1.0 - 0.72 * core * ear.thump)[:, None]
        add(rgb, c["chilli"], stamp * slap_amp * 0.95, st["floor"])
        add(rgb, c["scorch"], np.clip(stamp - core, 0.0, 1.0) * slap_amp * 0.55, st["floor"])

    # =====================================================================
    # 3. STOMP SHOCKWAVES (fiery chilli rings with crisp gold rims)
    # =====================================================================
    keep_stomps = []
    for one in st["stomps"]:
        one[1] += beats
        age = one[1]
        if age < 2.0:
            keep_stomps.append(one)
            u0, _, strength, is_roof = one
            target = st["roof"] if is_roof else st["floor"]
            u_t = st["u_roof"] if is_roof else st["u_floor"]
            reach = 0.02 + 0.11 * age
            ring = np.clip((0.024 - np.abs(_wrap_dist(u_t, u0) - reach)) * 55.0, 0.0, 1.0)
            core = np.clip((0.036 - _wrap_dist(u_t, u0)) * 35.0, 0.0, 1.0) * np.exp(-age / 0.30)
            fade = np.exp(-age / 0.80) * strength * alive
            add(rgb, c["chilli"], (ring * 0.95 + core * 0.55) * fade, target)
            add(rgb, c["scorch"], (core * 0.50 + ring * 0.25) * fade, target)
    st["stomps"] = keep_stomps[-8:]

    # =====================================================================
    # 4. CHILLI-RED SPARK PLUMES SHOOTING UP THE POSTS + HEAT MIRAGE
    # =====================================================================
    ph = st["post_h"]
    pid = st["post_id"]
    pfront = st["post_front"]

    if raging or s.drive > 0.35:
        mirage_h = (0.36 + 0.56 * st["bass"] + 0.18 * ear.thump) * heat if raging else (0.16 + 0.24 * st["bass"]) * pre_dim * heat
        mirage = np.clip((mirage_h - ph) * 4.5, 0.0, 1.0)
        flicker = 0.55 + 0.45 * np.sin(ph * 18.0 - st["clock"] * 6.5 + st["post_grain"] * 4.0)
        p_weight = np.where(pfront > 0.5, 1.0, 0.50 if raging else 0.22)
        m_amp = mirage * flicker * p_weight * alive * (0.78 if raging else 0.32)
        add(rgb, c["chilli"], m_amp * (0.65 + 0.35 * ph), st["posts"])
        add(rgb, c["sand"], m_amp * (1.0 - ph) * 0.55, st["posts"])

    keep_plumes = []
    for one in st["plumes"]:
        one[1] += beats
        age = one[1]
        if age < 1.9:
            keep_plumes.append(one)
            which, _, strength = one
            on_post = (pid == which)
            tip = min(1.12, age * 1.35 * (0.75 + 0.25 * heat))
            behind = tip - ph
            head = np.clip((0.08 - np.abs(behind)) * 22.0, 0.0, 1.0)
            tail = np.clip(behind * 10.0, 0.0, 1.0) * np.clip(1.0 - behind / (0.55 * heat + 0.1), 0.0, 1.0)
            spark = 0.45 + 0.55 * (st["post_grain"] > 0.42)
            fade = np.exp(-age / 0.85) * strength * alive * on_post
            add(rgb, c["chilli"], tail * spark * fade * 1.25, st["posts"])
            add(rgb, c["sand"], head * fade * 0.70, st["posts"])
            add(rgb, c["scorch"], head * head * fade * 0.55, st["posts"])
    st["plumes"] = keep_plumes[-10:]

    # =====================================================================
    # 5. DROP ROOF BLAZE, DIAGONAL HEAT (DROP 2) & IMPACT BURST
    # =====================================================================
    if raging:
        ur = st["u_roof"]
        zr = st["z_roof"]
        front_r = np.where(zr > 0.25, 1.0, 0.45 if second else 0.28).astype(np.float32)
        ribs = np.clip(np.sin(ur * (16.0 if second else 10.0) * TAU + st["clock"] * (2.6 if act % 2 else -2.6)) * 2.2 - 0.30, 0.0, 1.0)
        roof_amp = (0.52 + 0.40 * ear.thump + 0.28 * st["bass"]) * front_r * alive * (1.15 if second else 0.90)
        if act == 3 or second:
            sun_bar = np.clip((0.15 - _wrap_dist(ur, 0.50)) * 14.0, 0.0, 1.0)
            add(rgb, c["sand"], sun_bar * (0.75 + 0.35 * ear.thump) * alive, st["roof"])
            add(rgb, c["scorch"], sun_bar * sun_bar * (0.40 + 0.25 * ear.thump) * alive, st["roof"])
        add(rgb, c["chilli"], ribs * roof_amp * 0.95, st["roof"])
        add(rgb, c["sand"], ribs * roof_amp * 0.45, st["roof"])

        # Drop 2 signature: blazing diagonal chilli sweeps across the front face
        if second:
            diag_wave = np.clip(np.sin((st["fx"] * 2.4 + st["fy"] * 1.8) - st["clock"] * 3.8) * 2.5 - 1.35, 0.0, 1.0)
            add(rgb, c["chilli"], diag_wave * (0.45 + 0.45 * ear.thump) * alive, st["front_all"])

        if st["snap_age"] < 1.1:
            snap_env = np.exp(-st["snap_age"] / 0.35) * alive
            add(rgb, c["sand"], np.full(st["diag_front"].size, snap_env * 0.85, np.float32), st["diag_front"])
            add(rgb, c["scorch"], np.full(st["diag_front"].size, snap_env * 0.45, np.float32), st["diag_front"])

        if st["drop_age"] < 3.5:
            wave_y = -1.1 + st["drop_age"] * 1.15
            band = np.clip((0.26 - np.abs(st["fy"] - wave_y)) * 8.0, 0.0, 1.0)
            burst = np.exp(-st["drop_age"] / 1.4) * alive
            add(rgb, c["chilli"], band * burst * 1.20, st["front_all"])
            add(rgb, c["sand"], band * band * burst * 0.65, st["front_all"])

    rgb *= s.light

    # =====================================================================
    # 6. HERO OVERLAY: Baile vocal hits stamp scorching heel-toe marks on front face
    # =====================================================================
    keep_voc = []
    fx, fy = st["fx"], st["fy"]
    front_idx = st["front_all"]
    for one in st["vocal_hits"]:
        one[2] += beats
        age = one[2]
        if age < 1.5:
            keep_voc.append(one)
            hx, hy, _, side = one
            d1 = np.hypot(fx - hx, fy - hy)
            d2 = np.hypot(fx - (hx + 0.16 * side), fy - (hy + 0.14))
            mark = np.maximum(np.clip((0.22 - d1) * 9.0, 0.0, 1.0), np.clip((0.18 - d2) * 9.0, 0.0, 1.0))
            env = np.exp(-age / 0.50) * s.hero_light * alive
            rgb[front_idx] *= (1.0 - 0.55 * mark * env)[:, None]
            add(rgb, c["scorch"], mark * env * 0.90, front_idx)
            add(rgb, c["chilli"], np.clip((0.32 - d1) * 6.0, 0.0, 1.0) * (1.0 - mark) * env * 0.85, front_idx)
    st["vocal_hits"] = keep_voc[-4:]

    f.light("stomp", c["chilli"], 0.3 + 0.7 * float(raging))
    f.light("shade", c["shade"], 0.25 + 0.75 * st["shade_open"])
