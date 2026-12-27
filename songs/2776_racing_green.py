"""The banked concrete at Brooklands, 1930. The lower edges form a worn grey oval curling up at
the corners while a thin chalk-white line marks the top of the wall. One long British racing
green car with a cream roundel on its flank laps the banking; as the drums build it shifts up
and climbs higher along the wall, carving dark tyre smears in the concrete while soaring string
notes stream behind it like a golden-cream scarf. Before a drop it climbs tight against the top
white line. At the drop it vaults off the front corner across the roof and lands flat out, with
a rival car joining opposite so the front straight roars through banked chicanes and chequered
sprints. The second drop doubles the slipstream wake flat out."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Racing Green",
    "artist": "High Contrast",
    "bpm": 173.0,
    "seconds": 429,
}
SWATCHES = {
    "green": "#00d450",
    "deep": "#007028",
    "roundel": "#fff2cc",
    "concrete": "#5c6d7a",
    "chalk": "#e2f4ff",
    "scarf": "#ffbe38",
}
KNOBS = {
    "throttle": Knob(1.0, 0.3, 1.8),
    "banking": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "jump": Pad("fire", "roundel"),
    "scarf": Pad("hold", "scarf"),
}
TAU = 2 * np.pi


def add(rgb, tone, much, where=None):
    """Add a colour only where brightness is meaningful."""
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        m = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def _ring_u(x, z):
    """Perimeter coordinate 0..1 around the horizontal square, 0.5 at front centre (+z)."""
    a = np.arctan2(x, -z)
    return (((a / TAU) + 0.5) % 1.0 + 0.5) % 1.0


def _lag_behind(u, head_u, way=1):
    """Positive wrap-around distance behind ``head_u`` along travel direction ``way``."""
    return ((head_u - u) * way) % 1.0


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    u = _ring_u(x, z).astype(np.float32)
    corner_curl = np.clip((np.abs(x) + np.abs(z) - 1.18) / 0.82, 0.0, 1.0).astype(np.float32)
    front_weight = np.where(z > 0.25, 1.0, np.where(z > -0.25, 0.45, 0.22)).astype(np.float32)

    roof = np.flatnonzero(y > 0.80)
    # Razor-thin top-of-wall chalk line: only the highest outer strip of the upper rails
    wall_line = np.flatnonzero((y > 0.945) & (np.maximum(np.abs(x), np.abs(z)) > 0.92))
    front_all = np.flatnonzero(z > 0.30)
    posts = np.flatnonzero(at.post)
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.20))

    return {
        "hero": Hero("lead", 320, 1050),
        "score": Score(),
        "at": at,
        "x": x,
        "y": y,
        "z": z,
        "u": u,
        "corner_curl": corner_curl,
        "front_weight": front_weight,
        "grain": at.grain,
        "roof": roof,
        "u_roof": u[roof],
        "x_roof": x[roof],
        "z_roof": z[roof],
        "wall_line": wall_line,
        "u_wall": u[wall_line],
        "z_wall": z[wall_line],
        "front_all": front_all,
        "fx": x[front_all],
        "fy": y[front_all],
        "posts": posts,
        "p_front": (z[posts] > 0.25).astype(np.float32),
        "py": y[posts],
        "diag_front": diag_front,
        "clock": 0.0,
        "car_u": 0.45,
        "bank_h": 0.14,
        "scarf_len": 0.0,
        "scarf_pitch": 0.5,
        "string_glow": 0.0,
        "vault": 99.0,
        "shift_flash": 0.0,
        "kick_surge": 0.0,
        "bass": 0.0,
        "pad_cd": 0.0,
        "raging_latched": False,
    }


def _draw_car(rgb, c, st, head_u, car_y, band_h, way, power, scarf_len, scarf_pitch, second_wake=False):
    """Draw one long British racing green car with cream roundel, tyre smear, and streaming scarf."""
    u, y = st["u"], st["y"]
    lag = _lag_behind(u, head_u, way)
    dy = np.abs(y - car_y)
    in_band = np.clip((band_h - dy) * 8.5, 0.0, 1.0)
    if not np.any(in_band > 0.01):
        return

    car_len = 0.17
    body = np.clip((car_len - lag) * 34.0, 0.0, 1.0) * np.clip(lag * 80.0, 0.0, 1.0) * in_band
    roundel = np.clip((0.025 - np.abs(lag - 0.080)) * 75.0, 0.0, 1.0) * in_band
    nose = np.clip((0.020 - lag) * 70.0, 0.0, 1.0) * in_band

    # Dark tyre-black rubber smear carved out of the grey concrete behind the car
    smear = np.clip((lag - car_len) * 28.0, 0.0, 1.0) * np.clip((0.42 - lag) * 6.5, 0.0, 1.0) * in_band
    smear_idx = np.flatnonzero(smear > 0.06)
    if smear_idx.size:
        rgb[smear_idx] *= (1.0 - 0.80 * smear[smear_idx])[:, None]

    green_m = body * (1.0 - 0.92 * roundel) * power
    add(rgb, c["green"], green_m * 1.25)
    add(rgb, c["deep"], body * (1.0 - roundel) * power * 0.40)
    add(rgb, c["roundel"], (roundel * 1.20 + nose * 0.80) * power)

    if scarf_len > 0.03:
        s_lag = lag - 0.09
        in_scarf = (s_lag > 0.0) & (s_lag < scarf_len)
        if np.any(in_scarf):
            idx = np.flatnonzero(in_scarf)
            sl = s_lag[idx]
            taper = np.clip(1.0 - sl / scarf_len, 0.0, 1.0)
            flutter = 0.13 * np.sin(sl * 42.0 - st["clock"] * 6.0) + (0.10 + 0.34 * scarf_pitch) * (sl / scarf_len)
            sy = np.abs(y[idx] - np.clip(car_y[idx] + flutter, -0.95, 0.96))
            ribbon = np.clip((0.16 * (0.45 + 0.55 * taper) - sy) * 9.5, 0.0, 1.0) * taper * power
            add(rgb, c["scarf"], ribbon * 1.05, idx)
            add(rgb, c["roundel"], ribbon * ribbon * 0.40, idx)

    if second_wake:
        w_dy = np.abs(y - np.clip(car_y + 0.58, -0.9, 0.94))
        wake = np.clip((0.18 - w_dy) * 8.0, 0.0, 1.0) * np.clip((0.24 - lag) * 14.0, 0.0, 1.0) * power * 0.72
        add(rgb, c["green"], wake)


def render(f, rgb):
    st, c, k, pad = f.state, f.colour, f.knob, f.pad
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st.update(
            car_u=0.45,
            bank_h=0.14,
            scarf_len=0.0,
            string_glow=0.0,
            vault=99.0,
            shift_flash=0.0,
            kick_surge=0.0,
            bass=0.0,
            raging_latched=False,
        )

    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["vault"] += beats
    st["shift_flash"] *= np.exp(-beats / 0.42)
    st["kick_surge"] = max(ear.thump, st["kick_surge"] * np.exp(-beats / 0.55))
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    alive = 0.28 + 0.72 * min(1.0, 3.0 * f.energy)
    throttle = float(k["throttle"])
    bank_scale = float(k["banking"])

    chorus_phrase = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    if s.drop or (s.drops > 0 and chorus_phrase and s.togo > 12):
        st["raging_latched"] = True
    elif s.calm > 6.0 or (s.togo < 12 and not chorus_phrase) or (s.storm < 0.25 and s.drive < 0.35 and s.since > 24):
        st["raging_latched"] = False

    raging = st["raging_latched"] or (s.drops > 0 and (s.storm > 0.42 or s.since < 24))
    driving = (s.drive > 0.45) or raging
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4

    pre_dim = 1.0
    climbing_to_wall = (not raging) and (s.togo < 12)
    if climbing_to_wall:
        pre_dim = 0.34 + 0.66 * np.clip((s.togo - 1.5) / 10.5, 0.0, 1.0)

    if s.drop:
        st["vault"] = 0.0
        st["car_u"] = 0.375

    if pad["jump"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.55
        st["vault"] = 0.0

    gear_step = min(3, s.opened // 32)
    if raging:
        goal_bank = 0.66 if act != 1 else 0.50
    elif climbing_to_wall:
        goal_bank = 0.86
    elif driving:
        goal_bank = 0.20 + 0.15 * gear_step
    else:
        goal_bank = 0.08
    goal_bank = float(np.clip(goal_bank * bank_scale, 0.06, 0.90))
    st["bank_h"] += (goal_bank - st["bank_h"]) * (1.0 - np.exp(-beats / 2.2))

    if st["vault"] < 1.5:
        speed = 0.04
    elif raging:
        speed = (0.145 if second else 0.125) * throttle * (1.0 + 0.18 * ear.thump)
    elif driving:
        speed = (0.075 + 0.014 * gear_step) * throttle
    else:
        speed = 0.042 * throttle
    st["car_u"] = (st["car_u"] + way * beats * speed) % 1.0

    if ear.snap and driving:
        st["shift_flash"] = 1.0

    if h.note:
        st["string_glow"] = 1.0
        st["scarf_pitch"] = float(h.pitch)
    st["string_glow"] = max(st["string_glow"] * np.exp(-beats / 1.3), 0.72 * h.level if h.on else 0.0)
    if pad["scarf"].held:
        st["string_glow"] = 1.0
    want_scarf = (0.14 + 0.30 * st["string_glow"] + 0.12 * float(raging)) * min(1.3, 0.7 + 0.3 * throttle)
    if pad["scarf"].held:
        want_scarf = 0.54
    st["scarf_len"] += (want_scarf - st["scarf_len"]) * (1.0 - np.exp(-beats / 0.55))

    # =====================================================================
    # 1. WORN GREY BANKED CONCRETE RIBBON (hollow track band, NOT solid cube)
    # =====================================================================
    x, y, z, u = st["x"], st["y"], st["z"], st["u"]
    curl = st["corner_curl"]
    fw = st["front_weight"]

    if raging and act == 1:
        tilt_bank = 0.34 * x * np.sin(st["clock"] * 0.45)
        track_y = -0.94 + (0.45 + 0.95 * st["bank_h"]) * (0.36 + 0.64 * curl) + tilt_bank
    else:
        track_y = -0.94 + (0.40 + 1.08 * st["bank_h"]) * (0.35 + 0.65 * curl)
    track_y = np.clip(track_y, -0.92, 0.82)

    # Crisp concrete track ribbon: hugs track_y (width ~0.26m) + worn floor curb
    vault = st["vault"]
    vaulting = vault < 2.1
    hang_dim = 0.25 if vault < 1.1 else 1.0

    if raging and act == 2:
        lane_line = np.clip((0.09 - np.abs(y - track_y)) * 16.0, 0.0, 1.0)
        base_line = ((y < -0.88) & (z > 0.15)).astype(np.float32) * 0.65
        concrete = np.maximum(lane_line, base_line) * fw * (0.55 + 0.35 * st["bass"]) * alive
    else:
        band_w = 0.30 if raging else (0.24 if driving else 0.18)
        on_ribbon = np.clip((band_w - np.abs(y - track_y)) * 7.5, 0.0, 1.0)
        curb = ((y < -0.90) & (z > 0.0)).astype(np.float32) * 0.55
        joint = 0.72 + 0.28 * np.clip(np.cos(u * 16.0 * TAU) * 3.0, -1.0, 1.0)
        oval_amp = ((0.50 + 0.24 * st["bass"] + 0.18 * st["kick_surge"]) if raging
                    else (0.36 + 0.18 * st["bass"]) if driving
                    else 0.24) * pre_dim * hang_dim * alive
        concrete = np.maximum(on_ribbon, curb) * joint * fw * oval_amp

    add(rgb, c["concrete"], concrete)

    # =====================================================================
    # 2. RAZOR-THIN CHALK-WHITE TOP-OF-WALL LINE
    # =====================================================================
    w_front = np.where(st["z_wall"] > 0.25, 1.0, 0.35 if raging else 0.20).astype(np.float32)
    if raging and act == 3:
        cheq = (np.sin(st["u_wall"] * 24.0 * TAU - st["clock"] * 4.5) > 0).astype(np.float32)
        add(rgb, c["chalk"], cheq * w_front * (0.90 + 0.30 * ear.thump) * alive, st["wall_line"])
        add(rgb, c["green"], (1.0 - cheq) * w_front * (0.75 + 0.30 * ear.thump) * alive, st["wall_line"])
    else:
        wall_amp = ((0.62 + 0.45 * st["shift_flash"] + 0.20 * ear.thump) if raging
                    else (0.38 + 0.40 * st["shift_flash"]) if driving
                    else 0.32) * alive
        if climbing_to_wall:
            wall_amp = (0.50 + 0.35 * np.sin(st["clock"] * 3.0)) * alive * max(0.45, pre_dim)
        add(rgb, c["chalk"], w_front * wall_amp, st["wall_line"])

    # =====================================================================
    # 3. DROP EVENT: VAULTING OVER THE WALL ACROSS THE ROOF!
    # =====================================================================
    if vaulting:
        p_v = min(1.0, vault / 1.35)
        span_x = -1.10 + 2.20 * p_v
        dx_r = np.abs(st["x_roof"] - span_x)
        car_roof = np.clip((0.62 - dx_r) * 5.0, 0.0, 1.0)
        roundel_r = np.clip((0.17 - dx_r) * 11.0, 0.0, 1.0)
        roof_front = np.where(st["z_roof"] > 0.15, 1.0, 0.45).astype(np.float32)
        v_fade = np.clip(1.0 - max(0.0, vault - 1.30) / 0.75, 0.0, 1.0) * alive
        add(rgb, c["green"], car_roof * (1.0 - 0.90 * roundel_r) * roof_front * v_fade * 1.35, st["roof"])
        add(rgb, c["roundel"], roundel_r * roof_front * v_fade * 1.40, st["roof"])
        # Golden scarf streaming behind the airborne car on the roof
        trail_r = np.clip((span_x - st["x_roof"] - 0.25) * 3.5, 0.0, 1.0) * np.clip((0.85 - (span_x - st["x_roof"])) * 2.5, 0.0, 1.0)
        add(rgb, c["scarf"], trail_r * roof_front * v_fade * 0.95, st["roof"])
        if vault > 1.15:
            land = np.clip((vault - 1.15) / 0.85, 0.0, 1.0)
            wave_y = 0.95 - 2.0 * land
            band = np.clip((0.30 - np.abs(y - wave_y)) * 7.5, 0.0, 1.0) * fw
            add(rgb, c["green"], band * (1.0 - land) * 1.25 * alive)
            add(rgb, c["roundel"], band * band * (1.0 - land) * 0.60 * alive)

    # =====================================================================
    # 4. BRITISH RACING GREEN CAR(S) + CREAM ROUNDEL + TYRE SMEARS + SCARF
    # =====================================================================
    band_h = 0.24 if raging else (0.20 if driving else 0.18)
    car_pow = (1.15 + 0.22 * st["kick_surge"]) * alive if raging else (0.98 * alive * max(0.55, pre_dim))

    if not vaulting or vault > 1.15:
        _draw_car(rgb, c, st, st["car_u"], track_y, band_h, way, car_pow,
                  st["scarf_len"], st["scarf_pitch"], second_wake=False)

        if raging:
            rival_u = (st["car_u"] + 0.5) % 1.0
            rival_y = np.clip(track_y + (0.26 if act != 0 else -0.14), -0.92, 0.84)
            _draw_car(rgb, c, st, rival_u, rival_y, band_h * 0.92, way, car_pow * 0.92,
                      st["scarf_len"] * 0.80, 1.0 - st["scarf_pitch"], second_wake=second)
        elif driving and not climbing_to_wall:
            ghost_u = (st["car_u"] + 0.5) % 1.0
            _draw_car(rgb, c, st, ghost_u, track_y - 0.10, band_h * 0.72, way, car_pow * 0.50,
                      st["scarf_len"] * 0.45, st["scarf_pitch"], second_wake=False)

    # =====================================================================
    # 5. DROP HIGH-SPEED EMERALD RIBBONS & SNARE GEAR-SHIFT STREAKS
    # =====================================================================
    if raging and (not vaulting or vault > 1.15):
        n_bars = 8.0 if second else 6.0
        stripes = np.clip(np.sin(u * n_bars * TAU - st["clock"] * (4.5 if second else 3.2)) * 2.8 - 1.55, 0.0, 1.0)
        on_track = np.clip((0.36 - np.abs(y - track_y)) * 6.0, 0.0, 1.0)
        add(rgb, c["deep"], stripes * on_track * fw * (0.55 + 0.50 * st["bass"]) * alive)
        add(rgb, c["green"], stripes * on_track * fw * (0.45 + 0.50 * ear.thump) * alive)

        if st["shift_flash"] > 0.06:
            add(rgb, c["roundel"], np.full(st["diag_front"].size, st["shift_flash"] * 0.80 * alive, np.float32), st["diag_front"])

        if second and ear.thump > 0.15:
            p_wave = np.clip(np.sin(st["py"] * 6.0 - st["clock"] * 4.0) * 2.4 - 1.1, 0.0, 1.0)
            add(rgb, c["scarf"], st["p_front"] * p_wave * ear.thump * 0.75 * alive, st["posts"])

    rgb *= s.light

    # =====================================================================
    # 6. HERO OVERLAY: Soaring string scarf arc across the front banking
    # =====================================================================
    if st["string_glow"] > 0.05:
        fi = st["front_all"]
        sy_target = -0.50 + 1.25 * st["scarf_pitch"]
        arc = np.clip((0.16 - np.abs(st["fy"] - sy_target - 0.16 * np.sin(st["fx"] * 3.0 - st["clock"] * 3.5))) * 9.0, 0.0, 1.0)
        shimmer = 0.55 + 0.45 * np.sin(st["fx"] * 10.0 - st["clock"] * 5.0)
        env = st["string_glow"] * s.hero_light * alive * (0.95 if raging else 0.70)
        add(rgb, c["scarf"], arc * shimmer * env, fi)
        add(rgb, c["roundel"], arc * arc * shimmer * env * 0.42, fi)

    f.light("jump", c["roundel"], 0.3 + 0.7 * float(raging))
    f.light("scarf", c["scarf"], 0.25 + 0.75 * st["string_glow"])
