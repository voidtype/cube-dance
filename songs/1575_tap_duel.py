"""A tap duel up a staircase on the front of the cube: two hoofers, one in lemon and one in electric blue,
trade crisp pairs of footstep dots up eight treads. Whoever gets copied climbs a step higher and stamps
a hard bar across the frame; kick stamps the risers, snare cracks heel-toe diagonals, and bass rolls
beneath the stairs.

In the build both hoofers squeeze onto the single top tread, trading rapid taps in a narrowing spotlight.
On the drop both leap down the whole flight in wide splits, landing on every beat with twin shockwaves
across all four sides before vaulting higher. Later scenes cross their leaps in mid-air, spiral the stairs
round all four posts, and double the split ribbons on the second drop."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "1 Up", "artist": "Spor", "bpm": 173.0, "seconds": 248}
SWATCHES = {
    "lemon": "#ffe618",
    "blue": "#00a2ff",
    "spark": "#fff8d4",
    "stage": "#2a4478",
    "amber": "#ff9e18",
}
KNOBS = {
    "duel": Knob(1.0, 0.3, 1.8),
    "stride": Knob(1.0, 0.5, 2.0),
}
PADS = {
    "stamp": Pad("fire", "lemon"),
    "split": Pad("hold", "blue"),
}
STEPS = 6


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
    back = z < -0.25
    posts = at.post
    rails = cube.rails
    f_left = np.flatnonzero(posts & front & (x < 0))
    f_right = np.flatnonzero(posts & front & (x > 0))
    b_left = np.flatnonzero(posts & back & (x < 0))
    b_right = np.flatnonzero(posts & back & (x > 0))
    top_front = np.flatnonzero(rails & front_hi & (y > 0.72))
    bot_front = np.flatnonzero(rails & front_hi & (y < -0.72))
    top_all = np.flatnonzero(rails & (y > 0.72))
    bot_all = np.flatnonzero(rails & (y < -0.72))
    side_rails = np.flatnonzero(rails & (np.abs(x) > 0.72))
    diags = np.flatnonzero(cube.diagonals)
    front_idx = np.flatnonzero(front)
    post_idx = np.flatnonzero(posts)

    # Precompute 6 crisp staircase treads from -0.82 to +0.86 (6 doesn't alias with 4 or 8 beats!)
    tread_y = np.linspace(-0.82, 0.86, STEPS, dtype=np.float32)

    return {
        "hero": Hero("lead", 320, 900),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "front_hi": front_hi,
        "f_left": f_left,
        "f_right": f_right,
        "b_left": b_left,
        "b_right": b_right,
        "top_front": top_front,
        "bot_front": bot_front,
        "top_all": top_all,
        "bot_all": bot_all,
        "side_rails": side_rails,
        "diags": diags,
        "front_idx": front_idx,
        "post_idx": post_idx,
        "tread_y": tread_y,
        # Dynamic state
        "clock": 0.0,
        "step_l": 0,
        "step_b": 1,
        "y_l": float(tread_y[0]),
        "y_b": float(tread_y[1]),
        "turn": 0,  # 0 = lemon's phrase, 1 = blue's phrase
        "phrase_beats": 0,
        "tap_l": 0.0,
        "tap_b": 0.0,
        "shoe_l": 0,
        "shoe_b": 0,
        "stamp_l": 0.0,
        "stamp_b": 0.0,
        "stamp_y_l": float(tread_y[0]),
        "stamp_y_b": float(tread_y[1]),
        "leap_y": 0.9,
        "leap_hit": 0.0,
        "leap_step": STEPS - 1,
        "snare": 0.0,
        "snare_side": 0,
        "kick": 0.0,
        "bass": 0.0,
        "pad_cd": 0.0,
        "last_six": -1,
    }


def draw_shoes(rgb, col, spark, idx, coord, center, spread, width, power, active_shoe):
    """Draw a crisp pair of tap-shoe dots along one axis."""
    if power < 0.01 or idx.size == 0:
        return
    c0 = center - spread
    c1 = center + spread
    d0 = np.abs(coord - c0)
    d1 = np.abs(coord - c1)
    w0 = width * (1.25 if active_shoe == 0 else 0.85)
    w1 = width * (1.25 if active_shoe == 1 else 0.85)
    m0 = np.clip((w0 - d0) / (w0 * 0.35 + 1e-4), 0.0, 1.0) * (1.0 if active_shoe == 0 else 0.62)
    m1 = np.clip((w1 - d1) / (w1 * 0.35 + 1e-4), 0.0, 1.0) * (1.0 if active_shoe == 1 else 0.62)
    both = np.maximum(m0, m1) * power
    core = np.maximum(
        np.clip((w0 * 0.45 - d0) / (w0 * 0.25 + 1e-4), 0.0, 1.0) * (1.0 if active_shoe == 0 else 0.2),
        np.clip((w1 * 0.45 - d1) / (w1 * 0.25 + 1e-4), 0.0, 1.0) * (1.0 if active_shoe == 1 else 0.2),
    ) * power
    add(rgb, col, both, idx)
    add(rgb, spark, core * 0.85, idx)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    k_duel = float(f.knob["duel"])
    k_stride = float(f.knob["stride"])

    if f.discontinuity:
        st.update(
            step_l=0, step_b=1, y_l=float(st["tread_y"][0]), y_b=float(st["tread_y"][1]),
            turn=0, phrase_beats=0, tap_l=0.0, tap_b=0.0, stamp_l=0.0, stamp_b=0.0,
            leap_y=0.9, leap_hit=0.0, leap_step=STEPS - 1, snare=0.0, kick=0.0, bass=0.0,
        )

    alive = min(1.0, 0.20 + 3.0 * f.energy)
    st["clock"] += beats * way * k_stride
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.50)
    if ear.snap:
        st["snare"] = 1.0
        st["snare_side"] = 1 - st["snare_side"]
    else:
        st["snare"] *= np.exp(-beats / 0.48)
    st["tap_l"] *= np.exp(-beats / 0.36)
    st["tap_b"] *= np.exp(-beats / 0.36)
    st["stamp_l"] *= np.exp(-beats / 0.62)
    st["stamp_b"] *= np.exp(-beats / 0.62)
    st["leap_hit"] *= np.exp(-beats / 0.62)

    # Detect approaching drop (squeeze onto top tread) and active drop (split leaps)
    squeezing = 0.0 < s.togo < 12.0 and s.since > 6.0
    squeeze = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0)) if squeezing else 0.0
    raging = (s.storm > 0.52 and s.drops > 0) or (s.since < 28.0 and s.drops > 0)
    if s.drop:
        st["leap_step"] = STEPS - 1
        st["leap_y"] = 0.92
        st["leap_hit"] = 1.0
        st["stamp_l"] = st["stamp_b"] = 1.0
        st["stamp_y_l"] = st["stamp_y_b"] = 0.88
        st["step_l"] = st["step_b"] = STEPS - 1

    # Pad: extra double stamp (rate limited >= 0.4s so never >3/s)
    if f.pad["stamp"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.40
        st["stamp_l"] = st["stamp_b"] = 1.0
        st["stamp_y_l"], st["stamp_y_b"] = st["y_l"], st["y_b"]
        st["leap_hit"] = max(st["leap_hit"], 0.85)

    hold_split = bool(f.pad["split"].held)
    drive = s.drive
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # --- Rhythmic tap duel logic: trade phrases, climb when copied, stamp on beat ---
    six = int(st["clock"] * 4.0)
    new_six = six != st["last_six"]
    st["last_six"] = six

    if ear.beat:
        st["phrase_beats"] += 1
        if raging:
            # Leap down the 6 treads beat by beat, then vault back higher
            drop_step = 2 if (second and act == 3) else 1
            st["leap_step"] = (st["leap_step"] - drop_step) % STEPS
            st["leap_hit"] = 1.0
            st["stamp_l"] = st["stamp_b"] = 0.92
            st["stamp_y_l"] = float(st["tread_y"][st["leap_step"]])
            st["stamp_y_b"] = float(st["tread_y"][(STEPS - 1 - st["leap_step"]) if act == 1 else st["leap_step"]])
        else:
            # Trade turn every 2 beats when drive is high, every 4 beats when calm
            cadence = 2 if drive > 0.65 else 4
            if st["phrase_beats"] % cadence == 0:
                st["turn"] = 1 - st["turn"]
                if st["turn"] == 0:
                    st["step_l"] = min(STEPS - 1, st["step_l"] + 1)
                    if st["step_l"] >= STEPS - 1 and st["step_b"] >= STEPS - 1 and not squeezing:
                        st["step_l"], st["step_b"] = 0, 1
                    st["stamp_l"] = 1.0
                    st["stamp_y_l"] = float(st["tread_y"][st["step_l"]])
                else:
                    st["step_b"] = min(STEPS - 1, st["step_b"] + 1)
                    if st["step_l"] >= STEPS - 1 and st["step_b"] >= STEPS - 1 and not squeezing:
                        st["step_l"], st["step_b"] = 1, 0
                    st["stamp_b"] = 1.0
                    st["stamp_y_b"] = float(st["tread_y"][st["step_b"]])
            # Beat tap
            if st["turn"] == 0:
                st["tap_l"] = 1.0
                st["shoe_l"] = 1 - st["shoe_l"]
            else:
                st["tap_b"] = 1.0
                st["shoe_b"] = 1 - st["shoe_b"]

    # Hero notes trigger crisp shuffle-tap steps from the active hoofer (or both in squeeze/drop)
    if h.note:
        if squeezing or raging:
            st["tap_l"] = st["tap_b"] = 1.0
            st["shoe_l"] = 1 - st["shoe_l"]
            st["shoe_b"] = 1 - st["shoe_b"]
        elif st["turn"] == 0:
            st["tap_l"] = 1.0
            st["shoe_l"] = 1 - st["shoe_l"]
        else:
            st["tap_b"] = 1.0
            st["shoe_b"] = 1 - st["shoe_b"]
    elif new_six and (drive > 0.35 or squeezing) and (six % 2 == 1):
        # Offbeat syncopated tap accent when drums/hats are active
        if ear.air > 0.35 or squeezing:
            if st["turn"] == 0 or squeezing:
                st["tap_l"] = max(st["tap_l"], 0.78)
                st["shoe_l"] = 1 - st["shoe_l"]
            if st["turn"] == 1 or squeezing:
                st["tap_b"] = max(st["tap_b"], 0.78)
                st["shoe_b"] = 1 - st["shoe_b"]

    # Smooth tread positions
    if squeezing:
        goal_l = float(st["tread_y"][STEPS - 1])
        goal_b = float(st["tread_y"][STEPS - 1])
    elif raging:
        goal_l = float(st["tread_y"][st["leap_step"]])
        goal_b = float(st["tread_y"][(STEPS - 1 - st["leap_step"]) if act == 1 else st["leap_step"]])
    else:
        goal_l = float(st["tread_y"][st["step_l"]])
        goal_b = float(st["tread_y"][st["step_b"]])

    follow = 1.0 - np.exp(-beats / 0.22)
    st["y_l"] += (goal_l - st["y_l"]) * follow
    st["y_b"] += (goal_b - st["y_b"]) * follow
    st["leap_y"] += (goal_l - st["leap_y"]) * (1.0 - np.exp(-beats / 0.16))

    x, y, z = st["x"], st["y"], st["z"]
    lemon, blue, spark, stage, amber = c["lemon"], c["blue"], c["spark"], c["stage"], c["amber"]

    # Hold the build down cleanly so the drop opens wide
    build_hold = 1.0 - 0.72 * squeeze

    # --- 1. THE STAIRCASE RISERS & STAGE FLOOR ---
    # Rungs carved along the front posts (kept crisp and understated in drop so splits have dark negative space)
    max_step = max(st["step_l"], st["step_b"])
    stair_h = float(st["tread_y"][max_step]) if not raging else 1.0
    rung_phase = np.abs(((y + 0.82) / (1.68 / (STEPS - 1))) % 1.0 - 0.5)
    rung = np.clip((0.15 - rung_phase) * 16.0, 0.0, 1.0)
    post_mask = (y <= stair_h + 0.10).astype(np.float32) * rung
    front_weight = np.where(z > 0.25, 1.0, 0.22 if raging else 0.14).astype(np.float32)
    stair_level = (0.18 if raging else (0.30 + 0.42 * drive)) * alive * build_hold
    add(rgb, stage, post_mask[st["post_idx"]] * front_weight[st["post_idx"]] * stair_level, st["post_idx"])

    # Bass rumble wave along the bottom front rail (and side rails when drive is high, NOT whole-cube wash in drop)
    if drive > 0.12 and not squeezing:
        b_idx = st["bot_front"] if raging else st["bot_all"]
        wave = np.clip(np.sin(4.5 * x[b_idx] - 3.6 * st["clock"] + 2.0 * z[b_idx]) * 1.4, 0.0, 1.0)
        floor_side = np.where(z[b_idx] > 0.25, 1.0, 0.28).astype(np.float32)
        bass_bar = wave * (0.28 + 0.72 * st["bass"]) * drive * floor_side * alive * build_hold
        floor_col = lemon if st["turn"] == 0 else blue
        add(rgb, floor_col * 0.65 + stage * 0.35, bass_bar * (0.70 if raging else 0.55), b_idx)

    # --- 2. DUEL STAMPS & KICK / SNARE PATTERNS ---
    if not raging:
        # Each stamp slams a bold horizontal tread bar on the front (and side rails when drive is high)
        for stamp, sy, col in ((st["stamp_l"], st["stamp_y_l"], lemon), (st["stamp_b"], st["stamp_y_b"], blue)):
            if stamp > 0.03:
                band = np.clip((0.14 * k_duel - np.abs(y - sy)) * 18.0, 0.0, 1.0)
                scope = np.where(z > 0.25, 1.0, 0.35 * drive).astype(np.float32)
                add(rgb, col, band * stamp * scope * alive * (1.0 - 0.55 * squeeze))

        # Kick stamps a crisp bar up from the floor on the front posts + bottom front rail
        if st["kick"] > 0.04 and drive > 0.20:
            k_band = np.clip((0.26 + 0.35 * st["kick"] - (y[st["front_idx"]] + 1.0)) * 5.0, 0.0, 1.0)
            k_col = lemon if st["turn"] == 0 else blue
            add(rgb, k_col, k_band * st["kick"] * drive * 0.78 * alive * build_hold, st["front_idx"])

        # Snare heel-toe crack on front diagonal corners + top front rail
        if st["snare"] > 0.04 and drive > 0.20:
            side_sign = 1.0 if st["snare_side"] == 0 else -1.0
            d_sel = ((x[st["diags"]] * side_sign > -0.2) & (z[st["diags"]] > 0.0)).astype(np.float32)
            s_col = blue if st["turn"] == 0 else lemon
            add(rgb, s_col * 0.75 + spark * 0.25, d_sel * st["snare"] * drive * 0.95 * alive * build_hold, st["diags"])

    # --- 3. THE DROP: WIDE SPLIT LEAPS DOWN THE STAIRCASE ---
    if raging or hold_split:
        drop_power = (1.0 if hold_split else max(s.storm, 0.88 if s.since < 28.0 else 0.0)) * alive * k_duel
        # Two crisp angled split planes (Lemon leaping down-left, Blue leaping down-right) carving a sharp V/X
        # with real darkness above and below!
        spread_ang = 0.48 + 0.38 * st["leap_hit"] + 0.18 * st["bass"]
        yaw = (st["clock"] * 0.36) if act == 2 else (0.14 * np.sin(st["clock"] * 0.55))
        cy_l = float(st["y_l"]) * 1.12
        cy_b = float(st["y_b"]) * 1.12

        # Sharp, hard-edged split ribbons (thin enough to leave >50% dark negative space!)
        q_l = turned(st["xyz"], yaw=yaw, pitch=0.14, roll=spread_ang, at=(0.0, cy_l, 0.18))
        thick = 0.105 + 0.045 * st["leap_hit"] + (0.025 if second else 0.0)
        split_l = inside(slab(q_l, thick), edge=0.02)

        q_b = turned(st["xyz"], yaw=-yaw, pitch=-0.14, roll=-spread_ang, at=(0.0, cy_b, 0.18))
        split_b = inside(slab(q_b, thick), edge=0.02)

        face_bias = np.where(z > 0.15, 1.0, 0.65 if (second or act >= 2) else 0.45).astype(np.float32)
        overlap = split_l * split_b
        add(rgb, lemon, split_l * (1.0 - 0.65 * overlap) * face_bias * (0.82 + 0.30 * st["leap_hit"]) * drop_power)
        add(rgb, blue, split_b * (1.0 - 0.65 * overlap) * face_bias * (0.82 + 0.30 * st["leap_hit"]) * drop_power)
        add(rgb, spark, overlap * (0.95 + 0.40 * st["leap_hit"]) * drop_power)

        # Crisp horizontal landing tread bar at the current step height (front + sides, dark elsewhere)
        if st["leap_hit"] > 0.04:
            land_h = st["leap_y"]
            band = np.clip((0.125 + 0.065 * st["leap_hit"] - np.abs(y - land_h)) * 18.0, 0.0, 1.0)
            swap = (ear.beats % 2 == 1) and (act in (1, 3))
            left_m = (x < 0.04) if not swap else (x > -0.04)
            right_m = (x > -0.04) if not swap else (x < 0.04)
            add(rgb, lemon, band * left_m * face_bias * st["leap_hit"] * 0.95 * drop_power)
            add(rgb, blue, band * right_m * face_bias * st["leap_hit"] * 0.95 * drop_power)

        # Snare heel-crack on front diagonal corners only (keeps rear dark & snappy)
        if st["snare"] > 0.05:
            side_sign = 1.0 if st["snare_side"] == 0 else -1.0
            d_sel = ((z[st["diags"]] > 0.15) & ((x[st["diags"]] * side_sign > -0.1) | (act == 3))).astype(np.float32)
            add(rgb, spark * 0.7 + amber * 0.3, d_sel * st["snare"] * 0.95 * drop_power, st["diags"])

        # Scene 3 / Second drop: vault bar on top front rail only (crisp lemon/blue split)
        if act == 3 or (second and s.since < 8.0):
            vault = (0.35 + 0.65 * st["kick"]) * drop_power
            add(rgb, lemon, (x[st["top_front"]] < 0).astype(np.float32) * vault * 0.85, st["top_front"])
            add(rgb, blue, (x[st["top_front"]] > 0).astype(np.float32) * vault * 0.85, st["top_front"])

    # Dim world right before drop
    rgb *= s.light

    # --- 4. THE HERO: THE TWO HOOFERS (CRISP PAIRS OF SHOE DOTS ON THE FRONT!) ---
    hero_pow = alive * s.hero_light
    if squeezing:
        # Both hoofers are crammed together on the SINGLE TOP FRONT TREAD (top_front rail)!
        # Squeeze inward toward x=0 as drop nears, trading furious crisp pairs of dots
        gap = 0.58 * (1.0 - 0.68 * squeeze) + 0.14
        pos_l = -gap + 0.05 * np.sin(st["clock"] * 6.0)
        pos_b = +gap - 0.05 * np.sin(st["clock"] * 6.0)
        px = x[st["top_front"]]
        p_l = (0.55 + 0.55 * max(st["tap_l"], h.level)) * hero_pow
        p_b = (0.55 + 0.55 * max(st["tap_b"], h.level)) * hero_pow
        draw_shoes(rgb, lemon, spark, st["top_front"], px, pos_l, 0.09, 0.075, p_l, st["shoe_l"])
        draw_shoes(rgb, blue, spark, st["top_front"], px, pos_b, 0.09, 0.075, p_b, st["shoe_b"])
    else:
        # Crisp pairs of tap shoes on the two front posts (plus back posts mirrored in drop!)
        py_fl = y[st["f_left"]]
        py_fr = y[st["f_right"]]
        spread = 0.11 + 0.05 * (st["tap_l"] + st["tap_b"]) * 0.5
        w_shoe = (0.095 if raging else 0.085) * (0.85 + 0.30 * k_duel)
        # Active hoofer shines brightest; rival glows crisp and ready
        pow_l = (0.95 if (st["turn"] == 0 or raging) else 0.55) * (0.65 + 0.45 * max(st["tap_l"], h.level)) * hero_pow
        pow_b = (0.95 if (st["turn"] == 1 or raging) else 0.55) * (0.65 + 0.45 * max(st["tap_b"], h.level)) * hero_pow
        draw_shoes(rgb, lemon, spark, st["f_left"], py_fl, st["y_l"], spread, w_shoe, pow_l, st["shoe_l"])
        draw_shoes(rgb, blue, spark, st["f_right"], py_fr, st["y_b"], spread, w_shoe, pow_b, st["shoe_b"])

        # During drops or high drive, also show their mirrored split-foot pair on the top/bottom front rails or back posts
        if raging:
            draw_shoes(rgb, blue, spark, st["b_left"], y[st["b_left"]], st["y_b"], spread, w_shoe, pow_b * 0.85, st["shoe_b"])
            draw_shoes(rgb, lemon, spark, st["b_right"], y[st["b_right"]], st["y_l"], spread, w_shoe, pow_l * 0.85, st["shoe_l"])
        elif drive > 0.35 and (st["tap_l"] > 0.25 or st["tap_b"] > 0.25):
            # Footwork bounce echo along the bottom front rail so the front face stays lively
            bounce_x = (-0.55 if st["turn"] == 0 else 0.55) + 0.22 * np.sin(st["clock"] * np.pi)
            draw_shoes(
                rgb,
                lemon if st["turn"] == 0 else blue,
                spark,
                st["bot_front"],
                x[st["bot_front"]],
                bounce_x,
                0.12,
                0.085,
                max(st["tap_l"], st["tap_b"]) * drive * hero_pow * 0.9,
                st["shoe_l"] if st["turn"] == 0 else st["shoe_b"],
            )

    f.light("stamp", lemon, 0.3 + 0.7 * max(st["stamp_l"], st["stamp_b"]))
    f.light("split", blue, 0.3 + 0.7 * (1.0 if (raging or hold_split) else 0.0))
