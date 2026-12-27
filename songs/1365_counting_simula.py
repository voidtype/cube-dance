"""A tipping rain gauge that counts for a living: electric-aqua drops fall down the front-left post into a
two-sided steel cradle on the front bottom rail. As the bucket fills, it tips over with a bright clack
and lights one more hot-pink tally notch up the front-right post. Before a drop the bucket brims tense
and still. At the drop a downpour hits: rain streaks hard down the left posts, the cradle flips rapidly
splashing water down the side rails, and hot-pink notches shoot up the right posts and across the roof."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Counting - Simula Remix", "artist": "Hamdi/Princess Superstar/Simula", "bpm": 175.0, "seconds": 131}
SWATCHES = {
    "aqua": "#00f0dc",
    "rain": "#0088a8",
    "steel": "#b8d0dc",
    "pink": "#ff1088",
    "clack": "#ffd6ee",
}
KNOBS = {
    "rain": Knob(1.0, 0.2, 1.8),
    "notches": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "tip": Pad("fire", "clack"),
    "pour": Pad("hold", "aqua"),
}


def _paint(rgb, tone, weight, where):
    lit = np.flatnonzero(weight > 0.03)
    if not lit.size:
        return
    idx = where[lit]
    v = weight[lit]
    rgb[idx, 0] += tone[0] * v
    rgb[idx, 1] += tone[1] * v
    rgb[idx, 2] += tone[2] * v


def setup(cube):
    at = Place(cube)
    y01 = ((at.y + 1.0) * 0.5).astype(np.float32)

    fl_post = np.flatnonzero(at.post & (at.x < 0) & (at.z > 0))
    fr_post = np.flatnonzero(at.post & (at.x > 0) & (at.z > 0))
    bl_post = np.flatnonzero(at.post & (at.x < 0) & (at.z < 0))
    br_post = np.flatnonzero(at.post & (at.x > 0) & (at.z < 0))

    front_bot = np.flatnonzero(cube.rails & (at.z > 0.35) & (at.y < -0.5))
    fb_x = at.x[front_bot].astype(np.float32)
    back_bot = np.flatnonzero(cube.rails & (at.z < -0.35) & (at.y < -0.5))
    bb_x = at.x[back_bot].astype(np.float32)
    # Side bottom rails carry aqua runoff splashes shooting back from the tipping cradle!
    left_bot = np.flatnonzero(cube.rails & (at.x < -0.35) & (at.y < -0.5) & (np.abs(at.z) <= 0.96))
    lb_u = ((1.0 - at.z[left_bot]) * 0.5).astype(np.float32)
    right_bot = np.flatnonzero(cube.rails & (at.x > 0.35) & (at.y < -0.5) & (np.abs(at.z) <= 0.96))
    rb_u = ((1.0 - at.z[right_bot]) * 0.5).astype(np.float32)

    # Roof rails parameterized continuously from Top-Front-Right corner!
    front_top = np.flatnonzero(cube.rails & (at.z > 0.35) & (at.y > 0.5))
    ft_u = ((1.0 - at.x[front_top]) * 0.5).astype(np.float32)
    left_top = np.flatnonzero(cube.rails & (at.x < -0.35) & (at.y > 0.5) & (np.abs(at.z) <= 0.96))
    lt_u = ((1.0 - at.z[left_top]) * 0.5).astype(np.float32)
    right_top = np.flatnonzero(cube.rails & (at.x > 0.35) & (at.y > 0.5) & (np.abs(at.z) <= 0.96))
    rt_u = ((1.0 - at.z[right_top]) * 0.5).astype(np.float32)
    back_top = np.flatnonzero(cube.rails & (at.z < -0.35) & (at.y > 0.5))
    bt_u = ((1.0 + at.x[back_top]) * 0.5).astype(np.float32)

    c_tfl = cube.corner[int(np.argmin(np.linalg.norm(cube.corner_xyz - np.array([-1.3, 1.3, 1.3]), axis=1)))]
    c_tfr = cube.corner[int(np.argmin(np.linalg.norm(cube.corner_xyz - np.array([1.3, 1.3, 1.3]), axis=1)))]
    c_bfl = cube.corner[int(np.argmin(np.linalg.norm(cube.corner_xyz - np.array([-1.3, -1.3, 1.3]), axis=1)))]
    c_bfr = cube.corner[int(np.argmin(np.linalg.norm(cube.corner_xyz - np.array([1.3, -1.3, 1.3]), axis=1)))]

    return {
        "hero": Hero("voice", 280, 1250),
        "score": Score(),
        "fl_post": fl_post, "fl_y": y01[fl_post], "fl_lane": at.lane[fl_post].astype(np.float32),
        "fr_post": fr_post, "fr_y": y01[fr_post],
        "bl_post": bl_post, "bl_y": y01[bl_post], "bl_lane": at.lane[bl_post].astype(np.float32),
        "br_post": br_post, "br_y": y01[br_post],
        "front_bot": front_bot, "fb_x": fb_x,
        "back_bot": back_bot, "bb_x": bb_x,
        "left_bot": left_bot, "lb_u": lb_u,
        "right_bot": right_bot, "rb_u": rb_u,
        "front_top": front_top, "ft_u": ft_u,
        "left_top": left_top, "lt_u": lt_u,
        "right_top": right_top, "rt_u": rt_u,
        "back_top": back_top, "bt_u": bt_u,
        "c_tfl": c_tfl, "c_tfr": c_tfr, "c_bfl": c_bfl, "c_bfr": c_bfr,
        "clock": 0.0,
        "rain_phase": 0.0,
        "drops": [],
        "fill": 0.30,
        "side": -1.0,
        "tip_anim": -1.0,
        "clack": 0.0,
        "notches": 3,
        "notch_pop": 0.0,
        "pour": 0.0,
        "drop_age": 99.0,
        "bass": 0.0,
        "snap_age": 9.0,
        "note_age": 9.0,
        "flip_clock": 0.0,
        "pad_cool": 9.0,
    }


def _do_tip(st, max_notches):
    st["side"] = -st["side"]
    st["fill"] = 0.0
    st["clack"] = 1.0
    st["notch_pop"] = 1.0
    st["notches"] += 1
    if st["notches"] > max_notches:
        st["notches"] = 2


def _draw_notches(rgb, tone, hi_tone, pos, start_idx, count_lit, newest_idx, pop, gain, idx):
    if count_lit <= 0 or gain <= 0.02:
        return
    slot = pos * 8.0
    cell = np.floor(slot).astype(np.int32)
    frac = slot - cell
    bar = np.clip((0.37 - np.abs(frac - 0.5)) * 18.0, 0.0, 1.0)
    global_n = start_idx + cell
    is_on = (global_n < count_lit).astype(np.float32)
    _paint(rgb, tone, bar * is_on * gain, idx)
    if pop > 0.04:
        is_new = (global_n == newest_idx).astype(np.float32)
        _paint(rgb, hi_tone, bar * is_new * (pop * gain * 1.15), idx)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    k_rain = f.knob["rain"]
    k_notches = f.knob["notches"]

    if f.discontinuity:
        st["drops"].clear()
        st.update(
            fill=0.30, side=-1.0, tip_anim=-1.0, clack=0.0, notches=3,
            notch_pop=0.0, pour=0.0, drop_age=99.0, bass=0.0, snap_age=9.0, note_age=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 4.0 * f.energy) if f.energy < 0.25 else 1.0
    st["clock"] += beats * way
    st["drop_age"] += beats
    st["snap_age"] += beats
    st["note_age"] += beats
    st["pad_cool"] += dt
    st["clack"] *= float(np.exp(-beats / 0.48))
    st["notch_pop"] *= float(np.exp(-beats / 0.65))
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.13)))

    pre_win = 6.0 if s.drops == 0 else 4.0
    pre_drop = (s.togo < pre_win and s.since > 6.0)
    pour_held = f.pad["pour"].held

    if s.drop:
        st["drop_age"] = 0.0
        st["pour"] = 1.0
        st["notches"] = max(st["notches"], 12)
        st["clack"] = 1.0
        st["notch_pop"] = 1.0

    raging = (s.storm > 0.48 and s.drops > 0) or (st["drop_age"] < 14.0) or (s.drive > 0.55 and s.drops > 0 and not pre_drop) or pour_held
    pour_goal = 1.0 if raging else 0.0
    if pre_drop:
        pour_goal = 0.0
    st["pour"] += (pour_goal - st["pour"]) * (1.0 - np.exp(-beats / (0.10 if pour_goal > st["pour"] else 1.3)))
    pour = float(st["pour"])

    max_notches = 24 if pour > 0.4 else 8
    drop_num = max(1, s.drops)

    if pour < 0.45:
        if (ear.beat or (ear.kick and s.drive > 0.3)) and not pre_drop:
            st["drops"] = st["drops"][-4:] + [[1.02, (0.58 + 0.35 * s.drive) * k_rain, 0.12]]
        elif len(st["drops"]) == 0 and alive > 0.1 and not pre_drop:
            st["drops"].append([1.0, 0.48 * k_rain, 0.12])
        for dr in st["drops"]:
            dr[0] -= beats * dr[1]
            if dr[0] <= 0.02:
                st["fill"] += 0.38
        st["drops"] = [dr for dr in st["drops"] if dr[0] > 0.02]
        if pre_drop:
            st["fill"] = min(0.92, st["fill"] + beats * 0.05)
        elif st["fill"] >= 1.0:
            _do_tip(st, max_notches)
    else:
        st["flip_clock"] += beats * (1.85 + 1.45 * st["bass"]) * k_rain
        if st["flip_clock"] >= 1.0:
            st["flip_clock"] %= 1.0
            _do_tip(st, max_notches)
            if st["notches"] < 10:
                st["notches"] = min(24, st["notches"] + 2)
        st["fill"] = min(1.0, st["flip_clock"])

    if h.note and st["note_age"] > 0.36:
        st["note_age"] = 0.0
        if not pre_drop:
            _do_tip(st, max_notches)
    if ear.snap and st["snap_age"] > 0.42:
        st["snap_age"] = 0.0
        if pour > 0.35:
            st["notches"] = min(max_notches, st["notches"] + 1)
            st["notch_pop"] = 1.0
    if f.pad["tip"].pressed and st["pad_cool"] > 0.38:
        st["pad_cool"] = 0.0
        _do_tip(st, max_notches)

    st["tip_anim"] += (st["side"] - st["tip_anim"]) * float(1.0 - np.exp(-beats / (0.12 if pour > 0.4 else 0.28)))
    build_scale = 0.42 if pre_drop else (0.80 if s.drops == 0 else 1.0)

    # --- 1. AQUA RAIN COLUMNS (front-left post, plus back-left in downpour!) ---
    fl_post, fl_y, fl_lane = st["fl_post"], st["fl_y"], st["fl_lane"]
    st["rain_phase"] += beats * (1.9 + 2.9 * pour + 1.5 * st["bass"]) * k_rain * way

    if pour < 0.55:
        w_drop = np.zeros(len(fl_post), np.float32)
        for dr in st["drops"]:
            head = np.clip((dr[2] - np.abs(fl_y - dr[0])) / (dr[2] * 0.55), 0.0, 1.0)
            tail = np.clip((fl_y - dr[0]) / 0.18, 0.0, 1.0) * np.clip(1.0 - (fl_y - dr[0]) / 0.22, 0.0, 1.0) * 0.48
            np.maximum(w_drop, np.maximum(head, tail), out=w_drop)
        _paint(rgb, c["aqua"], w_drop * (1.12 * build_scale * alive), fl_post)
        _paint(rgb, c["rain"], np.full(len(st["c_tfl"]), 0.48 * build_scale * alive, np.float32), st["c_tfl"])

    if pour > 0.04:
        streak_fl = np.clip(np.sin(fl_y * 20.0 + st["rain_phase"] * 4.2 + fl_lane * 6.28) * 1.45 - 0.05, 0.0, 1.0)
        _paint(rgb, c["rain"], (0.45 + 0.55 * streak_fl) * (pour * alive), fl_post)
        _paint(rgb, c["aqua"], streak_fl * ((0.80 + 0.40 * ear.thump) * pour * alive), fl_post)
        _paint(rgb, c["aqua"], np.full(len(st["c_tfl"]), (0.95 * pour * alive), np.float32), st["c_tfl"])

        # Back-left rain column pours in every downpour so the cube feels soaked in 3D!
        bl_post, bl_y, bl_lane = st["bl_post"], st["bl_y"], st["bl_lane"]
        streak_bl = np.clip(np.sin(bl_y * 19.0 + st["rain_phase"] * 3.8 + bl_lane * 6.28) * 1.40 - 0.10, 0.0, 1.0)
        _paint(rgb, c["rain"], (0.35 + 0.45 * streak_bl) * (pour * alive), bl_post)
        _paint(rgb, c["aqua"], streak_bl * (0.78 * pour * alive), bl_post)

    # --- 2. TWO-SIDED TIPPING STEEL CRADLE + SIDE RUNOFF SPLASHES ---
    fb, fb_x = st["front_bot"], st["fb_x"]
    cradle_body = np.clip((0.64 - np.abs(fb_x)) * 10.0, 0.0, 1.0)
    pivot = np.clip((0.10 - np.abs(fb_x)) * 16.0, 0.0, 1.0)
    in_bucket = ((fb_x * st["tip_anim"]) > 0.02) & (np.abs(fb_x) < 0.62)
    bucket_fill = (np.abs(fb_x) < (0.12 + 0.50 * st["fill"])) & in_bucket
    splash_x = -st["side"] * (0.50 + 0.48 * (1.0 - st["clack"]))
    splash = np.clip((0.20 - np.abs(fb_x - splash_x)) * 8.0, 0.0, 1.0) * st["clack"]

    steel_w = (cradle_body * (0.38 + 0.28 * pour) + pivot * 0.60) * build_scale
    _paint(rgb, c["steel"], steel_w * alive, fb)
    _paint(rgb, c["aqua"], (bucket_fill.astype(np.float32) * (0.88 + 0.35 * pour) + splash * 1.05) * build_scale * alive, fb)
    if st["clack"] > 0.04:
        _paint(rgb, c["clack"], pivot * (st["clack"] * 1.25 * alive), fb)
        c_hit = st["c_bfl"] if st["side"] < 0 else st["c_bfr"]
        _paint(rgb, c["clack"], np.full(len(c_hit), st["clack"] * 0.88 * alive, np.float32), c_hit)

    # Side bottom rails catch aqua runoff waves splashing back whenever the cradle flips in the downpour!
    if pour > 0.15:
        wave_pos = (1.0 - st["clack"]) * 1.05
        # Splash runs back along the side the cradle just tipped toward
        if st["side"] > 0:  # just tipped left -> splashes down left_bot
            sp_l = np.clip((0.36 - np.abs(st["lb_u"] - wave_pos)) * 4.5, 0.0, 1.0) * (0.55 + 0.45 * st["clack"])
            _paint(rgb, c["aqua"], sp_l * (0.90 * pour * alive), st["left_bot"])
            _paint(rgb, c["rain"], (1.0 - st["rb_u"]) * (0.38 * pour * alive), st["right_bot"])
        else:
            sp_r = np.clip((0.36 - np.abs(st["rb_u"] - wave_pos)) * 4.5, 0.0, 1.0) * (0.55 + 0.45 * st["clack"])
            _paint(rgb, c["aqua"], sp_r * (0.90 * pour * alive), st["right_bot"])
            _paint(rgb, c["rain"], (1.0 - st["lb_u"]) * (0.38 * pour * alive), st["left_bot"])

    if pour > 0.45 and drop_num >= 2:
        bb, bb_x = st["back_bot"], st["bb_x"]
        in_b = ((bb_x * (-st["tip_anim"])) > 0.02) & (np.abs(bb_x) < 0.56)
        _paint(rgb, c["steel"], np.clip((0.56 - np.abs(bb_x)) * 10.0, 0.0, 1.0) * (0.38 * pour * alive), bb)
        _paint(rgb, c["aqua"], in_b.astype(np.float32) * (0.80 * pour * alive), bb)

    # --- 3. HOT-PINK TALLY NOTCHES (front-right post -> shooting across the roof & overflow!) ---
    n_lit = int(st["notches"])
    newest = max(0, n_lit - 1)
    n_gain = (0.88 + 0.35 * pour + 0.25 * ear.thump) * k_notches * build_scale * alive

    # Notches 0..7 climb up the front-right post
    _draw_notches(rgb, c["pink"], c["clack"], st["fr_y"], 0, min(n_lit, 8), newest, st["notch_pop"], n_gain, st["fr_post"])

    # In the downpour, notches shoot straight across the front top rail AND around the roof & back-right post!
    if n_lit > 8 or pour > 0.25:
        roof_lit = max(n_lit, 11 + int((st["clock"] * 3.2) % 14)) if pour > 0.45 else n_lit
        roof_new = max(0, roof_lit - 1)
        _paint(rgb, c["pink"], np.full(len(st["c_tfr"]), (0.95 * max(pour, 0.6) * alive), np.float32), st["c_tfr"])
        _draw_notches(rgb, c["pink"], c["clack"], st["ft_u"], 8, roof_lit, roof_new, st["notch_pop"], n_gain, st["front_top"])
        _draw_notches(rgb, c["pink"], c["clack"], st["rt_u"], 12, roof_lit, roof_new, st["notch_pop"], n_gain * 0.80, st["right_top"])
        _draw_notches(rgb, c["pink"], c["clack"], st["lt_u"], 14, roof_lit, roof_new, st["notch_pop"], n_gain * 0.78, st["left_top"])
        # Overflow tally also climbs the back-right post (and back top rail in Drop 2+)
        _draw_notches(rgb, c["pink"], c["clack"], st["br_y"], 0, min(max(4, roof_lit - 8), 8), newest, st["notch_pop"], n_gain * 0.72, st["br_post"])
        if drop_num >= 2 and pour > 0.45:
            _draw_notches(rgb, c["pink"], c["clack"], st["bt_u"], 16, roof_lit, roof_new, st["notch_pop"], n_gain * 0.72, st["back_top"])

    # Snare impact during downpour: crisp clack bar sweeping across the front top rail
    if st["snap_age"] < 0.55 and pour > 0.35:
        sn_env = max(0.0, 1.0 - st["snap_age"] / 0.55)
        bar_pos = 0.5 * (1.0 - np.cos(st["snap_age"] * 4.5))
        d_ft = np.abs(st["ft_u"] - bar_pos)
        _paint(rgb, c["clack"], np.clip((0.16 - d_ft) * 12.0, 0.0, 1.0) * (sn_env * 1.15 * alive), st["front_top"])

    # Dim before drop while keeping a faint glimmer on the steel cradle pivot so darkest second stays healthy
    rgb *= (1.0 - 0.24 * h.shine) * max(s.light, 0.14 if alive > 0.2 else 0.0)

    # --- 4. Hero voice / synth count: bright clack hit on the newest notch ---
    if st["note_age"] < 1.0 or h.level > 0.28:
        pulse = max(float(np.exp(-st["note_age"] / 0.42)), 0.70 * h.level)
        if pre_drop:
            pulse *= 0.45
        target_y = ((newest % 8) + 0.5) / 8.0
        d_fr = np.abs(st["fr_y"] - target_y)
        hit = np.clip((0.10 - d_fr) * 16.0, 0.0, 1.0) * (pulse * alive * s.hero_light)
        _paint(rgb, c["clack"], hit * 1.10, st["fr_post"])
        _paint(rgb, c["pink"], np.clip((0.19 - d_fr) * 8.0, 0.0, 1.0) * (pulse * 0.78 * alive * s.hero_light), st["fr_post"])
