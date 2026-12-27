"""An ostrich outrunning a sandstorm. Two long slender pink-grey legs scissor up the front and
side posts under a ruffled black feather bundle, each toe punching a hot white dash across the
floor while a small daft head bobs and pecks along the front top rail to the voice. Behind it,
a wall of cinnamon grit builds across the back face and creeps forward.

Before the drop the storm narrows to a dark ridge as the ostrich hunkers down. On the drop the
cinnamon wall slams forward to swallow the frame in sharp driving dust streaks, and inside it
the pink legs flash twice as fast with booming white toe-strikes and ruffling plumes. In the
breakdown the storm retreats behind; on the second drop crosswind dust devils clash across the
front while the ostrich hits full panic sprint."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Running Man", "artist": "Original Sin & Koo", "bpm": 175.0, "seconds": 288}
SWATCHES = {
    "leg": "#f5688a",
    "knee": "#d88ea0",
    "toe": "#fff6e2",
    "plume": "#5c2c72",
    "beak": "#ff3e14",
    "grit": "#eb6210",
    "ochre": "#8a2804",
}
KNOBS = {
    "stride": Knob(1.0, 0.4, 2.0),
    "storm": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "peck": Pad("fire", "toe"),
    "gust": Pad("hold", "grit"),
}
TAU = np.float32(2.0 * np.pi)


def paint(rgb, col, amt, idx=None):
    """Add colour only where brightness is meaningful."""
    m = np.flatnonzero(amt > 0.02)
    if not m.size:
        return
    a = amt[m].astype(np.float32, copy=False)
    if idx is None:
        rgb[m] += a[:, None] * col
    else:
        rgb[idx[m]] += a[:, None] * col


def outer_post(at, x, z, sx, sz):
    """Select only the outer half of a vertical post so each leg reads as a long slender limb."""
    post = at.post & (x * sx > 0.5) & (z * sz > 0.5)
    edge = x * sx + z * sz
    return np.flatnonzero(post & (edge > edge[post].max() - 0.14))


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)
    around = at.around.astype(np.float32)
    grain = at.grain.astype(np.float32)
    lane = at.lane.astype(np.float32)

    # Precomputed static storm phase arrays
    storm_y = (TAU * (y * 1.75 + 0.30 * lane)).astype(np.float32)
    storm_drift = (TAU * ((0.65 * x + 0.45 * z + 0.25 * y) * 1.55)).astype(np.float32)
    storm_diag = (TAU * ((0.78 * x + 0.55 * y - 0.42 * z) * 1.40 + 0.20 * lane)).astype(np.float32)
    storm_vort = (TAU * (around * 2.0 + 0.60 * y)).astype(np.float32)
    grain_ph = (TAU * (grain * 3.0 + lane)).astype(np.float32)

    # Slender outer strips of each post for unmistakable long ostrich legs
    l_fp = outer_post(at, x, z, -1.0, 1.0)
    r_fp = outer_post(at, x, z, 1.0, 1.0)
    l_bp = outer_post(at, x, z, -1.0, -1.0)
    r_bp = outer_post(at, x, z, 1.0, -1.0)
    l_sf = np.flatnonzero((x < -0.82) & (y < -0.84))
    r_sf = np.flatnonzero((x > 0.82) & (y < -0.84))
    floor_idx = np.flatnonzero(y < -0.84)
    top_front = np.flatnonzero((y > 0.80) & (z > 0.60))
    front_face = np.flatnonzero(z > 0.65)
    body_idx = np.flatnonzero((y > 0.20) & (y < 0.92) & (z > 0.25))

    fl_x, fl_z = x[floor_idx], z[floor_idx]
    dl = np.hypot(fl_x + 0.92, fl_z - 0.92).astype(np.float32)
    dr = np.hypot(fl_x - 0.92, fl_z - 0.92).astype(np.float32)
    bx, by, bz = x[body_idx], y[body_idx], z[body_idx]
    body_r2 = ((bx / 1.12) ** 2 + ((bz - 0.82) / 0.68) ** 2).astype(np.float32)

    return {
        "hero": Hero("voice", 550, 1500),
        "score": Score(),
        "x": x, "y": y, "z": z, "grain": grain, "lane": lane,
        "storm_y": storm_y, "storm_drift": storm_drift,
        "storm_diag": storm_diag, "storm_vort": storm_vort, "grain_ph": grain_ph,
        "l_fp": l_fp, "r_fp": r_fp, "l_bp": l_bp, "r_bp": r_bp,
        "l_sf": l_sf, "r_sf": r_sf,
        "floor": floor_idx, "dl": dl, "dr": dr,
        "top_front": top_front, "front_face": front_face,
        "body": body_idx, "body_r2": body_r2, "by": by,
        "stride": 0.0, "wind": 0.0, "wall_z": -1.04, "engulf": 0.0,
        "slam": 0.0, "toe_l": 0.0, "toe_r": 0.0, "foot_turn": 0,
        "ruffle": 0.0, "peck": 0.0, "peck_x": 0.0,
        "head_x": 0.0, "head_goal": 0.0, "bob": 0.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(
            stride=0.0, wind=0.0, wall_z=-1.04, engulf=0.0, slam=0.0,
            toe_l=0.0, toe_r=0.0, ruffle=0.0, peck=0.0, bass=0.0,
        )

    alive = min(1.0, 0.12 + 3.2 * f.energy)
    k_stride = f.knob["stride"]
    k_storm = f.knob["storm"]
    gust_pad = 1.0 if f.pad["gust"].held else 0.0
    if f.pad["peck"].pressed:
        st["peck"] = 1.0
        st["peck_x"] = float(np.clip(st["head_x"], -0.75, 0.75))
        st["ruffle"] = max(st["ruffle"], 0.95)

    raging = (s.storm > 0.5 and s.drops > 0) or gust_pad > 0.5
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4
    drive = max(s.drive, gust_pad)

    pre_build = (not raging) and (s.togo < 8.5) and (s.since > 12.0)
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.22, 1.0)) if pre_build else 1.0

    if s.drop:
        st["slam"] = 1.0
        st["engulf"] = 1.0
        st["wall_z"] = 1.32
        st["ruffle"] = 1.0
        st["toe_l"] = 1.0
        st["toe_r"] = 1.0

    st["slam"] *= np.exp(-beats / 1.25)
    st["ruffle"] *= np.exp(-beats / 0.50)
    st["peck"] *= np.exp(-beats / 0.70)
    st["toe_l"] *= np.exp(-beats / 0.42)
    st["toe_r"] *= np.exp(-beats / 0.42)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    # --- Advance stride and storm wall -----------------------------------------------------------
    speed = (2.0 if raging else (1.0 if drive > 0.35 else 0.45)) * k_stride
    if second and raging and act == 3:
        speed *= 1.25
    prev_step = int(st["stride"] / np.pi)
    st["stride"] += way * beats * np.pi * speed
    cur_step = int(st["stride"] / np.pi)

    if cur_step != prev_step or ear.kick:
        st["foot_turn"] = (st["foot_turn"] + 1) % 2
        if st["foot_turn"] == 0:
            st["toe_l"] = 1.0
        else:
            st["toe_r"] = 1.0
    if ear.snap:
        st["ruffle"] = max(st["ruffle"], 0.90 if raging else 0.65)

    # Storm wall lurks on the back face before the drop, then slams forward to swallow the cube
    if raging:
        target_z, target_engulf = 1.32, 1.0
    elif s.calm > 4.0:
        target_z, target_engulf = -0.84, 0.08
    else:
        creep = min(0.75, s.opened / 104.0)
        target_z = -0.96 + 0.58 * creep * build_hold
        target_engulf = 0.14 + 0.22 * creep * build_hold
    st["engulf"] += (target_engulf - st["engulf"]) * (1.0 - np.exp(-beats / (0.35 if target_engulf > st["engulf"] else 2.2)))
    st["wall_z"] += (target_z - st["wall_z"]) * (1.0 - np.exp(-beats / (0.28 if raging else 2.0)))
    st["wind"] += way * beats * (1.55 if raging else 0.45 + 0.45 * drive)

    x, y, z = st["x"], st["y"], st["z"]
    wind = np.float32(st["wind"])
    engulf = st["engulf"]

    # --- 1. Cinnamon grit sandstorm wall (sharp gusts, real dark wind-gaps) ----------------------
    wz = np.float32(st["wall_z"])
    wi = np.flatnonzero(z <= wz + 0.18)
    if wi.size:
        zw = z[wi]
        in_wall = np.clip((wz - zw) * np.float32(7.0) + np.float32(0.5), 0.0, 1.0)
        thresh = np.float32(0.24 if raging else 0.36)
        if raging and act == 2:
            band = np.sin(st["storm_vort"][wi] - wind * np.float32(2.6))
            gust = np.clip((band - thresh) * np.float32(2.2), 0.0, 1.0)
        elif raging and act == 1:
            band = np.sin(st["storm_diag"][wi] - wind * np.float32(3.8))
            gust = np.clip((band - thresh) * np.float32(2.1), 0.0, 1.0)
        else:
            ba = np.sin(st["storm_y"][wi] - wind * np.float32(2.0))
            bb = np.sin(st["storm_drift"][wi] - wind * np.float32(4.2))
            gust = np.clip((ba * np.float32(0.56) + bb * np.float32(0.56) - thresh - np.float32(0.10)) * np.float32(2.3), 0.0, 1.0)

        spark = (np.sin(st["grain_ph"][wi] + wind * np.float32(5.0)) > np.float32(-0.05)).astype(np.float32) * np.float32(0.62) + np.float32(0.38)
        storm_gain = np.float32((0.30 + 0.72 * engulf + 0.34 * st["bass"] * drive + 0.24 * ear.thump * drive) * k_storm * alive * (build_hold * 0.55 if pre_build else 1.0))
        wall_amt = in_wall * gust * spark * storm_gain
        ridge = np.clip(np.float32(1.0) - np.abs(zw - wz) * np.float32(7.5), 0.0, 1.0) * spark * np.float32((0.35 + 0.65 * drive) * alive * k_storm * build_hold)

        ochre_amt = np.clip((wall_amt - np.float32(0.18)) * np.float32(0.85), 0.0, 0.85)
        grit_amt = np.clip((wall_amt - np.float32(0.28)) * np.float32(1.75), 0.0, 1.30) + ridge * np.float32(0.70)
        paint(rgb, c["ochre"], ochre_amt, wi)
        paint(rgb, c["grit"], grit_amt, wi)

    # Second drop: clashing coral-beak dust fronts sweeping across the front face on bass
    if second and raging:
        ff = st["front_face"]
        front_pos = 1.0 - (st["wind"] * 0.48) % 1.0
        clash = np.clip(1.0 - np.abs(np.abs(x[ff]) - front_pos) * 6.5, 0.0, 1.0) * (0.45 + 0.55 * st["bass"]) * alive * k_storm
        paint(rgb, c["beak"], clash * 0.78, ff)

    # Drop slam shockwave: wall rushes frontward across the frame on drop beat
    if st["slam"] > 0.04:
        sweep_z = -1.1 + 2.4 * (1.0 - st["slam"])
        wave = np.clip(1.0 - np.abs(z - sweep_z) * 5.2, 0.0, 1.0) * st["slam"]
        paint(rgb, c["grit"], wave * 1.0)
        paint(rgb, c["toe"], wave * (st["grain"] > 0.58) * 0.55)

    # --- 2. Black feather bundle silhouette + plum-ruffled quills on snares ----------------------
    bi = st["body"]
    by = st["by"]
    bounce = 0.08 * np.sin(st["stride"] * 2.0)
    dist_body = np.sqrt(st["body_r2"] + ((by - (0.60 + bounce)) / 0.34) ** 2)
    ruff = 0.11 * st["ruffle"] * np.sin(by * 20.0 + st["lane"][bi] * TAU)
    in_bundle = np.clip((0.90 + ruff - dist_body) * 8.0, 0.0, 1.0)
    rgb[bi] *= (1.0 - in_bundle * (0.85 if not raging else 0.78) * alive)[:, None]
    rim = np.clip(1.0 - np.abs(dist_body - (0.84 + ruff)) * 9.5, 0.0, 1.0)
    quills = rim * (0.40 + 0.60 * (np.sin(by * 22.0 + st["stride"]) > 0.05))
    paint(rgb, c["plume"], quills * (0.60 + 0.85 * st["ruffle"] + 0.25 * drive) * alive * build_hold, bi)
    if st["ruffle"] > 0.15:
        paint(rgb, c["toe"], rim * (st["grain"][bi] > 0.52) * st["ruffle"] * 0.75 * alive, bi)

    # --- 3. Two long slender pink-grey legs scissoring up the outer front & side posts -----------
    leg_gain = (1.08 if raging else (0.85 if drive > 0.3 else 0.65)) * alive * build_hold
    for fp, bp, sf, ph, toe_hit in (
        (st["l_fp"], st["l_bp"], st["l_sf"], 0.0, st["toe_l"]),
        (st["r_fp"], st["r_bp"], st["r_sf"], np.pi, st["toe_r"]),
    ):
        ang = st["stride"] + ph
        lift = max(0.0, np.sin(ang))       # high-knee lift up the front post
        back_kick = max(0.0, -np.sin(ang)) # trailing kick back along side floor & back post

        fy = y[fp]
        foot_y = -1.02 + 1.05 * lift
        in_leg = np.clip((fy - foot_y) * 14.0 + 0.5, 0.0, 1.0) * np.clip((0.58 - fy) * 14.0 + 0.5, 0.0, 1.0)
        knee_y = foot_y + 0.45 * (0.56 - foot_y)
        knee_pop = np.clip(1.0 - np.abs(fy - knee_y) * 5.5, 0.0, 1.0)
        # Cut storm cleanly behind the slender leg so its dusty pink reads pure against cinnamon
        if raging:
            rgb[fp] *= (1.0 - 0.90 * in_leg)[:, None]
        strength = (0.72 + 0.25 * (1.0 - lift) + 0.22 * toe_hit) * leg_gain
        paint(rgb, c["leg"], in_leg * strength, fp)
        paint(rgb, c["knee"], in_leg * knee_pop * 0.40 * leg_gain, fp)
        # In the drop, rapid white-hot flash right at the shin on each strike
        if raging and toe_hit > 0.28:
            paint(rgb, c["toe"], in_leg * knee_pop * (toe_hit ** 1.5) * 0.75 * alive, fp)

        # Trailing stride sweep back along the side floor rail & lower back post
        if back_kick > 0.08:
            sz = z[sf]
            heel_z = 1.0 - 1.9 * back_kick
            trail = np.clip(1.0 - np.abs(sz - heel_z) * 3.4, 0.0, 1.0) * back_kick
            paint(rgb, c["leg"], trail * 0.80 * leg_gain, sf)
            if raging or back_kick > 0.52:
                by_p = y[bp]
                flick = np.clip((-0.20 - by_p) * 3.8, 0.0, 1.0) * back_kick
                if raging:
                    rgb[bp] *= (1.0 - 0.80 * flick)[:, None]
                paint(rgb, c["leg"], flick * 0.72 * leg_gain, bp)

    # --- 4. Hot white toe-punches into the floor -------------------------------------------------
    fl = st["floor"]
    reach = (0.62 + 0.58 * (1.0 if raging else drive)) * min(1.4, k_stride)
    dash_l = np.clip(1.0 - np.abs(st["dl"] - (1.0 - st["toe_l"]) * reach) * 5.2, 0.0, 1.0) * st["toe_l"]
    dash_r = np.clip(1.0 - np.abs(st["dr"] - (1.0 - st["toe_r"]) * reach) * 5.2, 0.0, 1.0) * st["toe_r"]
    pad_l = np.clip(1.0 - st["dl"] * 2.6, 0.0, 1.0) * (st["toe_l"] ** 1.4)
    pad_r = np.clip(1.0 - st["dr"] * 2.6, 0.0, 1.0) * (st["toe_r"] ** 1.4)
    toe_amt = np.maximum(np.maximum(dash_l, dash_r), np.maximum(pad_l, pad_r)) * (0.90 + 0.35 * raging) * alive * build_hold
    paint(rgb, c["toe"], toe_amt, fl)
    dust_kick = np.clip(1.0 - np.minimum(st["dl"], st["dr"]) * 1.7, 0.0, 1.0) * st["bass"] * drive * 0.55 * alive * build_hold
    paint(rgb, c["grit"], dust_kick, fl)

    rgb *= s.light

    # --- 5. Hero: small daft head bobbing & pecking along the front roof rail --------------------
    st["bob"] += way * beats * (2.0 if raging else 1.0)
    if h.note:
        side_sign = -1.0 if st["head_goal"] >= 0.0 else 1.0
        st["head_goal"] = side_sign * (0.20 + 0.65 * h.pitch)
        st["peck"] = max(st["peck"], 0.80)
        st["peck_x"] = st["head_goal"]
    elif ear.beat and st["peck"] < 0.2:
        st["head_goal"] = 0.36 * np.sin(st["bob"] * 0.78)

    st["head_x"] += (st["head_goal"] - st["head_x"]) * (1.0 - np.exp(-beats / 0.20))
    hx = st["head_x"] + 0.14 * np.sin(st["stride"])

    tf = st["top_front"]
    tx = x[tf]
    d_head = np.abs(tx - hx)
    head_w = 0.26 + 0.13 * h.level + 0.13 * st["peck"]
    head_mask = np.clip(1.0 - d_head / head_w, 0.0, 1.0)
    halo = np.clip(1.0 - d_head / (head_w + 0.22), 0.0, 1.0)
    rgb[tf] *= (1.0 - 0.88 * halo * s.hero_light)[:, None]

    eye_mask = np.clip(1.0 - d_head / 0.09, 0.0, 1.0)
    beak_dir = 1.0 if hx >= 0.0 else -1.0
    beak_mask = np.clip(1.0 - np.abs(tx - (hx + beak_dir * 0.23)) / 0.13, 0.0, 1.0)
    hero_gain = (0.85 + 0.52 * h.level + 0.48 * st["peck"]) * alive * s.hero_light
    paint(rgb, c["leg"], head_mask * 0.85 * hero_gain, tf)
    paint(rgb, c["beak"], beak_mask * (0.95 + 0.45 * st["peck"]) * hero_gain, tf)
    paint(rgb, c["toe"], eye_mask * (1.05 + 0.45 * h.shine + 0.45 * st["peck"]) * hero_gain, tf)

    if st["peck"] > 0.06:
        ff = st["front_face"]
        px = st["peck_x"]
        lunge_y = 1.0 - 0.85 * np.sin(np.pi * (1.0 - st["peck"]))
        dist_p = np.hypot(x[ff] - px, (y[ff] - lunge_y) * 0.85)
        beak_hit = np.clip(1.0 - dist_p / 0.28, 0.0, 1.0) * st["peck"] * alive * s.hero_light
        paint(rgb, c["beak"], beak_hit * 0.90, ff)
        paint(rgb, c["toe"], np.clip(1.0 - dist_p / 0.11, 0.0, 1.0) * st["peck"] * alive * s.hero_light, ff)
