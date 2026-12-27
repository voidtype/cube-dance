"""The house front that falls on the man. A weathered cream clapboard facade stands hinged
at the back floor with one sharp honey-gold attic window glowing high, while a small unaware
figure stands as a stark dark cutout inside a cool teal pool at the front base. Every phrase
the wall creaks further forward, sliding the honey window's beam down the front posts toward
him while Reija Lee's voice flares the window bright gold. Before a drop the house hangs
poised in dark hush above the lone figure. At the drop the full wall slams flat across the
cube in a fiery terracotta dust blast, the glowing honey window lands neatly around the
standing man, and blazing dust plumes and tumbling clapboard walls erupt across the frame."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Home",
    "artist": "ShockOne, Reija Lee",
    "bpm": 175.0,
    "seconds": 433,
}
SWATCHES = {
    "clapboard": "#f0c994",
    "timber": "#9e4810",
    "honey": "#ff990c",
    "hearth": "#fff0a6",
    "dust": "#ff3e08",
    "coat": "#16d8c8",
}
KNOBS = {
    "lean": Knob(1.0, 0.3, 1.8),
    "hearth": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "fall": Pad("fire", "dust"),
    "window": Pad("hold", "honey"),
}


def _add(rgb, idx, col, mask):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)[:, None]
        if idx is None:
            rgb[lit] += w * col
        else:
            rgb[idx[lit]] += w * col


def _paint(rgb, idx, col, mask, cut=0.88):
    lit = np.flatnonzero(mask > 0.01)
    if lit.size:
        w = np.clip(mask[lit], 0.0, 1.4).astype(np.float32)[:, None]
        k = lit if idx is None else idx[lit]
        rgb[k] *= (1.0 - np.clip(w * cut, 0.0, 0.96))
        rgb[k] += w * col


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    front = np.flatnonzero(nz > 0.72)
    f_posts = np.flatnonzero(cube.posts & (nz > 0.72))
    posts = np.flatnonzero(cube.posts)
    f_rails = np.flatnonzero(cube.rails & (nz > 0.72))
    f_floor = np.flatnonzero(cube.rails & (nz > 0.72) & (ny < -0.72))
    f_top = np.flatnonzero(cube.rails & (nz > 0.72) & (ny > 0.72))
    top_rails = np.flatnonzero(cube.rails & (ny > 0.72))
    floor = np.flatnonzero(cube.rails & (ny < -0.72))
    diags = np.flatnonzero(cube.diagonals)
    f_diags = np.flatnonzero(cube.diagonals & (nz > 0.5))

    return {
        "hero": Hero("voice", 400, 1050),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "dy": (y + 1.3).astype(np.float32),
        "dz": (z + 1.3).astype(np.float32),
        "dx": (x + 1.3).astype(np.float32),
        "front": front,
        "f_posts": f_posts,
        "fp_y": ((ny[f_posts] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y": ((ny[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": (nz[posts] > 0.0).astype(np.float32),
        "f_rails": f_rails,
        "fr_x": x[f_rails],
        "f_floor": f_floor,
        "ff_x": x[f_floor],
        "f_top": f_top,
        "ft_x": x[f_top],
        "top_rails": top_rails,
        "tr_z": z[top_rails],
        "floor": floor,
        "fl_r": np.hypot(x[floor], z[floor] - 1.3).astype(np.float32),
        "diags": diags,
        "f_diags": f_diags,
        "theta": 0.08,
        "fall_t": 99.0,
        "dust_t": 99.0,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_side": 1.0,
        "bass": 0.0,
        "voice": 0.0,
        "note_t": 9.0,
        "clock": 0.0,
        "step_n": 0,
        "pad_cd": 9.0,
    }


def _draw_wall(rgb, st, c, theta, power, window_glow, slat_shift=0.0, side_hinge=False, sharp=True):
    """Rigid weathered-clapboard facade pivoted at floor edge, with cut-out honey attic window."""
    ct, st_sin = float(np.cos(theta)), float(np.sin(theta))
    if not side_hinge:
        perp = st["dz"] * ct - st["dy"] * st_sin
        up_w = st["dy"] * ct + st["dz"] * st_sin
        across = st["x"]
    else:
        perp = st["dx"] * ct - st["dy"] * st_sin
        up_w = st["dy"] * ct + st["dx"] * st_sin
        across = st["z"]

    thick = 0.22 if sharp else 0.30
    on_wall = (np.abs(perp) < thick) & (up_w >= -0.12) & (up_w <= 2.72)
    k = np.flatnonzero(on_wall)
    if not k.size:
        return

    uw = up_w[k]
    aw = across[k]
    win_y = 2.12
    dx_w = np.abs(aw)
    dy_w = np.abs(uw - win_y)
    in_hole = (dx_w < 0.42) & (dy_w < 0.34)
    on_frame = ((dx_w < 0.60) & (dy_w < 0.48)) & (~in_hole)

    # Crisp horizontal clapboard slats with clear dark gaps between boards (~35% duty)
    plank = np.sin((uw * 4.8 + slat_shift) * np.pi)
    slat = np.clip((plank - (0.35 if sharp else 0.05)) * 4.0, 0.0, 1.0)
    board = slat * (~in_hole).astype(np.float32) * (~on_frame).astype(np.float32)

    fade = np.clip(1.0 - np.abs(perp[k]) / thick, 0.0, 1.0)
    _paint(rgb, k, c["clapboard"], board * fade * power, cut=0.85)
    _paint(rgb, k, c["honey"], on_frame.astype(np.float32) * fade * window_glow * 1.15, cut=0.95)
    hole_k = k[in_hole]
    if hole_k.size:
        rgb[hole_k] *= 0.10


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span

    if f.discontinuity:
        st.update(
            theta=0.08, fall_t=99.0, dust_t=99.0,
            kick_t=9.0, snap_t=9.0, bass=0.0, voice=0.0,
            note_t=9.0, clock=0.0, step_n=0, pad_cd=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy + 0.08)
    lean_k = float(f.knob["lean"])
    hearth_k = float(f.knob["hearth"])
    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    # --- rhythm & hero tracking ---------------------------------------------------------------
    st["kick_t"] = 0.0 if ear.kick else min(9.0, st["kick_t"] + beats)
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap_t"] = min(9.0, st["snap_t"] + beats)
    if ear.beat:
        st["step_n"] += 1
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-beats / 0.40))
    st["note_t"] = 0.0 if h.note else min(9.0, st["note_t"] + beats)
    note_flash = float(np.exp(-st["note_t"] / 0.55))

    # --- drop & fall pad triggers -------------------------------------------------------------
    if s.drop:
        st["fall_t"] = 0.0
        st["dust_t"] = 99.0
        st["step_n"] = 0
    if f.pad["fall"].pressed and st["pad_cd"] > 0.45:
        st["fall_t"] = 0.0
        st["dust_t"] = 99.0
        st["pad_cd"] = 0.0
    st["fall_t"] = min(99.0, st["fall_t"] + beats)

    raging = (s.storm > 0.45 and s.drops > 0) or st["fall_t"] < 8.0
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    # --- build tightening before a drop: hold poised & dark so the drop opens WIDE! -----------
    pre_drop = 0.0
    if s.togo < 14.0 and s.since > 16.0:
        pre_drop = float(np.clip((14.0 - s.togo) / 12.0, 0.0, 1.0))
    elif not raging and ear.lift > 0.46 and s.calm < 4.0:
        pre_drop = float(np.clip((ear.lift - 0.46) * 0.9, 0.0, 0.55))
    build_scale = 1.0 - 0.72 * (pre_drop ** 1.2)

    # --- wall tilt physics --------------------------------------------------------------------
    HALF_PI = float(np.pi * 0.5)
    if raging:
        if st["fall_t"] < 1.35:
            p_fall = min(1.0, st["fall_t"] / 1.05)
            target_theta = 0.80 + (HALF_PI - 0.80) * (p_fall * p_fall)
            if p_fall >= 0.88 and st["dust_t"] > 2.0:
                st["dust_t"] = 0.0
        elif act == 0:
            target_theta = HALF_PI - 0.12 * float(np.exp(-st["kick_t"] / 0.35))
        elif act == 1:
            cycle = 8.0 if second else 16.0
            ph = (st["clock"] % cycle) / cycle
            if ph < 0.70:
                target_theta = HALF_PI * (1.0 - ph / 0.70) * 0.70 + 0.12
            else:
                pf = (ph - 0.70) / 0.30
                target_theta = 0.25 + (HALF_PI - 0.25) * (pf * pf)
                if pf > 0.88 and st["dust_t"] > 1.8:
                    st["dust_t"] = 0.0
        else:
            target_theta = 0.40 + 0.55 * HALF_PI * (0.5 + 0.5 * np.sin(st["clock"] * np.pi / (4.0 if second else 8.0)))
    else:
        phrase_steps = min(5, s.opened // 8)
        creak = (0.06 + 0.11 * phrase_steps + 0.35 * pre_drop) * lean_k
        shudder = 0.06 * float(np.exp(-st["kick_t"] / 0.25)) * drive
        target_theta = min(0.95, creak + shudder)

    st["theta"] += (target_theta - st["theta"]) * (1.0 - np.exp(-beats / (0.12 if raging and st["fall_t"] < 2.0 else 0.45)))
    st["dust_t"] = min(99.0, st["dust_t"] + beats)

    # Pre-drop is sleek & architectural (~0.55 power); drop explodes to full intensity (~1.25)!
    wall_pow = alive * build_scale * (1.20 if raging else 0.52)
    win_lvl = alive * hearth_k * (0.72 + 0.45 * max(st["voice"], note_flash)) * (1.25 if f.pad["window"].held else 1.0)

    # --- 1) The weathered-clapboard facade (slender slats pre-drop, bold & heavy in drop) -----
    _draw_wall(rgb, st, c, st["theta"], wall_pow, win_lvl * (0.55 + 0.45 * build_scale), sharp=(not raging))

    # --- 2) DROP-ONLY EXPANSIVE ARCHITECTURE & FIERY DUST BLAST -------------------------------
    if raging:
        open_w = alive * build_scale * (0.95 + 0.45 * s.storm)
        # Fallen clapboard floor + side rafters vibrating with the sub bass
        fl_slat = np.clip((np.sin((st["fl_r"] * 3.8 - st["clock"] * 1.6) * np.pi) - 0.05) * 3.5, 0.0, 1.0)
        _paint(rgb, st["floor"], c["clapboard"], fl_slat * open_w * (0.75 + 0.40 * st["bass"]), cut=0.80)

        # Towering fiery terracotta dust plumes erupting up ALL 4 posts on every kick & bass swell!
        plume_h = 0.45 + 0.52 * max(float(np.exp(-st["kick_t"] / 0.55)), st["bass"])
        plume = np.clip((plume_h - st["p_y"]) * 7.0, 0.0, 1.0)
        plume_front = np.where(st["p_front"] > 0.5, 1.0, 0.85)
        _add(rgb, st["posts"], c["dust"], plume * plume_front * open_w * 0.92)

        # Top roof rafters blazing warm timber-gold in the drop
        roof_wave = np.clip(np.cos(st["tr_z"] * 2.4 - st["clock"] * 1.4) * 1.5, 0.0, 1.0)
        _add(rgb, st["top_rails"], c["timber"], roof_wave * open_w * (0.65 + 0.45 * st["bass"]))

        if act == 2 or (second and act == 0):
            # Twin cross-falling side facade in alternating rhythm
            theta2 = 0.30 + 0.58 * HALF_PI * (0.5 - 0.5 * np.cos(st["clock"] * np.pi / 6.0))
            _draw_wall(rgb, st, c, theta2, open_w * 0.95, win_lvl * 1.10, slat_shift=0.5, side_hinge=True, sharp=False)
        elif act == 3:
            # Hurricane house: tumbling timber slab & blazing honey rim
            yaw = st["clock"] * 0.32
            pitch = 0.55 + 0.35 * np.sin(st["clock"] * 0.23)
            d_slab = slab(turned(st["xyz"], yaw, pitch, 0.25), 0.20 + 0.08 * st["bass"])
            slat_h = (np.sin((st["y"] * 4.2 + st["x"] * 2.5 - st["clock"] * 1.5) * np.pi) > 0.05).astype(np.float32)
            _paint(rgb, None, c["clapboard"], inside(d_slab, 0.025) * slat_h * open_w * 0.95)
            _paint(rgb, None, c["honey"], inside(np.abs(d_slab) - 0.045, 0.015) * open_w * 1.15)

        # Massive impact dust shockwave right as the house slams down!
        if st["dust_t"] < 3.6:
            d_wave = 1.10 * st["dust_t"]
            fl_ring = np.clip((0.42 - np.abs(st["fl_r"] - d_wave * 1.1)) * 5.5, 0.0, 1.0)
            p_ring = np.clip((0.32 - np.abs(st["p_y"] - d_wave * 0.65)) * 9.0, 0.0, 1.0)
            d_fade = max(0.0, 1.0 - st["dust_t"] / 3.6)
            _paint(rgb, st["floor"], c["dust"], fl_ring * d_fade * alive * 1.30)
            _paint(rgb, st["posts"], c["dust"], p_ring * d_fade * alive * 1.25)

    # --- 3) Drum hits (clean & restrained pre-drop, explosive in drop) ------------------------
    drum_lvl = alive * build_scale * (1.25 if raging else 0.62)
    if drive > 0.20 or raging:
        # Kick: timber shudder bands climbing front posts
        if st["kick_t"] < 1.0:
            rise = 1.25 * st["kick_t"]
            band = np.clip((0.14 - np.abs(st["p_y"] - rise)) * 20.0, 0.0, 1.0)
            post_w = np.where(st["p_front"] > 0.5, 1.0, 0.70 if raging else 0.0)
            fade_k = max(0.0, 1.0 - st["kick_t"] / 1.0)
            tone_k = c["hearth"] if raging else c["timber"]
            _add(rgb, st["posts"], tone_k, band * post_w * fade_k * max(drive, 0.75 * raging) * drum_lvl)

        # Snare: horizontal clapboard plank-crack & corner X-braces
        if st["snap_t"] < 0.70:
            snap_fade = max(0.0, 1.0 - st["snap_t"] / 0.70)
            crack_x = st["snap_side"] * (-1.3 + 2.8 * min(1.0, st["snap_t"] * 1.8))
            crack = np.clip((0.26 - np.abs(st["fr_x"] - crack_x)) * 12.0, 0.0, 1.0) * snap_fade
            _paint(rgb, st["f_rails"], c["clapboard"], crack * drum_lvl * (1.15 if raging else 0.75))
            d_idx = st["diags"] if raging else st["f_diags"]
            rgb[d_idx] += c["honey"] * (snap_fade * drum_lvl * (0.90 if raging else 0.35))

    # --- 4) FRONT BASE: the unaware man's dark silhouette in his cool teal pool ---------------
    man_pool = np.clip((0.76 - np.abs(st["ff_x"])) * 5.0, 0.0, 1.0) * (np.abs(st["ff_x"]) > 0.22).astype(np.float32)
    _paint(rgb, st["f_floor"], c["coat"], man_pool * alive * (0.95 if raging else 0.78), cut=0.90)
    man_cut = st["f_floor"][np.abs(st["ff_x"]) <= 0.21]
    if man_cut.size:
        rgb[man_cut] *= 0.04

    # Apply Score blackout to world; hero attic window stays brightest!
    rgb *= s.light

    # --- 5) HERO: The Honey Attic Window looming on front & framing the man at the drop -------
    lean_frac = float(np.clip(st["theta"] / HALF_PI, 0.0, 1.0))
    proj_y = 0.86 - 0.68 * lean_frac
    # Sleek crisp window bars pre-drop; BIG blazing golden frame in the drop!
    win_half_h = ((0.24 if raging else 0.11) + 0.09 * st["voice"] + 0.08 * note_flash) * min(1.35, hearth_k)
    if f.pad["window"].held:
        win_half_h *= 1.35

    fp_dist = np.abs(st["fp_y"] - proj_y)
    sill_outer = np.clip((win_half_h - fp_dist) * 18.0, 0.0, 1.0)
    sill_core = np.clip((win_half_h * 0.42 - fp_dist) * 24.0, 0.0, 1.0)
    hero_pow = alive * s.hero_light * (0.72 + 0.48 * max(st["voice"], note_flash)) * (1.30 if raging else 0.92) * min(1.4, hearth_k)
    _paint(rgb, st["f_posts"], c["honey"], sill_outer * hero_pow, cut=0.92)
    _paint(rgb, st["f_posts"], c["hearth"], sill_core * hero_pow * (0.55 + 0.60 * note_flash), cut=0.94)

    # Top lintel pre-drop -> bottom window frame around the man at the drop!
    ft_abs = np.abs(st["ft_x"])
    top_win = ((ft_abs > 0.22) & (ft_abs < (0.56 + 0.20 * st["voice"] + 0.30 * raging))).astype(np.float32)
    _paint(rgb, st["f_top"], c["honey"], top_win * hero_pow * (0.95 if raging else 0.72), cut=0.90)
    _paint(rgb, st["f_top"], c["hearth"], top_win * (ft_abs < 0.40).astype(np.float32) * hero_pow * note_flash, cut=0.92)

    if raging or lean_frac > 0.65:
        # The open attic window lands cleanly around the dark man at front bottom!
        fb_abs = np.abs(st["ff_x"])
        bot_frame = ((fb_abs > 0.28) & (fb_abs < 0.72)).astype(np.float32)
        _paint(rgb, st["f_floor"], c["honey"], bot_frame * hero_pow * 1.15, cut=0.85)
        _paint(rgb, st["f_floor"], c["hearth"], ((fb_abs > 0.28) & (fb_abs < 0.40)).astype(np.float32) * hero_pow * (0.65 + 0.45 * note_flash), cut=0.90)

    f.light("fall", c["dust"], 0.25 + 0.75 * float(st["dust_t"] < 2.0))
    f.light("window", c["honey"], 0.25 + 0.75 * max(st["voice"], float(f.pad["window"].held)))
