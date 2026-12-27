"""A shadow sewn back on. A warm cream dot walks the front edges of the cube while its
deep slate-blue shadow slips loose behind it, lagging and sulking along the next post,
tacked to its heel by a neat dashed line of crisp silver stitches with clear dark between
them. Every vocal note flares the cream walker amber-gold and tugs the thread; kicks stamp
blue footsteps up the posts and snares shoot a silver needle-tack across the front rails.
Before a drop the thread reels tight until shadow and walker meet in stillness on the front
face. At the drop the seam snaps open: the shadow leaps ahead in vivid electric slate-blue
to lead its own dance across front and back while a whipping silver stitch-line trails it,
before the walker reels it home. The second drop unleashes a turning diagonal shadow-sheet
edged with silver stitches while twin figures chase across the front."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "By Your Side (Logistics Remix)",
    "artist": "S.P.Y",
    "bpm": 175.0,
    "seconds": 396,
}
SWATCHES = {
    "cream": "#fff0c8",
    "gold": "#ffae38",
    "shadow": "#1b52ff",
    "shadow_hot": "#4d94ff",
    "stitch": "#d8eaff",
    "indigo": "#0e2278",
}
KNOBS = {
    "thread": Knob(1.0, 0.2, 1.8),
    "stride": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "snap": Pad("fire", "stitch"),
    "lead": Pad("hold", "shadow_hot"),
}


def _loop_pos(x, y):
    """Map points on a square face perimeter in [-1, 1]^2 to continuous coordinate [0, 4)."""
    ax, ay = np.abs(x), np.abs(y)
    horiz = ay >= ax
    pos = np.where(
        horiz,
        np.where(y < 0, (x + 1.0) * 0.5, 2.0 + (1.0 - x) * 0.5),
        np.where(x > 0, 1.0 + (y + 1.0) * 0.5, 3.0 + (1.0 - y) * 0.5),
    )
    return (pos % 4.0).astype(np.float32)


def _loop_xyz(u, z_val):
    u = float(u) % 4.0
    if u < 1.0:
        x, y = -1.0 + 2.0 * u, -1.0
    elif u < 2.0:
        x, y = 1.0, -1.0 + 2.0 * (u - 1.0)
    elif u < 3.0:
        x, y = 1.0 - 2.0 * (u - 2.0), 1.0
    else:
        x, y = -1.0, 1.0 - 2.0 * (u - 3.0)
    return np.array([x * 1.3, y * 1.3, z_val * 1.3], np.float32)


def _add(rgb, idx, col, mask):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)[:, None]
        if idx is None:
            rgb[lit] += w * col
        else:
            rgb[idx[lit]] += w * col


def _paint(rgb, idx, col, mask, cut=0.85):
    """Paint cleanly by dimming what is underneath so colours stay saturated and crisp."""
    lit = np.flatnonzero(mask > 0.01)
    if lit.size:
        w = np.clip(mask[lit], 0.0, 1.35).astype(np.float32)[:, None]
        k = lit if idx is None else idx[lit]
        rgb[k] *= (1.0 - np.clip(w * cut, 0.0, 0.95))
        rgb[k] += w * col


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    front = np.flatnonzero(z > 0.72)
    back = np.flatnonzero(z < -0.72)
    depth = np.flatnonzero(np.abs(z) <= 0.72)
    posts = np.flatnonzero(cube.posts)
    f_posts = np.flatnonzero(cube.posts & (z > 0.72))
    f_rails = np.flatnonzero(cube.rails & (z > 0.72))
    floor = np.flatnonzero(cube.rails & (y < -0.75))
    diags = np.flatnonzero(cube.diagonals)
    f_diags = np.flatnonzero(cube.diagonals & (z > 0.5))

    return {
        "hero": Hero("voice", 300, 950),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "back": back,
        "depth": depth,
        "f_u": _loop_pos(x[front], y[front]),
        "b_u": _loop_pos(x[back], y[back]),
        "d_z": ((z[depth] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y": ((y[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": (z[posts] > 0.0).astype(np.float32),
        "f_posts": f_posts,
        "fp_y": ((y[f_posts] + 1.0) * 0.5).astype(np.float32),
        "fp_x": x[f_posts],
        "f_rails": f_rails,
        "fr_x": x[f_rails],
        "floor": floor,
        "fl_z": z[floor],
        "fl_x": x[floor],
        "diags": diags,
        "f_diags": f_diags,
        "walk": 0.45,
        "shad": 3.40,
        "lag": 1.05,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "voice": 0.0,
        "note_t": 9.0,
        "burst": 0.0,
        "clock": 0.0,
        "step_n": 0,
        "pad_cd": 9.0,
    }


def _arc_between(u, a, b, trim_a=0.14, trim_b=0.22):
    """Arc along [0, 4) strictly between a and b (with dark gaps next to each endpoint)."""
    diff = (b - a + 2.0) % 4.0 - 2.0
    arc_len = abs(diff)
    if arc_len <= trim_a + trim_b + 0.05:
        return np.zeros_like(u), np.zeros_like(u), 0.0
    rel = (u - a) % 4.0 if diff > 0 else (a - u) % 4.0
    on = ((rel >= trim_a) & (rel <= arc_len - trim_b)).astype(np.float32)
    return on, rel, arc_len


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span

    if f.discontinuity:
        st.update(
            walk=0.45, shad=3.40, lag=1.05,
            kick_t=9.0, snap_t=9.0, bass=0.0, voice=0.0,
            note_t=9.0, burst=0.0, clock=0.0, step_n=0, pad_cd=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy + 0.08)
    stride_k = float(f.knob["stride"])
    thread_k = float(f.knob["thread"])
    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    # --- rhythm tracking ----------------------------------------------------------------------
    st["kick_t"] = 0.0 if ear.kick else min(9.0, st["kick_t"] + beats)
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
    else:
        st["snap_t"] = min(9.0, st["snap_t"] + beats)
    if ear.beat:
        st["step_n"] += 1
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-beats / 0.45))
    st["note_t"] = 0.0 if h.note else min(9.0, st["note_t"] + beats)
    note_flash = float(np.exp(-st["note_t"] / 0.60))

    # --- drop & pad trigger -------------------------------------------------------------------
    if s.drop:
        st["burst"] = 1.0
        st["step_n"] = 0
    if f.pad["snap"].pressed and st["pad_cd"] > 0.4:
        st["burst"] = 1.0
        st["pad_cd"] = 0.0
    st["burst"] *= float(np.exp(-beats / 2.6))

    raging = (s.storm > 0.45 and s.drops > 0) or st["burst"] > 0.25
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4
    drive = s.drive

    # --- build tightening before drop ---------------------------------------------------------
    pre_drop = 0.0
    if s.togo < 13.0 and s.since > 16.0:
        pre_drop = float(np.clip((13.0 - s.togo) / 11.5, 0.0, 1.0))
    elif not raging and ear.lift > 0.48 and s.calm < 4.0:
        pre_drop = float(np.clip((ear.lift - 0.48) * 0.85, 0.0, 0.50))
    build_scale = 1.0 - 0.65 * (pre_drop ** 1.25)

    # --- walker & shadow kinematics -----------------------------------------------------------
    shadow_leads = raging or f.pad["lead"].held
    base_speed = (0.11 if s.calm > 5.0 else (0.28 + 0.30 * drive)) * stride_k
    if raging:
        base_speed *= 1.35
    kick_step = 0.12 * float(np.exp(-st["kick_t"] / 0.25)) * drive
    st["walk"] = (st["walk"] + way * beats * (base_speed + kick_step + 0.07 * note_flash)) % 4.0

    if pre_drop > 0.15:
        target_lag = 0.26 + 0.65 * (1.0 - pre_drop)
    elif shadow_leads:
        if act == 3 and raging:
            target_lag = -0.55 - 0.60 * np.cos(st["clock"] * np.pi / 8.0)
        else:
            target_lag = (-1.25 - 0.45 * np.sin(st["clock"] * np.pi / 6.0)) * min(1.30, thread_k)
    elif s.calm > 4.0:
        target_lag = 1.45 * min(1.35, thread_k)
    else:
        slip = 0.45 * st["bass"] * drive
        tug = -0.30 * float(np.exp(-st["snap_t"] / 0.45))
        target_lag = (1.05 + slip + tug) * min(1.35, thread_k)

    st["lag"] += (target_lag - st["lag"]) * (1.0 - np.exp(-beats / (0.35 if shadow_leads else 0.85)))
    st["shad"] = (st["walk"] - st["lag"]) % 4.0

    # --- world layer 1: crisp indigo floor bass & blue kick footsteps up posts ----------------
    world_lvl = alive * build_scale * (1.18 if raging else 0.88)
    if drive > 0.18 or raging:
        # Floor bass shadow pulse — crisp travelling indigo pool along bottom rail
        fl_wave = np.clip(np.cos(st["fl_x"] * 2.5 - st["clock"] * 0.95) * 1.4, 0.0, 1.0)
        fl_front = np.where(st["fl_z"] > 0.0, 1.0, 0.42 if raging else 0.12)
        fl_glow = (0.20 + 0.72 * st["bass"]) * fl_wave * fl_front * max(drive, 0.55 * raging)
        _add(rgb, st["floor"], c["indigo"], fl_glow * world_lvl)

        # Kick stamps bold slate-blue bands climbing up posts (sharp edges, clear dark around)
        if st["kick_t"] < 1.15:
            rise = 1.20 * st["kick_t"]
            band = np.clip((0.18 - np.abs(st["p_y"] - rise)) * 18.0, 0.0, 1.0)
            post_w = np.where(st["p_front"] > 0.5, 1.0, 0.65 if raging else 0.22)
            fade_k = max(0.0, 1.0 - st["kick_t"] / 1.15)
            tone_k = c["shadow_hot"] if raging else c["shadow"]
            _add(rgb, st["posts"], tone_k, band * post_w * fade_k * max(drive, 0.7 * raging) * world_lvl * 0.92)

    # --- world layer 2: drop-only expansive choreography (distinct Drop 1 vs Drop 2) ----------
    if raging:
        open_w = alive * build_scale * (0.78 + 0.42 * s.storm)
        # Back-face mirror dancer (vivid slate-blue shadow + amber-cream partner)
        b_shad_u = (st["shad"] + (2.0 if second else 1.5)) % 4.0
        b_walk_u = (st["walk"] + 2.0) % 4.0
        b_ds = np.abs((st["b_u"] - b_shad_u + 2.0) % 4.0 - 2.0)
        b_dw = np.abs((st["b_u"] - b_walk_u + 2.0) % 4.0 - 2.0)
        b_shad_m = np.clip((0.32 + 0.12 * st["bass"] - b_ds) * 10.0, 0.0, 1.0)
        b_walk_m = np.clip((0.16 + 0.05 * note_flash - b_dw) * 14.0, 0.0, 1.0)
        _paint(rgb, st["back"], c["shadow"], b_shad_m * open_w * 0.95)
        _paint(rgb, st["back"], c["gold"], b_walk_m * open_w * 0.75)

        # Crisp dashed silver thread whipping back along depth rails (clear dark gaps!)
        stitches_d = (np.sin((st["d_z"] * 6.5 - st["clock"] * 2.2) * np.pi) > 0.58).astype(np.float32)
        whip_pos = (st["clock"] * 0.75) % 1.0
        pulse_d = 0.35 + 0.65 * np.exp(-np.square((st["d_z"] - whip_pos) / 0.22))
        _add(rgb, st["depth"], c["stitch"], stitches_d * pulse_d * open_w * (0.72 + 0.35 * ear.thump))

        if act == 1 and not second:
            # Drop 1 Scene 1: shadow jumps between front posts in crisp blue blocks
            side_pick = 1.0 if (st["step_n"] // 2) % 2 == 0 else -1.0
            active_post = (st["fp_x"] * side_pick > 0.0).astype(np.float32)
            bar_h = 0.5 + 0.38 * np.sin(st["clock"] * np.pi / 2.0)
            p_bar = np.clip((0.24 - np.abs(st["fp_y"] - bar_h)) * 16.0, 0.0, 1.0)
            _paint(rgb, st["f_posts"], c["shadow_hot"], p_bar * active_post * open_w * 0.95)
        elif act == 2 or second:
            # Drop 2 (and Drop 1 Scene 2): turning 3D shadow-sheet slicing the frame with dashed stitch rim
            yaw = st["clock"] * (0.34 if second else 0.24)
            tilt = 0.68 + 0.32 * np.sin(st["clock"] * 0.21)
            d_plane = slab(turned(st["xyz"], yaw, tilt, 0.22), 0.14 + 0.07 * st["bass"])
            slice_in = inside(d_plane, 0.02)
            slice_rim = inside(np.abs(d_plane) - 0.035, 0.015)
            rim_dash = (np.sin((st["x"] * 5.0 + st["y"] * 5.0 - st["clock"] * 3.0) * np.pi) > 0.35).astype(np.float32)
            _add(rgb, None, c["indigo"], slice_in * open_w * 0.70)
            _paint(rgb, None, c["stitch"], slice_rim * rim_dash * open_w * 0.88)

    # --- snare needle-tack across front rails & corner X-lacing -------------------------------
    if st["snap_t"] < 0.75 and (drive > 0.25 or raging):
        snap_fade = max(0.0, 1.0 - st["snap_t"] / 0.75)
        needle_x = st["snap_dir"] * (-1.0 + 2.4 * min(1.0, st["snap_t"] * 1.8))
        tack = np.clip((0.24 - np.abs(st["fr_x"] - needle_x)) * 14.0, 0.0, 1.0) * snap_fade
        _paint(rgb, st["f_rails"], c["stitch"], tack * world_lvl * (1.05 if raging else 0.75))
        d_idx = st["diags"] if raging else st["f_diags"]
        rgb[d_idx] += c["stitch"] * (snap_fade * world_lvl * (0.72 if raging else 0.45))

    # --- thread-snap wave on drop / pad -------------------------------------------------------
    if st["burst"] > 0.05:
        wave_r = 3.0 * (1.0 - st["burst"])
        front_p = _loop_xyz(st["walk"], 1.0)
        dist_b = np.linalg.norm(st["xyz"] - front_p, axis=1)
        shell = np.clip((0.18 - np.abs(dist_b - wave_r)) * 16.0, 0.0, 1.0) * st["burst"]
        _paint(rgb, None, c["stitch"], shell * alive * 1.05)

    # --- FRONT FACE STORY: crisp silver stitches, deep slate-blue shadow, warm cream dot ------
    walk_span = (0.14 + 0.05 * st["voice"] + 0.06 * note_flash) * (1.12 if raging else 1.0)
    shad_span = (0.24 if s.calm > 4.0 else 0.28 + 0.13 * st["bass"]) * (1.25 if shadow_leads else 1.0)
    if pre_drop > 0.15:
        shad_span *= (1.0 - 0.40 * pre_drop)

    # 1) Crisp separated silver stitches ONLY in the dark seam strictly between walker and shadow
    on_seam, seam_rel, seam_len = _arc_between(st["f_u"], st["walk"], st["shad"],
                                               trim_a=walk_span + 0.05, trim_b=shad_span + 0.05)
    stitch_freq = 5.5 * np.clip(thread_k, 0.5, 1.6)
    stitch_phase = seam_rel * stitch_freq - st["clock"] * (1.6 if shadow_leads else 0.45)
    # Sharp ~28% duty cycle dashes with true black gaps between every stitch!
    dashes = np.clip((np.sin(stitch_phase * np.pi * 2.0) - 0.52) * 5.0, 0.0, 1.0) * on_seam
    taut = 0.65 + 0.35 * pre_drop + 0.40 * note_flash
    _paint(rgb, st["front"], c["stitch"], dashes * taut * alive * (1.15 if raging else 0.90), cut=0.9)

    # 2) The Grey-Blue Shadow (deep saturated cobalt-slate silhouette, bright ice-blue core when leading)
    f_ds = np.abs((st["f_u"] - st["shad"] + 2.0) % 4.0 - 2.0)
    shad_body = np.clip((shad_span - f_ds) * 14.0, 0.0, 1.0)
    shad_core = np.clip((shad_span * 0.45 - f_ds) * 18.0, 0.0, 1.0)
    shad_power = alive * (0.72 if s.calm > 4.0 else 1.0) * (1.15 if shadow_leads else 1.0) * (0.55 + 0.45 * build_scale)
    _paint(rgb, st["front"], c["shadow"], shad_body * shad_power, cut=0.95)
    if shadow_leads:
        _paint(rgb, st["front"], c["shadow_hot"], shad_core * shad_power * (0.80 + 0.30 * ear.thump), cut=0.7)

    # Apply Score pre-drop blackout to world & shadow; hero walker stays brightest last
    rgb *= s.light

    # 3) The Cream Walker (HERO — crisp warm amber-edged ivory dot that pops unmistakably!)
    f_dw = np.abs((st["f_u"] - st["walk"] + 2.0) % 4.0 - 2.0)
    walk_core = np.clip((walk_span * 0.68 - f_dw) * 20.0, 0.0, 1.0)
    walk_rim = np.clip((walk_span * 1.18 - f_dw) * 14.0, 0.0, 1.0) * (1.0 - walk_core)
    hero_pow = alive * s.hero_light * (0.85 + 0.35 * max(st["voice"], note_flash))
    _paint(rgb, st["front"], c["gold"], walk_rim * hero_pow * (0.75 + 0.45 * note_flash), cut=0.95)
    _paint(rgb, st["front"], c["cream"], walk_core * hero_pow * 1.15, cut=0.98)

    f.light("snap", c["stitch"], 0.25 + 0.75 * st["burst"])
    f.light("lead", c["shadow_hot"], 0.25 + 0.75 * float(shadow_leads))
