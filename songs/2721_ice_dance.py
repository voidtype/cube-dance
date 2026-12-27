"""Snow made with a pair of scissors. A sheet of ice-blue paper is folded into one tight
wedge in a front top corner while quick silver scissor blades snip at it on every note,
carving dark notches and sending tiny diamond offcuts drifting down the front edges through
the dark. Before a drop a final snip cuts clean and the choir holds its breath. At the drop
the paper unfolds — half, quarter, eighth — into one enormous six-armed glacial snowflake
wheeling across the frame while the diamond offcuts lift off the floor and dance round it
in ice-blue, periwinkle choir light and crisp frost white."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Ice Dance", "artist": "Bachelors of Science", "bpm": 174.0, "seconds": 331}
SWATCHES = {
    "paper": "#e4f6ff",
    "frost": "#189cff",
    "indigo": "#183cc4",
    "silver": "#ffffff",
    "choir": "#a87eff",
}
KNOBS = {
    "spin": Knob(1.0, 0.2, 2.2),
    "snow": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "snip": Pad("fire", "silver"),
    "flurry": Pad("hold", "choir"),
}
TAU = 2 * np.pi
NUM_OFFCUTS = 14


def paint(rgb, tone, much, where=None):
    """Add colour only on lit pixels for speed."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        w = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def paint_max(rgb, tone, much, where=None):
    """Blend up to colour without additive washing-out to pure white."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        w = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * w)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    rng = cube.rng
    front = np.flatnonzero(z > 0.72)
    back = np.flatnonzero(z < -0.72)
    zrails = np.flatnonzero((np.abs(z) <= 0.85) & (~at.post))

    # Precompute polar & 6-fold trig coordinates so flake math needs zero per-frame trig!
    r_xy = np.hypot(x, y).astype(np.float32)
    r_clip = np.minimum(r_xy, np.float32(1.38))
    ang_xy = np.arctan2(y, x).astype(np.float32)
    s3_xy = np.sin(3.0 * ang_xy).astype(np.float32)
    c3_xy = np.cos(3.0 * ang_xy).astype(np.float32)
    r_barb = np.sin(r_xy * 6.5).astype(np.float32)
    front_w = np.where(z > 0.0, 1.12, 0.58).astype(np.float32)

    # Distance from the two top front corners where the paper wedge is folded
    c_tr = np.sqrt(np.square(x - 1.0) + np.square(y - 1.0) + np.square(z - 1.0)).astype(np.float32)
    c_tl = np.sqrt(np.square(x + 1.0) + np.square(y - 1.0) + np.square(z - 1.0)).astype(np.float32)
    wedge_r = np.stack((c_tr, c_tl), 0)

    # Precompute routes along the 12 edges for fast diamond offcut particles
    front_edges = [(7, 5), (3, 1), (7, 3), (5, 1), (5, 7), (1, 3)]
    all_edges = front_edges + [(6, 4), (2, 0), (7, 6), (3, 2), (5, 4), (1, 0)]
    routes = [cube.route(a, b) for a, b in all_edges]

    offcuts = []
    for k in range(NUM_OFFCUTS):
        e_idx = k % len(front_edges) if k < 10 else k % len(all_edges)
        offcuts.append([e_idx, float(rng.random()), float(rng.uniform(0.22, 0.48)), k % 3])

    return {
        "hero": Hero("lead", 290, 1100),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "r_xy": r_xy,
        "r_clip": r_clip,
        "ang_xy": ang_xy,
        "s3_xy": s3_xy,
        "c3_xy": c3_xy,
        "r_barb": r_barb,
        "front_w": front_w,
        "front": front,
        "back": back,
        "zrails": zrails,
        "wedge_r": wedge_r,
        "routes": routes,
        "offcuts": offcuts,
        "clock": 0.0,
        "spin": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snip_t": 9.0,
        "snip_ang": 0.4,
        "chew": 0,
        "unfold": 99.0,
        "note_glow": 0.0,
        "bass": 0.0,
        "pad_snip": 0.0,
    }


def fast_flake(st, spin_angle, twist_z, arm_w, spine_w, barb_amp):
    """Ultra-fast 6-armed snowflake using precomputed 3*theta trig (zero per-pixel trig!)."""
    a3 = 3.0 * spin_angle
    cs, sn = np.float32(np.cos(a3)), np.float32(np.sin(a3))
    s3 = st["s3_xy"] * cs + st["c3_xy"] * sn
    c3 = st["c3_xy"] * cs - st["s3_xy"] * sn
    if twist_z != 0.0:
        # 3D helical/prism tilt across depth Z without 3D matrix multiply
        tw = np.float32(twist_z) * st["z"]
        s3 = s3 + c3 * tw
    spoke_d = np.abs(s3) * st["r_clip"]
    thresh = np.float32(arm_w) + np.float32(0.065 * barb_amp) * st["r_barb"]
    outer = np.clip((thresh - spoke_d) * np.float32(10.0), 0.0, 1.0)
    spine = np.clip((np.float32(spine_w) - spoke_d) * np.float32(22.0), 0.0, 1.0)
    return outer, spine, c3


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, spin=0.0, kick=9.0, snap=9.0, snip_t=9.0,
            chew=0, unfold=99.0, note_glow=0.0, bass=0.0, pad_snip=0.0,
        )

    spin_k = f.knob["spin"]
    snow_k = f.knob["snow"]
    flurry_hold = f.pad["flurry"].held
    if f.pad["snip"].pressed:
        st["pad_snip"] = 1.0
        st["snip_t"] = 0.0
        st["snip_ang"] = (st["snip_ang"] + 0.72) % np.pi

    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["snip_t"] += beats
    st["unfold"] += beats
    st["pad_snip"] *= np.exp(-beats / 1.1)
    st["note_glow"] *= np.exp(-beats / 0.55)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note or s.drop:
        st["note_glow"] = 1.0
        st["snip_t"] = 0.0
        st["snip_ang"] = 0.25 + 1.15 * h.pitch
        st["chew"] = (st["chew"] + 1) % 12
    if s.drop:
        st["unfold"] = 0.0

    alive = 0.34 + 0.66 * min(1.0, 3.2 * f.energy)

    breath = 0.0
    if s.togo < 10.0 and s.since > 20.0:
        breath = float(np.clip((10.0 - s.togo) / 8.5, 0.0, 1.0))

    unfolded = (
        s.drops > 0
        and (s.storm > 0.45 or s.drive > 0.52)
        and s.calm < 4.5
        and breath < 0.42
    )
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4

    spin_rate = (0.14 + 0.10 * s.drive + (0.07 if second else 0.0)) * spin_k
    st["spin"] += beats * way * spin_rate

    x, y, z = st["x"], st["y"], st["z"]
    fr, zr = st["front"], st["zrails"]
    front_w = st["front_w"]
    k_hit = float(np.exp(-st["kick"] / 0.42))
    snap_hit = float(np.exp(-st["snap"] / 0.26))
    snip_hit = max(float(np.exp(-st["snip_t"] / 0.28)), st["pad_snip"])

    if not unfolded:
        # =================================================================================
        # FOLDED PAPER WEDGE & SILVER SCISSOR BLADES (Front top corner, chewed by snips!)
        # =================================================================================
        vis = 1.0 - 0.70 * breath
        corner_idx = s.drops % 2
        cx = 1.0 if corner_idx == 0 else -1.0
        wr = st["wedge_r"][corner_idx]

        wedge_size = (1.12 + 0.14 * st["bass"]) * (1.0 - 0.42 * breath)
        near_w = np.flatnonzero(wr < wedge_size + 0.12)
        if near_w.size:
            wn = wr[near_w]
            chew_pat = np.sin(wn * 16.0 + st["chew"] * 1.4 + (x[near_w] - y[near_w]) * 5.0)
            notch_cut = (chew_pat > (0.48 - 0.22 * min(1.0, st["chew"] / 8.0))) & (wn > 0.30)
            paper_body = np.clip((wedge_size - wn) * 12.0, 0.0, 1.0) * (~notch_cut).astype(np.float32)
            fold_crease = np.clip((0.10 - np.abs(wn - wedge_size * 0.55)) * 20.0, 0.0, 1.0) * (wn < wedge_size)
            paint_max(rgb, c["frost"], paper_body * (0.62 + 0.42 * s.drive) * alive * vis, near_w)
            paint_max(rgb, c["paper"], np.maximum(fold_crease, paper_body * (wn < 0.45)) * (0.68 + 0.32 * st["note_glow"]) * alive * vis, near_w)
            choir_lvl = max(breath * 0.72, h.level * 0.65)
            paint(rgb, c["choir"], paper_body * choir_lvl * 0.48 * alive, near_w)

        if snip_hit > 0.05:
            jaw = 0.50 * np.exp(-st["snip_t"] * 4.5)
            dx, dy = x[fr] - cx * 0.85, y[fr] - 0.85
            in_reach = wr[fr] < 1.45
            for sign in (-1.0, 1.0):
                ang_b = st["snip_ang"] + sign * jaw
                d_blade = np.abs(dx * np.sin(ang_b) - dy * np.cos(ang_b))
                blade = np.clip((0.085 - d_blade) * 28.0, 0.0, 1.0) * in_reach
                paint_max(rgb, c["silver"], blade * snip_hit * 1.1 * alive, fr)

        floor_f = (y[fr] < -0.88) & (np.abs(np.sin(x[fr] * 8.0 + st["chew"] * 0.7)) > 0.44)
        paint_max(rgb, c["frost"], floor_f.astype(np.float32) * (0.42 + 0.45 * st["bass"]) * alive * vis, fr)
    else:
        # =================================================================================
        # UNFOLDED DROP: ONE ENORMOUS SIX-ARMED GLACIAL SNOWFLAKE WHEELING ACROSS THE CUBE!
        # =================================================================================
        fa = np.float32(alive * (0.92 + 0.25 * s.drive))

        twist_z = 0.55 * np.sin(st["clock"] * 0.22) if act == 2 else (0.16 * np.sin(st["clock"] * 0.18) if act == 0 else 0.0)
        arm_w = 0.28 + 0.09 * k_hit + 0.06 * st["bass"]
        spine_w = 0.095 + 0.035 * max(k_hit, st["note_glow"])
        outer, spine, c3 = fast_flake(st, st["spin"], twist_z, arm_w, spine_w, 1.0 + 0.5 * st["bass"])

        if st["unfold"] < 0.45:
            u_mask = ((y > -0.25) | (z > 0.55)).astype(np.float32)
            outer *= u_mask
            spine *= u_mask
        elif st["unfold"] < 0.95:
            u_mask = (z > -0.35).astype(np.float32)
            outer *= u_mask
            spine *= u_mask

        if act == 3:
            triad_a = (c3 >= 0.0).astype(np.float32)
            triad_w = triad_a * (0.50 + 0.85 * k_hit) + (1.0 - triad_a) * (0.50 + 0.85 * snap_hit)
            paint_max(rgb, c["frost"], outer * triad_w * front_w * fa)
            paint_max(rgb, c["choir"], outer * (1.0 - triad_a) * (0.45 + 0.65 * snap_hit) * front_w * fa)
            paint_max(rgb, c["paper"], spine * triad_w * 0.95 * front_w * fa)
        else:
            paint_max(rgb, c["frost"], outer * (0.78 + 0.42 * k_hit) * front_w * fa)
            paint_max(rgb, c["paper"], spine * (0.72 + 0.45 * max(k_hit, st["note_glow"])) * front_w * fa)

        if act == 1:
            sh_outer, _, _ = fast_flake(st, -st["spin"] * 1.15 + 0.52, 0.0, 0.22, 0.07, 0.8)
            paint_max(rgb, c["indigo"], sh_outer * (1.0 - outer) * 0.92 * fa)
            paint_max(rgb, c["choir"], (sh_outer * outer) * 1.05 * front_w * fa)

        # Depth rails carry deep indigo & frost crystalline ridges linking front & back flake
        z_rib = np.clip((0.14 + 0.06 * st["bass"] - np.abs((z[zr] * 0.95 - st["spin"] * 0.5) % 1.0 - 0.5)) * 18.0, 0.0, 1.0)
        paint_max(rgb, c["indigo"], z_rib * 0.72 * fa, zr)
        paint_max(rgb, c["frost"], z_rib * (0.35 + 0.65 * k_hit) * fa, zr)

        if second:
            r_f = st["r_xy"][fr]
            ring_p = 0.35 + 1.15 * min(1.0, st["snap"] * 1.8)
            hex_r = r_f * (1.0 + 0.14 * (2.0 * np.square(c3[fr]) - 1.0))
            ripple = np.clip((0.18 - np.abs(hex_r - ring_p)) * 14.0, 0.0, 1.0) * snap_hit
            paint_max(rgb, c["choir"], np.maximum(outer[fr] * 0.55, ripple * 1.05) * fa, fr)
        elif st["snap"] < 0.60:
            snap_r = min(1.05, st["snap"] * 2.2)
            snap_ring = np.clip((0.20 - np.abs(np.abs(x[fr]) - snap_r)) * 14.0, 0.0, 1.0) * snap_hit
            paint_max(rgb, c["choir"], snap_ring * 0.88 * fa, fr)
            paint_max(rgb, c["paper"], (snap_ring > 0.65) * 0.85 * fa, fr)

        if st["unfold"] < 2.2:
            bloom_r = 0.25 + 1.25 * st["unfold"]
            bloom = np.clip((0.28 - np.abs(st["r_xy"][fr] - bloom_r)) * 12.0, 0.0, 1.0) * np.clip((2.2 - st["unfold"]) / 1.1, 0.0, 1.0)
            paint_max(rgb, c["frost"], bloom * 1.1 * alive, fr)
            paint_max(rgb, c["choir"], (bloom > 0.5) * 0.95 * alive, fr)

        if st["pad_snip"] > 0.04:
            ca, sa = float(np.cos(st["snip_ang"])), float(np.sin(st["snip_ang"]))
            slash = np.clip((0.09 - np.abs(x[fr] * ca + y[fr] * sa)) * 24.0, 0.0, 1.0)
            paint_max(rgb, c["silver"], slash * st["pad_snip"] * 1.1 * fa, fr)

    rgb *= s.light

    # =====================================================================================
    # HERO & DANCING DIAMOND OFFCUTS (Fast edge-route diamonds!)
    # =====================================================================================
    n_active = NUM_OFFCUTS if (unfolded or flurry_hold) else 8
    dot_half = (0.042 + 0.018 * st["note_glow"] + (0.018 if flurry_hold else 0.0)) * min(1.45, snow_k)
    dot_bright = np.float32((0.78 + 0.42 * st["note_glow"] + 0.22 * h.level) * alive * s.hero_light)
    step_sign = -1.0 if unfolded else 1.0
    spd_mult = (0.52 + 0.65 * s.drive + 0.55 * snap_hit + (0.45 if flurry_hold else 0.0)) if unfolded else (0.28 + 0.25 * s.drive)
    if second and unfolded:
        spd_mult *= 1.25
    inv_half = np.float32(1.0 / max(dot_half, 1e-3))

    for idx_o in range(n_active):
        one = st["offcuts"][idx_o]
        one[1] = (one[1] + beats * way * step_sign * one[2] * spd_mult) % 1.0
        spot, along = st["routes"][one[0]]
        gap = np.abs(along - one[1])
        hit = np.flatnonzero(gap < dot_half)
        if hit.size:
            w = (1.0 - gap[hit] * inv_half) * dot_bright
            tone = c["choir"] if (flurry_hold or one[3] == 2) else c["silver"]
            idx = spot[hit]
            for k in range(3):
                rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * w)

    if unfolded and (st["note_glow"] > 0.12 or h.on):
        tip_ang = (st["chew"] * TAU / 6.0) - st["spin"]
        tx, ty = float(np.cos(tip_ang) * 0.96), float(np.sin(tip_ang) * 0.96)
        tip_d = np.hypot(x[fr] - tx, y[fr] - ty)
        star_tip = np.clip((0.30 + 0.14 * st["note_glow"] - tip_d) * 11.0, 0.0, 1.0)
        hl = max(st["note_glow"], 0.65 * h.level) * alive * s.hero_light
        paint_max(rgb, c["choir"], star_tip * 0.85 * hl, fr)
        paint_max(rgb, c["silver"], (star_tip > 0.52) * 1.15 * hl, fr)
