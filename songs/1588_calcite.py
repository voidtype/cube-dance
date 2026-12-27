"""Everything seen through a lump of calcite. A plain white ray climbs a front post in the dark
while a clear slanting calcite block slides over it and splits it into two beams that never quite
touch: seafoam holding still and pale violet circling its twin. In the build the block pulls taut
across the front face and narrows the ray. At the drop a sharp cleavage wave sweeps through, the
calcite swallows the frame, and a second whole wireframe cube leans out of the first in seafoam
and pale violet while the original white cube fades away, jolting on snares, pulling wider on the
bass, and flipping polarity in later drops."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Beyond Reality - Original",
    "artist": "The Upbeats",
    "bpm": 174.0,
    "seconds": 322,
}
SWATCHES = {
    "ray": "#f4f8fa",
    "seafoam": "#24f2c8",
    "violet": "#b688ff",
    "crystal": "#6ad4ea",
    "glint": "#efe6ff",
}
KNOBS = {
    "split": Knob(1.0, 0.2, 2.0),
    "crystal": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "cleave": Pad("fire", "glint"),
    "twin": Pad("hold", "violet"),
}


def rot_mat(yaw, pitch, roll):
    a, b = np.cos(yaw), np.sin(yaw)
    c, d = np.cos(pitch), np.sin(pitch)
    e, g = np.cos(roll), np.sin(roll)
    ry = np.array([[a, 0.0, -b], [0.0, 1.0, 0.0], [b, 0.0, a]], np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, d], [0.0, -d, c]], np.float32)
    rz = np.array([[e, g, 0.0], [-g, e, 0.0], [0.0, 0.0, 1.0]], np.float32)
    return (rz @ rx @ ry).T


def edge_d2(q, half=1.30):
    """Squared distance from points q to the 12 edges of a cube of half-size ``half``."""
    dx = np.abs(q[:, 0]) - np.float32(half)
    dy = np.abs(q[:, 1]) - np.float32(half)
    dz = np.abs(q[:, 2]) - np.float32(half)
    dx *= dx
    dy *= dy
    dz *= dz
    return np.minimum(dy + dz, np.minimum(dx + dz, dx + dy))


def add_rgb(rgb, mask, colour, idx=None):
    lit = np.flatnonzero(mask > 0.025)
    if lit.size:
        m = mask[lit]
        t = lit if idx is None else idx[lit]
        rgb[t, 0] += m * colour[0]
        rgb[t, 1] += m * colour[1]
        rgb[t, 2] += m * colour[2]


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    pn = (p / 1.3).astype(np.float32)
    fpl = np.flatnonzero(at.post & (pn[:, 2] > 0.7) & (pn[:, 0] < -0.7))
    fpr = np.flatnonzero(at.post & (pn[:, 2] > 0.7) & (pn[:, 0] > 0.7))
    front_idx = np.flatnonzero(pn[:, 2] > 0.45)
    front_rails = np.flatnonzero(cube.rails & (pn[:, 2] > 0.72))
    front_bot = np.flatnonzero(cube.rails & (pn[:, 2] > 0.72) & (pn[:, 1] < -0.72))
    # Two alternating diagonal pairs of front corners for snare hits
    fc_a = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & ((pn[:, 0] * pn[:, 1]) < 0))
    fc_b = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & ((pn[:, 0] * pn[:, 1]) > 0))
    # Front post outer strips (for razor-thin initial white ray)
    fpl_y = p[fpl, 1].copy()
    fpr_y = p[fpr, 1].copy()
    f_px = p[front_idx].copy()
    # Rhombohedral calcite cleavage axis
    cnorm = np.array([0.62, 0.54, 0.57], np.float32)
    cnorm /= np.linalg.norm(cnorm)
    proj_c = (p @ cnorm).astype(np.float32)
    kick_coord_a = (p[front_idx, 1] * 0.85 + p[front_idx, 0] * 0.32).astype(np.float32)
    kick_coord_b = (p[front_idx, 1] * 0.85 - p[front_idx, 0] * 0.32).astype(np.float32)
    d_sw = np.linalg.norm(p - np.array([0.0, 0.0, 1.15], np.float32), axis=1).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 920),
        "score": Score(),
        "at": at,
        "p": p,
        "pn": pn,
        "fpl": fpl,
        "fpr": fpr,
        "fpl_y": fpl_y,
        "fpr_y": fpr_y,
        "front_idx": front_idx,
        "f_px": f_px,
        "frails": front_rails,
        "fbot": front_bot,
        "fc_a": fc_a,
        "fc_b": fc_b,
        "proj_c": proj_c,
        "kca": kick_coord_a,
        "kcb": kick_coord_b,
        "d_sw": d_sw,
        "clock": 0.0,
        "orbit": 0.0,
        "ray_y": -1.3,
        "swallow": 99.0,
        "cleave": 99.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "note_age": 9.0,
        "note_y": 0.0,
        "note_side": 1.0,
        "orig_fade": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    p, pn, at = st["p"], st["pn"], st["at"]

    if f.discontinuity:
        st.update(
            clock=0.0, orbit=0.0, ray_y=-1.3, swallow=99.0, cleave=99.0,
            kick=9.0, snap=9.0, bass=0.0, note_age=9.0, orig_fade=1.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.10 + 3.2 * f.energy)
    split_k = f.knob["split"]
    crys_k = f.knob["crystal"]
    twin_hold = f.pad["twin"].held

    st["clock"] += beats * way
    st["orbit"] += beats * way * (0.45 + 0.70 * s.drive + 0.50 * s.storm)
    st["ray_y"] = (st["ray_y"] + beats * way * (0.26 + 0.22 * s.drive)) % 2.6

    if s.drop:
        st["swallow"] = 0.0
        st["cleave"] = 0.0
        st["snap_dir"] *= -1.0
    st["swallow"] += beats
    if f.pad["cleave"].pressed and st["cleave"] > 1.2:
        st["cleave"] = 0.0
    st["cleave"] += beats

    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
    else:
        st["snap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    if h.note:
        st["note_age"] = 0.0
        st["note_y"] = (h.pitch * 2.0 - 1.0) * 1.0
        st["note_side"] = -st["note_side"]
    else:
        st["note_age"] += beats

    raging = s.storm > 0.5 or s.since < 16.0 or twin_hold
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # Hold the build down in the 10 beats before a drop so the drop opens dramatically wider
    pre_drop = 0.0
    if 0.0 < s.togo < 12.0 and s.since > 8.0 and not twin_hold:
        pre_drop = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))
    build_hold = 1.0 - 0.62 * pre_drop

    # Original white ray fades out once the drop's calcite swallows the cube
    want_orig = 0.0 if (raging and st["swallow"] > 1.0) or twin_hold else (1.0 - 0.55 * pre_drop)
    st["orig_fade"] += (want_orig - st["orig_fade"]) * (1.0 - np.exp(-beats / 1.5))
    orig_fade = st["orig_fade"]

    # Polarity swap on later drops
    swap = second and (act % 2 == 1)
    c_ord = c["violet"] if swap else c["seafoam"]
    c_ext = c["seafoam"] if swap else c["violet"]

    # --- 1. STARK WHITE RAY & SLANTING CALCITE BLOCK (Intro / Breakdown / Build) ---
    calm_amt = max(0.0, 1.0 - s.storm) * (0.0 if twin_hold else 1.0)
    if calm_amt > 0.02:
        head_l = (st["ray_y"] % 2.6) - 1.3
        # One plain white line climbs the front-left post; front-right joins once beat drives
        diff_l = (head_l - st["fpl_y"] + 1.3) % 2.6 - 1.3
        line_l = np.clip(1.0 - np.abs(diff_l) / (0.58 * (1.0 - 0.4 * pre_drop)), 0.0, 1.0)
        line_l = np.maximum(line_l, 0.18 * (1.0 - pre_drop))
        add_rgb(rgb, line_l * orig_fade * calm_amt * alive * build_hold, c["ray"], st["fpl"])

        if s.drive > 0.25:
            diff_r = (head_l + 1.3 - st["fpr_y"] + 1.3) % 2.6 - 1.3
            line_r = np.clip(1.0 - np.abs(diff_r) / (0.52 * (1.0 - 0.4 * pre_drop)), 0.0, 1.0)
            add_rgb(rgb, line_r * (s.drive - 0.2) * orig_fade * calm_amt * alive * build_hold, c["ray"], st["fpr"])

        # Clear slanting calcite rhomb sliding across the front face
        bx = 0.92 * np.sin(st["clock"] * 0.19) * (1.0 - 0.65 * pre_drop)
        by = 0.58 * np.cos(st["clock"] * 0.15) * (1.0 - 0.45 * pre_drop)
        bz = 1.05
        R_blk = rot_mat(0.24 * np.sin(st["clock"] * 0.11), 0.44, 0.36)
        q_f = (st["f_px"] - np.array([bx, by, bz], np.float32)) @ R_blk
        hw = np.float32((0.62 + 0.18 * s.drive) * crys_k * (1.0 - 0.32 * pre_drop))
        hh = np.float32(0.50 * crys_k * (1.0 - 0.25 * pre_drop))
        hd = np.float32(0.46 * crys_k)
        # Signed distance to box on front half only (fast!)
        qx = np.abs(q_f[:, 0]) - hw
        qy = np.abs(q_f[:, 1]) - hh
        qz = np.abs(q_f[:, 2]) - hd
        d_blk = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2) + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)

        # Crisp thin crystal rim
        rim = np.clip(1.0 - np.abs(d_blk) / 0.055, 0.0, 1.0)
        add_rgb(rgb, rim * (0.52 + 0.35 * s.drive) * calm_amt * alive * build_hold, c["crystal"], st["front_idx"])

        # Inside the calcite block: white ray vanishes and splits into TWO separate lines (seafoam still, violet circling)
        in_blk = np.clip(-d_blk * 14.0, 0.0, 1.0)
        if np.any(in_blk > 0.04):
            fi = st["front_idx"]
            fp = st["f_px"]
            ang = st["orbit"] * 1.45
            sep = (0.30 + 0.16 * bass) * split_k
            ox, oy = np.float32(sep * np.cos(ang)), np.float32(sep * np.sin(ang))
            # Ordinary beam: stays anchored right on the front posts inside the crystal
            d_ord = np.minimum(np.abs(fp[:, 0] + 1.3), np.abs(fp[:, 0] - 1.3))
            # Extraordinary twin: circles around the ordinary beam with a sharp dark gap between them
            d_ext = np.minimum(
                np.hypot(fp[:, 0] + 1.3 - ox, np.minimum(np.abs(fp[:, 1] - oy), 0.35) * 0.3),
                np.hypot(fp[:, 0] - 1.3 - ox, np.minimum(np.abs(fp[:, 1] - oy), 0.35) * 0.3),
            )
            ord_m = in_blk * np.clip((0.14 - d_ord) * 18.0, 0.0, 1.0)
            ext_m = in_blk * np.clip((0.18 - np.abs(d_ext - 0.18)) * 16.0, 0.0, 1.0)
            ext_m *= np.clip((d_ord - 0.18) * 16.0, 0.0, 1.0)  # never quite touching!
            # Suppress the original white where refracted
            rgb[fi] *= (1.0 - 0.85 * in_blk * calm_amt)[:, None]
            add_rgb(rgb, ord_m * (1.05 + 0.3 * ear.thump) * calm_amt * alive * build_hold, c_ord, fi)
            add_rgb(rgb, ext_m * (1.0 + 0.35 * bass) * calm_amt * alive * build_hold, c_ext, fi)

    # --- 2. THE DROP: LEANING SECOND CUBE (Birefringent Wireframe Twin) ---
    twin_amt = 1.0 if twin_hold else max(s.storm, 1.0 if st["swallow"] < 14.0 else 0.0)
    # In driving verses, only a subtle hint on front face; full double cube erupts at the drop
    drive_hint = max(0.0, (s.drive - 0.55) * 0.55) * (1.0 - pre_drop)
    show_twin = max(twin_amt, drive_hint)

    if show_twin > 0.04:
        snap_jolt = np.exp(-st["snap"] / 0.50) * st["snap_dir"]
        if act == 0:
            yaw_t = (0.30 + 0.16 * bass) * split_k + 0.15 * snap_jolt
            pit_t = 0.24 * np.sin(st["orbit"] * 0.45) * split_k
            rol_t = (0.28 + 0.12 * np.cos(st["orbit"] * 0.35)) * split_k
            off_t = np.array([0.22 * split_k * np.cos(st["orbit"] * 0.45), 0.12 * np.sin(st["orbit"] * 0.35), 0.16 * split_k], np.float32)
        elif act == 1:
            a = st["orbit"] * 0.62
            yaw_t = 0.36 * np.cos(a) * split_k + 0.14 * snap_jolt
            pit_t = 0.32 * np.sin(a) * split_k
            rol_t = 0.26 * np.sin(a * 0.7) * split_k
            off_t = np.array([0.28 * np.cos(a) * split_k, 0.20 * np.sin(a) * split_k, 0.14 * np.cos(a * 0.5)], np.float32)
        elif act == 2:
            yaw_t = 0.18 * snap_jolt + 0.14 * np.sin(st["orbit"] * 0.5)
            pit_t = (0.38 + 0.16 * bass) * split_k
            rol_t = 0.24 * st["snap_dir"] * split_k
            off_t = np.array([0.18 * st["snap_dir"] * split_k, -0.16 * bass, 0.24 * split_k], np.float32)
        else:
            flip = 1.0 if (ear.beats // 8) % 2 == 0 else -1.0
            yaw_t = (0.42 * flip + 0.16 * snap_jolt) * split_k
            pit_t = (0.30 + 0.14 * bass) * split_k
            rol_t = 0.34 * flip * split_k
            off_t = np.array([0.26 * flip * split_k, 0.16 * np.sin(st["orbit"] * 0.75), 0.20 * split_k], np.float32)

        # Extraordinary leaning cube (pale violet) — razor-sharp intersection beams so cube stays mostly dark!
        q_ext = (p - off_t) @ rot_mat(yaw_t, pit_t, rol_t)
        d2_ext = edge_d2(q_ext, 1.30)
        w_ext = np.float32((0.125 + 0.045 * twin_amt + 0.045 * bass) * crys_k * (1.0 - 0.35 * pre_drop))
        ext_m = np.clip((w_ext * w_ext - d2_ext) / (w_ext * w_ext * 0.45 + 1e-5), 0.0, 1.0)

        # Ordinary cube (seafoam) — slight opposite lean, crisp dark cleavage between seafoam & violet
        q_ord = (p + off_t * np.float32(0.45)) @ rot_mat(-yaw_t * 0.42, -pit_t * 0.36, -rol_t * 0.38)
        d2_ord = edge_d2(q_ord, 1.30)
        w_ord = np.float32((0.105 + 0.035 * twin_amt + 0.035 * ear.thump) * crys_k * (1.0 - 0.35 * pre_drop))
        ord_m = np.clip((w_ord * w_ord - d2_ord) / (w_ord * w_ord * 0.45 + 1e-5), 0.0, 1.0)

        # Enforce "never quite touching": carve a hard dark optical gap wherever they come close
        gap_cut = np.float32((w_ext + 0.07) ** 2)
        ord_clean = ord_m * (d2_ext > gap_cut)
        ext_clean = ext_m * (d2_ord > np.float32((w_ord + 0.05) ** 2))

        # Before storm (drive_hint only), confine twin preview to front half so verses stay sleek
        if twin_amt < 0.05:
            fmask = (pn[:, 2] > 0.25).astype(np.float32)
            ord_clean *= fmask
            ext_clean *= fmask

        pw = show_twin * alive * build_hold * (0.78 + 0.34 * twin_amt)
        add_rgb(rgb, ord_clean * pw * (0.95 + 0.25 * ear.thump), c_ord)
        add_rgb(rgb, ext_clean * pw * (1.05 + 0.25 * bass), c_ext)

    # --- 3. KICK, SNARE, BASS & HATS (DnB power on front face whenever s.drive is high) ---
    go = s.drive * alive * build_hold
    if go > 0.10:
        # KICK: sharp twin cleavage band shooting up the front half (seafoam, dark gap, violet)
        if st["kick"] < 0.95:
            prog = -1.30 + 2.90 * st["kick"]
            coord = st["kca"] if st["snap_dir"] > 0 else st["kcb"]
            lead_b = np.clip(1.0 - np.abs(coord - prog) / (0.13 + 0.05 * twin_amt), 0.0, 1.0)
            lag_b = np.clip(1.0 - np.abs(coord - (prog - 0.34 * split_k)) / 0.11, 0.0, 1.0)
            fk = float(np.clip((0.95 - st["kick"]) / 0.65, 0.0, 1.0)) * go * (0.75 + 0.35 * twin_amt)
            add_rgb(rgb, lead_b * fk, c_ord, st["front_idx"])
            add_rgb(rgb, lag_b * fk * 0.90, c_ext, st["front_idx"])

        # SNARE: alternating diagonal front corner pair (crisp double-refraction bracket, zero whole-cube strobe)
        if st["snap"] < 0.80:
            sf = float(np.exp(-st["snap"] / 0.36)) * go * (0.85 + 0.30 * twin_amt)
            fc = st["fc_a"] if st["snap_dir"] > 0 else st["fc_b"]
            rgb[fc] += c_ext * (0.95 * sf)
            rgb[fc] += c["glint"] * (0.35 * sf)

        # BASS: heavy refracted seafoam/violet pulse along the front floor rail only
        if bass > 0.18:
            fb = st["fbot"]
            wave_b = np.clip(np.sin(p[fb, 0] * 2.6 - st["orbit"] * 2.4) * 1.4, 0.0, 1.0)
            wave_v = np.clip(-np.sin(p[fb, 0] * 2.6 - st["orbit"] * 2.4) * 1.4, 0.0, 1.0)
            b_str = bass * go * (0.70 + 0.40 * twin_amt)
            rgb[fb] += (wave_b * b_str)[:, None] * c_ord
            rgb[fb] += (wave_v * b_str)[:, None] * c_ext

        # HATS: crisp internal-reflection glints on front rails
        if ear.air > 0.22 and pre_drop < 0.5:
            tick = int(st["clock"] * 4)
            spark = ((at.grain[st["frails"]] + 0.37 * tick) % 1.0) < (0.06 * ear.air * go)
            if np.any(spark):
                rgb[st["frails"][spark]] = np.maximum(rgb[st["frails"][spark]], c["ray"] * (0.85 * alive))

    # --- 4. DROP SWALLOW & CLEAVE PAD (crisp seafoam + violet twin cleavage shell, NOT white wash) ---
    if st["swallow"] < 2.2:
        rad = 0.30 + 1.70 * st["swallow"]
        shell_o = np.clip(1.0 - np.abs(st["d_sw"] - rad) / 0.18, 0.0, 1.0)
        shell_e = np.clip(1.0 - np.abs(st["d_sw"] - (rad - 0.38)) / 0.16, 0.0, 1.0)
        fs = float(np.clip((2.2 - st["swallow"]) / 1.2, 0.0, 1.0))
        add_rgb(rgb, shell_o * fs * 1.15, c_ord)
        add_rgb(rgb, shell_e * fs * 1.10, c_ext)
    elif st["cleave"] < 2.0:
        pos = -1.55 + 1.65 * st["cleave"]
        plane_a = np.clip(1.0 - np.abs(st["proj_c"] - pos) / 0.12, 0.0, 1.0)
        plane_b = np.clip(1.0 - np.abs(st["proj_c"] - (pos - 0.28 * split_k)) / 0.11, 0.0, 1.0)
        fc_fade = float(np.clip((2.0 - st["cleave"]) / 1.0, 0.0, 1.0))
        add_rgb(rgb, plane_a * fc_fade, c_ord)
        add_rgb(rgb, plane_b * fc_fade * 0.95, c_ext)

    # Fade before drop
    rgb *= (s.light * (1.0 - 0.30 * h.shine * (0.30 if raging else 0.65)))

    # --- 5. HERO LAST: refracted double-note shaft on the front face ---
    if st["note_age"] < 1.3 or h.on:
        ng = max(np.exp(-st["note_age"] / 0.42), 0.50 * h.level if h.on else 0.0)
        ny = st["note_y"]
        sep_y = 0.24 * split_k
        fi = st["front_idx"]
        fp = st["f_px"]
        hl = ng * s.hero_light * alive
        entry = (fp[:, 0] * st["note_side"] > 0.90) & (np.abs(fp[:, 1] - ny) < 0.18)
        ord_s = (np.abs(fp[:, 1] - (ny - sep_y)) < 0.10) & (fp[:, 2] > 0.85)
        ext_s = (np.abs(fp[:, 1] - (ny + sep_y)) < 0.10) & (fp[:, 2] > 0.85)
        if np.any(ord_s):
            idx = fi[ord_s]
            rgb[idx] = np.maximum(rgb[idx] * 0.35, c_ord * (1.15 * hl))
        if np.any(ext_s):
            idx = fi[ext_s]
            rgb[idx] = np.maximum(rgb[idx] * 0.35, c_ext * (1.15 * hl))
        if np.any(entry):
            idx = fi[entry]
            rgb[idx] = np.maximum(rgb[idx], c["ray"] * (1.30 * hl))
