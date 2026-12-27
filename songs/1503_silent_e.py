"""Silent E: the letter that says nothing until the drop.

Three chalk bars and the left front post form an E on the front face, always unlit before the drop,
with only its crisp chalk-slate shadow outlining its negative space. Beside it on the right front
post and outer rails, every short electric-lemon stroke triggered by a stab or note stretches long.
In the build the shadow tightens and darkens around the silent letter. At the drop the E finally
opens its mouth: its three bars ignite in chalk white and electric lemon and shoot straight through
the cube to the far back face. Across the jump-up drum and bass, kicks fire triple bar volleys
through the depth rails, snares stretch blinding lemon bars across the right front face, bass wobbles
chomp the top and bottom jaws, and the second drop fires twin opposing front and back Es through
each other."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Silent E",
    "artist": "Konichi",
    "bpm": 174.0,
    "seconds": 271,
}
SWATCHES = {
    "chalk": "#eaf0fa",
    "slate": "#3d5c78",
    "lemon": "#e6ff00",
    "lime": "#88ff00",
    "spark": "#ffffff",
}
KNOBS = {
    "stretch": Knob(1.0, 0.3, 1.8),
    "voice": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "speak": Pad("fire", "chalk"),
    "mute": Pad("hold", "slate"),
}


def add(rgb, col, mask, where=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += col[k] * w


def stamp(rgb, col, mask, where=None, cut=0.92):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        keep = 1.0 - cut * np.minimum(1.0, w)
        rgb[idx] *= keep[:, None]
        for k in range(3):
            rgb[idx, k] += col[k] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    front = np.flatnonzero(z > 0.78)
    back = np.flatnonzero(z < -0.78)
    # The letter E on the front face:
    # Spine = left front post; top bar = top front rail (left to mid-right);
    # bottom bar = bottom front rail (left to mid-right); middle tooth = center of left front post
    e_spine = np.flatnonzero(at.post & (z > 0.78) & (x < -0.78))
    e_top = np.flatnonzero(~at.post & (z > 0.78) & (y > 0.80) & (x < 0.48))
    e_bot = np.flatnonzero(~at.post & (z > 0.78) & (y < -0.80) & (x < 0.48))
    # Shadow halo just behind/beside the E: left & right depth rails (front 3/4) + outer tips of the E bars
    e_shadow_depth = np.flatnonzero(~at.post & (x < -0.78) & (z > -0.68) & (z < 0.86))
    e_shadow_back = np.flatnonzero((z < -0.78) & (x < -0.76))
    e_shadow_tips = np.flatnonzero(
        (z > 0.78)
        & (
            ((np.abs(y) > 0.80) & (x >= 0.28) & (x < 0.72))
            | (at.post & (x < -0.78) & (np.abs(np.abs(y) - 0.20) < 0.16))
        )
    )
    # Right side of front face: where short lemon vowel strokes stand beside the E and get stretched long!
    right_post = np.flatnonzero(at.post & (z > 0.78) & (x > 0.78))
    right_caps = np.flatnonzero((z > 0.78) & (x > 0.35) & (np.abs(y) > 0.78))
    # Depth rails running straight through the cube from front (+1) to back (-1) for the 3 shooting bars!
    depth_rails = np.flatnonzero(~at.post & (np.abs(x) > 0.76))
    right_depth = np.flatnonzero(~at.post & (x > 0.76))
    # All 4 posts (mid-height band carries the middle bar of the E shooting front -> back!)
    posts = np.flatnonzero(at.post)
    back_e = np.flatnonzero(
        (z < -0.78) & ((x < -0.76) | ((np.abs(y) > 0.78) & (x < 0.65)))
    )
    back_right = np.flatnonzero((z < -0.78) & (x > 0.25))
    return {
        "hero": Hero("stab", 350, 1450),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "back": back,
        "e_spine": e_spine,
        "e_top": e_top,
        "e_bot": e_bot,
        "e_shadow_depth": e_shadow_depth,
        "e_shadow_back": e_shadow_back,
        "e_shadow_tips": e_shadow_tips,
        "right_post": right_post,
        "right_caps": right_caps,
        "depth_rails": depth_rails,
        "right_depth": right_depth,
        "posts": posts,
        "back_e": back_e,
        "back_right": back_right,
        "clock": 0.0,
        "open_age": 99.0,
        "back_hit": 0.0,
        "shots": [],  # [z_pos, dir (-1 front->back, +1 back->front), amp, is_lemon]
        "strokes": [],  # [age, centre_y, pitch] short lemon strokes that stretch long!
        "snap_age": 9.0,
        "snap_y": 0.0,
        "snap_n": 0,
        "bass": 0.0,
        "stab": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else (-1 if f.reverse else 1)
    stretch_k = f.knob["stretch"]
    voice_k = f.knob["voice"]
    muted = f.pad["mute"].held

    if f.discontinuity:
        st.update(open_age=99.0, back_hit=0.0, snap_age=9.0, bass=0.0, stab=0.0)
        st["shots"].clear()
        st["strokes"].clear()

    alive = min(1.0, 0.08 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["open_age"] += beats
    st["back_hit"] *= np.exp(-beats / 1.4)
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    if ear.snap:
        st["snap_n"] += 1
        st["snap_y"] = (-0.50, 0.45, 0.0, -0.25)[st["snap_n"] % 4]

    low_in = max(ear.rumble, f.audio.bass)
    st["bass"] += (low_in - st["bass"]) * (1 - np.exp(-dt / (0.025 if low_in > st["bass"] else 0.10)))

    if h.note:
        st["stab"] = 1.0
        # Spawn a short lemon stroke beside the E that will stretch long!
        cy = -0.60 + 1.20 * float(h.pitch)
        st["strokes"] = st["strokes"][-2:] + [[0.0, cy, float(h.pitch)]]
    st["stab"] *= np.exp(-beats / 0.65)
    for sk in st["strokes"]:
        sk[0] += beats
    st["strokes"] = [sk for sk in st["strokes"] if sk[0] < 3.2]

    # Section state: silent before drop / in breakdowns; speaking wide open in drops & chorus!
    pre_drop = s.togo < 16 and s.since > 8
    in_drop = (not muted) and ((s.storm > 0.55 and s.drops > 0) or st["open_age"] < 16.0)
    driving = (not pre_drop) and (in_drop or (s.drive > 0.55 and s.calm < 2.0 and s.drops > 0))
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4

    if s.drop or f.pad["speak"].pressed:
        st["open_age"] = 0.0
        st["back_hit"] = 1.0
        st["shots"] = [[1.05, -1.0, 1.38, False], [0.45, -1.0, 1.22, True], [-0.15, -1.0, 1.05, False]]
        if second and s.drop:
            st["shots"].append([-1.05, 1.0, 1.32, True])

    if pre_drop:
        build_dim = float(np.clip(s.togo / 11.0, 0.16, 0.65))
    else:
        build_dim = 1.0

    # Kick fires triple bar volleys through the cube when the E is speaking!
    if ear.kick and in_drop:
        if act == 3:
            st["shots"] = st["shots"][-4:] + [[-1.08, 1.0, 1.25, bool(st["snap_n"] % 2)]]
        else:
            st["shots"] = st["shots"][-4:] + [[1.08, -1.0, 1.30, False]]
            if second:
                st["shots"] = st["shots"][-5:] + [[-1.08, 1.0, 1.20, True]]
    for sh in st["shots"]:
        sh[0] += beats * 2.1 * sh[1]
        if sh[1] < 0 and -1.05 < sh[0] < -0.72:
            st["back_hit"] = max(st["back_hit"], 0.95)
    st["shots"] = [sh for sh in st["shots"] if -1.55 < sh[0] < 1.55]

    x, y, z = st["x"], st["y"], st["z"]

    # --- 1. THE SILENT E (Pre-drop / Breakdown / Muted / Act 1 Negative-Space Flip) ---
    negative_mode = (not in_drop) or (act == 1 and st["open_age"] >= 4.0)
    if negative_mode:
        # The E itself (left post + top bar + bottom bar) stays PITCH BLACK — ONLY ITS SHADOW SHOWS!
        sd = st["e_shadow_depth"]
        sh_fade = np.clip((z[sd] + 0.65) * 0.85, 0.0, 1.0)
        sh_amp = (0.58 if not in_drop else 0.78 + 0.30 * st["bass"]) * alive * build_dim
        add(rgb, c["slate"], sh_fade * sh_amp, sd)
        # Subtle slate cast-shadow down the back-left post so the Silent E reads in 3D depth
        sb = st["e_shadow_back"]
        add(rgb, c["slate"], np.full(sb.size, 0.38 * alive * build_dim, np.float32), sb)
        # Crisp chalk edge shadow just at the open tips of the E's three bars & middle notch
        stips = st["e_shadow_tips"]
        tip_amp = (0.78 + 0.25 * ear.thump) * alive * build_dim
        add(rgb, c["chalk"], np.full(stips.size, tip_amp, np.float32), stips)

        if act == 1 and in_drop:
            # Act 1 (Negative-Space Drop!): Blaze electric lemon-lime AROUND the pitch-black E silhouette!
            fi = st["front"]
            around_e = (x[fi] > 0.36) | ((np.abs(y[fi]) < 0.74) & (np.abs(y[fi]) > 0.22) & (x[fi] > -0.70))
            wob = 0.85 + 0.45 * st["bass"] + 0.30 * ear.thump
            stamp(rgb, c["lemon"], around_e.astype(np.float32) * wob * alive, fi, cut=0.92)
            brim = (x[fi] > 0.32) & (x[fi] < 0.56) & (np.abs(y[fi]) > 0.78)
            add(rgb, c["chalk"], brim.astype(np.float32) * 1.18 * alive, fi)
            # Extend the lemon frame back along right depth rails & right back face so the negative E pops in 3D
            rd = st["right_depth"]
            stamp(rgb, c["lime"], np.full(rd.size, (0.62 + 0.35 * st["bass"]) * alive, np.float32), rd, cut=0.88)
            br = st["back_right"]
            stamp(rgb, c["lemon"], np.full(br.size, (0.68 + 0.32 * ear.thump) * alive, np.float32), br, cut=0.88)
        else:
            rc = st["right_caps"]
            add(rgb, c["slate"], np.full(rc.size, 0.36 * alive * build_dim, np.float32), rc)

    # --- 2. THE SPEAKING E (Drop & Chorus — Acts 0, 2, 3 & Drop Opening) ---
    else:
        chomp = 0.16 * st["bass"] if act == 2 else 0.0
        e_amp = (1.10 + 0.32 * ear.thump + (0.25 if st["open_age"] < 2.5 else 0.0)) * voice_k * alive
        # Left spine of the E (with bold lemon middle tooth at y=0)
        es = st["e_spine"]
        mid_tooth = np.clip((0.30 + 0.16 * st["bass"] - np.abs(y[es])) * 14.0, 0.0, 1.0)
        stamp(rgb, c["chalk"], np.full(es.size, 0.96 * e_amp, np.float32), es, cut=0.92)
        add(rgb, c["lemon"], mid_tooth * (1.0 + 0.40 * st["bass"]) * alive, es)

        # Top & bottom horizontal bars of the E (bold reach & bass chomp!)
        bar_reach = 0.44 + 0.34 * st["bass"] + (0.16 if st["open_age"] < 3.0 else 0.0) - chomp
        for bar_idx in (st["e_top"], st["e_bot"]):
            bm = np.clip((bar_reach - x[bar_idx]) * 10.0, 0.0, 1.0)
            stamp(rgb, c["chalk"], bm * e_amp, bar_idx, cut=0.92)
            tip = np.clip((0.15 - np.abs(x[bar_idx] - bar_reach)) * 18.0, 0.0, 1.0)
            add(rgb, c["lemon"], tip * 1.18 * alive, bar_idx)

        # Echoing back-face E whenever the 3 bars slam into the far wall (or always in 2nd drop!)
        back_glow = max(st["back_hit"] * 0.95, 0.80 if second else 0.45 * st["bass"])
        if back_glow > 0.08:
            be = st["back_e"]
            bcol = c["lemon"] if second else (c["chalk"] * 0.55 + c["lime"] * 0.55)
            stamp(rgb, bcol, np.full(be.size, back_glow * voice_k * alive, np.float32), be, cut=0.90)

        # Act 2 extra: elastic lemon vowel bars stretching back and forth on the front right rails
        if act == 2:
            rc = st["right_caps"]
            stretch_b = np.clip((0.28 + 0.58 * abs(np.sin(st["clock"] * 0.9))) * stretch_k, 0.18, 0.95)
            el = (x[rc] > 1.0 - stretch_b).astype(np.float32)
            stamp(rgb, c["lime"], el * (0.90 + 0.35 * ear.thump) * alive, rc, cut=0.90)

        # Sub-wobble bounce along right depth rails in high drive so the jump-up groove wraps the whole cube
        if st["bass"] > 0.22:
            rd = st["right_depth"]
            wob_wave = np.clip((0.36 + 0.35 * st["bass"] - np.abs(z[rd] - np.sin(st["clock"] * 1.1) * 0.7)) * 10.0, 0.0, 1.0)
            add(rgb, c["lime"], wob_wave * (0.45 + 0.55 * st["bass"]) * alive, rd)

    # --- 3. THE THREE BARS SHOOTING THROUGH THE CUBE (Front <-> Back along Z!) ---
    if st["shots"] and (in_drop or st["open_age"] < 8.0):
        dr = st["depth_rails"]
        zd = z[dr]
        ps = st["posts"]
        yp = y[ps]
        zp = z[ps]
        for sz, sdir, samp, is_lem in st["shots"]:
            # Thick, bold 3D shooting bars travelling straight along all 4 depth rails!
            gap = (sz - zd) * (-sdir)
            bar_m = np.clip((0.52 - np.abs(gap - 0.22)) * 9.0, 0.0, 1.0) * (gap > -0.10) * (gap < 0.78)
            col_b = c["lemon"] if is_lem else c["chalk"]
            stamp(rgb, col_b, bar_m * samp * voice_k * alive, dr, cut=0.90)
            # Middle bar of the E shoots through mid-height (y~0) of all 4 posts as sz passes!
            mid_y = np.clip((0.34 - np.abs(yp)) * 12.0, 0.0, 1.0)
            z_hit = np.clip((0.52 - np.abs(zp - sz)) * 5.0, 0.0, 1.0)
            add(rgb, c["lemon"], mid_y * z_hit * samp * 1.15 * voice_k * alive, ps)
            # Collision spark in the middle of the cube during 2nd drop when opposing Es cross!
            if second and abs(sz) < 0.30:
                mid_dr = np.clip((0.24 - np.abs(zd)) * 14.0, 0.0, 1.0)
                add(rgb, c["spark"], mid_dr * 1.05 * alive, dr)

    # --- 4. Snare: Stretched Lemon Vowel Slam on Right Front Post + Top/Bottom Right Corners ---
    snap_v = float(np.exp(-st["snap_age"] / 0.46)) if in_drop else 0.0
    if snap_v > 0.06:
        rp = st["right_post"]
        age_f = min(1.0, st["snap_age"] / 0.35)
        half_len = (0.18 + 0.68 * age_f) * stretch_k
        bar = np.clip((half_len - np.abs(y[rp] - st["snap_y"])) * 18.0, 0.0, 1.0)
        collar = np.clip((half_len + 0.14 - np.abs(y[rp] - st["snap_y"])) * 20.0, 0.0, 1.0) * (1.0 - bar)
        rgb[rp] *= (1.0 - 0.85 * collar * snap_v)[:, None]
        stamp(rgb, c["lemon"], bar * snap_v * 1.25 * alive, rp, cut=0.94)
        add(rgb, c["spark"], np.clip((0.10 - np.abs(y[rp] - st["snap_y"])) * 22.0, 0.0, 1.0) * snap_v * 1.05 * alive, rp)
        # Stretched vowel shoots right across the upper/lower right caps as it elongates!
        rc = st["right_caps"]
        cap_reach = 1.0 - (0.18 + 0.42 * age_f) * stretch_k
        cap_m = np.clip((x[rc] - cap_reach) * 14.0, 0.0, 1.0)
        stamp(rgb, c["lemon"], cap_m * snap_v * 0.95 * alive, rc, cut=0.90)

    # Fade world before drop
    rgb *= s.light

    # --- 5. HERO: Short Lemon Strokes Standing Beside the E That Stretch Long! ---
    rp = st["right_post"]
    yr = y[rp]
    rc = st["right_caps"]
    if not st["strokes"] and alive > 0.15:
        cy = 0.35 * np.sin(st["clock"] * 0.45)
        half_l = (0.16 + 0.34 * (0.5 + 0.5 * np.sin(st["clock"] * 0.9))) * stretch_k
        m = np.clip((half_l - np.abs(yr - cy)) * 18.0, 0.0, 1.0)
        stamp(rgb, c["lemon"], m * 0.88 * alive * build_dim * s.hero_light, rp, cut=0.88)

    for age, cy, _ in st["strokes"]:
        grow = 1.0 - np.exp(-age / 0.50)
        half_l = (0.12 + 0.64 * grow) * stretch_k
        fade = float(np.clip((3.2 - age) / 1.1, 0.0, 1.0)) * alive * s.hero_light * (1.0 if in_drop else build_dim)
        m = np.clip((half_l - np.abs(yr - cy)) * 20.0, 0.0, 1.0)
        stamp(rgb, c["lemon"], m * (0.98 + 0.30 * st["stab"]) * fade, rp, cut=0.92)
        # Once stretched past halfway, the long lemon stroke wraps onto the right cap rails too!
        if grow > 0.38:
            cap_w = (grow - 0.38) * 0.85 * stretch_k
            cm = np.clip((x[rc] - (1.0 - cap_w)) * 14.0, 0.0, 1.0)
            add(rgb, c["lemon"], cm * 0.72 * fade, rc)
        if age < 0.45:
            dot = np.clip((0.10 - np.abs(yr - cy)) * 24.0, 0.0, 1.0) * (1.0 - age / 0.45)
            add(rgb, c["spark"], dot * 1.15 * fade, rp)
