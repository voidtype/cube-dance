"""A petition with one demand. On the top front rail sits a single rose line of handwriting broken into
three clear words asking for tonight. Beneath it on the front posts, another hand signs in copper,
then another in plum, each with its own wobble, slant, and cursive flourish as the parchment sheet
unrolls downward toward the floor and folds away along the bottom rails toward the back.

Before a drop the roll draws tight to the top front rail under the trembling three-word demand. At
the drop the scroll breaks loose and bowls right round the cube, trailing hundreds of staggered
signatures in rose, copper, and plum across every post and rail while snares whip bright underlines
across the front face. Eight-bar scenes shift from a single bowling scroll to opposing twin rolls,
accordion paper folds, and full-choir flourishes; the second drop launches twin counter-rolling
scrolls straight out of the blackout.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love Tonight (Edit)", "artist": "SHOUSE", "bpm": 123.0, "seconds": 241}
SWATCHES = {
    "rose": "#ff3278",
    "copper": "#ff8636",
    "plum": "#9e24e0",
    "paper": "#ffecd4",
}
KNOBS = {
    "ink": Knob(1.0, 0.25, 1.5),
    "scroll": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "sign": Pad("fire", "copper"),
    "unroll": Pad("hold", "paper"),
}
TAU = 2 * np.pi


def add_idx(rgb, idx, col, amp):
    j = np.flatnonzero(amp > 0.008)
    if j.size:
        rgb[idx[j]] += amp[j].astype(np.float32)[:, None] * col


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    around = at.around.astype(np.float32)

    top_front = np.flatnonzero((y > 0.80) & (z > 0.72))
    bot_front = np.flatnonzero((y < -0.80) & (z > 0.72))
    floor_idx = np.flatnonzero(y < -0.80)
    roof_idx = np.flatnonzero(y > 0.80)
    posts_idx = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.0))
    front_all = np.flatnonzero(z > 0.68)

    # Three-word demand mask on top front rail: "YOUR  LOVE  TONIGHT" with crisp dark spaces
    tfx = x[top_front]
    w1 = np.clip((0.25 - np.abs(tfx + 0.61)) * 24.0, 0.0, 1.0)
    w2 = np.clip((0.22 - np.abs(tfx)) * 24.0, 0.0, 1.0)
    w3 = np.clip((0.25 - np.abs(tfx - 0.61)) * 24.0, 0.0, 1.0)
    three_words = np.maximum(w1, np.maximum(w2, w3)).astype(np.float32)
    # Cursive handwriting wobble baked along the three words
    word_wobble = (0.72 + 0.28 * np.sin(tfx * 26.0 + 0.7)).astype(np.float32)

    # Precomputed calligraphic slant & wobble coordinates for each post LED
    px, py, pz = x[posts_idx], y[posts_idx], z[posts_idx]
    # Different slant per post/side so left and right ends of a signature sit at natural angles
    post_slant = (py + 0.08 * px - 0.06 * pz).astype(np.float32)
    post_front_w = np.where(pz > 0, 1.0, 0.65).astype(np.float32)

    return {
        "hero": Hero("voice", 280, 1100),
        "score": Score(),
        "at": at,
        "x": x,
        "y": y,
        "z": z,
        "around": around,
        "grain": at.grain.astype(np.float32),
        "top_front": top_front,
        "bot_front": bot_front,
        "floor_idx": floor_idx,
        "roof_idx": roof_idx,
        "posts_idx": posts_idx,
        "front_posts": front_posts,
        "front_all": front_all,
        "three_words": three_words,
        "word_wobble": word_wobble,
        "post_slant": post_slant,
        "post_front_w": post_front_w,
        # Dynamic state
        "clock": 0.0,
        "sheet": 0.18,      # 0..1.6 how far the petition has unrolled down the front and along the floor
        "roll_pos": 0.25,   # azimuth of the loose bowling scroll cylinder
        "roll2_pos": 0.25,  # second counter-rolling scroll on drop 2 / act 1
        "roll_burst": 0.0,
        "sigs": 1,          # number of hands signed so far in current build/verse
        "pen_x": -1.0,      # travelling ink-pen cursor sweeping left-to-right across a signature
        "pen_y": 0.5,
        "pen_col": 0,       # 0=rose, 1=copper, 2=plum
        "pen_glow": 0.0,
        "flourish": 0.0,    # snare cursive underline across front
        "flourish_y": -0.9,
        "kick_fold": 9.0,
        "bass": 0.0,
        "note_cool": 9.0,
        "word_sweep": 0.0,
        "was_calm": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st["sheet"] = 0.22
        st["sigs"] = 1
        st["roll_burst"] = 0.0
        st["pen_glow"] = 0.0
        st["flourish"] = 0.0
        st["kick_fold"] = 9.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy) if f.energy > 0.002 else 0.0
    if alive <= 0.001:
        return

    st["clock"] += beats * way
    st["note_cool"] += beats
    st["kick_fold"] = 0.0 if ear.kick else st["kick_fold"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    storm = s.storm
    drive = s.drive
    # Loose bowling scroll triggers in full drops (after a breakdown) or held Unroll pad
    loose = (storm > 0.5 and s.drops > 0) or f.pad["unroll"].held
    # Active pre-breakdown groove (e.g. Intro 1 / early Chorus 1) still grows the sheet richly
    grooving = drive > 0.55 and not loose
    act = (s.scene + (1 if s.drops >= 2 else 0)) % 4 if loose else -1

    ink_k = f.knob["ink"]
    scroll_k = f.knob["scroll"]

    pre_drop = s.togo < 8.0 and s.since > 4.0
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.16, 1.0)) if pre_drop else 1.0
    drop_surge = float(np.clip(1.0 - s.since / 14.0, 0.0, 1.0)) if s.drops > 0 else 0.0

    # --- Drop trigger: the scroll snaps loose and bowls around the cube! ---
    if s.drop:
        if s.drops >= 2:
            st["roll_pos"] = 0.17
            st["roll2_pos"] = 0.33
        else:
            st["roll_pos"] = 0.25
            st["roll2_pos"] = 0.25
        st["roll_burst"] = 1.0
        st["sheet"] = 1.6
        st["flourish"] = 1.0
        st["word_sweep"] = 1.0
        st["was_calm"] = False

    # --- Controls ---
    if f.pad["sign"].pressed:
        st["pen_x"] = -1.05
        st["pen_y"] = float(np.sin(st["clock"] * 2.1) * 0.72)
        st["pen_col"] = (st["pen_col"] + 1) % 3
        st["pen_glow"] = 1.0
        st["flourish"] = 1.0

    # --- Choir notes write fresh signatures & sweep the three-word demand ---
    if h.note and st["note_cool"] > 0.36:
        st["note_cool"] = 0.0
        st["sigs"] = min(8, st["sigs"] + 1)
        st["pen_x"] = -1.05
        st["pen_y"] = float(-0.70 + 1.40 * h.pitch)
        st["pen_col"] = (st["pen_col"] + 1) % 3
        st["pen_glow"] = 1.0
        st["word_sweep"] = 1.0

    # Cleanly reset signature stack once when entering a fresh calm breakdown so it visibly grows!
    in_calm = s.calm > 2.0 and not loose
    if in_calm and not st["was_calm"]:
        st["sigs"] = 1
        st["sheet"] = 0.16
    st["was_calm"] = in_calm

    # Sheet growth target: compact in early breakdown, grows down the front & along floor with voices
    if pre_drop:
        target_sheet = 0.12 + 0.22 * build_hold
    elif loose:
        target_sheet = 1.60
    elif grooving:
        target_sheet = min(1.45, 0.48 + 0.14 * st["sigs"])
    else:
        target_sheet = min(1.30, 0.20 + 0.14 * st["sigs"])
    st["sheet"] += (target_sheet - st["sheet"]) * (1.0 - np.exp(-beats / (0.8 if pre_drop else 2.2)))

    # Advance ink-pen sweep & snare cursive underline
    st["pen_x"] += beats * 1.45 * scroll_k
    st["pen_glow"] *= np.exp(-beats / 1.15)
    st["word_sweep"] *= np.exp(-beats / 1.4)
    if ear.snap and (loose or grooving):
        st["flourish"] = 1.0
        st["flourish_y"] = -0.92 if (st["sigs"] % 2 == 0) else 0.92
    st["flourish"] *= np.exp(-beats / 0.55)
    st["roll_burst"] *= np.exp(-beats / 2.2)

    # Advance bowling scroll cylinders around the cube
    roll_spd = (0.18 if loose else 0.0) * (1.35 if f.pad["unroll"].held else 1.0) * scroll_k * way
    st["roll_pos"] = (st["roll_pos"] + beats * roll_spd) % 1.0
    st["roll2_pos"] = (st["roll2_pos"] - beats * roll_spd * 1.12) % 1.0

    x, y, z = st["x"], st["y"], st["z"]
    around = st["around"]
    inks = (c["rose"], c["copper"], c["plum"])

    # =========================================================================
    # 1. STACKED HANDWRITTEN SIGNATURES (Down the front posts -> folding back!)
    # =========================================================================
    if not loose:
        # Unrolling sheet down the two front posts from y = +0.85 down to hem_y
        hem_y = 0.85 - min(1.0, st["sheet"]) * 1.85
        fp = st["front_posts"]
        fpy, fpx = y[fp], x[fp]
        above_hem = (fpy > hem_y) & (fpy < 0.86)
        # Signature rows spaced cleanly with crisp dark margins between hands
        row_coord = (0.85 - fpy + 0.06 * fpx) * 3.1
        row_id = np.floor(row_coord).astype(int)
        row_frac = row_coord - row_id
        # Wobbling handwritten stroke occupies middle of each line
        wob = 0.50 + 0.14 * np.sin(fpy * 19.0 + row_id * 1.7 + st["clock"] * 0.4)
        stroke = np.clip((0.24 * ink_k - np.abs(row_frac - wob)) * 16.0, 0.0, 1.0) * above_hem
        # Paint each row in alternating rose, copper, plum!
        sig_gain = (0.58 + 0.42 * drive + 0.25 * h.level) * build_hold * alive
        for ci, col in enumerate(inks):
            m = stroke * ((row_id % 3) == ci)
            add_idx(rgb, fp, col, m * sig_gain)

        # Bright parchment roll hem at the bottom edge of the unrolling sheet
        hem_bar = np.clip((0.085 - np.abs(fpy - hem_y)) * 18.0, 0.0, 1.0)
        add_idx(rgb, fp, c["paper"], hem_bar * (0.78 + 0.35 * ear.thump) * (0.45 + 0.55 * build_hold) * alive)

        # Once the sheet reaches the floor (sheet > 0.95), it folds along the bottom rails toward the back!
        fold_reach = float(np.clip((st["sheet"] - 0.92) / 0.65, 0.0, 1.0))
        if fold_reach > 0.04 and not pre_drop:
            fl = st["floor_idx"]
            fx, fz = x[fl], z[fl]
            # Unfolds from z = +1.0 back toward z = 1.0 - 2*fold_reach
            reached = (fz > (1.0 - 2.0 * fold_reach))
            # Signature dashes folded onto the floor rails
            f_row = (1.0 - fz) * 2.5 + np.abs(fx) * 1.6
            f_id = np.floor(f_row).astype(int)
            f_stroke = (np.sin(f_row * TAU) > 0.15).astype(np.float32) * reached
            for ci, col in enumerate(inks):
                add_idx(rgb, fl, col, f_stroke * ((f_id % 3) == ci) * (0.45 + 0.38 * st["bass"]) * alive)
            # Paper fold crease along front floor edge
            crease = (fz > 0.78).astype(np.float32) * (0.28 + 0.35 * ear.thump * drive)
            add_idx(rgb, fl, c["paper"], crease * alive)

    # =========================================================================
    # 2. THE LOOSE BOWLING SCROLL (Drop! Bowls round all 4 sides trailing signatures)
    # =========================================================================
    else:
        pi = st["posts_idx"]
        py, px, pz = y[pi], x[pi], z[pi]
        p_ar = around[pi]
        p_slant = st["post_slant"]

        # Bowling scroll wave wraps round the cube; signatures trail behind the roll cylinder!
        lag1 = (st["roll_pos"] - p_ar) % 1.0
        trail = np.clip(1.0 - lag1 / 0.68, 0.0, 1.0)
        if act == 1 or s.drops >= 2:
            lag2 = (p_ar - st["roll2_pos"]) % 1.0
            trail = np.maximum(trail, np.clip(1.0 - lag2 / 0.60, 0.0, 1.0))

        # Scene-specific calligraphic geometry on the posts
        if act == 2:
            # Accordion fold: paper creases bounce vertically up & down, crisp dark pleats between!
            fold_wave = np.sin(py * 5.2 + st["clock"] * 1.6 * scroll_k)
            crease = np.clip((0.20 - np.abs(fold_wave)) * 9.0, 0.0, 1.0)
            add_idx(rgb, pi, c["paper"], crease * (0.78 + 0.35 * ear.thump) * st["post_front_w"] * build_hold * alive)
            row_coord = (py + 1.0) * 2.5 + st["clock"] * 0.4
        elif act == 3:
            # Hundreds of hands: brisk staggered calligraphic scroll moving upward under the demand
            row_coord = (p_slant + 1.0) * 3.1 - st["clock"] * 1.15 * scroll_k
        else:
            # Acts 0 & 1: slanted signature lines trailing behind the bowling parchment cylinder
            row_coord = (p_slant + 1.0) * 2.8 - st["clock"] * 0.55 * scroll_k

        row_id = np.floor(row_coord).astype(int)
        row_frac = row_coord - row_id
        wob = 0.50 + 0.16 * np.sin(py * 14.0 + px * 2.2 + st["clock"] * 1.4)
        stroke_w = (0.30 + 0.08 * st["bass"]) * ink_k
        stroke = np.clip((stroke_w - np.abs(row_frac - wob)) * 14.0, 0.0, 1.0)
        vis = np.maximum(trail, 0.48 if act == 3 else 0.34) * st["post_front_w"] * (0.86 + 0.35 * drop_surge) * build_hold * alive
        for ci, col in enumerate(inks):
            m = stroke * ((row_id % 3) == ci)
            add_idx(rgb, pi, col, m * vis)

        # Bright bowling parchment roll cylinder sweeping across ALL rails & posts, with warm rose-copper lip!
        cyl_d1 = np.minimum((around - st["roll_pos"]) % 1.0, (st["roll_pos"] - around) % 1.0)
        cyl1 = np.clip(1.0 - cyl_d1 / 0.062, 0.0, 1.0)
        lip1 = np.clip(1.0 - np.abs(((st["roll_pos"] - around) % 1.0) - 0.075) / 0.045, 0.0, 1.0)
        if act == 1 or s.drops >= 2:
            cyl_d2 = np.minimum((around - st["roll2_pos"]) % 1.0, (st["roll2_pos"] - around) % 1.0)
            cyl1 = np.maximum(cyl1, np.clip(1.0 - cyl_d2 / 0.058, 0.0, 1.0))
            lip2 = np.clip(1.0 - np.abs(((around - st["roll2_pos"]) % 1.0) - 0.075) / 0.045, 0.0, 1.0)
            lip1 = np.maximum(lip1, lip2)
        j_lip = np.flatnonzero(lip1 > 0.04)
        if j_lip.size:
            rgb[j_lip] += (lip1[j_lip] * 0.85 * build_hold * alive)[:, None] * (c["copper"] if s.drops >= 2 else c["rose"])
        j_cyl = np.flatnonzero(cyl1 > 0.04)
        if j_cyl.size:
            amp_c = (cyl1[j_cyl] * (1.0 + 0.35 * drop_surge) * build_hold * alive)[:, None]
            rgb[j_cyl] = rgb[j_cyl] * (1.0 - 0.55 * cyl1[j_cyl, None]) + amp_c * c["paper"]

        # Floor & side roof rails carry trailing signatures pulsing with bass & kick!
        fl = st["floor_idx"]
        fl_lag = (st["roll_pos"] - around[fl]) % 1.0
        fl_vis = np.clip(1.0 - fl_lag / 0.72, 0.32, 1.0) * np.where(z[fl] > 0.2, 1.0, 0.72)
        fl_dash = (np.sin(around[fl] * TAU * 7.0 - st["clock"] * 2.2) > -0.15).astype(np.float32)
        fl_col = c["copper"] if (s.drops >= 2 or act % 2 == 1) else c["plum"]
        add_idx(rgb, fl, fl_col, fl_dash * fl_vis * (0.62 + 0.48 * st["bass"]) * build_hold * alive)
        add_idx(rgb, fl, c["rose"], (1.0 - fl_dash) * fl_vis * (0.45 + 0.38 * ear.thump) * build_hold * alive)

        # Kick ink-stamp wave rolling down the front posts!
        if st["kick_fold"] < 0.82:
            fp = st["front_posts"]
            wy = 0.95 - 2.30 * st["kick_fold"]
            fold = np.clip(1.0 - np.abs(y[fp] - wy) * 5.0, 0.0, 1.0) * (1.0 - st["kick_fold"] / 0.82)
            add_idx(rgb, fp, c["copper"] if act != 2 else c["rose"], fold * 1.15 * build_hold * alive)

        # Side & back roof rails echo signature curls on drops
        ri = st["roof_idx"]
        back_side = z[ri] < 0.72
        r_dash = (np.sin(around[ri] * TAU * 8.0 + st["clock"] * 1.8) > -0.05).astype(np.float32) * back_side
        add_idx(rgb, ri, c["plum"] if s.drops < 2 else c["rose"], r_dash * (0.58 + 0.34 * drop_surge) * build_hold * alive)

        # Snare cursive underline whipping cleanly across the front floor/roof rail!
        if st["flourish"] > 0.04:
            bf = st["bot_front"]
            sweep_x = -1.1 + 2.2 * (1.0 - st["flourish"])
            tail = np.clip(1.0 - np.abs(x[bf] - sweep_x) * 2.8, 0.0, 1.0) * st["flourish"]
            add_idx(rgb, bf, c["copper"], tail * 1.25 * build_hold * alive)
            add_idx(rgb, bf, c["paper"], np.clip(1.0 - np.abs(x[bf] - sweep_x) * 8.0, 0.0, 1.0) * st["flourish"] * build_hold * alive)

    rgb *= s.light

    # =========================================================================
    # 3. HERO: THE THREE-WORD DEMAND ("YOUR · LOVE · TONIGHT") + PEN FLOURISH
    # =========================================================================
    tf = st["top_front"]
    tfx = x[tf]
    # The three rose words are ALWAYS anchored clearly across the top front rail!
    header_gain = (0.78 + 0.42 * h.level + 0.30 * st["word_sweep"]) * s.hero_light * alive
    tw = st["three_words"] * st["word_wobble"]
    rgb[tf] = rgb[tf] * (1.0 - 0.75 * st["three_words"][:, None]) + (tw * header_gain)[:, None] * c["rose"]

    # Bright cream calligraphic pen glides left-to-right across the three words on choir phrases!
    if st["word_sweep"] > 0.04:
        pen_at = -1.0 + 2.0 * (1.0 - st["word_sweep"])
        glint = np.clip((0.26 - np.abs(tfx - pen_at)) * 6.0, 0.0, 1.0) * st["three_words"] * st["word_sweep"]
        add_idx(rgb, tf, c["paper"], glint * 1.25 * s.hero_light * alive)

    # Fresh calligraphic pen-flourish dashing across the front face on hero choir notes!
    if st["pen_glow"] > 0.05 and st["pen_x"] < 1.25:
        fa = st["front_all"]
        fx, fy = x[fa], y[fa]
        # Pen traces a swooping cursive arc across the front posts and rails
        curve_y = st["pen_y"] + 0.16 * np.sin(fx * 5.0 + st["pen_col"] * 2.0)
        dy = np.abs(fy - curve_y)
        dx = st["pen_x"] - fx
        tip = np.clip((0.24 - np.hypot(dx, dy)) * 6.5, 0.0, 1.0)
        ink_trail = (dx > 0) * (dx < 0.85) * np.clip(1.0 - dx / 0.85, 0.0, 1.0) * np.clip((0.26 - dy) * 7.0, 0.0, 1.0)
        pen_col = inks[st["pen_col"]]
        pg = st["pen_glow"] * s.hero_light * alive
        add_idx(rgb, fa, pen_col, (ink_trail * 0.95 + tip * 0.75) * pg)
        add_idx(rgb, fa, c["paper"], tip * 0.95 * pg)

    f.light("sign", c["copper"], 0.25 + 0.75 * max(st["pen_glow"], st["flourish"]))
    f.light("unroll", c["paper"], 0.25 + 0.75 * max(st["roll_burst"], float(f.pad["unroll"].held)))
