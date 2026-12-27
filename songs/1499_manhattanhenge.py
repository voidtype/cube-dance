"""Manhattanhenge: the one evening the sun lines up dead straight with the city street.

Dark twilight-violet city blocks stand left and right while a molten solar disc slides sideways
behind them along the back face, leaking only as sharp golden slivers down the side alleys and
reflecting across the front street canyon. Tasha Baxter's voice traces bright solar corona arcs
across the upper front frame. As a drop nears, the disc creeps dead center behind the gap while the
canyon walls darken and narrow. At the drop the alignment locks: a dead-straight shaft of blazing
tangerine burns straight through from the back face to the front, kicks fire forward shockwaves down
the corridor toward the crowd, snares slice bright cross-street alley rays across the front posts,
and neuro bass widens the molten glare. On the second drop twin upper and lower shafts blast forward
together in gold and molten tangerine."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "The Moment (feat. Tasha Baxter)",
    "artist": "Joe Ford, Tasha Baxter",
    "bpm": 172.0,
    "seconds": 293,
}
SWATCHES = {
    "canyon": "#36147a",
    "slate": "#6a34c4",
    "molten": "#ff2600",
    "tangerine": "#ff5e00",
    "gold": "#ffaa14",
    "flare": "#ffe8b4",
}
KNOBS = {
    "align": Knob(1.0, 0.2, 1.8),
    "glare": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "moment": Pad("fire", "flare"),
    "eclipse": Pad("hold", "canyon"),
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
    side_rails = np.flatnonzero(~at.post & (np.abs(x) > 0.78))
    front_rails = np.flatnonzero(~at.post & (z > 0.78))
    front_posts = np.flatnonzero(at.post & (z > 0.78))
    posts = np.flatnonzero(at.post)
    # Left & right canyon towers (outermost x blocks)
    blocks = np.flatnonzero(np.abs(x) > 0.76)
    # Horizontal street-level rails running back-to-front + front/back central corridor
    corridor = np.flatnonzero((np.abs(x) < 0.90) | (np.abs(y) > 0.84))
    # Precomputed radial distance on the front & back faces for solar disc / eclipse corona
    r_front = np.hypot(x[front], y[front]).astype(np.float32)
    r_back = np.hypot(x[back], y[back]).astype(np.float32)
    # Side alley gaps along z (3 crisp cross-street gaps per side)
    alley_z = np.array([-0.55, 0.05, 0.62], np.float32)
    return {
        "hero": Hero("voice", 300, 1000),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "back": back,
        "side_rails": side_rails,
        "front_rails": front_rails,
        "front_posts": front_posts,
        "posts": posts,
        "blocks": blocks,
        "corridor": corridor,
        "r_front": r_front,
        "r_back": r_back,
        "alley_z": alley_z,
        "clock": 0.0,
        "sun_phase": 0.0,
        "align_age": 99.0,
        "pulse_z": [],
        "snap_age": 9.0,
        "snap_y": 0.0,
        "snap_n": 0,
        "bass": 0.0,
        "vocal": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else (-1 if f.reverse else 1)
    align_k = f.knob["align"]
    glare_k = f.knob["glare"]
    eclipsed = f.pad["eclipse"].held

    if f.discontinuity:
        st.update(align_age=99.0, snap_age=9.0, bass=0.0, vocal=0.0)
        st["pulse_z"].clear()

    alive = min(1.0, 0.08 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["align_age"] += beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    if ear.snap:
        st["snap_n"] += 1
        st["snap_y"] = (-0.52, 0.45, -0.05, 0.68)[st["snap_n"] % 4]

    low_in = max(ear.rumble, f.audio.bass)
    st["bass"] += (low_in - st["bass"]) * (1 - np.exp(-dt / (0.025 if low_in > st["bass"] else 0.11)))

    if h.note:
        st["vocal"] = 1.0
    st["vocal"] *= np.exp(-beats / 0.72)

    if s.drop or f.pad["moment"].pressed:
        st["align_age"] = 0.0
        st["pulse_z"] = [[-1.05, 1.35], [-0.45, 1.10]]

    # Section state: build narrows before drop; drop/chorus locks alignment; loud Up sections stay active
    pre_drop = s.togo < 16 and s.since > 8
    in_drop = (s.storm > 0.55 and s.drops > 0) or st["align_age"] < 16.0
    driving = (not pre_drop) and (in_drop or (s.drive > 0.55 and s.calm < 2.0 and s.opened >= 16))
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4

    # Hold the build down cleanly so both drops at 114.6s and 226.2s burst >2x brighter!
    if pre_drop:
        build_dim = float(np.clip(s.togo / 12.0, 0.18, 0.62))
        # Sun creeps relentlessly into the exact dead-center gap (x -> 0) as drop approaches!
        sun_x = float(0.88 * np.clip(s.togo / 16.0, 0.0, 1.0)) * (1.0 if s.drops % 2 == 0 else -1.0)
    else:
        build_dim = 1.0
        st["sun_phase"] += beats * way * (0.065 if not driving else 0.11)
        sun_x = 0.0 if in_drop else float(0.95 * np.sin(st["sun_phase"] * 2.0))

    # Forward-blasting tangerine shockwaves launched along Z from back (-1) to front (+1) on kicks!
    if ear.kick and driving:
        st["pulse_z"] = st["pulse_z"][-3:] + [[-1.08, 1.25 if in_drop else 0.75]]
    for pz in st["pulse_z"]:
        pz[0] += beats * (2.2 if in_drop else 1.5)
    st["pulse_z"] = [pz for pz in st["pulse_z"] if pz[0] < 1.38]

    x, y, z = st["x"], st["y"], st["z"]

    # --- 1. Dark Twilight City Blocks Left & Right (violet canyon silhouette) ---
    bl = st["blocks"]
    rooftop = np.clip((y[bl] - 0.35) * 1.6, 0.0, 1.0) * (np.abs(y[bl]) > 0.65)
    tower_edge = ((y[bl] * 2.4) % 1.0 < 0.16).astype(np.float32) * (z[bl] > 0.5)
    block_vis = np.maximum(rooftop * 0.80, tower_edge * 0.45) * np.where(z[bl] > 0.3, 1.0, 0.30).astype(np.float32)
    block_amp = (0.44 if not in_drop else 0.58 + 0.22 * st["bass"]) * alive * build_dim
    add(rgb, c["canyon"], block_vis * block_amp, bl)
    cornice = (y[bl] > 0.90).astype(np.float32) * (z[bl] > 0.5) * 0.44 * alive * build_dim
    add(rgb, c["slate"], cornice, bl)

    # --- 2. Pre-Drop / Non-Drop: Molten Disc Sliding Behind Blocks + Side-Alley Slivers ---
    if not in_drop or eclipsed:
        bk = st["back"]
        d_disc = np.hypot(x[bk] - sun_x, y[bk] * 0.85)
        disc_r = (0.42 if not pre_drop else 0.28) * align_k
        disc = np.clip((disc_r - d_disc) * 10.0, 0.0, 1.0)
        stamp(rgb, c["molten"], disc * 0.85 * glare_k * alive * build_dim, bk, cut=0.88)
        core_b = np.clip((disc_r * 0.42 - d_disc) * 14.0, 0.0, 1.0)
        add(rgb, c["gold"], core_b * 0.80 * glare_k * alive * build_dim, bk)

        sr = st["side_rails"]
        sun_side = (x[sr] * sun_x > -0.10) if abs(sun_x) > 0.12 else np.ones(sr.size, bool)
        alley_m = np.zeros(sr.size, np.float32)
        for az in st["alley_z"]:
            sliver = np.clip((0.085 - np.abs(z[sr] - az)) * 24.0, 0.0, 1.0)
            alley_m = np.maximum(alley_m, sliver)
        sliv_amp = (0.72 if not pre_drop else 0.42) * (0.65 + 0.45 * ear.thump) * glare_k * alive * build_dim
        stamp(rgb, c["tangerine"], alley_m * sun_side * sliv_amp, sr, cut=0.88)

        fr = st["front_rails"]
        gap_w = (0.30 if not pre_drop else 0.20 + 0.12 * (1.0 - s.togo / 16.0)) * align_k
        leak = np.clip((gap_w - np.abs(x[fr] - sun_x * 0.72)) * 10.0, 0.0, 1.0)
        leak_amp = (0.68 if driving else 0.46) * glare_k * alive * build_dim
        stamp(rgb, c["tangerine"], leak * leak_amp, fr, cut=0.90)
        fp = st["front_posts"]
        near_post = (x[fp] * sun_x >= -0.05) if abs(sun_x) > 0.15 else np.ones(fp.size, bool)
        p_sliv = np.clip((0.20 - np.abs(y[fp] - 0.10 * np.sin(st["clock"] * 0.6))) * 12.0, 0.0, 1.0)
        stamp(rgb, c["molten"], p_sliv * near_post * (0.58 if driving else 0.36) * glare_k * alive * build_dim, fp, cut=0.88)

    # --- 3. THE ALIGNMENT (DROP & CHORUS): Dead-Straight Tangerine Shaft Back -> Front! ---
    if in_drop and not eclipsed:
        # Crisp narrow corridor gap so the dark violet city blocks on left/right frame the fiery shaft!
        shaft_w = (0.38 + 0.18 * st["bass"] + (0.10 if st["align_age"] < 3.0 else 0.0)) * align_k
        z_boost = (0.62 + 0.58 * (z + 1.0) * 0.5).astype(np.float32)

        if act == 0 or st["align_age"] < 4.0:
            # Pure dead-straight Manhattanhenge shaft in searing molten tangerine from back face to front!
            center = np.clip((shaft_w - np.abs(x)) * 12.0, 0.0, 1.0)
            stamp(rgb, c["tangerine"], center * z_boost * 1.18 * glare_k * alive, cut=0.95)
            # Razor-thin incandescent solar spine right down dead center (x=0)
            core = np.clip((shaft_w * 0.28 - np.abs(x)) * 18.0, 0.0, 1.0)
            add(rgb, c["gold"], core * z_boost * (0.65 + 0.40 * ear.thump) * glare_k * alive)
            if st["align_age"] < 2.2:
                add(rgb, c["flare"], core * z_boost * 0.85 * alive)
            # Front posts: ONLY a tight sunset horizon strip catching the glare (leaving upper/lower blocks dark!)
            fp = st["front_posts"]
            if second:
                # Second drop: twin upper & lower sunset alley bands framing a dark canyon waist!
                twin = np.clip((0.20 + 0.12 * st["bass"] - np.abs(np.abs(y[fp]) - 0.48)) * 14.0, 0.0, 1.0)
                stamp(rgb, c["molten"], twin * 1.08 * glare_k * alive, fp, cut=0.92)
                add(rgb, c["gold"], np.clip((0.07 - np.abs(np.abs(y[fp]) - 0.48)) * 22.0, 0.0, 1.0) * 0.85 * alive, fp)
            else:
                horiz = np.clip((0.22 + 0.16 * st["bass"] - np.abs(y[fp])) * 12.0, 0.0, 1.0)
                stamp(rgb, c["molten"], horiz * 0.98 * glare_k * alive, fp, cut=0.90)
        elif act == 1:
            # Split twin tangerine curtains + racing molten alley fire forward along side rails
            curt = np.clip((0.22 * align_k - np.abs(np.abs(x) - 0.50)) * 14.0, 0.0, 1.0)
            stamp(rgb, c["tangerine"], curt * z_boost * 1.10 * glare_k * alive, cut=0.92)
            sr = st["side_rails"]
            race = ((z[sr] * 1.6 - st["clock"] * 0.85) % 1.0) < 0.24
            stamp(rgb, c["molten"], race.astype(np.float32) * 0.95 * glare_k * alive, sr, cut=0.88)
        elif act == 2:
            # Solar Corona / Eclipse: searing tangerine ring around front & back faces, dark central eye!
            fi = st["front"]
            ring_r = 0.78 + 0.14 * st["bass"]
            corona = np.clip((0.20 * align_k - np.abs(st["r_front"] - ring_r)) * 12.0, 0.0, 1.0)
            stamp(rgb, c["tangerine"], corona * 1.15 * glare_k * alive, fi, cut=0.94)
            add(rgb, c["gold"], np.clip((0.065 - np.abs(st["r_front"] - ring_r)) * 24.0, 0.0, 1.0) * (0.65 + 0.35 * ear.thump) * alive, fi)
            bk = st["back"]
            corona_b = np.clip((0.18 * align_k - np.abs(st["r_back"] - ring_r)) * 12.0, 0.0, 1.0)
            stamp(rgb, c["molten"], corona_b * 0.72 * glare_k * alive, bk, cut=0.90)
        else:
            # Sunset Mirage: searing horizontal tangerine horizon sweeping up & down the front canyon mouth
            mirage_y = 0.76 * np.sin(st["clock"] * 0.55)
            fi = st["front"]
            band = np.clip((0.26 * align_k + 0.14 * st["bass"] - np.abs(y[fi] - mirage_y)) * 12.0, 0.0, 1.0)
            stamp(rgb, c["tangerine"], band * 1.18 * glare_k * alive, fi, cut=0.94)
            add(rgb, c["gold"], np.clip((0.08 - np.abs(y[fi] - mirage_y)) * 22.0, 0.0, 1.0) * 0.90 * alive, fi)
            sr = st["side_rails"]
            s_band = np.clip((0.22 - np.abs(y[sr] - mirage_y)) * 12.0, 0.0, 1.0)
            stamp(rgb, c["molten"], s_band * 0.72 * glare_k * alive, sr, cut=0.88)

    # --- 4. Kick Shockwaves Shooting Forward Down the Corridor (Back -> Front along Z!) ---
    if st["pulse_z"] and driving and not eclipsed:
        sr = st["side_rails"]
        zs = z[sr]
        for pz, pamp in st["pulse_z"]:
            gap = pz - zs
            bolt = np.clip((0.18 - np.abs(gap - 0.08)) * 14.0, 0.0, 1.0) * (gap > -0.06) * (gap < 0.28)
            stamp(rgb, c["tangerine"], bolt * pamp * glare_k * alive * build_dim, sr, cut=0.88)
            if pz > 0.78:
                impact = float(np.clip(1.0 - (pz - 0.78) / 0.45, 0.0, 1.0))
                fr = st["front_rails"]
                blast = np.clip((0.40 * align_k - np.abs(x[fr])) * 10.0, 0.0, 1.0) * impact
                add(rgb, c["flare"], blast * pamp * 0.80 * alive * build_dim, fr)

    # --- 5. Snare Cross-Street Alley Rays (sharp horizontal slices across front posts) ---
    snap_v = float(np.exp(-st["snap_age"] / 0.42)) if driving else 0.0
    if snap_v > 0.06:
        fp = st["front_posts"]
        ray = np.clip((0.18 - np.abs(y[fp] - st["snap_y"])) * 18.0, 0.0, 1.0)
        collar = np.clip((0.34 - np.abs(y[fp] - st["snap_y"])) * 20.0, 0.0, 1.0) * (1.0 - ray)
        rgb[fp] *= (1.0 - 0.85 * collar * snap_v)[:, None]
        stamp(rgb, c["gold"], ray * snap_v * (1.15 if in_drop else 0.78) * alive * build_dim, fp, cut=0.94)
        add(rgb, c["flare"], np.clip((0.06 - np.abs(y[fp] - st["snap_y"])) * 26.0, 0.0, 1.0) * snap_v * 0.90 * alive * build_dim, fp)

    # Fade world before drop
    rgb *= s.light

    # --- 6. HERO: Tasha Baxter's Voice — Solar Corona Arc on Front Canyon Top & Posts ---
    if h.level > 0.14 or st["vocal"] > 0.14:
        v_amp = max(h.level * 0.88, st["vocal"]) * alive * s.hero_light
        fr = st["front_rails"]
        arc_w = 0.20 + 0.50 * h.pitch
        arc = np.clip((0.12 - np.abs(np.abs(x[fr]) - arc_w)) * 20.0, 0.0, 1.0) * (y[fr] > 0.5)
        stamp(rgb, c["flare"], arc * v_amp * 1.05, fr, cut=0.88)
        fp = st["front_posts"]
        vy = -0.65 + 1.35 * h.pitch
        vbar = np.clip((0.12 - np.abs(y[fp] - vy)) * 20.0, 0.0, 1.0)
        stamp(rgb, c["gold"], vbar * v_amp * 0.88, fp, cut=0.85)
