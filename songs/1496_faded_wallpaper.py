"""Pale squares on old wallpaper where pictures used to hang.

The cube is a sunlit room of tired tea-rose wallpaper with clean rectangular oblongs of the first
strong botanical green left behind where framed paintings once hung on the front and sides. A
slanted shaft of afternoon sunlight slides steadily across the room each day, bleaching each green
patch pale to match the faded tea-rose as it passes. Maiday's voice lights crisp cream picture-frame
bevels around the empty patches. Before a drop the sun bleaches the room pale and hushed; at the
drop every empty oblong remembers its full vivid emerald for a breath, then lets the strong green
bleed outward over the faded wallpaper. Through the rolling liquid drum and bass, kicks push
emerald bleed waves outward from the frames, snares snap sunlit window mullions across the front,
and the second drop sweeps twin opposing sunbeams across inverted rose-and-emerald frames."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Fade - Etherwood VIP",
    "artist": "Jakwob, Maiday",
    "bpm": 180.0,
    "seconds": 351,
}
SWATCHES = {
    "rose": "#d46476",
    "dusk": "#782b42",
    "jade": "#00cc60",
    "emerald": "#08ff8c",
    "sun": "#ffdc8c",
    "cream": "#fff6e2",
}
KNOBS = {
    "sun": Knob(1.0, 0.2, 2.2),
    "bleed": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "remember": Pad("fire", "emerald"),
    "sunbeam": Pad("hold", "sun"),
}


def add(rgb, col, mask, where=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += col[k] * w


def stamp(rgb, col, mask, where=None, cut=0.90):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        keep = 1.0 - cut * np.minimum(1.0, w)
        rgb[idx] *= keep[:, None]
        for k in range(3):
            rgb[idx, k] += col[k] * w


def rect_dist(u, v, cu, cv, hu, hv):
    du = np.abs(u - cu) - hu
    dv = np.abs(v - cv) - hv
    return np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0)) + np.minimum(np.maximum(du, dv), 0.0)


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = np.flatnonzero(z > 0.78)
    left = np.flatnonzero(x < -0.78)
    right = np.flatnonzero(x > 0.78)
    front_side = np.flatnonzero(z > -0.25)

    # Compact, unmistakable rectangular picture oblongs with clear tea-rose wall & dark space around them:
    # 0: front upper-left oblong, 1: front lower-right oblong (leaving upper-right & lower-left tea-rose!)
    # 2, 3: side wall oblongs near the front
    patches = [
        (front, rect_dist(x[front], y[front], -0.62, 0.56, 0.44, 0.46).astype(np.float32), -0.62),
        (front, rect_dist(x[front], y[front], 0.62, -0.56, 0.44, 0.46).astype(np.float32), 0.62),
        (left, rect_dist(z[left], y[left], 0.35, -0.15, 0.48, 0.44).astype(np.float32), -1.0),
        (right, rect_dist(z[right], y[right], 0.35, 0.15, 0.48, 0.44).astype(np.float32), 1.0),
    ]
    # Sparse wallpaper stripes (narrow ~26% duty cycle on front & side rails/posts so dark gaps stay crisp)
    stripe_phase = ((x[front_side] * 2.2 + y[front_side] * 1.4 + z[front_side] * 1.8) % 1.0)
    wall_mask = (stripe_phase < 0.28).astype(np.float32) * np.where(z[front_side] > 0.5, 1.0, 0.45).astype(np.float32)
    # Precomputed slanted coordinates for ultra-fast afternoon sunbeam (zero matrix multiplies in render!)
    sun_u1 = (x * 0.86 + y * 0.51).astype(np.float32)
    sun_u2 = (x * 0.86 - y * 0.51).astype(np.float32)
    return {
        "hero": Hero("voice", 350, 1100),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "front_side": front_side,
        "wall_mask": wall_mask,
        "patches": patches,
        "sun_u1": sun_u1,
        "sun_u2": sun_u2,
        "clock": 0.0,
        "day": 0.15,
        "bleach": np.array([0.35, 0.45, 0.45, 0.50], np.float32),
        "bleed_age": 99.0,
        "kick_wave": 9.0,
        "snap_age": 9.0,
        "snap_idx": 0,
        "bass": 0.0,
        "vocal": 0.0,
        "active_patch": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else (-1 if f.reverse else 1)
    sun_k = f.knob["sun"]
    bleed_k = f.knob["bleed"]

    if f.discontinuity:
        st["bleach"][:] = 0.40
        st.update(bleed_age=99.0, kick_wave=9.0, snap_age=9.0, bass=0.0, vocal=0.0)

    alive = min(1.0, 0.10 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["bleed_age"] += beats
    st["kick_wave"] = 0.0 if (ear.kick or s.drop) else st["kick_wave"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    if ear.snap:
        st["snap_idx"] = (st["snap_idx"] + 1) % 4

    low_in = max(ear.rumble, f.audio.bass)
    st["bass"] += (low_in - st["bass"]) * (1 - np.exp(-dt / (0.03 if low_in > st["bass"] else 0.14)))

    if h.note:
        st["vocal"] = 1.0
        st["active_patch"] = (st["active_patch"] + 1) % 4
    st["vocal"] *= np.exp(-beats / 0.80)

    if s.drop or f.pad["remember"].pressed:
        st["bleed_age"] = 0.0
        st["bleach"][:] = 0.0
        st["kick_wave"] = 0.0

    pre_drop = s.togo < 16 and s.since > 8
    quiet_break = s.calm > 5.0 or f.energy < 0.24
    in_chorus = (s.storm > 0.55 and s.drops > 0) or st["bleed_age"] < 16.0
    driving = (not pre_drop) and (in_chorus or (s.drive > 0.55 and not quiet_break and s.opened >= 16))
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4

    # Scale intensity: intro/verse calm < rolling verse drive < full chorus drop!
    power = 1.15 if in_chorus else (0.78 if driving else 0.55)

    # Afternoon sunlight slides across the room once every 16 beats
    sun_rate = (1.0 / 18.0 if not driving else 1.0 / 12.0) * sun_k
    st["day"] = (st["day"] + beats * way * sun_rate) % 1.0
    sun_x = -1.45 + 2.90 * st["day"]

    if pre_drop:
        st["bleach"] += (0.90 - st["bleach"]) * (1 - np.exp(-beats / 3.0))
        build_dim = float(np.clip(s.togo / 10.0, 0.16, 0.65))
    else:
        build_dim = 1.0
        for k, (_, _, cx) in enumerate(st["patches"]):
            in_sun = abs(sun_x - cx) < 0.42
            if in_sun and st["bleed_age"] > 6.0:
                st["bleach"][k] = min(0.84, st["bleach"][k] + beats * 0.18 * sun_k)
            else:
                goal = 0.04 if in_chorus else (0.18 if driving else 0.34)
                st["bleach"][k] += (goal - st["bleach"][k]) * (1 - np.exp(-beats / 9.0))

    x, y, z = st["x"], st["y"], st["z"]
    fs = st["front_side"]

    # --- 1. Tired Tea-Rose Wallpaper (crisp sparse damask stripes on front & side walls) ---
    rose_col = c["dusk"] * 0.35 + c["rose"] * 0.65
    if in_chorus and act == 2:
        rose_amp = (0.55 + 0.35 * st["bass"]) * alive * build_dim
    else:
        rose_amp = (0.34 + 0.18 * st["bass"] * int(driving)) * alive * build_dim * (0.85 if not in_chorus else 1.0)
    add(rgb, rose_col, st["wall_mask"] * rose_amp, fs)

    # --- 2. Clean Oblongs of the First Strong Green + Bleed Over the Wall ---
    breath = st["bleed_age"] < 2.2
    if breath:
        bleed_reach = 0.0
    elif st["bleed_age"] < 14.0:
        bleed_reach = min(0.68, (st["bleed_age"] - 2.2) * 0.14) * bleed_k
    elif in_chorus:
        bleed_reach = (0.14 + 0.28 * np.exp(-st["kick_wave"] / 1.0) + 0.16 * st["bass"]) * bleed_k
    elif driving:
        bleed_reach = (0.04 + 0.16 * np.exp(-st["kick_wave"] / 0.8)) * bleed_k
    else:
        bleed_reach = 0.0

    wave_r = st["kick_wave"] * 0.58 * bleed_k if driving else -1.0

    for k, (idx, dist, _) in enumerate(st["patches"]):
        # Side patches stay subtle in intro/verse, bloom wide on chorus/drops
        if k >= 2 and not (in_chorus or st["bleed_age"] < 14.0):
            side_w = 0.32 if driving else 0.0
        else:
            side_w = 1.0 if k < 2 else 0.85
        if side_w <= 0.01:
            continue

        fade_k = float(st["bleach"][k])
        inside_box = np.clip((-dist) * 20.0 + 0.5, 0.0, 1.0)
        if bleed_reach > 0.02:
            bleed_zone = np.clip((bleed_reach - dist) / max(0.14, bleed_reach), 0.0, 1.0) * (dist > -0.02)
        else:
            bleed_zone = None

        patch_col = c["emerald"] * (1.0 - fade_k) + c["rose"] * (fade_k * 0.72)
        if in_chorus and act == 2:
            patch_col = c["rose"] * 0.82 + c["cream"] * 0.25

        # Crisp dark frame groove around each oblong so the rectangle pops cleanly
        groove = np.clip((0.075 - np.abs(dist)) * 20.0, 0.0, 1.0)
        rgb[idx] *= (1.0 - 0.85 * groove * side_w)[:, None]

        # Remembered green patch (brightest during drop breath & chorus)
        mem_amp = (1.40 if breath else power) * side_w * alive * build_dim
        stamp(rgb, patch_col, inside_box * mem_amp, idx, cut=0.95)

        if bleed_zone is not None:
            bcol = c["jade"] if not (in_chorus and act == 2) else c["emerald"]
            stamp(rgb, bcol, bleed_zone * side_w * (0.72 if in_chorus else 0.45) * alive * build_dim, idx, cut=0.80)

        # Kick-driven emerald bleed ripple outward from each frame
        if driving and 0.02 < wave_r < 1.15:
            ring = np.clip((0.10 - np.abs(dist - wave_r)) * 18.0, 0.0, 1.0) * np.exp(-st["kick_wave"] / 1.1)
            add(rgb, c["emerald"], ring * side_w * (0.95 if in_chorus else 0.58) * alive * build_dim, idx)

        if breath:
            bevel = np.clip((0.065 - np.abs(dist + 0.02)) * 22.0, 0.0, 1.0)
            add(rgb, c["cream"], bevel * side_w * 1.25 * alive, idx)

    # --- 3. Sliding Afternoon Sunlight Shaft (fast precomputed slant) ---
    sun_held = f.pad["sunbeam"].held
    beam_w = (0.14 + 0.06 * int(in_chorus) + (0.14 if sun_held else 0.0)) * min(1.5, 0.7 + 0.3 * sun_k)
    u1 = st["sun_u1"][fs]
    sun_m = np.clip((beam_w - np.abs(u1 - sun_x * 0.86)) * 16.0, 0.0, 1.0)
    if second and in_chorus:
        u2 = st["sun_u2"][fs]
        sun_m2 = np.clip((beam_w - np.abs(u2 + sun_x * 0.86)) * 16.0, 0.0, 1.0)
        cross = sun_m * sun_m2
        sun_m = np.maximum(sun_m, sun_m2)
        add(rgb, c["cream"], cross * 1.15 * alive * build_dim, fs)
    if in_chorus and act == 1:
        # Venetian blind stripes slicing diagonally across the front face
        blind = (((u1 * 2.4 - st["clock"] * 0.30) % 1.0) < 0.22).astype(np.float32) * (z[fs] > 0.5)
        sun_m = np.maximum(sun_m, blind * 0.65)
    sun_amp = (0.48 if not driving else (0.82 if in_chorus else 0.60)) * (1.3 if sun_held else 1.0) * alive * build_dim
    add(rgb, c["sun"], sun_m * np.where(z[fs] > 0.4, 1.0, 0.45).astype(np.float32) * sun_amp, fs)

    # --- 4. Snare Window-Mullion Flash (crisp sunlit crossbars snapping on the front face) ---
    snap_v = float(np.exp(-st["snap_age"] / 0.45)) if driving else 0.0
    if snap_v > 0.06:
        fi = st["front"]
        if st["snap_idx"] % 2 == 0:
            bar_pos = (-0.42, 0.42)[(st["snap_idx"] // 2) % 2]
            mullion = np.clip((0.12 - np.abs(y[fi] - bar_pos)) * 20.0, 0.0, 1.0)
        else:
            bar_pos = (-0.48, 0.48)[(st["snap_idx"] // 2) % 2]
            mullion = np.clip((0.12 - np.abs(x[fi] - bar_pos)) * 20.0, 0.0, 1.0)
        stamp(rgb, c["cream"], mullion * snap_v * (1.10 if in_chorus else 0.72) * alive * build_dim, fi, cut=0.80)

    # --- 5. Scene 3 Rolling Emerald Watercolour Ribbon across Front ---
    if in_chorus and act == 3:
        fi = st["front"]
        wash_x = np.sin(st["clock"] * 0.45) * 0.90
        wash = np.clip((0.30 + 0.20 * st["bass"] - np.abs(x[fi] - wash_x)) * 10.0, 0.0, 1.0)
        stamp(rgb, c["jade"], wash * (0.68 + 0.35 * ear.thump) * alive * build_dim, fi, cut=0.70)

    # Fade world before drop
    rgb *= s.light

    # --- 6. HERO: Maiday's Voice — Glowing Cream Picture-Frame Bevel on the Front Face ---
    if h.level > 0.12 or st["vocal"] > 0.12:
        v_amp = max(h.level * 0.90, st["vocal"]) * alive * s.hero_light
        pk = st["active_patch"] % 2
        idx, dist, _ = st["patches"][pk]
        frame = np.clip((0.075 - np.abs(dist)) * 24.0, 0.0, 1.0)
        stamp(rgb, c["cream"], frame * v_amp * (1.15 if in_chorus else 0.85), idx, cut=0.82)
        # Pitch-tracked emerald accent along the front posts
        fi = st["front"]
        py = -0.75 + 1.50 * h.pitch
        dot = np.clip((0.16 - np.abs(y[fi] - py)) * 16.0, 0.0, 1.0) * (np.abs(x[fi]) > 0.78)
        add(rgb, c["emerald"], dot * v_amp * 0.90, fi)
