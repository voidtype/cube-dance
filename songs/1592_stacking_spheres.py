"""Stacking spheres like a close-packed crystal. A 4x4 grid of round plum and pewter spheres
packs onto the cube's frame: each bar one new sphere rolls along the front rail and drops with
a bounce into the next hollow dip, and the sixteenth closes the layer with a rose-copper lock
click before the next layer stacks half a step across. In the build the spheres tighten and dim
in their dips. At the drop the whole upper crystal shears sideways over the layers below, bump,
bump, bump, riding up over every crest and snapping into a new dip with copper slip-plane
sparks, counter-shearing in later drops."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "16 Bar Cycles",
    "artist": "Tokyo Prose, Christoph El Truento",
    "bpm": 174.0,
    "seconds": 293,
}
SWATCHES = {
    "plum": "#b4188c",
    "aubergine": "#560848",
    "pewter": "#aebed2",
    "silver": "#f0f5ff",
    "copper": "#ff884a",
}
KNOBS = {
    "packing": Knob(1.0, 0.5, 1.5),
    "shear": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "slip": Pad("fire", "copper"),
    "lock": Pad("hold", "silver"),
}

# 4x4 lattice spacing: 4 spheres across 2.6m (-1.29, -0.43, +0.43, +1.29)
PITCH = np.float32(0.86)
# Build order for the 12 perimeter positions of a 4x4 layer (front row 0..3 fills first!)
PERIM_ORDER = {
    # Front row (iz = +1 or +2 -> mapped from 0..3 where 3 is front z=+1.29)
    (0, 3): 0, (1, 3): 1, (2, 3): 2, (3, 3): 3,
    # Front-sides
    (0, 2): 4, (3, 2): 5, (0, 1): 6, (3, 1): 7,
    # Back corners & back row
    (0, 0): 8, (3, 0): 9, (1, 0): 10, (2, 0): 11,
    # Inner 4 (mapped onto posts for upper/mid layers)
    (1, 2): 12, (2, 2): 13, (1, 1): 14, (2, 1): 15,
}
# 16 target coordinates on the cube for the active rolling sphere (front-first!)
ROLL_TARGETS = np.array([
    [-1.29, -1.26,  1.29], [-0.43, -1.26,  1.29], [ 0.43, -1.26,  1.29], [ 1.29, -1.26,  1.29],
    [-1.29, -0.43,  1.29], [ 1.29, -0.43,  1.29], [-1.29, -1.26,  0.43], [ 1.29, -1.26,  0.43],
    [-1.29,  0.43,  1.29], [ 1.29,  0.43,  1.29], [-1.29,  1.26,  0.43], [ 1.29,  1.26,  0.43],
    [-1.29,  1.26,  1.29], [-0.43,  1.26,  1.29], [ 0.43,  1.26,  1.29], [ 1.29,  1.26,  1.29],
], np.float32)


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
    posts = np.flatnonzero(at.post)
    fposts = np.flatnonzero(at.post & (pn[:, 2] > 0.65))
    front_idx = np.flatnonzero(pn[:, 2] > 0.45)
    bot_rails = np.flatnonzero(cube.rails & (pn[:, 1] < -0.72))
    top_rails = np.flatnonzero(cube.rails & (pn[:, 1] > 0.72))
    ftop = np.flatnonzero(cube.rails & (pn[:, 2] > 0.72) & (pn[:, 1] > 0.72))
    fc_l = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & (pn[:, 0] < 0))
    fc_r = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & (pn[:, 0] > 0))
    # Precompute 4x4 grid cell build order for every LED (0..11) for gradual bar-by-bar stacking
    gx = np.clip(np.rint((p[:, 0] + 1.29) / 0.86).astype(int), 0, 3)
    gz = np.clip(np.rint((p[:, 2] + 1.29) / 0.86).astype(int), 0, 3)
    cell_ord = np.array([PERIM_ORDER.get((int(x), int(z)), 12) for x, z in zip(gx, gz)], np.int32)
    return {
        "hero": Hero("lead", 300, 520),
        "score": Score(),
        "at": at,
        "p": p,
        "px": p[:, 0],
        "py": p[:, 1],
        "pz": p[:, 2],
        "pn": pn,
        "crowd": np.where(pn[:, 2] > 0.0, 1.0, 0.62).astype(np.float32),
        "cell_ord": cell_ord,
        "posts": posts,
        "fposts": fposts,
        "front_idx": front_idx,
        "brails": bot_rails,
        "trails": top_rails,
        "ftop": ftop,
        "fc_l": fc_l,
        "fc_r": fc_r,
        # 16-bar stacking cycle state
        "bar": 5,
        "cycle": 0,
        "bar_prog": 0.0,
        "click_age": 9.0,
        # Shear state: bump, bump, bump!
        "shear_pos": 0.0,
        "shear_goal": 0.0,
        "shear_dir": 1.0,
        "bump_age": 9.0,
        "slip_age": 99.0,
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_side": 1.0,
        "bass": 0.0,
        "note_idx": 0,
        "note_age": 9.0,
    }


def lattice_layer(px, py, pz, y_center, ox, oz, r, parity_flip):
    """Vectorized 4x4 close-packed sphere layer at height ``y_center`` with shift ``(ox, oz)``."""
    # Nearest sphere center on the 4x4 grid (spacing PITCH = 0.86)
    ix = np.rint((px - ox) / PITCH)
    iz = np.rint((pz - oz) / PITCH)
    cx = ix * PITCH + ox
    cz = iz * PITCH + oz
    dx = px - cx
    dy = py - y_center
    dz = pz - cz
    d2 = dx * dx + dy * dy + dz * dz
    r2 = r * r
    ball = np.clip((r2 - d2) / (r2 * np.float32(0.42)), 0.0, 1.0)
    # Specular crown shifted slightly up-left on every sphere so each ball reads round & 3D
    d2_sp = (dx + np.float32(0.09)) ** 2 + (dy - np.float32(0.09)) ** 2 + dz * dz
    spec = np.clip((r2 * np.float32(0.24) - d2_sp) / (r2 * np.float32(0.20)), 0.0, 1.0)
    is_plum = ((ix.astype(np.int32) + iz.astype(np.int32) + parity_flip) & 1) == 0
    return ball, spec, is_plum


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    px, py, pz = st["px"], st["py"], st["pz"]
    at, crowd = st["at"], st["crowd"]

    if f.discontinuity:
        st.update(
            bar=5, cycle=0, bar_prog=0.0, click_age=9.0,
            shear_pos=0.0, shear_goal=0.0, bump_age=9.0, slip_age=99.0,
            clock=0.0, kick=9.0, snap=9.0, bass=0.0, note_age=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.16 + 3.2 * f.energy)
    pack_k = f.knob["packing"]
    shear_k = f.knob["shear"]
    lock_hold = f.pad["lock"].held

    st["clock"] += beats * way
    st["click_age"] += beats
    st["bump_age"] += beats
    st["slip_age"] += beats

    # Advance 16-bar stacking cycle: one new sphere rolls in every bar (4 beats)
    st["bar_prog"] += beats * 0.25 * way
    if st["bar_prog"] >= 1.0:
        st["bar_prog"] -= 1.0
        st["bar"] += 1
        if st["bar"] >= 16:
            st["bar"] = 0
            st["cycle"] += 1
            st["click_age"] = 0.0  # 16th sphere closes the layer with a click!
    elif st["bar_prog"] < 0.0:
        st["bar_prog"] += 1.0
        st["bar"] = (st["bar"] - 1) % 16

    raging = s.storm > 0.5 or s.since < 16.0 or st["slip_age"] < 8.0
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # Pre-drop hold: tighten & dim spheres in the 10 beats before a drop so drop opens wide (>10% brighter!)
    pre_drop = 0.0
    if 0.0 < s.togo < 12.0 and s.since > 8.0 and not lock_hold:
        pre_drop = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))
    build_hold = 1.0 - 0.62 * pre_drop

    # --- DROP & SLIP PAD: SHEAR THE UPPER CRYSTAL LAYER SIDEWAYS (BUMP, BUMP, BUMP!) ---
    if s.drop:
        st["shear_dir"] = 1.0 if (s.drops % 2 == 1) else -1.0
        st["shear_goal"] += st["shear_dir"] * 1.0 * shear_k
        st["bump_age"] = 0.0
        st["click_age"] = 0.0
    if f.pad["slip"].pressed and st["slip_age"] > 1.5:
        st["slip_age"] = 0.0
        st["shear_dir"] *= -1.0
        st["shear_goal"] += st["shear_dir"] * 1.0 * shear_k
        st["bump_age"] = 0.0

    if ear.kick:
        st["kick"] = 0.0
        if raging and pre_drop < 0.3:
            dir_now = st["shear_dir"] * (1.0 if (ear.beats // 16) % 2 == 0 else -1.0)
            st["shear_goal"] += dir_now * (0.50 if act % 2 == 0 else 1.0) * shear_k
            st["bump_age"] = 0.0
    else:
        st["kick"] += beats

    if ear.snap:
        st["snap"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    if h.note:
        st["note_age"] = 0.0
        st["note_idx"] = int(np.clip(h.pitch * 15.99, 0, 15))
    else:
        st["note_age"] += beats

    # Smooth shear motion: rides UP over the lower spheres' crests between integer dips!
    st["shear_pos"] += (st["shear_goal"] - st["shear_pos"]) * (1.0 - np.exp(-beats / 0.40))
    shear_pos = st["shear_pos"]
    frac = shear_pos % 1.0
    bump_y = float(np.sin(np.pi * frac) ** 1.25) * 0.30 * (1.0 if raging else 0.20)

    # Half-step packing offset between alternating 16-bar cycles
    base_off = np.float32(0.43 if (st["cycle"] % 2 == 0) else 0.0)
    half_off = np.float32(0.0 if (st["cycle"] % 2 == 0) else 0.43)

    # Kick bounce in the dips
    kb = float(np.sin(np.pi * st["kick"] / 0.60)) * 0.08 if (st["kick"] < 0.60 and s.drive > 0.35) else 0.0

    # --- 1. FOUR CLOSE-PACKED 4x4 CRYSTAL LAYERS (plum & pewter spheres across the whole cube!) ---
    # Sphere radius ~0.34-0.38m on 0.86m pitch leaves crisp dark dips between every ball!
    r_base = np.float32((0.33 + 0.05 * raging + 0.03 * bass) * pack_k * (1.0 - 0.30 * pre_drop))

    # Layers:
    # 0: floor (-1.26) — always seated & grounded
    # 1: lower-mid (-0.42) — half-step offset on posts; fills as bars 4..11 complete (or full in drops/drive)
    # 2: upper-mid (+0.42) — shears sideways in drops ("bump, bump, bump"!)
    # 3: ceiling (+1.26) — shears sideways with layer 2 in drops; fills in bars 10..15
    shear_x = np.float32(shear_pos * 0.86) if raging else np.float32(0.0)
    counter_x = np.float32(-shear_pos * 0.86) if (raging and second and act in (1, 3)) else np.float32(0.0)
    shear_z = np.float32(0.43 * np.sin(shear_pos * 0.7)) if (raging and act == 2) else np.float32(0.0)

    bar_now = 16 if (raging or lock_hold) else max(6, st["bar"] + 1)
    cell_ord = st["cell_ord"]

    plum_all = np.zeros(px.size, np.float32)
    pewt_all = np.zeros(px.size, np.float32)
    spec_all = np.zeros(px.size, np.float32)

    layers = (
        (-1.26 - kb * 0.5, base_off + counter_x, base_off, 0, 1.0, 16),
        (-0.42 - kb * 0.3, half_off, half_off, 1, 0.85 + 0.25 * s.drive, min(16, bar_now + 2)),
        ( 0.42 + bump_y + kb, base_off + shear_x, base_off + shear_z, 2, 0.72 + 0.42 * raging, bar_now),
        ( 1.26 + bump_y * 0.7 + kb, half_off + shear_x, half_off + shear_z, 3, 0.65 + 0.50 * raging, max(4, bar_now - 2)),
    )

    for y_c, ox, oz, l_idx, l_weight, fill_n in layers:
        if fill_n <= 0:
            continue
        ball, spec, is_plum = lattice_layer(
            px, py, pz, np.float32(y_c), np.float32(ox), np.float32(oz), r_base, l_idx + st["cycle"]
        )
        if fill_n < 16:
            # Reveal spheres bar-by-bar in front-first order!
            allow = (cell_ord < fill_n).astype(np.float32)
            ball *= allow
            spec *= allow
        bw = np.float32(l_weight * (0.88 + 0.28 * bass if l_idx <= 1 else 0.85 + 0.30 * ear.thump))
        np.maximum(plum_all, ball * is_plum * bw, out=plum_all)
        np.maximum(pewt_all, ball * (~is_plum) * bw, out=pewt_all)
        np.maximum(spec_all, spec * bw * np.float32(0.70), out=spec_all)

    pw = alive * build_hold
    add_rgb(rgb, plum_all * crowd * pw, c["plum"])
    add_rgb(rgb, pewt_all * crowd * pw, c["pewter"])
    add_rgb(rgb, spec_all * crowd * pw, c["silver"])

    # --- 2. ACTIVE ROLLING SPHERE DROPPING INTO ITS DIP EACH BAR (front-first!) ---
    if not raging and not lock_hold:
        t_idx = st["bar"] % 16
        tx, ty, tz = float(ROLL_TARGETS[t_idx, 0]), float(ROLL_TARGETS[t_idx, 1]), float(ROLL_TARGETS[t_idx, 2])
        prog = st["bar_prog"]
        if prog < 0.55:
            u = prog / 0.55
            tx = tx + (1.0 - u) * (1.10 if (t_idx % 2 == 0) else -1.10)
            ty = float(np.clip(ty + 0.28 * (1.0 - u), -1.28, 1.28))
        else:
            u = (prog - 0.55) / 0.45
            ty = float(np.clip(ty + abs(np.sin(u * np.pi * 2.0)) * (1.0 - u) * 0.25, -1.28, 1.28))
        r_roll = np.float32(0.38 * pack_k)
        d2_r = (px - np.float32(tx)) ** 2 + (py - np.float32(ty)) ** 2 + (pz - np.float32(tz)) ** 2
        rb = np.clip((r_roll * r_roll - d2_r) / (r_roll * r_roll * np.float32(0.45)), 0.0, 1.0)
        col_r = c["plum"] if (t_idx % 2 == 0) else c["pewter"]
        add_rgb(rgb, rb * 1.25 * pw, col_r)
        add_rgb(rgb, (rb > 0.70).astype(np.float32) * 0.65 * pw, c["silver"])

    # --- 3. SLIP-PLANE COPPER FRICTION & 16TH-SPHERE CLICK ---
    if raging and (bump_y > 0.04 or st["bump_age"] < 0.85):
        slip_str = max(bump_y * 3.2, float(np.exp(-st["bump_age"] / 0.40))) * alive * build_hold
        po = st["posts"]
        # Glowing copper slip plane right around the cube's waist where upper spheres shear over lower!
        slip_m = np.clip(1.0 - np.abs(py[po] - np.float32(bump_y * 0.4)) / (0.28 + 0.14 * slip_str), 0.0, 1.0)
        add_rgb(rgb, slip_m * crowd[po] * slip_str * 1.25, c["copper"], po)

    if st["click_age"] < 1.8:
        cf = float(np.exp(-st["click_age"] / 0.55)) * alive
        rad = 0.30 + 1.90 * st["click_age"]
        d_c = np.hypot(px, py)
        ring = np.clip(1.0 - np.abs(d_c - rad) / 0.22, 0.0, 1.0)
        add_rgb(rgb, ring * crowd * cf * 1.15, c["copper"])
        add_rgb(rgb, ring * crowd * cf * 0.50, c["silver"])

    # --- 4. KICK, SNARE, BASS & HATS (Liquid DnB drive!) ---
    go = s.drive * alive * build_hold
    if go > 0.10:
        # KICK: warm copper-plum shear impulse across the front & side posts
        if st["kick"] < 0.85:
            kf = float(np.clip((0.85 - st["kick"]) / 0.60, 0.0, 1.0)) * go * (0.60 + 0.45 * raging)
            po = st["posts"]
            ky = -1.25 + 3.0 * st["kick"]
            km = np.clip(1.0 - np.abs(py[po] - ky) / 0.24, 0.0, 1.0)
            add_rgb(rgb, km * crowd[po] * kf * 0.85, c["plum"] * 0.7 + c["copper"] * 0.5, po)

        # SNARE: crisp copper-silver crystal cleavage on alternating front corner pair
        if st["snap"] < 0.80:
            snf = float(np.exp(-st["snap"] / 0.36)) * go * (0.85 + 0.35 * raging)
            fc = st["fc_l"] if st["snap_side"] < 0 else st["fc_r"]
            rgb[fc] += c["copper"] * (0.85 * snf)
            rgb[fc] += c["silver"] * (0.45 * snf)

        # BASS: rich aubergine-plum cradle pulsing under all 4 floor rails
        if bass > 0.16:
            br = st["brails"]
            cradle = 0.30 + 0.70 * np.clip(np.cos(px[br] * 3.6 + pz[br] * 3.6 - shear_pos * 2.4), 0.0, 1.0)
            bstr = bass * go * (0.65 + 0.45 * raging)
            rgb[br] += (cradle * crowd[br] * bstr)[:, None] * c["aubergine"] * 1.75

        # HATS: tiny silver crystal pinpoints along top front rail
        if ear.air > 0.10 and pre_drop < 0.5:
            tick = int(st["clock"] * 4)
            ft = st["ftop"]
            glint = ((at.grain[ft] + 0.31 * tick) % 1.0) < (0.08 * min(1.0, ear.air * 2.5) * go)
            if np.any(glint):
                rgb[ft[glint]] = np.maximum(rgb[ft[glint]], c["silver"] * (0.90 * alive))

    # Pre-drop fade & hero ducking
    rgb *= (s.light * (1.0 - 0.25 * h.shine * (0.25 if raging else 0.50)))

    # --- 5. HERO LAST: STRUCK CRYSTAL SPHERE RINGING SILVER-COPPER ON THE FRONT FACE ---
    if st["note_age"] < 1.4 or h.on:
        ng = max(np.exp(-st["note_age"] / 0.48), 0.55 * h.level if h.on else 0.0)
        ni = st["note_idx"]
        tx, ty, tz = float(ROLL_TARGETS[ni, 0]), float(ROLL_TARGETS[ni, 1]), float(ROLL_TARGETS[ni, 2])
        if raging and ty > 0.0:
            tx = ((tx + float(shear_x) + 1.29) % 2.58) - 1.29
            ty = float(np.clip(ty + bump_y, -1.28, 1.28))
        fi = st["front_idx"]
        d2 = (px[fi] - np.float32(tx)) ** 2 + (py[fi] - np.float32(ty)) ** 2 + (pz[fi] - np.float32(tz)) ** 2
        hr = np.float32(0.42 * pack_k)
        ring_m = np.clip((hr * hr - d2) / (hr * hr * np.float32(0.45)), 0.0, 1.0)
        hl = ng * s.hero_light * alive
        if np.any(ring_m > 0.04):
            idx = fi[ring_m > 0.04]
            rm = ring_m[ring_m > 0.04] * hl
            rgb[idx] = np.maximum(rgb[idx] * 0.35, rm[:, None] * (c["silver"] * 0.90 + c["copper"] * 0.50))
