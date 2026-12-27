"""Fainting goats reacting to every loud noise. Four cream-and-black piebald blocks on stick legs
graze along the clover floor edges, the front pair right in front of the crowd. Each snare crack
or sharp vocal stab startles a goat rigid in butter-yellow and tips it 90 degrees onto its side
with stick legs poking straight out, before it pops upright as if nothing happened.

Before the drop the pasture dims and the whole herd locks stiff and trembling. On the drop the
entire cube tips onto its side with the herd, then pops upright in blazing clover green; across
the DnB chorus the herd tumbles, stampedes, and faints in domino waves. On the second drop the
whole pasture flips upside down onto the ceiling before snapping back."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "REACT (feat. Ella Henderson) - Culture Shock Remix",
    "artist": "Switch Disco/Ella Henderson/Culture Shock",
    "bpm": 174.0,
    "seconds": 207,
}
SWATCHES = {
    "cream": "#fff3d6",
    "hoof": "#ff9e2c",
    "clover": "#24ee4c",
    "meadow": "#0c7a26",
    "startle": "#ffe040",
}
KNOBS = {
    "skittish": Knob(1.0, 0.2, 2.0),
    "clover": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "boo": Pad("fire", "startle"),
    "tip": Pad("hold", "clover"),
}


def _add(rgb, tone, mask, idx=None):
    hit = np.flatnonzero(mask > 0.008)
    if hit.size:
        rgb[hit if idx is None else idx[hit]] += mask[hit, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    floor = np.flatnonzero(y < -0.82)
    ceil = np.flatnonzero(y > 0.82)
    front = np.flatnonzero(z > 0.72)
    front_top = np.flatnonzero((z > 0.78) & (y > 0.78))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    rails = np.flatnonzero(~at.post)
    # Clover tufts along floor and ceiling (lush clover patches with dark earth between them)
    tuft_fl = np.clip(2.0 * np.sin(x[floor] * 7.5 + z[floor] * 5.5 + 3.8 * at.grain[floor]) - 0.20, 0, 1).astype(np.float32)
    tuft_ce = np.clip(2.0 * np.sin(x[ceil] * 7.5 - z[ceil] * 5.5 + 3.8 * at.grain[ceil]) - 0.25, 0, 1).astype(np.float32)
    return {
        "hero": Hero("voice", 310, 1020),
        "score": Score(),
        "at": at,
        "x": x, "y": y, "z": z,
        "floor": floor,
        "ceil": ceil,
        "front": front,
        "front_top": front_top,
        "posts": posts,
        "front_posts": front_posts,
        "rails": rails,
        "tuft_fl": tuft_fl,
        "tuft_ce": tuft_ce,
        "depth": np.where(z > 0.65, 1.0, np.where(z > -0.65, 0.72, 0.48)).astype(np.float32),
        "post_z": np.where(z[posts] > 0.5, 1.15, 0.68).astype(np.float32),
        "z_boost": np.where(z > 0.5, 1.15, 0.72).astype(np.float32),
        # Four goats: 0,1 on front floor rail, 2,3 on back floor rail
        "pos": np.array([-0.58, 0.58, -0.58, 0.58], np.float32),
        "dir": np.array([1.0, -1.0, 1.0, -1.0], np.float32),
        "tip": np.zeros(4, np.float32),
        "stiff": np.zeros(4, np.float32),
        "flash": np.zeros(4, np.float32),
        "next_goat": 0,
        # World roll & rhythmic states
        "world_roll": 0.0,
        "pop": 99.0,
        "kick_wave": 9.0,
        "snare_hit": 0.0,
        "shout": 0.0,
        "shout_pos": 0.0,
        "shout_rings": [],
        "clock": 0.0,
        "stampede": 0.0,
        "domino": 99.0,
        "was_tip_pad": False,
    }


def _draw_goat(rgb, qx, qy, qz, gx, gy, gz, tip_amt, stiff_amt, flash_amt, bob, scale, bright, c, z_boost):
    """One piebald cream-and-black goat block on stick legs in rotated world coords (qx, qy, qz)."""
    lx = qx - gx
    ly = qy - gy
    lz = qz - gz
    # Fast bounding filter before trig
    near = np.flatnonzero((np.abs(lx) < 0.78 * scale) & (ly > -0.20 * scale) & (ly < 0.92 * scale) & (np.abs(lz) < 0.34 * scale))
    if not near.size:
        return
    lx, ly = lx[near], ly[near]
    ang = tip_amt * (np.pi * 0.5) * (1.0 if gx >= 0 else -1.0)
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    rx = lx * ca + ly * sa
    ry = -lx * sa + ly * ca

    # On a floor truss beam (thickness ~0.18 in y), lower chords = stick legs, upper chords + post = piebald body!
    head_dip = np.float32(bob * (1.0 - tip_amt) * 0.07)
    leg_mask = (np.abs(np.abs(rx) - 0.17 * scale) < 0.055 * scale) & (ry >= -0.02) & (ry < 0.22 * scale)
    # When tipped sideways, legs kick straight out stiffly (longer!)
    if tip_amt > 0.25:
        stiff_legs = (np.abs(np.abs(rx) - 0.16 * scale) < 0.06 * scale) & (ry >= -0.04) & (ry < (0.22 + 0.34 * tip_amt) * scale)
        leg_mask = leg_mask | stiff_legs

    body_y = ry + head_dip * (rx > 0.08 * scale)
    in_body = (np.abs(rx) < 0.34 * scale) & (body_y >= 0.075 * scale) & (body_y < 0.54 * scale)
    # Crisp black piebald saddle patch cut right out of the cream body
    black_patch = (np.abs(rx + 0.03 * scale) < 0.11 * scale) & (body_y > 0.08 * scale) & (body_y < 0.44 * scale)
    cream_body = in_body & ~black_patch
    if np.any(in_body & black_patch):
        rgb[near[in_body & black_patch]] *= 0.06

    horn = (np.abs(rx - 0.27 * scale) < 0.08 * scale) & (body_y >= 0.14 * scale) & (body_y < 0.62 * scale)
    zb = z_boost[near] * bright
    coat_col = c["cream"] * (1.0 - 0.65 * flash_amt) + c["startle"] * (0.65 * flash_amt)
    _add(rgb, coat_col, cream_body.astype(np.float32) * (0.95 + 0.25 * stiff_amt) * zb, near)
    hoof_col = c["hoof"] * (1.0 - 0.55 * flash_amt) + c["startle"] * (0.55 * flash_amt)
    _add(rgb, hoof_col, np.maximum(leg_mask.astype(np.float32) * (0.78 + 0.35 * tip_amt), horn.astype(np.float32)) * zb, near)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    skit = float(f.knob["skittish"])
    clov_k = float(f.knob["clover"])

    if f.discontinuity:
        st["tip"][:] = 0.0
        st["stiff"][:] = 0.0
        st["flash"][:] = 0.0
        st["world_roll"] = 0.0
        st["pop"] = 99.0
        st["kick_wave"] = 9.0
        st["snare_hit"] = 0.0
        st["shout"] = 0.0
        st["shout_rings"].clear()
        st["domino"] = 99.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = min(1.0, 3.5 * f.energy)
    raging = s.storm > 0.5 and s.drops > 0
    second = s.drops >= 2
    act = s.scene % 4

    # Hold the build down cleanly over the last 8 beats before drop
    pre_drop = (s.togo < 10.0) and (s.since > 8.0) and not raging
    freeze_tension = float(np.clip((10.0 - s.togo) / 8.0, 0.0, 1.0)) if pre_drop else 0.0
    build_dim = 1.0 - 0.65 * freeze_tension

    if s.drop:
        st["pop"] = 0.0
        st["stiff"][:] = 3.2
        st["flash"][:] = 1.0
        st["tip"][:] = 1.0
        st["domino"] = 0.0
        st["shout_rings"] = [[0.0, 1.0]]

    st["pop"] += beats
    st["kick_wave"] = 0.0 if (ear.kick or s.drop) else st["kick_wave"] + beats
    st["snare_hit"] = 1.0 if ear.snap else st["snare_hit"] * np.exp(-beats / 0.42)

    if f.pad["boo"].pressed:
        st["stiff"][:] = np.maximum(st["stiff"], 2.4)
        st["flash"][:] = 0.95

    tip_held = bool(f.pad["tip"].held)
    if st["was_tip_pad"] and not tip_held:
        st["pop"] = 1.8
    st["was_tip_pad"] = tip_held

    # Vocal hero: Ella Henderson's notes startle goats & throw shock arcs from front-top rail
    if h.note:
        st["shout"] = 1.0
        st["shout_pos"] = (h.pitch - 0.5) * 1.4
        st["shout_rings"] = st["shout_rings"][-2:] + [[0.0, 0.85]]
        if not pre_drop and alive > 0.25:
            g = st["next_goat"] % (2 if not raging else 4)
            st["next_goat"] = (st["next_goat"] + 1) % 4
            if st["stiff"][g] < 0.5:
                st["stiff"][g] = 2.1 * skit
                st["flash"][g] = 0.9
    st["shout"] = max(st["shout"] * np.exp(-beats / 0.50), 0.48 * h.level * h.on)

    if ear.snap and alive > 0.25 and not pre_drop:
        if raging and act == 3:
            st["domino"] = 0.0
        else:
            g = st["next_goat"] % 4
            st["next_goat"] = (st["next_goat"] + 1) % 4
            st["stiff"][g] = max(st["stiff"][g], (2.4 if raging else 2.0) * skit)
            st["flash"][g] = 1.0
            if raging:
                g2 = g ^ 1
                st["stiff"][g2] = max(st["stiff"][g2], 1.7 * skit)
                st["flash"][g2] = 0.8

    if raging and act == 3:
        st["domino"] += beats
        for k in range(4):
            if abs(st["domino"] - k * 0.5) < beats * 1.2:
                st["stiff"][k] = max(st["stiff"][k], 1.8 * skit)
                st["flash"][k] = 0.9

    # Goat walking, nibbling & rigid tipping
    st["stiff"] = np.maximum(0.0, st["stiff"] - beats)
    st["flash"] *= np.exp(-beats / 0.35)
    for k in range(4):
        target_tip = 0.12 * freeze_tension if pre_drop else (1.0 if st["stiff"][k] > 0.35 else 0.0)
        rate = 0.09 if target_tip > st["tip"][k] else 0.22
        st["tip"][k] += (target_tip - st["tip"][k]) * (1.0 - np.exp(-beats / rate))
        if st["tip"][k] < 0.15 and not pre_drop:
            speed = (0.16 if not raging else 0.42) * (1.0 + 0.7 * s.drive)
            st["pos"][k] += st["dir"][k] * speed * beats * way
            lo, hi = (-0.96, -0.22) if k % 2 == 0 else (0.22, 0.96)
            if st["pos"][k] > hi:
                st["pos"][k], st["dir"][k] = hi, -1.0
            elif st["pos"][k] < lo:
                st["pos"][k], st["dir"][k] = lo, 1.0

    # --- World roll: entire cube tips 90 deg sideways on drop (180 deg on 2nd drop), then pops back! ---
    target_roll = 0.0
    if tip_held:
        target_roll = np.pi * 0.5
    elif st["pop"] < 2.1:
        target_roll = np.pi if second else np.pi * 0.5
    elif raging and act == 1:
        side = 1.0 if ((ear.beats // 8) % 2 == 0) else -1.0
        target_roll = side * (0.48 * np.pi) * (1.0 if (ear.beats % 8) < 4 else 0.0)
    elif raging and second and act == 0 and st["pop"] < 16.0:
        target_roll = 0.22 * st["snare_hit"] * (1.0 if ear.beats % 2 == 0 else -1.0)
    roll_tau = 0.10 if abs(target_roll) > abs(st["world_roll"]) else 0.15
    st["world_roll"] += (target_roll - st["world_roll"]) * (1.0 - np.exp(-beats / roll_tau))

    # Fast 2D roll rotation (no 3x3 matrix allocation)
    if abs(st["world_roll"]) > 0.005:
        cr, sr = np.float32(np.cos(st["world_roll"])), np.float32(np.sin(st["world_roll"]))
        qx = x * cr + y * sr
        qy = -x * sr + y * cr
    else:
        qx, qy = x, y

    # --- 1. Clover pasture (crisp tufts & fence bars, leaving real dark space) ---
    meadow_pow = alive * clov_k * build_dim
    # Floor grass in rotated world coords so the clover tips sideways WITH the cube on the drop!
    fl_mask = (qy < -0.78)
    fl_idx = np.flatnonzero(fl_mask)
    if fl_idx.size:
        rip = 0.5 + 0.5 * np.sin(qx[fl_idx] * 4.2 + z[fl_idx] * 2.5 - st["clock"] * 1.6)
        tuft = np.clip(2.0 * np.sin(qx[fl_idx] * 7.8 + 3.8 * st["at"].grain[fl_idx]) - 0.22, 0, 1).astype(np.float32)
        fl_val = tuft * (0.42 + 0.42 * rip + 0.48 * ear.rumble * s.drive + 0.38 * ear.thump) * meadow_pow * (1.30 if raging else 0.88)
        fl_col = c["clover"] if raging else c["meadow"] * 0.45 + c["clover"] * 0.55
        _add(rgb, fl_col, fl_val * st["depth"][fl_idx], fl_idx)

    # Clover pop-back burst right after the frame snaps upright (1.6..6.5 beats after drop)
    if 1.6 <= st["pop"] < 6.5:
        t_pop = st["pop"] - 1.6
        pop_burst = float(np.exp(-t_pop / 2.0))
        reach = t_pop * 1.25
        dist_fl = (qy + 1.0) * 0.72 + (1.0 - z) * 0.28
        wave = np.clip(1.0 - np.abs(dist_fl - reach) / 0.44, 0.0, 1.0)
        _add(rgb, c["clover"], wave * pop_burst * 1.35 * clov_k * alive * st["depth"])

    # Active DnB kick, bass & scene choreography
    if s.drive > 0.15:
        go = s.drive * alive * build_dim
        # Kick: crisp clover fence bar shooting up the 4 posts (bright on front posts)
        if st["kick_wave"] < 1.15:
            h_bar = -1.0 + 2.2 * st["kick_wave"]
            bar = np.clip(1.0 - np.abs(qy[st["posts"]] - h_bar) / (0.34 if raging else 0.22), 0.0, 1.0)
            _add(rgb, c["clover"] if raging else c["meadow"], bar * st["post_z"] * go * (1.20 if raging else 0.70) * clov_k, st["posts"])

        if raging:
            # Bass: two bold clover pasture rails bouncing on posts with rumble (crisp, not a wash)
            bass_y = -0.62 + 0.74 * ear.rumble + 0.24 * ear.thump
            fence = np.maximum(
                np.clip(1.0 - np.abs(qy[st["posts"]] - bass_y) / 0.22, 0.0, 1.0),
                np.clip(1.0 - np.abs(qy[st["posts"]] - (bass_y - 0.55)) / 0.16, 0.0, 1.0) * 0.72,
            )
            _add(rgb, c["clover"], fence * st["post_z"] * go * 1.05 * clov_k, st["posts"])

            # Scene 2: Stampede! Piebald cream-and-black goat blocks galloping around top & bottom rails
            if act == 2:
                st["stampede"] += beats * 0.48 * way
                ri = st["rails"]
                ang_around = (st["at"].around[ri] - st["stampede"]) % 1.0
                herd = (ang_around * 4.0) % 1.0
                block = (herd < 0.34).astype(np.float32)
                spot = ((herd > 0.12) & (herd < 0.22)).astype(np.float32)
                col = c["startle"] if st["snare_hit"] > 0.45 else c["cream"]
                _add(rgb, col, block * (1.0 - 0.9 * spot) * go * 1.0 * (1.0 + 0.45 * st["snare_hit"]) * st["depth"][ri], ri)
            # Scene 1: Tilting clover horizon bars cutting sharply across the cube
            elif act == 1:
                horiz = np.clip(1.0 - np.abs(np.abs(qy) - (0.22 + 0.20 * ear.rumble)) / 0.18, 0.0, 1.0)
                _add(rgb, c["clover"], horiz * go * 1.05 * clov_k * st["depth"])
            # Scene 0 / 3: bouncing clover rim on ceiling tufts on the kick
            else:
                ce = st["ceil"]
                c_rip = 0.5 + 0.5 * np.sin(x[ce] * 4.5 + st["clock"] * 2.0)
                _add(rgb, c["clover"], st["tuft_ce"] * (0.35 + 0.65 * c_rip) * (0.38 + 0.62 * ear.thump) * go * clov_k * st["depth"][ce], ce)

    # --- 2. The Four Fainting Goats (in rotated world frame qx, qy, z) ---
    goat_scale = (1.24 if raging else 1.06) * f.size
    goat_bright = alive * (1.15 if raging else (0.92 * (1.0 - 0.35 * freeze_tension)))
    for k in range(4):
        gx = float(st["pos"][k])
        gz = 1.0 if k < 2 else -1.0
        bob = 0.5 + 0.5 * np.sin(st["clock"] * (2.6 + 0.5 * k) + k * 1.7)
        jitter = 0.04 * freeze_tension * np.sin(st["clock"] * 28.0 + k * 2.1)
        _draw_goat(rgb, qx, qy, z, gx + jitter, -1.0, gz,
                   float(st["tip"][k]), float(min(1.0, st["stiff"][k])), float(st["flash"][k]),
                   bob, goat_scale, goat_bright, c, st["z_boost"])

    # Snare startle rungs on the front posts (stiff legs / shock bolts)
    if st["snare_hit"] > 0.08 and s.drive > 0.25 and not pre_drop:
        fp = st["front_posts"]
        rungs = (np.abs(((y[fp] + 1.0) * 3.0) % 1.0 - 0.5) < 0.17).astype(np.float32)
        _add(rgb, c["startle"], rungs * st["snare_hit"] * (1.05 if raging else 0.52) * alive, fp)

    rgb *= s.light

    # --- 3. Hero last: Ella Henderson's vocal ("REACT") as startle shockwaves on the front face ---
    keep_rings = []
    fr = st["front"]
    for ring in st["shout_rings"]:
        ring[0] += beats * (1.50 if raging else 1.10)
        if ring[0] < 2.4:
            keep_rings.append(ring)
            d_top = np.hypot(x[fr] - st["shout_pos"] * 0.5, y[fr] - 1.0)
            shell = np.clip(1.0 - np.abs(d_top - ring[0] * 1.15) / 0.15, 0.0, 1.0)
            fade = float(np.clip(1.0 - ring[0] / 2.4, 0.0, 1.0)) * ring[1]
            _add(rgb, c["startle"] * 0.72 + c["cream"] * 0.28, shell * fade * alive * s.hero_light * (1.15 if raging else 0.85), fr)
    st["shout_rings"] = keep_rings

    if st["shout"] > 0.05:
        ft = st["front_top"]
        span_w = 0.24 + 0.52 * h.level + (0.18 if raging else 0.0)
        bar = np.clip((span_w - np.abs(x[ft] - st["shout_pos"] * 0.45)) * 8.0, 0.0, 1.0)
        col = c["startle"] * (0.55 + 0.45 * h.shine) + c["cream"] * (0.45 - 0.45 * h.shine)
        _add(rgb, col, bar * st["shout"] * alive * s.hero_light * (1.10 if raging else 0.80) * (1.0 - 0.35 * freeze_tension), ft)

    f.light("boo", c["startle"], 0.25 + 0.75 * float(st["flash"].max()))
    f.light("tip", c["clover"], 0.25 + 0.75 * min(1.0, abs(st["world_roll"]) / (np.pi * 0.5)))
