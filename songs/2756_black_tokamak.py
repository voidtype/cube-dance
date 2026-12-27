"""A black carbon-tiled tokamak fusion chamber waking from cold dark: a single tilted 3D torus of
acid-chartreuse plasma turns inside the wireframe cube, visible only where its magnetic skin cuts
the edges, while deep crimson field coils hum along the posts and pale-plasma deuterium pellets
shoot across the front face into the core on every lead note. Before the drop the magnetic pinch
compresses the ring to one thin filament on the front face. At the drop and during the heavy bass
assaults, the reactor ignites into twin counter-rotating 3D tori (chartreuse and crimson) with
white-hot plasma blazing where the two solids intersect."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, inside, skin, slab, turned

API = 1
SONG = {"title": "Prelude (Black)", "artist": "Dirtyphonics", "bpm": 175.0, "seconds": 318}
SWATCHES = {
    "crimson": "#e60e08",
    "ember": "#780604",
    "chartreuse": "#a4ff00",
    "plasma": "#f2ffb8",
}
KNOBS = {
    "field": Knob(1.0, 0.3, 1.8),
    "plasma": Knob(1.0, 0.4, 1.6),
}
PADS = {
    "ignite": Pad("hold", "chartreuse"),
    "pellet": Pad("fire", "plasma"),
}


def _add(rgb, tone, weight, where=None):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = w[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def _max(rgb, tone, weight, where=None):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = w[lit]
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * w)


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    front_mask = (z > 0.65)
    side_mask = (np.abs(z) <= 0.65)
    front_idx = np.flatnonzero(front_mask)

    # Four vertical posts split by front/back & left/right for alternating crimson exhaust rings
    fpost_l = np.flatnonzero(at.post & front_mask & (x < 0.0))
    fpost_r = np.flatnonzero(at.post & front_mask & (x > 0.0))
    bpost_l = np.flatnonzero(at.post & (z < -0.65) & (x < 0.0))
    bpost_r = np.flatnonzero(at.post & (z < -0.65) & (x > 0.0))
    post_sets = [
        (fpost_l, y[fpost_l]),
        (fpost_r, y[fpost_r]),
        (bpost_l, y[bpost_l]),
        (bpost_r, y[bpost_r]),
    ]

    # Front top & bottom rails for alternating magnetic snare quench blades
    front_top = np.flatnonzero((y > 0.78) & front_mask)
    front_bot = np.flatnonzero((y < -0.78) & front_mask)
    corners_front = np.flatnonzero(at.corner & front_mask)

    # Toroidal field coil notches along the front & side posts
    coil_idx = np.flatnonzero(at.post)
    coil_y = y[coil_idx]
    coil_front = front_mask[coil_idx].astype(np.float32)

    return {
        "hero": Hero("lead", 320, 980),
        "score": Score(),
        "xyz": xyz,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "around": at.around.astype(np.float32),
        "front_mask": front_mask,
        "side_mask": side_mask,
        "front_idx": front_idx,
        "post_sets": post_sets,
        "front_top": front_top,
        "front_bot": front_bot,
        "corners_front": corners_front,
        "coil_idx": coil_idx,
        "coil_y": coil_y,
        "coil_front": coil_front,
        # Dynamic state
        "clock": 0.0,
        "spin": 0.0,
        "ignited": 0.0,
        "drop_age": 99.0,
        "kick": 9.0,
        "kick_side": 0,
        "snare": 9.0,
        "snare_side": 0,
        "bass": 0.0,
        "lead_env": 0.0,
        "pellet_cd": 0.0,
        "pellet_flash": 0.0,
        "pellets": [],  # [x_start, y_target, progress 0..1, dir, age]
        "pellet_side": 1.0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)

    if f.discontinuity:
        st["pellets"].clear()
        st["ignited"] = st["bass"] = st["lead_env"] = st["pellet_flash"] = 0.0
        st["kick"] = st["snare"] = 9.0
        st["drop_age"] = 99.0

    field_k = float(k["field"])
    plasma_k = float(k["plasma"])
    st["clock"] += beats * way
    st["drop_age"] += beats
    st["pellet_cd"] = max(0.0, st["pellet_cd"] - dt)
    st["pellet_flash"] *= np.exp(-beats / 0.55)

    if ear.kick and st["kick"] > 0.45:
        st["kick"] = 0.0
        st["kick_side"] = 1 - st["kick_side"]
    else:
        st["kick"] += beats

    if ear.snap and st["snare"] > 0.45:
        st["snare"] = 0.0
        st["snare_side"] = 1 - st["snare_side"]
    else:
        st["snare"] += beats

    # Smooth bass & lead envelopes so total brightness never strobes >3/s
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.10 if ear.rumble > st["bass"] else 0.28)))
    st["lead_env"] += (h.level - st["lead_env"]) * (1.0 - np.exp(-dt / (0.06 if h.level > st["lead_env"] else 0.24)))

    # Ignition logic:
    # 1) Immediate full ignition on the marked drop (87.8s), staying wide for 28+ beats
    # 2) Also full ignition during heavy neurofunk surges (115s-178s & 225s-288s where rekordbox says Verse 2!)
    # 3) Cools back to single brooding prelude torus in quiet breakdowns (178s-224s)
    if s.drop:
        st["drop_age"] = 0.0
        st["ignited"] = 1.0
        st["pellet_flash"] = 1.0

    # Hold the build cleanly down over the last 8.5 beats before the drop!
    pre_drop = (s.togo < 8.5 and s.since > 12 and not f.pad["ignite"].held)
    build_dim = float(0.22 + 0.78 * (np.clip((s.togo - 0.8) / 7.5, 0.0, 1.0) ** 1.45)) if pre_drop else 1.0

    drop_window = (s.drops > 0 and s.since < 28.0)
    # Keep the reactor fully ignited through the loud neurofunk sections (labeled Verse/Bridge in rekordbox)
    # while cooling back down during quiet breakdowns where both drive and bass drop away.
    neuro_surge = (s.drops > 0 and not pre_drop and (s.drive > 0.32 or (f.energy > 0.42 and st["bass"] > 0.18)))
    storm_active = (s.storm > 0.48 and s.drops > 0) or drop_window or neuro_surge or f.pad["ignite"].held
    ign_goal = 1.0 if storm_active else 0.0
    st["ignited"] += (ign_goal - st["ignited"]) * (1.0 - np.exp(-beats / (0.28 if ign_goal > st["ignited"] else 2.2)))
    ign = st["ignited"]

    # Pad: Pellet injects a hot deuterium bolt across the front face into the core (rate-limited < 3/s)
    pad_pellet = f.pad["pellet"].pressed and st["pellet_cd"] <= 0.0
    if pad_pellet:
        st["pellet_cd"] = 0.40
        st["pellet_flash"] = 1.0
        st["pellet_side"] *= -1.0
        st["pellets"] = st["pellets"][-4:] + [[-1.0 * st["pellet_side"], 0.0, 0.0, st["pellet_side"], 0.0]]

    # Hero lead notes inject glowing deuterium pellets across the front face at height tracking pitch
    if h.note:
        st["pellet_side"] *= -1.0
        y_aim = -0.82 + 1.64 * float(h.pitch)
        st["pellets"] = st["pellets"][-4:] + [[-1.0 * st["pellet_side"], y_aim, 0.0, st["pellet_side"], 0.0]]

    # Advance magnetic field spin smoothly (faster when ignited!)
    st["spin"] += beats * way * field_k * (0.18 + 0.30 * ign + 0.14 * st["bass"])
    sp = st["spin"]
    act = s.scene % 4

    # --- 1. PRIMARY 3D PLASMA TORUS (sized to 1.84-2.25 m cube wireframe radius!) ----------------
    xyz = st["xyz"]
    # Wireframe edges lie at radius 1.84 m (edge midpoints) to 2.25 m (corners), so major radius ~1.86 m
    # cuts bold, sweeping 3D plasma arcs right across the cube!
    if act == 2 and ign > 0.45:
        # Vertical Reactor Port: torus stands upright facing the crowd straight-on!
        yaw1 = 0.25 * np.sin(sp * 0.7)
        pitch1 = np.pi * 0.5 + 0.20 * np.cos(sp * 0.85)
        roll1 = sp * 0.50
    else:
        yaw1 = sp * 0.72
        pitch1 = 0.58 + 0.42 * np.sin(sp * 0.50) + 0.32 * ign * np.cos(sp * 0.36)
        roll1 = 0.28 * np.sin(sp * 0.62)

    r1 = 1.86 + 0.06 * st["bass"]
    # Prelude: crisp single ring; pre-drop pinch squeezes it thin; ignition widens it bold across the frame
    thick1 = float(np.clip((0.36 + 0.14 * ign + 0.07 * st["bass"]) * plasma_k * (0.45 + 0.55 * build_dim), 0.15, 0.62))
    q1 = turned(xyz, yaw1, pitch1, roll1)
    d1 = donut(q1, r=r1, thick=thick1)

    # Helical magnetic field lines wrapping smoothly around the torus surface
    ang1 = np.arctan2(q1[:, 2], q1[:, 0])
    helix1 = 0.56 + 0.44 * np.sin(3.0 * ang1 + 2.8 * q1[:, 1] - sp * 3.8)
    torus1_in = inside(d1, edge=0.06) * (0.50 + 0.50 * helix1)
    torus1_rim = skin(d1, width=0.085)

    # Front-focused visibility: prelude dims far back edges so front dominates; ignition opens all 4 faces!
    if ign < 0.05:
        vis1 = np.where(st["front_mask"], 1.0, np.where(st["side_mask"], 0.62 * build_dim, 0.22 * build_dim)).astype(np.float32)
    else:
        back_w = 0.72 * ign
        vis1 = np.where(st["front_mask"], 1.12, np.where(st["side_mask"], 0.88, back_w)).astype(np.float32)

    t1_pwr = (0.56 + 0.48 * ign + 0.24 * st["bass"]) * alive * build_dim
    _add(rgb, c["chartreuse"], torus1_in * vis1 * t1_pwr * 0.92)
    _max(rgb, c["plasma"], torus1_rim * vis1 * (0.40 + 0.46 * ign + 0.35 * st["pellet_flash"]) * alive * build_dim)

    # --- 2. SECONDARY 3D CRIMSON TORUS / PINCH SLAB (ignites on drop & heavy neurofunk surges!) --
    if ign > 0.03:
        if act == 1:
            # Magnetic Pinch Slab slicing diagonally through the primary torus!
            q2 = turned(xyz, -sp * 0.60, 0.72 + 0.45 * np.sin(sp * 0.75), 0.35)
            d2 = slab(q2, half=float(np.clip((0.36 + 0.10 * st["bass"]) * plasma_k, 0.20, 0.54)))
            helix2 = 0.62 + 0.38 * np.sin(q2[:, 0] * 2.5 - sp * 3.2)
        else:
            # Orthogonal counter-rotating blood-crimson diverter torus (sized to cube radius 1.88 m!)
            yaw2 = -sp * 0.80 + 1.1
            pitch2 = (np.pi * 0.5 + 0.45 * np.cos(sp * 0.55)) if act != 3 else (sp * 0.85)
            roll2 = -0.35 * np.cos(sp * 0.65)
            q2 = turned(xyz, yaw2, pitch2, roll2)
            r2 = 1.88 + 0.06 * st["bass"]
            thick2 = float(np.clip((0.44 + 0.10 * st["bass"]) * plasma_k, 0.24, 0.62))
            d2 = donut(q2, r=r2, thick=thick2)
            ang2 = np.arctan2(q2[:, 2], q2[:, 0])
            helix2 = 0.58 + 0.42 * np.sin(4.0 * ang2 - 2.5 * q2[:, 1] + sp * 3.5)

        torus2_in = inside(d2, edge=0.06) * (0.52 + 0.48 * helix2)
        # White-hot fusion pinch wherever the TWO 3D solids intersect!
        cross = inside(np.maximum(d1, d2), edge=0.08)

        erupt = float(1.0 + 0.42 * np.exp(-st["drop_age"] / 3.5))
        t2_pwr = ign * alive * (0.98 + 0.36 * st["bass"]) * erupt
        # Keep blood-crimson and acid-chartreuse crisp, then flare hot pale plasma at overlap!
        _add(rgb, c["crimson"], torus2_in * (1.0 - 0.75 * cross) * vis1 * t2_pwr)
        _max(rgb, c["plasma"], cross * vis1 * (1.18 * ign * erupt) * alive)

    # --- 3. TOROIDAL FIELD COILS ON POSTS (brooding red in prelude; kick & snare when driving!) --
    coil_wave = (st["coil_y"] * 2.5 - st["clock"] * 0.25) % 1.0
    coil_band = (coil_wave < (0.20 + 0.10 * st["bass"])) * (st["coil_front"] * 0.90 + 0.40 * ign)
    _add(rgb, c["crimson"], coil_band * (0.45 + 0.35 * s.drive) * alive * build_dim, st["coil_idx"])

    go = s.drive * alive * build_dim
    # KICK: crimson & plasma diverter exhaust ring racing up alternating front post (+ diagonal back post when ignited)
    if st["kick"] < 1.15 and go > 0.10:
        ring_y = -1.0 + st["kick"] * 2.10
        targets = (st["kick_side"], 3 - st["kick_side"]) if ign > 0.35 else (st["kick_side"],)
        for pi in targets:
            idx_p, py = st["post_sets"][pi]
            gap_k = ring_y - py
            ring_k = np.clip(gap_k * 10.0, 0.0, 1.0) * np.clip(1.0 - gap_k / 0.46, 0.0, 1.0)
            _max(rgb, c["crimson"], ring_k * (0.95 + 0.20 * ign) * go, idx_p)
            _max(rgb, c["plasma"], (np.abs(gap_k - 0.08) < 0.08) * 0.80 * go, idx_p)

    # SNARE: razor-sharp acid-chartreuse magnetic quench blade sweeping across front top or bottom rail
    if st["snare"] < 1.00 and go > 0.12:
        target = st["front_top"] if st["snare_side"] == 0 else st["front_bot"]
        env_s = float(np.exp(-st["snare"] / 0.42))
        spread = 0.12 + 0.94 * min(1.0, st["snare"] * 1.95)
        blade = (np.abs(st["x"][target]) < spread) & (np.abs(st["x"][target]) > max(0.0, spread - 0.38))
        _max(rgb, c["chartreuse"], blade.astype(np.float32) * env_s * (0.92 + 0.18 * ign) * go, target)
        _max(rgb, c["plasma"], (np.abs(np.abs(st["x"][target]) - spread) < 0.09).astype(np.float32) * env_s * 0.82 * go, target)

    # --- 4. PRE-DROP BLACKOUT & HERO DEUTERIUM PELLETS ON FRONT FACE -----------------------------
    rgb *= s.light

    fi = st["front_idx"]
    fx, fy = st["x"][fi], st["y"][fi]
    next_pellets = []
    for pel in st["pellets"]:
        pel[4] += beats
        pel[2] += beats * (0.78 + 0.45 * ign)
        if pel[4] < 2.1 and pel[2] <= 1.25:
            next_pellets.append(pel)
            px = pel[0] + pel[3] * pel[2] * 2.0
            dx = (fx - px) * pel[3]
            dy = fy - pel[1]
            head = np.clip((0.24 - np.hypot(dx, dy * 1.1)) * 9.0, 0.0, 1.0)
            tail = np.clip((0.18 - np.abs(dy)) * 12.0, 0.0, 1.0) * np.clip(1.0 + dx / 0.58, 0.0, 1.0) * (dx < 0.0) * 0.55
            fade = float(np.clip((2.1 - pel[4]) / 0.85, 0.0, 1.0)) * max(alive, 0.25) * s.hero_light
            _max(rgb, c["plasma"], head * 1.05 * fade, fi)
            _max(rgb, c["chartreuse"], (head * 0.55 + tail) * fade, fi)
    st["pellets"] = next_pellets

    # Subtle front corner telemetry glints during pre-drop pinch so the cube is never dead-black
    if pre_drop:
        _max(rgb, c["chartreuse"], np.full(st["corners_front"].size, 0.22 * s.hero_light * max(alive, 0.25), np.float32), st["corners_front"])

    f.light("ignite", c["chartreuse"], 0.20 + 0.80 * ign)
    f.light("pellet", c["plasma"], 0.25 + 0.75 * st["pellet_flash"])
