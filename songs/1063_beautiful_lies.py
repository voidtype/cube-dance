"""A dome that was never built: trompe-l'oeil fresco rings of blush, sky and old gold climb the front and
upper frame toward a bright ivory lantern. In verses and builds the viewpoint slips off-centre, smearing
the rings lopsided and thinning toward the oculus; on the drop the lie flattens in one blazing slap onto
the roof plane before snapping true into a soaring vault driven by kick rings, snare paint-planes, sub
arches and lantern shafts on the lead. At the second drop the illusion doubles into twin floor-and-roof
domes with shifting perspective acts."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Beautiful Lies", "artist": "B-complex", "bpm": 173.74, "seconds": 407}
SWATCHES = {
    "blush": "#f27993",
    "sky": "#3ea2ff",
    "gold": "#f5be3b",
    "lantern": "#fff6dc",
    "plaster": "#3c214a",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.55
    roof = py > 0.85
    floor = py < -0.85
    front_top = np.flatnonzero(front & roof)
    front_all = np.flatnonzero(front)
    roof_idx = np.flatnonzero(roof)
    floor_idx = np.flatnonzero(floor)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    # Distance from the front-top oculus (0, 1.0, 1.0) for the hero lantern
    oculus_d = np.sqrt(px * px + (py - 1.0) ** 2 + (pz - 1.0) ** 2).astype(np.float32)
    oculus_near = np.flatnonzero(oculus_d < 1.10)
    # Precomputed trig for 6 coffered dome ribs (avoids per-frame trig on 11k LEDs)
    ang = np.arctan2(px, pz + 0.15).astype(np.float32)
    rib_cos = np.cos(ang * 6.0).astype(np.float32)
    rib_sin = np.sin(ang * 6.0).astype(np.float32)
    crowd_boost = np.where(front, 1.22, 0.52).astype(np.float32)
    front_r = np.hypot(px[front_all], py[front_all] - 0.85).astype(np.float32)
    floor_w = (0.30 + 0.70 * np.clip((pz[floor_idx] + 1.0) * 0.5, 0.0, 1.0)).astype(np.float32)
    roof_tex = (0.95 + 0.25 * np.sin(px[roof_idx] * 5.0)).astype(np.float32)
    return {
        "hero": Hero("lead", 450, 1300),
        "score": Score(),
        "px": px,
        "py": py,
        "pz": pz,
        "front_px": np.ascontiguousarray(px[front_all]),
        "front_py": np.ascontiguousarray(py[front_all]),
        "front_all": front_all,
        "front_top": front_top,
        "roof_idx": roof_idx,
        "roof_tex": roof_tex,
        "floor_idx": floor_idx,
        "floor_w": floor_w,
        "posts": posts,
        "front_posts": front_posts,
        "fp_y": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "post_y": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "oculus_near": oculus_near,
        "oculus_d": oculus_d[oculus_near],
        "rib_cos": rib_cos,
        "rib_sin": rib_sin,
        "crowd_boost": crowd_boost,
        "front_r": front_r,
        "phase": 0.0,
        "slip": 0.0,
        "slap": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_y": 0.6,
        "bass": 0.0,
        "shaft_t": 9.0,
        "shaft_x": 0.0,
        "notes": 0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    px, py, pz = st["px"], st["py"], st["pz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["slip"] = st["bass"] = 0.0
        st["slap"] = st["kick_t"] = st["snare_t"] = st["shaft_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["slap"] = 0.0
        st["slip"] = 0.0
    st["slap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Viewpoint slip: drifts off-centre during calm/builds, snaps true on drop, orbits in act 1
    pre_drop = (s.togo < 8.0 and s.since > 8.0) or (f.is_riser() and storm < 0.5)
    if storm < 0.45:
        target_slip = 0.60 * math.sin(st["phase"] * 0.18) + (0.45 if pre_drop else 0.0)
    elif act == 1:
        target_slip = 0.52 * math.sin(st["phase"] * 0.35)
    else:
        target_slip = 0.12 * math.sin(st["phase"] * 0.22)
    st["slip"] += (target_slip - st["slip"]) * (1.0 - math.exp(-beats / (0.6 if st["slap"] < 2.0 else 3.0)))

    # Hold down before drop so drop opens wide (>10% brighter)
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.38, 1.0)) if (s.togo < 8.0 and s.since > 8.0) else 1.0
    if s.calm > 4.0 and storm < 0.3:
        narrow *= 0.85

    # --- 1. THE TROMPE-L'OEIL DOME RINGS (blush, sky, old gold) ---------------------------------
    flat = math.exp(-st["slap"] / 0.72) if st["slap"] < 3.0 else 0.0
    slip_x = float(st["slip"]) * 0.85
    slip_z = float(st["slip"]) * 0.45
    inv_stretch = np.float32(1.0 / (1.0 + 0.55 * abs(st["slip"])))
    dx = (px - np.float32(slip_x)) * inv_stretch
    dy = (np.float32(1.10) - py) * np.float32(0.72 + 1.8 * flat)
    dz = (pz - np.float32(0.45 + slip_z)) * np.float32(0.88)
    dome_r = np.sqrt(dx * dx + dy * dy + dz * dz)

    breathe = 0.08 * math.sin(st["phase"] * math.pi / 4.0) + 0.09 * ear.thump * drive
    inv_w = np.float32(1.0 / ((0.085 + 0.042 * storm) * narrow))
    r_gold = np.float32(0.55 + breathe)
    r_sky = np.float32(1.16 + breathe * 1.12)
    r_blush = np.float32(1.76 + breathe * 1.22)

    phi = st["phase"] * (0.25 if storm > 0.5 else 0.08)
    ribs = np.float32(0.55) + np.float32(0.45) * (st["rib_cos"] * np.float32(math.cos(phi)) + st["rib_sin"] * np.float32(math.sin(phi)))
    if act == 2 and storm > 0.5:
        ribs = np.clip((ribs - np.float32(0.38)) * np.float32(2.3), 0.0, 1.0)
    mod = ribs * st["crowd_boost"]

    # Keep the slipping dome clearly visible in quiet verses/builds, then blaze in storm
    dome_gain = np.float32((0.46 + 0.44 * storm + 0.22 * drive) * alive * narrow * (1.0 - 0.65 * flat))
    ring_gold = np.clip(1.0 - np.abs(dome_r - r_gold) * inv_w, 0.0, 1.0)
    ring_sky = np.clip(1.0 - np.abs(dome_r - r_sky) * (inv_w * np.float32(0.90)), 0.0, 1.0)
    ring_blush = np.clip(1.0 - np.abs(dome_r - r_blush) * (inv_w * np.float32(0.86)), 0.0, 1.0)

    paint(rgb, c["gold"], ring_gold * mod * dome_gain)
    paint(rgb, c["sky"], ring_sky * mod * (dome_gain * np.float32(0.92)))
    paint(rgb, c["blush"], ring_blush * mod * (dome_gain * np.float32(0.88)))

    # Second drop: mirrored floor dome (hall of mirrors)
    if second and storm > 0.35:
        dy2 = (np.float32(1.10) + py) * np.float32(0.75)
        dome_r2 = np.sqrt(dx * dx + dy2 * dy2 + dz * dz)
        inv_mw = np.float32(1.0 / (0.10 + 0.04 * ear.thump))
        mir_gain = np.float32(0.60 * storm * alive * (1.0 if act in (0, 3) else 0.50))
        mir_gold = np.clip(1.0 - np.abs(dome_r2 - np.float32(0.62 + breathe)) * inv_mw, 0.0, 1.0)
        mir_blush = np.clip(1.0 - np.abs(dome_r2 - np.float32(1.36 + breathe)) * (inv_mw * np.float32(0.90)), 0.0, 1.0)
        paint(rgb, c["gold"], mir_gold * st["crowd_boost"] * mir_gain)
        paint(rgb, c["blush"], mir_blush * st["crowd_boost"] * (mir_gain * np.float32(0.85)))

    # --- 2. THE DROP SLAP: flattening the lie onto the roof square & front cornice --------------
    if flat > 0.02:
        paint(rgb, c["lantern"], np.clip(st["roof_tex"] * np.float32(flat), 0.0, 1.2) * np.float32(alive), st["roof_idx"])
        paint(rgb, c["gold"], min(1.0, flat * 1.1) * alive, st["front_top"])
        drop_y = np.float32(0.95 - 1.55 * (1.0 - flat))
        drop_slab = np.clip(1.0 - np.abs(st["front_py"] - drop_y) * np.float32(7.0), 0.0, 1.0)
        paint(rgb, c["blush"], drop_slab * np.float32(flat * alive), st["front_all"])

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.65 + 0.50 * storm) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.15:
        st["snare_t"] = 0.0
        st["snare_y"] = 0.72 if (st["notes"] % 2 == 0) else 0.05
        st["notes"] += 1
    else:
        st["snare_t"] += beats

    # KICK: golden vault wave surging up all 4 posts + expanding arch on the front face
    if st["kick_t"] < 1.2 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.42)
        gap = np.float32(1.38 * st["kick_t"]) - st["post_y"]
        surge = np.clip(gap * np.float32(11.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["gold"], surge * np.float32(0.95 * go * k_env), st["posts"])
        arch = np.clip(1.0 - np.abs(st["front_r"] - np.float32(0.25 + 1.65 * st["kick_t"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["blush"], arch * np.float32(0.88 * go * k_env), st["front_all"])

    # SNARE: crisp flat trompe-l'oeil paint plane slapping across the front & roof
    if st["snare_t"] < 0.95 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.26)
        plane_y = np.float32(st["snare_y"] - 0.30 * st["snare_t"])
        plane = np.clip(1.0 - np.abs(st["front_py"] - plane_y) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["lantern"], plane * np.float32(0.95 * go * s_env), st["front_all"])
        paint(rgb, c["sky"], 0.48 * go * s_env, st["front_top"])

    # BASS: deep celestial foundation along floor & lower front posts
    if st["bass"] > 0.10 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["plaster"], st["floor_w"] * np.float32(0.85 * b_lvl), st["floor_idx"])
        paint(rgb, c["sky"], st["floor_w"] * np.float32(0.45 * b_lvl * (0.4 + 0.6 * ear.thump)), st["floor_idx"])
        fp_h = np.clip((np.float32(0.12 + 0.72 * st["bass"]) - st["fp_y"]) * np.float32(3.5), 0.0, 1.0)
        paint(rgb, c["sky"], fp_h * np.float32(0.62 * b_lvl), st["front_posts"])

    rgb *= s.light

    # --- 4. THE HERO: THE OCULUS LANTERN & SUNBEAM SHAFTS (stays on top via s.hero_light) -------
    if h.note:
        st["shaft_t"] = 0.0
        st["shaft_x"] = (h.pitch - 0.5) * 1.4
    st["shaft_t"] += beats

    # The lantern at the front-top oculus: always legible, blazes on lead notes
    l_rad = np.float32((0.26 + 0.30 * h.level + 0.14 * storm) * (0.78 + 0.22 * narrow))
    lantern = np.clip((l_rad - st["oculus_d"]) * np.float32(5.0), 0.0, 1.0)
    l_pow = np.float32((0.55 + 0.70 * h.level + 0.35 * h.shine) * max(alive, 0.22) * s.hero_light)
    paint(rgb, c["lantern"], lantern * l_pow, st["oculus_near"])

    # On each lead note, a tilted golden sunbeam cuts down from the oculus across the front face
    if st["shaft_t"] < 2.0 and (h.held > 0.05 or h.level > 0.15):
        sh_env = math.exp(-st["shaft_t"] / 0.62) * (0.55 + 0.65 * h.level) * s.hero_light * alive
        roll = st["shaft_x"] * 0.45 + 0.30 * math.sin(st["phase"] * 0.5)
        cr, sr = np.float32(math.cos(roll)), np.float32(math.sin(roll))
        dist = np.abs((st["front_px"] - np.float32(st["shaft_x"] * 0.35)) * cr + (st["front_py"] - np.float32(0.2)) * sr)
        beam = np.clip(1.0 - dist * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["lantern"], beam * np.float32(sh_env * 0.72), st["front_all"])
        paint(rgb, c["gold"], beam * np.float32(sh_env * 0.52), st["front_all"])
