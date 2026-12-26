"""A chrome body that won't stay shot: a smooth sheet of liquid steel stands across the cube, cold blue
sliding over it, and each snare punches a round bright-lipped crater clean through. For a moment you see
black behind it, then the lip runs in and it's whole. The drop empties the magazine, craters opening
faster than they can heal, until it tears in two down the middle; both halves fold over, reach across
the hole with long silver fingers, and zip shut."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "T-2000", "artist": "Metrik", "bpm": 174.0, "seconds": 243}
SWATCHES = {
    "steel": "#98b8d6",
    "blue": "#1b74f5",
    "lip": "#f2fbff",
    "weld": "#7be8ff",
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

    front = pz > 0.66
    roof = py > 0.84
    floor = py < -0.84
    # Front-facing outer chrome bars (keeps lit share crisp ~25-32% while reading as a solid front frame)
    front_all = np.flatnonzero(front)
    side_fold = np.flatnonzero((np.abs(px) > 0.82) & (pz > -0.15) & (pz <= 0.66))
    front_posts = np.flatnonzero(at.post & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    af_x = np.ascontiguousarray(np.abs(fx))
    sy = np.ascontiguousarray(py[side_fold])
    sz = np.ascontiguousarray(pz[side_fold])
    side_reach = np.clip((sz + np.float32(0.15)) / np.float32(0.80), 0.0, 1.0).astype(np.float32)

    # 5 horizontal silver finger bands reaching across the torn center (including top/bottom rails)
    finger_ys = (-0.92, -0.46, 0.0, 0.46, 0.92)
    finger_band = np.zeros(fx.size, dtype=np.float32)
    for y0 in finger_ys:
        finger_band = np.maximum(finger_band, np.clip(1.0 - np.abs(fy - np.float32(y0)) / np.float32(0.14), 0.0, 1.0))

    # Crater targets placed right on the front truss perimeter so every snare visibly punches a black hole!
    targets = (
        (-0.48, 0.90), (0.90, 0.34), (0.42, -0.90), (-0.90, -0.28),
        (0.18, 0.90), (-0.90, 0.46), (-0.36, -0.90), (0.90, -0.44),
        (-0.88, 0.88), (0.58, 0.90), (0.88, -0.88), (-0.12, -0.90),
    )

    return {
        "hero": Hero("lead", 495, 1173),
        "score": Score(),
        "front_all": front_all,
        "side_fold": side_fold,
        "front_posts": front_posts,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "fx": fx,
        "fy": fy,
        "af_x": af_x,
        "sy": sy,
        "side_reach": side_reach,
        "finger_band": finger_band,
        "targets": targets,
        "t_idx": 0,
        "craters": [],
        "snare_cd": 0.0,
        "mag_cd": 0.0,
        "kick_ring": 0.0,
        "bass": 0.0,
        "phase": 0.0,
        "sheet_phase": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["sheet_phase"] = st["bass"] = st["kick_ring"] = 0.0
        st["snare_cd"] = st["mag_cd"] = 0.0
        st["craters"].clear()

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.20)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["sheet_phase"] += dt * (1.2 + 2.2 * drive + 1.8 * storm)
    ph = st["sheet_phase"]

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    drop = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0)) if pre_drop else 0.0
    build_dim = 1.0 - 0.56 * narrow

    st["snare_cd"] = max(0.0, st["snare_cd"] - dt)
    st["mag_cd"] = max(0.0, st["mag_cd"] - dt)
    st["kick_ring"] = max(0.0, st["kick_ring"] - dt * 3.0)
    if ear.kick:
        st["kick_ring"] = 1.0
    elif ear.thump > 0.35:
        st["kick_ring"] = max(st["kick_ring"], float(ear.thump))

    # 16-beat cycle during drop:
    # 0.00..0.38: empty the magazine (rapid craters)
    # 0.38..0.74: tear in two down the middle & fold halves onto sides
    # 0.74..1.00: silver fingers reach across and zip shut
    cyc = (st["phase"] % 16.0) / 16.0
    mag_phase = drop * float(np.clip(1.0 - max(0.0, cyc - 0.34) / 0.14, 0.0, 1.0))
    tear_open = drop * float(np.clip((cyc - 0.34) / 0.14, 0.0, 1.0)) * float(np.clip(1.0 - max(0.0, cyc - 0.76) / 0.20, 0.0, 1.0))
    reach_phase = drop * float(np.clip((cyc - 0.64) / 0.14, 0.0, 1.0)) * float(np.clip(1.0 - max(0.0, cyc - 0.94) / 0.06, 0.0, 1.0))
    zip_prog = float(np.clip((cyc - 0.78) / 0.20, 0.0, 1.0)) if drop > 0.25 else 0.0

    # Spawn bullet craters on snare hits (and rapid-fire during magazine dump)
    craters = st["craters"]
    if ear.snap and st["snare_cd"] <= 0.0 and narrow < 0.7:
        cx, cy = st["targets"][st["t_idx"] % len(st["targets"])]
        st["t_idx"] += 1
        max_r = 0.34 + 0.10 * drop + 0.08 * drive
        life = 1.15 if drop < 0.3 else 1.45
        craters.append([cx, cy, 0.0, max_r, life])
        st["snare_cd"] = 0.22 if drop < 0.3 else 0.11

    if mag_phase > 0.30 and (ear.kick or ear.beat or drive > 0.55) and st["mag_cd"] <= 0.0:
        cx, cy = st["targets"][st["t_idx"] % len(st["targets"])]
        st["t_idx"] += 1
        jx = 0.08 * math.sin(st["t_idx"] * 2.3)
        jy = 0.08 * math.cos(st["t_idx"] * 1.7)
        craters.append([
            float(np.clip(cx + jx, -0.95, 0.95)),
            float(np.clip(cy + jy, -0.95, 0.95)),
            0.0,
            0.32 + 0.14 * mag_phase,
            1.55,
        ])
        st["mag_cd"] = 0.12

    alive_craters = []
    for cr in craters:
        cr[2] += dt
        if cr[2] < cr[4]:
            alive_craters.append(cr)
    if len(alive_craters) > 10:
        alive_craters = alive_craters[-10:]
    st["craters"] = alive_craters

    fx = st["fx"]
    fy = st["fy"]
    af_x = st["af_x"]

    # Base liquid-steel sheet across front face (tightens into narrow core during pre-drop build)
    half_w = np.float32(1.08 - 0.72 * narrow)
    sheet_mask = np.clip((half_w - af_x) / np.float32(0.16), 0.0, 1.0)

    # Tear down the middle during drop: black chasm opens around px = 0
    gap = 0.62 * tear_open * (1.0 - 0.85 * zip_prog)
    if gap > 0.01:
        tear_keep = np.clip((af_x - np.float32(gap)) / np.float32(0.09), 0.0, 1.0)
        sheet_mask = sheet_mask * tear_keep
        tear_lip = np.clip(1.0 - np.abs(af_x - np.float32(gap + 0.06)) / np.float32(0.11), 0.0, 1.0) * np.float32(0.65 + 0.35 * bass)
    else:
        tear_lip = None

    # Punch craters clean through the sheet (black hole inside, bright running lip on rim)
    crater_lip = np.zeros_like(fx)
    for cx, cy, age, max_r, life in alive_craters:
        u = age / life
        if u < 0.16:
            r = max_r * (u / 0.16)
            lip_amp = 1.0
        elif u < 0.42:
            r = max_r
            lip_amp = 0.88
        else:
            r = max_r * max(0.0, 1.0 - (u - 0.42) / 0.58)
            lip_amp = 0.78 * (1.0 - 0.45 * (u - 0.42) / 0.58)
        if r < 0.015:
            continue
        dx = fx - np.float32(cx)
        dy = fy - np.float32(cy)
        d = np.sqrt(dx * dx + dy * dy)
        hole_keep = np.clip((d - np.float32(r - 0.03)) / np.float32(0.055), 0.0, 1.0)
        sheet_mask = sheet_mask * hole_keep
        lip_w = np.float32(0.075 + 0.025 * (1.0 - u))
        rim = np.clip(1.0 - np.abs(d - np.float32(r)) / lip_w, 0.0, 1.0) * np.float32(lip_amp)
        np.maximum(crater_lip, rim, out=crater_lip)

    # Cold-blue metallic sheen sliding smoothly across the liquid steel (sculpted so troughs stay crisp)
    sheen1 = np.clip(np.sin(fx * np.float32(2.6) - fy * np.float32(1.9) + np.float32(ph)) * np.float32(0.75) + np.float32(0.35), 0.0, 1.0)
    sheen2 = np.clip(np.sin(fx * np.float32(4.2) + fy * np.float32(3.1) - np.float32(ph * 1.35)) * np.float32(0.70) + np.float32(0.30), 0.0, 1.0)
    kick_y = np.float32(math.sin(ph * 1.8) * 0.65)
    kick_ripple = np.float32(st["kick_ring"]) * np.clip(1.0 - np.abs(fy - kick_y) / np.float32(0.28), 0.0, 1.0)

    scale = vis * build_dim
    base_level = (0.04 + 0.06 * drive + 0.14 * drop + 0.08 * bass) * scale

    steel_m = sheet_mask * (np.float32(base_level) + np.float32((0.24 + 0.34 * drop) * scale) * sheen2 + np.float32(0.32 * scale) * kick_ripple)
    blue_m = sheet_mask * np.float32((0.18 + 0.30 * drive + 0.42 * drop + 0.18 * bass) * scale) * sheen1
    paint(rgb, c["steel"], steel_m, st["front_all"])
    paint(rgb, c["blue"], blue_m, st["front_all"])

    # Paint bright crater lips
    if np.any(crater_lip > 0.02):
        lip_gain = (0.76 + 0.30 * drop + (0.20 if ear.snap else 0.0)) * vis * (1.0 - 0.35 * narrow)
        paint(rgb, c["lip"], crater_lip * np.float32(lip_gain), st["front_all"])
        paint(rgb, c["weld"], crater_lip * np.float32((0.28 * drop + 0.22 * h.level) * vis), st["front_all"])

    # Paint rolled tear lips
    if tear_lip is not None:
        paint(rgb, c["lip"], tear_lip * np.float32((0.68 + 0.34 * drive) * vis), st["front_all"])
        paint(rgb, c["blue"], tear_lip * np.float32(0.34 * vis), st["front_all"])

    # Silver fingers reaching across the black chasm and zipping shut
    if reach_phase > 0.02 and gap > 0.04:
        reach_in = np.float32(gap * (1.0 - 0.95 * reach_phase))
        in_gap = (af_x < np.float32(gap + 0.05)) & (af_x > reach_in)
        if np.any(in_gap):
            fing = st["finger_band"] * in_gap.astype(np.float32) * np.float32(reach_phase * vis)
            paint(rgb, c["lip"], fing * np.float32(0.82 + 0.22 * h.level), st["front_all"])
            paint(rgb, c["weld"], fing * np.float32(0.38), st["front_all"])

    # Moving zip-weld spark sealing the center line from bottom to top
    if zip_prog > 0.01 and drop > 0.25:
        zip_y = np.float32(-0.95 + 1.90 * zip_prog)
        seam = np.clip(1.0 - af_x / np.float32(0.12), 0.0, 1.0) * np.clip(1.0 - np.abs(fy - zip_y) / np.float32(0.22), 0.0, 1.0)
        sealed = np.clip(1.0 - af_x / np.float32(0.09), 0.0, 1.0) * (fy < zip_y).astype(np.float32) * np.float32(1.0 - zip_prog * 0.6)
        paint(rgb, c["lip"], seam * np.float32(1.10 * vis), st["front_all"])
        paint(rgb, c["weld"], (seam * np.float32(0.70) + sealed * np.float32(0.45)) * np.float32(vis), st["front_all"])

    # Folded chrome halves wrap onto the side truss rails ONLY as the sheet tears open during the drop
    fold_amt = (0.82 * tear_open + 0.28 * drop * bass * tear_open) * scale
    if fold_amt > 0.04:
        side_sheen = np.clip(np.sin(st["sy"] * np.float32(2.8) - np.float32(ph * 1.4)) * np.float32(0.65) + np.float32(0.40), 0.0, 1.0)
        paint(rgb, c["steel"], np.float32(fold_amt * 0.72) * st["side_reach"] * side_sheen, st["side_fold"])
        paint(rgb, c["blue"], np.float32(fold_amt * 0.60) * st["side_reach"] * (np.float32(1.0) - np.float32(0.5) * side_sheen), st["side_fold"])

    # Kick/lead chrome glint on front posts, roof & floor rails
    edge_hit = (0.34 * st["kick_ring"] + 0.34 * h.level * drop) * scale
    if edge_hit > 0.03:
        paint(rgb, c["lip"], edge_hit * 0.60, st["front_posts"])
        paint(rgb, c["blue"], edge_hit * 0.44, st["front_floor"])
        paint(rgb, c["weld"], edge_hit * 0.48, st["front_roof"])

    rgb *= s.light

    # Hero lead glint rides on top of the liquid-chrome surface via s.hero_light
    if h.level > 0.22 and (drop > 0.25 or h.on):
        glint = (h.level - 0.14) * s.hero_light * vis * (0.35 + 0.80 * drop)
        paint(rgb, c["weld"], glint * 0.72, st["front_roof"])
        if np.any(crater_lip > 0.05):
            paint(rgb, c["lip"], crater_lip * np.float32(0.55 * glint), st["front_all"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
