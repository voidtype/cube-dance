"""A nutcracker trying to remember where it put thirty thousand pine seeds: a pale grey bird with
ink-black wings pokes amber dots into the edges, and quiet blue snow comes down until every one is
gone. It hops, tilts its head, lines up two corners with thin sightlines, digs. Nothing. Digs a
wing's width over, and there's the gold. The drop is the whole map coming back: sightlines snap
between all the corners and each buried seed glows up through the snow where they cross."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Call to Mind",
    "artist": "Commix",
    "bpm": 179.0,
    "seconds": 232,
}
SWATCHES = {
    "snow": "#4a96e0",
    "bird": "#cfd8e2",
    "seed": "#ffb220",
    "sight": "#f0f9ff",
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

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_snow = (at.grain[front_posts] > 0.48).astype(np.float32)
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])
    # Scattered buried pine-seed caches across the entire front frame (blooming on the drop!)
    f_seeds = (at.grain[front_all] > 0.68).astype(np.float32)
    f_phase = np.ascontiguousarray((px[front_all] * np.float32(3.7) + py[front_all] * np.float32(5.1)).astype(np.float32))

    return {
        "hero": Hero("lead", 624, 1367),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "fp_y": fp_y,
        "fp_snow": fp_snow,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "f_seeds": f_seeds,
        "f_phase": f_phase,
        "phase": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    recall = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - recall
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]
    fp_y = st["fp_y"]

    # Quiet blue snow falling gently down the front posts & settling on the floor
    snow_fall = np.clip(np.sin((fp_y + np.float32(st["phase"] * 0.22)) * np.float32(22.0)) * np.float32(0.7) + np.float32(0.35), 0.0, 1.0)
    paint(rgb, c["snow"], snow_fall * st["fp_snow"] * np.float32((0.48 + 0.26 * recall) * vis * narrow), st["front_posts"])
    paint(rgb, c["snow"], (0.34 + 0.22 * bass + 0.18 * recall) * vis * narrow, st["front_floor"])

    # --- 1. QUIET / VERSES: NUTCRACKER POKES SEEDS, SNOW BURIES THEM, LINES UP CORNERS, DIGS! --
    if calm > 0.03:
        sc = vis * calm * narrow
        # 16-beat memory cycle:
        # 0..4: pokes amber seeds into the edge
        # 4..8: snow covers them over
        # 8..11: hops, casts thin corner sightline, digs at -0.25 -> nothing
        # 11..16: digs a wing's width over at +0.20 -> THERE'S THE GOLD!
        cyc16 = st["phase"] % 16.0
        if cyc16 < 4.0:
            bx = -0.60 + 0.80 * (cyc16 / 4.0)
            seed_a = 1.0
            sight_a = 0.0
        elif cyc16 < 8.0:
            bx = 0.20 + 0.40 * ((cyc16 - 4.0) / 4.0)
            seed_a = max(0.0, 1.0 - (cyc16 - 4.0) / 3.0)
            sight_a = 0.0
        elif cyc16 < 11.0:
            bx = -0.25
            seed_a = 0.0
            sight_a = math.sin(math.pi * (cyc16 - 8.0) / 3.0)
        else:
            bx = 0.22
            seed_a = min(1.0, (cyc16 - 11.0) / 1.2)
            sight_a = 0.35

        # Pale grey nutcracker bird hopping along the floor edge
        bird_m = np.clip(1.0 - np.abs(ff_x - np.float32(bx)) / np.float32(0.24), 0.0, 1.0)
        paint(rgb, c["bird"], bird_m * np.float32(1.15 * sc), st["front_floor"])

        # Buried / discovered amber-gold pine seed!
        if seed_a > 0.04:
            s_dot = np.clip(1.0 - np.abs(ff_x - np.float32(0.22)) / np.float32(0.18), 0.0, 1.0)
            paint(rgb, c["seed"], s_dot * np.float32(1.28 * seed_a * sc), st["front_floor"])

        # Thin white triangulation sightline lining up two corners across the roof!
        if sight_a > 0.04:
            paint(rgb, c["sight"], 0.65 * sight_a * sc, st["front_roof"])
            paint(rgb, c["sight"], 0.75 * sight_a * sc, st["front_corners"])
        else:
            paint(rgb, c["snow"], (0.18 + 0.12 * h.level) * sc, st["front_roof"])

    # --- 2. THE DROP: THE WHOLE MAP COMES BACK — SIGHTLINES SNAP & EVERY BURIED SEED GLOWS! ----
    if recall > 0.03:
        # Crisp ice-white triangulation sightlines snapping between ALL corners!
        s_wave = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(6.0) - np.float32(st["phase"] * 1.8))
        paint(rgb, c["sight"], s_wave * np.float32((0.82 + 0.28 * h.level) * recall * vis), st["front_roof"])
        paint(rgb, c["sight"], (0.78 + 0.25 * drive) * recall * vis, st["front_corners"])

        # Every buried amber-gold pine seed glows warmly up through the blue snow across the whole frame!
        seed_twinkle = np.float32(0.50) + np.float32(0.50) * np.sin(st["f_phase"] + np.float32(st["phase"] * 1.6))
        paint(rgb, c["seed"], st["f_seeds"] * seed_twinkle * np.float32((1.22 + 0.30 * bass) * recall * vis), st["front_all"])
        paint(rgb, c["seed"], (0.48 + 0.34 * bass) * recall * vis, st["front_floor"])
        paint(rgb, c["snow"], (0.38 + 0.26 * bass) * recall * vis, st["side_floor"])

    # --- 3. 179 BPM COMMIX LIQUID ROLLING DRUMS ------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * recall) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["seed"] if recall > 0.35 else c["snow"], 0.65 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["sight"], 0.75 * go * s_env, st["front_corners"])
        paint(rgb, c["sight"], 0.50 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Commix crystalline synth): rides on top via s.hero_light ----------------
    if h.level > 0.22 and (recall > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.74 * recall)
        paint(rgb, c["seed"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["sight"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
