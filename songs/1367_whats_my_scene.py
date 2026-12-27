"""A telly weatherman with the wrong magnets: a chunky yellow sun, a white cloud and a blue raindrop
get slapped onto the front face, peeled off and tried in another corner, never suiting. The chorus
drops the lot; the symbols slide down the board in a heap and he sticks them on the walls, floor
and roof instead."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "What's My Scene - 2005 Remaster",
    "artist": "Hoodoo Gurus",
    "bpm": 167.32,
    "seconds": 229,
}
SWATCHES = {
    "sun": "#ffd41c",
    "cloud": "#eef6ff",
    "rain": "#269cff",
    "board": "#20467a",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))
    side_roof = np.flatnonzero(roof & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])

    # 4 front corner anchor points for the chunky weather magnets
    corners_xy = ((-0.90, 0.90), (0.90, 0.90), (0.90, -0.90), (-0.90, -0.90))
    # Precomputed chunky magnet patch at each of the 4 front corners
    corner_patches = tuple(
        np.clip(1.0 - np.sqrt((fx - np.float32(cx)) ** 2 + (fy - np.float32(cy)) ** 2) / np.float32(0.58), 0.0, 1.0).astype(np.float32)
        for cx, cy in corners_xy
    )

    return {
        "hero": Hero("lead", 301, 882),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "side_roof": side_roof,
        "fp_y": fp_y,
        "ff_x": ff_x,
        "corner_patches": corner_patches,
        "phase": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    heap = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - heap
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["drop_t"] = 0.0
    st["drop_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: SUN, CLOUD & RAINDROP MAGNETS SLAPPED & PEELED CORNER TO CORNER ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Subtle studio weather-map board frame
        paint(rgb, c["board"], (0.20 + 0.12 * bass) * sc, st["front_floor"])
        paint(rgb, c["board"], (0.18 + 0.12 * drive) * sc, st["front_roof"])

        # Every 4 beats, the magnets shuffle to new corners (peel off -> slap onto next corner!)
        step = int(st["phase"] // 4.0)
        u4 = (st["phase"] % 4.0) / 4.0
        # Brief peel-off dip at end of bar, crisp slap-on punch at start of bar!
        slap = 1.0 + 0.35 * math.exp(-u4 / 0.18)
        peel = 1.0 - 0.55 * float(np.clip((u4 - 0.82) / 0.18, 0.0, 1.0))

        c_sun = step % 4
        c_cloud = (step + 1) % 4
        c_rain = (step + 2) % 4

        paint(rgb, c["sun"], st["corner_patches"][c_sun] * np.float32(1.05 * slap * peel * sc), st["front_all"])
        paint(rgb, c["cloud"], st["corner_patches"][c_cloud] * np.float32(0.95 * peel * sc), st["front_all"])
        paint(rgb, c["rain"], st["corner_patches"][c_rain] * np.float32(1.05 * peel * sc), st["front_all"])

    # --- 2. THE CHORUS: SLIDE DOWN IN A HEAP, THEN STUCK ON WALLS, FLOOR & ROOF INSTEAD! -------
    if heap > 0.03:
        cyc = (st["drop_t"] % 8.0) / 8.0
        c_pow = (0.85 + 0.32 * drive) * heap * vis

        if cyc < 0.28:
            # All 3 magnets lose grip and slide down the posts into a jumbled heap on the floor!
            u = cyc / 0.28
            slide_y = 0.88 * (1.0 - u * u)
            band = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(slide_y)) / np.float32(0.24), 0.0, 1.0)
            paint(rgb, c["sun"], band * np.float32(1.10 * c_pow), st["front_posts"])
            paint(rgb, c["cloud"], np.clip(1.0 - np.abs(st["fp_y"] - np.float32(max(0.05, slide_y - 0.16))) / np.float32(0.18), 0.0, 1.0) * np.float32(0.95 * c_pow), st["front_posts"])
            # Heap piling up on the floor in all 3 colors!
            paint(rgb, c["rain"], np.clip(1.0 - np.abs(st["ff_x"] + np.float32(0.45)) / np.float32(0.45), 0.0, 1.0) * np.float32(1.05 * u * c_pow), st["front_floor"])
            paint(rgb, c["sun"], np.clip(1.0 - np.abs(st["ff_x"]) / np.float32(0.40), 0.0, 1.0) * np.float32(1.10 * u * c_pow), st["front_floor"])
            paint(rgb, c["cloud"], np.clip(1.0 - np.abs(st["ff_x"] - np.float32(0.45)) / np.float32(0.45), 0.0, 1.0) * np.float32(1.00 * u * c_pow), st["front_floor"])
        else:
            # Stuck boldly on the ROOF, WALLS (posts), and FLOOR instead (rotating every 8-beat phrase!)
            rot = int(st["drop_t"] // 8.0) % 3
            cols = (c["sun"], c["cloud"], c["rain"])
            roof_col = cols[rot % 3]
            wall_col = cols[(rot + 1) % 3]
            floor_col = cols[(rot + 2) % 3]

            # Big chunky symbols slapped onto roof, walls, and floor!
            paint(rgb, roof_col, (0.85 + 0.30 * h.level) * heap * vis, st["front_roof"])
            paint(rgb, roof_col, 0.48 * heap * vis, st["side_roof"])
            paint(rgb, wall_col, (0.72 + 0.30 * drive) * heap * vis, st["front_posts"])
            paint(rgb, wall_col, 0.42 * heap * vis, st["side_posts"])
            paint(rgb, floor_col, (0.75 + 0.35 * bass) * heap * vis, st["front_floor"])
            paint(rgb, floor_col, 0.45 * heap * vis, st["side_floor"])

    # --- 3. 167 BPM AUSSIE POWER-POP ROCK DRUMS ------------------------------------------------
    go = drive * alive * (0.22 + 0.88 * heap) * narrow
    if st["kick_t"] < 0.80 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.25)
        paint(rgb, c["rain"] if heap < 0.4 else c["sun"], 0.80 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.62 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["cloud"], 0.94 * go * s_env, st["front_corners"])

    rgb *= s.light

    # --- 4. HERO LEAD (Hoodoo Gurus vocal & crunchy guitar): rides on top via s.hero_light -----
    if h.level > 0.22 and (heap > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * heap)
        paint(rgb, c["sun"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["cloud"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
