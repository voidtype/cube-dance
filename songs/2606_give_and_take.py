"""A cliff railway that runs on water: two cars on one cable, coral on the left slope, mint on the
right, tied so that one can only go up if the other comes down. At the top a tank fills, a blue line
creeping up inside the car; it gets heavy, tips over the edge and hauls its friend to the summit,
waves in passing, and empties itself out at the bottom. In the drop they trade places on every bar,
water crashing off the foot of each slope, the cable singing bright between them."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Give & Take",
    "artist": "Netsky",
    "bpm": 175.0,
    "seconds": 252,
}
SWATCHES = {
    "coral": "#ff5848",
    "mint": "#32f2a8",
    "water": "#26aeff",
    "cable": "#fff0c2",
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

    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 419, 1248),
        "score": Score(),
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "fr_x": fr_x,
        "ff_x": ff_x,
        "phase": 0.0,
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
        st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    trading = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - trading
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    lp_y = st["lp_y"]
    rp_y = st["rp_y"]

    # --- 1. QUIET / VERSES: WATER-BALANCED CLIFF RAILWAY (FILL -> TIP -> HAUL -> EMPTY) --------
    if calm > 0.03:
        cyc16 = st["phase"] % 16.0
        fill_l = 0.0
        fill_r = 0.0
        drain_side = 0  # -1 left, +1 right
        if cyc16 < 4.5:
            # Coral fills with blue water at top-left; mint waits at bottom-right
            y_l, y_r = 0.86, 0.14
            fill_l = cyc16 / 4.5
            drain_side = 1
        elif cyc16 < 8.0:
            # Coral tips over & hauls mint up to the summit!
            u = (cyc16 - 4.5) / 3.5
            u_s = u * u * (3.0 - 2.0 * u)
            y_l = 0.86 - 0.72 * u_s
            y_r = 0.14 + 0.72 * u_s
            fill_l = 1.0 - 0.3 * u
        elif cyc16 < 12.5:
            # Mint fills with blue water at top-right; coral empties at bottom-left
            y_l, y_r = 0.14, 0.86
            fill_r = (cyc16 - 8.0) / 4.5
            drain_side = -1
        else:
            # Mint tips over & hauls coral back up!
            u = (cyc16 - 12.5) / 3.5
            u_s = u * u * (3.0 - 2.0 * u)
            y_l = 0.14 + 0.72 * u_s
            y_r = 0.86 - 0.72 * u_s
            fill_r = 1.0 - 0.3 * u

        sc = vis * calm * narrow
        # Connecting cable running up above both cars and across the top pulley rail
        paint(rgb, c["cable"], (lp_y > np.float32(y_l)).astype(np.float32) * np.float32(0.32 * sc), st["left_post"])
        paint(rgb, c["cable"], (rp_y > np.float32(y_r)).astype(np.float32) * np.float32(0.32 * sc), st["right_post"])
        paint(rgb, c["cable"], (0.34 + 0.18 * drive) * sc, st["front_roof"])

        # Coral left car & Mint right car
        car_l = np.clip(1.0 - np.abs(lp_y - np.float32(y_l)) / np.float32(0.20), 0.0, 1.0)
        car_r = np.clip(1.0 - np.abs(rp_y - np.float32(y_r)) / np.float32(0.20), 0.0, 1.0)
        paint(rgb, c["coral"], car_l * np.float32(1.05 * sc), st["left_post"])
        paint(rgb, c["mint"], car_r * np.float32(1.05 * sc), st["right_post"])

        # Blue ballast water line creeping up inside the car at the summit!
        if fill_l > 0.05:
            wl = car_l * (lp_y < np.float32(y_l - 0.14 + 0.28 * fill_l)).astype(np.float32)
            paint(rgb, c["water"], wl * np.float32(0.95 * sc), st["left_post"])
        if fill_r > 0.05:
            wr = car_r * (rp_y < np.float32(y_r - 0.14 + 0.28 * fill_r)).astype(np.float32)
            paint(rgb, c["water"], wr * np.float32(0.95 * sc), st["right_post"])

        # Wave in passing when both cars meet at midpoint!
        if abs(y_l - y_r) < 0.20:
            wave_p = 1.0 - abs(y_l - y_r) / 0.20
            paint(rgb, c["cable"], car_l * np.float32(0.85 * wave_p * sc), st["left_post"])
            paint(rgb, c["cable"], car_r * np.float32(0.85 * wave_p * sc), st["right_post"])

        # Emptying water gently out at the bottom of the slope
        if drain_side != 0:
            d_mask = (st["ff_x"] < 0.0) if drain_side < 0 else (st["ff_x"] > 0.0)
            paint(rgb, c["water"], d_mask.astype(np.float32) * np.float32((0.46 + 0.25 * bass) * sc), st["front_floor"])

    # --- 2. THE DROP: TRADE PLACES EVERY BAR, WATER CRASHING AT FOOT, CABLE SINGING BRIGHT! ----
    if trading > 0.03:
        bar_idx = int(st["phase"] // 4.0)
        u = (st["phase"] % 4.0) / 4.0
        u_s = u * u * (3.0 - 2.0 * u)
        if bar_idx % 2 == 0:
            y_l = 0.90 - 0.80 * u_s
            y_r = 0.10 + 0.80 * u_s
        else:
            y_l = 0.10 + 0.80 * u_s
            y_r = 0.90 - 0.80 * u_s

        t_pow = (0.85 + 0.30 * drive) * trading * vis
        # Fast-trading coral & mint cars with bright motion tails
        car_l = np.clip(1.0 - np.abs(lp_y - np.float32(y_l)) / np.float32(0.28), 0.0, 1.0)
        car_r = np.clip(1.0 - np.abs(rp_y - np.float32(y_r)) / np.float32(0.28), 0.0, 1.0)
        paint(rgb, c["coral"], car_l * np.float32(1.18 * t_pow), st["left_post"])
        paint(rgb, c["mint"], car_r * np.float32(1.18 * t_pow), st["right_post"])

        # Cable singing bright with harmonic vibration between them across the top & upper posts!
        sing = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(14.0) + np.float32(st["phase"] * 5.2))
        paint(rgb, c["cable"], sing * np.float32((0.88 + 0.30 * h.level) * trading * vis), st["front_roof"])
        paint(rgb, c["cable"], (lp_y > np.float32(y_l)).astype(np.float32) * np.float32(0.55 * trading * vis), st["left_post"])
        paint(rgb, c["cable"], (rp_y > np.float32(y_r)).astype(np.float32) * np.float32(0.55 * trading * vis), st["right_post"])

        # Water crashing off the foot of each slope at the end/start of every bar!
        crash = max(math.exp(-u / 0.25), math.exp(-(1.0 - u) / 0.22))
        paint(rgb, c["water"], (0.52 + 0.65 * crash + 0.30 * bass) * trading * vis, st["front_floor"])
        paint(rgb, c["water"], (0.32 + 0.45 * crash) * trading * vis, st["side_floor"])

    # --- 3. 175 BPM NETSKY DRUMS & SUB ---------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * trading) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["water"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["cable"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["cable"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Netsky synth & vocal): rides on top via s.hero_light --------------------
    if h.level > 0.22 and (trading > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * trading)
        paint(rgb, c["cable"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["water"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
