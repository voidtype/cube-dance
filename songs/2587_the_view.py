"""A coin-fed viewer on a clifftop: black everywhere but one soft round hole, and through it a slice
of silver sea, a headland, a strip of peach sky. It pans slowly, stops on things, a sail, a lit
window, goes back to them. A tick underneath counts what you've paid for. Then the clunk, and dark.
The drop is stepping away from the eyepiece: the round edge slides off in every direction and the
whole horizon is there, sea on three sides, peach and slate, wide and still moving."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "The View",
    "artist": "DRS/LSB/Tyler Daley",
    "bpm": 174.0,
    "seconds": 387,
}
SWATCHES = {
    "sea": "#8ab8d4",
    "sky": "#ffa872",
    "slate": "#32527a",
    "glint": "#fff0c4",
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
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)
    # Sea on three sides: left side floor + front floor + right side floor (plus lower side posts during drop)
    side_sea = np.flatnonzero((floor | (py < -0.35)) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.45))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    ff_x = np.ascontiguousarray(px[front_floor])
    ss_z = np.ascontiguousarray(pz[side_sea])

    # Precomputed sky/sea masks on front_all (horizon at y = 0.05)
    sky_mask = np.clip((fy - np.float32(0.02)) / np.float32(0.28), 0.0, 1.0).astype(np.float32)
    sea_mask = np.clip((np.float32(0.08) - fy) / np.float32(0.28), 0.0, 1.0).astype(np.float32)
    # Coastal headland silhouette rising gently on the left side near the horizon
    headland = (
        np.clip((np.float32(-0.10) - fx) / np.float32(0.35), 0.0, 1.0)
        * np.clip(1.0 - np.abs(fy - np.float32(0.04)) / np.float32(0.32), 0.0, 1.0)
    ).astype(np.float32)

    # Points of interest the clifftop viewer pans to and pauses on: (x, y)
    # (0: sail on right sea, 1: lit headland window on left, 2: peach sunset cloud top-right, 3: distant buoy bottom-left)
    pois = (
        (0.86, -0.32),
        (-0.86, 0.16),
        (0.45, 0.88),
        (-0.48, -0.88),
    )

    return {
        "hero": Hero("lead", 322, 549),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "side_sea": side_sea,
        "fx": fx,
        "fy": fy,
        "ff_x": ff_x,
        "ss_z": ss_z,
        "sky_mask": sky_mask,
        "sea_mask": sea_mask,
        "headland": headland,
        "pois": pois,
        "phase": 0.0,
        "open_t": 9.0,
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
        st["open_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    panorama = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - panorama
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.18, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["open_t"] = 0.0
    st["open_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fx = st["fx"]
    fy = st["fy"]

    # Living coastal wave motion (always gently moving)
    sea_wave = np.float32(0.55) + np.float32(0.45) * np.sin(fx * np.float32(4.2) - np.float32(st["phase"] * 1.15))
    sky_drift = np.float32(0.60) + np.float32(0.40) * np.sin(fx * np.float32(2.4) + np.float32(st["phase"] * 0.55))

    # --- 1. QUIET / VERSES: COIN-FED CLIFFTOP VIEWER (soft round hole panning & pausing) -------
    if calm > 0.03:
        # Pan slowly between points of interest, pausing smoothly at each one!
        pois = st["pois"]
        seg = (st["phase"] * 0.08) % len(pois)
        i0 = int(seg) % len(pois)
        i1 = (i0 + 1) % len(pois)
        u_raw = seg - math.floor(seg)
        # Smooth hold at start/end of each segment (pauses on the sail / lit window!)
        u_pan = float(np.clip((u_raw - 0.30) / 0.45, 0.0, 1.0))
        u_pan = u_pan * u_pan * (3.0 - 2.0 * u_pan)
        vx = pois[i0][0] * (1.0 - u_pan) + pois[i1][0] * u_pan
        vy = pois[i0][1] * (1.0 - u_pan) + pois[i1][1] * u_pan

        # Soft round viewfinder aperture (shrinks to dark clunk right before the drop)
        rad = np.float32(0.98 * narrow)
        d_ap = np.sqrt((fx - np.float32(vx)) ** 2 + (fy - np.float32(vy)) ** 2)
        aper = np.clip((rad - d_ap) / np.float32(0.28), 0.0, 1.0)

        sc = (0.72 + 0.25 * drive) * vis * calm * narrow
        paint(rgb, c["sky"], aper * st["sky_mask"] * sky_drift * np.float32(sc), st["front_all"])
        paint(rgb, c["sea"], aper * st["sea_mask"] * sea_wave * np.float32(sc), st["front_all"])
        paint(rgb, c["slate"], aper * st["headland"] * np.float32(0.85 * sc), st["front_all"])

        # Sail / lit window glint when the viewer pauses on a POI
        paused = 1.0 if (u_raw < 0.30 or u_raw > 0.75) else 0.25
        glint_dot = np.clip(1.0 - d_ap / np.float32(0.24), 0.0, 1.0)
        paint(rgb, c["glint"], glint_dot * np.float32(0.85 * paused * vis * calm * narrow), st["front_all"])

        # Coin-timer tick underneath along front_floor counting what you've paid for
        tick_x = -0.82 + 1.64 * ((st["phase"] * 0.125) % 1.0)
        tick_pulse = 0.45 + 0.55 * math.exp(-((st["phase"] % 1.0) / 0.25))
        tick_m = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(tick_x)) / np.float32(0.18), 0.0, 1.0)
        paint(rgb, c["glint"], tick_m * np.float32(0.75 * tick_pulse * vis * calm * narrow), st["front_floor"])

    # --- 2. THE DROP: STEPPING AWAY FROM THE EYEPIECE — WIDE HORIZON, SEA ON THREE SIDES! ------
    if panorama > 0.03:
        # Round aperture slides off rapidly in every direction on s.drop
        open_r = min(2.6, 0.55 + st["open_t"] * 1.45)
        d_c = np.sqrt(fx * fx + fy * fy)
        wide = np.clip((np.float32(open_r) - d_c) / np.float32(0.25), 0.0, 1.0)

        p_pow = (0.76 + 0.32 * drive + 0.24 * bass) * panorama * vis
        # Peach sky wide across the top & upper posts
        paint(rgb, c["sky"], wide * st["sky_mask"] * sky_drift * np.float32(p_pow), st["front_all"])
        # Silver & slate sea wide across the bottom & lower posts
        paint(rgb, c["sea"], wide * st["sea_mask"] * sea_wave * np.float32(p_pow), st["front_all"])
        paint(rgb, c["slate"], wide * st["sea_mask"] * (np.float32(1.0) - sea_wave) * np.float32(0.85 * p_pow), st["front_all"])

        # Sea on THREE sides: rolling silver-slate swell extends along left & right lower side rails!
        side_wave = np.float32(0.45) + np.float32(0.55) * np.sin(st["ss_z"] * np.float32(4.5) + np.float32(st["phase"] * 1.4))
        paint(rgb, c["sea"], side_wave * np.float32((0.46 + 0.30 * bass) * panorama * vis), st["side_sea"])
        paint(rgb, c["slate"], (np.float32(1.0) - side_wave) * np.float32((0.40 + 0.25 * bass) * panorama * vis), st["side_sea"])

    # --- 3. 174 BPM LIQUID DNB DRUMS -----------------------------------------------------------
    go = drive * alive * (0.18 + 0.90 * panorama) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["sea"], 0.78 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["glint"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["sky"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Tyler Daley's soulful vocal): rides on top via s.hero_light -------------
    if h.level > 0.22 and (panorama > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.78 * panorama)
        paint(rgb, c["glint"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["sky"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
