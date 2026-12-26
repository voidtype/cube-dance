"""A big scarlet buoy held under water for a dare: a solid ball is shoved down through dark petrol
blue, trembling harder the deeper it goes while bubbles leak up the posts. The drop lets go and it
rockets out through the roof, hangs a beat, then slaps down and bobs."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Dare - Hold It Down",
    "artist": "Friction",
    "bpm": 174.0,
    "seconds": 254,
}
SWATCHES = {
    "petrol": "#0e5c7a",
    "buoy": "#ff1e26",
    "bubble": "#d4f7ff",
    "spray": "#ff7038",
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

    front_posts = np.flatnonzero(at.post & front)
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.30))
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_grain = np.ascontiguousarray(at.grain[front_posts].astype(np.float32))
    ff_ax = np.ascontiguousarray(np.abs(px[front_floor]))
    fr_ax = np.ascontiguousarray(np.abs(px[front_roof]))

    return {
        "hero": Hero("lead", 344, 785),
        "score": Score(),
        "front_posts": front_posts,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "fp_y": fp_y,
        "fp_grain": fp_grain,
        "ff_ax": ff_ax,
        "fr_ax": fr_ax,
        "phase": 0.0,
        "breach_t": 9.0,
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
        st["breach_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    breach = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - breach
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["breach_t"] = 0.0
    st["breach_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fp_y = st["fp_y"]

    # --- 1. QUIET / BUILD: SCARLET BUOY SHOVED DOWN THROUGH DARK PETROL BLUE + LEAKING BUBBLES -
    if calm > 0.03:
        # Shoved progressively deeper over each 16-beat hold, and pinned to the floor in pre-drop!
        if pre_drop:
            buoy_y = 0.08 + 0.22 * narrow
        else:
            buoy_y = 0.72 - 0.60 * ((st["phase"] % 16.0) / 16.0)
        depth = 1.0 - buoy_y
        # Trembles harder the deeper it is held under!
        tremble = 0.038 * depth * math.sin(st["phase"] * 12.5)
        by = float(np.clip(buoy_y + tremble, 0.04, 0.92))

        # Dark petrol-blue deep water filling the posts & floor
        water_ripple = np.float32(0.55) + np.float32(0.45) * np.sin(fp_y * np.float32(7.5) - np.float32(st["phase"] * 0.9))
        paint(rgb, c["petrol"], water_ripple * np.float32((0.46 + 0.22 * bass) * vis * calm * narrow), st["front_posts"])
        paint(rgb, c["petrol"], (0.38 + 0.20 * bass) * vis * calm * narrow, st["front_floor"])

        # Bubbles leaking steadily UP the posts from the submerged scarlet buoy!
        above = (fp_y > np.float32(by)).astype(np.float32)
        bub_rise = np.clip(np.sin((fp_y - np.float32(st["phase"] * 0.36)) * np.float32(28.0)) * np.float32(0.8) + np.float32(0.25), 0.0, 1.0)
        bub = above * bub_rise * (st["fp_grain"] > 0.48).astype(np.float32)
        paint(rgb, c["bubble"], bub * np.float32((0.68 + 0.38 * depth) * vis * calm * narrow), st["front_posts"])

        # Solid scarlet buoy ball trembling underwater
        ball_p = np.clip(1.0 - np.abs(fp_y - np.float32(by)) / np.float32(0.22), 0.0, 1.0)
        paint(rgb, c["buoy"], ball_p * np.float32((1.05 + 0.25 * depth) * vis * calm * narrow), st["front_posts"])
        if by < 0.28:
            ball_f = np.clip(1.0 - st["ff_ax"] / np.float32(0.55), 0.0, 1.0)
            paint(rgb, c["buoy"], ball_f * np.float32(1.05 * vis * calm * narrow), st["front_floor"])

    # --- 2. THE DROP: ROCKETS OUT THROUGH THE ROOF, HANGS A BEAT, SLAPS DOWN & BOBS! -----------
    if breach > 0.03:
        # 8-beat breach-hang-slap-bob cycle (synced to s.drop!)
        cyc = (st["breach_t"] % 8.0)
        slap_env = 0.0
        if cyc < 1.4:
            # Rockets straight up through the roof!
            u = cyc / 1.4
            by = 0.10 + 0.94 * (u ** 0.7)
            rocket = 1.0
            hang = 0.0
        elif cyc < 2.5:
            # Hangs a beat right at the roof!
            by = 0.98
            rocket = 0.2
            hang = 1.0
        elif cyc < 3.6:
            # Slaps back down into the water!
            u = (cyc - 2.5) / 1.1
            by = 0.98 - 0.88 * (u * u)
            rocket = 0.0
            hang = 0.0
            if u > 0.72:
                slap_env = (u - 0.72) / 0.28
        else:
            # Bobs vigorously on the petrol-blue surface!
            u = cyc - 3.6
            by = 0.42 + 0.28 * math.sin(u * 2.8) * math.exp(-u * 0.35)
            rocket = 0.0
            hang = 0.0
            if u < 0.7:
                slap_env = math.exp(-u / 0.28)

        # Petrol-blue ocean surging below the waterline
        sea_lvl = np.clip((np.float32(0.55) - fp_y) / np.float32(0.20), 0.0, 1.0)
        paint(rgb, c["petrol"], sea_lvl * np.float32((0.55 + 0.35 * bass) * breach * vis), st["front_posts"])
        paint(rgb, c["petrol"], (0.48 + 0.32 * bass) * breach * vis, st["front_floor"])

        # Scarlet buoy rocketing / hanging / bobbing!
        b_ball = np.clip(1.0 - np.abs(fp_y - np.float32(by)) / np.float32(0.28), 0.0, 1.0)
        paint(rgb, c["buoy"], b_ball * np.float32(1.22 * breach * vis), st["front_posts"])
        if rocket > 0.3:
            # Blazing whitewater rocket trail behind the ascending buoy
            trail = np.clip((np.float32(by) - fp_y) / np.float32(0.55), 0.0, 1.0) * (fp_y < np.float32(by)).astype(np.float32)
            paint(rgb, c["bubble"], trail * np.float32(0.95 * rocket * breach * vis), st["front_posts"])
        if hang > 0.3 or by > 0.82:
            # Buoy hangs right across the roof!
            roof_b = np.clip(1.0 - st["fr_ax"] / np.float32(0.75), 0.0, 1.0)
            paint(rgb, c["buoy"], roof_b * np.float32(1.18 * breach * vis), st["front_roof"])
            paint(rgb, c["bubble"], 0.72 * breach * vis, st["front_corners"])
        if slap_env > 0.04:
            # Massive slap-down splash across the floor & out onto the side posts!
            paint(rgb, c["bubble"], 1.08 * slap_env * breach * vis, st["front_floor"])
            paint(rgb, c["spray"], 0.88 * slap_env * breach * vis, st["front_corners"])
            paint(rgb, c["bubble"], 0.52 * slap_env * breach * vis, st["side_posts"])

    # --- 3. 174 BPM FRICTION DRUMS & SUB -------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * breach) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["buoy"], 0.84 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["bubble"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["spray"] if breach > 0.35 else c["bubble"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Friction dancefloor lead): rides on top via s.hero_light ----------------
    if h.level > 0.22 and (breach > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * breach)
        paint(rgb, c["spray"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["bubble"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
