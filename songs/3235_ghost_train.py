"""The ghost train at the fair, from the front car: a little iron car jerks along a bent rail of dull
violet, swings hard at each corner and bangs through a pair of black double doors into the next dark
room. Things light up for half a second only: a bone hand, a bat on a wire, a cobweb at face height,
in sickly green. The drop knocks the last doors open on to another car coming the other way on the
same rail, and it's empty, and it goes straight through."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Ghost Train (Original Mix)",
    "artist": "Knife Party",
    "bpm": 124.0,
    "seconds": 256,
}
SWATCHES = {
    "rail": "#7b38bf",
    "scare": "#76ff38",
    "ghost": "#c8f6ff",
    "bang": "#ff9830",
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
    # Depth rails running from back to front along floor & roof so the oncoming car visibly rushes toward us!
    depth_rails = np.flatnonzero((floor | roof) & (np.abs(px) > 0.78) & (pz <= 0.62))
    floor_depth = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    af_x = np.ascontiguousarray(np.abs(fx))
    ff_x = np.ascontiguousarray(px[front_floor])
    dr_z = np.ascontiguousarray(((pz[depth_rails] + 1.0) * 0.5).astype(np.float32))

    # Precomputed 3 half-second sickly-green dark-ride scare masks on front_all:
    # 0: Bone hand (splayed fingers reaching up the right post & lower corner)
    hand_fingers = (
        np.clip(1.0 - np.abs(fy - np.float32(-0.60)) / np.float32(0.11), 0.0, 1.0)
        + np.clip(1.0 - np.abs(fy - np.float32(-0.22)) / np.float32(0.10), 0.0, 1.0)
        + np.clip(1.0 - np.abs(fy - np.float32(0.16)) / np.float32(0.10), 0.0, 1.0)
        + np.clip(1.0 - np.abs(fy - np.float32(0.54)) / np.float32(0.10), 0.0, 1.0)
    )
    scare_hand = np.clip(hand_fingers, 0.0, 1.0) * (fx > 0.45).astype(np.float32)

    # 1: Bat on a wire (wings spread along the top rail with a central dip)
    bat_wings = np.clip(1.0 - np.abs(af_x - np.float32(0.46)) / np.float32(0.32), 0.0, 1.0) * (fy > 0.62).astype(np.float32)
    scare_bat = np.clip(bat_wings, 0.0, 1.0)

    # 2: Cobweb at face height (spanned across upper-left & upper-right posts + corners)
    web_h = np.clip(1.0 - np.abs(fy - np.float32(0.28)) / np.float32(0.24), 0.0, 1.0) * (af_x > 0.72).astype(np.float32)
    web_c = np.clip(1.0 - (np.abs(af_x - np.float32(0.88)) + np.abs(fy - np.float32(0.88))) / np.float32(0.42), 0.0, 1.0)
    scare_web = np.maximum(web_h, web_c).astype(np.float32)

    return {
        "hero": Hero("lead", 333, 839),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "depth_rails": depth_rails,
        "floor_depth": floor_depth,
        "fx": fx,
        "fy": fy,
        "af_x": af_x,
        "ff_x": ff_x,
        "dr_z": dr_z,
        "scares": (scare_hand, scare_bat, scare_web),
        "scare_idx": 0,
        "scare_age": 9.0,
        "door_age": 9.0,
        "phase": 0.0,
        "kick_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["scare_age"] = st["door_age"] = st["kick_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.20)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    collision = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - collision
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["scare_age"] += dt
    st["door_age"] += dt

    # Trigger half-second sickly-green dark-ride scare on snare (cooldown >= 0.65s so never strobe)
    if ear.snap and st["scare_age"] > 0.65 and not pre_drop:
        st["scare_age"] = 0.0
        st["scare_idx"] = (st["scare_idx"] + 1) % 3

    # Bang through black double doors every 8 beats (and right on drop impact!)
    if s.drop or (ear.beat and int(st["phase"]) % 8 == 0 and st["door_age"] > 1.5):
        st["door_age"] = 0.0

    fx = st["fx"]
    fy = st["fy"]
    af_x = st["af_x"]

    # --- 1. BENT RAIL OF DULL VIOLET & JERKING IRON CAR (quiet / build / groove) ---------------
    # Car jerks from side to side along the floor rail, swinging hard at corners
    car_x = math.sin(st["phase"] * 0.78) * 0.78 + 0.14 * math.sin(st["phase"] * 3.14)
    rail_car = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(car_x)) / np.float32(0.46), 0.0, 1.0)
    rail_base = (0.34 + 0.24 * drive + 0.26 * bass) * vis * narrow
    paint(rgb, c["rail"], (np.float32(0.38) + np.float32(0.62) * rail_car) * np.float32(rail_base), st["front_floor"])
    # Bent violet track rails stretching back into the dark tunnel + faint door-jamb frame
    paint(rgb, c["rail"], (0.28 + 0.18 * drive) * vis * narrow, st["floor_depth"])
    paint(rgb, c["rail"], (0.18 + 0.14 * drive) * vis * calm * narrow, st["front_posts"])
    paint(rgb, c["rail"], (0.14 + 0.12 * drive) * vis * calm * narrow, st["front_roof"])

    # Corner swing: when car jerks past |car_x| > 0.55, the outer post & corner lean into the turn
    if abs(car_x) > 0.48 and calm > 0.05:
        swing_side = (fx > 0.65) if car_x > 0 else (fx < -0.65)
        swing_m = swing_side.astype(np.float32) * np.clip((np.float32(0.35) - fy) / np.float32(1.35), 0.0, 1.0)
        paint(rgb, c["rail"], swing_m * np.float32((0.48 + 0.30 * drive) * vis * calm * narrow), st["front_all"])

    # Black double doors banging open (edges fly outward from center with a warm amber bang!)
    if st["door_age"] < 0.75:
        du = st["door_age"] / 0.75
        door_x = 0.08 + 0.90 * (1.0 - (1.0 - du) ** 2)
        door_env = math.exp(-st["door_age"] / 0.28)
        door_edge = np.clip(1.0 - np.abs(af_x - np.float32(door_x)) / np.float32(0.14), 0.0, 1.0)
        paint(rgb, c["bang"], door_edge * np.float32(0.92 * door_env * vis * narrow), st["front_all"])

    # Half-second sickly-green dark-ride jump scare (bone hand / bat / cobweb)
    if st["scare_age"] < 0.52:
        su = st["scare_age"] / 0.52
        scare_env = math.sin(math.pi * su)
        paint(rgb, c["scare"], st["scares"][st["scare_idx"]] * np.float32(1.05 * scare_env * vis), st["front_all"])

    # --- 2. THE DROP: EMPTY ONCOMING GHOST CAR RUSHES STRAIGHT THROUGH ON THE SAME RAIL! -------
    if collision > 0.03:
        # 4-beat oncoming rush cycle:
        # 0.00..0.62: oncoming empty car rushes from back (z=0) to front (z=1) along depth rails
        # 0.62..0.85: PASSES STRAIGHT THROUGH! Hollow spectral frame flashes around front perimeter
        # 0.85..1.00: cold spectral wake streaks back down the violet rail
        cyc = (st["phase"] % 4.0) / 4.0
        if cyc < 0.65:
            z_car = cyc / 0.65
            # Spectral headlights + empty frame rushing forward along the depth rails
            car_depth = np.clip(1.0 - np.abs(st["dr_z"] - np.float32(z_car)) / np.float32(0.28), 0.0, 1.0)
            paint(rgb, c["ghost"], car_depth * np.float32((0.75 + 0.45 * z_car) * collision * vis), st["depth_rails"])
            # Two oncoming spectral headlights looming wider on the front floor & lower posts
            hl_sep = 0.18 + 0.68 * z_car
            hl = np.clip(1.0 - np.abs(af_x - np.float32(hl_sep)) / np.float32(0.18), 0.0, 1.0) * (fy < 0.15).astype(np.float32)
            paint(rgb, c["ghost"], hl * np.float32((0.45 + 0.65 * z_car) * collision * vis), st["front_all"])
        else:
            # IT GOES STRAIGHT THROUGH! Hollow empty phantom shell sweeps outward across the front frame
            pass_u = (cyc - 0.65) / 0.35
            pass_env = math.sin(math.pi * pass_u)
            # Outer perimeter shell blazing pale cyan-white, hollow dark inside
            shell = np.clip((np.maximum(af_x, np.abs(fy)) - np.float32(0.76)) / np.float32(0.16), 0.0, 1.0)
            paint(rgb, c["ghost"], shell * np.float32(1.12 * pass_env * collision * vis), st["front_all"])
            # Violet rail sparks as the phantom car rips past
            paint(rgb, c["rail"], 0.65 * pass_env * collision * vis, st["front_posts"])

        # Dull violet track & amber door-jamb remnants keep the tunnel framed during the drop
        paint(rgb, c["rail"], (0.35 + 0.35 * bass) * collision * vis, st["front_floor"])
        paint(rgb, c["bang"], 0.45 * (0.4 + 0.6 * ear.thump) * collision * vis, st["front_corners"])

    # --- 3. 124 BPM ELECTRO-TECHNO KICK & BASS -------------------------------------------------
    go = drive * alive * (0.25 + 0.85 * collision) * narrow
    if st["kick_t"] < 0.72 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.24)
        paint(rgb, c["ghost"] if collision > 0.35 else c["rail"], 0.75 * go * k_env, st["front_posts"])
        paint(rgb, c["bang"] if collision > 0.35 else c["rail"], 0.55 * go * k_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Knife Party electro riff): rides on top via s.hero_light ----------------
    if h.level > 0.24 and (collision > 0.25 or h.on):
        h_pow = (h.level - 0.15) * s.hero_light * vis * (0.38 + 0.78 * collision)
        paint(rgb, c["scare"], st["scares"][st["scare_idx"]] * np.float32(0.88 * h_pow), st["front_all"])
        if collision > 0.35:
            paint(rgb, c["ghost"], 0.58 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
