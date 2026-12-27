"""A longship's crew salutes before the charge: thirty tar-black oars with raw yellow blades are
tossed upright in two ranks, a thicket of tall straight lines, and their butts are stamped on the
deck, once a bar, then twice, then on every snare, shaking salt-white spray off the rails. The
drop drops them: both ranks fall outward at once like opened fans, bite a cold jade sea, and the
whole hull is wrenched forward a post-length per stroke."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Warcry - Original Mix",
    "artist": "Brookes Brothers",
    "bpm": 174.0,
    "seconds": 309,
}
SWATCHES = {
    "blade": "#ffd218",
    "spray": "#f0faff",
    "jade": "#14c290",
    "hull": "#8c5224",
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
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Side deck & sea rails running front-to-back so the longship visibly surges forward per stroke!
    side_rails = np.flatnonzero((floor | (py < -0.25)) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.55))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fr_grain = (at.grain[front_roof] > 0.45).astype(np.float32)
    sr_z = np.ascontiguousarray(((0.62 - pz[side_rails]) / 1.17).astype(np.float32))

    return {
        "hero": Hero("lead", 312, 782),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_rails": side_rails,
        "fp_y": fp_y,
        "fr_grain": fr_grain,
        "sr_z": sr_z,
        "phase": 0.0,
        "drop_t": 9.0,
        "stamp_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "lead": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["lead"] = 0.0
        st["drop_t"] = st["stamp_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    target_vis = max(alive, 0.22)
    st["vis_s"] += (target_vis - st["vis_s"]) * (1.0 - math.exp(-dt / 0.14))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.06 if ear.rumble > st["bass"] else 0.18)))
    st["lead"] += (h.level - st["lead"]) * (1.0 - math.exp(-dt / 0.15))
    bass = st["bass"]
    lead = st["lead"]

    charge = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - charge
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["drop_t"] = 0.0
    st["drop_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # Deck stamp cadence: once a bar (never >3/s flashing)
    if ear.beat and (int(st["phase"]) % 4 == 0):
        st["stamp_t"] = 0.0
    else:
        st["stamp_t"] += beats

    fp_y = st["fp_y"]

    # --- 1. QUIET / SALUTE: TWO RANKS OF UPRIGHT YELLOW OAR BLADES STAMPED ON THE DECK ---------
    if calm > 0.03:
        sc = vis * calm * narrow
        st_env = math.exp(-st["stamp_t"] / 0.35) if st["stamp_t"] < 1.5 else 0.0
        # Weathered oak longship deck along the floor
        paint(rgb, c["hull"], (0.36 + 0.22 * st_env + 0.16 * bass) * sc, st["front_floor"])

        # Two upright ranks of tar-black oars (dark lower shafts, raw yellow blades held high!)
        # Slight upward jolt on each deck stamp!
        jolt = 0.06 * st_env
        blades = (fp_y > np.float32(0.46 - jolt)).astype(np.float32) * (
            np.float32(0.65) + np.float32(0.35) * np.sin(fp_y * np.float32(28.0))
        )
        paint(rgb, c["blade"], blades * np.float32((0.95 + 0.25 * st_env) * sc), st["front_posts"])
        paint(rgb, c["hull"], (fp_y <= np.float32(0.42)).astype(np.float32) * np.float32(0.24 * sc), st["front_posts"])

        # Salt-white spray shaken off the top & bottom rails on every butt-stamp!
        if st_env > 0.05:
            paint(rgb, c["spray"], st["fr_grain"] * np.float32(0.95 * st_env * sc), st["front_roof"])
            paint(rgb, c["spray"], 0.55 * st_env * sc, st["front_floor"])

    # --- 2. THE DROP: BOTH RANKS FALL OUTWARD LIKE FANS, BITE COLD JADE SEA, WRENCH FORWARD! ---
    if charge > 0.03:
        # Smooth 4-beat Viking rowing stroke (cosine curve so no >3/s flashing!)
        u4 = (st["drop_t"] % 4.0) / 4.0
        bite = 0.5 - 0.5 * math.cos(2.0 * math.pi * u4)
        surge = u4

        # Cold jade sea churning across the floor & rushing backward along the side rails!
        paint(rgb, c["jade"], (0.68 + 0.36 * bass + 0.22 * bite) * charge * vis, st["front_floor"])
        wake_rush = np.clip(1.0 - np.abs(st["sr_z"] - np.float32(surge)) / np.float32(0.48), 0.0, 1.0)
        paint(rgb, c["jade"], (np.float32(0.38) + np.float32(0.78) * wake_rush) * np.float32(charge * vis), st["side_rails"])
        paint(rgb, c["spray"], wake_rush * np.float32(0.65 * charge * vis), st["side_rails"])

        # Opened fans of raw-yellow oar blades sweeping down the posts into the jade water!
        fan_y = 0.86 - 0.66 * bite
        oar_fan = np.clip(1.0 - np.abs(fp_y - np.float32(fan_y)) / np.float32(0.36), 0.0, 1.0)
        paint(rgb, c["blade"], oar_fan * np.float32((1.15 + 0.22 * drive) * charge * vis), st["front_posts"])
        # Cold jade spray splashing up the lower posts on every oar bite!
        jade_splash = np.clip((np.float32(0.45 * bite + 0.26) - fp_y) / np.float32(0.32), 0.0, 1.0)
        paint(rgb, c["jade"], jade_splash * np.float32(0.88 * charge * vis), st["front_posts"])
        paint(rgb, c["spray"], (0.52 + 0.28 * bite) * charge * vis, st["front_roof"])

    # --- 3. 174 BPM BROOKES BROTHERS DRUMS & SUB (smooth surge so never >3/s flashing) ---------
    go = drive * alive * (0.16 + 0.55 * charge) * narrow
    if st["kick_t"] < 1.25 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.58)
        paint(rgb, c["jade"] if charge > 0.35 else c["hull"], 0.38 * go * k_env, st["front_floor"])
    if st["snare_t"] < 1.05 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.48)
        paint(rgb, c["spray"], 0.40 * go * s_env, st["front_corners"])
        paint(rgb, c["blade"], 0.28 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Brookes Brothers soaring Warcry horn/synth): rides on top ---------------
    if lead > 0.22 and (charge > 0.25 or h.on):
        h_pow = (lead - 0.14) * s.hero_light * vis * (0.36 + 0.65 * charge)
        paint(rgb, c["blade"], 0.58 * h_pow, st["front_roof"])
        paint(rgb, c["spray"], 0.44 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
