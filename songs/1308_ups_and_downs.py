"""A narrowboat on a flight of locks: a plum hull with one brass lamp waits between two heavy gates
while dull green water lifts it a storey, then the next chamber sinks it again. At the drop all the
gates swing open together and the boat rides one long tumbling step from roof to floor."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Ups & Downs",
    "artist": "June Miller/Anouk Visée/T/Sugah",
    "bpm": 172.0,
    "seconds": 260,
}
SWATCHES = {
    "water": "#268a54",
    "hull": "#8c1e66",
    "lamp": "#ffc842",
    "foam": "#d6fff0",
    "gate": "#804e24",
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
    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_gates = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.25))

    fy = np.ascontiguousarray(py[front_all])
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    fp_grain = np.ascontiguousarray(at.grain[front_posts].astype(np.float32))

    return {
        "hero": Hero("lead", 344, 1055),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_gates": side_gates,
        "fy": fy,
        "fp_y": fp_y,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "fp_grain": fp_grain,
        "phase": 0.0,
        "gate_t": 9.0,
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
        st["gate_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    cascade = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - cascade
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["gate_t"] = 0.0
    st["gate_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / LOCK CHAMBERS: LIFT A STOREY, THEN SINK AGAIN ------------------------------
    if calm > 0.03:
        # 32-beat triangle wave: rises 16 beats (0.12 -> 0.86), sinks 16 beats (0.86 -> 0.12)
        cyc32 = (st["phase"] % 32.0) / 32.0
        water_lvl = (0.14 + 0.72 * (cyc32 * 2.0)) if cyc32 < 0.5 else (0.14 + 0.72 * (2.0 - cyc32 * 2.0))
        if pre_drop:
            # Lock fills all the way up to the brim right before the drop!
            water_lvl = water_lvl + (0.92 - water_lvl) * (1.0 - narrow)

        # Dull green canal water filling the lock chamber up to water_lvl
        in_water = np.clip((np.float32(water_lvl) - st["fp_y"]) / np.float32(0.08), 0.0, 1.0)
        ripple = np.float32(0.75) + np.float32(0.25) * np.sin(st["fp_y"] * np.float32(14.0) - np.float32(st["phase"] * 1.4))
        paint(rgb, c["water"], in_water * ripple * np.float32((0.52 + 0.24 * bass) * vis * calm * narrow), st["front_posts"])
        paint(rgb, c["water"], (0.36 + 0.22 * bass) * vis * calm * narrow, st["front_floor"])

        # Heavy timber lock gates standing above the water on the posts
        above_water = np.clip((st["fp_y"] - np.float32(water_lvl + 0.05)) / np.float32(0.08), 0.0, 1.0)
        paint(rgb, c["gate"], above_water * np.float32(0.32 * vis * calm * narrow), st["front_posts"])

        # Plum narrowboat hull floating right at water_lvl!
        hull_band = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(water_lvl)) / np.float32(0.14), 0.0, 1.0)
        paint(rgb, c["hull"], hull_band * np.float32((0.95 + 0.20 * drive) * vis * calm * narrow), st["front_posts"])

        # One bright warm brass lamp on the bow (alternating left/right chamber direction)
        bow_post = st["right_post"] if cyc32 < 0.5 else st["left_post"]
        bow_y = st["rp_y"] if cyc32 < 0.5 else st["lp_y"]
        lamp_dot = np.clip(1.0 - np.abs(bow_y - np.float32(water_lvl + 0.04)) / np.float32(0.09), 0.0, 1.0)
        paint(rgb, c["lamp"], lamp_dot * np.float32(1.18 * vis * calm * narrow), bow_post)

    # --- 2. THE DROP: ALL GATES SWING OPEN — ONE LONG TUMBLING STEP FROM ROOF TO FLOOR! --------
    if cascade > 0.03:
        # Gates swung open onto the side posts
        gate_swing = 0.45 + 0.55 * math.exp(-st["gate_t"] / 2.0)
        paint(rgb, c["gate"], 0.48 * gate_swing * cascade * vis, st["side_gates"])

        # Tumbling canal water + whitewater weir foam pouring continuously from roof to floor!
        pour = (st["phase"] * 0.72) % 1.0
        weir = np.clip(np.sin((st["fp_y"] + np.float32(pour)) * np.float32(15.7)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        c_pow = (0.72 + 0.36 * drive + 0.28 * bass) * cascade * vis
        paint(rgb, c["water"], weir * np.float32(0.85 * c_pow), st["front_posts"])
        paint(rgb, c["foam"], weir * (st["fp_grain"] > 0.42).astype(np.float32) * np.float32(0.95 * c_pow), st["front_posts"])
        paint(rgb, c["water"], (0.55 + 0.35 * bass) * cascade * vis, st["front_roof"])
        paint(rgb, c["foam"], (0.48 + 0.38 * ear.thump) * cascade * vis, st["front_floor"])

        # Plum narrowboat + blazing brass bow-lamp surfing down stepped waterfall leaps from roof to floor!
        step_u = (st["phase"] % 4.0) / 4.0
        # Stepped descent (3 cascading lock steps down the posts)
        step_y = 0.94 - 0.88 * (0.75 * step_u + 0.25 * math.floor(step_u * 3.0) / 3.0)
        boat_band = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(step_y)) / np.float32(0.18), 0.0, 1.0)
        paint(rgb, c["hull"], boat_band * np.float32(1.12 * cascade * vis), st["front_posts"])

        # Bright brass lamp riding at the front of the tumbling narrowboat
        lamp_b = np.clip(1.0 - np.abs(st["rp_y"] - np.float32(step_y - 0.04)) / np.float32(0.11), 0.0, 1.0)
        paint(rgb, c["lamp"], lamp_b * np.float32(1.25 * cascade * vis), st["right_post"])

    # --- 3. 172 BPM DRUMS & SUB ----------------------------------------------------------------
    go = drive * alive * (0.22 + 0.88 * cascade) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["water"] if cascade > 0.35 else c["hull"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["foam"] if cascade > 0.35 else c["lamp"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["lamp"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Anouk Visée vocal & synth): rides on top via s.hero_light ---------------
    if h.level > 0.22 and (cascade > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.78 * cascade)
        paint(rgb, c["lamp"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["foam"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
