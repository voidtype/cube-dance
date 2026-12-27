"""A heart on the scanner, seen from inside: a fan of grainy pewter light opens from one top corner,
and in the middle of it two thin pale flaps clap shut and swing open, clap and swing, on every kick.
Small puffs of brick red and slate blue squirt through each time they part. The voice makes the fan
sweep wider. The drop pulls the scanner so close that the two flaps are the full height of the
frame, two white walls slamming together across the whole cube, with the red jet shot clean out of
the far side between slams."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Heartbeat Loud - Extended Version",
    "artist": "Andy C, Fiora",
    "bpm": 174.0,
    "seconds": 225,
}
SWATCHES = {
    "pewter": "#8294a8",
    "valve": "#f2f8ff",
    "red": "#e8241e",
    "blue": "#287cd0",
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
    # Far side rails where the red arterial jet shoots clean out between slams on the drop!
    far_jet = np.flatnonzero((floor | roof) & (np.abs(px) > 0.78) & (pz <= 0.62))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    af_x = np.ascontiguousarray(np.abs(fx))
    f_grain = np.ascontiguousarray((0.55 + 0.45 * at.grain[front_all]).astype(np.float32))
    # Polar angle & distance from the top-left ultrasound scanner probe (-0.95, +0.95)
    dx_p = fx + np.float32(0.95)
    dy_p = np.float32(0.95) - fy
    probe_r = np.ascontiguousarray(np.sqrt(dx_p * dx_p + dy_p * dy_p).astype(np.float32))
    # Normalized angle across the quadrant [0..1]
    probe_a = np.ascontiguousarray((np.arctan2(dy_p, dx_p) / (0.5 * math.pi)).astype(np.float32))
    fj_z = np.ascontiguousarray(((0.62 - pz[far_jet]) / 1.62).astype(np.float32))

    return {
        "hero": Hero("lead", 344, 867),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "far_jet": far_jet,
        "fx": fx,
        "fy": fy,
        "af_x": af_x,
        "f_grain": f_grain,
        "probe_r": probe_r,
        "probe_a": probe_a,
        "fj_z": fj_z,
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

    closeup = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - closeup
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: ULTRASOUND PEWTER FAN, CLAPPING FLAPS, RED & BLUE DOPPLER PUFFS ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Grainy pewter ultrasound sector fan opening from top-left corner; Fiora's voice makes it sweep wider!
        fan_half = 0.24 + 0.26 * h.level + 0.12 * drive
        in_fan = np.clip(1.0 - np.abs(st["probe_a"] - np.float32(0.50)) / np.float32(fan_half), 0.0, 1.0)
        scan_beam = in_fan * np.clip(1.0 - st["probe_r"] / np.float32(2.6), 0.20, 1.0) * st["f_grain"]
        paint(rgb, c["pewter"], scan_beam * np.float32((0.68 + 0.22 * drive) * sc), st["front_all"])

        # Two thin pale flaps clap shut on kick, then swing open!
        clap = math.exp(-st["kick_t"] / 0.28) if st["kick_t"] < 1.2 else 0.0
        flap_sep = 0.12 + 0.56 * (1.0 - clap)
        flaps = np.clip(1.0 - np.abs(st["af_x"] - np.float32(flap_sep)) / np.float32(0.14), 0.0, 1.0) * (st["fy"] < 0.25).astype(np.float32)
        paint(rgb, c["valve"], flaps * np.float32(1.12 * sc), st["front_all"])

        # Small Doppler puffs of brick red & slate blue squirting through as the flaps part!
        puff_open = 1.0 - clap
        in_gap = np.clip(1.0 - st["af_x"] / np.float32(0.42), 0.0, 1.0) * (st["fy"] < -0.35).astype(np.float32)
        if int(st["phase"] // 2.0) % 2 == 0:
            paint(rgb, c["red"], in_gap * np.float32(1.05 * puff_open * sc), st["front_all"])
        else:
            paint(rgb, c["blue"], in_gap * np.float32(1.05 * puff_open * sc), st["front_all"])

    # --- 2. THE DROP: TWO FULL-HEIGHT WHITE VALVE WALLS SLAMMING + RED JET OUT THE FAR SIDE! ---
    if closeup > 0.03:
        # 2-beat lub-dub heartbeat slam cycle: walls slam shut at u=0.0, swing wide open at u=0.55!
        u2 = (st["phase"] % 2.0) / 2.0
        wall_x = 0.10 + 0.84 * math.sin(math.pi * u2)
        slam = math.exp(-min(u2, 1.0 - u2) / 0.16)
        open_jet = math.sin(math.pi * u2)

        # Full-height white valve walls slamming together across the front frame!
        walls = np.clip(1.0 - np.abs(st["af_x"] - np.float32(wall_x)) / np.float32(0.24), 0.0, 1.0)
        paint(rgb, c["valve"], walls * np.float32((1.12 + 0.35 * slam) * closeup * vis), st["front_all"])
        # Full-height posts blaze white when swung open
        paint(rgb, c["valve"], (0.45 + 0.55 * open_jet) * closeup * vis, st["front_posts"])

        # Brick-red arterial jet shoots cleanly between the slamming walls and OUT THE FAR SIDE!
        in_center = np.clip(1.0 - st["af_x"] / np.float32(max(0.18, wall_x)), 0.0, 1.0)
        paint(rgb, c["red"], in_center * np.float32((0.95 + 0.40 * bass) * open_jet * closeup * vis), st["front_all"])
        # Jet shooting straight back along the far-side depth rails!
        jet_wave = np.clip(1.0 - np.abs(st["fj_z"] - np.float32(u2)) / np.float32(0.48), 0.0, 1.0)
        paint(rgb, c["red"], jet_wave * np.float32((0.88 + 0.35 * bass) * closeup * vis), st["far_jet"])

        # Subtle grainy pewter ultrasound halo on the corners
        paint(rgb, c["pewter"], 0.36 * closeup * vis, st["front_corners"])

    # --- 3. 174 BPM ANDY C DRUMS & SUB ---------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * closeup) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["red"], 0.84 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["valve"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["valve"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Fiora's soaring vocal): rides on top via s.hero_light -------------------
    if h.level > 0.22 and (closeup > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * closeup)
        paint(rgb, c["valve"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["red"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
