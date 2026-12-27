"""Two ships passing at night: a red lamp comes along one long edge and a green one along the
opposite, each with a white light riding above, in no hurry, the only things in the dark. Level
with each other they blink a few words. The drop is the wash arriving after they've gone, rocking
the empty frame from side to side."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "By the Way",
    "artist": "Apex",
    "bpm": 172.0,
    "seconds": 381,
}
SWATCHES = {
    "port": "#ff2428",
    "starboard": "#1cf278",
    "mast": "#f2f8ff",
    "wash": "#1c8eb8",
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
    side_wash = np.flatnonzero((floor | (py < -0.25)) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    sw_x = np.ascontiguousarray(px[side_wash])

    return {
        "hero": Hero("lead", 462, 1044),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_wash": side_wash,
        "fx": fx,
        "fy": fy,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "fp_y": fp_y,
        "sw_x": sw_x,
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
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    wake = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - wake
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.24, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: TWO SHIPS PASSING AT NIGHT (RED & GREEN LAMPS + MASTHEADS) ---------
    if calm > 0.03:
        # Unhurried 32-beat crossing: Ship A (port red) left->right on floor, Ship B (starboard green) right->left on roof
        u = (st["phase"] % 32.0) / 32.0
        x_a = -0.94 + 1.88 * u
        x_b = 0.94 - 1.88 * u
        sc = vis * calm * narrow

        # Subtle nocturnal water reflection so the ships float in dark sea (~22-26% lit)
        paint(rgb, c["wash"], (0.34 + 0.18 * bass) * sc, st["front_floor"])
        paint(rgb, c["wash"], (0.24 + 0.14 * bass) * sc, st["side_wash"])
        paint(rgb, c["wash"], np.clip((np.float32(0.42) - st["fp_y"]) / np.float32(0.32), 0.0, 1.0) * np.float32(0.32 * sc), st["front_posts"])

        # Port red lamp on floor edge + white masthead riding slightly offset
        port_m = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(x_a)) / np.float32(0.42), 0.0, 1.0)
        mast_a = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(x_a - 0.18)) / np.float32(0.22), 0.0, 1.0)
        paint(rgb, c["port"], port_m * np.float32(1.18 * sc), st["front_floor"])
        paint(rgb, c["mast"], mast_a * np.float32(1.00 * sc), st["front_floor"])

        # Starboard green lamp on opposite (roof) edge + white masthead riding alongside
        star_m = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(x_b)) / np.float32(0.42), 0.0, 1.0)
        mast_b = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(x_b + 0.18)) / np.float32(0.22), 0.0, 1.0)
        paint(rgb, c["starboard"], star_m * np.float32(1.18 * sc), st["front_roof"])
        paint(rgb, c["mast"], mast_b * np.float32(1.00 * sc), st["front_roof"])

        # Level with each other: they blink a few Morse words in crisp white signal lamp!
        if abs(x_a - x_b) < 0.42:
            morse = 1.0 if (math.sin(st["phase"] * 2.4) > 0.15) else 0.15
            sig_f = np.clip(1.0 - np.abs(st["ff_x"]) / np.float32(0.34), 0.0, 1.0)
            sig_r = np.clip(1.0 - np.abs(st["fr_x"]) / np.float32(0.34), 0.0, 1.0)
            paint(rgb, c["mast"], sig_f * np.float32(1.10 * morse * sc), st["front_floor"])
            paint(rgb, c["mast"], sig_r * np.float32(1.10 * morse * sc), st["front_roof"])

    # --- 2. THE DROP: THE WASH ARRIVING AFTER THEY'VE GONE, ROCKING THE FRAME SIDE TO SIDE! ----
    if wake > 0.03:
        # Heavy ocean wash tilting & rocking the entire empty frame from side to side!
        rock_tilt = 0.72 * math.sin(st["phase"] * 0.785)
        heave = 0.14 * math.cos(st["phase"] * 1.57)
        water_y = np.float32(heave) + np.float32(rock_tilt) * st["fx"]

        in_wash = np.clip((water_y - st["fy"] + np.float32(0.10)) / np.float32(0.24), 0.0, 1.0)
        crest = np.clip(1.0 - np.abs(st["fy"] - water_y) / np.float32(0.20), 0.0, 1.0)
        swell = np.float32(0.55) + np.float32(0.45) * np.sin(st["fx"] * np.float32(3.8) - np.float32(st["phase"] * 1.6))

        w_pow = (0.76 + 0.34 * drive + 0.30 * bass) * wake * vis
        paint(rgb, c["wash"], in_wash * swell * np.float32(w_pow), st["front_all"])
        paint(rgb, c["mast"], crest * np.float32(1.05 * wake * vis), st["front_all"])

        # Side rails rock in sync with whichever side is dipping into the wash!
        side_dip = np.clip(np.float32(0.42) + np.float32(0.65 * rock_tilt) * st["sw_x"], 0.0, 1.0)
        paint(rgb, c["wash"], side_dip * np.float32((0.68 + 0.34 * bass) * wake * vis), st["side_wash"])

        # Distant fading echoes of the passed ships' red/green lamps on the outer corners
        if rock_tilt > 0.2:
            paint(rgb, c["port"], 0.35 * rock_tilt * wake * vis, st["front_corners"])
        elif rock_tilt < -0.2:
            paint(rgb, c["starboard"], 0.35 * (-rock_tilt) * wake * vis, st["front_corners"])

    # --- 3. 172 BPM APEX DRUMS & SUB -----------------------------------------------------------
    go = drive * alive * (0.18 + 0.90 * wake) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["wash"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["mast"], 0.94 * go * s_env, st["front_corners"])
        paint(rgb, c["mast"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Apex soaring synth & vocal): rides on top via s.hero_light --------------
    if h.level > 0.22 and (wake > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * wake)
        paint(rgb, c["mast"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["wash"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
