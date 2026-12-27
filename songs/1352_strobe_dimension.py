"""Rain under a strobe light: ice-white drops fall in a neat column from the roof, and as the flash
rate creeps into step they slow, hang, and stand still in mid-air like beads. The long climb keeps
them hanging; the drop shifts the flash and they all fall upwards, back into a violet roof."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Strobe - Dimension Remix",
    "artist": "deadmau5, Dimension",
    "bpm": 174.0,
    "seconds": 308,
}
SWATCHES = {
    "ice": "#ecf8ff",
    "mist": "#5c94d4",
    "violet": "#a036ff",
    "lilac": "#e4bdff",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    side_roof = np.flatnonzero(roof & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))
    front_floor = np.flatnonzero(front & floor)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    sp_y = np.ascontiguousarray(((py[side_posts] + 1.0) * 0.5).astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])

    return {
        "hero": Hero("lead", 366, 829),
        "score": Score(),
        "front_posts": front_posts,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "side_roof": side_roof,
        "front_floor": front_floor,
        "fp_y": fp_y,
        "sp_y": sp_y,
        "fr_x": fr_x,
        "drop_pos": 0.0,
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
        st["drop_pos"] = st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]

    reverse = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - reverse
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    # Stroboscopic apparent raindrop velocity:
    # - Early quiet verse: falls steadily downward (-0.42)
    # - Long climb (togo < 36): slows cleanly to 0.0 so ice beads HANG STILL in mid-air!
    # - The drop (reverse > 0.3): phase shifts -> all drops FALL UPWARDS (+0.78) into the violet roof!
    if reverse > 0.25:
        vel = 0.78 * reverse
    elif s.togo < 36.0 and s.since > 8.0:
        hang = float(np.clip(1.0 - s.togo / 36.0, 0.0, 1.0))
        vel = -0.42 * (1.0 - hang) ** 1.8
    else:
        vel = -0.42

    st["drop_pos"] = (st["drop_pos"] + dt * vel) % 1.0
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fp_y = st["fp_y"]
    sp_y = st["sp_y"]

    # Neat vertical column of 5 ice-white raindrop beads on the posts!
    # Slight hanging quiver when velocity is near zero during the long Strobe climb
    quiver = 0.008 * math.sin(st["phase"] * 3.14) if abs(vel) < 0.08 else 0.0
    n_beads = 5.0
    u_f = ((fp_y - np.float32(st["drop_pos"] + quiver)) * np.float32(n_beads)) % np.float32(1.0)
    # Sharp ice-white bead core + directional motion tail (downward tail when falling UP!)
    bead_f = np.clip(1.0 - np.abs(u_f - np.float32(0.5)) / np.float32(0.16), 0.0, 1.0)
    if reverse > 0.25:
        tail_f = np.clip((np.float32(0.5) - u_f) / np.float32(0.38), 0.0, 1.0) * (u_f < np.float32(0.5)).astype(np.float32)
    else:
        tail_f = np.clip((u_f - np.float32(0.5)) / np.float32(0.32), 0.0, 1.0) * (u_f > np.float32(0.5)).astype(np.float32)

    sc = vis * narrow
    # Paint the ice-white beads & cool mist tails on front posts
    paint(rgb, c["mist"], tail_f * np.float32((0.42 + 0.36 * reverse + 0.22 * drive) * sc), st["front_posts"])
    paint(rgb, c["ice"], bead_f * np.float32((0.98 + 0.28 * reverse) * sc), st["front_posts"])

    # Gentle rain-puddle sheen on floor & cool silver roof mist during quiet / climb
    if calm > 0.03:
        paint(rgb, c["mist"], (0.28 + 0.18 * bass) * vis * calm * narrow, st["front_floor"])
        paint(rgb, c["mist"], (0.24 + 0.18 * h.level) * vis * calm * narrow, st["front_roof"])

    # --- THE DROP: UPWARD-FALLING RAIN RETURNING INTO A LUMINOUS VIOLET ROOF! ------------------
    if reverse > 0.03:
        # 3D upward rain beads on side posts too
        u_s = ((sp_y - np.float32(st["drop_pos"])) * np.float32(n_beads)) % np.float32(1.0)
        bead_s = np.clip(1.0 - np.abs(u_s - np.float32(0.5)) / np.float32(0.18), 0.0, 1.0)
        paint(rgb, c["ice"], bead_s * np.float32(0.58 * reverse * vis), st["side_posts"])

        # Luminous violet roof absorbing the rising ice beads!
        roof_wave = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(5.0) + np.float32(st["phase"] * 1.8))
        r_pow = (0.85 + 0.35 * drive + 0.28 * bass) * reverse * vis
        paint(rgb, c["violet"], roof_wave * np.float32(r_pow), st["front_roof"])
        paint(rgb, c["violet"], (0.48 + 0.30 * bass) * reverse * vis, st["side_roof"])
        # Lilac absorption ripple at the roof whenever beads arrive at the top
        absorb = 0.45 + 0.55 * abs(math.sin(st["drop_pos"] * n_beads * math.pi))
        paint(rgb, c["lilac"], absorb * 0.65 * reverse * vis, st["front_corners"])
        # Violet-tinted mist rising from the floor
        paint(rgb, c["violet"], (0.36 + 0.32 * bass) * reverse * vis, st["front_floor"])

    # --- 174 BPM DIMENSION DRUMS & SUB ---------------------------------------------------------
    go = drive * alive * (0.18 + 0.90 * reverse) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["violet"] if reverse > 0.35 else c["mist"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["ice"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["lilac"] if reverse > 0.35 else c["ice"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- HERO LEAD (Strobe iconic arp/melody): rides on top via s.hero_light -------------------
    if h.level > 0.22 and (reverse > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * reverse)
        paint(rgb, c["lilac"] if reverse > 0.35 else c["ice"], 0.70 * h_pow, st["front_roof"])
        paint(rgb, c["ice"], bead_f * np.float32(0.75 * h_pow), st["front_posts"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
