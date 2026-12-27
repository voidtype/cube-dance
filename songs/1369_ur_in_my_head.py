"""An earworm: a thin sour-yellow thread pokes in at one top corner, listens, then winds inwards in a
tightening coil round a dim grey ball that is trying to sleep. Every phrase it hums the same loop.
The drop has it inside; the ball lights yellow from within, bulges in time and sprouts the thread's
other end."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Ur in my head",
    "artist": "Icicle, Switch",
    "bpm": 172.0,
    "seconds": 362,
}
SWATCHES = {
    "sleep": "#6e7a8c",
    "worm": "#d8f818",
    "glow": "#ffe240",
    "sprout": "#f2ff88",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.30))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Opposite top-right depth rail where the thread's other end sprouts out on the drop!
    sprout_rail = np.flatnonzero(roof & (px > 0.72) & (pz <= 0.62) & (pz > -0.45))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Perimeter angle [0, 1) starting from top-left corner (-1, +1) going clockwise
    f_ang = np.ascontiguousarray(((np.arctan2(fx, fy) / (2.0 * math.pi)) + 0.125) % 1.0).astype(np.float32)
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])
    sr_z = np.ascontiguousarray(((0.62 - pz[sprout_rail]) / 1.07).astype(np.float32))

    # Sleeping grey ball resting in the lower-middle of the front frame
    ball_f = np.clip(1.0 - np.abs(fp_y - np.float32(0.32)) / np.float32(0.36), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 333, 656),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "side_posts": side_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "sprout_rail": sprout_rail,
        "f_ang": f_ang,
        "fp_y": fp_y,
        "fr_x": fr_x,
        "sr_z": sr_z,
        "ball_f": ball_f,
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

    inside = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - inside
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: DIM GREY SLEEPING BALL + SOUR-YELLOW EARWORM WINDING INWARDS -------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Dim grey ball gently breathing, trying to sleep
        breath = 0.72 + 0.28 * math.sin(st["phase"] * 0.45)
        paint(rgb, c["sleep"], st["ball_f"] * np.float32(0.56 * breath * sc), st["front_posts"])
        paint(rgb, c["sleep"], (0.34 + 0.14 * breath) * sc, st["front_floor"])

        # Thin sour-yellow earworm pokes in at top-left corner (ang=0), pauses to listen, then winds round!
        cyc8 = (st["phase"] % 8.0) / 8.0
        if cyc8 < 0.22:
            # Pokes in at top-left corner and listens
            head_u = 0.06 * (cyc8 / 0.22)
        else:
            # Winds steadily round the frame in the exact same humming loop every 8 beats!
            head_u = 0.06 + 0.88 * ((cyc8 - 0.22) / 0.78)
        behind = (np.float32(head_u) - st["f_ang"]) % np.float32(1.0)
        # Tightening coil length
        worm_len = np.float32(0.24 + 0.12 * (1.0 - narrow))
        thread = np.clip(1.0 - behind / worm_len, 0.0, 1.0) * (behind < worm_len).astype(np.float32)
        paint(rgb, c["worm"], thread * np.float32((1.05 + 0.25 * h.level) * sc), st["front_all"])

    # --- 2. THE DROP: EARWORM INSIDE — BALL LIGHTS YELLOW, BULGES IN TIME, SPROUTS OTHER END! --
    if inside > 0.03:
        # Bulges smoothly in time with the 172 BPM kick & sub-bass!
        k_bulge = math.exp(-st["kick_t"] / 0.34) if st["kick_t"] < 1.2 else 0.0
        bulge_r = 0.34 + 0.26 * k_bulge + 0.20 * bass
        bulge_m = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(0.42)) / np.float32(bulge_r), 0.0, 1.0)
        g_pow = (0.88 + 0.35 * drive + 0.32 * bass) * inside * vis

        # Ball lights blazing yellow from within!
        paint(rgb, c["glow"], bulge_m * np.float32(1.15 * g_pow), st["front_posts"])
        paint(rgb, c["worm"], bulge_m * np.float32(0.45 * g_pow), st["front_posts"])
        paint(rgb, c["glow"], (0.58 + 0.42 * bass) * inside * vis, st["front_floor"])
        paint(rgb, c["glow"], (0.35 + 0.32 * k_bulge) * inside * vis, st["side_posts"])

        # Sprouts the thread's other end out the top-right roof & depth rail, wriggling in time!
        sp_len = 0.45 + 0.55 * abs(math.sin(st["phase"] * 0.78))
        roof_sprout = np.clip((st["fr_x"] + np.float32(1.0 - 1.6 * sp_len)) / np.float32(0.45), 0.0, 1.0)
        paint(rgb, c["sprout"], roof_sprout * np.float32(1.08 * inside * vis), st["front_roof"])
        rail_sprout = np.clip((np.float32(sp_len) - st["sr_z"]) / np.float32(0.22), 0.0, 1.0)
        paint(rgb, c["worm"], rail_sprout * np.float32(0.95 * inside * vis), st["sprout_rail"])

    # --- 3. 172 BPM ICICLE MINIMAL TECH-DNB DRUMS ----------------------------------------------
    go = drive * alive * (0.18 + 0.90 * inside) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["glow"] if inside > 0.35 else c["sleep"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["sprout"] if inside > 0.35 else c["worm"], 0.95 * go * s_env, st["front_corners"])

    rgb *= s.light

    # --- 4. HERO LEAD ("Ur in my head" vocal loop): rides on top via s.hero_light --------------
    if h.level > 0.22 and (inside > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * inside)
        paint(rgb, c["sprout"], 0.70 * h_pow, st["front_roof"])
        paint(rgb, c["worm"], 0.55 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
