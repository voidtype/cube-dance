"""Two leopard slugs on a rope of slime: a clear glistening cord lowers from the roof with two spotted
fawn bodies winding round each other, slowly, shamelessly, turning as they sink. The drop unfurls
what they were hiding, a translucent electric-blue flower that opens between them, twists and lights
the underside of everything."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Dirty Love",
    "artist": "Wilkinson, Talay Riley",
    "bpm": 174.0,
    "seconds": 223,
}
SWATCHES = {
    "cord": "#dcecf8",
    "fawn": "#d89c60",
    "blue": "#14a4ff",
    "ice": "#b0f2ff",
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
    # Undersides of side floor & roof lit up by the translucent electric-blue flower on the drop!
    side_under = np.flatnonzero((floor | roof) & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_x = np.ascontiguousarray(px[front_posts])
    fp_spots = (at.grain[front_posts] > 0.34).astype(np.float32)
    fr_x = np.ascontiguousarray(px[front_roof])
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 355, 936),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_under": side_under,
        "fp_y": fp_y,
        "fp_x": fp_x,
        "fp_spots": fp_spots,
        "fr_x": fr_x,
        "ff_x": ff_x,
        "phase": 0.0,
        "bloom_t": 9.0,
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
        st["bloom_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    bloom = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - bloom
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["bloom_t"] = 0.0
    st["bloom_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    fp_y = st["fp_y"]

    # --- 1. QUIET / VERSES: GLISTENING CORD & TWO SPOTTED FAWN BODIES WINDING AS THEY SINK -----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Slowly sinking from roof (0.82) down toward lower-mid (0.24) over 32 beats
        u32 = (st["phase"] % 32.0) / 32.0
        sink_y = 0.80 - 0.56 * u32
        if pre_drop:
            sink_y = 0.22 + 0.16 * narrow

        # Clear glistening cord lowering straight down from the roof above the slugs
        cord_m = (fp_y > np.float32(sink_y + 0.12)).astype(np.float32)
        glisten = np.float32(0.55) + np.float32(0.45) * np.sin(fp_y * np.float32(18.0) - np.float32(st["phase"] * 1.4))
        paint(rgb, c["cord"], cord_m * glisten * np.float32(0.58 * sc), st["front_posts"])
        paint(rgb, c["cord"], (0.36 + 0.16 * h.level) * sc, st["front_roof"])

        # Two spotted fawn bodies winding slowly round each other at sink_y!
        in_body = np.clip(1.0 - np.abs(fp_y - np.float32(sink_y)) / np.float32(0.32), 0.0, 1.0)
        helix = np.float32(0.55) + np.float32(0.45) * np.sin(fp_y * np.float32(14.0) + st["fp_x"] * np.float32(2.2) - np.float32(st["phase"] * 0.95))
        paint(rgb, c["fawn"], in_body * helix * st["fp_spots"] * np.float32(1.22 * sc), st["front_posts"])
        # Soft fawn reflection on the floor below
        paint(rgb, c["fawn"], (0.22 + 0.14 * bass) * sc, st["front_floor"])

    # --- 2. THE DROP: TRANSLUCENT ELECTRIC-BLUE FLOWER UNFURLED, TWISTING & LIGHTING EVERYTHING -
    if bloom > 0.03:
        # Flower opens smoothly from the lower-mid posts & twists continuously!
        open_h = min(1.0, 0.35 + st["bloom_t"] * 0.65)
        twist_p = np.float32(0.48) + np.float32(0.52) * np.sin(fp_y * np.float32(10.5) + st["fp_x"] * np.float32(2.4) - np.float32(st["phase"] * 2.4))
        petal_p = (fp_y <= np.float32(open_h)).astype(np.float32) * twist_p

        b_pow = (0.90 + 0.34 * drive + 0.30 * bass) * bloom * vis
        # Electric-blue flower & pale translucent cyan-white petal edges!
        paint(rgb, c["blue"], petal_p * np.float32(1.18 * b_pow), st["front_posts"])
        paint(rgb, c["ice"], (petal_p ** 2) * np.float32(0.75 * b_pow), st["front_posts"])

        # Lights the UNDERSIDE OF EVERYTHING (front floor, front roof, and side floor/roof undersides!)
        roof_twist = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(5.2) + np.float32(st["phase"] * 2.1))
        floor_twist = np.float32(0.55) + np.float32(0.45) * np.sin(st["ff_x"] * np.float32(5.2) - np.float32(st["phase"] * 2.1))
        paint(rgb, c["blue"], roof_twist * np.float32((0.82 + 0.32 * h.level) * bloom * vis), st["front_roof"])
        paint(rgb, c["blue"], floor_twist * np.float32((0.86 + 0.35 * bass) * bloom * vis), st["front_floor"])
        paint(rgb, c["blue"], (0.48 + 0.30 * bass) * bloom * vis, st["side_under"])

        # Spotted fawn bodies still gleaming near the top of the posts above the twisting blue bloom
        upper_fawn = np.clip((fp_y - np.float32(0.65)) / np.float32(0.28), 0.0, 1.0) * st["fp_spots"]
        paint(rgb, c["fawn"], upper_fawn * np.float32(0.85 * bloom * vis), st["front_posts"])

    # --- 3. 174 BPM WILKINSON DRUMS & SUB ------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * bloom) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["blue"] if bloom > 0.35 else c["fawn"], 0.82 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["ice"] if bloom > 0.35 else c["cord"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["ice"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Talay Riley vocal & synth): rides on top via s.hero_light ---------------
    if h.level > 0.22 and (bloom > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * bloom)
        paint(rgb, c["ice"], 0.70 * h_pow, st["front_roof"])
        paint(rgb, c["blue"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
