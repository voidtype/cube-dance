"""The shrimp and the goby who share a hole: a nearly blind apricot shrimp bulldozes sand out of one
floor corner, one long feeler always resting on the tail of a spotted lemon fish keeping lookout
at the door. A flick of the tail and both are gone, a beat of empty dusk-blue floor, then two noses.
On the drop the pair go out together, right round the bottom ring, feeler never once leaving tail."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Way We Are - 174 Mix",
    "artist": "Kove, Melissa Steel",
    "bpm": 174.0,
    "seconds": 231,
}
SWATCHES = {
    "dusk": "#1c62a8",
    "shrimp": "#ff8240",
    "goby": "#ffea2c",
    "feeler": "#f4fbff",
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
    # Entire bottom ring of the cube where shrimp + goby cruise together on the drop!
    bottom_ring = np.flatnonzero(floor)

    ff_x = np.ascontiguousarray(px[front_floor])
    ff_spots = (at.grain[front_floor] > 0.34).astype(np.float32)
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])

    br_ang = np.ascontiguousarray(at.around[bottom_ring].astype(np.float32))
    br_front = np.where(pz[bottom_ring] > 0.55, 1.25, 0.72).astype(np.float32)
    br_spots = (at.grain[bottom_ring] > 0.34).astype(np.float32)

    return {
        "hero": Hero("lead", 322, 872),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "bottom_ring": bottom_ring,
        "ff_x": ff_x,
        "ff_spots": ff_spots,
        "fp_y": fp_y,
        "fr_x": fr_x,
        "br_ang": br_ang,
        "br_front": br_front,
        "br_spots": br_spots,
        "phase": 0.0,
        "orbit": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["orbit"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["orbit"] = (st["orbit"] + beats * (0.095 + 0.03 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    together = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - together
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]

    # Dusk-blue seabed always grounds the bottom floor!
    paint(rgb, c["dusk"], (0.36 + 0.22 * bass) * vis * narrow, st["front_floor"])

    # --- 1. QUIET / VERSES: SHRIMP BULLDOZING, GOBY LOOKOUT, TAIL FLICK -> EMPTY -> TWO NOSES --
    if calm > 0.03:
        sc = vis * calm * narrow
        # Soft dusk-blue reef caustics on lower posts & roof so lit share stays ~22-26%
        caustic_p = np.clip((np.float32(0.45) - st["fp_y"]) / np.float32(0.38), 0.0, 1.0)
        paint(rgb, c["dusk"], caustic_p * np.float32((0.36 + 0.16 * bass) * sc), st["front_posts"])
        paint(rgb, c["dusk"], (0.22 + 0.14 * h.level) * sc, st["front_roof"])

        # 12-beat burrow cycle:
        # 0.0..6.5: apricot shrimp bulldozes sand out (-0.88 -> -0.30); spotted lemon goby watches (-0.02)
        # 6.5..7.5: tail flick!
        # 7.5..9.5: both gone -> empty dusk-blue floor!
        # 9.5..12.0: two noses peek back out at the burrow corner!
        cyc12 = st["phase"] % 12.0
        if cyc12 < 6.5:
            push = 0.5 - 0.5 * math.cos(math.pi * (cyc12 / 3.25))
            sx = -0.82 + 0.44 * push
            gx = -0.04
            shrimp_m = np.clip(1.0 - np.abs(ff_x - np.float32(sx)) / np.float32(0.24), 0.0, 1.0)
            goby_m = np.clip(1.0 - np.abs(ff_x - np.float32(gx)) / np.float32(0.22), 0.0, 1.0) * st["ff_spots"]
            # One long pearl-white feeler bridging shrimp to goby's tail!
            feeler_m = ((ff_x >= np.float32(sx + 0.06)) & (ff_x <= np.float32(gx - 0.06))).astype(np.float32)
            paint(rgb, c["shrimp"], shrimp_m * np.float32(1.22 * sc), st["front_floor"])
            paint(rgb, c["goby"], goby_m * np.float32(1.25 * sc), st["front_floor"])
            paint(rgb, c["feeler"], feeler_m * np.float32(0.88 * sc), st["front_floor"])
        elif cyc12 < 7.5:
            # Crisp tail flick!
            flick = math.sin(math.pi * (cyc12 - 6.5))
            paint(rgb, c["feeler"], np.clip(1.0 - np.abs(ff_x + np.float32(0.15)) / np.float32(0.26), 0.0, 1.0) * np.float32(1.30 * flick * sc), st["front_floor"])
        elif cyc12 < 9.5:
            # Empty dusk-blue floor!
            pass
        else:
            # Two noses peeking cautiously back out of the bottom-left burrow corner!
            peek = (cyc12 - 9.5) / 2.5
            paint(rgb, c["shrimp"], np.clip(1.0 - np.abs(ff_x + np.float32(0.86)) / np.float32(0.16), 0.0, 1.0) * np.float32(1.10 * peek * sc), st["front_floor"])
            paint(rgb, c["goby"], np.clip(1.0 - np.abs(ff_x + np.float32(0.62)) / np.float32(0.16), 0.0, 1.0) * np.float32(1.15 * peek * sc), st["front_floor"])

    # --- 2. THE DROP: PAIR CRUISE TOGETHER RIGHT ROUND THE BOTTOM RING, FEELER ON TAIL! --------
    if together > 0.03:
        ang_g = st["orbit"]
        ang_s = (ang_g - 0.14) % 1.0
        ang_f = (ang_g - 0.07) % 1.0

        # Circular distances around bottom_ring [0..1)
        dg = np.abs(((st["br_ang"] - np.float32(ang_g) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        ds = np.abs(((st["br_ang"] - np.float32(ang_s) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        df = np.abs(((st["br_ang"] - np.float32(ang_f) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))

        t_pow = (0.95 + 0.32 * drive) * together * vis
        # Dusk-blue reef base around the entire bottom ring
        paint(rgb, c["dusk"], st["br_front"] * np.float32((0.36 + 0.24 * bass) * together * vis), st["bottom_ring"])
        # Spotted lemon goby leading, apricot shrimp right behind, pearl-white feeler never leaving tail!
        paint(rgb, c["goby"], np.clip(1.0 - dg / np.float32(0.09), 0.0, 1.0) * st["br_spots"] * st["br_front"] * np.float32(1.28 * t_pow), st["bottom_ring"])
        paint(rgb, c["shrimp"], np.clip(1.0 - ds / np.float32(0.09), 0.0, 1.0) * st["br_front"] * np.float32(1.25 * t_pow), st["bottom_ring"])
        paint(rgb, c["feeler"], np.clip(1.0 - df / np.float32(0.05), 0.0, 1.0) * st["br_front"] * np.float32(1.18 * t_pow), st["bottom_ring"])

        # Buoyant warm sunlit reef caustics dancing up the crowd-facing front posts & roof!
        c_wave = np.float32(0.50) + np.float32(0.50) * np.sin(st["fp_y"] * np.float32(9.0) - np.float32(st["phase"] * 2.2))
        paint(rgb, c["dusk"], c_wave * np.float32((0.55 + 0.30 * bass) * together * vis), st["front_posts"])
        paint(rgb, c["shrimp"], (np.float32(1.0) - c_wave) * np.float32((0.55 + 0.28 * drive) * together * vis), st["front_posts"])
        roof_c = np.float32(0.55) + np.float32(0.45) * np.sin(st["fr_x"] * np.float32(4.5) + np.float32(st["phase"] * 1.8))
        paint(rgb, c["goby"], roof_c * np.float32((0.68 + 0.32 * h.level) * together * vis), st["front_roof"])

    # --- 3. 174 BPM KOVE DRUMS & SUB -----------------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * together) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["shrimp"] if together > 0.35 else c["dusk"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["feeler"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["goby"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Melissa Steel soaring vocal): rides on top via s.hero_light -------------
    if h.level > 0.22 and (together > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * together)
        paint(rgb, c["goby"], 0.65 * h_pow, st["front_roof"])
        paint(rgb, c["feeler"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
