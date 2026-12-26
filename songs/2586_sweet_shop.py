"""Liquorice allsorts coming off the slab: thick horizontal layers of fondant pink, sugar white and coconut
yellow separated by liquorice-black gaps stack up the front posts into one striped sandwich. On the drop
the chopping begins: every snare slices the slab apart into fat striped cubes that tumble onto the posts,
roof, floor and side rails in bright pink, yellow and white blocks while one electric-blue bobbly sweet
rolls cheerfully through the lot, flaring on Doctor P's screechy synth lead."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Sweet Shop - Friction, Camo and Krooked Drum and Bass Mix",
    "artist": "Doctor P",
    "bpm": 174.0,
    "seconds": 289,
}
SWATCHES = {
    "pink": "#ff45a2",
    "yellow": "#ffe02e",
    "white": "#faf7f0",
    "bluebob": "#14a8ff",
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
    front = pz > 0.58
    back = pz < -0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Thick Liquorice Allsorts sandwich layers along the front posts (with crisp black liquorice gaps!)
    fp_y01 = ((py[front_posts] + 1.0) * 0.5).astype(np.float32)
    l_pink = ((fp_y01 > 0.06) & (fp_y01 < 0.28)).astype(np.float32)
    l_white = ((fp_y01 > 0.39) & (fp_y01 < 0.61)).astype(np.float32)
    l_yel = ((fp_y01 > 0.72) & (fp_y01 < 0.94)).astype(np.float32)

    # Front perimeter angle 0..1 for the rolling blue bobbly sweet!
    f_ang = (np.arctan2(py[front_all], px[front_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)
    f_bob = (at.grain[front_all] > 0.32).astype(np.float32)

    return {
        "hero": Hero("lead", 450, 1400),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "f_ang": f_ang,
        "f_bob": f_bob,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "l_pink": l_pink,
        "l_white": l_white,
        "l_yel": l_yel,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "chop_t": 9.0,
        "tumble": 0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "bob_pos": 0.1,
        "lead_flare": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["lead_flare"] = 0.0
        st["chop_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["chop_t"] = 0.0
    st["chop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    chopped = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - chopped
    vis = max(alive, 0.20)

    # --- 1. QUIET / BUILD: STACKING THE ENORMOUS STRIPED ALLSORTS SANDWICH ----------------------
    if calm > 0.03:
        stack_h = 1.0 if pre_drop else min(1.0, 0.35 + 0.02 * (s.opened % 36))
        c_g = (0.68 + 0.20 * drive) * vis * calm * narrow
        paint(rgb, c["pink"], st["l_pink"] * np.float32(c_g), st["front_posts"])
        if stack_h > 0.45:
            paint(rgb, c["white"], st["l_white"] * np.float32(c_g), st["front_posts"])
        if stack_h > 0.75:
            paint(rgb, c["yellow"], st["l_yel"] * np.float32(c_g), st["front_posts"])
        # Fondant base on front floor
        paint(rgb, c["pink"], 0.35 * vis * calm * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: FAT STRIPED CUBES TUMBLING ONTO DIFFERENT SIDES! ------------------
    if chopped > 0.03:
        if ear.snap:
            st["tumble"] = (st["tumble"] + 1) % 3
        burst = math.exp(-st["chop_t"] / 1.4) if st["chop_t"] < 4.5 else 0.0
        t_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * chopped * alive

        # Rotate the three fondant colours across the posts, roof, floor & sides on every snare chop!
        cols = (c["pink"], c["yellow"], c["white"])
        t0, t1, t2 = cols[st["tumble"]], cols[(st["tumble"] + 1) % 3], cols[(st["tumble"] + 2) % 3]
        paint(rgb, t0, st["l_pink"] * np.float32(1.05 * t_pow), st["front_posts"])
        paint(rgb, t1, st["l_white"] * np.float32(1.05 * t_pow), st["front_posts"])
        paint(rgb, t2, st["l_yel"] * np.float32(1.05 * t_pow), st["front_posts"])
        paint(rgb, t1, 0.72 * t_pow, st["front_roof"])

        # Tumbling striped allsorts chunks rolling along the side rails!
        s_pos = (st["phase"] * 0.45) % 1.0
        s1 = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(s_pos)) * np.float32(4.2), 0.0, 1.0)
        s2 = np.clip(1.0 - np.abs(st["s_z01"] - np.float32((s_pos + 0.5) % 1.0)) * np.float32(4.2), 0.0, 1.0)
        paint(rgb, t0, s1 * np.float32(0.92 * chopped * alive), st["side_all"])
        paint(rgb, t2, s2 * np.float32(0.92 * chopped * alive), st["side_all"])

    # --- 3. FULL-POWER 174 BPM DRUMS & SUB (whenever s.drive is high) ---------------------------
    go = drive * alive * (0.18 + 0.94 * chopped) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: tumbling candy wave shooting up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        pop = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["pink"] if (act % 2 == 0) else c["yellow"], pop * np.float32(1.12 * go * k_env), st["front_posts"])

    # SNARE: crisp sugar-white chopping blade flash on front corners!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["white"], 0.98 * go * s_env, st["front_corners"])

    # BASS: thick fondant base along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["yellow"] if (act % 2) else c["pink"], 0.85 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: THE BLUE BOBBLY SWEET ROLLING THROUGH THE LOT (stays on top!) -------------
    if h.note:
        st["lead_flare"] = 1.0
    st["lead_flare"] *= math.exp(-beats / 0.65)
    st["bob_pos"] = (st["bob_pos"] + beats * (0.16 + 0.22 * chopped + 0.12 * h.level)) % 1.0
    d_bob = np.abs(((st["f_ang"] - np.float32(st["bob_pos"]) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    bob_m = np.clip(1.0 - d_bob * np.float32(9.5 - 3.5 * st["lead_flare"]), 0.0, 1.0) * st["f_bob"]
    b_pow = (0.95 + 0.60 * h.level + 0.55 * st["lead_flare"]) * s.hero_light * vis
    paint(rgb, c["bluebob"], bob_m * np.float32(b_pow), st["front_all"])
    if second and chopped > 0.4:
        # Second blue bobbly sweet rolling opposite!
        d_bob2 = np.abs(((st["f_ang"] - np.float32((st["bob_pos"] + 0.5) % 1.0) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        paint(rgb, c["bluebob"], np.clip(1.0 - d_bob2 * np.float32(9.5), 0.0, 1.0) * st["f_bob"] * np.float32(b_pow * 0.9), st["front_all"])
