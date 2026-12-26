"""The horror film with buzzers under the seats: plump teal cinema seats line the lower front frame while a
single cheeky seat occasionally jumps a hand high in mango and drops back giggling. On the drop the
projectionist leans on the switch and whole rows pop up in turn: a lazy tropical wave of mango and guava
rolls from the front row along the side rails to the back and home again. Bouncy funk kicks pop the front
posts, claps flash cheeky electric buzzer sparks on the corners, rubbery bass grooves the teal seats, and
every choppy guitar stab tickles the next seat down the row."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Feels (feat. Pharrell Williams, Katy Perry & Big Sean)",
    "artist": "Calvin Harris/Pharrell Williams/Katy Perry/Big Sean/Funk Wav",
    "bpm": 101.0,
    "seconds": 223,
}
SWATCHES = {
    "teal": "#00b8a9",
    "mango": "#ffaa14",
    "guava": "#ff4785",
    "projector": "#fff3cc",
    "buzz": "#ffe84d",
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
    side_lower = np.flatnonzero((~front) & (~back) & (py < 0.25))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # 6 plump cinema seats evenly spaced across the front bottom row (x = -0.88 .. +0.88)
    ff_x = np.ascontiguousarray(px[front_floor])
    seat_xs = (-0.88, -0.52, -0.18, 0.18, 0.52, 0.88)
    seats = []
    for sx in seat_xs:
        m = np.clip(1.0 - np.abs(ff_x - np.float32(sx)) * np.float32(5.2), 0.0, 1.0).astype(np.float32)
        seats.append(m)

    # Lower half of front posts (where seats "jump a hand high"!)
    fp_y01 = ((py[front_posts] + 1.0) * 0.5).astype(np.float32)

    return {
        "hero": Hero("stab", 300, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_lower": side_lower,
        "sl_z01": ((pz[side_lower] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "seats": seats,
        "front_roof": front_roof,
        "fr_x": np.ascontiguousarray(px[front_roof]),
        "phase": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "tickle_idx": 0,
        "tickle_t": 9.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = st["tickle_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    st["phase"] += beats

    if s.drop:
        st["drop_t"] = 0.0
    st["drop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    party = float(np.clip((storm - 0.40) / 0.28, 0.0, 1.0))
    vis = max(alive, 0.20)

    # --- 1. PLUMP TEAL CINEMA SEATS ALONG THE LOWER FRONT FRAME ---------------------------------
    # Calm & cozy in intro, richer when the groove drops
    seat_base = (0.34 + 0.36 * party + 0.20 * ear.thump * drive) * vis * narrow
    paint(rgb, c["teal"], seat_base, st["front_floor"])
    # Plump velvet seat-backs rising softly up the bottom 30% of the front posts
    backs = np.clip((np.float32(0.32 + 0.12 * party) - st["fp_y01"]) * np.float32(5.5), 0.0, 1.0)
    paint(rgb, c["teal"], backs * np.float32(seat_base * 0.90), st["front_posts"])

    # --- 2. CHORUS / DROP: THE PROJECTIONIST LEANS ON THE SWITCH — MANGO & GUAVA WAVE! ----------
    if party > 0.03:
        burst = math.exp(-st["drop_t"] / 1.5) if st["drop_t"] < 4.5 else 0.0
        w_pow = (0.85 + 0.38 * ear.thump * drive + 0.50 * burst) * party * alive

        # Lazy wave rolling from front (1.0) -> back (0.0) -> home again (1.0) every 8 beats!
        wave_z = 0.5 + 0.5 * math.cos(st["phase"] * math.pi / 4.0)
        wave_m = np.clip(1.0 - np.abs(st["sl_z01"] - np.float32(wave_z)) * np.float32(3.6), 0.0, 1.0)
        wave_g = np.clip(1.0 - np.abs(st["sl_z01"] - np.float32(1.0 - wave_z)) * np.float32(3.6), 0.0, 1.0)
        paint(rgb, c["mango"], wave_m * np.float32(0.95 * w_pow), st["side_lower"])
        paint(rgb, c["guava"], wave_g * np.float32(0.85 * w_pow), st["side_lower"])

        # Front row pops up in turn in mango & guava!
        if act in (0, 2):
            # Front posts bounce high in mango/guava as the wave returns home (wave_z near 1)
            home_pop = 0.35 + 0.65 * wave_z
            h_m = np.clip((np.float32(0.28 + 0.58 * home_pop) - st["fp_y01"]) * np.float32(4.2), 0.0, 1.0) * (st["fp_y01"] > 0.20).astype(np.float32)
            paint(rgb, c["mango"], h_m * np.float32(0.95 * w_pow), st["front_posts"])
            # Alternating guava seat-row bounce across the front floor
            g_x = math.sin(st["phase"] * 0.78) * 0.85
            g_wave = np.clip(1.0 - np.abs(st["f_px"] - np.float32(g_x)) * np.float32(2.4), 0.0, 1.0) * (st["f_py"] < 0.25).astype(np.float32)
            paint(rgb, c["guava"], g_wave * np.float32(0.92 * w_pow), st["front_all"])
        else:
            # Acts 1 & 3: left-to-right cinema aisle wave sweeping across the whole front face!
            aisle_x = math.sin(st["phase"] * 0.85) * 0.90
            m_band = np.clip(1.0 - np.abs(st["f_px"] - np.float32(aisle_x)) * np.float32(2.6), 0.0, 1.0)
            g_band = np.clip(1.0 - np.abs(st["f_px"] + np.float32(aisle_x)) * np.float32(2.6), 0.0, 1.0)
            paint(rgb, c["mango"], m_band * np.float32(0.90 * w_pow), st["front_all"])
            paint(rgb, c["guava"], g_band * np.float32(0.90 * w_pow), st["front_all"])

        # Warm vintage cinema projection beam sweeping gently across the front roof!
        proj_x = 0.65 * math.sin(st["phase"] * 0.32)
        proj = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(proj_x)) * np.float32(2.6), 0.0, 1.0)
        paint(rgb, c["projector"], proj * np.float32((0.62 if act == 2 else 0.40) * party * alive), st["front_roof"])

    # --- 3. FUNKY 101 BPM DRUMS & BASS (whenever s.drive is high) -------------------------------
    go = drive * alive * (0.18 + 0.92 * party) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.12:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: bouncy mango/guava seat-jump shooting up the front posts!
    if st["kick_t"] < 1.0 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.38 * st["kick_t"]) - st["fp_y01"]
        jump = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["mango"] if (act % 2 == 0) else c["guava"], jump * np.float32(1.08 * go * k_env), st["front_posts"])

    # SNARE / CLAP: cheeky electric buzzer spark on the front corners!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["buzz"], 0.92 * go * s_env, st["front_corners"])

    # BASS: rubbery tropical guava groove pulsing the front floor
    if st["bass"] > 0.14 and go > 0.08 and party > 0.2:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["guava"], 0.65 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: CHOPPY GUITAR TICKLE HOPPING DOWN THE ROW (stays on top via s.hero_light) -
    if h.note:
        st["tickle_t"] = 0.0
        st["tickle_idx"] = (st["tickle_idx"] + 1) % len(st["seats"])
    st["tickle_t"] += beats

    if st["tickle_t"] < 1.4 and (h.held > 0.05 or h.level > 0.16):
        t_env = math.exp(-st["tickle_t"] / 0.45) * (0.60 + 0.60 * h.level) * s.hero_light * vis
        seat_m = st["seats"][st["tickle_idx"]]
        paint(rgb, c["mango"], seat_m * np.float32(t_env * 1.15), st["front_floor"])
        paint(rgb, c["buzz"], seat_m * np.float32(t_env * 0.65), st["front_floor"])
