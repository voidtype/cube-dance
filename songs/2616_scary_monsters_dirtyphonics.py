"""Tommyknockers, the little people in the tin mine: black rock all round, and tiny mint-green sprites
the size of a thumb sit in the cracks tapping, tick tick, here, then over there, giggling lights that
vanish when looked at. They're being kind; it's a warning. The drop is what they heard coming: the
roof lets go in huge jagged slabs of shadow that slam down through a blood-red glare, and the sprites
skip from slab to slab as they fall, tapping quicker."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Scary Monsters and Nice Sprites - Dirtyphonics Remix",
    "artist": "Skrillex, Dirtyphonics",
    "bpm": 175.17,
    "seconds": 293,
}
SWATCHES = {
    "rock": "#2b3b42",
    "mint": "#38ffa8",
    "glare": "#e61018",
    "spark": "#ffd27a",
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
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Precomputed jagged rock crack texture along the front frame
    f_grain = np.ascontiguousarray(at.grain[front_all].astype(np.float32))
    jagged = np.ascontiguousarray((0.10 * np.sin(fx * 11.0 + 0.7) + 0.06 * np.cos(fy * 9.0)).astype(np.float32))

    # Candidate crack perches around the front frame for the thumb-sized mint sprites
    perches = (
        (-0.88, 0.72), (0.88, 0.64), (-0.42, 0.90), (0.38, 0.90),
        (-0.88, -0.18), (0.88, -0.32), (-0.54, -0.90), (0.48, -0.90),
        (-0.88, 0.28), (0.88, 0.14), (0.04, 0.90), (-0.12, -0.90),
        (-0.88, -0.68), (0.88, -0.70), (0.72, 0.90), (-0.70, -0.90),
    )

    # 7 tommyknocker sprites: [perch_idx, age, life, tap_phase]
    sprites = [[i * 2 % len(perches), (i * 0.27) % 1.4, 1.1 + 0.18 * (i % 4), i * 0.41] for i in range(7)]

    # 4 huge jagged shadow slabs that slam down from the roof during the drop:
    # [x_center, y_center, half_w, half_h, speed]
    slabs = [
        [-0.62, 0.85, 0.36, 0.28, 1.45],
        [0.05, 0.35, 0.42, 0.30, 1.65],
        [0.64, -0.25, 0.36, 0.26, 1.55],
        [-0.22, -0.78, 0.38, 0.28, 1.80],
    ]

    return {
        "hero": Hero("lead", 344, 1173),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_posts": side_posts,
        "fx": fx,
        "fy": fy,
        "f_grain": f_grain,
        "jagged": jagged,
        "perches": perches,
        "sprites": sprites,
        "slabs": slabs,
        "p_cursor": 0,
        "phase": 0.0,
        "slam_t": 9.0,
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
        st["slam_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    cave_in = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - cave_in
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats
    st["slam_t"] += dt

    fx = st["fx"]
    fy = st["fy"]
    perches = st["perches"]
    n_perches = len(perches)

    # --- 1. DARK TIN-MINE ROCK CRACKS (subtle slate seams in quiet sections) -------------------
    if calm > 0.03:
        # Sparse cracked-rock rim so the sprites sit in black mine rock (keeps lit share ~20-26%)
        crack = np.clip((st["f_grain"] - np.float32(0.46)) * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c["rock"], crack * np.float32((0.30 + 0.22 * drive) * vis * calm * narrow), st["front_all"])

    # --- 2. THE DROP: ROOF LETS GO — BLOOD-RED GLARE & FALLING JAGGED SHADOW SLABS ------------
    slabs = st["slabs"]
    if cave_in > 0.03:
        # Advance falling jagged rock slabs from roof (+1.0) down to floor (-1.0)
        speed_mul = 1.0 + 0.55 * drive + (0.65 if ear.kick else 0.0)
        shadow_mask = np.ones(fx.size, dtype=np.float32)
        slab_edge = np.zeros(fx.size, dtype=np.float32)

        for idx_s, sl in enumerate(slabs):
            sl[1] -= dt * sl[4] * speed_mul
            if sl[1] < -1.18:
                # Slab slammed into the mine floor! Trigger floor-impact shock and detach new roof slab
                st["slam_t"] = 0.0
                sl[1] = 1.18 + 0.15 * (idx_s % 2)
                sl[0] = float(np.clip(-0.72 + 0.48 * ((idx_s + int(st["phase"])) % 4), -0.82, 0.82))

            dx = np.abs(fx - np.float32(sl[0]))
            dy = np.abs((fy + st["jagged"]) - np.float32(sl[1]))
            # Inside the jagged slab -> PURE BLACK SHADOW punching clean through the blood-red glare!
            in_x = np.clip((np.float32(sl[2]) - dx) / np.float32(0.08), 0.0, 1.0)
            in_y = np.clip((np.float32(sl[3]) - dy) / np.float32(0.08), 0.0, 1.0)
            in_slab = in_x * in_y
            shadow_mask *= (np.float32(1.0) - np.float32(0.96) * in_slab)

            # Hot backlit blood-red edge outlining the jagged falling slab
            rim_x = np.clip(1.0 - np.abs(dx - np.float32(sl[2])) / np.float32(0.10), 0.0, 1.0) * np.clip(1.0 - dy / np.float32(sl[3] + 0.08), 0.0, 1.0)
            rim_y = np.clip(1.0 - np.abs(dy - np.float32(sl[3])) / np.float32(0.10), 0.0, 1.0) * np.clip(1.0 - dx / np.float32(sl[2] + 0.08), 0.0, 1.0)
            np.maximum(slab_edge, np.maximum(rim_x, rim_y), out=slab_edge)

        # Blood-red mine-collapse glare behind the falling slabs (modulated so dark rock gaps stay dramatic)
        glare_wave = np.float32(0.45) + np.float32(0.55) * np.sin(fy * np.float32(2.8) - np.float32(st["phase"] * 1.6))
        glare_pow = (0.58 + 0.42 * drive + 0.35 * bass) * cave_in * vis * narrow
        paint(rgb, c["glare"], shadow_mask * glare_wave * np.float32(glare_pow), st["front_all"])
        paint(rgb, c["glare"], slab_edge * np.float32(0.85 * cave_in * vis), st["front_all"])

        # Side posts catch red glare spill on heavy bass
        if bass > 0.25:
            paint(rgb, c["glare"], 0.42 * bass * cave_in * vis, st["side_posts"])

        # Floor slam impact flash when a slab hits bottom
        if st["slam_t"] < 0.26:
            slam_env = math.exp(-st["slam_t"] / 0.11)
            paint(rgb, c["spark"], 0.95 * slam_env * cave_in * vis, st["front_floor"])
            paint(rgb, c["glare"], 0.70 * slam_env * cave_in * vis, st["front_corners"])

    # --- 3. TOMMYKNOCKERS: THUMB-SIZED MINT-GREEN SPRITES TAPPING IN THE CRACKS ----------------
    # Double-tap ("tick tick"), vanish, pop up elsewhere; during drop, skip from slab to slab faster!
    tap_rate = 1.0 + 1.15 * cave_in + (0.65 if pre_drop else 0.0)
    sprite_glow = np.zeros(fx.size, dtype=np.float32)

    for idx_sp, sp in enumerate(st["sprites"]):
        sp[1] += dt * tap_rate
        sp[3] += dt * (4.2 + 5.0 * cave_in + 2.5 * drive)

        # Vanish & reappear in another crack (or jump to a new slab on snare)
        if sp[1] >= sp[2] or (ear.snap and (idx_sp == int(st["phase"]) % len(st["sprites"]))):
            sp[1] = 0.0
            sp[2] = (0.65 if cave_in > 0.4 else 1.25) + 0.16 * (idx_sp % 3)
            st["p_cursor"] = (st["p_cursor"] + 3 + (idx_sp % 2)) % n_perches
            sp[0] = st["p_cursor"]

        u = sp[1] / sp[2]
        # Fade in, quick double-tap ("tick tick"), then vanish cleanly
        life_env = math.sin(math.pi * min(1.0, u))
        # Double-tap pulse envelope: two bright ticks per cycle
        t_mod = sp[3] % 2.4
        tick = (
            math.exp(-((t_mod - 0.35) / 0.14) ** 2)
            + 0.90 * math.exp(-((t_mod - 0.78) / 0.14) ** 2)
        )
        amp = life_env * (0.28 + 0.85 * tick) * (0.85 + 0.35 * cave_in)

        if cave_in > 0.35:
            # Skip from falling slab to slab (perched right on the top edge of a slab!)
            sl = slabs[(idx_sp + int(st["phase"] * 0.5)) % len(slabs)]
            sx = float(np.clip(sl[0] + 0.18 * math.sin(idx_sp * 2.1), -0.92, 0.92))
            sy = float(np.clip(sl[1] + sl[3] + 0.05, -0.92, 0.92))
            rad = np.float32(0.24)
        else:
            sx, sy = perches[sp[0]]
            # In pre-drop warning, sprites migrate upward toward the cracking roof
            if pre_drop:
                sy = sy + (0.90 - sy) * (1.0 - narrow) * 0.7
            rad = np.float32(0.28 + 0.06 * tick)

        dx = fx - np.float32(sx)
        dy = fy - np.float32(sy)
        d2 = dx * dx + dy * dy
        dot = np.clip(np.float32(1.0) - d2 / (rad * rad), 0.0, 1.0) * np.float32(amp)
        np.maximum(sprite_glow, dot, out=sprite_glow)

    # Paint the mint-green tommyknockers brightly on the crowd side (always crisp over rock & red glare)
    mint_gain = (0.95 + 0.25 * drive) * vis * (narrow if calm > 0.5 else 1.0)
    paint(rgb, c["mint"], sprite_glow * np.float32(mint_gain), st["front_all"])

    # --- 4. DRUMS: KICK & SNARE STRUCTURAL PUNCH -----------------------------------------------
    go = drive * alive * (0.22 + 0.90 * cave_in) * narrow
    if st["kick_t"] < 0.85 and go > 0.10:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["glare"] if cave_in > 0.35 else c["mint"], 0.82 * go * k_env, st["front_posts"])
    if st["snare_t"] < 0.65 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["spark"] if cave_in > 0.35 else c["mint"], 0.88 * go * s_env, st["front_roof"])
        paint(rgb, c["spark"], 0.65 * go * s_env * cave_in, st["front_corners"])

    rgb *= s.light

    # --- 5. HERO LEAD (Skrillex vocal chop / growl): rides on top via s.hero_light -------------
    if h.level > 0.22 and (cave_in > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.75 * cave_in)
        paint(rgb, c["mint"], sprite_glow * np.float32(0.95 * h_pow), st["front_all"])
        if cave_in > 0.35:
            paint(rgb, c["spark"], 0.55 * h_pow, st["front_roof"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
