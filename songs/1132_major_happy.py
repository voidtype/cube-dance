"""A star chart on the kitchen wall: faint pale-cream chart ticks mark empty squares around the front frame
while one square at the top centre stays bare. On each joyous piano phrase a glossy foil star — tomato,
gold or grass green — is slapped into the next slot with a bright thumb-press of light. On the drop that
bare top square fills with a blazing gold star and cannot stop: slightly wonky, proud foil stars slap
across the front posts, ceiling, corners and side rails, driven by kick star-surges up the posts, glossy
metallic foil-glints on the snare, bouncy bass along the floor, and oversized piano-chord stars on the
front face."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Major Happy", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 286}
SWATCHES = {
    "chart": "#d4cbb8",
    "tomato": "#ff2e1f",
    "gold": "#ffd01a",
    "grass": "#34d93c",
    "thumb": "#fff7e0",
}
STAR_COLS = ("tomato", "gold", "grass")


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
    rng = cube.rng
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])

    # 11 neat front-face chart slots (posts + bottom rail + top sides), leaving slot 11 (top-centre) BARE!
    slot_coords = [
        (-0.95, -0.65), (0.95, -0.65),
        (-0.55, -0.96), (0.00, -0.96), (0.55, -0.96),
        (-0.95, -0.15), (0.95, -0.15),
        (-0.95, 0.38), (0.95, 0.38),
        (-0.58, 0.96), (0.58, 0.96),
        (0.00, 0.96),  # Index 11: the special BARE top-centre square!
    ]
    slots = []
    for k, (sx, sy) in enumerate(slot_coords):
        d = np.hypot(f_px - np.float32(sx), f_py - np.float32(sy)).astype(np.float32)
        near = np.flatnonzero(d < 0.30)
        # Slightly wonky radius per star!
        rad = np.float32(0.21 + rng.uniform(-0.02, 0.03))
        slots.append((front_all[near], d[near], rad, STAR_COLS[k % 3]))

    # Faint empty-square tick marks along the front chart frame
    ticks = np.zeros(front_all.size, np.float32)
    for sx, sy in slot_coords:
        d = np.hypot(f_px - np.float32(sx), f_py - np.float32(sy))
        ticks = np.maximum(ticks, np.clip(1.0 - np.abs(d - np.float32(0.18)) * np.float32(18.0), 0.0, 1.0))

    # 22 extra "cannot stop!" wonky stars across the posts, ceiling, corners & sides for the drop!
    extra_pts = [
        (-0.95, 0.72, 0.95), (0.95, 0.72, 0.95),
        (-0.95, -0.95, 0.95), (0.95, -0.95, 0.95),
        (-0.95, 0.95, 0.95), (0.95, 0.95, 0.95),
        (-0.28, 0.96, 0.95), (0.28, 0.96, 0.95),
        (-0.28, -0.96, 0.95), (0.28, -0.96, 0.95),
        (-0.95, 0.95, 0.25), (0.95, 0.95, 0.25),
        (-0.95, 0.95, -0.35), (0.95, 0.95, -0.35),
        (-0.95, -0.95, 0.15), (0.95, -0.95, 0.15),
        (-0.95, -0.95, -0.45), (0.95, -0.95, -0.45),
        (-0.40, 0.96, -0.95), (0.40, 0.96, -0.95),
        (-0.95, 0.15, -0.95), (0.95, 0.15, -0.95),
    ]
    extras = []
    for k, (ex, ey, ez) in enumerate(extra_pts):
        # Add slight charming wonkiness
        wx = ex + float(rng.uniform(-0.07, 0.07))
        wy = ey + float(rng.uniform(-0.07, 0.07))
        wz = ez + float(rng.uniform(-0.07, 0.07))
        d = np.sqrt((px - np.float32(wx)) ** 2 + (py - np.float32(wy)) ** 2 + (pz - np.float32(wz)) ** 2).astype(np.float32)
        near = np.flatnonzero(d < 0.36)
        rad = np.float32(0.27 + rng.uniform(-0.02, 0.04))
        extras.append((near, d[near], rad, STAR_COLS[(k + 1) % 3]))

    return {
        "hero": Hero("stab", 320, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "ticks": ticks,
        "slots": slots,
        "extras": extras,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "filled": 3,
        "slap_t": np.full(12, 9.0, np.float32),
        "extra_n": 0,
        "extra_t": np.full(len(extras), 9.0, np.float32),
        "phase": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "chord_t": 9.0,
        "chord_x": 0.0,
        "chord_col": 0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = st["chord_t"] = 9.0
        st["filled"], st["extra_n"] = 3, 0
        st["slap_t"][:] = 9.0
        st["extra_t"][:] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats
    st["slap_t"] += beats
    st["extra_t"] += beats

    if s.drop:
        st["drop_t"] = 0.0
        st["filled"] = 12  # Fills the bare top-centre square!
        st["slap_t"][11] = 0.0
        st["extra_n"] = 4
        st["extra_t"][:4] = 0.0
    st["drop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    joy = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - joy

    # --- 1. THE KITCHEN STAR CHART TICKS (pale cream grid on the front frame) -------------------
    vis = max(alive, 0.20)
    paint(rgb, c["chart"], st["ticks"] * np.float32((0.36 + 0.18 * joy) * vis * narrow), st["front_all"])

    # In verses/build: each piano chord slaps another foil star in (stopping at 11 so top stays bare!)
    if calm > 0.25 and h.note and not pre_drop:
        if st["filled"] < 11:
            st["slap_t"][st["filled"]] = 0.0
            st["filled"] += 1
        else:
            # Refresh one of the 11 stars with a proud thumb-press, keeping slot 11 bare!
            k = int(st["phase"]) % 11
            st["slap_t"][k] = 0.0

    # In drop/storm: CANNOT STOP! Keep slapping wonky stars onto posts, ceiling & sides every beat!
    if joy > 0.35 and (ear.beat or h.note):
        if st["extra_n"] < len(st["extras"]):
            st["extra_t"][st["extra_n"]] = 0.0
            st["extra_n"] += 1
        elif ear.beat:
            k = int(st["phase"]) % len(st["extras"])
            st["extra_t"][k] = 0.0
    elif calm > 0.7 and s.calm > 6.0:
        st["extra_n"] = 0
        st["filled"] = min(st["filled"], 6)

    # --- 2. DRAW CHART STARS (slots 0..filled-1) WITH THUMB-PRESS HALO --------------------------
    star_base = (0.58 + 0.48 * joy + 0.22 * ear.thump * drive) * vis * narrow
    for k in range(st["filled"]):
        idx, d, rad, col_name = st["slots"][k]
        age = float(st["slap_t"][k])
        press = math.exp(-age / 0.55) if age < 2.2 else 0.0
        r_now = rad * np.float32(1.0 + 0.30 * press + 0.14 * ear.thump * joy)
        shape = np.clip((r_now - d) * np.float32(14.0), 0.0, 1.0)
        # Slot 11 (top centre) is extra proud gold!
        tone = c["gold"] if k == 11 else c[col_name]
        paint(rgb, tone, shape * np.float32(star_base * (1.25 if k == 11 else 1.0)), idx)
        if press > 0.04:
            paint(rgb, c["thumb"], shape * np.float32(press * 0.95 * vis), idx)

    # --- 3. DRAW OVERFLOWING WONKY STARS IN THE DROP ("cannot stop!") ---------------------------
    if joy > 0.04 and st["extra_n"] > 0:
        shimmer_idx = int(st["phase"] * 1.5) % 3
        for k in range(st["extra_n"]):
            idx, d, rad, col_name = st["extras"][k]
            age = float(st["extra_t"][k])
            press = math.exp(-age / 0.55) if age < 2.2 else 0.0
            # Alternating proud sparkle by colour group on 2nd+ drop!
            proud = 1.25 if (second and (k % 3 == shimmer_idx)) else 0.92
            r_now = rad * np.float32(1.0 + 0.28 * press + 0.16 * ear.thump)
            shape = np.clip((r_now - d) * np.float32(12.0), 0.0, 1.0)
            paint(rgb, c[col_name], shape * np.float32(0.95 * proud * joy * alive), idx)
            if press > 0.04:
                paint(rgb, c["thumb"], shape * np.float32(press * 0.90 * joy * alive), idx)

    # --- 4. FULL-POWER EUPHORIC DNB DRUMS & BASS (whenever s.drive is high) ---------------------
    go = drive * alive * (0.20 + 0.92 * joy) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: proud gold & tomato star-wave shooting up the front posts
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.45 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        k_col = c["gold"] if (act % 2 == 0) else c["tomato"]
        paint(rgb, k_col, surge * np.float32(1.12 * go * k_env), st["front_posts"])
        paint(rgb, c["thumb"], surge * np.float32(0.45 * go * k_env), st["front_posts"])

    # SNARE: glossy metallic foil-glint across the front roof & corners!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["thumb"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["gold"], 0.65 * go * s_env, st["front_roof"])

    # BASS: bouncy grass-green & tomato floor rail pulse
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["grass"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 5. THE HERO: JOYOUS PIANO CHORDS (stays on top via s.hero_light) -----------------------
    if h.note:
        st["chord_t"] = 0.0
        st["chord_x"] = (h.pitch - 0.5) * 1.55
        st["chord_col"] = (st["chord_col"] + 1) % 3
    st["chord_t"] += beats

    if st["chord_t"] < 1.6 and (h.held > 0.05 or h.level > 0.16):
        ch_env = math.exp(-st["chord_t"] / 0.50) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        d = np.abs(st["f_px"] - np.float32(st["chord_x"]))
        star_burst = np.clip(1.0 - d * np.float32(4.2), 0.0, 1.0)
        tone = c[STAR_COLS[st["chord_col"]]]
        paint(rgb, tone, star_burst * np.float32(ch_env * 0.95), st["front_all"])
        paint(rgb, c["thumb"], np.clip((star_burst - 0.45) * 1.9, 0.0, 1.0) * np.float32(ch_env * 0.78), st["front_all"])
