"""A postcard of a room with a postcard on the wall: a deckle-edged white border frames a faded peach room
on the front face, then smoothly pulls back along the cube's depth to become a smaller postcard hanging
inside a mint-green parlour, which pulls back into a mustard kitchen, a Nordic sky veranda, a retro plum
study, and back to sun-bleached peach again. Nothing ever cuts: each 8-beat turn of the toy tune slides
one room seamlessly into the next. Kicks bounce warm room colour up the front posts, snares crisp the
scalloped white deckle border, bass warms the floor, and every note of the high toy melody hops a bright
postcard stamp across the front frame."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Eple", "artist": "Röyksopp", "bpm": 106.49, "seconds": 216}
SWATCHES = {
    "deckle": "#faf5e8",
    "peach": "#ff997d",
    "mint": "#5ee0b4",
    "mustard": "#f2c138",
    "sky": "#66c2ff",
    "plum": "#c47aff",
}
ROOMS = ("peach", "mint", "mustard", "sky", "plum")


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
    front = pz > 0.65
    back = pz < -0.65
    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & (py < -0.86))
    front_roof = np.flatnonzero(front & (py > 0.86))

    # Inner coloured room rim on the front face (only inner facing strips, ~12% of cube)
    inner_mask = front & (~at.corner) & (
        (at.post & (np.abs(px) < 0.915))
        | ((~at.post) & (np.abs(py) < 0.915))
    )
    if np.count_nonzero(inner_mask) < 400:
        inner_mask = front & (~at.corner) & (pz < 0.92)
    front_inner = np.flatnonzero(inner_mask)

    # Outer scalloped deckle-edged white border (only outer facing strips with serrated teeth!)
    outer_mask = front & (~inner_mask) & (~at.corner)
    front_outer = np.flatnonzero(outer_mask)
    fo_ang = np.arctan2(py[front_outer], px[front_outer]).astype(np.float32)
    deckle_teeth = (np.sin(fo_ang * 32.0) > 0.15).astype(np.float32)

    # Small distant postcard hanging on the back wall (centre 55% of back top/bottom + mid back posts)
    back_card = np.flatnonzero(back & (~at.corner) & (
        ((np.abs(py) > 0.86) & (np.abs(px) < 0.55))
        | ((np.abs(px) > 0.86) & (np.abs(py) < 0.45))
    ))

    return {
        "hero": Hero("lead", 650, 1550),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "front_inner": front_inner,
        "fi_px": np.ascontiguousarray(px[front_inner]),
        "fi_py": np.ascontiguousarray(py[front_inner]),
        "front_outer": front_outer,
        "deckle_teeth": deckle_teeth,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "back_card": back_card,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "zoom": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "stamp_t": 9.0,
        "stamp_x": 0.0,
        "stamp_y": 0.3,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["zoom"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = st["stamp_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    st["phase"] += beats

    if s.drop:
        st["drop_t"] = 0.0
    st["drop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Smooth continuous infinite zoom-out: 1 full room pullback every 8 beats (never cuts!)
    zoom_speed = (1.0 / 8.0) * (1.0 + 0.18 * storm)
    st["zoom"] += beats * zoom_speed
    idx_out = int(st["zoom"]) % len(ROOMS)
    idx_in = (idx_out - 1) % len(ROOMS)
    u = st["zoom"] - math.floor(st["zoom"])
    su = u * u * (3.0 - 2.0 * u)

    col_out = c[ROOMS[idx_out]]
    col_in = c[ROOMS[idx_in]]

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    sunlit = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    open_boost = 0.44 + 0.72 * sunlit + 0.38 * (math.exp(-st["drop_t"] / 1.8) if st["drop_t"] < 5.0 else 0.0)

    bleach = 0.18 if s.drops >= 2 else 0.0
    c_out_b = col_out * (1.0 - bleach) + c["deckle"] * bleach
    c_in_b = col_in * (1.0 - bleach) + c["deckle"] * bleach

    # --- 1. THE OUTER ROOM ON THE INNER FRONT RIM (cleanly separated from dark outer truss) -----
    room_gain = np.float32((0.55 + 0.35 * ear.thump * drive) * open_boost * alive * narrow)
    # Smoothly crossfade room hue along the inner front rim as the pullback progresses
    blend_col = c_out_b * np.float32(su) + c_in_b * np.float32(1.0 - su)
    paint(rgb, blend_col, room_gain, st["front_inner"])

    # Scalloped deckle-edged white postcard border (serrated teeth on outer front rim!)
    deckle_lvl = (0.40 + 0.55 * sunlit + 0.25 * ear.thump * drive) * alive * narrow
    paint(rgb, c["deckle"], st["deckle_teeth"] * np.float32(deckle_lvl), st["front_outer"])

    # --- 2. THE PULL-BACK THROUGH 3D DEPTH (thin receding postcard sliding z: +1 -> -1) ---------
    card_z = 1.0 - su
    card_slab = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(card_z)) * np.float32(7.5), 0.0, 1.0)
    paint(rgb, c_in_b, card_slab * np.float32(0.95 * open_boost * alive * narrow), st["side_all"])
    edge_slab = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(card_z)) * np.float32(14.0), 0.0, 1.0)
    paint(rgb, c["deckle"], edge_slab * np.float32(0.85 * open_boost * alive * narrow), st["side_all"])

    # Small distant postcard hanging on the back wall (completes the nested Droste illusion!)
    col_prev = c[ROOMS[(idx_in - 1) % len(ROOMS)]]
    paint(rgb, col_prev, (0.28 + 0.45 * sunlit) * alive * narrow, st["back_card"])

    # --- 3. GROOVY 106.5 BPM DRUMS & BASS (whenever s.drive is high) ----------------------------
    go = drive * alive * (0.20 + 0.90 * sunlit) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.12:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: warm room-colour bounce surging up the front posts
    if st["kick_t"] < 1.0 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.42 * st["kick_t"]) - st["fp_y01"]
        bounce = np.clip(gap * np.float32(11.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c_out_b, bounce * np.float32(1.10 * go * k_env), st["front_posts"])

    # SNARE: crisp white deckle-border shutter pop on front corners & top rim
    if st["snare_t"] < 0.75 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["deckle"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c_out_b, 0.52 * go * s_env, st["front_roof"])

    # BASS: warm grounded floor glow in the outer room's colour (only in sunlit chorus)
    if st["bass"] > 0.14 and go > 0.08 and sunlit > 0.2:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c_out_b, 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: PLAYFUL TOY-TUNE POSTCARD STAMPS (stays on top via s.hero_light) ----------
    if h.note:
        st["stamp_t"] = 0.0
        st["stamp_x"] = (h.pitch - 0.5) * 1.55
        st["stamp_y"] = 0.78 if (int(st["phase"] * 2) % 2 == 0) else -0.78
    st["stamp_t"] += beats

    if st["stamp_t"] < 1.4 and (h.held > 0.05 or h.level > 0.16):
        st_env = math.exp(-st["stamp_t"] / 0.44) * (0.60 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        d = np.hypot(st["f_px"] - np.float32(st["stamp_x"]), st["f_py"] - np.float32(st["stamp_y"]))
        stamp = np.clip(1.0 - d * np.float32(3.4), 0.0, 1.0)
        paint(rgb, c["deckle"], stamp * np.float32(st_env * 0.95), st["front_all"])
        paint(rgb, col_out, stamp * np.float32(st_env * 0.55), st["front_all"])
