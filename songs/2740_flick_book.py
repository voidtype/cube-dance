"""A flick book held in one hand. A thick block of warm cream pages sits against the right-hand
front post while a thumb lets them go in crisp bursts, each page swinging across the front rails
with a growing scrap of molten gold ink climbing out of the bottom-left corner. Before a drop the
thumb runs out of pages and squares up the block. At the drop it flicks the lot without a stop and
the drawing comes alive: one fat molten-gold arch springs up out of the floor, curves over the
roof, and pours down into the glowing palm at the bottom right. On later drops a rose-copper inner
arch and 3D depth spread double the drawing across the cube."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Rainbow In Your Hand", "artist": "Command Strange", "bpm": 175.0, "seconds": 329}
SWATCHES = {
    "cream": "#f8ebd0",
    "paper": "#b59668",
    "gold": "#ffbc10",
    "honey": "#fff4b0",
    "copper": "#ff4a1c",
}
KNOBS = {
    "flick": Knob(1.0, 0.3, 1.8),
    "arch": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "frrrp": Pad("fire", "cream"),
    "palm": Pad("hold", "gold"),
}


def paint_add(rgb, tone, weight, where=None):
    """Add weighted RGB only on lit LEDs."""
    lit = np.flatnonzero(weight > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = weight[lit].astype(np.float32)
        for ch in range(3):
            rgb[idx, ch] += tone[ch] * w


def paint_mix(rgb, tone, alpha, where=None):
    """Blend saturated colour cleanly over existing light."""
    lit = np.flatnonzero(alpha > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = np.clip(alpha[lit], 0.0, 1.0).astype(np.float32)[:, None]
        rgb[idx] = rgb[idx] * (1.0 - a) + tone * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    fr_post = np.flatnonzero(cube.posts & (x > 0.75) & (z > 0.75))
    br_post = np.flatnonzero(cube.posts & (x > 0.75) & (z < -0.75))
    all_posts = np.flatnonzero(cube.posts)

    front_top = np.flatnonzero(cube.rails & (z > 0.75) & (y > 0.75))
    front_bot = np.flatnonzero(cube.rails & (z > 0.75) & (y < -0.75))
    floor_rails = np.flatnonzero(cube.rails & (y < -0.75))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.75) & (np.abs(z) < 0.92))

    # Continuous ARCH path across the front face:
    # 0.00..0.333 = climbing front-left post (1 -> 3)
    # 0.333..0.667 = arcing over front roof rail (3 -> 7)
    # 0.667..1.000 = descending front-right post into the palm (7 -> 5)
    leg1_idx, leg1_u = cube.route(1, 3)
    leg2_idx, leg2_u = cube.route(3, 7)
    leg3_idx, leg3_u = cube.route(7, 5)
    arch_idx = np.concatenate((leg1_idx, leg2_idx, leg3_idx))
    arch_u = np.concatenate((leg1_u * 0.333, 0.333 + leg2_u * 0.334, 0.667 + leg3_u * 0.333)).astype(np.float32)

    # Back mirror arch for drop 2+ depth
    bleg1_idx, bleg1_u = cube.route(0, 2)
    bleg2_idx, bleg2_u = cube.route(2, 6)
    bleg3_idx, bleg3_u = cube.route(6, 4)
    back_arch_idx = np.concatenate((bleg1_idx, bleg2_idx, bleg3_idx))
    back_arch_u = np.concatenate((bleg1_u * 0.333, 0.333 + bleg2_u * 0.334, 0.667 + bleg3_u * 0.333)).astype(np.float32)

    d_palm = np.linalg.norm(p - np.array([1.0, -1.0, 1.0], np.float32), axis=1).astype(np.float32)

    return {
        "hero": Hero("voice", 750, 1420),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "fr_post": fr_post,
        "br_post": br_post,
        "all_posts": all_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "floor_rails": floor_rails,
        "side_rails": side_rails,
        "arch_idx": arch_idx,
        "arch_u": arch_u,
        "back_arch_idx": back_arch_idx,
        "back_arch_u": back_arch_u,
        "d_palm": d_palm,
        # Dynamic state
        "clock": 0.0,
        "pages": [],
        "burst_left": 0,
        "burst_cd": 0.0,
        "draw_grow": 0.12,
        "arch_flow": 0.0,
        "arch_surge": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "drop_age": 99.0,
        "frrrp_cd": 99.0,
        "beat_n": 0,
    }


def spawn_page(st, draw_len, speed):
    """Release a cream page from the right-hand stack."""
    st["pages"] = st["pages"][-3:] + [[0.0, draw_len, speed]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st.update(
            clock=0.0, burst_left=0, burst_cd=0.0, draw_grow=0.12,
            arch_flow=0.0, arch_surge=0.0, kick_age=9.0, snap_age=9.0,
            bass=0.0, flare=0.0, drop_age=99.0, frrrp_cd=99.0, beat_n=0,
        )
        st["pages"].clear()

    flick_k = float(f.knob["flick"])
    arch_k = float(f.knob["arch"])
    alive = 0.24 + 0.76 * min(1.0, 3.0 * f.energy)

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if ear.kick else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if ear.beat:
        st["beat_n"] += 1
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.55)

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    if s.drop:
        st["drop_age"] = 0.0
        st["arch_surge"] = 1.0
        st["flare"] = 1.0
        st["burst_left"] = 0
        st["pages"] = [[0.0, 1.0, 0.90], [0.35, 1.0, 0.90]]
    st["drop_age"] += beats
    st["arch_surge"] *= np.exp(-beats / 1.1)

    if f.pad["frrrp"].pressed and st["frrrp_cd"] > 1.2:
        st["frrrp_cd"] = 0.0
        st["burst_left"] = 3
        st["burst_cd"] = 0.0
    st["frrrp_cd"] += beats

    # Hold the build tight right before ANY drop: "He runs out of pages and squares up the block."
    togo = s.togo
    building = (togo < 8.5 and s.since > 12.0)
    if building:
        build_hold = float(np.clip((togo - 0.5) / 7.5, 0.20, 1.0))
    else:
        build_hold = 1.0

    # --- 1. THE CREAM PAGE BLOCK AGAINST THE RIGHT-HAND FRONT POST ---------------------------
    py = st["y"][st["fr_post"]]
    leaves = 0.68 + 0.32 * np.sin(py * 28.0 + (st["clock"] * 6.0 if raging else 0.0))
    # Compact block: slightly shorter vertically before the drop so the book reads as held in one hand!
    book_h = np.clip((0.92 - np.abs(py + 0.05)) * 6.0, 0.0, 1.0) if not raging else np.ones_like(py)
    block_pow = (0.68 + 0.18 * ear.thump * drive) * alive * (0.45 + 0.55 * build_hold)
    paint_mix(rgb, c["cream"], np.clip(leaves * book_h * block_pow, 0, 0.90), st["fr_post"])
    # Thumb press notch at the lower-right edge
    thumb = np.clip(1.0 - np.abs(py + 0.68) / 0.16, 0.0, 1.0)
    paint_mix(rgb, c["paper"], thumb * 0.45 * alive * build_hold, st["fr_post"])
    # Back-right post only glows when pages are flipping or during drops
    if raging:
        bpy = st["y"][st["br_post"]]
        b_leaves = 0.65 + 0.35 * np.sin(bpy * 24.0 + st["clock"] * 5.0)
        paint_mix(rgb, c["paper"], b_leaves * 0.52 * alive, st["br_post"])

    # --- 2. PAGE FLICKING LOGIC (short bursts before drop, squared-up in build, nonstop in drop!)
    if not raging:
        if building:
            st["burst_left"] = 0
        else:
            if (ear.snap or h.note or (ear.beat and st["beat_n"] % 4 == 0)) and st["burst_left"] == 0 and len(st["pages"]) < 2:
                st["burst_left"] = 3 if drive > 0.35 else 2
                st["burst_cd"] = 0.0
                # Gradually grows from short bottom-left stroke (0.12) up to starting to bend onto the roof (0.42)!
                st["draw_grow"] = 0.12 + 0.30 * (((st["beat_n"] // 8) % 5) / 4.0)
    else:
        st["burst_cd"] -= beats * flick_k
        if st["burst_cd"] <= 0.0:
            spawn_page(st, 1.0, (0.76 if act != 3 else 1.05) * flick_k)
            st["burst_cd"] = 1.25 if second else 1.55

    if st["burst_left"] > 0:
        st["burst_cd"] -= beats * flick_k
        if st["burst_cd"] <= 0.0:
            st["draw_grow"] = min(0.46, st["draw_grow"] + 0.035)
            spawn_page(st, st["draw_grow"], 0.72 * flick_k)
            st["burst_left"] -= 1
            st["burst_cd"] = 0.48

    # --- 3. SWINGING CREAM PAGES (crisp sheets sweeping right-to-left across front rails!) ---
    kept_pages = []
    for pg in st["pages"]:
        pg[0] += beats * pg[2]
        if pg[0] < 1.02:
            kept_pages.append(pg)
            swing_x = 1.0 - 2.0 * pg[0]
            page_dist = np.abs(st["x"] - swing_x - 0.15 * (1.0 - st["z"]) * (0.5 - pg[0]))
            page_sheet = np.clip(1.0 - page_dist / 0.17, 0.0, 1.0)
            # Emphasize the front rails & top/bottom edges so each turning page is super readable
            front_w = np.where(st["z"] > 0.2, 1.0, 0.35)
            fade = float(np.clip(np.sin(np.pi * np.clip(pg[0], 0.0, 1.0)) * 1.5, 0.0, 1.0))
            p_pow = (0.85 if raging else 0.78) * fade * front_w * alive * (0.30 + 0.70 * build_hold)
            paint_mix(rgb, c["cream"], np.clip(page_sheet * p_pow, 0, 0.94))
            # Crisp gold ink glint carried on the page as it swings past left-center
            if not raging and pg[0] > 0.32:
                ink_y = -1.0 + pg[1] * 2.2
                ink_scrap = page_sheet * np.clip(1.0 - np.abs(st["y"] - ink_y) / 0.32, 0.0, 1.0) * (st["z"] > 0.2)
                paint_mix(rgb, c["gold"], ink_scrap * 0.95 * alive * (0.40 + 0.60 * build_hold))
    st["pages"] = kept_pages

    # --- 4. PRE-DROP GROWING GOLD SCRAP (restraint before drop so the full arch blows open!) -
    show_arch = raging or f.pad["palm"].held
    if not show_arch:
        # Short bottom-left gold drawing growing page by page, never completing the roof before drop!
        reach = 0.09 if building else st["draw_grow"]
        au = st["arch_u"]
        drawn = np.clip((reach - au) * 16.0, 0.0, 1.0)
        tip = np.clip(1.0 - np.abs(au - reach) / 0.04, 0.0, 1.0)
        d_pow = (0.82 + 0.18 * st["flare"]) * alive * (0.48 + 0.52 * build_hold)
        paint_mix(rgb, c["gold"], np.clip(drawn * d_pow, 0, 1), st["arch_idx"])
        paint_mix(rgb, c["honey"], np.clip(tip * (0.85 + 0.15 * ear.thump) * alive, 0, 1), st["arch_idx"])

        # Driving verse kicks/snares: crisp localized hits (not broad washes!)
        if drive > 0.35 and not building:
            # Kick pulses a crisp paper-edge dash along the front floor rail
            fb = st["front_bot"]
            k_pos = 1.0 - min(2.2, st["kick_age"] * 2.6)
            k_bar = np.clip(1.0 - np.abs(st["x"][fb] - k_pos) / 0.26, 0.0, 1.0) * (st["kick_age"] < 0.85)
            paint_mix(rgb, c["paper"], k_bar * 0.72 * drive * alive, fb)
            # Snare flicks a crisp warm copper mark across the front top rail
            if st["snap_age"] < 0.65:
                ft = st["front_top"]
                flick_pos = 1.0 - 2.2 * st["snap_age"]
                mark = np.clip(1.0 - np.abs(st["x"][ft] - flick_pos) / 0.24, 0.0, 1.0) * (1.0 - st["snap_age"] / 0.65)
                paint_mix(rgb, c["copper"], mark * 0.85 * drive * alive, ft)

    # --- 5. THE DROP: THE DRAWING COMES ALIVE — FAT GOLD ARCH SPRINGING INTO THE PALM! -------
    if show_arch:
        st["arch_flow"] += beats * (0.68 + 0.45 * drive) * way
        au = st["arch_u"]

        if raging and st["drop_age"] < 2.2:
            spring = min(1.0, 0.18 + st["drop_age"] / 1.55)
        elif raging and act == 3:
            p4 = (st["clock"] % 4.0) / 4.0
            spring = min(1.0, 0.32 + 1.5 * p4) if p4 < 0.75 else max(0.32, 1.0 - (p4 - 0.75) * 2.8)
        else:
            spring = 1.0

        arch_on = np.clip((spring - au) * 16.0, 0.0, 1.0)
        flow_wave = 0.66 + 0.34 * np.sin(au * 14.0 - st["arch_flow"] * 4.5)
        kick_u = min(1.15, st["kick_age"] * 1.35)
        kick_surge = np.clip(1.0 - np.abs(au - kick_u) / (0.14 * arch_k), 0.0, 1.0) * (st["kick_age"] < 0.90)
        arch_pow = (0.90 + 0.10 * st["bass"]) * min(1.3, arch_k) * alive
        paint_mix(rgb, c["gold"], np.clip(arch_on * flow_wave * arch_pow, 0, 1), st["arch_idx"])
        paint_mix(rgb, c["honey"], np.clip(arch_on * (0.48 * kick_surge + 0.38 * st["arch_surge"]) * alive, 0, 0.94), st["arch_idx"])

        # Drop 2+: vivid rose-copper inner ribbon & full back copper mirror arch!
        if second:
            ribbon = np.clip(np.sin(au * 16.0 + st["arch_flow"] * 5.2) * 2.0 - 0.55, 0.0, 1.0) * arch_on
            paint_mix(rgb, c["copper"], ribbon * 0.92 * alive, st["arch_idx"])
            back_flow = 0.58 + 0.42 * np.sin(st["back_arch_u"] * 12.0 - st["arch_flow"] * 4.2)
            paint_mix(rgb, c["copper"], back_flow * 0.78 * alive, st["back_arch_idx"])
            # Side depth rails carry warm golden bridge bars connecting front & back arches!
            sr = st["side_rails"]
            bridge = ((st["z"][sr] * 1.6 - st["arch_flow"] * 1.1) % 1.0 < 0.38).astype(np.float32)
            paint_mix(rgb, c["gold"], bridge * (0.65 + 0.35 * ear.thump) * alive, sr)

        # The cupped PALM glowing warmly at front-bottom-right (+1, -1, +1)
        palm_r = (0.50 + 0.26 * st["bass"] + 0.18 * ear.thump) * min(1.3, arch_k)
        palm = np.clip((palm_r - st["d_palm"]) * 7.5, 0.0, 1.0)
        paint_mix(rgb, c["copper"], palm * 0.80 * alive)
        paint_mix(rgb, c["honey"], np.clip((0.26 - st["d_palm"]) * 12.0, 0.0, 1.0) * (0.76 + 0.24 * ear.thump) * alive)

        # Crisp golden floor ripples racing toward the palm
        fl = st["floor_rails"]
        fl_glow = np.clip(np.sin(st["x"][fl] * 2.6 - st["arch_flow"] * 2.6) * 2.2 - 1.0, 0.0, 1.0)
        fl_front = np.where(st["z"][fl] > 0.4, 1.0, 0.42)
        paint_add(rgb, c["gold"], fl_glow * fl_front * (0.55 + 0.45 * st["bass"]) * alive, fl)

        # 8-bar Drop Scenes
        if raging:
            if act == 0:
                if st["snap_age"] < 0.75:
                    sr = st["side_rails"]
                    bead = np.clip(1.0 - np.abs(st["z"][sr] - (1.0 - st["snap_age"] * 2.4)) / 0.26, 0.0, 1.0)
                    paint_mix(rgb, c["copper"], bead * (1.0 - st["snap_age"] / 0.75) * 0.92 * alive, sr)
            elif act == 1:
                ang = 0.45 + 0.35 * np.sin(st["clock"] * 0.42)
                q1 = turned(st["xyz"], ang, 0.0, 0.0)
                q2 = turned(st["xyz"], -ang, 0.0, 0.0)
                spread = np.maximum(skin(q1[:, 0], 0.13), skin(q2[:, 0], 0.13))
                front_w = np.where(st["z"] > -0.2, 1.0, 0.52)
                paint_mix(rgb, c["cream"], spread * front_w * (0.72 + 0.22 * ear.thump) * alive)
            elif act == 2:
                q = turned(st["xyz"], st["clock"] * 0.28 * way, 0.42 * np.sin(st["clock"] * 0.35), 0.18)
                ring = inside(slab(q, 0.16 * arch_k), 0.04) * (st["y"] > -0.85)
                front_w = np.where(st["z"] > -0.2, 1.0, 0.52)
                paint_mix(rgb, c["gold"], ring * front_w * (0.75 + 0.25 * ear.thump) * alive)
                paint_mix(rgb, c["copper"], skin(q[:, 1], 0.07) * front_w * 0.80 * alive)
            else:
                if st["snap_age"] < 0.80:
                    ap = st["all_posts"]
                    drop_y = 1.0 - st["snap_age"] * 2.5
                    shower = np.clip(1.0 - np.abs(st["y"][ap] - drop_y) / 0.28, 0.0, 1.0)
                    front_w = np.where(st["z"][ap] > 0.0, 1.0, 0.52)
                    paint_mix(rgb, c["copper"], shower * front_w * (1.0 - st["snap_age"] / 0.80) * 0.92 * alive, ap)

    rgb *= s.light

    # --- 6. HERO ON TOP: LIQUID MELODY INK STROKE ALONG THE ARCH -----------------------------
    if h.shine > 0.05:
        au = st["arch_u"]
        if show_arch:
            note_u = 0.08 + 0.84 * float(h.pitch)
            stroke = np.clip(1.0 - np.abs(au - note_u) / 0.12, 0.0, 1.0)
            paint_mix(rgb, c["honey"], stroke * h.shine * 0.95 * alive * s.hero_light, st["arch_idx"])
        else:
            tip_u = 0.09 if building else st["draw_grow"]
            spark = np.clip(1.0 - np.abs(au - tip_u) / 0.08, 0.0, 1.0)
            paint_mix(rgb, c["honey"], spark * h.shine * 0.92 * alive * s.hero_light, st["arch_idx"])
