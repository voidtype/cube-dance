"""An electricity meter that wants feeding: a silver disc with one crimson red mark turns edge-on
around the cube's waist in a grape-purple room, and as credit runs down the upper edges dim to
brown and fade dark from the top. Just in time, a gleaming coin drops down a front post to feed
the meter and revive the purple walls. At the drop a fistful of coins rains down all four posts:
the silver disc whirls fast with a crimson comet and the room blazes electric violet and apricot."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Feel My Needs (Purple Disco Machine Extended Mix [Mixed])",
    "artist": "WEISS",
    "bpm": 120.0,
    "seconds": 319,
}
SWATCHES = {
    "grape": "#6c10d4",
    "violet": "#bc38ff",
    "apricot": "#ff8428",
    "peach": "#ffd498",
    "silver": "#dce8f8",
    "mark": "#ff0c1e",
    "brown": "#7a3b14",
}
KNOBS = {
    "credit": Knob(1.0, 0.3, 1.5),
    "whirl": Knob(1.0, 0.3, 2.0),
}
PADS = {
    "coin": Pad("fire", "apricot"),
    "drain": Pad("hold", "brown"),
}
TAU = 2.0 * np.pi


def paint(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.018)
    if lit.size:
        rgb[idx[lit]] += tone * much[lit].astype(np.float32)[:, None]


def stamp_over(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.025)
    if lit.size:
        w = np.clip(much[lit], 0.0, 1.0).astype(np.float32)[:, None]
        k = idx[lit]
        rgb[k] = rgb[k] * (1.0 - 0.90 * w) + tone * much[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ap = np.abs(cube.xyz)
    # Outer rod of every truss beam: crisp architectural lines without washing the whole beam
    outer = (ap > 1.24).sum(axis=1) >= 2

    # Equatorial silver meter disc cutting all 4 posts edge-on at waist height (y ≈ 0)
    disc_posts = np.flatnonzero(cube.posts & (np.abs(y) < 0.19))
    disc_ang = np.arctan2(z[disc_posts], x[disc_posts]).astype(np.float32)
    disc_y = y[disc_posts].astype(np.float32)

    # Outer-strip room architecture (before drop) + full front/side rails (for blazing drop)
    room_posts = np.flatnonzero(cube.posts & outer)
    room_top = np.flatnonzero((y > 0.80) & (~cube.posts) & outer)
    room_bot = np.flatnonzero((y < -0.80) & (~cube.posts) & outer)

    drop_posts = np.flatnonzero(cube.posts & ((z > 0.65) | outer))
    drop_top = np.flatnonzero((y > 0.80) & (~cube.posts) & ((z > 0.65) | outer))
    drop_bot = np.flatnonzero((y < -0.80) & (~cube.posts) & ((z > 0.65) | outer))

    front_bot = np.flatnonzero((z > 0.80) & (y < -0.80) & outer)
    front_top = np.flatnonzero((z > 0.80) & (y > 0.80) & outer)
    corners_idx = np.flatnonzero(cube.corners)
    outer_idx = np.flatnonzero(outer)

    # Four vertical posts for falling coins: 0=FL, 1=FR, 2=BR, 3=BL
    post_signs = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    posts = []
    for sx, sz in post_signs:
        idx = np.flatnonzero(cube.posts & (np.sign(x) == sx) & (np.sign(z) == sz))
        posts.append((idx, y[idx].astype(np.float32), 1.0 if sz > 0 else 0.65))

    front_bias = np.where(z > 0.68, 1.0, np.where(z > -0.68, 0.72, 0.42)).astype(np.float32)

    return {
        "hero": Hero("voice", 300, 1250),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "around": (at.around * TAU).astype(np.float32),
        "disc_posts": disc_posts,
        "disc_ang": disc_ang,
        "disc_y": disc_y,
        "room_posts": room_posts,
        "room_top": room_top,
        "room_bot": room_bot,
        "drop_posts": drop_posts,
        "drop_top": drop_top,
        "drop_bot": drop_bot,
        "front_bot": front_bot,
        "front_top": front_top,
        "posts": posts,
        "corners": corners_idx,
        "outer_idx": outer_idx,
        "front_bias": front_bias,
        "grain": at.grain,
        "rng": cube.rng,
        "clock": 0.0,
        "beat_n": 0,
        "disc_pos": 0.0,
        "credit": 0.62,
        "blaze": 0.0,
        "coins": [],
        "coin_wait": 0.0,
        "slot_clink": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "voice": 0.0,
        "bass": 0.0,
        "flip": 1.0,
        "was_blaze": False,
    }


def drop_coin(st, post_id=None, jackpot=False):
    """Drop a gleaming coin from the top corner down a vertical post into the meter disc."""
    rng = st["rng"]
    if post_id is None:
        post_id = int(rng.choice([0, 1, 0, 1, 2, 3]))
    vy = (1.60 + 0.65 * float(rng.random())) if jackpot else (1.15 + 0.30 * float(rng.random()))
    y0 = 1.05 - (0.35 * float(rng.random()) if jackpot else 0.0)
    st["coins"].append([post_id, y0, vy, 1 if jackpot else 0])
    if len(st["coins"]) > 20:
        st["coins"] = st["coins"][-20:]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st["coins"].clear()
        st.update(
            clock=0.0, beat_n=0, disc_pos=0.0, credit=0.62, blaze=0.0,
            coin_wait=0.0, slot_clink=0.0, kick=9.0, snap=9.0,
            voice=0.0, bass=0.0, was_blaze=False,
        )

    alive = min(1.0, 0.20 + 3.0 * f.energy) if f.energy > 0.01 else 0.14
    st["clock"] += beats * way
    t = st["clock"]

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["flip"] *= -1.0
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["voice"] = 1.0
    st["voice"] *= np.exp(-beats / 0.55)
    st["slot_clink"] *= np.exp(-beats / 0.65)

    in_chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    raging = (not f.pad["drain"].held) and (
        (s.storm > 0.48 and s.drops > 0) or (in_chorus and s.drive > 0.55)
    )
    entered_blaze = raging and not st["was_blaze"]
    st["was_blaze"] = raging

    # THE DROP: a fistful of coins rains down all four posts!
    if s.drop or entered_blaze:
        n_coins = 14 if s.drops >= 2 else 10
        for j in range(n_coins):
            drop_coin(st, post_id=j % 4, jackpot=True)
        st["credit"] = 1.0
        st["slot_clink"] = 1.0

    if f.pad["coin"].pressed:
        drop_coin(st, post_id=st["beat_n"] % 2, jackpot=False)

    target_b = 1.0 if raging else 0.0
    st["blaze"] += (target_b - st["blaze"]) * (1.0 - np.exp(-beats / (0.25 if target_b > st["blaze"] else 2.2)))
    blaze = st["blaze"]
    room_mode = 1.0 - blaze

    # Hold build down in the last 12 beats before a drop so credit visibly runs out & the drop explodes!
    build_hold = 1.0
    if not raging and s.togo < 12.0 and s.since > 4:
        build_hold = float(np.clip((s.togo - 0.5) / 11.0, 0.20, 1.0))

    if f.pad["drain"].held:
        st["credit"] = max(0.08, st["credit"] - beats * 0.22)
    elif raging:
        st["credit"] = min(1.0, st["credit"] + beats * 0.45)
    else:
        drain_rate = 0.055 if s.drive < 0.45 else 0.032
        if s.togo < 14.0:
            drain_rate = 0.11
        st["credit"] = max(0.08, st["credit"] - beats * drain_rate)
        st["coin_wait"] += beats
        low_enough = st["credit"] < 0.24 and s.togo > 8.5
        groove_coin = s.drive > 0.65 and st["coin_wait"] > 8.5 and (ear.beat or h.note) and s.togo > 12.0
        if (low_enough and st["coin_wait"] > 4.0) or groove_coin:
            drop_coin(st)
            st["coin_wait"] = 0.0

    if raging and ((ear.snap and st["beat_n"] % 2 == 0) or (h.note and len(st["coins"]) < 5)):
        drop_coin(st, post_id=0 if (st["beat_n"] % 2 == 0) else 1, jackpot=True)

    kept = []
    for coin in st["coins"]:
        post_id, cy, vy, is_jp = coin
        vy += 2.2 * beats
        cy -= vy * beats
        if cy <= 0.0:
            st["slot_clink"] = 1.0
            if not f.pad["drain"].held:
                st["credit"] = min(1.0, st["credit"] + (0.50 if not is_jp else 0.35))
        else:
            coin[1], coin[2] = cy, vy
            kept.append(coin)
    st["coins"] = kept

    whirl_k = k["whirl"]
    credit_k = k["credit"]
    spin_speed = (0.35 + 1.15 * st["credit"] + 0.80 * s.drive + 3.50 * blaze + 1.60 * st["slot_clink"]) * whirl_k * way
    if s.drops >= 2 and raging:
        spin_speed *= 1.30
    st["disc_pos"] = (st["disc_pos"] + beats * spin_speed) % TAU

    kick_hit = float(np.exp(-st["kick"] / 0.34))
    snap_hit = float(np.exp(-st["snap"] / 0.28))
    go = s.drive * alive
    act = (s.scene + s.drops) % 4
    block8 = (st["beat_n"] // 8) % 2
    block4 = (st["beat_n"] // 4) % 2
    credit = st["credit"]

    # =========================================================================
    # 1. GRAPE-PURPLE ROOM DRAINING TO BROWN FROM THE TOP (Outer strips only -> crisp & dark!)
    # =========================================================================
    if room_mode > 0.02:
        # Credit level line y_cred drops from +0.95 down to -0.85 as credit drains!
        y_cred = -0.85 + 1.80 * credit
        rp = st["room_posts"]
        py = st["y"][rp]
        pbias = st["front_bias"][rp]
        # Crisp grape-purple below the credit line, dimming through a narrow brown band into darkness above!
        in_purple = np.clip((y_cred - py) * 7.0, 0.0, 1.0)
        # Dying brown band sits just above the credit line (0.55m tall), leaving empty dark above when very low
        in_brown = np.clip((py - y_cred) * 7.0, 0.0, 1.0) * np.clip((y_cred + 0.65 - py) * 4.0, 0.0, 1.0)
        p_pow = room_mode * alive * build_hold * credit_k * pbias
        paint(rgb, rp, c["grape"], in_purple * p_pow * (0.55 + 0.60 * kick_hit * go + 0.35 * st["bass"] * go))
        paint(rgb, rp, c["brown"], in_brown * p_pow * (0.48 + 0.20 * np.sin(8.0 * t)))

        # Bottom outer rail: crisp segmented grape-purple bass pulse (clear dark gaps!)
        rb = st["room_bot"]
        bx = st["x"][rb]
        seg_b = (np.sin(5.2 * bx + 2.2 * t * way) > 0.10).astype(np.float32)
        paint(rgb, rb, c["grape"], seg_b * room_mode * alive * build_hold * credit_k * st["front_bias"][rb] * (0.45 + 0.60 * st["bass"] * go + 0.35 * kick_hit * go))

        # Top outer rail: grape when full, dims to low-credit brown and shrinks inward when credit runs low!
        rt = st["room_top"]
        tx = st["x"][rt]
        top_is_brown = float(np.clip((0.88 - credit) * 2.5, 0.0, 1.0))
        top_col = c["grape"] * (1.0 - top_is_brown) + c["brown"] * top_is_brown
        top_seg = (np.abs(tx) > (0.20 + 0.55 * (1.0 - credit))).astype(np.float32)
        paint(rgb, rt, top_col, top_seg * room_mode * alive * build_hold * credit_k * st["front_bias"][rt] * (0.35 + 0.35 * (1.0 - top_is_brown)))

        # Front bottom corners pulse subtly on kicks during early funky groove
        if go > 0.25:
            ci = st["corners"]
            c_on = ((st["z"][ci] > 0) & (st["y"][ci] < 0)).astype(np.float32) * (0.30 + 0.55 * kick_hit)
            paint(rgb, ci, c["grape"], c_on * room_mode * go * build_hold * credit_k)

    # =========================================================================
    # 2. THE DROP: ROOM BLAZES ELECTRIC VIOLET & WARM APRICOT (with crisp dark gaps!)
    # =========================================================================
    if blaze > 0.02:
        b_base = blaze * alive * credit_k
        dp = st["drop_posts"]
        py = st["y"][dp]
        px = st["x"][dp]
        pbias = st["front_bias"][dp]

        if act == 0:
            # Violet posts pulsing in crisp bands on kick + warm apricot waves rolling along rails on bass
            seg = (np.sin(4.6 * py - 3.2 * t * way) > 0.18).astype(np.float32)
            paint(rgb, dp, c["violet"], seg * b_base * pbias * (0.68 + 0.70 * kick_hit))
            dir8 = 1.0 if block8 == 0 else -1.0
            for r_idx, ph in ((st["drop_bot"], 0.0), (st["drop_top"], 1.5)):
                ru = st["around"][r_idx]
                wave = np.clip(np.sin(3.0 * ru - 2.6 * t * dir8 + ph) * 2.8 - 0.15, 0.0, 1.0)
                paint(rgb, r_idx, c["apricot"], wave * b_base * st["front_bias"][r_idx] * (0.65 + 0.65 * st["bass"] + 0.35 * snap_hit))
        elif act == 1:
            # Disco split: violet & apricot swap left/right halves every 4 beats with dark rhythmic gaps!
            left_is_v = (block4 == 0)
            is_left = (px < 0)
            v_mask = (is_left == left_is_v).astype(np.float32)
            a_mask = 1.0 - v_mask
            pulse_p = (np.sin(4.0 * py - 2.8 * t) > 0.15).astype(np.float32)
            paint(rgb, dp, c["violet"], v_mask * pulse_p * b_base * pbias * (0.68 + 0.70 * kick_hit))
            paint(rgb, dp, c["apricot"], a_mask * pulse_p * b_base * pbias * (0.68 + 0.70 * st["bass"]))
            for r_idx in (st["drop_bot"], st["drop_top"]):
                rx = st["x"][r_idx]
                rv = ((rx < 0) == left_is_v).astype(np.float32)
                seg_r = (np.sin(6.0 * rx - 2.6 * t) > 0.25).astype(np.float32)
                paint(rgb, r_idx, c["violet"], rv * seg_r * b_base * st["front_bias"][r_idx] * 0.95)
                paint(rgb, r_idx, c["apricot"], (1.0 - rv) * seg_r * b_base * st["front_bias"][r_idx] * 0.95)
        elif act == 2:
            # Slicing violet & apricot disco planes tilting cleanly through the cube!
            ang = 0.75 * t * (1.0 if block8 == 0 else -1.0)
            nx, ny, nz = float(np.cos(ang) * 0.80), 0.55, float(np.sin(ang) * 0.80)
            d = st["x"] * nx + st["y"] * ny + st["z"] * nz
            v_band = np.clip((0.26 - np.abs(d - 0.62 * np.sin(1.4 * t))) * 10.0, 0.0, 1.0)
            a_band = np.clip((0.26 - np.abs(d + 0.62 * np.sin(1.4 * t))) * 10.0, 0.0, 1.0)
            vi = np.flatnonzero(v_band > 0.02)
            ai = np.flatnonzero(a_band > 0.02)
            paint(rgb, vi, c["violet"], v_band[vi] * b_base * st["front_bias"][vi] * (0.75 + 0.65 * kick_hit))
            paint(rgb, ai, c["apricot"], a_band[ai] * b_base * st["front_bias"][ai] * (0.75 + 0.65 * st["bass"]))
        else:
            # Jackpot blaze: alternating crisp violet & apricot bars with dark spacing between them!
            s_val = np.sin(4.2 * py - 3.6 * t * st["flip"])
            v_seg = (s_val > 0.35).astype(np.float32)
            a_seg = (s_val < -0.35).astype(np.float32)
            paint(rgb, dp, c["violet"], v_seg * b_base * pbias * (0.70 + 0.65 * kick_hit))
            paint(rgb, dp, c["apricot"], a_seg * b_base * pbias * (0.65 + 0.65 * st["bass"]))
            for r_idx in (st["drop_bot"], st["drop_top"]):
                ru = st["around"][r_idx]
                w_val = np.sin(4.0 * ru + 3.0 * t)
                paint(rgb, r_idx, c["apricot"], (w_val > 0.35).astype(np.float32) * b_base * st["front_bias"][r_idx] * (0.70 + 0.60 * kick_hit))
                paint(rgb, r_idx, c["violet"], (w_val < -0.35).astype(np.float32) * b_base * st["front_bias"][r_idx] * (0.60 + 0.50 * st["bass"]))

        # Corners: crisp beat-alternating diagonal violet & apricot hits (front brightest!)
        ci = st["corners"]
        c_front = st["front_bias"][ci]
        c_alt = ((st["x"][ci] * st["y"][ci] > 0) == bool(st["beat_n"] % 2))
        paint(rgb, ci, c["violet"], c_alt.astype(np.float32) * b_base * c_front * (0.35 + 0.85 * kick_hit))
        paint(rgb, ci, c["apricot"], (~c_alt).astype(np.float32) * b_base * c_front * (0.25 + 0.80 * snap_hit))

        # Off-beat hat warm peach-gold disco glitter on outer strips
        if ear.air > 0.25 and go > 0.2:
            oi = st["outer_idx"]
            ticks = ((st["grain"][oi] + 0.43 * int(t * 4)) % 1.0) < 0.055 * ear.air
            paint(rgb, oi, c["peach"], ticks.astype(np.float32) * blaze * go * 0.90)

    rgb *= s.light

    # =========================================================================
    # 3. THE SILVER METER DISC & ONE RED INDEX MARK (Crisp jewel at the cube's waist!)
    # =========================================================================
    dp = st["disc_posts"]
    da = st["disc_ang"]
    dy = st["disc_y"]
    rim = np.clip((0.16 - np.abs(dy)) * 14.0, 0.0, 1.0)
    mill = 0.75 + 0.25 * np.sin(8.0 * da - 4.0 * st["disc_pos"])
    disc_w = alive * s.hero_light * (0.90 + 0.35 * blaze + 0.40 * st["slot_clink"])
    stamp_over(rgb, dp, c["silver"], rim * mill * disc_w * st["front_bias"][dp])

    # THE ONE CRIMSON RED MARK orbiting around the silver disc!
    d_ang = np.abs(((da - st["disc_pos"] + np.pi) % TAU) - np.pi)
    mark_width = 0.55 + 0.45 * blaze
    red_on_posts = rim * np.clip(1.0 - d_ang / mark_width, 0.0, 1.0)
    if s.drops >= 2 and blaze > 0.5:
        d_ang2 = np.abs(((da - st["disc_pos"]) % TAU) - np.pi)
        red_on_posts = np.maximum(red_on_posts, rim * np.clip(1.0 - d_ang2 / mark_width, 0.0, 1.0))
    stamp_over(rgb, dp, c["mark"], red_on_posts * alive * s.hero_light * 1.50)

    # Edge-on front bezel readout for the red mark sweeping across the front!
    if np.sin(st["disc_pos"]) > -0.15:
        mark_x = float(np.cos(st["disc_pos"])) * 0.95
        fb = st["front_bot"]
        bx = st["x"][fb]
        front_mark = np.clip((0.22 + 0.10 * blaze - np.abs(bx - mark_x)) * 10.0, 0.0, 1.0)
        front_vis = float(np.clip((np.sin(st["disc_pos"]) + 0.15) * 2.5, 0.0, 1.0))
        stamp_over(rgb, fb, c["mark"], front_mark * front_vis * alive * s.hero_light * 1.40)

    # =========================================================================
    # 4. FALLING COINS & HERO CHIMES (drawn bright on top!)
    # =========================================================================
    for post_id, cy, _vy, is_jp in st["coins"]:
        idx, post_y, _post_w = st["posts"][post_id]
        dy_c = post_y - cy
        coin_body = np.clip((0.14 - np.abs(dy_c)) * 14.0, 0.0, 1.0)
        coin_tail = np.clip(1.0 - dy_c / 0.34, 0.0, 1.0) * (dy_c > 0.04) * 0.55
        cw = alive * s.hero_light * (1.25 if post_id in (0, 1) else 0.90) * (1.15 if is_jp else 1.0)
        stamp_over(rgb, idx, c["peach"], coin_body * cw)
        paint(rgb, idx, c["apricot"], coin_tail * cw)

    if st["voice"] > 0.14:
        ft = st["front_top"]
        fx = st["x"][ft]
        chime_x = float(np.sin(1.7 * t)) * 0.78
        chime = np.clip((0.32 - np.abs(fx - chime_x)) * 8.0, 0.0, 1.0)
        stamp_over(rgb, ft, c["peach"] if blaze > 0.4 else c["apricot"], chime * st["voice"] * alive * s.hero_light * 1.15)

    f.light("coin", c["apricot"], 0.25 + 0.75 * max(blaze, st["slot_clink"]))
    f.light("drain", c["brown"], 0.25 + 0.75 * (1.0 - credit))
