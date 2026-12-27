"""Junk mail: a narrow teal letterbox slot at head height on the front-right post spits buff, pink, and
window-faced white envelopes on every sixteenth without pause. Envelopes tumble down the post and zip
across the front rails while a striped mail heap climbs from ankles to waist along the lower frame.
Neurofunk stabs punch stark white window-envelopes through the front face, kicks slam heavy parcels
down the posts, and snares fire crisp flyers across the rails. Before a drop yellow packing tape seals
the slot and bulges under pressure; at the drop the tape bursts and mail pours from all four posts,
flooding up and down every post and overflowing the waist-high heap."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Incessant",
    "artist": "Noisia",
    "bpm": 172.0,
    "seconds": 321,
}
SWATCHES = {
    "buff": "#deb068",
    "pink": "#ff2488",
    "window": "#e8f6ff",
    "tape": "#ffe018",
    "slot": "#18e0b8",
}
KNOBS = {
    "rate": Knob(1.0, 0.3, 1.8),
    "heap": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "tape": Pad("hold", "tape"),
    "burst": Pad("fire", "pink"),
}

# Four posts: 0=front-right (main letterbox), 1=front-left, 2=back-right, 3=back-left
POST_XZ = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
SLOT_Y = 0.28  # head height in normalized y (-1..+1)


def paint(rgb, tone, much, where=None):
    """Add a single colour where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        m = much[lit].astype(np.float32)[:, None]
        if where is None:
            rgb[lit] += tone * m
        else:
            rgb[where[lit]] += tone * m


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    posts = []
    for px, pz in POST_XZ:
        idx = np.flatnonzero((np.abs(x - px) < 0.28) & (np.abs(z - pz) < 0.28))
        posts.append((idx, y[idx].astype(np.float32)))

    front_top = np.flatnonzero(cube.rails & (y > 0.72) & (z > 0.72))
    front_bot = np.flatnonzero(cube.rails & (y < -0.72) & (z > 0.72))
    side_top = np.flatnonzero(cube.rails & (y > 0.72) & (np.abs(z) < 0.72))
    side_bot = np.flatnonzero(cube.rails & (y < -0.72) & (np.abs(z) < 0.72))
    bot_rails = np.flatnonzero(cube.rails & (y < -0.72))
    top_rails = np.flatnonzero(cube.rails & (y > 0.72))
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    all_posts = np.flatnonzero(at.post)

    # Stacked mail strata: crisp horizontal envelopes with narrow dark lines between letters
    slice_y = np.floor((y + 1.05) * 9.5).astype(int)
    slice_x = np.floor((x + 1.05) * 3.8 + (z + 1.05) * 2.9).astype(int)
    slice_gap = (((y + 1.05) * 9.5) % 1.0) > 0.16
    rail_gap = (((x + 1.05) * 4.5 + (z + 1.05) * 4.5) % 1.0) > 0.16
    stack_kind = ((slice_y * 7 + slice_x * 13) & 0xFF) % 3  # 0=buff, 1=pink, 2=window

    # Heap candidates: ankles (-1.0) all the way up to waist (+0.22) across the entire lower cube
    heap_idx = np.flatnonzero(y < 0.25)
    heap_y = y[heap_idx]
    heap_x = x[heap_idx]
    heap_z = z[heap_idx]
    heap_kind = stack_kind[heap_idx]
    heap_stripe = np.where(at.post[heap_idx], slice_gap[heap_idx], rail_gap[heap_idx]).astype(np.float32)
    heap_fw_drop = np.where(heap_z > 0.55, 1.0, np.where(heap_z > -0.55, 0.76, 0.45)).astype(np.float32)
    heap_fw_pre = np.where(heap_z > 0.55, 1.0, np.where(heap_z > -0.55, 0.48, 0.0)).astype(np.float32)

    return {
        "hero": Hero("stab", 240, 700),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "posts": posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "side_top": side_top,
        "side_bot": side_bot,
        "bot_rails": bot_rails,
        "top_rails": top_rails,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "heap_idx": heap_idx,
        "heap_y": heap_y,
        "heap_x": heap_x,
        "heap_z": heap_z,
        "heap_kind": heap_kind,
        "heap_stripe": heap_stripe,
        "heap_fw_drop": heap_fw_drop,
        "heap_fw_pre": heap_fw_pre,
        # Dynamic state
        "clock": 0.0,
        "tick16": -1,
        "mail": [],         # [post_idx, y_pos, speed, kind_idx, dir_y]
        "flyers": [],       # [pos, vel, kind_idx, rail_id]  rail: 0=front_bot, 1=front_top, 2=side_top
        "heap_h": 0.22,     # 0..1 climbs from ankles to waist
        "deluge": 0.0,
        "burst": 99.0,
        "was_taped": False,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "stab_age": 9.0,
        "stab_p": 0.5,
        "stab_side": 0,
        "pre_dim": 1.0,
        "count": 0,
    }


def emit_mail(st, post_idx, kind_idx, speed=1.9, start_y=SLOT_Y, dir_y=-1.0):
    """Spit a discrete envelope out of a post slot."""
    st["mail"] = st["mail"][-35:] + [[post_idx, start_y, speed, kind_idx, dir_y]]


def emit_flyer(st, start_u, vel_u, kind_idx, rail_id=0):
    """Fire a horizontal flyer zipping across a rail."""
    st["flyers"] = st["flyers"][-17:] + [[start_u, vel_u, kind_idx, rail_id]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st["mail"].clear()
        st["flyers"].clear()
        st.update(
            clock=0.0, tick16=-1, heap_h=0.22, deluge=0.0, burst=99.0,
            was_taped=False, kick=9.0, snap=9.0, bass=0.0, stab_age=9.0,
            pre_dim=1.0, count=0,
        )

    way_dir = 0 if f.freeze else (-1 if f.reverse else 1)
    rate_k = float(f.knob["rate"])
    heap_k = float(f.knob["heap"])
    tape_pad = f.pad["tape"].held
    st["clock"] += beats * way_dir
    alive = min(1.0, 4.0 * f.energy)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["stab_age"] += beats
    if h.note:
        st["stab_age"] = 0.0
        st["stab_p"] = h.pitch
        st["stab_side"] = 1 - st["stab_side"]
    if ear.beat:
        st["count"] += 1

    raging = s.storm > 0.45 and s.drops > 0
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    pre_tape = (not raging) and (s.togo < 10.0) and (s.since > 14.0)
    taped = pre_tape or tape_pad

    if s.drop or f.pad["burst"].pressed or (st["was_taped"] and not taped and not pre_tape):
        st["burst"] = 0.0
        if s.drop:
            st["deluge"] = 1.0
        for p_i in range(4):
            emit_mail(st, p_i, p_i % 3, 2.3 * rate_k, SLOT_Y, -1.0)
            emit_mail(st, p_i, (p_i + 1) % 3, 2.0 * rate_k, SLOT_Y, 1.0)
        emit_flyer(st, 0.95, -2.5 * rate_k, 1, 1)
        emit_flyer(st, -0.95, 2.5 * rate_k, 2, 0)
    st["was_taped"] = taped
    st["burst"] += beats

    if pre_tape:
        taut = float(np.clip((10.0 - s.togo) / 9.0, 0.0, 1.0))
        want_dim = 0.68 - 0.30 * taut
    else:
        want_dim = 1.0
    st["pre_dim"] += (want_dim - st["pre_dim"]) * (1.0 - np.exp(-beats / (0.25 if want_dim < st["pre_dim"] else 0.12)))

    want_deluge = 1.0 if raging else 0.0
    st["deluge"] += (want_deluge - st["deluge"]) * (1.0 - np.exp(-beats / (0.14 if want_deluge > st["deluge"] else 2.2)))
    deluge = st["deluge"]

    # Relentless 16th-note mail emitter (every sixteenth without pause unless taped!)
    tick = int(st["clock"] * 4.0)
    if tick != st["tick16"] and alive > 0.05:
        st["tick16"] = tick
        if not taped:
            kind = (tick + (tick // 7)) % 3
            if raging:
                # Drop: envelopes shoot UP AND DOWN out of ALL FOUR POSTS + zip along rails!
                if act == 1:
                    side_p = (0, 2) if (st["count"] // 8) % 2 == 0 else (1, 3)
                    p_i = side_p[tick % 2]
                    emit_mail(st, p_i, kind, 2.3 * rate_k, SLOT_Y, -1.0)
                    emit_mail(st, side_p[1 - (tick % 2)], (kind + 1) % 3, 1.9 * rate_k, SLOT_Y, 1.0)
                    if tick % 2 == 0:
                        emit_flyer(st, 0.95 if p_i in (0, 2) else -0.95, (-2.6 if p_i in (0, 2) else 2.6) * rate_k, (kind + 2) % 3, tick % 4 == 0)
                elif act == 3:
                    diag = (0, 3) if (tick // 4) % 2 == 0 else (1, 2)
                    emit_mail(st, diag[0], kind, 2.4 * rate_k, SLOT_Y, -1.0)
                    emit_mail(st, diag[1], (kind + 1) % 3, 2.1 * rate_k, SLOT_Y, 1.0)
                    if tick % 2 == 0:
                        emit_flyer(st, 0.95 if tick % 4 == 0 else -0.95, (-2.8 if tick % 4 == 0 else 2.8) * rate_k, kind, 1)
                else:
                    # Full 4-post deluge: front posts fire every 16th, back posts weave in, spraying both up & down
                    p_front = tick % 2
                    p_back = 2 + (tick % 2)
                    emit_mail(st, p_front, kind, 2.2 * rate_k, SLOT_Y, -1.0)
                    if tick % 2 == 0:
                        emit_mail(st, 1 - p_front, (kind + 1) % 3, 1.85 * rate_k, SLOT_Y, 1.0)
                        emit_mail(st, p_back, (kind + 2) % 3, 2.0 * rate_k, SLOT_Y, -1.0 if tick % 4 == 0 else 1.0)
                    if tick % 3 == 0:
                        r_id = tick % 3
                        s_u = 0.95 if (tick // 3) % 2 == 0 else -0.95
                        emit_flyer(st, s_u, (-2.4 if s_u > 0 else 2.4) * rate_k, kind, r_id)
            else:
                # Single head-height slot on front-right post (post 0), shooting EVERY 16th!
                emit_mail(st, 0, kind, (1.65 + 0.45 * s.drive) * rate_k, SLOT_Y, -1.0)
                if tick % 2 == 0:
                    # Envelopes also kick left across the front bottom & top rails!
                    emit_flyer(st, 0.95, -(1.75 + 0.65 * s.drive) * rate_k, kind, 0 if tick % 4 == 0 else 1)

    # Advance falling/rising envelopes & flying rail mail
    new_mail = []
    landed = 0
    for item in st["mail"]:
        item[1] += item[4] * beats * item[2]
        if item[1] < -0.98 or item[1] > 1.02:
            landed += 1
        else:
            new_mail.append(item)
    st["mail"] = new_mail

    new_fly = []
    for fl in st["flyers"]:
        fl[0] += beats * fl[1]
        if -1.08 <= fl[0] <= 1.08:
            new_fly.append(fl)
    st["flyers"] = new_fly

    # Heap climbs visibly from ankles (0.20) to waist (0.95)!
    if s.calm > 12.0 and not raging:
        st["heap_h"] += (0.22 - st["heap_h"]) * (1.0 - np.exp(-beats / 8.0))
    else:
        goal_h = (0.98 if act == 2 else 0.84) if raging else 0.78
        if landed > 0 and not taped:
            st["heap_h"] = min(goal_h, st["heap_h"] + 0.014 * landed)
        elif raging:
            st["heap_h"] += (goal_h - st["heap_h"]) * (1.0 - np.exp(-beats / 4.0))

    x, y, z = st["x"], st["y"], st["z"]
    drive = s.drive
    palette = (c["buff"], c["pink"], c["window"])

    # --- 1. THE CLIMBING MAIL HEAP (ankles to waist, crisp multi-coloured envelope stack!) -------
    heap_top = -0.92 + (0.90 if not raging else 1.06) * st["heap_h"] * min(1.25, 0.68 + 0.32 * heap_k)
    heap_top += (0.06 + 0.14 * deluge) * st["bass"]
    hi = st["heap_idx"]
    hy = st["heap_y"]
    in_heap = np.clip((heap_top - hy) * 16.0, 0.0, 1.0) * st["heap_stripe"]
    if not raging:
        # Pile slopes naturally away from the front-right slot across the front floor & side ankles
        slope = np.clip(1.0 - np.maximum(0.0, 0.85 - st["heap_x"]) * 0.25, 0.55, 1.0)
        spread_w = slope * st["heap_fw_pre"]
        heap_pow = (0.44 + 0.26 * drive + 0.20 * st["bass"]) * max(alive, 0.22) * st["pre_dim"]
    else:
        spread_w = st["heap_fw_drop"]
        heap_pow = (0.72 + 0.30 * st["bass"] + 0.18 * ear.thump) * alive
    heap_m = in_heap * spread_w * heap_pow
    for k_idx, tone in enumerate(palette):
        paint(rgb, tone, heap_m * (st["heap_kind"] == k_idx), hi)

    # --- 2. THE LETTERBOX SLOTS (head height on front-right post, then ALL FOUR posts in drop!) --
    n_slots = 4 if (raging or st["burst"] < 3.0) else 1
    for p_i in range(n_slots):
        p_leds, py = st["posts"][p_i]
        is_main = p_i == 0
        w_s = 1.0 if p_i < 2 else 0.72
        slot_m = np.clip((0.11 - np.abs(py - SLOT_Y)) * 24.0, 0.0, 1.0)
        if taped and is_main:
            # Bold yellow packing tape wrapped over the slot + bulging hard on every beat!
            bulge = 0.24 + 0.14 * ear.thump + 0.12 * st["bass"]
            tape_m = np.clip((bulge - np.abs(py - SLOT_Y)) * 18.0, 0.0, 1.0)
            paint(rgb, c["tape"], tape_m * (0.78 + 0.34 * ear.thump) * max(alive, 0.35), p_leds)
            # Second diagonal packing-tape strip across the front-right top corner so it reads huge!
            ft = st["front_top"]
            tape_top = np.clip((x[ft] - 0.30) * 8.0, 0.0, 1.0)
            paint(rgb, c["tape"], tape_top * (0.52 + 0.35 * ear.thump) * max(alive, 0.35), ft)
        else:
            twitch = 0.68 + 0.32 * (st["tick16"] % 2 == 0)
            paint(rgb, c["slot"], slot_m * twitch * (0.82 + 0.28 * deluge) * max(alive, 0.25) * w_s * (1.0 if raging else st["pre_dim"]), p_leds)
            if raging and second and p_i < 2:
                top_slot = np.clip((0.095 - np.abs(py - 0.80)) * 26.0, 0.0, 1.0)
                paint(rgb, c["slot"], top_slot * 0.90 * alive, p_leds)

    # --- 3. THE TAPE BURST WAVE (yellow tape shreds flying out when the drop hits!) --------------
    if st["burst"] < 3.2:
        dist_b = np.sqrt(np.square(x - 1.0) + np.square(y - SLOT_Y) + np.square(z - 1.0))
        front_b = 0.20 + 1.45 * st["burst"]
        ring = np.clip((0.36 - np.abs(dist_b - front_b)) * 12.0, 0.0, 1.0)
        fade_b = float(np.clip((3.2 - st["burst"]) / 1.2, 0.0, 1.0))
        paint(rgb, c["tape"], ring * 1.15 * fade_b * alive * np.where(z > -0.4, 1.0, 0.65))

    # --- 4. ENVELOPES SHOOTING OUT OF THE SLOTS (discrete buff/pink/window packets!) -------------
    for p_i, my, _spd, kind, _dy in st["mail"]:
        p_leds, py = st["posts"][p_i]
        env = np.clip((0.135 - np.abs(py - my)) * 24.0, 0.0, 1.0)
        w_m = 1.0 if p_i < 2 else 0.68
        bright = (0.88 + 0.24 * deluge) * alive * w_m * (1.0 if raging else st["pre_dim"])
        paint(rgb, palette[kind], env * bright, p_leds)

    for fu, _vu, kind, rail_id in st["flyers"]:
        if rail_id == 0:
            r_idx, coord = st["front_bot"], x[st["front_bot"]]
        elif rail_id == 1:
            r_idx, coord = st["front_top"], x[st["front_top"]]
        else:
            r_idx, coord = st["side_top"], z[st["side_top"]]
        env = np.clip((0.16 - np.abs(coord - fu)) * 22.0, 0.0, 1.0)
        bright = (0.85 + 0.25 * deluge) * alive * (1.0 if raging else st["pre_dim"])
        paint(rgb, palette[kind], env * bright, r_idx)

    # --- 5. DRUMS & BASS (massive Noisia neurofunk energy whenever s.drive is high!) -------------
    go = drive * alive * st["pre_dim"]
    if go > 0.08:
        # Kick: heavy parcel blast shoots BOTH down & up from the slot height on all 4 posts in drop!
        if st["kick"] < 0.88 and not taped:
            p_idx = st["all_posts"] if raging else st["front_posts"]
            dist_slot = np.abs(y[p_idx] - SLOT_Y)
            gap = 1.65 * st["kick"] - dist_slot
            parcel = np.clip(gap * 16.0, 0.0, 1.0) * np.clip(1.0 - gap / 0.34, 0.0, 1.0)
            pw = np.where(z[p_idx] > 0.5, 1.0, 0.68).astype(np.float32)
            paint(rgb, c["pink"] if raging else c["buff"], parcel * (0.88 + 0.24 * deluge) * go * pw, p_idx)

        # Snare: razor-sharp window-white junk-mail flyer shears outward across front & side rails!
        if st["snap"] < 0.80:
            fade_sn = float(np.clip(1.0 - st["snap"] / 0.80, 0.0, 1.0))
            ft = st["front_top"]
            sp = np.abs(x[ft]) - st["snap"] * 1.55
            fly = np.clip((0.17 - np.abs(sp)) * 20.0, 0.0, 1.0) * fade_sn
            paint(rgb, c["window"], fly * (0.95 if raging else 0.78) * go, ft)
            if raging:
                fb = st["front_bot"]
                sp2 = np.abs(x[fb]) - st["snap"] * 1.55
                fly2 = np.clip((0.17 - np.abs(sp2)) * 20.0, 0.0, 1.0) * fade_sn
                paint(rgb, c["pink"], fly2 * 0.92 * go, fb)
                st_r = st["side_top"]
                sp3 = np.abs(z[st_r]) - st["snap"] * 1.55
                fly3 = np.clip((0.16 - np.abs(sp3)) * 20.0, 0.0, 1.0) * fade_sn
                paint(rgb, c["window"], fly3 * 0.72 * go, st_r)

        # Drop high-speed top sorting conveyor: discrete pink/buff/window mail packets rushing along top rails!
        if raging:
            for r_idx, coord, w_r in ((st["front_top"], x[st["front_top"]], 1.0), (st["side_top"], z[st["side_top"]], 0.68)):
                chute = (coord * 2.2 - st["clock"] * 1.55 * rate_k) % 1.0
                packet = np.clip((0.26 - np.abs(chute - 0.5)) * 16.0, 0.0, 1.0)
                tone_c = c["pink"] if act % 2 == 0 else c["buff"]
                paint(rgb, tone_c, packet * (0.64 + 0.36 * st["bass"]) * alive * w_r, r_idx)

    # Dim non-hero slightly when neurofunk stab punches, then apply Score blackout
    rgb *= (1.0 - 0.24 * h.shine * (1.0 - 0.4 * deluge)) * s.light

    # --- 6. HERO: NOISIA NEUROFUNK STAB (stark window-white envelope punch on front face!) -------
    s_env = max(h.level * 0.85 if h.on else 0.0, float(np.exp(-st["stab_age"] / 0.55)) * 0.95)
    if s_env > 0.14 and alive > 0.05 and not taped:
        fp = st["front_posts"]
        want_x = 1.0 if (st["stab_side"] == 0 or not raging) else -1.0
        on_side = (x[fp] * want_x > 0.0).astype(np.float32)
        sy = -0.25 + 1.05 * st["stab_p"]
        card = np.clip((0.24 + 0.10 * s_env - np.abs(y[fp] - sy)) * 18.0, 0.0, 1.0) * on_side
        hp = s_env * alive * s.hero_light * (0.85 + 0.22 * deluge)
        paint(rgb, c["window"], card * hp * 0.95, fp)
        if st["stab_age"] < 0.48:
            ft = st["front_top"]
            sx = want_x * (0.25 + 0.45 * st["stab_p"])
            flash_c = np.clip((0.22 - np.abs(x[ft] - sx)) * 20.0, 0.0, 1.0) * float(np.exp(-st["stab_age"] / 0.30))
            paint(rgb, c["slot"], flash_c * 0.88 * alive * s.hero_light, ft)
