"""Pick a card. From a front bottom corner a bold fan of thin royal-blue cards spreads all the
way across the front face with dark gaps between each card; on Lisa J's vocal one card slides
out of the fan and turns over as a blazing coral heart edged in ivory. While the beat rolls,
kicks cut bold blue stacks up the posts, snares riffle ivory edges across the rails, and every
phrase the pack snaps shut, riffle-shuffles across the front rail, cuts, and fans open from
the opposite corner — and the coral heart comes out again. Before a drop the deck gathers
tight into one corner on the lone heart. At the drop the whole pack springs in a rapid
parabolic arc from post to post across the cube, and every flying card in the air is that
same coral heart, flipping into waterfalls, spinning rings, and crossing springs."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "You're The One - Rameses B Remix",
    "artist": "Slim Tim, Lisa J",
    "bpm": 170.0,
    "seconds": 319,
}
SWATCHES = {
    "back": "#1866ff",
    "navy": "#0c34a8",
    "heart": "#ff244c",
    "coral": "#ff6a45",
    "card": "#fff3eb",
}
KNOBS = {
    "fan": Knob(1.0, 0.3, 1.8),
    "trick": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "spring": Pad("fire", "heart"),
    "force": Pad("hold", "coral"),
}


def _add(rgb, idx, col, mask):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)[:, None]
        if idx is None:
            rgb[lit] += w * col
        else:
            rgb[idx[lit]] += w * col


def _paint(rgb, idx, col, mask, cut=0.88):
    lit = np.flatnonzero(mask > 0.01)
    if lit.size:
        w = np.clip(mask[lit], 0.0, 1.4).astype(np.float32)[:, None]
        k = lit if idx is None else idx[lit]
        rgb[k] *= (1.0 - np.clip(w * cut, 0.0, 0.96))
        rgb[k] += w * col


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    front = np.flatnonzero(nz > 0.72)
    back = np.flatnonzero(nz < -0.72)
    depth = np.flatnonzero(np.abs(nz) <= 0.72)
    posts = np.flatnonzero(cube.posts)
    f_posts = np.flatnonzero(cube.posts & (nz > 0.72))
    f_rails = np.flatnonzero(cube.rails & (nz > 0.72))
    f_floor = np.flatnonzero(cube.rails & (nz > 0.72) & (ny < -0.72))
    diags = np.flatnonzero(cube.diagonals)
    f_diags = np.flatnonzero(cube.diagonals & (nz > 0.5))

    fx, fy = x[front], y[front]
    ang_l = np.arctan2(np.maximum(0.0, fy + 1.32), np.maximum(0.0, fx + 1.32)).astype(np.float32)
    rad_l = np.hypot(fx + 1.32, fy + 1.32).astype(np.float32)
    ang_r = np.arctan2(np.maximum(0.0, fy + 1.32), np.maximum(0.0, 1.32 - fx)).astype(np.float32)
    rad_r = np.hypot(1.32 - fx, fy + 1.32).astype(np.float32)

    def _arch_u(px, py):
        on_top = py > 1.05
        on_left = (px < -1.05) & (~on_top)
        on_right = (px > 1.05) & (~on_top)
        u = np.full(px.shape, -1.0, np.float32)
        u[on_left] = (py[on_left] + 1.3) / 2.6
        u[on_top] = 1.0 + (px[on_top] + 1.3) / 2.6
        u[on_right] = 2.0 + (1.3 - py[on_right]) / 2.6
        return u

    return {
        "hero": Hero("voice", 360, 1300),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "back": back,
        "depth": depth,
        "ang_l": ang_l,
        "rad_l": rad_l,
        "ang_r": ang_r,
        "rad_r": rad_r,
        "f_arch": _arch_u(x[front], y[front]),
        "b_arch": _arch_u(x[back], y[back]),
        "d_z": ((nz[depth] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y": ((ny[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": (nz[posts] > 0.0).astype(np.float32),
        "f_posts": f_posts,
        "fp_y": ((ny[f_posts] + 1.0) * 0.5).astype(np.float32),
        "f_rails": f_rails,
        "fr_x": x[f_rails],
        "f_floor": f_floor,
        "ff_x": x[f_floor],
        "diags": diags,
        "f_diags": f_diags,
        "clock": 0.0,
        "side": 0,
        "fan_open": 0.72,
        "pick_out": 0.0,
        "spring_t": 99.0,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "voice": 0.0,
        "note_t": 9.0,
        "step_n": 0,
        "pad_cd": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, side=0, fan_open=0.72, pick_out=0.0,
            spring_t=99.0, kick_t=9.0, snap_t=9.0, bass=0.0,
            voice=0.0, note_t=9.0, step_n=0, pad_cd=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy + 0.12)
    fan_k = float(f.knob["fan"])
    trick_k = float(f.knob["trick"])
    st["clock"] += beats * way * trick_k
    st["pad_cd"] += f.dt

    # --- rhythm & hero tracking ---------------------------------------------------------------
    st["kick_t"] = 0.0 if ear.kick else min(9.0, st["kick_t"] + beats)
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
    else:
        st["snap_t"] = min(9.0, st["snap_t"] + beats)
    if ear.beat:
        st["step_n"] += 1
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-beats / 0.38))
    if h.note:
        st["note_t"] = 0.0
        st["pick_out"] = 1.0
    else:
        st["note_t"] = min(9.0, st["note_t"] + beats)
        st["pick_out"] *= float(np.exp(-beats / 2.2))
    note_flash = float(np.exp(-st["note_t"] / 0.55))

    # --- drop & spring pad triggers -----------------------------------------------------------
    if s.drop:
        st["spring_t"] = 0.0
        st["step_n"] = 0
    if f.pad["spring"].pressed and st["pad_cd"] > 0.45:
        st["spring_t"] = 0.0
        st["pad_cd"] = 0.0
    st["spring_t"] = min(99.0, st["spring_t"] + beats)

    raging = (s.storm > 0.45 and s.drops > 0) or st["spring_t"] < 8.0
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4
    drive = s.drive
    force_all = f.pad["force"].held

    # --- build tightening before drop: pack closes tight onto one corner! ---------------------
    pre_drop = 0.0
    if s.togo < 13.0 and s.since > 16.0:
        pre_drop = float(np.clip((13.0 - s.togo) / 11.5, 0.0, 1.0))
    elif not raging and ear.lift > 0.48 and s.calm < 4.0:
        pre_drop = float(np.clip((ear.lift - 0.48) * 0.85, 0.0, 0.55))
    build_scale = 1.0 - 0.72 * (pre_drop ** 1.2)

    phrase_pos = (st["clock"] % 16.0) / 16.0
    st["side"] = int(st["clock"] // 16.0) % 2
    shuffling = (not raging) and (phrase_pos > 0.80) and (pre_drop < 0.25)

    if pre_drop > 0.15:
        target_fan = 0.20 + 0.60 * (1.0 - pre_drop)
    elif shuffling:
        target_fan = 0.15
    else:
        target_fan = (0.78 + 0.22 * min(1.0, st["bass"] + 0.35 * drive)) * min(1.3, fan_k)
    st["fan_open"] += (target_fan - st["fan_open"]) * (1.0 - np.exp(-beats / 0.40))

    # ==========================================================================================
    # MODE A: PRE-DROP / VERSE / BREAKDOWN — Bold Royal-Blue Fan + Full DnB Deck Cuts + 1 Heart
    # ==========================================================================================
    if not raging:
        ang = st["ang_l"] if st["side"] == 0 else st["ang_r"]
        rad = st["rad_l"] if st["side"] == 0 else st["rad_r"]
        HALF_PI = float(np.pi * 0.5)
        pre_lvl = alive * build_scale

        if shuffling:
            # Crisp riffle-shuffle zipper across front bottom & top rails!
            shuf_p = (phrase_pos - 0.80) / 0.20
            riffle = np.sin((st["fr_x"] * 8.0 + st["clock"] * 6.5) * np.pi)
            cards_b = (riffle > 0.15).astype(np.float32) * (np.abs(st["fr_x"]) < (1.28 - 0.55 * shuf_p)).astype(np.float32)
            cards_w = (riffle < -0.50).astype(np.float32) * (np.abs(st["fr_x"]) < (1.28 - 0.55 * shuf_p)).astype(np.float32)
            _paint(rgb, st["f_rails"], c["back"], cards_b * pre_lvl * 1.0)
            _paint(rgb, st["f_rails"], c["card"], cards_w * pre_lvl * 0.85)
        else:
            # 5 bold blue-backed cards fanned all the way out to the far rails & posts!
            n_cards = 5
            spread = np.clip(st["fan_open"], 0.20, 1.0) * (HALF_PI * 0.96)
            for ci in range(n_cards):
                if ci == 2:
                    continue  # middle card is the chosen coral heart!
                c_ang = 0.03 + (ci / (n_cards - 1)) * spread
                c_rad = 3.75 * (0.72 + 0.28 * build_scale)
                blade = np.clip((0.068 - np.abs(ang - c_ang)) * 28.0, 0.0, 1.0)
                in_len = (rad <= c_rad).astype(np.float32)
                tone = c["heart"] if force_all else c["back"]
                _paint(rgb, st["front"], tone, blade * in_len * pre_lvl * 0.95, cut=0.88)
                # Crisp white card tip along the outer far frame
                tip = (rad > 2.45).astype(np.float32) * blade * in_len
                _add(rgb, st["front"], c["card"], tip * pre_lvl * 0.45)

        # Full Liquid-DnB drum presence while beat plays (keeps verses bold, blue & kinetic!)
        if drive > 0.18:
            # Kick: bold royal-blue deck cuts shooting up front posts
            if st["kick_t"] < 0.95:
                rise = 1.25 * st["kick_t"]
                band = np.clip((0.15 - np.abs(st["fp_y"] - rise)) * 20.0, 0.0, 1.0)
                fade_k = max(0.0, 1.0 - st["kick_t"] / 0.95)
                _add(rgb, st["f_posts"], c["back"], band * fade_k * drive * pre_lvl * 0.92)

            # Snare: crisp ivory card-snap shearing across front rails + corner X-lacing
            if st["snap_t"] < 0.65:
                sf = max(0.0, 1.0 - st["snap_t"] / 0.65)
                sx = st["snap_dir"] * (-1.3 + 2.8 * min(1.0, st["snap_t"] * 1.9))
                snip = np.clip((0.26 - np.abs(st["fr_x"] - sx)) * 12.0, 0.0, 1.0) * sf
                _paint(rgb, st["f_rails"], c["card"], snip * drive * pre_lvl * 0.78)
                rgb[st["f_diags"]] += c["back"] * (sf * drive * pre_lvl * 0.58)

            # Bass: crisp rolling navy deck-stack pulsing along depth rails
            d_wave = np.clip((np.cos((st["d_z"] * 3.5 - st["clock"] * 1.2) * np.pi) - 0.45) * 2.4, 0.0, 1.0)
            _add(rgb, st["depth"], c["navy"], d_wave * (0.25 + 0.75 * st["bass"]) * drive * pre_lvl * 0.75)

    # ==========================================================================================
    # MODE B: THE DROP — SPRINGING THE PACK POST-TO-POST: EVERY FLYING CARD IS THE CORAL HEART!
    # ==========================================================================================
    else:
        open_w = alive * build_scale * (1.0 + 0.45 * s.storm)
        flip_bars = 4.0 if second else 8.0
        spr_dir = 1.0 if (int(st["clock"] // flip_bars) % 2 == 0) else -1.0
        spr_speed = 2.6 * (1.25 if second else 1.0)

        # 1) Main Front Parabolic Card Spring (left post -> top rail -> right post) — ALL CORAL HEARTS!
        f_on_arch = st["f_arch"] >= 0.0
        card_freq = 3.2 * np.clip(fan_k, 0.6, 1.5)
        phase_f = (st["f_arch"] * card_freq - spr_dir * st["clock"] * spr_speed) % 1.0
        body_f = ((phase_f > 0.14) & (phase_f < 0.64) & f_on_arch).astype(np.float32)
        edge_f = ((phase_f >= 0.02) & (phase_f <= 0.14) & f_on_arch).astype(np.float32)
        _paint(rgb, st["front"], c["heart"], body_f * open_w * (1.02 + 0.25 * ear.thump), cut=0.92)
        _paint(rgb, st["front"], c["card"], edge_f * open_w * 1.10, cut=0.94)

        # Back-face matching spring
        b_on_arch = st["b_arch"] >= 0.0
        phase_b = (st["b_arch"] * card_freq + spr_dir * st["clock"] * spr_speed + 0.35) % 1.0
        body_b = ((phase_b > 0.16) & (phase_b < 0.62) & b_on_arch).astype(np.float32)
        edge_b = ((phase_b >= 0.04) & (phase_b <= 0.16) & b_on_arch).astype(np.float32)
        _paint(rgb, st["back"], c["coral"], body_b * open_w * 0.92, cut=0.90)
        _paint(rgb, st["back"], c["card"], edge_b * open_w * 0.82, cut=0.90)

        # Depth rails: leaping coral-heart cards bridging front & back on bass!
        phase_d = (st["d_z"] * 3.5 - st["clock"] * 2.1) % 1.0
        card_d = ((phase_d > 0.15) & (phase_d < 0.54)).astype(np.float32)
        _add(rgb, st["depth"], c["heart"], card_d * open_w * (0.60 + 0.50 * st["bass"]))

        if act == 1:
            wf = (st["p_y"] * 3.6 + st["clock"] * 2.8) % 1.0
            wf_card = ((wf > 0.12) & (wf < 0.54)).astype(np.float32)
            wf_rim = ((wf >= 0.0) & (wf <= 0.12)).astype(np.float32)
            _paint(rgb, st["posts"], c["coral"], wf_card * open_w * 0.95, cut=0.88)
            _paint(rgb, st["posts"], c["card"], wf_rim * open_w * 1.05, cut=0.92)
        elif act == 2 or second:
            yaw = st["clock"] * 0.36
            tilt = 0.62 + 0.34 * np.sin(st["clock"] * 0.24)
            d_ring = slab(turned(st["xyz"], yaw, tilt, 0.20), 0.16 + 0.07 * st["bass"])
            seg = (np.sin((st["x"] * 4.5 + st["y"] * 4.5 - st["clock"] * 3.2) * np.pi) > 0.05).astype(np.float32)
            _paint(rgb, None, c["heart"], inside(d_ring, 0.025) * seg * open_w * 0.98, cut=0.90)
            _paint(rgb, None, c["card"], inside(np.abs(d_ring) - 0.035, 0.015) * seg * open_w * 1.05, cut=0.92)
        elif act == 3:
            cx = (np.abs(st["fr_x"]) * 2.5 - st["clock"] * 2.6) % 1.0
            _paint(rgb, st["f_rails"], c["coral"], ((cx > 0.15) & (cx < 0.58)).astype(np.float32) * open_w * 1.05)
            _paint(rgb, st["f_rails"], c["card"], (cx <= 0.15).astype(np.float32) * open_w * 1.15)

        # Big DnB drums in drop
        if st["kick_t"] < 0.95:
            rise = 1.25 * st["kick_t"]
            band = np.clip((0.20 - np.abs(st["p_y"] - rise)) * 16.0, 0.0, 1.0)
            fade_k = max(0.0, 1.0 - st["kick_t"] / 0.95)
            _paint(rgb, st["posts"], c["coral"], band * fade_k * open_w * 1.12, cut=0.80)
        if st["snap_t"] < 0.65:
            sf = max(0.0, 1.0 - st["snap_t"] / 0.65)
            rgb[st["diags"]] += c["card"] * (sf * open_w * 1.0)

        if st["spring_t"] < 2.4:
            lead_u = 1.45 * st["spring_t"]
            burst_m = np.clip((0.45 - np.abs(st["f_arch"] - lead_u)) * 6.0, 0.0, 1.0) * f_on_arch
            b_fade = max(0.0, 1.0 - st["spring_t"] / 2.4)
            _paint(rgb, st["front"], c["card"], burst_m * b_fade * alive * 1.25, cut=0.92)

    rgb *= s.light

    # ==========================================================================================
    # HERO: THE CHOSEN CORAL HEART CARD (slid out boldly pre-drop, blazing centerpiece in drop)
    # ==========================================================================================
    hero_pow = alive * s.hero_light * (0.90 + 0.42 * max(st["voice"], note_flash))
    if not raging:
        ang = st["ang_l"] if st["side"] == 0 else st["ang_r"]
        rad = st["rad_l"] if st["side"] == 0 else st["rad_r"]
        HALF_PI = float(np.pi * 0.5)
        spread = np.clip(st["fan_open"], 0.20, 1.0) * (HALF_PI * 0.96)
        heart_ang = 0.03 + 0.50 * spread
        # Slides cleanly out along the center ray all the way to the opposite frame!
        slide = 0.45 + 0.55 * max(st["pick_out"], st["voice"])
        inner_r = 0.35 + 1.10 * slide
        outer_r = inner_r + 2.15 + 0.40 * note_flash
        blade = np.clip((0.145 - np.abs(ang - heart_ang)) * 18.0, 0.0, 1.0)
        heart_body = blade * ((rad >= inner_r) & (rad <= outer_r)).astype(np.float32)
        heart_rim = blade * (((rad >= inner_r) & (rad < inner_r + 0.22)) | ((rad > outer_r - 0.24) & (rad <= outer_r))).astype(np.float32)
        _paint(rgb, st["front"], c["heart"], heart_body * hero_pow * 1.28, cut=0.96)
        _paint(rgb, st["front"], c["card"], heart_rim * hero_pow * (0.85 + 0.45 * note_flash), cut=0.98)
    else:
        ace_x = np.sin(st["clock"] * 0.65) * 0.72
        ace_w = 0.36 + 0.24 * max(st["voice"], note_flash)
        ace_m = np.clip((ace_w - np.abs(st["fr_x"] - ace_x)) * 12.0, 0.0, 1.0)
        ace_edge = np.clip((0.08 - np.abs(np.abs(st["fr_x"] - ace_x) - ace_w * 0.85)) * 24.0, 0.0, 1.0)
        _paint(rgb, st["f_rails"], c["heart"], ace_m * hero_pow * 1.20, cut=0.92)
        _paint(rgb, st["f_rails"], c["card"], ace_edge * hero_pow * (0.85 + 0.40 * note_flash), cut=0.96)

    f.light("spring", c["heart"], 0.25 + 0.75 * float(st["spring_t"] < 2.5))
    f.light("force", c["coral"], 0.25 + 0.75 * float(force_all))
