"""The 1974 Arecibo message to a star cluster. A shallow pewter radio dish lies along the
floor rails, and out of it climb crisp rows of square binary dots in violet and white —
spelling a ladder, a helix, a stick figure and a small dish up the front posts and rails,
thinning as they reach the roof. Before a drop the transmission cuts out and the dish just
listens in the dark. At the drop the rows pour back down from the sky in an emerald green
nobody sent — answered in twin mirrored figures where the stick man has company, while
every vocal phrase sends a violet human call crossing the descending green reply."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Is Anybody Out There - Friction & K-Tee Remix",
    "artist": "BCee, S.P.Y",
    "bpm": 172.0,
    "seconds": 342,
}
SWATCHES = {
    "pewter": "#8698b4",
    "transmit": "#9c30ff",
    "bit": "#f2e6ff",
    "alien": "#0cff64",
    "answer": "#a8ffc8",
}
KNOBS = {
    "baud": Knob(1.0, 0.3, 2.2),
    "dish": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "ping": Pad("fire", "bit"),
    "reply": Pad("hold", "alien"),
}

# 16-row x 8-bit Arecibo outbound glyphs: ladder (0-3), helix (4-7), single stick man (8-11), dish (12-15)
OUTBOUND_BITS = np.array([
    [1, 0, 1, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 0, 1, 1, 0],
    [1, 0, 0, 1, 1, 0, 0, 1],
    [0, 0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],  # head
    [0, 1, 1, 1, 1, 1, 1, 0],  # arms
    [0, 0, 0, 1, 1, 0, 0, 0],  # torso
    [0, 0, 1, 0, 0, 1, 0, 0],  # legs
    [0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 1],  # dish rim
    [0, 1, 0, 0, 0, 0, 1, 0],  # dish curve
    [0, 0, 1, 1, 1, 1, 0, 0],  # dish base
], np.float32)

# Alien reply glyphs: doubled patterns — TWO stick figures side by side ("company") + richer reply!
REPLY_BITS = np.array([
    [1, 1, 0, 1, 1, 0, 1, 1],
    [0, 1, 1, 0, 0, 1, 1, 0],
    [1, 0, 1, 1, 1, 1, 0, 1],
    [1, 1, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 0, 0, 0, 1, 0],  # two heads
    [1, 1, 1, 0, 0, 1, 1, 1],  # two sets of arms
    [0, 1, 0, 1, 1, 0, 1, 0],  # two torsos + linked hands
    [1, 0, 1, 0, 0, 1, 0, 1],  # two pairs of legs
    [1, 0, 1, 1, 1, 1, 0, 1],
    [0, 1, 1, 0, 0, 1, 1, 0],
    [1, 1, 0, 1, 1, 0, 1, 1],
    [0, 0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 1, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 1, 1, 0],
    [1, 1, 0, 1, 1, 0, 1, 1],
    [1, 0, 1, 1, 1, 1, 0, 1],
], np.float32)


def paint_max(rgb, tone, much, where=None):
    """Blend up to colour without additive whiteout."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        w = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * w)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    floor = np.flatnonzero(y < -0.78)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.4))
    front_rails = np.flatnonzero((z > 0.72) & (~at.post))
    zrails = np.flatnonzero((np.abs(z) <= 0.85) & (~at.post))

    x_col = np.clip(((x + 1.0) * 4.0).astype(int), 0, 7)
    x_cell_dist = np.abs(((x + 1.0) * 4.0) % 1.0 - 0.5).astype(np.float32)
    post_col = (np.where(x > 0, 2, 0) + np.where(z > 0, 0, 4)).astype(int)
    front_w = np.where(z > 0.0, 1.12, 0.52).astype(np.float32)

    return {
        "hero": Hero("voice", 280, 1000),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "floor": floor,
        "posts": posts,
        "front_posts": front_posts,
        "front_rails": front_rails,
        "zrails": zrails,
        "x_col": x_col,
        "x_cell_dist": x_cell_dist,
        "post_col": post_col,
        "front_w": front_w,
        "clock": 0.0,
        "scroll": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "voice_glow": 0.0,
        "reply_t": 99.0,
        "wave": 0,
        "peak": 0.25,
        "quiet_b": 0.0,
        "was_break": False,
        "ping_y": 9.0,
        "call_y": 9.0,
        "call_side": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, scroll=0.0, kick=9.0, snap=9.0, bass=0.0,
            voice_glow=0.0, reply_t=99.0, wave=0, peak=0.25, quiet_b=0.0,
            was_break=False, ping_y=9.0, call_y=9.0,
        )

    baud_k = f.knob["baud"]
    dish_k = f.knob["dish"]
    reply_hold = f.pad["reply"].held
    if f.pad["ping"].pressed:
        st["ping_y"] = -1.1

    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["reply_t"] += beats
    st["voice_glow"] *= np.exp(-beats / 0.55)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if st["ping_y"] < 2.2:
        st["ping_y"] += beats * 1.65
    if st["call_y"] < 2.2:
        st["call_y"] += beats * 1.45

    if h.note:
        st["voice_glow"] = 1.0
        st["call_y"] = -1.05
        st["call_side"] = -st["call_side"]

    # Recognize when a chorus/drop has already passed (works seamlessly even when jumping into mid-track!)
    passed_chorus = 0
    if f.track and f.track.phrases:
        el = f.track.elapsed or 0.0
        passed_chorus = sum(
            p.kind == "chorus" and (not n or f.track.phrases[n - 1].kind != "chorus")
            for n, p in enumerate(f.track.phrases)
            if p.time <= el + 0.05
        )
    if passed_chorus > st["wave"]:
        st["wave"] = passed_chorus

    if s.drop:
        st["wave"] = max(1, st["wave"] + (0 if passed_chorus > st["wave"] else 1))
        st["reply_t"] = 0.0
        st["quiet_b"] = 0.0
        st["was_break"] = False
        st["peak"] = max(st["peak"], float(f.energy), 0.35)
    elif st["wave"] >= 1:
        st["peak"] = max(float(f.energy), st["peak"] * float(np.exp(-f.dt / 90.0)), 0.25)
        is_genuinely_quiet = (f.energy < 0.56 * st["peak"]) and (ear.rumble < 0.35) and (s.calm > 4.0)
        if is_genuinely_quiet:
            st["quiet_b"] += beats
            if st["quiet_b"] > 10.0:
                st["was_break"] = True
        else:
            st["quiet_b"] = max(0.0, st["quiet_b"] - beats * 2.0)
            if st["was_break"] and (f.energy > 0.72 * st["peak"] or ear.rumble > 0.45):
                st["wave"] += 1
                st["reply_t"] = 0.0
                st["was_break"] = False

    alive = 0.30 + 0.70 * min(1.0, 3.2 * f.energy)

    # Pre-drop listening hush: transmitter shuts off cleanly in the last 11 beats before drop
    listen_pre = 0.0
    if s.togo < 11.0 and s.since > 20.0:
        listen_pre = float(np.clip((11.0 - s.togo) / 9.0, 0.0, 1.0))

    # Stay in ALIEN REPLY mode across the ENTIRE loud rolling drop & second wave (from any starting point!)
    replied = (
        reply_hold
        or (
            st["wave"] >= 1
            and (not st["was_break"])
            and listen_pre < 0.42
        )
    )
    second_wave = st["wave"] >= 2
    act = (s.scene + (2 if second_wave else 0)) % 4

    eff_drive = max(s.drive, 0.75 if (replied and f.energy > 0.55 * st["peak"]) else 0.0)

    # Binary row scroll: UP (+1) when transmitting, DOWN (-1) when receiving alien reply!
    scroll_spd = (0.72 + 0.55 * eff_drive + (0.28 if replied else 0.0)) * baud_k
    st["scroll"] += beats * way * scroll_spd * (-1.0 if replied else 1.0)

    x, y, z = st["x"], st["y"], st["z"]
    fl, ps, fr_r, zr = st["floor"], st["posts"], st["front_rails"], st["zrails"]
    k_hit = float(np.exp(-st["kick"] / 0.40))
    snap_hit = float(np.exp(-st["snap"] / 0.24))

    # =====================================================================================
    # 1. THE HUGE SHALLOW PEWTER ARECIBO DISH (lies in the floor rails, listening / ringing)
    # =====================================================================================
    dish_curve = 0.55 + 0.45 * np.abs(x[fl])
    dish_front = np.where(z[fl] > 0.0, 1.0, 0.48).astype(np.float32)
    dish_ribs = np.where(np.abs((x[fl] * 3.0) % 1.0 - 0.5) < 0.34, 1.0, 0.32).astype(np.float32)
    dish_base = (0.34 + 0.42 * st["bass"] + 0.35 * k_hit * (1.0 if replied else 0.35)) * min(1.5, dish_k) * alive
    if listen_pre > 0.15:
        dish_base *= 1.0 - 0.52 * listen_pre
    paint_max(rgb, c["pewter"], dish_curve * dish_front * dish_ribs * dish_base, fl)

    if not replied:
        # =================================================================================
        # OUTBOUND 1974 TRANSMISSION: Climbing violet & white binary square dots thinning at roof
        # =================================================================================
        tx_vis = 1.0 - 0.82 * listen_pre
        if tx_vis > 0.05:
            py = y[ps]
            row_f = (py + 1.0) * 4.0 - st["scroll"]
            row_i = np.floor(row_f).astype(int) % 16
            in_dot = np.abs((row_f % 1.0) - 0.5) < (0.31 * (1.0 - 0.35 * np.clip((py - 0.35) / 0.65, 0.0, 1.0)))
            col_p = (st["post_col"][ps] + (row_i % 2)) % 8
            bit_on = OUTBOUND_BITS[row_i, col_p] * in_dot.astype(np.float32)
            thin_roof = np.clip((1.05 - py) / 0.72, 0.15, 1.0).astype(np.float32)
            post_lvl = (0.58 + 0.45 * eff_drive + 0.35 * k_hit) * st["front_w"][ps] * thin_roof * alive * tx_vis
            paint_max(rgb, c["transmit"], bit_on * post_lvl, ps)
            is_white = ((row_i % 4 == 1) | (row_i == 9)).astype(np.float32)
            paint_max(rgb, c["bit"], bit_on * is_white * (0.65 + 0.45 * st["voice_glow"]) * st["front_w"][ps] * thin_roof * alive * tx_vis, ps)

            for rail_mask, r_off, fade_r in ((y[fr_r] < 0.0, 0, 1.0), (y[fr_r] > 0.0, 8, 0.45)):
                idx_r = fr_r[rail_mask]
                r_num = (int(np.floor(-st["scroll"])) + r_off) % 16
                bits_r = OUTBOUND_BITS[r_num, st["x_col"][idx_r]]
                sq = (st["x_cell_dist"][idx_r] < (0.34 if fade_r > 0.6 else 0.22)).astype(np.float32)
                r_lvl = bits_r * sq * fade_r * (0.62 + 0.42 * eff_drive) * alive * tx_vis
                paint_max(rgb, c["transmit"], r_lvl, idx_r)
                if r_num in (8, 9, 10, 11):
                    paint_max(rgb, c["bit"], r_lvl * 0.85, idx_r)
    else:
        # =================================================================================
        # ALIEN REPLY DROP: Rows pour BACK DOWN in emerald green — the stick man has company!
        # =================================================================================
        ra = alive * (0.90 + 0.22 * eff_drive)

        # Dish rings bright emerald-green on every kick as the alien signal hits the bowl!
        dish_hit = (0.55 + 0.70 * k_hit) * np.where(z[fl] > 0.0, 1.08, 0.52).astype(np.float32) * min(1.5, dish_k) * ra
        paint_max(rgb, c["alien"], dish_ribs * dish_hit, fl)

        # 1. Descending binary reply rows pouring DOWN all 4 posts from roof to dish!
        py = y[ps]
        if act == 1:
            swap = 1.0 if (ear.beats // 4) % 2 == 0 else -1.0
            is_green_side = (x[ps] * swap) >= 0.0
            dir_y = np.where(is_green_side, 1.0, -1.0)
            row_f = (py + 1.0) * 4.0 + st["scroll"] * dir_y
        elif act == 2:
            row_f = (py + 1.0) * 4.0 + st["scroll"] + st["post_col"][ps] * 0.5
        else:
            row_f = (py + 1.0) * 4.0 + st["scroll"]

        row_i = np.floor(row_f).astype(int) % 16
        dot_half_y = 0.32 + 0.07 * max(k_hit, st["bass"])
        in_dot = (np.abs((row_f % 1.0) - 0.5) < dot_half_y).astype(np.float32)
        col_p = (st["post_col"][ps] + (row_i % 2)) % 8
        bit_on = REPLY_BITS[row_i, col_p] * in_dot
        p_lvl = (0.76 + 0.42 * k_hit) * st["front_w"][ps] * ra

        if act == 1:
            g_m = is_green_side.astype(np.float32)
            paint_max(rgb, c["alien"], bit_on * g_m * p_lvl, ps)
            paint_max(rgb, c["transmit"], bit_on * (1.0 - g_m) * p_lvl, ps)
            paint_max(rgb, c["answer"], bit_on * g_m * (row_i % 4 == 1) * 0.82 * p_lvl, ps)
        else:
            paint_max(rgb, c["alien"], bit_on * p_lvl, ps)
            twin_fig = ((row_i >= 4) & (row_i <= 7)).astype(np.float32)
            paint_max(rgb, c["answer"], bit_on * twin_fig * (0.58 + 0.42 * max(k_hit, snap_hit)) * st["front_w"][ps] * ra, ps)

        # 2. Front horizontal top & bottom rails display the full 8-bit wide alien reply glyph!
        for rail_mask, r_off in ((y[fr_r] > 0.0, 0), (y[fr_r] < 0.0, 6)):
            idx_r = fr_r[rail_mask]
            r_num = (int(np.floor(st["scroll"])) + r_off) % 16
            bits_r = REPLY_BITS[r_num, st["x_col"][idx_r]]
            sq_w = 0.34 + 0.06 * st["bass"]
            sq = (st["x_cell_dist"][idx_r] < sq_w).astype(np.float32)
            r_lvl = bits_r * sq * (0.76 + 0.42 * k_hit) * ra
            paint_max(rgb, c["alien"], r_lvl, idx_r)
            if 4 <= r_num <= 7:
                paint_max(rgb, c["answer"], r_lvl * 0.85, idx_r)

        # 3. Depth rails carry crisp binary telemetry pulses linking the front & back faces
        z_f = (z[zr] + 1.0) * 3.0 + st["scroll"] * 0.8
        z_bit = REPLY_BITS[np.floor(z_f).astype(int) % 16, (np.floor(z_f).astype(int) + 2) % 8]
        z_sq = (np.abs((z_f % 1.0) - 0.5) < 0.28).astype(np.float32)
        paint_max(rgb, c["alien"], z_bit * z_sq * (0.48 + 0.42 * st["bass"]) * ra, zr)

        # 4. Snare locks a crisp horizontal mint-green parity bar across the front top/bottom rails
        if st["snap"] < 0.55:
            parity = ((st["x_col"][fr_r] + ear.beats) % 2 == 0).astype(np.float32)
            sq_s = (st["x_cell_dist"][fr_r] < 0.35).astype(np.float32)
            paint_max(rgb, c["answer"], parity * sq_s * snap_hit * 0.92 * ra, fr_r)

        # 5. Second reply wave signature (after mid-song breakdown): violet + emerald dual beacon!
        if second_wave:
            fp = st["front_posts"]
            echo_f = (y[fp] + 1.0) * 4.0 - st["scroll"] * 1.25
            echo_bit = OUTBOUND_BITS[np.floor(echo_f).astype(int) % 16, st["post_col"][fp]]
            echo_sq = (np.abs((echo_f % 1.0) - 0.5) < 0.24).astype(np.float32)
            paint_max(rgb, c["transmit"], echo_bit * echo_sq * (0.68 + 0.45 * st["voice_glow"]) * ra, fp)

        # 6. Drop arrival cascade: saturated emerald-green wave pouring down from the roof (no white clip!)
        if st["reply_t"] < 2.6:
            front_y = 1.15 - 1.15 * st["reply_t"]
            cascade = np.clip((0.34 - np.abs(y - front_y)) * 10.0, 0.0, 1.0) * np.clip((2.6 - st["reply_t"]) / 1.3, 0.0, 1.0)
            paint_max(rgb, c["alien"], cascade * st["front_w"] * 1.15 * alive)
            paint_max(rgb, c["answer"], (cascade > 0.72) * st["front_w"] * 0.75 * alive)

    # Ping pad: crisp violet-white beacon climbing from dish to roof
    if st["ping_y"] < 2.1:
        p_wave = np.clip((0.22 - np.abs(y - st["ping_y"])) * 14.0, 0.0, 1.0) * st["front_w"]
        paint_max(rgb, c["transmit"], p_wave * 0.95 * alive)
        paint_max(rgb, c["bit"], (p_wave > 0.58) * 1.05 * alive)

    rgb *= s.light

    # =====================================================================================
    # HERO: THE VOCAL CALL ("Is anybody out there?") — violet-white carrier climbing a front post!
    # =====================================================================================
    if st["call_y"] < 2.1 or st["voice_glow"] > 0.12 or h.on:
        fp = st["front_posts"]
        side_m = (x[fp] * st["call_side"]) > 0.0
        idx_c = fp[side_m]
        if idx_c.size:
            hl = max(st["voice_glow"], 0.65 * h.level) * alive * s.hero_light
            pulse = np.clip((0.34 - np.abs(y[idx_c] - st["call_y"])) * 10.0, 0.0, 1.0)
            syl = (np.abs(((y[idx_c] + 1.0) * 5.0 - st["clock"] * 1.2) % 1.0 - 0.5) < 0.34).astype(np.float32)
            v_bar = np.maximum(pulse, syl * 0.55 * h.level) * hl
            paint_max(rgb, c["transmit"], v_bar * 0.95, idx_c)
            paint_max(rgb, c["bit"], (v_bar > 0.45) * 1.10 * hl, idx_c)
