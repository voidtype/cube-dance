"""A letter opener and an envelope full of night: the frame is folded shut in dull midnight paper,
nothing showing at first but one creased edge along the top front and taut corner folds. A thin silver
blade slips in at the left end and works along the crease in short pushes, one per bar, leaking warm
peach behind it, and pauses a finger short of the right corner as the build tightens.

At the drop the last tug tears it clear: the front flap drops down the front posts to the floor and a
rich peach-and-rose lit room opens behind the frame while the silver blade shivers on the right post.
Every vocal or sax hook casts a crisp amber shaft across the front posts; kicks drive warm room pulses,
snares slash the silver blade, and scenes shift every four bars from open doorway to Venetian blinds,
tilted room planes, and twin-blade mullions. The second drop opens wider in deeper rose and peach."""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "The Night", "artist": "Bellaire", "bpm": 125.22, "seconds": 187}
SWATCHES = {
    "night": "#162888",
    "crease": "#4874e8",
    "blade": "#dff0ff",
    "peach": "#ff6a14",
    "rose": "#ff0e62",
    "amber": "#ffc85c",
}
KNOBS = {
    "slit": Knob(1.0, 0.3, 1.8),
    "blade": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "tug": Pad("fire", "peach"),
    "seal": Pad("hold", "night"),
}


def paint(rgb, idx, col, amp):
    if np.ndim(amp) == 0:
        if amp > 0.01:
            rgb[idx] += np.float32(amp) * col
        return
    j = np.flatnonzero(amp > 0.01)
    if j.size:
        rgb[idx[j]] += amp[j, None].astype(np.float32) * col


def paint_max(rgb, idx, col, amp):
    if np.ndim(amp) == 0:
        if amp > 0.01:
            rgb[idx] = np.maximum(rgb[idx], np.float32(amp) * col)
        return
    j = np.flatnonzero(amp > 0.01)
    if j.size:
        rgb[idx[j]] = np.maximum(rgb[idx[j]], amp[j, None].astype(np.float32) * col)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    top_front = np.flatnonzero((y > 0.82) & (z > 0.82))
    bot_front = np.flatnonzero((y < -0.82) & (z > 0.82))
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    back_posts = np.flatnonzero(at.post & (z < -0.72))
    back_top = np.flatnonzero((y > 0.82) & (z < -0.82))
    back_bot = np.flatnonzero((y < -0.82) & (z < -0.82))
    side_rails = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82))
    right_post = np.flatnonzero(at.post & (z > 0.72) & (x > 0.72))
    left_post = np.flatnonzero(at.post & (z > 0.72) & (x < -0.72))
    floor_all = np.flatnonzero(y < -0.82)
    ceil_all = np.flatnonzero(y > 0.82)
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.5))
    front_corners = np.flatnonzero(at.corner & (z > 0.5))

    return {
        "hero": Hero("voice", 300, 1350),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "top_front": top_front,
        "bot_front": bot_front,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "back_top": back_top,
        "back_bot": back_bot,
        "side_rails": side_rails,
        "right_post": right_post,
        "left_post": left_post,
        "floor_all": floor_all,
        "ceil_all": ceil_all,
        "diag_front": diag_front,
        "front_corners": front_corners,
        "clock": 0.0,
        "push_pos": -0.86,
        "push_goal": -0.86,
        "bar_count": 0,
        "drop_beat": 0,
        "shiver": 0.0,
        "flap": 0.0,
        "open": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "snap_side": 1,
        "bass": 0.0,
        "note_age": 9.0,
        "note_y": 0.15,
        "note_side": 1,
        "tug_age": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st.update(
            clock=0.0,
            push_pos=-0.86,
            push_goal=-0.86,
            bar_count=0,
            drop_beat=0,
            shiver=0.0,
            flap=0.0,
            open=0.0,
            kick_age=9.0,
            snap_age=9.0,
            bass=0.0,
            note_age=9.0,
            tug_age=9.0,
        )

    alive = min(1.0, 0.18 + 3.2 * f.energy)
    st["clock"] += beats * way
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    if ear.snap:
        st["snap_age"] = 0.0
        st["snap_side"] *= -1
    else:
        st["snap_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.12 if ear.rumble > st["bass"] else 0.35)))
    st["note_age"] += beats
    if h.note:
        st["note_age"] = 0.0
        st["note_y"] = -0.70 + 1.40 * h.pitch
        st["note_side"] *= -1

    k_slit = float(f.knob["slit"])
    k_blade = float(f.knob["blade"])
    sealed = bool(f.pad["seal"].held)

    if f.pad["tug"].pressed:
        st["tug_age"] = 0.0
        st["shiver"] = 1.0
    else:
        st["tug_age"] += beats

    raging = (s.storm > 0.52 and s.drops > 0) and not sealed
    tug_open = float(np.clip(1.0 - st["tug_age"] / 3.5, 0.0, 1.0))

    if s.drop:
        st["open"] = 1.0
        st["flap"] = 0.0
        st["shiver"] = 1.0
        st["push_pos"] = 0.98
        st["push_goal"] = 0.98
        st["drop_beat"] = ear.beats

    goal_open = 1.0 if raging else 0.0
    st["open"] += (goal_open - st["open"]) * (1.0 - np.exp(-beats / (0.35 if goal_open > st["open"] else 2.2)))
    opened = max(st["open"], 0.65 * tug_open)
    if raging:
        st["flap"] = min(1.0, st["flap"] + beats / 2.2)
    else:
        st["flap"] *= np.exp(-beats / 1.5)
    st["shiver"] *= np.exp(-beats / 3.5)

    togo = s.togo
    building = (not raging) and (togo < 8.5) and (s.since > 10.0)
    hold_env = float(np.clip((togo - 0.5) / 7.5, 0.25, 1.0)) if building else 1.0

    if not raging:
        if ear.beat:
            st["bar_count"] += 1
        if building:
            st["push_goal"] = 0.78 - 0.24 * float(np.clip(togo / 8.0, 0.0, 1.0))
        else:
            step = (st["bar_count"] // 4) % 8
            st["push_goal"] = -0.82 + 1.58 * (step / 7.0)
        st["push_pos"] += (st["push_goal"] - st["push_pos"]) * (1.0 - np.exp(-beats / 0.20))

    x, y, z = st["x"], st["y"], st["z"]
    kick_env = float(np.exp(-st["kick_age"] / 0.42))
    snap_env = float(np.exp(-st["snap_age"] / 0.32))
    bass = float(st["bass"])
    go = float(s.drive)
    # Scene advances every 16 beats (4 bars) and offsets by drop count for clear contrast
    act = ((ear.beats - st["drop_beat"]) // 16 + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # =========================================================================
    # 1. FOLDED ENVELOPE (midnight paper + slit + silver blade) when shut
    # =========================================================================
    shut = 1.0 - opened
    if shut > 0.02:
        bx = st["push_pos"]
        # Top-front creased edge: midnight-crease ahead of blade, warm peach slit behind
        i = st["top_front"]
        unopened = (x[i] > bx + 0.04).astype(np.float32)
        slit_zone = np.clip((bx - 0.03 - x[i]) * 14.0, 0.0, 1.0)
        paint(rgb, i, c["crease"], unopened * (0.50 + 0.35 * kick_env * go) * shut * alive * hold_env)

        slit_w = 0.55 + 0.45 * min(1.3, k_slit)
        paint(rgb, i, c["peach"], slit_zone * (0.48 + 0.48 * kick_env * go + 0.25 * bass) * shut * alive * slit_w * (0.72 + 0.28 * hold_env))
        tip_leak = np.exp(-np.square((x[i] - (bx - 0.12)) / 0.11)) * (x[i] <= bx) * shut * alive * slit_w
        paint_max(rgb, i, c["amber"], tip_leak * (0.55 + 0.45 * kick_env))

        # Envelope pocket corners & rhythmic folds (stark in intro, crisp moving bars on groove)
        i_fc = st["front_corners"]
        paint(rgb, i_fc, c["night"], 0.42 * shut * alive * hold_env)

        if go > 0.35:
            # Kick drops a crisp midnight-blue crease bar down the front posts (leaves dark gaps)
            i_fp = st["front_posts"]
            bar_y = 0.85 - 1.70 * min(1.0, st["kick_age"] * 1.45)
            crease_bar = np.clip((0.26 - np.abs(y[i_fp] - bar_y)) * 10.0, 0.0, 1.0)
            paint(rgb, i_fp, c["crease"], crease_bar * (0.40 + 0.55 * kick_env) * go * shut * alive * hold_env)
            # Peach leak spills partway down left front post as blade opens further
            if bx > -0.60:
                i_lp = st["left_post"]
                reach = 0.22 + 0.38 * ((bx + 0.60) / 1.4) * min(1.3, k_slit)
                leak_p = np.clip((y[i_lp] - (1.0 - 2.0 * reach)) * 6.0, 0.0, 1.0)
                paint_max(rgb, i_lp, c["peach"], leak_p * (0.40 + 0.50 * bass) * go * shut * alive * (0.45 + 0.55 * hold_env))

            # Bottom-front seam: split bass wings with dark centre gap
            if not building:
                i_bf = st["bot_front"]
                wing = (np.abs(x[i_bf]) > 0.48 - 0.25 * bass).astype(np.float32)
                paint(rgb, i_bf, c["night"], wing * (0.45 + 0.55 * bass) * go * shut * alive)

        # Snare glints crisply on one front corner diagonal
        if snap_env > 0.06 and go > 0.3:
            i_df = st["diag_front"]
            side_m = ((x[i_df] * st["snap_side"]) > 0).astype(np.float32)
            paint_max(rgb, i_df, c["blade"], side_m * snap_env * go * shut * alive * 0.95 * k_blade)

        # Silver letter-opener blade on top-front crease (trembles just short of right corner)
        i = st["top_front"]
        tremble = 0.032 * np.sin(st["clock"] * 22.0) if building else 0.0
        b_len = 0.16 * k_blade
        blade_shape = np.clip((b_len - np.abs(x[i] - (bx + tremble))) * 24.0, 0.0, 1.0)
        paint_max(rgb, i, c["blade"], blade_shape * (0.95 + 0.25 * kick_env) * shut * alive)

    # =========================================================================
    # 2. THE OPEN ROOM & FALLING FLAP (drop + chorus / raging)
    # =========================================================================
    if opened > 0.02:
        fresh = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0
        drop_boost = (1.14 if second else 1.0) * (1.0 + 0.20 * fresh)
        room_s = opened * alive * min(1.35, 0.55 + 0.45 * k_slit) * drop_boost

        # --- Falling front flap over first 2.2 beats of drop ---
        if s.drops > 0 and s.since < 2.6:
            ang = min(1.0, st["flap"]) * (np.pi * 0.52)
            q = turned(st["xyz"], 0.0, ang, 0.0, at=(0.0, -1.3, 1.3))
            flap_sheet = inside(slab(q, 0.14), 0.025) * (z > -0.15)
            flap_fade = float(np.clip(1.0 - s.since / 2.6, 0.0, 1.0))
            j = np.flatnonzero(flap_sheet > 0.02)
            if j.size:
                rgb[j] = np.maximum(rgb[j], (flap_sheet[j] * flap_fade * 1.15)[:, None] * (0.50 * c["crease"] + 0.50 * c["peach"]))

        # --- Four distinct architectural room scenes (saturated peach & rose with real dark gaps) ---
        if act == 0 or s.since < 6.0:
            # Scene 0: Open doorway — back posts & back top glow deep rose (lit room behind),
            # front posts rise in rich peach from the floor on each kick, bottom-front holds the fallen crease.
            i_bp = st["back_posts"]
            room_h = (np.abs(y[i_bp]) < 0.72).astype(np.float32)
            paint(rgb, i_bp, c["rose"], room_h * (0.50 + 0.55 * bass) * room_s)
            i_bt = st["back_top"]
            paint(rgb, i_bt, c["peach"], (np.abs(x[i_bt]) < 0.65).astype(np.float32) * (0.45 + 0.45 * kick_env) * room_s * 0.85)

            # Front posts: rising warm peach doorway glow (upper 25% stays dark for crisp contrast!)
            i_fp = st["front_posts"]
            rise_top = -0.10 + 0.85 * (0.45 + 0.55 * kick_env)
            jamb = np.clip((rise_top - y[i_fp]) * 6.0, 0.0, 1.0) * (y[i_fp] > -0.88)
            paint(rgb, i_fp, c["peach"], jamb * (0.52 + 0.52 * kick_env) * room_s)
            # Deep rose foot at bottom of front posts
            foot = (y[i_fp] < -0.25).astype(np.float32)
            paint_max(rgb, i_fp, c["rose"], foot * (0.40 + 0.50 * bass) * room_s * 0.85)

            # Top-front open lip (centre warm peach window) & bottom-front fallen midnight/rose flap
            i_tf = st["top_front"]
            paint(rgb, i_tf, c["peach"], (np.abs(x[i_tf]) < 0.62).astype(np.float32) * (0.42 + 0.52 * kick_env) * room_s)
            i_bf = st["bot_front"]
            paint(rgb, i_bf, c["rose"], (np.abs(x[i_bf]) < 0.68).astype(np.float32) * (0.45 + 0.50 * bass) * room_s)
            paint(rgb, i_bf, c["crease"], (np.abs(x[i_bf]) >= 0.72).astype(np.float32) * 0.55 * room_s)

        elif act == 1:
            # Scene 1: Venetian blinds — crisp dark-separated slats of saturated peach and rose
            slat_p = st["clock"] * 0.45
            for idx, col_s, w_d in ((st["front_posts"], c["peach"], 1.0), (st["back_posts"], c["rose"], 0.82)):
                u = (y[idx] * 2.2 + 0.25 * x[idx] - slat_p) % 1.0
                slat = (u < 0.34).astype(np.float32)
                paint(rgb, idx, col_s, slat * (0.58 + 0.50 * kick_env) * room_s * w_d)
            # Alternating rose blinds on front top & bottom rails (35% on, 65% dark)
            for idx, col_r, off in ((st["top_front"], c["rose"], 0.0), (st["bot_front"], c["peach"], 0.5)):
                u = (x[idx] * 1.6 + slat_p * 0.6 + off) % 1.0
                band = (u < 0.34).astype(np.float32)
                paint(rgb, idx, col_r, band * (0.55 + 0.50 * max(kick_env, bass)) * room_s)
            # Side depth rails sweep back-to-front on the kick
            i_sr = st["side_rails"]
            k_wave = np.clip((0.26 - np.abs(z[i_sr] - (1.0 - 2.0 * min(1.0, st["kick_age"] * 1.4)))) * 8.0, 0.0, 1.0)
            paint(rgb, i_sr, c["rose"], k_wave * kick_env * room_s * 0.90)

        elif act == 2:
            # Scene 2: Two crisp turning light-sheets cutting through the cube (real darkness everywhere else!)
            yaw = st["clock"] * 0.28
            tilt = 0.58 + 0.32 * np.sin(st["clock"] * 0.36)
            q1 = turned(st["xyz"], yaw, tilt, 0.14)
            q2 = turned(st["xyz"], yaw + np.pi * 0.5, -tilt, -0.14)
            sheet1 = inside(slab(q1, 0.17 + 0.08 * kick_env), 0.025)
            sheet2 = inside(slab(q2, 0.15 + 0.07 * bass), 0.025)
            front_w = np.where(z > 0.0, 1.0, 0.62).astype(np.float32)
            j1 = np.flatnonzero(sheet1 > 0.02)
            if j1.size:
                rgb[j1] = np.maximum(rgb[j1], (sheet1[j1] * front_w[j1] * (0.65 + 0.45 * kick_env) * room_s)[:, None] * c["peach"])
            j2 = np.flatnonzero(sheet2 > 0.02)
            if j2.size:
                rgb[j2] = np.maximum(rgb[j2], (sheet2[j2] * front_w[j2] * (0.55 + 0.50 * bass) * room_s)[:, None] * c["rose"])
            # Front bottom corners anchor the rose glow
            i_bf = st["bot_front"]
            paint(rgb, i_bf, c["rose"], (np.abs(x[i_bf]) > 0.58).astype(np.float32) * (0.45 + 0.45 * bass) * room_s)

        else:
            # Scene 3: Architectural window mullions — crisp dark transom splits upper peach from lower rose
            for idx, w_d in ((st["front_posts"], 1.0), (st["back_posts"], 0.72)):
                upper = (y[idx] > 0.18).astype(np.float32)
                lower = (y[idx] < -0.18).astype(np.float32)
                paint(rgb, idx, c["peach"], upper * (0.50 + 0.55 * kick_env) * room_s * w_d)
                paint(rgb, idx, c["rose"], lower * (0.45 + 0.55 * bass) * room_s * w_d)
            # Expanding kick ring on floor & ceiling (sharp thin ring, not a wash)
            for idx, col_m in ((st["floor_all"], c["rose"]), (st["ceil_all"], c["peach"])):
                dist = np.hypot(x[idx], z[idx]) * 0.70
                ring = np.clip((0.18 - np.abs(dist - min(1.0, st["kick_age"] * 1.45))) * 10.0, 0.0, 1.0)
                front_b = np.where(z[idx] > 0.0, 1.0, 0.55).astype(np.float32)
                paint(rgb, idx, col_m, ring * (0.45 + 0.65 * kick_env) * front_b * room_s)

        # --- Shivering silver blade stuck in the front post (twin blades on drop 2!) ---
        shiv = max(st["shiver"], 0.50 * snap_env, 0.25)
        blade_posts = [st["right_post"]] if not second else [st["right_post"], st["left_post"]]
        for p_idx in blade_posts:
            wob = 0.08 * shiv * np.sin(st["clock"] * 24.0 * k_blade)
            b_hit = np.clip((0.24 * k_blade - np.abs(y[p_idx] - (0.58 + wob))) * 16.0, 0.0, 1.0)
            paint_max(rgb, p_idx, c["blade"], b_hit * (0.68 + 0.45 * max(st["shiver"], snap_env)) * opened * alive)

        # --- Snare / clap slashes the silver blade across the top-front rail ---
        if snap_env > 0.06:
            i_tf = st["top_front"]
            slash_x = st["snap_side"] * (1.0 - 2.0 * min(1.0, st["snap_age"] * 2.2))
            slash = np.clip((0.22 * k_blade - np.abs(x[i_tf] - slash_x)) * 14.0, 0.0, 1.0)
            paint_max(rgb, i_tf, c["blade"], slash * snap_env * opened * alive * 1.10)
            i_df = st["diag_front"]
            side_d = ((x[i_df] * st["snap_side"]) > 0).astype(np.float32)
            paint_max(rgb, i_df, c["amber"], side_d * snap_env * opened * alive * 0.85)

    rgb *= s.light

    # =========================================================================
    # 3. THE HERO (Bellaire's warm sax / vocal / synth hook) — crisp amber shaft
    # =========================================================================
    note_env = float(max(h.level * (1.0 if h.on else 0.3), np.exp(-st["note_age"] / 0.48) * (st["note_age"] < 2.0)))
    if note_env > 0.06:
        hero_amp = note_env * alive * s.hero_light * (0.78 + 0.30 * opened)
        i_fp = st["front_posts"]
        target_y = st["note_y"] + 0.16 * st["note_side"] * x[i_fp]
        shaft = np.clip((0.18 - np.abs(y[i_fp] - target_y)) * 16.0, 0.0, 1.0)
        rgb[i_fp] *= (1.0 - 0.65 * shaft * min(1.0, hero_amp))[:, None]
        paint_max(rgb, i_fp, c["amber"], shaft * hero_amp * 1.15)

        i_tf = st["top_front"]
        cx = st["push_pos"] if shut > 0.5 else st["note_side"] * (0.55 * (h.pitch - 0.5))
        gleam = np.clip((0.22 - np.abs(x[i_tf] - cx)) * 14.0, 0.0, 1.0)
        paint_max(rgb, i_tf, c["amber"], gleam * hero_amp * 0.95)
