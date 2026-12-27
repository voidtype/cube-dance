"""The ladies' at one in the morning: four tall cubicle doors in hard bubblegum pink stand on the four
posts of the cube, each with a bright gap of fluorescent white tile light underneath where a pair of
heels shuffles in rhythm, and one small lock dial at mid-height (red for engaged, neon green for free).
The dials flick over on the claps, never all alike, while vocals bang from inside a locked stall.

In the last four beats before a drop all four lock dials flick green in sequence — clack, clack, clack,
clack. At the drop the doors fly open, cool tile light and bubblegum-pink vanity bulbs burst across the
front, and a dozen pairs of bright gold heels stamp out across the floor in step on every kick. Scenes
evolve from open stalls to vanity-mirror chases, 3D swinging cubicle doors, and full 1am takeover."""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Yeah The Girls", "artist": "FISHER", "bpm": 126.0, "seconds": 381}
SWATCHES = {
    "pink": "#ff24a4",
    "tile": "#d6f6ff",
    "engaged": "#ff1414",
    "free": "#00ff58",
    "heel": "#ffe838",
}
KNOBS = {
    "heels": Knob(1.0, 0.3, 1.8),
    "doors": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "clack": Pad("fire", "free"),
    "bang": Pad("fire", "engaged"),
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

    # Four tall cubicle posts: 0=front-left, 1=front-right, 2=back-left, 3=back-right
    post_specs = [
        (x < -0.72) & (z > 0.72),
        (x > 0.72) & (z > 0.72),
        (x < -0.72) & (z < -0.72),
        (x > 0.72) & (z < -0.72),
    ]
    doors = []
    dials = []
    gaps = []
    for mask in post_specs:
        # Door panel: tall bubblegum-pink leaf with clean dark bezel around the lock dial (y in [-0.14, 0.14])
        # and white tile gap underneath (y < -0.60)
        door_idx = np.flatnonzero(at.post & mask & (y > -0.56) & (y < 0.86) & (np.abs(y) > 0.14))
        dial_idx = np.flatnonzero(at.post & mask & (np.abs(y) <= 0.10))
        gap_idx = np.flatnonzero(at.post & mask & (y <= -0.60))
        doors.append(door_idx)
        dials.append(dial_idx)
        gaps.append(gap_idx)

    front_posts = np.flatnonzero(at.post & (z > 0.72))
    back_posts = np.flatnonzero(at.post & (z < -0.72))
    top_front = np.flatnonzero((y > 0.82) & (z > 0.82))
    bot_front = np.flatnonzero((y < -0.82) & (z > 0.82))
    floor_all = np.flatnonzero(y < -0.82)
    ceil_all = np.flatnonzero(y > 0.82)
    side_top = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82) & (y > 0.0))
    side_bot = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82) & (y <= 0.0))
    top_corners = np.flatnonzero(at.corner & (y > 0.7))
    bot_corners = np.flatnonzero(at.corner & (y < -0.7))
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.5))

    return {
        "hero": Hero("voice", 280, 1000),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "doors": doors,
        "dials": dials,
        "gaps": gaps,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "top_front": top_front,
        "bot_front": bot_front,
        "floor_all": floor_all,
        "ceil_all": ceil_all,
        "side_top": side_top,
        "side_bot": side_bot,
        "top_corners": top_corners,
        "bot_corners": bot_corners,
        "diag_front": diag_front,
        "clock": 0.0,
        # Lock states: False = engaged (red), True = free (green). Never all alike before drop!
        "free": np.array([False, True, True, False], dtype=bool),
        "bang_door": 0,
        "bang_age": 9.0,
        "door_swing": 0.0,
        "open": 0.0,
        "clack_age": 9.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "snap_side": 1,
        "bass": 0.0,
        "note_age": 9.0,
        "note_side": 1,
        "drop_beat": 0,
        "flick_idx": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["free"][:] = [False, True, True, False]
        st.update(
            clock=0.0,
            bang_age=9.0,
            door_swing=0.0,
            open=0.0,
            clack_age=9.0,
            kick_age=9.0,
            snap_age=9.0,
            bass=0.0,
            note_age=9.0,
            drop_beat=0,
        )

    alive = min(1.0, 0.18 + 3.2 * f.energy)
    k_heels = float(f.knob["heels"])
    k_doors = float(f.knob["doors"])

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    st["bang_age"] += beats
    st["clack_age"] += beats
    st["note_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.12 if ear.rumble > st["bass"] else 0.35)))

    if ear.snap:
        st["snap_age"] = 0.0
        st["snap_side"] *= -1
        # Flick one lock dial over on the clap, ensuring never all alike when shut!
        idx = st["flick_idx"] % 4
        st["flick_idx"] += 1
        st["free"][idx] = not st["free"][idx]
        if np.all(st["free"]) or not np.any(st["free"]):
            st["free"][(idx + 2) % 4] = not st["free"][idx]
    else:
        st["snap_age"] += beats

    if h.note:
        st["note_age"] = 0.0
        st["note_side"] *= -1
        # Somebody bangs from inside an engaged stall!
        engaged = np.flatnonzero(~st["free"])
        st["bang_door"] = int(engaged[st["flick_idx"] % len(engaged)]) if len(engaged) else (st["flick_idx"] % 2)
        st["bang_age"] = 0.0

    if f.pad["bang"].pressed:
        st["bang_door"] = st["flick_idx"] % 2  # bang on a front door so crowd sees it!
        st["flick_idx"] += 1
        st["bang_age"] = 0.0
        st["free"][st["bang_door"]] = False

    if f.pad["clack"].pressed:
        st["clack_age"] = 0.0
        st["door_swing"] = 0.0

    raging = s.storm > 0.50 and s.drops > 0
    clack_open = st["clack_age"] < 3.4

    if s.drop:
        st["open"] = 1.0
        st["door_swing"] = 0.0
        st["drop_beat"] = ear.beats
        st["free"][:] = True

    goal_open = 1.0 if (raging or clack_open) else 0.0
    st["open"] += (goal_open - st["open"]) * (1.0 - np.exp(-beats / (0.30 if goal_open > st["open"] else 2.0)))
    if raging or clack_open:
        st["door_swing"] = min(1.0, st["door_swing"] + beats / 2.2)
    else:
        st["door_swing"] *= np.exp(-beats / 1.5)

    # Pre-drop build: last 8 beats hold the bubblegum doors down, and in the last 4 beats
    # all four dials flick GREEN in a row: clack, clack, clack, clack!
    togo = s.togo
    building = (not raging) and (not clack_open) and (togo < 8.5) and (s.since > 10.0)
    hold_env = float(np.clip((togo - 0.5) / 7.5, 0.22, 1.0)) if building else 1.0

    x, y, z = st["x"], st["y"], st["z"]
    kick_env = float(np.exp(-st["kick_age"] / 0.40))
    snap_env = float(np.exp(-st["snap_age"] / 0.30))
    bang_env = float(np.exp(-st["bang_age"] / 0.36))
    bass = float(st["bass"])
    go = float(s.drive)
    act = ((ear.beats - st["drop_beat"]) // 16 + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # =========================================================================
    # 1. CLOSED CUBICLES (4 tall bubblegum-pink doors + white tile gap + lock dials + shuffling heels)
    # =========================================================================
    shut = 1.0 - st["open"]
    if shut > 0.02:
        door_s = shut * alive * min(1.4, 0.55 + 0.45 * k_doors)
        for k in range(4):
            depth_w = 1.0 if k < 2 else 0.72
            banging = bang_env if (k == st["bang_door"]) else 0.0

            # Tall bubblegum-pink door leaf (dims down smoothly during pre-drop build)
            d_idx = st["doors"][k]
            door_amp = (0.44 + 0.34 * kick_env * go + 0.25 * bass * go) * door_s * depth_w * hold_env
            paint(rgb, d_idx, c["pink"], door_amp)
            if banging > 0.06:
                # Rattling bang from the wrong side! Smooth high-contrast jolt on the locked door
                rattle = (0.55 + 0.45 * np.sin(y[d_idx] * 10.0 + st["clock"] * 8.0)).astype(np.float32)
                paint_max(rgb, d_idx, c["tile"], rattle * banging * shut * alive * depth_w * 0.95)

            # White fluorescent tile gap under each cubicle door
            g_idx = st["gaps"][k]
            paint(rgb, g_idx, c["tile"], (0.52 + 0.30 * bass * go) * shut * alive * depth_w * (0.40 + 0.60 * hold_env))

            # Lock dial at mid-height: red (engaged) or green (free).
            # (When building in the last 4 beats, the clack-clack-clack-clack green cascade is drawn after s.light!)
            if not (building and togo < 4.5):
                is_free = bool(st["free"][k])
                dial_amp = (0.95 + 0.30 * snap_env) * shut * alive * depth_w * (0.55 + 0.45 * hold_env)
                paint_max(rgb, st["dials"][k], c["free"] if is_free else c["engaged"], dial_amp)

        # Pair of shuffling heels in the white tile gap under the front cubicles (bot_front)
        i_bf = st["bot_front"]
        # Subtle white tile floor spill right under each front door, dark centre gap
        under_spill = (np.abs(x[i_bf]) > 0.42).astype(np.float32)
        paint(rgb, i_bf, c["tile"], under_spill * (0.28 + 0.22 * bass * go) * shut * alive * hold_env)
        # Two pairs of electric-gold heels shuffling left/right under the left & right front doors!
        shuf = 0.14 * np.sin(st["clock"] * np.pi * 0.5)
        h_size = 0.075 * k_heels
        for base_x in (-0.64, 0.64):
            h1 = np.clip((h_size - np.abs(x[i_bf] - (base_x - 0.09 + shuf))) * 26.0, 0.0, 1.0)
            h2 = np.clip((h_size - np.abs(x[i_bf] - (base_x + 0.09 - shuf))) * 26.0, 0.0, 1.0)
            paint_max(rgb, i_bf, c["heel"], np.maximum(h1, h2) * (0.78 + 0.40 * kick_env * go) * shut * alive * (0.45 + 0.55 * hold_env))

        # When DJ intro/groove drums play (`go > 0.45`, not building), kick pulses bubblegum-pink
        # trim at the top-front corners so the intro hits as hard as the 1.15 loudness!
        if go > 0.45 and not building:
            i_tf = st["top_front"]
            trim = (np.abs(x[i_tf]) > 0.58 - 0.18 * kick_env).astype(np.float32)
            paint(rgb, i_tf, c["pink"], trim * (0.40 + 0.50 * kick_env) * go * shut * alive)

    # =========================================================================
    # 2. THE DROP (all 4 green, doors fly open, a dozen pairs of heels stamp out in step!)
    # =========================================================================
    if st["open"] > 0.02:
        fresh = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0
        drop_boost = (1.14 if second else 1.0) * (1.0 + 0.22 * fresh)
        op_s = st["open"] * alive * drop_boost
        door_s = op_s * min(1.35, 0.55 + 0.45 * k_doors)

        # --- Swinging cubicle doors flying open (first 2.4 beats of drop or clack pad) ---
        if (s.drops > 0 and s.since < 2.6) or (clack_open and st["clack_age"] < 2.4):
            ang = min(1.0, st["door_swing"]) * (np.pi * 0.58)
            q_l = turned(st["xyz"], ang, 0.0, 0.0, at=(-1.3, 0.0, 1.3))
            q_r = turned(st["xyz"], -ang, 0.0, 0.0, at=(1.3, 0.0, 1.3))
            leaf_l = inside(slab(turned(q_l, 0.0, 0.0, np.pi * 0.5), 0.22), 0.03) * (y > -0.75)
            leaf_r = inside(slab(turned(q_r, 0.0, 0.0, np.pi * 0.5), 0.22), 0.03) * (y > -0.75)
            swing_fade = float(np.clip(1.0 - st["door_swing"] * 0.75, 0.0, 1.0))
            both = np.maximum(leaf_l, leaf_r)
            j = np.flatnonzero(both > 0.02)
            if j.size:
                rgb[j] = np.maximum(rgb[j], (both[j] * swing_fade * 1.18 * alive)[:, None] * c["pink"])

        # --- ALL FOUR LOCK DIALS BLAZE NEON GREEN ("FREE") ---
        for k in range(4):
            depth_w = 1.0 if k < 2 else 0.80
            paint_max(rgb, st["dials"][k], c["free"], (0.95 + 0.35 * snap_env) * op_s * depth_w)

        # --- A DOZEN PAIRS OF HEELS STAMPING OUT ACROSS THE FLOOR IN STEP! ---
        # Sharp stepping gold heel-pairs on ALL floor rails, stamping bright on every kick!
        i_fl = st["floor_all"]
        # Use perimeter coordinate along floor rails (x on front/back, z on sides)
        on_fb = np.abs(z[i_fl]) > 0.82
        coord_fl = np.where(on_fb, x[i_fl], z[i_fl])
        step_shift = (st["clock"] * 0.65) % 1.0
        # 6 pairs on front/back + 6 pairs on sides = 12 pairs marching in lockstep!
        u_heel = (coord_fl * 3.0 - step_shift) % 1.0
        pair_l = np.abs(u_heel - 0.34) < (0.085 * k_heels)
        pair_r = np.abs(u_heel - 0.60) < (0.085 * k_heels)
        heels_m = (pair_l | pair_r).astype(np.float32)
        stomp = 0.55 + 0.70 * kick_env
        front_b = np.where(z[i_fl] > 0.0, 1.0, 0.72).astype(np.float32)
        paint_max(rgb, i_fl, c["heel"], heels_m * stomp * front_b * op_s)
        # Cool white fluorescent tile glint right under the stamping heels on the downbeat
        if kick_env > 0.45:
            paint(rgb, i_fl, c["tile"], (1.0 - heels_m) * (kick_env - 0.45) * 0.55 * front_b * op_s)

        # --- Four distinct peak-time tech-house scenes ---
        # Drop 1 opens with wide open stalls (act 0); later drops launch into their own scene after 2 beats!
        if (act == 0 and not (second and s.since >= 2.0)) or (not second and s.since < 6.0):
            # Scene 0: Open stalls pouring bright fluorescent tile light + bubblegum-pink frames!
            for k in range(4):
                depth_w = 1.0 if k < 2 else 0.75
                d_idx = st["doors"][k]
                # Bubblegum-pink upper stall wall, fluorescent tile lower flash on kick
                upper = (y[d_idx] > 0.14).astype(np.float32)
                lower = (y[d_idx] < -0.14).astype(np.float32)
                paint(rgb, d_idx, c["pink"], upper * (0.55 + 0.50 * kick_env) * door_s * depth_w)
                paint(rgb, d_idx, c["tile"], lower * (0.42 + 0.50 * bass) * op_s * depth_w * 0.85)
            # Top-front vanity mirror bar: crisp alternating bubblegum-pink blocks pulsing with bass
            i_tf = st["top_front"]
            bulbs = (((x[i_tf] * 2.4 + st["clock"] * 0.8) % 1.0) < 0.42).astype(np.float32)
            paint(rgb, i_tf, c["pink"], bulbs * (0.55 + 0.50 * max(kick_env, bass)) * door_s)

        elif act == 1:
            # Scene 1: Vanity Mirror Bulbs & Neon Green Catwalk!
            # Crisp high-contrast mirror bulbs along front posts & top-front rail (40% lit, 60% dark!)
            i_fp = st["front_posts"]
            u_b = (y[i_fp] * 2.6 - st["clock"] * 1.1) % 1.0
            bulb_p = (u_b < 0.36).astype(np.float32)
            paint_max(rgb, i_fp, c["pink"], bulb_p * (0.65 + 0.45 * kick_env) * door_s)
            bulb_t = ((u_b > 0.52) & (u_b < 0.74)).astype(np.float32)
            paint_max(rgb, i_fp, c["tile"], bulb_t * (0.52 + 0.45 * bass) * op_s * 0.90)
            # Back posts flash bold emerald FREE bars on the offbeat
            i_bp = st["back_posts"]
            bar_y = 0.80 - 1.60 * ((st["clock"] * 0.5) % 1.0)
            g_bar = np.clip((0.30 - np.abs(y[i_bp] - bar_y)) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_bp, c["free"], g_bar * (0.60 + 0.45 * bass) * op_s)
            # Top-front chases neon green & pink bulbs
            i_tf = st["top_front"]
            tb = (((x[i_tf] * 3.0 - st["clock"] * 1.2) % 1.0) < 0.36).astype(np.float32)
            paint_max(rgb, i_tf, c["free"], tb * (0.55 + 0.50 * kick_env) * op_s)

        elif act == 2:
            # Scene 2: 3D Swinging Cubicle Doors — rhythmic rotating pink & green door planes!
            swing_a = 0.95 * np.sin(st["clock"] * np.pi * 0.25)
            q1 = turned(st["xyz"], swing_a, 0.22, np.pi * 0.5)
            q2 = turned(st["xyz"], -swing_a + np.pi * 0.5, -0.22, np.pi * 0.5)
            door1 = inside(slab(q1, 0.20 + 0.08 * kick_env), 0.028)
            door2 = inside(slab(q2, 0.16 + 0.07 * bass), 0.028)
            front_w = np.where(z > -0.1, 1.0, 0.58).astype(np.float32)
            j1 = np.flatnonzero(door1 > 0.02)
            if j1.size:
                rgb[j1] = np.maximum(rgb[j1], (door1[j1] * front_w[j1] * (0.68 + 0.42 * kick_env) * door_s)[:, None] * c["pink"])
            j2 = np.flatnonzero(door2 > 0.02)
            if j2.size:
                rgb[j2] = np.maximum(rgb[j2], (door2[j2] * front_w[j2] * (0.62 + 0.45 * bass) * op_s)[:, None] * c["free"])

        else:
            # Scene 3 (Drop 3 & 4 climax): Full 1am dancefloor — alternating pink & green chevrons climbing posts,
            # stamping gold heels on ceiling AND floor!
            i_fp = st["front_posts"]
            chev = np.clip((0.30 - np.abs(y[i_fp] - (-0.85 + 1.70 * min(1.0, st["kick_age"] * 1.5)))) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_fp, c["pink"], (0.35 + 0.72 * chev) * door_s)
            paint_max(rgb, i_fp, c["free"], (np.abs(y[i_fp]) < 0.22).astype(np.float32) * (0.65 + 0.45 * bass) * op_s)
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["pink"], (np.abs(y[i_bp]) > 0.24).astype(np.float32) * (0.45 + 0.50 * bass) * door_s * 0.80)
            i_st = st["side_top"]
            paint_max(rgb, i_st, c["free"], (((z[i_st] * 2.4 + st["clock"] * 1.0) % 1.0) < 0.36).astype(np.float32) * (0.50 + 0.50 * kick_env) * op_s)
            i_tf = st["top_front"]
            paint_max(rgb, i_tf, c["heel"], (((x[i_tf] * 2.8 + st["clock"] * 0.9) % 1.0) < 0.32).astype(np.float32) * (0.55 + 0.50 * kick_env) * op_s)

        # --- Clap: crisp emerald-green & white tile CLACK across front corner diagonals ---
        if snap_env > 0.06:
            i_df = st["diag_front"]
            side_d = ((x[i_df] * st["snap_side"]) > 0).astype(np.float32)
            paint_max(rgb, i_df, c["free"], side_d * snap_env * st["open"] * alive * 1.15)
            paint_max(rgb, st["top_corners"], c["tile"], snap_env * st["open"] * alive * 0.80)

    rgb *= s.light

    # --- Pre-drop CLACK CLACK CLACK CLACK: all 4 lock dials click green in the dark! ---
    if shut > 0.02 and building and togo < 4.5:
        for k in range(4):
            depth_w = 1.0 if k < 2 else 0.85
            is_free = (4.2 - togo) > k
            dial_amp = (1.15 if is_free else 0.55) * shut * alive * depth_w * max(s.hero_light, 0.72)
            paint_max(rgb, st["dials"][k], c["free"] if is_free else c["engaged"], dial_amp)

    # =========================================================================
    # 3. THE HERO ("Yeah the girls!" vocal hook) — crisp vanity-mirror flash on top-front
    # =========================================================================
    note_env = float(max(h.level * (1.0 if h.on else 0.25), np.exp(-st["note_age"] / 0.45) * (st["note_age"] < 1.8)))
    if note_env > 0.06:
        hero_amp = note_env * alive * s.hero_light * (0.82 + 0.28 * st["open"])
        i_tf = st["top_front"]
        cx = 0.55 * st["note_side"] * (0.3 + 0.7 * h.pitch)
        flash = np.clip((0.32 - np.abs(x[i_tf] - cx)) * 12.0, 0.0, 1.0)
        rgb[i_tf] *= (1.0 - 0.50 * flash * min(1.0, hero_amp))[:, None]
        paint_max(rgb, i_tf, c["tile"] if st["open"] > 0.5 else c["pink"], flash * hero_amp * 1.15)
