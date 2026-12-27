"""A phrenologist's china head: a glossy cool-white profile fills the front of the cube, ruled into eight
neat compartments by crisp navy ink lines. One small room behind the ear starts lit hot coral; on each
vocal chop it knocks through a wall and claims the next room while the navy lines hop outward. In the
build only the last compartment (arithmetic, top-right front) holds out, blinking against the coral.

At the drop the last wall shatters: the navy ruled lines slide down the posts and pool along the floor
rails like dropped string, and the head floods hot coral on full tech-house power. Kicks expand a
coral pulse across the frame, snares flash glossy porcelain cracks, vocals knock bright salmon-white
blocks from room to room, and scenes shift from flooded compartments to a pulsing 3D porcelain skull
sphere, chasing thought-rooms, and double-wave takeover on the second drop."""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "On My Mind", "artist": "Diplo", "bpm": 123.0, "seconds": 189}
SWATCHES = {
    "china": "#dceaff",
    "navy": "#1440e8",
    "coral": "#ff2820",
    "salmon": "#ff7050",
    "chalk": "#ffffff",
}
KNOBS = {
    "coral": Knob(1.0, 0.3, 1.8),
    "lines": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "knock": Pad("fire", "coral"),
    "china": Pad("hold", "china"),
}
N_ROOMS = 8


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

    front_posts = np.flatnonzero(at.post & (z > 0.72))
    back_posts = np.flatnonzero(at.post & (z < -0.72))
    all_posts = np.flatnonzero(at.post)
    top_front = np.flatnonzero((y > 0.82) & (z > 0.82))
    bot_front = np.flatnonzero((y < -0.82) & (z > 0.82))
    floor_all = np.flatnonzero(y < -0.82)
    ceil_all = np.flatnonzero(y > 0.82)
    side_rails = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82))
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.5))
    front_all = np.flatnonzero(z > 0.72)

    # Define 8 neat phrenology compartments on the front face, ordered from "behind the ear"
    # (left-lower front) around to "arithmetic" (room 7: upper-right front). Clean gaps leave
    # dark ink channels around the thin navy ruled lines.
    rooms = [
        np.flatnonzero(at.post & (z > 0.72) & (x < -0.72) & (y > -0.72) & (y < -0.14)),   # 0: behind left ear
        np.flatnonzero(at.post & (z > 0.72) & (x < -0.72) & (y > 0.14) & (y < 0.72)),     # 1: left temple
        np.flatnonzero((y < -0.82) & (z > 0.82) & (x > -0.76) & (x < -0.14)),             # 2: lower-left jaw
        np.flatnonzero((y > 0.82) & (z > 0.82) & (x > -0.76) & (x < -0.14)),              # 3: upper-left crown
        np.flatnonzero((y < -0.82) & (z > 0.82) & (x > 0.14) & (x < 0.76)),               # 4: lower-right appetite
        np.flatnonzero(at.post & (z > 0.72) & (x > 0.72) & (y > -0.72) & (y < -0.14)),    # 5: right cheek
        np.flatnonzero((y > 0.82) & (z > 0.82) & (x > 0.14) & (x < 0.76)),                # 6: prudence brow
        np.flatnonzero(at.post & (z > 0.72) & (x > 0.72) & (y > 0.14) & (y < 0.82)),      # 7: arithmetic (last holdout!)
    ]
    # Matching back-post mirror rooms for depth during groove/chorus
    back_rooms = [
        np.flatnonzero(at.post & (z < -0.72) & (x < -0.72) & (y < -0.08)),
        np.flatnonzero(at.post & (z < -0.72) & (x < -0.72) & (y > 0.08)),
        np.flatnonzero((y < -0.82) & (z < -0.82) & (x < -0.08)),
        np.flatnonzero((y > 0.82) & (z < -0.82) & (x < -0.08)),
        np.flatnonzero((y < -0.82) & (z < -0.82) & (x > 0.08)),
        np.flatnonzero(at.post & (z < -0.72) & (x > 0.72) & (y < -0.08)),
        np.flatnonzero((y > 0.82) & (z < -0.82) & (x > 0.08)),
        np.flatnonzero(at.post & (z < -0.72) & (x > 0.72) & (y > 0.08)),
    ]

    # Navy ruled compartment boundary lines on the front frame (thin crisp dividers + outer corner borders)
    front_walls = np.flatnonzero(
        ((at.post & (z > 0.72) & (np.abs(y) < 0.08))
         | ((~at.post) & (z > 0.82) & (np.abs(x) < 0.08))
         | (at.corner & (z > 0.5) & (~cube.diagonals) & (np.abs(x) > 0.88)))
    )

    return {
        "hero": Hero("voice", 300, 1250),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "all_posts": all_posts,
        "top_front": top_front,
        "bot_front": bot_front,
        "floor_all": floor_all,
        "ceil_all": ceil_all,
        "side_rails": side_rails,
        "diag_front": diag_front,
        "front_all": front_all,
        "rooms": rooms,
        "back_rooms": back_rooms,
        "front_walls": front_walls,
        "clock": 0.0,
        "taken": 1,            # how many rooms are hot coral (1..7 pre-drop, 8 on drop)
        "wall_hop": 0.0,       # bounce offset on navy lines when a room is claimed
        "room_flash": np.zeros(N_ROOMS, np.float32),
        "string_fall": 0.0,    # 0 -> 1 as navy lines slide down posts to floor on drop
        "flooded": 0.0,        # 0 = china diagram, 1 = coral takeover
        "kick_age": 9.0,
        "snap_age": 9.0,
        "snap_side": 1,
        "bass": 0.0,
        "note_age": 9.0,
        "note_room": 0,
        "drop_beat": 0,
        "knock_wave": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["room_flash"][:] = 0.0
        st.update(
            clock=0.0,
            taken=1,
            wall_hop=0.0,
            string_fall=0.0,
            flooded=0.0,
            kick_age=9.0,
            snap_age=9.0,
            bass=0.0,
            note_age=9.0,
            note_room=0,
            drop_beat=0,
            knock_wave=9.0,
        )

    alive = min(1.0, 0.18 + 3.2 * f.energy)
    k_coral = float(f.knob["coral"])
    k_lines = float(f.knob["lines"])
    hold_china = bool(f.pad["china"].held)

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    if ear.snap:
        st["snap_age"] = 0.0
        st["snap_side"] *= -1
    else:
        st["snap_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.12 if ear.rumble > st["bass"] else 0.35)))
    st["note_age"] += beats
    st["knock_wave"] += beats
    st["wall_hop"] *= np.exp(-beats / 0.35)
    st["room_flash"] *= np.exp(-beats / 0.45)

    raging = (s.storm > 0.50 and s.drops > 0) and not hold_china

    if s.drop:
        st["taken"] = N_ROOMS
        st["flooded"] = 1.0
        st["string_fall"] = 0.0
        st["drop_beat"] = ear.beats
        st["room_flash"][:] = 1.0
        st["knock_wave"] = 0.0

    # Breakdown resets the head back to 1 coral room behind the ear!
    if not raging and s.calm > 6.0 and st["flooded"] < 0.25 and st["taken"] > 2:
        st["taken"] = 1

    # Vocal chops knock through the next compartment wall!
    knock_pad = bool(f.pad["knock"].pressed)
    if h.note or knock_pad:
        st["note_age"] = 0.0
        if not raging:
            if st["taken"] < N_ROOMS - 1:
                st["taken"] += 1
            elif knock_pad:
                st["taken"] = 1
            st["note_room"] = min(st["taken"] - 1, N_ROOMS - 2)
            st["room_flash"][st["note_room"]] = 1.0
            st["wall_hop"] = 1.0
        else:
            st["note_room"] = (st["note_room"] + 3) % N_ROOMS
            st["room_flash"][st["note_room"]] = 1.0
            if knock_pad:
                st["knock_wave"] = 0.0

    # Also advance rooms steadily during a build so by togo < 8 only room 7 (arithmetic) holds out!
    togo = s.togo
    building = (not raging) and (togo < 12.0) and (s.since > 10.0)
    if building and st["taken"] < N_ROOMS - 1:
        want_taken = min(N_ROOMS - 1, max(st["taken"], int(N_ROOMS - 1 - togo * 0.45)))
        if want_taken > st["taken"]:
            st["taken"] = want_taken
            st["room_flash"][want_taken - 1] = 0.9
            st["wall_hop"] = 0.8

    goal_flood = 1.0 if raging else 0.0
    st["flooded"] += (goal_flood - st["flooded"]) * (1.0 - np.exp(-beats / (0.30 if goal_flood > st["flooded"] else 2.2)))
    if raging:
        st["string_fall"] = min(1.0, st["string_fall"] + beats / 2.8)
    else:
        st["string_fall"] *= np.exp(-beats / 1.5)

    # Hold the build down cleanly in the last 8 beats so the drop bursts massively wider!
    tight_build = (not raging) and (togo < 8.5) and (s.since > 10.0)
    hold_env = float(np.clip((togo - 0.5) / 7.5, 0.22, 1.0)) if tight_build else 1.0

    x, y, z = st["x"], st["y"], st["z"]
    kick_env = float(np.exp(-st["kick_age"] / 0.42))
    snap_env = float(np.exp(-st["snap_age"] / 0.30))
    bass = float(st["bass"])
    go = float(s.drive)
    act = ((ear.beats - st["drop_beat"]) // 16 + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # =========================================================================
    # 1. PRE-DROP CHINA HEAD (white porcelain compartments + navy lines + spreading coral)
    # =========================================================================
    diagram = 1.0 - st["flooded"]
    if diagram > 0.02:
        taken = st["taken"]
        coral_w = min(1.4, 0.55 + 0.45 * k_coral)
        for k in range(N_ROOMS):
            idx = st["rooms"][k]
            fl = float(st["room_flash"][k])
            if k < taken:
                # Claimed by "you": hot coral room pulsing gently (tightens in build)
                amp = (0.42 + 0.32 * kick_env * go + 0.48 * fl) * diagram * alive * coral_w * (0.35 + 0.65 * hold_env)
                paint(rgb, idx, c["coral"], amp)
                if fl > 0.08:
                    paint_max(rgb, idx, c["salmon"], fl * diagram * alive * 0.95)
            elif k == N_ROOMS - 1 and tight_build:
                # Arithmetic holding out, blinking cleanly on the beat!
                blink = 0.25 + 0.85 * float(np.clip(np.cos(np.pi * (st["clock"] * 2.0)), 0.0, 1.0))
                paint(rgb, idx, c["china"], blink * diagram * alive * 1.05)
                paint_max(rgb, idx, c["chalk"], blink * diagram * alive * 0.65)
            else:
                # Unclaimed glossy white porcelain compartment (restrained sheen so it stays crisp)
                amp = (0.28 + 0.20 * bass * go) * diagram * alive * hold_env
                paint(rgb, idx, c["china"], amp)

        # Subtle back-post mirror only when beat is really driving (not quiet intro/build)
        if go > 0.55 and not tight_build:
            for k in (0, 1, 5, 7):
                if k < taken:
                    paint(rgb, st["back_rooms"][k], c["coral"], (0.24 + 0.30 * bass) * diagram * alive * go * 0.62)

        # Crisp navy phrenology lines ruling the compartments (hop slightly when a wall is knocked!)
        line_amp = (0.78 + 0.32 * st["wall_hop"] + 0.20 * kick_env * go) * diagram * alive * min(1.4, k_lines) * (0.45 + 0.55 * hold_env)
        paint_max(rgb, st["front_walls"], c["navy"], line_amp)
        # Moving navy divider bar on front posts that hops upward on each knock
        i_fp = st["front_posts"]
        div_y = 0.06 * st["wall_hop"] * np.sin(st["clock"] * 12.0)
        div = np.clip((0.10 * k_lines - np.abs(y[i_fp] - div_y)) * 18.0, 0.0, 1.0)
        paint_max(rgb, i_fp, c["navy"], div * line_amp * 1.10)

    # =========================================================================
    # 2. THE DROP & FULL CORAL TAKEOVER (lines drop to floor like string!)
    # =========================================================================
    if st["flooded"] > 0.02:
        fresh = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0
        drop_boost = (1.14 if second else 1.0) * (1.0 + 0.22 * fresh)
        fl_s = st["flooded"] * alive * min(1.35, 0.55 + 0.45 * k_coral) * drop_boost

        # --- Dropped navy string: slides off the posts (first 2.8 beats) and pools on the floor! ---
        fall = st["string_fall"]
        line_s = st["flooded"] * alive * min(1.4, k_lines)
        if fall < 0.98:
            # Sliding down all 4 posts as crisp navy bands!
            i_ap = st["all_posts"]
            str_y = 0.78 - 1.78 * fall
            band1 = np.clip((0.18 * k_lines - np.abs(y[i_ap] - str_y)) * 14.0, 0.0, 1.0)
            band2 = np.clip((0.14 * k_lines - np.abs(y[i_ap] - (str_y + 0.44))) * 14.0, 0.0, 1.0)
            paint_max(rgb, i_ap, c["navy"], np.maximum(band1, band2) * line_s * 1.28)
        # Tangled navy string pooled along the floor rails, undulating cleanly in pure electric navy!
        i_fl = st["floor_all"]
        pool = (np.sin((x[i_fl] * 5.2 + z[i_fl] * 4.1) + st["clock"] * 1.4) > -0.05).astype(np.float32)
        pool_amp = float(np.clip(fall * 1.35, 0.25, 1.0)) * (0.68 + 0.45 * bass) * line_s
        paint_max(rgb, i_fl, c["navy"], pool * pool_amp)

        # --- Four distinct high-energy tech-house coral scenes ---
        # Drop 1 opens with flooded coral head (act 0); Drop 2 shifts immediately after string-fall!
        if (act == 0 and not (second and s.since >= 2.2)) or (not second and s.since < 6.0):
            # Scene 0: Flooded coral head — upper 6 head rooms (posts & crown) pulse hot coral on kick,
            # floating clearly above the tangled navy string pooled along the floor!
            k_reach = min(1.15, st["kick_age"] * 1.55)
            for k in (0, 1, 3, 5, 6, 7):
                idx = st["rooms"][k]
                phase_k = abs(((k / N_ROOMS) - k_reach * 0.5) % 1.0 - 0.5) * 2.0
                pulse = 0.45 + 0.65 * kick_env * (1.0 - 0.55 * phase_k) + 0.35 * float(st["room_flash"][k])
                paint(rgb, idx, c["coral"], pulse * fl_s * 0.96)
                if k % 2 == (ear.beats % 2):
                    paint_max(rgb, idx, c["salmon"], (0.38 + 0.45 * kick_env) * fl_s * 0.85)
            # Back posts mirror coral on the bass
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["coral"], (np.abs(y[i_bp]) > 0.22).astype(np.float32) * (0.42 + 0.52 * bass) * fl_s * 0.80)
            # Ceiling side rails carry crisp salmon bass markers
            i_sr = st["side_rails"]
            top_sr = (y[i_sr] > 0.0).astype(np.float32) * (((z[i_sr] * 2.2 - st["clock"] * 0.9) % 1.0) < 0.34)
            paint(rgb, i_sr, c["salmon"], top_sr * (0.45 + 0.45 * bass) * fl_s * 0.82)

        elif act == 1:
            # Scene 1: Pulsing 3D Porcelain & Coral Skull Sphere! (3D ball & skin solid intersecting cube!)
            rock_x = 0.25 * np.sin(st["clock"] * 0.45)
            rock_y = 0.18 * np.cos(st["clock"] * 0.35)
            q = turned(st["xyz"], 0.0, 0.0, 0.0, at=(rock_x, rock_y, 0.25))
            r_skull = 1.58 + 0.20 * kick_env
            shell = skin(ball(q, r_skull), 0.22)
            inner_coral = inside(ball(q, r_skull - 0.14), 0.04) * (z > -0.25)
            front_w = np.where(z > 0.0, 1.0, 0.58).astype(np.float32)
            j_c = np.flatnonzero(inner_coral > 0.02)
            if j_c.size:
                rgb[j_c] = np.maximum(rgb[j_c], (inner_coral[j_c] * front_w[j_c] * (0.58 + 0.45 * bass) * fl_s)[:, None] * c["coral"])
            j_s = np.flatnonzero(shell > 0.02)
            if j_s.size:
                rgb[j_s] = np.maximum(rgb[j_s], (shell[j_s] * front_w[j_s] * (0.68 + 0.42 * kick_env) * fl_s)[:, None] * c["china"])
            # Front top rail holds a crisp hot-coral brow pulse
            i_tf = st["top_front"]
            paint_max(rgb, i_tf, c["salmon"], (np.abs(x[i_tf]) < 0.65).astype(np.float32) * (0.50 + 0.50 * kick_env) * fl_s)

        elif act == 2:
            # Scene 2: Hypnotic compartment chase — 4 rooms blazing hot coral stepping round the front on the beat,
            # alternating with glossy white china shells and crisp navy flash bars on back posts!
            step = ear.beats % N_ROOMS
            for k in range(N_ROOMS):
                dist = (k - step) % N_ROOMS
                idx = st["rooms"][k]
                if dist in (0, 1, 4, 5):
                    amp = (0.72 if dist in (0, 4) else 0.48) * (0.68 + 0.42 * kick_env) * fl_s
                    paint_max(rgb, idx, c["coral"] if dist in (0, 4) else c["salmon"], amp)
                else:
                    paint(rgb, idx, c["china"], (0.20 + 0.25 * bass) * fl_s * 0.70)
            # Back posts: taut navy strings vibrate vertically with bass
            i_bp = st["back_posts"]
            vib = (((y[i_bp] * 2.6 + st["clock"] * 1.1) % 1.0) < 0.38).astype(np.float32)
            paint_max(rgb, i_bp, c["navy"], vib * (0.55 + 0.50 * bass) * line_s)

        else:
            # Scene 3 (and Drop 2 climax): Twin coral brainwaves sweeping front posts + top/bottom crown!
            i_fp = st["front_posts"]
            wave_y = np.abs(y[i_fp]) - min(1.0, st["kick_age"] * 1.45)
            band = np.clip((0.28 - np.abs(wave_y)) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_fp, c["coral"], (0.36 + 0.72 * band * kick_env) * fl_s)
            paint_max(rgb, i_fp, c["salmon"], band * kick_env * fl_s * 0.95)
            # Top-front & ceiling sweep outward in hot coral + china highlights
            i_ce = st["ceil_all"]
            dist = np.hypot(x[i_ce], z[i_ce]) * 0.72
            ring = np.clip((0.20 - np.abs(dist - min(1.0, st["kick_age"] * 1.45))) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_ce, c["coral"], (0.32 + 0.68 * ring) * (0.55 + 0.45 * kick_env) * fl_s)
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["coral"], (np.abs(y[i_bp]) < 0.65).astype(np.float32) * (0.42 + 0.50 * bass) * fl_s * 0.80)

        # --- Snare / clap cracks glossy china-white across alternating front corner diagonals ---
        if snap_env > 0.06:
            i_df = st["diag_front"]
            side_d = ((x[i_df] * st["snap_side"]) > 0).astype(np.float32)
            paint_max(rgb, i_df, c["chalk"], side_d * snap_env * st["flooded"] * alive * 1.15)
            # Also a crisp china glint on the opposite front post midpoint
            i_fp = st["front_posts"]
            opp = ((x[i_fp] * st["snap_side"]) < 0).astype(np.float32) * (np.abs(y[i_fp]) < 0.22)
            paint_max(rgb, i_fp, c["china"], opp * snap_env * st["flooded"] * alive * 1.05)

        # --- Knock pad shockwave during drop ---
        if st["knock_wave"] < 1.8:
            r_w = st["knock_wave"] * 1.9
            d_w = np.linalg.norm(st["xyz"] - np.array([0.0, 0.0, 1.3], np.float32), axis=1)
            w_ring = np.clip((0.20 - np.abs(d_w - r_w)) * 12.0, 0.0, 1.0) * float(np.clip(1.0 - st["knock_wave"] / 1.8, 0.0, 1.0))
            j_w = np.flatnonzero(w_ring > 0.02)
            if j_w.size:
                rgb[j_w] = np.maximum(rgb[j_w], (w_ring[j_w] * alive * 1.15)[:, None] * c["chalk"])

    rgb *= s.light

    # =========================================================================
    # 3. THE HERO ("On My Mind" vocal chop) — bright salmon-white knock inside the head
    # =========================================================================
    note_env = float(max(h.level * (1.0 if h.on else 0.25), np.exp(-st["note_age"] / 0.42) * (st["note_age"] < 1.8)))
    if note_env > 0.06:
        hero_amp = note_env * alive * s.hero_light * (0.85 + 0.25 * st["flooded"])
        idx = st["rooms"][st["note_room"]]
        rgb[idx] *= (1.0 - 0.55 * min(1.0, hero_amp))
        col_h = c["chalk"] if st["flooded"] > 0.5 else c["salmon"]
        paint_max(rgb, idx, col_h, hero_amp * 1.18)
