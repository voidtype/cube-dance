"""The pixel shades coming down. A big square face on the front of the cube—two worried chunky
white eyes on the upper posts and a flat pixel mouth on the floor rail—takes insult after insult
as custard-yellow squares fly in from the sides and splat across it. High above, a stark black
bar of stair-stepped pixels edged in electric cyan lowers one unhurried click at a time.

On the drop the shades slam onto the nose, clunk: full pixel temple arms lock back along the
side rails, frozen custard pixel blocks hang glowing in mid-air around the cube, twin blazing
white glints step across the lenses on every beat and stab, and the face turns its back on the
crowd in four hard quantized jerks while neuro-bass ripples the floor smirk and posts."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deal With It - KOAN Sound Remix", "artist": "Kill The Noise/KOAN Sound", "bpm": 174.0, "seconds": 267}
SWATCHES = {
    "eye": "#f2f6ff",
    "custard": "#ffd41e",
    "splat": "#ff8810",
    "frame": "#18ccff",
    "attitude": "#8c30ff",
}
KNOBS = {
    "custard": Knob(1.0, 0.0, 1.8),
    "glint": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "splat": Pad("fire", "custard"),
    "clunk": Pad("hold", "frame"),
}
MAX_SPLATS = 4


def paint(rgb, col, amt, idx=None):
    """Add colour only where brightness is meaningful."""
    m = np.flatnonzero(amt > 0.02)
    if not m.size:
        return
    a = amt[m].astype(np.float32, copy=False)
    if idx is None:
        rgb[m] += a[:, None] * col
    else:
        rgb[idx[m]] += a[:, None] * col


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)
    qx = (np.floor((x + 1.0) * 6.0) / 6.0 - 1.0 + 1.0 / 12.0).astype(np.float32)
    qy = (np.floor((y + 1.0) * 6.0) / 6.0 - 1.0 + 1.0 / 12.0).astype(np.float32)
    qz = (np.floor((z + 1.0) * 6.0) / 6.0 - 1.0 + 1.0 / 12.0).astype(np.float32)

    front = np.flatnonzero(z > 0.60)
    right = np.flatnonzero(x > 0.60)
    back = np.flatnonzero(z < -0.60)
    left = np.flatnonzero(x < -0.60)
    faces = (front, right, back, left)
    face_u = (x[front], -z[right], -x[back], z[left])
    face_y = tuple(y[idx] for idx in faces)
    face_qu = (qx[front], -qz[right], -qx[back], qz[left])
    face_qy = tuple(qy[idx] for idx in faces)

    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.60))
    back_posts = np.flatnonzero(at.post & (z < -0.60))
    front_floor = np.flatnonzero((y < -0.82) & (z > 0.60))
    all_floor = np.flatnonzero(y < -0.82)
    front_top = np.flatnonzero((y > 0.82) & (z > 0.60))
    all_top = np.flatnonzero(y > 0.82)
    side_rails = np.flatnonzero((np.abs(x) > 0.82) & (~at.post))
    corners = np.flatnonzero(at.corner)
    front_corners = np.flatnonzero(at.corner & (z > 0.50))

    # Quantized grid checker for crisp 8-bit frozen custard blocks along rails/posts
    grid_id = (np.floor((x + 1.0) * 4.0).astype(int) + np.floor((y + 1.0) * 4.0).astype(int) + np.floor((z + 1.0) * 4.0).astype(int))
    custard_slots = np.flatnonzero((~at.post) & (grid_id % 3 == 0))

    return {
        "hero": Hero("stab", 280, 1200),
        "score": Score(),
        "rng": cube.rng,
        "x": x, "y": y, "z": z, "qx": qx, "qy": qy, "qz": qz,
        "faces": faces, "face_u": face_u, "face_y": face_y,
        "face_qu": face_qu, "face_qy": face_qy,
        "posts": posts, "front_posts": front_posts, "back_posts": back_posts,
        "front_floor": front_floor, "all_floor": all_floor,
        "front_top": front_top, "all_top": all_top,
        "side_rails": side_rails, "corners": corners, "front_corners": front_corners,
        "custard_slots": custard_slots,
        "shade_y": 1.12, "clunk": 0.0,
        "glint_step": 0, "glint_flash": 0.0, "jerk": 0, "jerk_flash": 0.0,
        "wince": 0.0, "bass": 0.0, "kick_t": 9.0, "snare_t": 9.0,
        "splats": [], "shatter": 0.0, "beat_n": 0,
    }


def spawn_splat(st, side=None):
    rng = st["rng"]
    s = int(rng.choice([-1, 1])) if side is None else side
    ty = float(int(rng.integers(-3, 3)) / 6.0)
    st["splats"] = st["splats"][-(MAX_SPLATS - 1):] + [[s, ty, 0.0, 0.0, 0.0, False]]


def draw_shades_on_face(rgb, c, idx, u, y, qu, qy, sy, glint_pos, glint_w, glow, fresh, second, double_y=None):
    """Draw stair-stepped black pixel shades with cyan/violet border & white lens glints on a face."""
    lens_bot = sy - np.where(np.abs(qu) < 0.24, 0.14, 0.38)
    lens_top = sy + 0.14
    in_shade = (y >= lens_bot) & (y <= lens_top) & (np.abs(u) <= 1.06)

    if in_shade.any():
        rgb[idx[in_shade]] *= 0.05

    top_edge = np.abs(y - lens_top) < 0.11
    bot_edge = np.abs(y - lens_bot) < 0.11
    outer_edge = (np.abs(np.abs(u) - 0.96) < 0.13) & (y >= lens_bot - 0.05) & (y <= lens_top + 0.05)
    border = (top_edge | bot_edge | outer_edge) & (np.abs(u) <= 1.08)
    col_rim = c["attitude"] if (second and not fresh) else c["frame"]
    paint(rgb, col_rim, border.astype(np.float32) * glow, idx)

    if glint_w > 0.02:
        diag = qu + (qy - sy) * 0.85
        g1 = np.abs(diag - (glint_pos - 0.55)) < (0.17 * glint_w)
        g2 = np.abs(diag - (glint_pos + 0.35)) < (0.17 * glint_w)
        glint = (g1 | g2) & in_shade
        paint(rgb, c["eye"], glint.astype(np.float32) * (1.25 * glow), idx)

    if double_y is not None:
        b2 = double_y - np.where(np.abs(qu) < 0.24, 0.12, 0.30)
        t2 = double_y + 0.10
        rim2 = ((np.abs(y - t2) < 0.095) | (np.abs(y - b2) < 0.095)) & (np.abs(u) <= 1.06)
        paint(rgb, c["attitude"], rim2.astype(np.float32) * glow * 0.95, idx)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["splats"].clear()
        st.update(
            shade_y=1.12, clunk=0.0, glint_step=0, glint_flash=0.0,
            jerk=0, jerk_flash=0.0, wince=0.0, bass=0.0, kick_t=9.0, snare_t=9.0, shatter=0.0,
        )

    alive = min(1.0, 0.12 + 3.2 * f.energy)
    k_cust = f.knob["custard"]
    k_glint = f.knob["glint"]
    clunk_pad = 1.0 if f.pad["clunk"].held else 0.0
    if f.pad["splat"].pressed:
        spawn_splat(st)
        st["wince"] = 1.0

    raging = (s.storm > 0.5 and s.drops > 0) or clunk_pad > 0.5
    second = s.drops >= 2
    fresh_drop = raging and (s.since < 10.0)
    act = 0 if fresh_drop else (s.scene + (1 if second else 0)) % 4
    drive = max(s.drive, clunk_pad)

    # Hold build cleanly down in the last 10 beats before a drop so CLUNK pops massively brighter!
    pre_build = (not raging) and (s.togo < 10.5) and (s.since > 12.0)
    build_hold = float(np.clip((s.togo - 0.5) / 9.5, 0.18, 1.0)) if pre_build else 1.0

    if s.drop:
        st["clunk"] = 1.0
        st["shade_y"] = 0.42
        st["jerk"] = 0
        st["glint_step"] = 0
        st["glint_flash"] = 1.0
        st["shatter"] = 1.0
        for sp in st["splats"]:
            sp[5] = True

    st["clunk"] *= np.exp(-beats / 1.55)
    st["glint_flash"] *= np.exp(-beats / 0.65)
    st["jerk_flash"] *= np.exp(-beats / 0.65)
    st["wince"] *= np.exp(-beats / 0.55)
    st["shatter"] *= np.exp(-beats / 1.40)
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick_t"] + beats)
    st["snare_t"] = 0.0 if ear.snap else min(9.0, st["snare_t"] + beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    if ear.beat:
        st["beat_n"] += 1
        if raging:
            st["glint_step"] = (st["glint_step"] + 1) % 6
            st["glint_flash"] = max(st["glint_flash"], 0.90)
            if not fresh_drop and act in (1, 3) and st["beat_n"] % 4 == 0:
                st["jerk"] = (st["jerk"] + 1) % 4
                st["jerk_flash"] = 1.0
            elif fresh_drop or act in (0, 2):
                st["jerk"] = 0

    if h.note:
        if raging:
            st["glint_step"] = (st["glint_step"] + 1) % 6
            st["glint_flash"] = 1.0
        elif k_cust > 0.05 and not pre_build:
            spawn_splat(st)
            st["wince"] = 0.85

    if ear.snap and k_cust > 0.05 and not pre_build:
        if (not raging) or (act == 2):
            spawn_splat(st)
            st["wince"] = max(st["wince"], 0.72)

    # --- Shades height: lowers unhurriedly click by click before drop ----------------------------
    if raging:
        st["shade_y"] = 0.42
    else:
        if pre_build:
            step_idx = int(np.clip((10.5 - s.togo) / 2.8, 0, 3))
            st["shade_y"] = 0.96 - step_idx * 0.15
        elif s.calm > 4.0:
            st["shade_y"] = 1.08
        else:
            clicks = min(4, int(s.opened // 16))
            st["shade_y"] = 1.10 - clicks * 0.12

    x, y, z = st["x"], st["y"], st["z"]
    qx, qy = st["qx"], st["qy"]

    # --- 1. Custard-coloured pixel squares flying from the sides & splatting ---------------------
    if k_cust > 0.02 and st["splats"]:
        alive_splats = []
        sr = st["side_rails"]
        fp = st["front_posts"]
        for sp in st["splats"]:
            side, ty, prog, drip, age, frozen = sp
            age += beats
            if not frozen:
                if prog < 1.0:
                    prog = min(1.0, prog + beats * 1.05)
                    if prog >= 1.0:
                        st["wince"] = max(st["wince"], 0.85)
                else:
                    drip += beats * 0.14
            sp[2], sp[3], sp[4] = prog, drip, age
            if age > (4.5 if frozen else 5.5):
                continue
            alive_splats.append(sp)

            fade = float(np.clip((5.5 - age) / 1.8, 0.0, 1.0)) * min(1.3, k_cust) * alive * (0.62 * build_hold if not raging else 0.95)
            if prog < 1.0:
                cur_z = -0.95 + 1.95 * prog
                on_side = (x[sr] * side > 0.7) & (np.abs(z[sr] - cur_z) < 0.22)
                paint(rgb, c["custard"], on_side.astype(np.float32) * fade, sr)
            else:
                q_drip = np.floor(drip * 6.0) / 6.0
                sy = ty - q_drip
                if raging and act == 2:
                    sy = ty + 0.35 * (age - 1.0) * side
                on_post = (x[fp] * side > 0.5) & (np.abs(qy[fp] - sy) < 0.16)
                paint(rgb, c["custard"], on_post.astype(np.float32) * fade, fp)
                ooze = (x[fp] * side > 0.5) & (qy[fp] < sy - 0.10) & (qy[fp] > sy - 0.32)
                paint(rgb, c["splat"], ooze.astype(np.float32) * fade * 0.55, fp)
        st["splats"] = alive_splats

    # --- 2. Pre-drop: stark worried face + unhurried shades clicking down ------------------------
    if not raging:
        # Keep verse/build lean & stark (~14-18% lit, ~0.075-0.095 mean light) so drop explodes wide!
        v_gain = alive * build_hold * 0.68
        fp = st["front_posts"]
        eye_h = 0.16 + 0.05 * st["wince"]
        eye_y = 0.42 + (0.06 if st["wince"] > 0.4 else 0.0)
        eyes = (np.abs(qy[fp] - eye_y) < eye_h).astype(np.float32)
        paint(rgb, c["eye"], eyes * (0.85 + 0.35 * st["wince"]) * v_gain, fp)

        fl = st["front_floor"]
        mouth_w = 0.48 + 0.16 * st["bass"] * drive
        mouth = (np.abs(qx[fl]) < mouth_w).astype(np.float32)
        paint(rgb, c["eye"], mouth * (0.72 + 0.30 * ear.thump * drive) * v_gain, fl)

        draw_shades_on_face(
            rgb, c, st["faces"][0], st["face_u"][0], st["face_y"][0],
            st["face_qu"][0], st["face_qy"][0], st["shade_y"],
            glint_pos=-2.0, glint_w=0.0,
            glow=(0.68 + 0.18 * ear.thump) * alive * (0.35 + 0.55 * build_hold),
            fresh=False, second=second,
        )
    else:
        # --- DROP: CLUNK! Full 3D pixel shades + temple arms + frozen custard + 4 hard jerks! ----
        surge = 1.48 if fresh_drop else 1.05
        d_gain = alive * surge
        jerk = st["jerk"]
        glint_pos = -0.65 + (st["glint_step"] / 5.0) * 1.30
        glint_w = (1.05 + 0.55 * st["glint_flash"]) * k_glint

        # A. Shades temple arms wrap cleanly around the side rails & back ear-hooks so the whole
        #    cube reads as one giant 3D pair of pixel sunglasses!
        left_face = (jerk + 3) % 4
        right_face = (jerk + 1) % 4
        for side_f in (left_face, right_face):
            si = st["faces"][side_f]
            sy_f = st["face_qy"][side_f]
            # Crisp cyan temple arm running at eye height along the upper side rails / posts
            arm = (np.abs(sy_f - 0.42) < 0.15) | ((sy_f > 0.72) & (np.abs(st["face_qu"][side_f]) > 0.25))
            paint(rgb, c["frame"], arm.astype(np.float32) * (0.78 if fresh_drop else 0.52) * d_gain, si)

        # B. Frozen custard pixel blocks suspended mid-air around the rails (pulsing on bass/drop!)
        if k_cust > 0.05:
            cs = st["custard_slots"]
            c_pow = (0.95 if fresh_drop else (0.65 if act == 2 else 0.38)) * (0.55 + 0.65 * st["bass"]) * min(1.3, k_cust) * d_gain
            if c_pow > 0.12:
                # Alternate which blocks glow by beat so frozen custard shimmers in 8-bit rhythm
                sel = ((st["beat_n"] // 2) % 2 == 0)
                sub = cs[0::2] if sel else cs[1::2]
                paint(rgb, c["custard"], np.full(sub.size, c_pow, np.float32), sub)

        # C. Main locked pixel shades + stepping twin white lens glints on the active face
        double_y = (-0.18 if (act == 3 or (second and fresh_drop)) else None)
        draw_shades_on_face(
            rgb, c, st["faces"][jerk], st["face_u"][jerk], st["face_y"][jerk],
            st["face_qu"][jerk], st["face_qy"][jerk], st["shade_y"],
            glint_pos=glint_pos, glint_w=glint_w,
            glow=1.18 * d_gain, fresh=fresh_drop, second=second, double_y=double_y,
        )

        # D. Keep the FRONT face ALWAYS bold and busy when the face jerks sideways or turns its back!
        if jerk in (1, 3):
            fi = st["faces"][0]
            temple = (np.abs(st["face_qy"][0] - 0.42) < 0.16) & (st["face_qu"][0] * (1 if jerk == 1 else -1) > -0.45)
            paint(rgb, c["frame"], temple.astype(np.float32) * 1.25 * d_gain, fi)
            hook = (np.abs(st["face_qu"][0]) > 0.72) & (st["face_qy"][0] > -0.10) & (st["face_qy"][0] < 0.52)
            paint(rgb, c["attitude"], hook.astype(np.float32) * 1.05 * d_gain, fi)
        elif jerk == 2:
            fi = st["faces"][0]
            # Turned its back on us! Bold violet pixelated collar + bright cyan temple tips on front
            collar = (st["face_qy"][0] < -0.50) | ((np.abs(st["face_qu"][0]) > 0.78) & (st["face_qy"][0] < 0.25))
            paint(rgb, c["attitude"], collar.astype(np.float32) * (0.95 + 0.35 * st["bass"]) * d_gain, fi)
            tips = (np.abs(st["face_qu"][0]) > 0.78) & (np.abs(st["face_qy"][0] - 0.42) < 0.18)
            paint(rgb, c["frame"], tips.astype(np.float32) * 1.25 * d_gain, fi)
            paint(rgb, c["eye"], tips.astype(np.float32) * (0.45 + 0.65 * st["glint_flash"]) * d_gain, fi)

        # E. Blazing top brow + neuro-bass smirk mouth along the entire floor perimeter
        af = st["all_floor"]
        smirk_w = 0.48 + 0.48 * st["bass"]
        smirk = (np.abs(qx[af]) < smirk_w) | (z[af] > 0.65)
        front_f = np.where(z[af] > 0.55, 1.15, 0.58).astype(np.float32)
        paint(rgb, c["frame"] if fresh_drop else c["eye"], smirk.astype(np.float32) * front_f * (0.65 + 0.45 * st["bass"]) * d_gain, af)

        # F. Kick: quantized violet/cyan pixel blocks punching UP all four posts!
        if st["kick_t"] < 0.75:
            pi = st["posts"]
            step_y = np.floor((-1.0 + 2.1 * (st["kick_t"] / 0.75)) * 5.0) / 5.0
            blk = (np.abs(qy[pi] - step_y) < 0.22).astype(np.float32) * (1.0 - st["kick_t"] / 0.75)
            fw = np.where(z[pi] > 0.5, 1.15, 0.65).astype(np.float32)
            paint(rgb, c["custard"] if act == 2 else c["attitude"], blk * fw * 1.05 * d_gain, pi)

        # G. Snare: crisp white pixel crosshairs on front & upper corners
        if st["snare_t"] < 0.55:
            fc = st["front_corners"]
            paint(rgb, c["eye"], np.full(fc.size, (1.0 - st["snare_t"] / 0.55) * 1.10 * d_gain, np.float32), fc)

        # H. Sharp violet turn-accent on each 90° jerk
        if st["jerk_flash"] > 0.08:
            fp = st["front_posts"]
            paint(rgb, c["attitude"], np.full(fp.size, st["jerk_flash"] * 0.85 * d_gain, np.float32), fp)

    # Drop CLUNK impact + frozen custard shatter burst across all corners
    if st["clunk"] > 0.05:
        fi = st["faces"][0]
        band = np.abs(np.abs(st["face_y"][0] - 0.42) - (1.0 - st["clunk"]) * 0.95) < 0.20
        paint(rgb, c["frame"], band.astype(np.float32) * st["clunk"] * 1.30, fi)
        paint(rgb, c["eye"], (np.abs(st["face_y"][0] - 0.42) < 0.16).astype(np.float32) * (st["clunk"] ** 1.3) * 1.20, fi)

    if st["shatter"] > 0.08 and k_cust > 0.05:
        ci = st["corners"]
        paint(rgb, c["custard"], np.full(ci.size, st["shatter"] * 0.95 * alive * min(1.2, k_cust), np.float32), ci)

    rgb *= s.light

    # --- 3. HERO: KOAN Sound neuro-stab / vocal hits punch bright pixel lens-glints on front -----
    if h.level > 0.14 or st["glint_flash"] > 0.14:
        ft = st["front_top"]
        hx = (np.floor(h.pitch * 6.0) / 3.0 - 1.0) * 0.85
        hit = (np.abs(qx[ft] - hx) < (0.26 * k_glint)).astype(np.float32)
        h_gain = (0.78 * h.level + 0.68 * st["glint_flash"]) * alive * s.hero_light * (1.20 if raging else 0.78)
        paint(rgb, c["eye"], hit * h_gain, ft)
        paint(rgb, c["frame"], (np.abs(qx[ft] - hx) < (0.40 * k_glint)).astype(np.float32) * h_gain * 0.48, ft)
