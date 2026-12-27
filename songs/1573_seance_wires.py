"""A seance with the wires showing. A dark hovering table floats a hand above the floor,
traced by a spooky violet rim with small pale bone-white fingertips spaced neatly around its
edge and thin tarnished-brass puppet wires rising up the front posts. As Spor's haunted track
builds, sharp spirit knocks rap from inside a different post each time and the table tips
toward whichever post answered. Before a drop the parlor hushes and the wires pull taut. At
the drop a ragged phosphor-green and green-white cheesecloth ghost reels out of a front top
corner and flies the entire cube while the hovering table breaks loose from the floor and
chases it through pitching levitations, swirling vortexes, and poltergeist post slams."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Haunt Me",
    "artist": "Spor",
    "bpm": 173.0,
    "seconds": 384,
}
SWATCHES = {
    "ectoplasm": "#24ff68",
    "ghost": "#d4ffe2",
    "finger": "#f7ebd2",
    "wire": "#c98b32",
    "table": "#6824ff",
}
KNOBS = {
    "tilt": Knob(1.0, 0.3, 1.8),
    "shroud": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "knock": Pad("fire", "finger"),
    "haunt": Pad("hold", "ectoplasm"),
}


def _loop_pos(x, y):
    ax, ay = np.abs(x), np.abs(y)
    horiz = ay >= ax
    pos = np.where(
        horiz,
        np.where(y < 0, (x + 1.0) * 0.5, 2.0 + (1.0 - x) * 0.5),
        np.where(x > 0, 1.0 + (y + 1.0) * 0.5, 3.0 + (1.0 - y) * 0.5),
    )
    return (pos % 4.0).astype(np.float32)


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
    diags = np.flatnonzero(cube.diagonals)
    f_diags = np.flatnonzero(cube.diagonals & (nz > 0.5))

    # Thin outer chord of the two front posts for "the wires showing"
    outer_fp = cube.posts & (nz > 0.72) & ((np.abs(x) + np.abs(z)) > 2.48)
    wires = np.flatnonzero(outer_fp)

    # Individual posts: 0=front-left, 1=front-right, 2=back-right, 3=back-left
    post_ids = [
        np.flatnonzero(cube.posts & (nx < 0) & (nz > 0)),
        np.flatnonzero(cube.posts & (nx > 0) & (nz > 0)),
        np.flatnonzero(cube.posts & (nx > 0) & (nz < 0)),
        np.flatnonzero(cube.posts & (nx < 0) & (nz < 0)),
    ]
    post_dirs = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]

    return {
        "hero": Hero("stab", 280, 720),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain.astype(np.float32),
        "around": (at.around * 2.0 * np.pi).astype(np.float32),
        "front": front,
        "back": back,
        "depth": depth,
        "f_u": _loop_pos(nx[front], ny[front]),
        "b_u": _loop_pos(nx[back], ny[back]),
        "d_z": ((nz[depth] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y": y[posts],
        "p_front": (nz[posts] > 0.0).astype(np.float32),
        "f_posts": f_posts,
        "f_rails": f_rails,
        "fr_x": x[f_rails],
        "wires": wires,
        "w_y": y[wires],
        "post_ids": post_ids,
        "post_y": [y[p] for p in post_ids],
        "post_dirs": post_dirs,
        "diags": diags,
        "f_diags": f_diags,
        # dynamic state
        "clock": 0.0,
        "ghost_u": 2.4,      # ghost position on front loop [0, 4)
        "tbl_y": -0.68,      # hovering table height (metres)
        "tilt_x": 0.0,
        "tilt_z": 0.14,
        "knock_post": 0,     # which post is answering with knocks
        "knock_t": 9.0,      # beats since last knock burst
        "knock_y": 0.0,
        "reel_t": 99.0,      # beats since drop ghost reeled out
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "stab": 0.0,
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
            clock=0.0, ghost_u=2.4, tbl_y=-0.68, tilt_x=0.0, tilt_z=0.14,
            knock_post=0, knock_t=9.0, reel_t=99.0, kick_t=9.0, snap_t=9.0,
            bass=0.0, stab=0.0, note_t=9.0, step_n=0, pad_cd=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy + 0.10)
    tilt_k = float(f.knob["tilt"])
    shroud_k = float(f.knob["shroud"])
    st["clock"] += beats * way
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
    st["stab"] += (h.level - st["stab"]) * (1.0 - np.exp(-beats / 0.35))
    st["note_t"] = 0.0 if h.note else min(9.0, st["note_t"] + beats)
    note_flash = float(np.exp(-st["note_t"] / 0.55))

    # Spirit knocks trigger on hero notes, snares, or the knock pad (weighted toward front posts!)
    knock_trig = False
    if f.pad["knock"].pressed and st["pad_cd"] > 0.38:
        knock_trig = True
        st["pad_cd"] = 0.0
    elif (h.note or ear.snap) and st["knock_t"] > 1.35:
        knock_trig = True
    if knock_trig:
        # Cycle posts: front-left (0), front-right (1), front-left (0), back-right (2), front-right (1), back-left (3)
        seq = (0, 1, 0, 2, 1, 3)
        st["knock_post"] = seq[st["step_n"] % len(seq)]
        st["knock_t"] = 0.0
        st["knock_y"] = -0.35 + 0.95 * ((st["step_n"] * 0.37) % 1.0)
    st["knock_t"] = min(9.0, st["knock_t"] + beats)

    # --- drop & haunt triggers ----------------------------------------------------------------
    if s.drop:
        st["reel_t"] = 0.0
        st["ghost_u"] = 2.0  # reels straight out of front-top-right corner!
        st["step_n"] = 0
    st["reel_t"] = min(99.0, st["reel_t"] + beats)

    raging = (s.storm > 0.45 and s.drops > 0) or st["reel_t"] < 8.0 or f.pad["haunt"].held
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    # --- build tightening before a drop: parlor hushes & wires pull taut ----------------------
    pre_drop = 0.0
    if s.togo < 13.0 and s.since > 16.0:
        pre_drop = float(np.clip((13.0 - s.togo) / 11.5, 0.0, 1.0))
    elif not raging and ear.lift > 0.48 and s.calm < 4.0:
        pre_drop = float(np.clip((ear.lift - 0.48) * 0.85, 0.0, 0.55))
    build_scale = 1.0 - 0.72 * (pre_drop ** 1.2)

    # --- ghost flight & hovering table chase kinematics ---------------------------------------
    ghost_speed = (0.85 + 0.45 * drive) * (1.28 if second else 1.0)
    st["ghost_u"] = (st["ghost_u"] + way * beats * ghost_speed) % 4.0

    # Ghost approximate (x, y) on front face for the table to chase!
    gu = st["ghost_u"]
    if gu < 1.0:
        gx, gy = -1.3 + 2.6 * gu, -1.3
    elif gu < 2.0:
        gx, gy = 1.3, -1.3 + 2.6 * (gu - 1.0)
    elif gu < 3.0:
        gx, gy = 1.3 - 2.6 * (gu - 2.0), 1.3
    else:
        gx, gy = -1.3, 1.3 - 2.6 * (gu - 3.0)

    if raging:
        # Table breaks free off the floor and CHASES the ghost up and down!
        if act == 1:
            # Poltergeist levitation: rises to ceiling and slams down every 2 bars
            ph = (st["clock"] % 8.0) / 8.0
            goal_y = -0.85 + 1.85 * (ph if ph < 0.78 else (1.0 - (ph - 0.78) / 0.22) ** 2)
        else:
            goal_y = 0.55 * gy + 0.35 * np.sin(st["clock"] * 0.7)
        goal_tx = np.clip(0.32 * (gx / 1.3) * tilt_k, -0.58, 0.58)
        goal_tz = np.clip((0.22 + 0.26 * np.cos(st["clock"] * 0.9)) * tilt_k, -0.55, 0.55)
    else:
        # Hovering a hand above the floor (-0.68 m), tipping toward whichever post just knocked!
        dx_k, dz_k = st["post_dirs"][st["knock_post"]]
        tip_str = (0.20 + 0.24 * float(np.exp(-st["knock_t"] / 2.2)) + 0.14 * pre_drop) * tilt_k
        goal_y = -0.68 + 0.18 * np.sin(st["clock"] * 0.45) + 0.16 * float(np.exp(-st["kick_t"] / 0.35)) * drive
        goal_tx = np.clip(dx_k * tip_str, -0.45, 0.45)
        goal_tz = np.clip(dz_k * tip_str, -0.45, 0.45)

    st["tbl_y"] += (goal_y - st["tbl_y"]) * (1.0 - np.exp(-beats / (0.28 if raging else 0.75)))
    st["tilt_x"] += (goal_tx - st["tilt_x"]) * (1.0 - np.exp(-beats / 0.40))
    st["tilt_z"] += (goal_tz - st["tilt_z"]) * (1.0 - np.exp(-beats / 0.40))

    # ==========================================================================================
    # 1) THE HOVERING ROUND BLACK TABLE (tilting violet rim + pale spaced fingertips + wires)
    # ==========================================================================================
    world_lvl = alive * build_scale * (1.18 if raging else 0.90)
    d_tbl = st["y"] - (st["tbl_y"] + st["tilt_x"] * st["x"] + st["tilt_z"] * st["z"])
    rim_half = (0.24 if raging else 0.16) + 0.06 * float(np.exp(-st["kick_t"] / 0.30))
    on_rim = np.clip((rim_half - np.abs(d_tbl)) * 12.0, 0.0, 1.0)
    front_bias = np.where(st["z"] > 0.0, 1.0, 0.72 if raging else 0.30).astype(np.float32)
    _paint(rgb, None, c["table"], on_rim * front_bias * world_lvl * (1.08 if raging else 0.88), cut=0.85)

    # Small pale bone-white fingertips spaced neatly around the tilting rim (computed only on rim LEDs!)
    fing_band = np.clip((0.09 - np.abs(d_tbl - rim_half * 0.55)) * 22.0, 0.0, 1.0)
    kf = np.flatnonzero(fing_band > 0.01)
    if kf.size:
        fing_dots = np.clip((np.cos(st["around"][kf] * 8.0 + 0.35 * np.sin(st["clock"] * 0.8)) - 0.58) * 5.0, 0.0, 1.0)
        fing_pow = alive * (0.80 + 0.35 * st["stab"]) * (0.55 + 0.45 * build_scale)
        _paint(rgb, kf, c["finger"], fing_band[kf] * fing_dots * front_bias[kf] * fing_pow * 1.15, cut=0.92)

    # When hovering low pre-drop, show 5 tiny spaced pale fingertips along the front bottom edge too!
    if not raging:
        fr_low = st["f_rails"][st["y"][st["f_rails"]] < 0.0]
        fx_low = st["x"][fr_low]
        f_tips = np.clip((np.cos((fx_low * 3.8 + st["tilt_x"] * 2.5) * np.pi) - 0.78) * 6.0, 0.0, 1.0)
        _paint(rgb, fr_low, c["finger"], f_tips * alive * (0.45 + 0.55 * build_scale) * 0.92, cut=0.90)

    # "With the wires showing": thin tarnished-brass suspension wires running from the table rim UP the front posts!
    w_rim_y = st["tbl_y"] + st["tilt_x"] * st["x"][st["wires"]] + st["tilt_z"] * st["z"][st["wires"]]
    above_tbl = (st["w_y"] > w_rim_y + 0.10).astype(np.float32)
    # Subtle metallic glint running down the taut wire
    glint = 0.45 + 0.55 * np.clip(np.sin(st["w_y"] * 5.0 - st["clock"] * 1.6), 0.0, 1.0)
    wire_lvl = alive * (0.48 + 0.45 * pre_drop + 0.30 * raging)
    _add(rgb, st["wires"], c["wire"], above_tbl * glint * wire_lvl)

    # ==========================================================================================
    # 2) SPIRIT KNOCKS ANSWERING FROM INSIDE A DIFFERENT POST EACH TIME
    # ==========================================================================================
    if st["knock_t"] < 2.2:
        # Crisp triple-rap envelope (knock-knock-knock!) inside the chosen post!
        kt = st["knock_t"]
        rap = max(
            float(np.exp(-((kt - 0.0) / 0.14) ** 2)),
            0.88 * float(np.exp(-((kt - 0.36) / 0.14) ** 2)),
            0.75 * float(np.exp(-((kt - 0.72) / 0.16) ** 2)),
        )
        if rap > 0.04:
            kp = st["knock_post"]
            py_k = st["post_y"][kp]
            ring_r = 0.18 + 0.32 * min(1.0, kt * 0.8)
            knock_m = np.clip((ring_r - np.abs(py_k - st["knock_y"])) * 14.0, 0.0, 1.0)
            _paint(rgb, st["post_ids"][kp], c["finger"], knock_m * rap * alive * 1.25, cut=0.92)
            # Subtle eerie green aura right around the knock
            aura_m = np.clip((ring_r * 1.6 - np.abs(py_k - st["knock_y"])) * 8.0, 0.0, 1.0) * (1.0 - knock_m)
            _add(rgb, st["post_ids"][kp], c["ectoplasm"], aura_m * rap * alive * 0.55)

    # ==========================================================================================
    # 3) DROP: THE CHEESECLOTH GHOST REELS OUT & FLIES THE ENTIRE FRAME + POLTERGEIST CHAOS!
    # ==========================================================================================
    if raging:
        open_w = alive * build_scale * (0.95 + 0.45 * s.storm)
        # 1) Ragged cheesecloth veil streaming behind the flying ghost along depth & back rails!
        # Back-face mirror ghost (huge in Drop 2+)
        b_gu = (st["ghost_u"] + (2.0 if second else 1.4)) % 4.0
        b_trail = (b_gu - st["b_u"]) % 4.0
        b_len = (1.15 + 0.45 * st["bass"]) * min(1.4, shroud_k)
        b_cheese = np.clip(1.0 - b_trail / b_len, 0.0, 1.0) * (b_trail < b_len).astype(np.float32)
        b_tatter = (0.35 + 0.65 * (np.sin(st["b_u"] * 18.0 - st["clock"] * 4.5 + st["grain"][st["back"]] * 6.0) > -0.25))
        _paint(rgb, st["back"], c["ectoplasm"], b_cheese * b_tatter * open_w * 0.95, cut=0.88)

        # Cheesecloth wisps streaming along depth rails from front to back
        d_wisp = np.clip((np.sin((st["d_z"] * 4.5 - st["clock"] * 2.4) * np.pi) - 0.05) * 3.0, 0.0, 1.0)
        _add(rgb, st["depth"], c["ectoplasm"], d_wisp * (0.45 + 0.60 * st["bass"]) * open_w * 0.85)

        # 2) Scene choreography every 8 bars
        if act == 2 or second:
            # Swirling 3D cheesecloth sheet slicing the whole cube with tattered phosphor edges!
            yaw = st["clock"] * (0.38 if second else 0.28)
            tilt_s = 0.62 + 0.35 * np.sin(st["clock"] * 0.25)
            d_shroud = slab(turned(st["xyz"], yaw, tilt_s, 0.22), 0.14 + 0.08 * st["bass"])
            ks = np.flatnonzero(d_shroud < 0.06)
            if ks.size:
                ds = d_shroud[ks]
                tatter = (np.sin(st["x"][ks] * 6.0 + st["y"][ks] * 6.0 - st["clock"] * 3.8 + st["grain"][ks] * 4.0) > -0.10).astype(np.float32)
                _paint(rgb, ks, c["ectoplasm"], inside(ds, 0.025) * tatter * open_w * 0.88, cut=0.86)
                _paint(rgb, ks, c["ghost"], inside(np.abs(ds) - 0.032, 0.015) * tatter * open_w * 0.95, cut=0.90)
        elif act == 3:
            # Possessed posts: alternating phosphor-green spirit pillars shooting up front & back posts!
            pick = st["step_n"] % 4
            _add(rgb, st["post_ids"][pick], c["ectoplasm"], np.ones(len(st["post_ids"][pick]), np.float32) * open_w * 0.95)
            _add(rgb, st["post_ids"][(pick + 2) % 4], c["table"], np.ones(len(st["post_ids"][(pick + 2) % 4]), np.float32) * open_w * 0.85)

        # 3) Heavy Spor Neurofunk Drums in the drop!
        if st["kick_t"] < 0.95:
            # Poltergeist slam wave blasting outward from the hovering table up & down all 4 posts!
            spread_k = 1.45 * st["kick_t"]
            p_wave = np.clip((0.24 - np.abs(np.abs(st["p_y"] - st["tbl_y"]) - spread_k)) * 12.0, 0.0, 1.0)
            fade_k = max(0.0, 1.0 - st["kick_t"] / 0.95)
            _paint(rgb, st["posts"], c["ghost"], p_wave * fade_k * open_w * 1.10, cut=0.85)
        if st["snap_t"] < 0.68:
            sf = max(0.0, 1.0 - st["snap_t"] / 0.68)
            sx = st["snap_dir"] * (-1.3 + 2.8 * min(1.0, st["snap_t"] * 1.9))
            crack = np.clip((0.30 - np.abs(st["fr_x"] - sx)) * 10.0, 0.0, 1.0) * sf
            _paint(rgb, st["f_rails"], c["ghost"], crack * open_w * 1.05, cut=0.90)
            rgb[st["diags"]] += c["ectoplasm"] * (sf * open_w * 0.90)

        # Initial ghost reel-out explosion from front-top-right corner on drop!
        if st["reel_t"] < 2.6:
            reel_r = 1.65 * st["reel_t"]
            c7 = np.array([1.3, 1.3, 1.3], np.float32)
            dist_r = np.linalg.norm(st["xyz"] - c7, axis=1)
            shell = np.clip((0.35 - np.abs(dist_r - reel_r)) * 9.0, 0.0, 1.0) * max(0.0, 1.0 - st["reel_t"] / 2.6)
            _paint(rgb, None, c["ghost"], shell * alive * 1.25, cut=0.92)
    else:
        # Pre-drop drum presence (when drums roll in verse/up sections): moody & tense!
        if drive > 0.22:
            if st["snap_t"] < 0.60:
                sf = max(0.0, 1.0 - st["snap_t"] / 0.60)
                rgb[st["f_diags"]] += c["wire"] * (sf * drive * alive * build_scale * 0.45)

    # Apply Score pre-drop blackout to parlor; flying ghost / front hero stays brightest!
    rgb *= s.light

    # ==========================================================================================
    # 4) HERO: THE FLYING CHEESECLOTH GHOST ON THE FRONT FACE (subtle wisp pre-drop, huge in drop!)
    # ==========================================================================================
    hero_pow = alive * s.hero_light * (0.85 + 0.42 * max(st["stab"], note_flash))
    if raging:
        # Long ragged green-white cheesecloth ghost flying rapidly around the front face!
        f_trail = (st["ghost_u"] - st["f_u"]) % 4.0
        g_len = (1.35 + 0.45 * st["bass"] + 0.30 * note_flash) * min(1.45, shroud_k)
        in_tail = (f_trail < g_len).astype(np.float32)
        taper = np.clip(1.0 - f_trail / g_len, 0.0, 1.0) * in_tail
        # Ragged cheesecloth texture: solid bright head, tattered flowing wisps in tail!
        head = np.clip((0.24 - f_trail) * 14.0, 0.0, 1.0)
        tatter = np.where(f_trail < 0.24, 1.0, np.clip((np.sin(st["f_u"] * 18.0 - st["clock"] * 5.0 + st["grain"][st["front"]] * 5.0) + 0.35) * 1.6, 0.0, 1.0))
        _paint(rgb, st["front"], c["ectoplasm"], taper * tatter * hero_pow * 1.18, cut=0.92)
        _paint(rgb, st["front"], c["ghost"], np.maximum(head, taper * tatter * 0.45 * note_flash) * hero_pow * 1.25, cut=0.95)
    else:
        # Before drop: eerie small green-white wisp peeking out of the front-top corner on stabs!
        f_dist = np.abs((st["f_u"] - 2.0 + 2.0) % 4.0 - 2.0)
        peek_r = 0.20 + 0.22 * max(st["stab"], note_flash) + 0.14 * pre_drop
        peek = np.clip((peek_r - f_dist) * 10.0, 0.0, 1.0)
        _paint(rgb, st["front"], c["ectoplasm"], peek * hero_pow * 0.85, cut=0.88)
        _paint(rgb, st["front"], c["ghost"], np.clip((peek_r * 0.45 - f_dist) * 18.0, 0.0, 1.0) * hero_pow * 1.05, cut=0.94)

    f.light("knock", c["finger"], 0.25 + 0.75 * float(st["knock_t"] < 1.0))
    f.light("haunt", c["ectoplasm"], 0.25 + 0.75 * float(raging))
