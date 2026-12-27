"""An old beige computer that wakes up smiling: two chunky square eyes in the top front corners
and a crooked blocky mouth along the bottom edge blink in soft putty beige. In quiet stretches
it keeps losing its place, glancing aside and frowning in CRT amber. Before a drop it narrows to
a blinking disk prompt. The drop posts a vivid sky-blue floppy disk straight through the bottom
edge: the grin snaps ear to ear up both front posts while chunky sky-blue data blocks bounce
across the side rails, corners, and top scanline to the beat."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Happy Music", "artist": "Supershy", "bpm": 124.0, "seconds": 232}
SWATCHES = {
    "putty": "#dfd0b0",
    "cream": "#fff4d8",
    "amber": "#f08214",
    "disk": "#0098ff",
    "sky": "#3cc8ff",
}
KNOBS = {
    "smile": Knob(1.0, 0.3, 1.5),
    "disk": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "insert": Pad("fire", "disk"),
    "frown": Pad("hold", "amber"),
}


def paint(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        rgb[idx[lit]] += tone * much[lit].astype(np.float32)[:, None]


def stamp_over(rgb, idx, tone, much):
    """Overwrite existing colour cleanly so vivid sky-blue isn't washed to white by putty."""
    lit = np.flatnonzero(much > 0.02)
    if lit.size:
        w = np.clip(much[lit], 0.0, 1.0).astype(np.float32)[:, None]
        k = idx[lit]
        rgb[k] = rgb[k] * (1.0 - 0.85 * w) + tone * much[lit].astype(np.float32)[:, None]


def blocks(coord, count=6, duty=0.62, phase=0.0):
    """Chunky pixel-block quantization with hard dark gaps between blocks."""
    u = (coord * count + phase) % 1.0
    return (u < duty).astype(np.float32)


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ap = np.abs(cube.xyz)
    outer = (ap > 1.24).sum(axis=1) >= 2

    front = z > 0.78
    eye_l = np.flatnonzero(front & (x < -0.52) & (y > 0.50))
    eye_r = np.flatnonzero(front & (x > 0.52) & (y > 0.50))
    eye_l_slit = (np.abs(y[eye_l] - 0.88) < 0.14).astype(np.float32)
    eye_r_slit = (np.abs(y[eye_r] - 0.88) < 0.14).astype(np.float32)

    mouth_rail = np.flatnonzero(front & (y < -0.78))
    cheek_l = np.flatnonzero(front & (x < -0.78) & cube.posts)
    cheek_r = np.flatnonzero(front & (x > 0.78) & cube.posts)
    front_top = np.flatnonzero(front & (y > 0.78) & (~cube.corners))

    bottom_all = np.flatnonzero(y < -0.78)
    side_rails = np.flatnonzero((np.abs(x) > 0.78) & (~cube.posts) & (np.abs(z) < 0.88))
    side_posts = np.flatnonzero((z < -0.78) & cube.posts)
    back_rails = np.flatnonzero((z < -0.78) & (~cube.posts))
    rear_corners = np.flatnonzero((z < -0.78) & cube.corners)
    top_all = np.flatnonzero((y > 0.78) & outer)

    return {
        "hero": Hero("stab", 320, 1400),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "outer": outer,
        "eye_l": eye_l,
        "eye_r": eye_r,
        "eye_l_slit": eye_l_slit,
        "eye_r_slit": eye_r_slit,
        "mouth_rail": mouth_rail,
        "cheek_l": cheek_l,
        "cheek_r": cheek_r,
        "front_top": front_top,
        "bottom_all": bottom_all,
        "side_rails": side_rails,
        "side_posts": side_posts,
        "back_rails": back_rails,
        "rear_corners": rear_corners,
        "top_all": top_all,
        "grain": at.grain,
        "clock": 0.0,
        "beat_n": 0,
        "kick": 9.0,
        "snap": 9.0,
        "stab": 0.0,
        "bass": 0.0,
        "blink": 9.0,
        "next_blink": 6.0,
        "frown": 0.0,
        "happy": 0.0,
        "was_groove": False,
        "disk_t": 99.0,
        "disk2_t": 99.0,
        "flip": 1.0,
        "slot_flash": 0.0,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, beat_n=0, kick=9.0, snap=9.0, stab=0.0, bass=0.0,
            blink=9.0, next_blink=5.0, frown=0.0, happy=0.0, was_groove=False,
            disk_t=99.0, disk2_t=99.0, slot_flash=0.0,
        )

    alive = min(1.0, 0.22 + 3.0 * f.energy) if f.energy > 0.01 else 0.14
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
        st["stab"] = 1.0
    st["stab"] *= np.exp(-beats / 0.55)

    st["blink"] += beats
    if st["blink"] > st["next_blink"]:
        st["blink"] = 0.0
        st["next_blink"] = 6.0 + float((st["beat_n"] * 7 + 3) % 7)

    # Groove covers both marked Chorus 1 (even early at 17.5s before s.drops increments!) and post-drop storms
    in_chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    raging = (s.storm > 0.52 and (s.drops > 0 or in_chorus)) or (s.drive > 0.78 and in_chorus)
    # Post a sky-blue disk whenever a drop hits OR when entering the first chorus!
    entered_groove = raging and not st["was_groove"]
    st["was_groove"] = raging

    if s.drop or entered_groove or f.pad["insert"].pressed:
        st["disk_t"] = 0.0
        st["slot_flash"] = 1.0
        if s.drop or s.drops >= 1:
            st["disk2_t"] = -2.0  # big drop posts a twin disk 2 beats later!
    st["disk_t"] += beats
    st["disk2_t"] += beats
    st["slot_flash"] *= np.exp(-beats / 0.95)

    target_happy = 1.0 if (raging and not f.pad["frown"].held) else 0.0
    st["happy"] += (target_happy - st["happy"]) * (1.0 - np.exp(-beats / (0.18 if target_happy > st["happy"] else 1.5)))
    happy = st["happy"]

    # Outside the drop/chorus, alternate clearly between waking-up putty smile and amber frown/glitch
    losing_place = (not raging) and (((st["beat_n"] // 12) % 2 == 1) and s.togo > 8.0)
    want_frown = 1.0 if (f.pad["frown"].held or losing_place) else 0.0
    st["frown"] += (want_frown - st["frown"]) * (1.0 - np.exp(-beats / 0.30))
    frown = st["frown"]

    # Hold build down in the last 8 beats before a drop so the drop opens wide
    build_hold = 1.0
    if not raging and s.togo < 8.5 and s.since > 4:
        build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.22, 1.0))

    kick_hit = float(np.exp(-st["kick"] / 0.34))
    snap_hit = float(np.exp(-st["snap"] / 0.30))
    go = s.drive * alive
    smile_k = k["smile"]
    disk_k = k["disk"]
    act = (s.scene + s.drops) % 4
    block8 = (st["beat_n"] // 8) % 2
    block16 = (st["beat_n"] // 16) % 2

    face_col = c["putty"] * (1.0 - frown) + c["amber"] * frown
    face_hi = c["cream"] * (1.0 - 0.70 * frown) + c["amber"] * (0.70 * frown)

    # =========================================================================
    # 1. VIVID SKY-BLUE DRIVE BAYS & DATA CASCADE (Drop / Chorus)
    # =========================================================================
    if happy > 0.02:
        sr = st["side_rails"]
        sz = st["z"][sr]
        sy = st["y"][sr]
        dir_sign = 1.0 if (block8 == 0) else -1.0
        speed = (0.75 if s.drops < 1 else 1.15) * dir_sign
        if act in (0, 2):
            data = blocks(sz * 1.5, count=3, duty=0.52 + 0.16 * st["bass"], phase=-t * speed * 0.48)
            side_w = happy * alive * disk_k * (0.55 + 0.65 * kick_hit + 0.38 * st["bass"])
            paint(rgb, sr, c["disk"], data * side_w)
            paint(rgb, sr, c["sky"], data * (sy > 0) * happy * alive * disk_k * 0.45 * snap_hit)
        else:
            reach = 0.95 - (0.45 + 0.95 * kick_hit + 0.55 * st["bass"])
            bar = ((sz > reach) & (blocks(sz * 2.4, count=3, duty=0.60) > 0.5)).astype(np.float32)
            paint(rgb, sr, c["disk"], bar * happy * alive * disk_k * 1.10)
            paint(rgb, sr, c["sky"], bar * happy * alive * disk_k * 0.40 * st["stab"])

        # Top front rail: crisp sky-blue cursor sweep on snare & bouncing pixel blocks
        ft = st["front_top"]
        fx = st["x"][ft]
        if st["snap"] < 0.75:
            cur = (st["snap"] * 2.6 - 1.0) * st["flip"]
            cursor = np.clip((0.32 - np.abs(fx - cur)) * 10.0, 0.0, 1.0) * (1.0 - st["snap"] / 0.75)
            paint(rgb, ft, c["disk"], cursor * happy * alive * disk_k * 1.20)
            paint(rgb, ft, c["sky"], (cursor > 0.6).astype(np.float32) * happy * alive * disk_k * 0.55)
        if act in (1, 2, 3) or s.drops >= 1:
            top_blks = blocks(fx, count=4, duty=0.46, phase=t * 0.40 * st["flip"])
            paint(rgb, ft, c["disk"], top_blks * happy * alive * disk_k * (0.45 + 0.65 * st["stab"]))

        # Rear posts & rear rails: chunky sky-blue casing vents bouncing on kick & bass!
        bp = st["side_posts"]
        by = st["y"][bp]
        b_blks = blocks(by, count=4, duty=0.52 if (block16 == 1 or act in (2, 3)) else 0.36, phase=-t * 0.55)
        paint(rgb, bp, c["disk"], b_blks * happy * alive * disk_k * (0.45 + 0.58 * kick_hit))
        br = st["back_rails"]
        bx = st["x"][br]
        r_blks = blocks(bx + 1.0, count=5, duty=0.50, phase=t * 0.40 * dir_sign)
        paint(rgb, br, c["disk"], r_blks * happy * alive * disk_k * (0.38 + 0.52 * st["bass"]))

        # Off-beat hat cyan pixel ticks on top outer edges
        if ear.air > 0.25 and go > 0.2:
            ta = st["top_all"]
            ticks = ((st["grain"][ta] + 0.37 * int(t * 4)) % 1.0) < 0.08 * ear.air
            paint(rgb, ta, c["sky"], ticks.astype(np.float32) * happy * go * 0.90)
    else:
        # Quiet beige CRT casing corners in back so the 3D monitor silhouette holds gently
        rc = st["rear_corners"]
        paint(rgb, rc, face_col, np.full(rc.size, 0.28 * alive * build_hold, np.float32))

    # Global pre-drop fade
    rgb *= s.light

    # =========================================================================
    # 2. THE COMPUTER FACE ON THE FRONT PLANE (Hero! Always crisp, z > 0)
    # =========================================================================
    face_w = alive * s.hero_light * (build_hold if not raging else 1.0)
    blinking = st["blink"] < 0.36
    wink_l = (happy > 0.5) and (act == 1) and ((st["beat_n"] // 4) % 2 == 0) and (st["kick"] < 0.45)
    wink_r = (happy > 0.5) and (act == 1) and ((st["beat_n"] // 4) % 2 == 1) and (st["kick"] < 0.45)

    # TWO CHUNKY SQUARE EYES (top-left & top-right front corners)
    for idx_eye, slit_mask, is_closed, side_sign in (
        (st["eye_l"], st["eye_l_slit"], blinking or wink_l, -1.0),
        (st["eye_r"], st["eye_r_slit"], blinking or wink_r, 1.0),
    ):
        ey = st["y"][idx_eye]
        ex = st["x"][idx_eye]
        if is_closed:
            shape = slit_mask
        elif frown > 0.55 and happy < 0.3:
            glitch = 1.0 if ((int(t * 4) + (0 if side_sign < 0 else 1)) % 5 != 0) else 0.35
            shape = ((ey > 0.68) & (np.abs(ex) > 0.64)).astype(np.float32) * glitch
        else:
            drop_tall = 0.52 - 0.16 * happy * (0.4 + 0.6 * kick_hit) * smile_k
            shape = (ey > drop_tall).astype(np.float32)
            shape *= np.where(ey > 0.76, 1.0, blocks(ey * 3.0, count=2, duty=0.72))

        eye_bright = face_w * (0.85 + 0.35 * st["stab"] + 0.25 * kick_hit * happy)
        paint(rgb, idx_eye, face_col, shape * eye_bright)
        if happy > 0.4 and (st["stab"] > 0.25 or kick_hit > 0.5):
            # Sky-blue sparkle pupil highlight in the happy eyes!
            pupil = (ey > 0.76) & (np.abs(ex) < 0.88)
            stamp_over(rgb, idx_eye, c["disk"], (shape * pupil) * happy * face_w * disk_k * (0.65 + 0.45 * st["stab"]))
        elif st["stab"] > 0.15:
            paint(rgb, idx_eye, face_hi, shape * slit_mask * face_w * 0.55 * st["stab"])

    # THE MOUTH (front bottom rail + ear-to-ear cheeks climbing both front posts!)
    mr = st["mouth_rail"]
    mx = st["x"][mr]
    if happy > 0.35:
        # Alternating warm putty grin blocks + vivid sky-blue pixel teeth/slot underglow!
        m_blocks = blocks(mx + 1.0, count=5, duty=0.68)
        m_pow = face_w * (0.90 + 0.32 * kick_hit + 0.25 * st["stab"])
        paint(rgb, mr, face_col, m_blocks * m_pow)
        # Vivid sky-blue glowing in the disk-slot gaps between the grin blocks!
        stamp_over(rgb, mr, c["disk"], (1.0 - m_blocks) * happy * face_w * disk_k * (0.78 + 0.45 * st["bass"]))

        # BOTH CHEEKS climb boldly UP the front posts ("ear to ear"!)
        grin_h = -0.98 + (1.04 + 0.44 * kick_hit + 0.28 * st["stab"]) * smile_k * happy
        for ch_idx in (st["cheek_l"], st["cheek_r"]):
            cy = st["y"][ch_idx]
            in_grin = (cy < grin_h) & (cy > -0.98)
            ch_blk = blocks(cy + 1.0, count=4, duty=0.70) * in_grin
            paint(rgb, ch_idx, face_col, ch_blk * face_w * (0.88 + 0.32 * kick_hit))
            # Top block of each ear-to-ear cheek is crisp vivid sky-blue!
            tip = (np.abs(cy - grin_h) < 0.18).astype(np.float32)
            stamp_over(rgb, ch_idx, c["disk"], tip * happy * face_w * disk_k * (0.95 + 0.35 * st["stab"]))
    else:
        if build_hold < 0.65:
            # Blinking sky-blue disk slot prompt right before the drop!
            blink_cur = 1.0 if (int(t * 4) % 2 == 0) else 0.25
            slot = (np.abs(mx) < 0.42 * build_hold + 0.14).astype(np.float32) * blink_cur
            stamp_over(rgb, mr, c["disk"], slot * alive * s.hero_light * 1.15)
        elif frown > 0.5:
            frown_blk = blocks(mx + 1.0, count=4, duty=0.56, phase=0.15 * np.sin(2.0 * t)) * (np.abs(mx) > 0.22)
            paint(rgb, mr, c["amber"], frown_blk * face_w * (0.82 + 0.35 * st["stab"]))
            cl = st["cheek_l"]
            cy = st["y"][cl]
            droop = ((cy < -0.58) & (cy > -0.96)).astype(np.float32)
            paint(rgb, cl, c["amber"], droop * face_w * 0.68)
        else:
            # Waking up smiling: soft putty-beige crooked blocky mouth!
            crook_blk = blocks(mx + 1.0, count=4, duty=0.64) * (mx > -0.68)
            paint(rgb, mr, c["putty"], crook_blk * face_w * (0.85 + 0.38 * st["stab"] + 0.25 * ear.thump * s.drive))
            cr = st["cheek_r"]
            cy = st["y"][cr]
            smirk_h = -0.32 + 0.24 * st["stab"] + 0.18 * ear.thump * s.drive
            smirk = ((cy < smirk_h) & (cy > -0.96) & (blocks(cy + 1.0, count=4, duty=0.66) > 0.5)).astype(np.float32)
            paint(rgb, cr, c["putty"], smirk * face_w * (0.88 + 0.35 * st["stab"]))
            if go > 0.25:
                cl = st["cheek_l"]
                cy = st["y"][cl]
                tap = ((cy < -0.58 + 0.26 * kick_hit) & (cy > -0.96)).astype(np.float32)
                stamp_over(rgb, cl, c["disk"], tap * go * face_w * 0.85)

    # =========================================================================
    # 3. THE SKY-BLUE FLOPPY DISK POSTING THROUGH THE BOTTOM EDGE (drawn ON TOP!)
    # =========================================================================
    for dt_disk in (st["disk_t"], st["disk2_t"]):
        if 0.0 <= dt_disk < 3.2:
            prog = dt_disk / 2.2
            if prog < 1.25:
                disk_z = 1.15 - 2.35 * min(1.1, prog)
                ba = st["bottom_all"]
                bz = st["z"][ba]
                bx = st["x"][ba]
                in_disk = np.clip((0.52 - np.abs(bz - disk_z)) * 12.0, 0.0, 1.0)
                shutter = in_disk * (np.abs(bx) < 0.36) * (bz > disk_z - 0.14)
                fade = float(np.clip(1.3 - prog, 0.0, 1.0))
                stamp_over(rgb, ba, c["disk"], in_disk * fade * 1.35 * disk_k)
                paint(rgb, ba, c["sky"], shutter * fade * 0.85 * disk_k)

    if st["slot_flash"] > 0.04:
        mr = st["mouth_rail"]
        stamp_over(rgb, mr, c["disk"], np.full(mr.size, st["slot_flash"] * 0.95 * disk_k, np.float32))

    f.light("insert", c["disk"], 0.25 + 0.75 * max(happy, st["slot_flash"]))
    f.light("frown", c["amber"], 0.25 + 0.75 * frown)
