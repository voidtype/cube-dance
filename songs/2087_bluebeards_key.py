"""Bluebeard's little key: shut doors, a forbidden room of plain cold red, and a stain that won't wash off.

A row of shut doors lines the front corridor, seen only as warm amber threshold lines along the
floor with dark doorjamb gaps between them; the smallest forbidden door sits near the front centre.
A thin burnished brass key — bow, shaft and crisp teeth — slides along the row, stepping with the
riff, hesitating at the smallest door, turning away and coming back. Before a drop, the other
thresholds dim out until only the brass key waits at the tiny keyhole.

At the drop the key turns and goes in: the forbidden door swings wide open on stark, plain cold
red. The brass key stands tall along a front post as a dark crimson stain creeps steadily up its
shaft on every kick. Every clap sweeps a crisp wipe of stark white across the key — and the stain
instantly shifts to the opposite side and begins climbing again.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Less I Know The Better", "artist": "Mau P", "bpm": 128.0, "seconds": 354}
SWATCHES = {
    "brass": "#e0a62e",
    "warm": "#ff8822",
    "red": "#e80818",
    "stain": "#96000c",
    "wipe": "#f0f4ff",
}
KNOBS = {
    "stain": Knob(1.0, 0.2, 1.8),
    "chamber": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "wipe": Pad("fire", "wipe"),
    "peek": Pad("hold", "red"),
}


def paint(rgb, tone, much, where=None):
    """Add colour only where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * a


def stamp(rgb, tone, much, where, mix=0.92):
    """Crisp colour overwrite so cold red, brass and stark white never wash into pink/yellow."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = where[lit]
        a = much[lit].astype(np.float32)
        keep = 1.0 - mix * np.clip(a, 0.0, 1.0)
        for k in range(3):
            rgb[idx, k] = rgb[idx, k] * keep + tone[k] * a


def setup(cube):
    at = Place(cube)
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    # Front floor corridor for the row of shut doors & sliding horizontal brass key
    front_bot = np.flatnonzero((nz > 0.68) & (ny < -0.80))
    fb_x = nx[front_bot]

    # Side bottom rails for extra shut doors extending into the corridor
    side_bot = np.flatnonzero((nz <= 0.68) & (nz > -0.68) & (ny < -0.80) & (np.abs(nx) > 0.78))
    sb_z = nz[side_bot]

    # Front posts (left and right) — where the tall brass key stands & the stain shifts left <-> right!
    fpost_l = np.flatnonzero(at.post & (nz > 0.68) & (nx < -0.68))
    fpost_r = np.flatnonzero(at.post & (nz > 0.68) & (nx > 0.68))
    fpost_ly = ((ny[fpost_l] + 1.0) * 0.5).astype(np.float32)  # 0 bottom -> 1 top
    fpost_ry = ((ny[fpost_r] + 1.0) * 0.5).astype(np.float32)

    # Back posts for deep cold-red chamber walls
    bpost_idx = np.flatnonzero(at.post & (nz < -0.68))
    bpost_y = ((ny[bpost_idx] + 1.0) * 0.5).astype(np.float32)

    # Front face, top rail, side rails
    front_idx = np.flatnonzero(nz > 0.68)
    front_top = np.flatnonzero((nz > 0.68) & (ny > 0.80))
    top_idx = np.flatnonzero(ny > 0.80)
    post_idx = np.flatnonzero(at.post)

    # Four shut doors along front bottom rail: three wide doors + one smallest forbidden door near x = +0.26
    # Door intervals in nx in [-1, 1]:
    #   Door 0: [-0.94, -0.50]  (wide)
    #   Door 1: [-0.36, +0.06]  (wide)
    #   Door 2 (SMALLEST FORBIDDEN DOOR): [+0.20, +0.44]  (narrow!)
    #   Door 3: [+0.58, +0.94]  (wide)
    doors_normal = (
        ((fb_x > -0.94) & (fb_x < -0.50))
        | ((fb_x > -0.36) & (fb_x < 0.06))
        | ((fb_x > 0.58) & (fb_x < 0.94))
    ).astype(np.float32)
    door_small = ((fb_x > 0.20) & (fb_x < 0.44)).astype(np.float32)
    side_doors = ((np.abs(sb_z - 0.15) < 0.24) | (np.abs(sb_z + 0.45) < 0.20)).astype(np.float32)

    # Keyhole / small-door lintel mark on the top front rail directly above the small door (x around +0.32)
    lintel_small = np.flatnonzero((nz > 0.68) & (ny > 0.80) & (np.abs(nx - 0.32) < 0.16))

    return {
        "hero": Hero("stab", 290, 900),
        "score": Score(),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "front_bot": front_bot,
        "fb_x": fb_x,
        "side_bot": side_bot,
        "doors_normal": doors_normal,
        "door_small": door_small,
        "side_doors": side_doors,
        "lintel_small": lintel_small,
        "fpost_l": fpost_l,
        "fpost_r": fpost_r,
        "fpost_ly": fpost_ly,
        "fpost_ry": fpost_ry,
        "bpost_idx": bpost_idx,
        "bpost_y": bpost_y,
        "front_idx": front_idx,
        "front_top": front_top,
        "top_idx": top_idx,
        "post_idx": post_idx,
        "grain": at.grain.astype(np.float32),
        # dynamic state
        "clock": 0.0,
        "key_x": -0.72,      # position of sliding brass key along corridor (-0.85 .. +0.85)
        "wander": 0.0,       # phase for slide -> hesitate -> turn away -> come back
        "door_open": 0.0,    # 0 shut .. 1 wide open on plain cold red
        "open_age": 99.0,
        "stain_h": 0.15,     # 0..1 how high the crimson stain has crept up the brass key
        "stain_side": 1,     # +1 = right front post, -1 = left front post (flips on every white wipe!)
        "wipe_age": 99.0,
        "wipe_dir": 1,
        "wipe_cd": 9.0,
        "kick": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "riff_idx": 0,
    }


def draw_vertical_key(rgb, idx, y01, stain_h, is_stained, power, c_brass, c_red, c_stain):
    """Draw the thin brass key standing tall along a front post: bow (top), thin shaft, two bits (bottom).

    When ``is_stained``, a cold crimson stain creeps upward from 0 to ``stain_h`` along the brass key.
    """
    # Key profile along y01 in [0, 1]:
    #   bow at top [0.76, 0.94] (bright solid brass)
    #   thin shaft [0.16, 0.76] (medium brass)
    #   two bit-teeth at [0.06, 0.12] and [0.18, 0.24] (bright brass)
    bow = (y01 >= 0.74) & (y01 <= 0.94)
    shaft = (y01 >= 0.14) & (y01 < 0.74)
    teeth = ((y01 >= 0.04) & (y01 <= 0.11)) | ((y01 >= 0.17) & (y01 <= 0.24))
    shape = np.where(bow | teeth, 1.0, np.where(shaft, 0.78, 0.0)).astype(np.float32)

    if is_stained:
        stained = y01 <= stain_h
        clean = shape * (~stained)
        wet = shape * stained
        # Wet leading meniscus of the creeping stain glows bright cold red; body behind is deep crimson
        edge = np.clip(1.0 - np.abs(y01 - stain_h) / 0.10, 0.0, 1.0) * (shape > 0.1)
        stamp(rgb, c_brass, clean * power * 1.10, idx, mix=0.95)
        stamp(rgb, c_stain, wet * power * 1.15, idx, mix=0.96)
        stamp(rgb, c_red, edge * power * 1.35, idx, mix=0.92)
    else:
        stamp(rgb, c_brass, shape * power * 1.05, idx, mix=0.94)


def draw_sliding_key(rgb, idx, x, key_x, power, c_brass, c_warm):
    """Horizontal thin brass key sliding across the front corridor: bow, thin shaft, two bits."""
    # Local offset d in [-0.30, +0.30] around key_x
    d = x - np.float32(key_x)
    bow = (d >= -0.26) & (d <= -0.15)
    shaft = (d > -0.15) & (d <= 0.22)
    teeth = ((d >= 0.08) & (d <= 0.13)) | ((d >= 0.18) & (d <= 0.23))
    shape = np.where(bow | teeth, 1.0, np.where(shaft, 0.55, 0.0)).astype(np.float32)
    # Dark margin so the brass key reads sharply even over a warm threshold line
    margin = (np.abs(d) < 0.30) & (shape < 0.05)
    if margin.any():
        rgb[idx[margin]] *= 0.22
    stamp(rgb, c_brass, shape * power, idx, mix=0.98)
    # Tiny bright brass glint on the bow
    glint = (np.abs(d + 0.20) < 0.04).astype(np.float32)
    paint(rgb, c_warm, glint * power * 0.45, idx)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, key_x=-0.72, wander=0.0, door_open=0.0, open_age=99.0,
            stain_h=0.15, stain_side=1, wipe_age=99.0, wipe_cd=9.0,
            kick=9.0, bass=0.0, flare=0.0, riff_idx=0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = 0.22 + 0.78 * min(1.0, 3.2 * f.energy)
    k_stain = f.knob["stain"]
    k_chamber = f.knob["chamber"]

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["open_age"] += beats
    st["wipe_age"] += beats
    st["wipe_cd"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["flare"] = 1.0
        st["riff_idx"] = (st["riff_idx"] + 1) % 6
    st["flare"] *= np.exp(-beats / 0.40)

    # Drop: THE KEY GOES IN AND THE FORBIDDEN DOOR OPENS ON PLAIN COLD RED!
    if s.drop:
        st["open_age"] = 0.0
        st["door_open"] = 1.0
        st["stain_h"] = 0.22
        st["stain_side"] = 1 if (s.drops % 2 == 1) else -1
        st["wipe_age"] = 99.0

    raging = s.drops > 0 and (s.storm > 0.45 or s.since < 24)
    peek = f.pad["peek"].held
    open_goal = 1.0 if (raging or peek) else 0.0
    st["door_open"] += (open_goal - st["door_open"]) * (1.0 - np.exp(-beats / (0.28 if open_goal > st["door_open"] else 2.2)))
    opened = st["door_open"]

    # Pre-drop tightening over the last 12 beats before any drop (including Drop 1 at 30.5s after loud Intro 1!)
    # Dims the other shut doors down so only the smallest forbidden door & waiting brass key remain -> huge drop lift!
    build_focus = 0.0
    if not raging and not peek and s.togo < 12.0 and s.since > 8.0:
        build_focus = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))

    scene = (s.scene + max(0, s.drops - 1)) % 4 if raging else 0
    drive = s.drive
    dim = 1.0 - 0.62 * build_focus

    # --- Every wipe of stark white shifts the stain to the other side! ---------------------------
    # Triggered on clap/snare during the drop (at most once every 2 beats so it never strobes) or via pad!
    wipe_trig = (raging and ear.snap and st["wipe_age"] > 1.75) or (f.pad["wipe"].pressed and st["wipe_cd"] > 0.42)
    if wipe_trig:
        st["wipe_age"] = 0.0
        st["wipe_cd"] = 0.0
        st["wipe_dir"] = -st["stain_side"]
        st["stain_side"] *= -1  # stain immediately shifts to the OTHER side!
        st["stain_h"] = 0.14    # starts climbing up the other side right away!

    # Stain creeps up the brass key steadily, jumping a notch on every kick!
    if opened > 0.25:
        climb = beats * (0.11 + 0.14 * drive) * k_stain
        if ear.kick:
            climb += 0.12 * k_stain
        st["stain_h"] = min(0.96, st["stain_h"] + climb)

    # --- Before the drop: thin brass key slides along the shut doors, hesitates at the smallest, -
    # --- turns away, and comes back!                                                             -
    if opened < 0.5:
        if build_focus > 0.15:
            # Approaching the drop: key glides straight to the smallest door (+0.32) and holds taut
            st["key_x"] += (0.32 - st["key_x"]) * (1.0 - np.exp(-beats / 1.4))
        else:
            # 16-beat narrative walk:
            # 0..5: slides right from door 0 (-0.72) past door 1 (-0.15) to smallest door (+0.32)
            # 5..8: hesitates right at the smallest door (+0.32, tiny nervous tremor)
            # 8..11: turns away back left to -0.45
            # 11..16: comes slowly back to the smallest door (+0.32)
            st["wander"] = (st["wander"] + beats * (0.85 + 0.35 * drive)) % 16.0
            w = st["wander"]
            if w < 5.0:
                tx = -0.72 + 1.04 * (w / 5.0)
            elif w < 8.0:
                tx = 0.32 + 0.04 * np.sin((w - 5.0) * 5.0)  # hesitates at the smallest door
            elif w < 11.0:
                tx = 0.32 - 0.77 * ((w - 8.0) / 3.0)        # turns away
            else:
                tx = -0.45 + 0.77 * ((w - 11.0) / 5.0)      # comes back
            st["key_x"] += (tx - st["key_x"]) * (1.0 - np.exp(-beats / 0.35))

    # --- 1. THE CORRIDOR OF SHUT DOORS (warm amber threshold lines under each shut door) ---------
    shut = 1.0 - opened
    if shut > 0.02:
        # Three wide doors' warm threshold lines along the front floor + side floor doors
        door_lvl = (0.72 + 0.30 * drive + 0.24 * ear.thump * drive) * alive * shut * dim
        paint(rgb, c["warm"], st["doors_normal"] * door_lvl, st["front_bot"])
        paint(rgb, c["warm"], st["side_doors"] * door_lvl * 0.68, st["side_bot"])

        # Subtle warm candlelight jamb cracks rising partway up the front corridor posts (even in breakdowns!)
        crack_lvl = (0.34 + 0.26 * drive + 0.24 * ear.thump * drive) * alive * shut * dim
        for fp, fy in ((st["fpost_l"], st["fpost_ly"]), (st["fpost_r"], st["fpost_ry"])):
            # Lower warm doorway seam + periodic brass doorframe notches pulsing on kicks
            seam = (fy < 0.42).astype(np.float32) * (1.0 - fy * 1.4)
            paint(rgb, c["warm"], seam * crack_lvl * 0.85, fp)
            jamb = ((fy * 5.0) % 1.0 < 0.34).astype(np.float32)
            k_tick = (0.28 + 0.72 * np.exp(-st["kick"] / 0.28)) * alive * shut * dim
            paint(rgb, c["brass"], jamb * k_tick * (0.32 + 0.48 * drive), fp)

        # The smallest forbidden door: eerie pulsing warm-red hairline threshold (stays lit in build!)
        small_lvl = (0.75 + 0.40 * build_focus + 0.35 * st["flare"]) * alive * shut
        small_tone = c["warm"] * (1.0 - 0.65 * build_focus) + c["red"] * (0.65 * build_focus)
        paint(rgb, small_tone, st["door_small"] * small_lvl, st["front_bot"])
        # Narrow top lintel above the smallest door so the crowd spots the tiny doorway
        li = st["lintel_small"]
        paint(rgb, small_tone, np.full(li.size, (0.58 + 0.45 * build_focus) * alive * shut, np.float32), li)

        # Note-for-note riff glints on the front top rail (works in both intro AND breakdown!)
        if st["flare"] > 0.10 and build_focus < 0.8:
            ft = st["front_top"]
            slot_x = -0.75 + 0.30 * st["riff_idx"]
            hit = np.clip(1.0 - np.abs(st["nx"][ft] - slot_x) / 0.20, 0.0, 1.0)
            paint(rgb, c["brass"], hit * st["flare"] * alive * shut * dim * 0.95, ft)

    # --- 2. THE DROP: THE FORBIDDEN DOOR OPENS ON PLAIN COLD RED! --------------------------------
    if opened > 0.02:
        # Swing-open animation during the first 1.5 beats of the drop: opens from x=+0.32 outward!
        swing = min(1.0, st["open_age"] / 1.35) if st["open_age"] < 2.0 else 1.0
        ch_lvl = opened * k_chamber * alive

        # Stark, plain cold-red open chamber on the front top & bottom doorway + deep back chamber
        fb = st["front_bot"]
        ft = st["front_top"]
        # Doorway spans outward across the front face as it swings open
        span_w = 0.25 + 1.15 * swing
        open_bot = (np.abs(st["fb_x"] - 0.32 * (1.0 - swing)) < span_w).astype(np.float32)
        open_top = (np.abs(st["nx"][ft] - 0.32 * (1.0 - swing)) < span_w).astype(np.float32)

        # Kick slams the cold red doorway bright; bass deepens the plain cold red glow
        kick_p = 0.68 + 0.48 * ear.thump
        bass_p = 0.75 + 0.35 * st["bass"]

        if scene == 0:
            # Classic stark open doorway: plain cold red top & bottom lintels + pulsing back posts
            paint(rgb, c["red"], open_bot * ch_lvl * kick_p * 1.02, fb)
            paint(rgb, c["red"], open_top * ch_lvl * bass_p * 0.95, ft)
            # Deep crimson chamber depth on back posts + side door thresholds bleeding cold red
            bp = st["bpost_idx"]
            paint(rgb, c["stain"], np.full(bp.size, ch_lvl * (0.62 + 0.38 * st["bass"]), np.float32), bp)
            paint(rgb, c["stain"], st["side_doors"] * ch_lvl * (0.50 + 0.35 * ear.thump), st["side_bot"])
        elif scene == 1:
            # The Chamber Deepens: cold red steps back through the chamber in alternating 2-beat depth blocks
            deep_step = (ear.beats // 2) % 2
            paint(rgb, c["red"], open_bot * ch_lvl * kick_p * (0.95 if deep_step == 0 else 0.55), fb)
            paint(rgb, c["red"], open_top * ch_lvl * kick_p * (0.55 if deep_step == 0 else 0.95), ft)
            bp = st["bpost_idx"]
            b_bar = (st["bpost_y"] < (0.35 + 0.65 * ear.thump)).astype(np.float32)
            paint(rgb, c["red"], b_bar * ch_lvl * (0.85 if deep_step == 1 else 0.40), bp)
        elif scene == 2:
            # Closing-In Slabs: horizontal cold-red bars descend the chamber posts in 4-beat steps
            slab_y = 1.0 - ((st["clock"] % 4.0) / 4.0)
            pi = st["post_idx"]
            py01 = (st["ny"][pi] + 1.0) * 0.5
            slab_m = np.clip(1.0 - np.abs(py01 - slab_y) / 0.24, 0.0, 1.0)
            fb_w = np.where(st["nz"][pi] > 0.3, 1.0, 0.55)
            paint(rgb, c["red"], slab_m * fb_w * ch_lvl * 1.05, pi)
            paint(rgb, c["stain"], open_bot * ch_lvl * 0.72, fb)
            paint(rgb, c["red"], open_top * ch_lvl * (0.45 + 0.45 * ear.thump), ft)
        else:
            # Scene 3: Unwashable Chamber — alternating left/right red walls answering on every beat!
            side_bit = 1 if (ear.beats % 2 == 0) else -1
            b_side = ((st["fb_x"] * side_bit) > -0.15).astype(np.float32)
            t_side = ((st["nx"][ft] * side_bit) > -0.15).astype(np.float32)
            paint(rgb, c["red"], b_side * ch_lvl * kick_p * 0.95, fb)
            paint(rgb, c["red"], t_side * ch_lvl * kick_p * 0.90, ft)
            bp = st["bpost_idx"]
            b_m = ((st["nx"][bp] * side_bit) > 0.0).astype(np.float32)
            paint(rgb, c["stain"], b_m * ch_lvl * 0.80, bp)

        # Off-beat tech-house hat: crisp tiny cold-red keyhole ticks along the top rails on off-beats
        phase = float(f.audio.beat) if getattr(f.audio, "beat_confidence", 0.0) > 0.35 else (st["clock"] % 1.0)
        offbeat = max(0.0, 1.0 - abs(phase - 0.5) * 5.0)
        if offbeat > 0.1 and ear.air > 0.15:
            ti = st["top_idx"]
            side_top = np.abs(st["nz"][ti]) < 0.85
            ticks = side_top & (np.sin(st["nz"][ti] * 10.0) > 0.35)
            paint(rgb, c["red"], ticks.astype(np.float32) * offbeat * min(1.0, 2.2 * ear.air) * ch_lvl * 0.78, ti)

        # Note-for-note iconic riff: crisp brass teeth notches popping on the front top rail!
        if st["flare"] > 0.10:
            slot_x = -0.78 + 0.31 * st["riff_idx"]
            riff_hit = np.clip(1.0 - np.abs(st["nx"][ft] - slot_x) / 0.17, 0.0, 1.0)
            stamp(rgb, c["brass"], riff_hit * st["flare"] * alive * opened * 1.05, ft, mix=0.90)

    rgb *= s.light

    # --- 3. THE HERO: THE THIN BRASS KEY (sliding before drop; tall & stained on a front post in drop)
    key_power = (0.95 + 0.35 * st["flare"] + 0.25 * ear.thump) * alive * s.hero_light
    if opened < 0.45:
        # Sliding horizontally across the front row of shut doors
        draw_sliding_key(rgb, st["front_bot"], st["fb_x"], st["key_x"], key_power, c["brass"], c["warm"])
    else:
        # Standing tall on the front posts! One side holds the stained brass key; the other holds a
        # faint clean reflection (or twin brass key in Scene 1) so the stain flip reads unmistakably!
        stained_right = st["stain_side"] > 0
        draw_vertical_key(
            rgb, st["fpost_r"], st["fpost_ry"], st["stain_h"], stained_right,
            key_power * (1.05 if stained_right else (0.72 if scene == 1 else 0.45)),
            c["brass"], c["red"], c["stain"],
        )
        draw_vertical_key(
            rgb, st["fpost_l"], st["fpost_ly"], st["stain_h"], not stained_right,
            key_power * (1.05 if not stained_right else (0.72 if scene == 1 else 0.45)),
            c["brass"], c["red"], c["stain"],
        )

    # --- 4. THE WIPE OF STARK WHITE: sweeps cleanly across the front face, shifting the stain! ---
    if st["wipe_age"] < 0.95:
        w_prog = st["wipe_age"] / 0.95  # 0 -> 1 sweep across the front face
        # Moves from old stained side toward the new side: x goes -1.1 -> +1.1 or +1.1 -> -1.1
        wx = (-1.15 + 2.30 * w_prog) * st["wipe_dir"]
        fi = st["front_idx"]
        cloth = np.clip(1.0 - np.abs(st["nx"][fi] - wx) / 0.22, 0.0, 1.0)
        w_fade = float(np.sin(np.pi * w_prog)) ** 0.6  # crisp swell and clean exit
        stamp(rgb, c["wipe"], cloth * w_fade * alive * s.hero_light * 1.15, fi, mix=0.98)

    f.light("wipe", c["wipe"], 0.25 + 0.75 * float(st["wipe_age"] < 0.95))
    f.light("peek", c["red"], 0.25 + 0.75 * opened)
