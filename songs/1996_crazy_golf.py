"""Crazy golf on an empty seafront, off season.

A faded peppermint and vintage salmon fairway runs along the front and side edges beneath a quiet
seafront arch whose little salmon gate swings open on the off-beat. A single dimpled cream golf
ball rolls slowly up a hump on the left front post, across the front rail under the arch, lips the
cup on the front-right corner, and trundles around the course for old times' sake, tapped forward by
each synth pluck. In the hushed build before a drop, the off-season course dims to twilight as the
ball creeps straight up to the brink of the hole.

At the drop it is holed in one: a celebratory burst erupts out of the cup and every arch on the
course lights up in retro carnival marquee bulbs, alternating peppermint, salmon and warm amber.
Kicks punch the striped fairway kerbs, off-beat hats snap the gates open, claps spin windmill
blades across the front face, and trick-shot cream balls ricochet between corner bumpers.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nostalgia Drive", "artist": "No Mana", "bpm": 128.0, "seconds": 472}
SWATCHES = {
    "mint": "#3ce0ae",
    "salmon": "#ff6258",
    "ball": "#fff4d6",
    "bulb": "#ffb628",
    "sea": "#1b5870",
}
KNOBS = {
    "bulbs": Knob(1.0, 0.2, 1.6),
    "roll": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "putt": Pad("fire", "ball"),
    "gate": Pad("toggle", "salmon"),
}
TAU = 2 * np.pi


def paint(rgb, tone, much, where=None):
    """Add colour only on lit LEDs."""
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * a


def stamp(rgb, tone, much, where, mix=0.90):
    """Crisp colour overwrite so the cream ball and bulbs never muddy."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = where[lit]
        a = much[lit].astype(np.float32)
        keep = 1.0 - mix * np.clip(a, 0.0, 1.0)
        for k in range(3):
            rgb[idx, k] = rgb[idx, k] * keep + tone[k] * a


def corner_id(cube, sx, sy, sz):
    """Find corner index 0-7 matching coordinate signs."""
    for i, xyz in enumerate(cube.corner_xyz):
        if (xyz[0] > 0) == (sx > 0) and (xyz[1] > 0) == (sy > 0) and (xyz[2] > 0) == (sz > 0):
            return i
    return 0


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    # Corner indices looked up cleanly by sign
    FLB = corner_id(cube, -1, -1, 1)
    FRB = corner_id(cube, 1, -1, 1)
    FLT = corner_id(cube, -1, 1, 1)
    FRT = corner_id(cube, 1, 1, 1)
    BLB = corner_id(cube, -1, -1, -1)
    BRB = corner_id(cube, 1, -1, -1)
    BLT = corner_id(cube, -1, 1, -1)
    BRT = corner_id(cube, 1, 1, -1)

    # Crazy golf course legs: spends most of its journey on the front face (left hump -> front rail ->
    # cup at front-right -> side loop -> back to front-left)
    course_legs = [
        (FLB, FLT),  # 0: climb left front hump
        (FLT, FLB),  # 1: roll down left front hump
        (FLB, FRB),  # 2: main front fairway straight under the arch to the cup at FRB!
        (FRB, BRB),  # 3: lips the hole and trundles back along right kerb
        (BRB, BLB),  # 4: back seafront rail
        (BLB, FLB),  # 5: return down left kerb to the front
    ]
    legs = [cube.route(a, b) for a, b in course_legs]

    # Trick-shot path for Scene 2 / 2nd drop: bounces across front top & posts
    trick_legs = [
        cube.route(FLB, FRB),
        cube.route(FRB, FRT),
        cube.route(FRT, FLT),
        cube.route(FLT, FLB),
    ]

    # Four seaside crazy-golf arches (each arch = 2 vertical posts + top rail of a face)
    # Parameter s_arch in [0, 1] climbs up left post (0..0.33), across top rail (0.33..0.67), down right post (0.67..1.0)
    def build_arch(mask, horiz):
        idx = np.flatnonzero(mask)
        hx = horiz[idx]
        hy = ny[idx]
        # Left post: hx < -0.78, top rail: hy > 0.78, right post: hx > 0.78
        s = np.where(
            hy > 0.78,
            0.333 + (hx + 1.0) * 0.1665,
            np.where(hx < 0.0, (hy + 1.0) * 0.1665, 1.0 - (hy + 1.0) * 0.1665),
        ).astype(np.float32)
        return idx, s

    arches = [
        build_arch((nz > 0.68) & ((ny > 0.78) | (np.abs(nx) > 0.78)), nx),   # 0: FRONT arch (hero!)
        build_arch((nx > 0.68) & ((ny > 0.78) | (np.abs(nz) > 0.78)), -nz),  # 1: RIGHT arch
        build_arch((nx < -0.68) & ((ny > 0.78) | (np.abs(nz) > 0.78)), nz),  # 2: LEFT arch
        build_arch((nz < -0.68) & ((ny > 0.78) | (np.abs(nx) > 0.78)), -nx), # 3: BACK arch
    ]

    # Fairway floor rails (front, left, right, back bottom rails)
    fair_idx = np.flatnonzero(ny < -0.80)
    fair_front = (nz[fair_idx] > 0.68).astype(np.float32)
    fair_coord = (nx[fair_idx] * 2.4 + nz[fair_idx] * 2.4).astype(np.float32)

    # Arch gate bars: lower mid-sections of front posts + side posts that swing open on off-beats
    gate_f = np.flatnonzero((nz > 0.68) & (np.abs(nx) > 0.78) & (ny > -0.72) & (ny < 0.35))
    gate_s = np.flatnonzero((nz <= 0.68) & (nz > -0.68) & (np.abs(nx) > 0.78) & (ny > -0.72) & (ny < 0.35))

    # The Cup / Hole right near the front-right bottom corner (FRB, shifted slightly inward on front bottom rail)
    cup_xyz = np.array([0.82, -1.28, 1.28], np.float32)
    cup_d = np.linalg.norm(p - cup_xyz, axis=1).astype(np.float32)
    cup_near = np.flatnonzero(cup_d < 0.55)

    # Front face for windmill blades and hole-in-one radial rings
    front_idx = np.flatnonzero(nz > 0.68)
    front_ang = np.arctan2(ny[front_idx], nx[front_idx]).astype(np.float32)

    # Four front corners for trick-shot bumpers
    bumper_idx = [cube.corner[k] for k in (FLB, FRB, FRT, FLT)]

    return {
        "hero": Hero("stab", 280, 1050),
        "score": Score(),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "legs": legs,
        "trick_legs": trick_legs,
        "arches": arches,
        "fair_idx": fair_idx,
        "fair_front": fair_front,
        "fair_coord": fair_coord,
        "gate_f": gate_f,
        "gate_fy": ny[gate_f],
        "gate_s": gate_s,
        "gate_sy": ny[gate_s],
        "cup_d": cup_d,
        "cup_near": cup_near,
        "cup_nd": cup_d[cup_near],
        "front_idx": front_idx,
        "front_ang": front_ang,
        "bumper_idx": bumper_idx,
        "grain": at.grain.astype(np.float32),
        # dynamic state
        "clock": 0.0,
        "ball_pos": 2.15,  # leg.frac in [0, 6); starts on front fairway
        "trick_pos": 0.0,
        "lip_t": 0.0,
        "gate_open": 0.0,
        "hole_age": 99.0,
        "putt_boost": 0.0,
        "putt_cd": 9.0,
        "kick": 9.0,
        "clap": 9.0,
        "mill_ang": 0.0,
        "bass": 0.0,
        "flare": 0.0,
        "bumper_hit": np.zeros(4, np.float32),
        "lit_arches": 0.0,
    }


def draw_ball(rgb, st, leg_tuple, frac, size, power, c_ball, c_trail):
    """Draw the dimpled cream golf ball with a crisp dark ring behind it so it pops off the fairway."""
    idx, along = leg_tuple
    gap = along - frac
    core = np.clip(1.0 - np.abs(gap) / max(0.04, size), 0.0, 1.0)
    # Dark collar just around the ball so it reads as a distinct rolling ball against bright kerbs
    collar = np.clip(1.0 - np.abs(gap) / max(0.08, size * 1.9), 0.0, 1.0)
    dimple = 0.80 + 0.20 * (st["grain"][idx] > 0.40)
    trail = np.clip(1.0 + gap / (size * 2.5), 0.0, 1.0) * (gap < -size * 0.8) * 0.32
    lit_c = np.flatnonzero(collar > 0.05)
    if lit_c.size:
        rgb[idx[lit_c]] *= (1.0 - 0.72 * collar[lit_c])[:, None]
    paint(rgb, c_trail, trail * power, idx)
    stamp(rgb, c_ball, core * dimple * power, idx, mix=0.99)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, ball_pos=2.15, trick_pos=0.0, lip_t=0.0, gate_open=0.0,
            hole_age=99.0, putt_boost=0.0, putt_cd=9.0, kick=9.0, clap=9.0,
            mill_ang=0.0, bass=0.0, flare=0.0, lit_arches=0.0,
        )
        st["bumper_hit"][:] = 0.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = 0.22 + 0.78 * min(1.0, 3.5 * f.energy)
    k_bulbs = f.knob["bulbs"]
    k_roll = f.knob["roll"]

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["clap"] = 0.0 if ear.snap else st["clap"] + beats
    st["hole_age"] += beats
    st["putt_cd"] += dt
    st["putt_boost"] *= np.exp(-beats / 1.4)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["bumper_hit"] *= np.exp(-beats / 0.65)

    if ear.snap:
        st["mill_ang"] = (st["mill_ang"] + np.pi / 4) % TAU

    if h.note:
        st["flare"] = 1.0
        st["putt_boost"] = max(st["putt_boost"], 0.65)
        st["bumper_hit"][ear.beats % 4] = 1.0
    st["flare"] *= np.exp(-beats / 0.45)

    if f.pad["putt"].pressed and st["putt_cd"] > 0.35:
        st["putt_cd"] = 0.0
        st["putt_boost"] = 1.4
        st["ball_pos"] = 2.02  # tee up on front fairway right toward the cup!

    # Drop = HOLE IN ONE! Every arch on the course lights as it did back then.
    if s.drop:
        st["hole_age"] = 0.0
        st["lit_arches"] = 1.0
        st["ball_pos"] = 2.84  # right into the cup!
        st["bumper_hit"][:] = 1.0

    raging = s.drops > 0 and (s.storm > 0.45 or s.since < 24)
    arch_goal = 1.0 if raging else 0.0
    st["lit_arches"] += (arch_goal - st["lit_arches"]) * (1.0 - np.exp(-beats / (0.35 if arch_goal > st["lit_arches"] else 2.5)))
    lit = st["lit_arches"]

    # Off-season build hush: when approaching a drop (s.togo < 16 or quiet Up 3), dim the old seafront
    # so only the cream ball rolling to the cup and a faint arch remain, guaranteeing a huge drop lift!
    build_hush = 0.0
    if not raging and s.togo < 16.0 and s.since > 8.0:
        build_hush = float(np.clip((16.0 - s.togo) / 12.0, 0.0, 1.0))

    # Off-beat gate opening: swings open around beat phase 0.5 (or locked open by toggle pad)
    phase = float(f.audio.beat) if getattr(f.audio, "beat_confidence", 0.0) > 0.35 else (st["clock"] % 1.0)
    offbeat = max(0.0, 1.0 - abs(phase - 0.5) * 4.5)
    gate_target = 1.0 if f.pad["gate"].active else float(np.clip(offbeat * (0.65 + 0.65 * ear.air), 0.0, 1.0))
    st["gate_open"] += (gate_target - st["gate_open"]) * (1.0 - np.exp(-beats / 0.14))

    # Drop variations across the 3 drops and 8-bar scenes
    scene = (s.scene + (1 if s.drops == 2 else 2 if s.drops >= 3 else 0)) % 4 if raging else 0
    drive = s.drive

    # --- Advance the dimpled cream golf ball along the course ------------------------------------
    if build_hush > 0.15:
        # Lining up the final putt: ball rolls slowly along front fairway (leg 2) right up to the cup (2.82)
        target_p = 2.10 + 0.72 * build_hush
        st["ball_pos"] += (target_p - st["ball_pos"]) * (1.0 - np.exp(-beats / 1.8))
    elif st["hole_age"] < 3.5:
        # Just sank the hole in one! Hold at cup rim while celebration ring radiates out
        st["ball_pos"] = 2.84
    else:
        # Normal rolling: slower up the left hump (leg 0), brisker down (leg 1),
        # hesitates & lips the cup near 2.84 (end of leg 2) before trundling away around legs 3-5
        leg_i = int(st["ball_pos"]) % 6
        leg_f = st["ball_pos"] % 1.0
        base_spd = (0.11 + 0.16 * drive + 0.14 * lit + 0.22 * st["putt_boost"]) * k_roll
        if leg_i == 0:
            base_spd *= 0.68  # climbing the hump
        elif leg_i == 1:
            base_spd *= 1.25  # rolling down the hump
        elif leg_i == 2 and 0.76 < leg_f < 0.92 and not raging:
            # Lips the hole and hesitates before trundling away!
            base_spd *= 0.28
            st["lip_t"] += beats
        elif leg_i in (3, 4, 5):
            # Move quicker around the back so it returns to the front face promptly
            base_spd *= 1.55
        st["ball_pos"] = (st["ball_pos"] + beats * base_spd * way) % 6.0

    st["trick_pos"] = (st["trick_pos"] + beats * (0.42 + 0.35 * st["flare"]) * k_roll * way) % 4.0

    # --- 1. FADED PEPPERMINT & SALMON FAIRWAY KERB (front & side bottom rails) -------------------
    fi = st["fair_idx"]
    # Crisp striped crazy-golf kerb blocks: alternating peppermint and salmon with dark gaps between blocks
    stripe_ph = st["fair_coord"] - (0.35 * st["clock"] if raging else 0.0)
    block_val = np.sin(stripe_ph * np.pi)
    mint_seg = (block_val > 0.34).astype(np.float32)
    salm_seg = (block_val < -0.34).astype(np.float32)

    fair_bias = np.where(st["fair_front"] > 0.5, 1.0, 0.26 + 0.36 * lit)
    # Off-season is softly faded; in the drop kicks & bass punch the kerbs bright!
    hush_dim = 1.0 - 0.58 * build_hush
    fair_lvl = (0.32 + 0.26 * drive + 0.38 * lit + 0.28 * ear.thump * max(drive, lit)) * alive * fair_bias * hush_dim
    paint(rgb, c["mint"], mint_seg * fair_lvl, fi)
    paint(rgb, c["salmon"], salm_seg * fair_lvl * (0.85 + 0.28 * st["bass"]), fi)

    # Subtle twilight sea horizon glint on back bottom rail during calm off-season only
    if lit < 0.25 and build_hush < 0.5:
        sea_wave = np.clip(np.sin(st["fair_coord"] * 1.5 + 0.5 * st["clock"]) - 0.45, 0.0, 1.0) * (1.0 - st["fair_front"])
        paint(rgb, c["sea"], sea_wave * (0.55 * alive * (1.0 - lit)), fi)

    # --- 2. THE ARCHES & CARNIVAL MARQUEE BULBS --------------------------------------------------
    # Before drop: ONLY the front arch (arch 0) dimly weathered in peppermint with a few flickering bulbs.
    # At the drop: ALL FOUR ARCHES light up as back in their heyday, with crisp carnival marquee bulbs!
    bulbs_n = 16.0
    chase_spd = (1.8 if s.drops < 2 else -2.4 if s.drops == 2 else 3.0) * way

    for a_i, (a_idx, a_s) in enumerate(st["arches"]):
        is_front = a_i == 0
        if not is_front and lit < 0.05:
            continue

        # Scene call-and-response for the arches during the drop
        arch_on = 1.0
        if raging:
            if scene == 1:
                # Front always on; left & right arches answer each other every 2 bars
                if a_i in (1, 2):
                    arch_on = 1.0 if ((ear.beats // 8) % 2 == (a_i - 1)) else 0.25
                elif a_i == 3:
                    arch_on = 0.45
            elif scene == 2:
                # Trick-shot mode: arches pulse crisp on kicks while balls bounce on corners
                arch_on = 0.55 + 0.45 * ear.thump if is_front else 0.38
            elif scene == 3:
                # Pier parade: 4-beat chasing highlight across arches (front stays brightest)
                step_a = (ear.beats // 2) % 4
                arch_on = 1.0 if (is_front or step_a == a_i) else 0.42

        # Crisp discrete carnival marquee bulbs (dots with clear dark space between every bulb!)
        bulb_ph = (a_s * bulbs_n - st["clock"] * chase_spd + a_i * 0.5) % 1.0
        bulb_dot = np.clip((0.20 - np.abs(bulb_ph - 0.5)) * 22.0, 0.0, 1.0)
        # Alternate bulb colour: warm amber bulbs + peppermint/salmon crown accents
        alt = ((np.floor(a_s * bulbs_n) + a_i) % 2) < 0.5

        if is_front:
            # Front arch: weathered peppermint outline off-season; blazing carnival marquee in drop!
            off_season = (1.0 - lit) * (0.34 + 0.20 * drive) * hush_dim
            # Only top rail & upper posts faintly outlined off-season so the gate below reads clearly
            crown_only = (a_s > 0.24) & (a_s < 0.76)
            paint(rgb, c["mint"], crown_only.astype(np.float32) * off_season * alive * 0.70, a_idx)
            # Occasional nostalgic flickering bulb on the front arch even off-season
            if lit < 0.5 and build_hush < 0.6:
                old_bulb = bulb_dot * crown_only * (((np.floor(a_s * bulbs_n)) % 3) == 0)
                paint(rgb, c["bulb"], old_bulb * (0.45 + 0.35 * st["flare"]) * alive * (1.0 - lit) * hush_dim * k_bulbs, a_idx)

        if lit > 0.03:
            # Drop: full fairground illumination! Crisp glowing marquee bulbs + kick-pumped crown
            drop_lvl = lit * arch_on * alive * k_bulbs
            kick_pop = 0.68 + 0.52 * ear.thump
            # Warm amber marquee bulbs
            paint(rgb, c["bulb"], bulb_dot * alt * drop_lvl * kick_pop * (1.08 if is_front else 0.70), a_idx)
            # Complementary peppermint & salmon marquee bulbs on alternate sockets
            tone2 = c["mint"] if (a_i % 2 == 0) else c["salmon"]
            paint(rgb, tone2, bulb_dot * (~alt) * drop_lvl * (0.88 + 0.32 * st["bass"]) * (1.02 if is_front else 0.68), a_idx)
            # Crisp glowing peppermint/salmon arch crest across the top rail pulsing on kicks
            if ear.thump > 0.20:
                crest = (a_s > 0.36) & (a_s < 0.64)
                crest_tone = c["salmon"] if (a_i % 2 == 0) else c["mint"]
                paint(rgb, crest_tone, crest.astype(np.float32) * drop_lvl * (0.55 * ear.thump) * (0.90 if is_front else 0.42), a_idx)

    # --- 3. THE LITTLE ARCH GATE: swings open on the off-beat! -----------------------------------
    # Two crisp salmon gate-bars on the lower front posts (and side posts in the drop) that retract
    # upward when the gate swings open on the off-beat, creating a clear rhythmic visual opening!
    gate_lift = st["gate_open"] * 0.55  # lifts upward by 0.55 when open
    gf = st["gate_f"]
    g_bar_f = np.clip((0.18 - np.abs(st["gate_fy"] - (-0.42 + gate_lift))) * 18.0, 0.0, 1.0)
    g_tone = c["bulb"] if f.pad["gate"].active else c["salmon"]
    g_lvl = (0.68 + 0.35 * drive + 0.35 * lit) * alive * (0.40 + 0.60 * hush_dim)
    stamp(rgb, g_tone, g_bar_f * g_lvl, gf, mix=0.88)

    if lit > 0.25:
        gs = st["gate_s"]
        g_bar_s = np.clip((0.16 - np.abs(st["gate_sy"] - (-0.42 + gate_lift))) * 18.0, 0.0, 1.0)
        stamp(rgb, g_tone, g_bar_s * lit * alive * 0.75, gs, mix=0.85)

    # --- 4. WINDMILL BLADES ON CLAP/SNARE & CORNER BUMPERS (Drop accents) ------------------------
    if st["clap"] < 0.65 and (raging or drive > 0.45) and build_hush < 0.6:
        fi_f = st["front_idx"]
        # Two crisp opposite windmill blades rotating 45 deg every clap across the front face
        ang_d = np.abs(((st["front_ang"] - st["mill_ang"] + np.pi / 2) % np.pi) - np.pi / 2)
        blade = np.clip(1.0 - ang_d / (0.14 + 0.06 * lit), 0.0, 1.0)
        decay = np.exp(-st["clap"] / 0.24)
        paint(rgb, c["salmon"], blade * decay * (0.65 + 0.45 * lit) * alive * hush_dim, fi_f)

    # Scene 2 & note hits: front corner bumpers flash warm amber-gold
    for k_b in range(4):
        bh = float(st["bumper_hit"][k_b])
        if bh > 0.05 and (raging or drive > 0.4):
            b_idx = st["bumper_idx"][k_b]
            paint(rgb, c["bulb"], np.full(b_idx.size, bh * (0.55 + 0.45 * lit) * alive * hush_dim, np.float32), b_idx)

    # --- 5. THE CUP / HOLE & HOLE-IN-ONE CELEBRATION WAVE ----------------------------------------
    # Warm amber cup rim glowing on the front bottom-right rail so you see where the ball is aiming!
    cup_rim = np.clip((0.18 - np.abs(st["cup_nd"] - 0.16)) * 16.0, 0.0, 1.0)
    cup_lvl = (0.55 + 0.35 * build_hush + 0.45 * lit + 0.35 * st["flare"]) * alive
    stamp(rgb, c["bulb"], cup_rim * cup_lvl, st["cup_near"], mix=0.85)

    # Hole-in-one radial fairground celebration wave expanding from the cup on the drop!
    if st["hole_age"] < 3.6:
        w_r = 0.25 + 1.05 * st["hole_age"]
        fade = np.clip(1.0 - st["hole_age"] / 3.6, 0.0, 1.0)
        ring = np.clip(1.0 - np.abs(st["cup_d"] - w_r) / 0.14, 0.0, 1.0)
        paint(rgb, c["bulb"], ring * fade * alive * 1.15)
        ring2 = np.clip(1.0 - np.abs(st["cup_d"] - max(0.0, w_r - 0.42)) / 0.12, 0.0, 1.0)
        paint(rgb, c["mint"], ring2 * fade * alive * 0.90)

    rgb *= s.light

    # --- 6. THE HERO: THE DIMPLED CREAM GOLF BALL (crisp, bright, always readable on top) --------
    b_leg = int(st["ball_pos"]) % 6
    b_frac = float(st["ball_pos"] % 1.0)
    b_size = 0.088 + 0.042 * st["flare"] + 0.025 * ear.thump
    b_power = (1.05 + 0.45 * st["flare"] + 0.25 * lit) * alive * s.hero_light
    draw_ball(rgb, st, st["legs"][b_leg], b_frac, b_size, b_power, c["ball"], c["bulb"])

    # In Drop Scene 2 or Drops 2+: a second trick-shot cream ball ricocheting around the front face!
    if raging and (scene == 2 or s.drops >= 2):
        t_leg = int(st["trick_pos"]) % 4
        t_frac = float(st["trick_pos"] % 1.0)
        draw_ball(rgb, st, st["trick_legs"][t_leg], t_frac, 0.07 + 0.04 * st["flare"], b_power * 0.95, c["ball"], c["mint"])

    f.light("putt", c["ball"], 0.25 + 0.75 * min(1.0, st["putt_boost"]))
    f.light("gate", c["salmon"], 0.25 + 0.75 * (1.0 if f.pad["gate"].active else st["gate_open"]))
