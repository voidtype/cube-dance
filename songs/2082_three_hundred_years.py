"""Back from fairyland three hundred years late: a luminous white rider with a flowing sea-green
mane gallops endlessly around the top ring, forbidden from touching the earth. Along the floor
below, eight warm amber hearth lamps of old friends burn softly; each lap the rider completes, one
more lamp flickers and dies, narrowing the world to emerald twilight and the rider aloft.

At the drop his foot slips from the stirrup: the rider plunges down a front post and strikes the
ground corner, turning that corner and the frame cold ash grey, line by line, rung by rung, all the
way up on every kick while the untethered sea-green mane whips across the front face on claps and
vocal phrases. Later scenes march ash waves across all four corners in turn, and on later drops
both front corners touch down together as twin fairy manes race against rising ribs of ash.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "How Long Have You Been Away? (Extended)",
    "artist": "kryptogram",
    "bpm": 123.0,
    "seconds": 287,
}
SWATCHES = {
    "rider": "#f0fff9",
    "mane": "#0ce89a",
    "lamp": "#ff7c14",
    "ash": "#627282",
    "bone": "#dce8f0",
}
KNOBS = {
    "mane": Knob(1.0, 0.3, 1.8),
    "ash": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "touchdown": Pad("fire", "bone"),
    "lamps": Pad("hold", "lamp"),
}
N_LAMPS = 8


def paint(rgb, idx, tone, weight):
    """Add weighted RGB to indexed LEDs."""
    lit = np.flatnonzero(weight > 0.015)
    if lit.size:
        rgb[idx[lit]] += weight[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Top ring parameterized continuously 0..1 starting at front-left corner 3 -> 7 -> 6 -> 2 -> 3
    top_idx = np.flatnonzero(y > 0.84)
    tx, tz = x[top_idx], z[top_idx]
    # Piece-wise perimeter 0..1: [0..0.25] front (z>0.84, x:-1->+1), [0.25..0.5] right, [0.5..0.75] back, [0.75..1] left
    top_u = np.where(
        tz >= np.abs(tx),
        (tx + 1.0) * 0.125,
        np.where(
            tx >= np.abs(tz),
            0.25 + (1.0 - tz) * 0.125,
            np.where(
                tz <= -np.abs(tx),
                0.50 + (1.0 - tx) * 0.125,
                0.75 + (tz + 1.0) * 0.125,
            ),
        ),
    ).astype(np.float32)
    top_front_mask = (tz > 0.72).astype(np.float32)

    # Eight old friends' hearth lamps spaced along the bottom floor ring (4 prominent on front!)
    bot_idx = np.flatnonzero(y < -0.84)
    bx, bz = x[bot_idx], z[bot_idx]
    lamp_coords = np.array([
        [-0.92, -1.0,  0.92],  # front-left corner
        [-0.34, -1.0,  1.00],  # front-mid-left
        [ 0.34, -1.0,  1.00],  # front-mid-right
        [ 0.92, -1.0,  0.92],  # front-right corner
        [ 1.00, -1.0,  0.00],  # right-mid
        [ 0.55, -1.0, -1.00],  # back-right
        [-0.55, -1.0, -1.00],  # back-left
        [-1.00, -1.0,  0.00],  # left-mid
    ], dtype=np.float32)
    lamps = []
    # Extinguish back/side lamps first, keeping the front lamps burning longest into the build!
    lamp_order = [5, 6, 4, 7, 1, 2, 0, 3]
    for k in lamp_order:
        q = lamp_coords[k]
        d = np.sqrt(np.square(bx - q[0]) + np.square(bz - q[2])).astype(np.float32)
        near = np.flatnonzero(d < 0.20)
        w = np.clip((0.17 - d[near]) * 9.0, 0.0, 1.0).astype(np.float32)
        lamps.append((bot_idx[near], w, float(k) * 1.13))

    # Routes down the two front posts for the stirrup-slip plunge (3->1 and 7->5)
    plunge_l = cube.route(3, 1)
    plunge_r = cube.route(7, 5)
    # Front top rail route for hero emphasis
    front_top = cube.route(3, 7)

    # Distance from each of the 4 bottom corners (front-left 1, front-right 5, back-left 0, back-right 4)
    # Used for line-by-line ash petrification climbing upward from the touched corner!
    bot_corners = (1, 5, 0, 4)
    corner_dist = [
        (np.linalg.norm(cube.xyz - cube.corner_xyz[cid], axis=1) / 2.6).astype(np.float32)
        for cid in bot_corners
    ]

    # Structural subsets for fast vectorised rendering
    front_posts = np.flatnonzero(at.post & (z > 0.6))
    all_posts = np.flatnonzero(at.post)
    front_face = np.flatnonzero(z > 0.78)
    upper_mist = np.flatnonzero(at.post & (y > 0.25))

    return {
        "hero": Hero("voice", 300, 1050),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "y01": ((y + 1.0) * 0.5).astype(np.float32),  # 0 at floor, 1 at ceiling
        "grain": at.grain,
        "top_idx": top_idx,
        "top_u": top_u,
        "top_front_mask": top_front_mask,
        "lamps": lamps,
        "plunge": (plunge_l, plunge_r),
        "front_top": front_top,
        "corner_dist": corner_dist,
        "front_posts": front_posts,
        "fp_y01": ((y[front_posts] + 1.0) * 0.5).astype(np.float32),
        "all_posts": all_posts,
        "ap_y01": ((y[all_posts] + 1.0) * 0.5).astype(np.float32),
        "ap_front": np.where(z[all_posts] > 0.5, 1.0, 0.52).astype(np.float32),
        "front_face": front_face,
        "ff_y01": ((y[front_face] + 1.0) * 0.5).astype(np.float32),
        "ff_x": x[front_face],
        "upper_mist": upper_mist,
        "um_fade": np.clip((y[upper_mist] - 0.25) / 0.75, 0.0, 1.0).astype(np.float32),
        "bot_idx": bot_idx,
        "bot_front": np.where(z[bot_idx] > 0.6, 1.0, 0.45).astype(np.float32),
        # State
        "clock": 0.0,
        "lap_pos": 0.05,       # 0..1 around top ring
        "laps": 0,             # how many laps completed -> extinguishes lamps!
        "lamp_lit": np.ones(N_LAMPS, np.float32),
        "ash_reach": 0.0,      # 0..1.75 how far line-by-line ash has climbed from touched corner
        "ash_side": 0,         # 0=front-left (corner 1), 1=front-right (corner 5)
        "plunge_age": 99.0,    # beats since foot slipped from stirrup
        "ash_step": 0,         # stepped line-by-line counter advancing on every kick
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "beat_n": 0,
        "touch_boost": 0.0,
        "was_raging": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["lamp_lit"][:] = 1.0
        st.update(clock=0.0, lap_pos=0.05, laps=0, ash_reach=0.0, plunge_age=99.0,
                  ash_step=0, kick=9.0, snap=9.0, bass=0.0, flare=0.0, beat_n=0,
                  touch_boost=0.0, was_raging=False)

    alive = min(1.0, 3.0 * f.energy + 0.10)
    mane_k = float(f.knob["mane"])
    ash_k = float(f.knob["ash"])
    relight_lamps = f.pad["lamps"].held

    st["clock"] += beats * way
    st["plunge_age"] += beats
    st["touch_boost"] *= np.exp(-beats / 3.0)
    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.55)

    raging = (s.storm > 0.5 and s.drops > 0) or st["touch_boost"] > 0.15
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4 if raging else -1
    block8 = (st["beat_n"] // 8) % 2
    block16 = (st["beat_n"] // 16) % 2

    # Relight lamps when entering a fresh breakdown after a drop
    if st["was_raging"] and not raging and s.calm > 4:
        st["laps"] = 1
        st["ash_reach"] *= 0.25
    st["was_raging"] = raging

    # Build hold-down: in the final 10 beats before a chorus, darken & narrow so the drop opens wide!
    building = (not raging) and (s.togo < 12) and (s.since > 6)
    hold_down = 1.0
    if building:
        hold_down = 0.30 + 0.70 * np.clip((s.togo - 1.5) / 10.5, 0.0, 1.0)

    # Trigger touchdown (foot slips from the stirrup -> strikes the front bottom corner!)
    if s.drop or f.pad["touchdown"].pressed:
        st["plunge_age"] = 0.0
        st["ash_reach"] = 0.32
        st["ash_step"] = 1
        st["ash_side"] = (s.drops % 2) if s.drop else (1 - st["ash_side"])
        if f.pad["touchdown"].pressed:
            st["touch_boost"] = 1.0

    rider_c, mane_c, lamp_c, ash_c, bone_c = c["rider"], c["mane"], c["lamp"], c["ash"], c["bone"]

    # --- 1. THE RIDER'S GALLOP AROUND THE TOP RING --------------------------------------------
    # One full lap takes ~8 beats in calm, ~6 beats in builds, ~4 beats in raging choruses
    lap_speed = (0.24 if raging else (0.16 if building else 0.125 + 0.06 * s.drive))
    prev_pos = st["lap_pos"]
    st["lap_pos"] = (st["lap_pos"] + beats * lap_speed * way) % 1.0
    if not raging and way > 0 and st["lap_pos"] < prev_pos:
        st["laps"] = min(N_LAMPS - 1, st["laps"] + 1)

    # --- 2. OLD FRIENDS' HEARTH LAMPS ON THE FLOOR (go out one per lap!) ----------------------
    if relight_lamps:
        goal_lamps = np.ones(N_LAMPS, np.float32)
    elif raging:
        # In the drop the hearth lamps are long gone (except a flicker if lamps pad is held)
        goal_lamps = np.zeros(N_LAMPS, np.float32)
    else:
        # Each lap extinguishes one more lamp; in the final build only 1-2 lonely lamps remain
        dead = min(N_LAMPS - 1, st["laps"] + (2 if building and s.togo < 8 else 0))
        goal_lamps = (np.arange(N_LAMPS) >= dead).astype(np.float32)
    st["lamp_lit"] += (goal_lamps - st["lamp_lit"]) * (1 - np.exp(-beats / 1.2))

    for k, (l_idx, l_w, phase) in enumerate(st["lamps"]):
        lit = float(st["lamp_lit"][k])
        if lit > 0.02:
            # Gentle warm candle flicker + slight kick breath when beat is running
            flick = 0.78 + 0.22 * np.sin(st["clock"] * 2.1 + phase) + 0.18 * ear.thump * s.drive
            paint(rgb, l_idx, lamp_c, l_w * lit * flick * alive * (1.0 if relight_lamps else hold_down))

    # --- 3. FORBIDDEN FAIRYLAND MIST & STIRRUP SLIP (before the drop) -------------------------
    if not raging:
        # Sea-green fairy mist clinging strictly to the UPPER posts (never touching mortal ground!)
        mist_lvl = (0.18 + 0.34 * s.drive + 0.20 * ear.thump * s.drive) * alive * hold_down
        paint(rgb, st["upper_mist"], mane_c * 0.75, st["um_fade"] * mist_lvl)
        # During driving verses/builds (e.g. Up 1 at 47s with loudness 1.01!), kicks pulse emerald
        # along the upper front posts and claps ripple across the front top rail
        if s.drive > 0.35 and not building:
            if st["kick"] < 0.75:
                ky = 1.0 - 0.52 * st["kick"]  # descends partway down front posts, stopping ABOVE the floor!
                band = np.clip((0.18 - np.abs(st["fp_y01"] - ky)) * 12, 0, 1) * (st["fp_y01"] > 0.36)
                paint(rgb, st["front_posts"], mane_c, band * 0.75 * s.drive * alive)
            if st["snap"] < 0.55:
                sf = np.exp(-st["snap"] / 0.22) * 0.55 * s.drive * alive
                paint(rgb, st["top_idx"], rider_c * 0.5 + mane_c * 0.5, st["top_front_mask"] * sf)
        # In the final build right before the drop, show the stirrup slipping slightly down the front post!
        if building and s.togo < 8:
            slip = np.clip(1.0 - s.togo / 8.0, 0.0, 1.0) * 0.45
            p_idx, p_t = st["plunge"][s.drops % 2]
            spot = np.clip((0.06 - np.abs(p_t - slip)) * 35, 0, 1)
            paint(rgb, p_idx, rider_c, spot * 0.90 * alive)

    # --- 4. THE DROP: TOUCHDOWN & LINE-BY-LINE ASH PETRIFICATION ------------------------------
    if raging:
        # Advance ash reach line-by-line on every kick!
        if ear.kick:
            st["ash_step"] += 1
            st["ash_reach"] = min(1.75, st["ash_reach"] + 0.16)
        st["ash_reach"] += (1.55 - st["ash_reach"]) * (1 - np.exp(-beats / 9.0))
        reach = st["ash_reach"] * ash_k

        # Choose which corner(s) the ash spreads from
        if act == 0:
            # First drop / scene 0: struck front corner turns ash grey, line by line, all the way up!
            src_d = st["corner_dist"][st["ash_side"]]
        elif act == 1:
            # Scene 1: alternates front-left and front-right every 8 beats
            src_d = st["corner_dist"][block8]
        elif act == 2:
            # Scene 2: walks around all four bottom corners (front-left, front-right, back-left, back-right)
            src_d = st["corner_dist"][(st["beat_n"] // 4) % 4]
        else:
            # Scene 3 (and 2nd+ drop opener): BOTH front corners strike together!
            src_d = np.minimum(st["corner_dist"][0], st["corner_dist"][1])

        # Quantized line-by-line petrification rungs climbing upward!
        # 8 crisp horizontal/radial lines per edge length so you literally see it turn ash LINE BY LINE!
        n_lines = 7.5
        step_phase = (st["ash_step"] % 8) / 8.0
        # Active climbing wave: quantized bands inside `reach`, with crisp dark mortar gaps between rungs
        rung_u = src_d * n_lines - (0.35 * st["clock"] if act == 1 else 0.0)
        rung_frac = rung_u % 1.0
        # Hard-edged stone/ash lines with wide dark mortar gaps so line-by-line reads crisply
        is_line = (rung_frac < (0.33 + 0.09 * st["bass"])).astype(np.float32)
        turned_mask = np.clip((reach - src_d) * 18.0, 0.0, 1.0) * is_line
        # Front face reads strongest so the crowd sees the ash climbing right in front of them
        front_weight = np.where(st["z"] > 0.55, 1.0, 0.28).astype(np.float32)
        ash_lvl = turned_mask * front_weight * (0.48 + 0.30 * ear.thump) * alive
        lit_ash = np.flatnonzero(ash_lvl > 0.03)
        if lit_ash.size:
            rgb[lit_ash] += ash_lvl[lit_ash, None] * ash_c

        # Leading petrification edge: blazing pale-bone line stepping upward on every kick!
        wave_r = (0.12 + 0.14 * (st["ash_step"] % 10) + 0.10 * min(1.0, st["kick"] * 1.8)) * ash_k
        edge_band = np.clip((0.068 - np.abs(src_d - wave_r)) * 28.0, 0.0, 1.0)
        edge_lvl = edge_band * front_weight * (0.65 + 0.60 * np.exp(-st["kick"] / 0.35)) * alive
        lit_edge = np.flatnonzero(edge_lvl > 0.03)
        if lit_edge.size:
            rgb[lit_edge] += edge_lvl[lit_edge, None] * bone_c

        # Bass grounds the mortal earth along the bottom corners in cold ash
        bass_bot = (0.24 + 0.58 * st["bass"]) * st["bot_front"] * alive
        paint(rgb, st["bot_idx"], ash_c * 0.85 + bone_c * 0.15, bass_bot * (np.abs(st["x"][st["bot_idx"]]) > 0.58))

        # Snare / clap: untethered sea-green fairy mane whips across the front posts & upper frame!
        if st["snap"] < 0.70:
            sf = np.exp(-st["snap"] / 0.26) * alive
            whip_y = 0.68 if block8 == 0 else 0.34
            band = np.clip((0.18 - np.abs(st["ap_y01"] - whip_y)) * 16, 0, 1)
            paint(rgb, st["all_posts"], mane_c, band * st["ap_front"] * 1.15 * sf)
            # Also flash crisp emerald-white sparks along the top front rail
            paint(rgb, st["top_idx"], mane_c * 0.7 + rider_c * 0.3, st["top_front_mask"] * 0.55 * sf)

        # Hi-hats: falling silver ash flakes drifting down the front face
        if ear.air > 0.25:
            drift = (st["grain"][st["front_posts"]] + 0.19 * int(st["clock"] * 4)) % 1.0
            flakes = (drift < 0.075 * ear.air).astype(np.float32)
            paint(rgb, st["front_posts"], bone_c, flakes * 0.75 * alive)

        # Touchdown plunge animation (first 2.2 beats of drop / touchdown pad):
        # The white rider literally drops straight down the front post from corner 3/7 to corner 1/5!
        if st["plunge_age"] < 2.2:
            prog = min(1.0, st["plunge_age"] / 0.65)
            sides = (0, 1) if second and act == 3 else (st["ash_side"],)
            for sd in sides:
                p_idx, p_t = st["plunge"][sd]
                # Head plunging down, leaving a vivid sea-green streak behind it
                head = np.clip((0.10 - np.abs(p_t - prog)) * 30, 0, 1)
                tail = np.clip((prog - p_t) * 8, 0, 1) * np.clip(1.0 - (prog - p_t) / 0.55, 0, 1)
                fade = np.clip((2.2 - st["plunge_age"]) / 0.9, 0, 1)
                paint(rgb, p_idx, mane_c, tail * fade * 1.10 * alive)
                paint(rgb, p_idx, rider_c, head * fade * 1.45 * alive)

    # Fade world to black before a drop; the fairy rider stays visible longest!
    rgb *= s.light

    # --- 5. HERO: THE WHITE RIDER WITH STREAMING SEA-GREEN MANE (always on top!) --------------
    hero_gain = s.hero_light * alive
    top_idx, top_u = st["top_idx"], st["top_u"]
    mane_len = (0.20 + 0.08 * st["flare"] + (0.08 if raging else 0.0)) * mane_k

    # Primary rider galloping around the top ring
    riders = [(st["lap_pos"], 1.0)]
    if raging and (act in (1, 3) or second):
        # Twin fairy spirit running the opposite way in later scenes / 2nd drop!
        riders.append(((1.0 - st["lap_pos"] + 0.12) % 1.0, -1.0))

    for pos, direction in riders:
        # Distance trailing BEHIND the rider along the top ring
        lag = ((pos - top_u) * direction) % 1.0
        # White rider dot: razor-sharp bright head
        head = np.clip((0.028 + 0.012 * st["flare"] - np.minimum(lag, 1.0 - lag)) * 90.0, 0.0, 1.0)
        # Flowing sea-green mane streaming behind it, rippling like windblown hair
        ripple = 0.72 + 0.28 * np.sin(lag * 42.0 - st["clock"] * 4.5)
        mane = np.clip((mane_len - lag) / max(mane_len, 0.05), 0.0, 1.0) ** 1.25 * (lag < mane_len) * ripple
        paint(rgb, top_idx, mane_c, mane * (0.95 + 0.35 * st["flare"]) * hero_gain)
        paint(rgb, top_idx, rider_c, head * 1.45 * hero_gain)

    # When the rider is on the back half of the top ring (u in 0.40..0.90), cast a crisp emerald-white
    # vocal echo / hoof-flare on the front top rail on hero notes so the crowd NEVER sees a dead front!
    if 0.35 < st["lap_pos"] < 0.92 and (h.level > 0.22 or st["flare"] > 0.15):
        ft_idx, ft_t = st["front_top"]
        echo_t = 0.15 + 0.70 * h.pitch
        echo = np.clip((0.12 + 0.06 * st["flare"] - np.abs(ft_t - echo_t)) * 18, 0, 1)
        paint(rgb, ft_idx, mane_c * 0.7 + rider_c * 0.3, echo * max(h.level * 0.7, st["flare"]) * hero_gain)

    f.light("touchdown", bone_c, 0.25 + 0.75 * (1.0 if raging else st["flare"]))
    f.light("lamps", lamp_c, 0.30 + 0.70 * (1.0 if relight_lamps else float(st["lamp_lit"].mean())))
