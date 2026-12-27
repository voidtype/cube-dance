"""Juno's geese, who woke Rome when the dogs slept. The Capitoline temple hill rests in deep wine and
Roman slate stone blocks along the floor, while four plump white geese roost along the top front rail
with tucked heads. On each kick a dark bronze-crimson intruder grips hand over hand up a rear post.
Every synth phrase wakes another goose: a long white neck arches upward like a question mark with an
orange beak cocked at the tip, while the hill darkens in the build.

At the drop all the geese erupt at once: great white wings beat across the roof and sweep down the
upper front posts in wide rhythmic strokes, vivid orange beaks jab forward from the front corners on
every snare and melody note, and the intruder peels off the post and plummets to the floor. Eight-bar
scenes shift from unison wingbeats to counter-rocking wings, sentinel neck columns, and Capitol
torchlight; the second drop throws twin intruders down both rear posts, and the third widens the
alarm across every upper rail.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Juno Love", "artist": "NICO MORANO", "bpm": 120.0, "seconds": 446}
SWATCHES = {
    "wine": "#7a0830",
    "slate": "#284c7a",
    "goose": "#f7f2e6",
    "beak": "#ff5500",
    "climb": "#e61c12",
    "torch": "#ffa824",
}
KNOBS = {
    "wings": Knob(1.0, 0.25, 1.5),
    "beaks": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "honk": Pad("fire", "beak"),
    "climber": Pad("hold", "climb"),
}
TAU = 2 * np.pi


def add_idx(rgb, idx, col, amp):
    mask = amp > 0.008
    if np.any(mask):
        j = idx[mask]
        a = amp[mask].astype(np.float32)[:, None]
        rgb[j] += a * col


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    floor_idx = np.flatnonzero(y < -0.80)
    roof_idx = np.flatnonzero(y > 0.78)
    front_roof = np.flatnonzero((y > 0.80) & (z > 0.74))
    posts_idx = np.flatnonzero(at.post)

    # Individual posts: FL(-x,+z), FR(+x,+z), BL(-x,-z), BR(+x,-z)
    post_list = [
        np.flatnonzero(at.post & (x < 0) & (z > 0)),
        np.flatnonzero(at.post & (x > 0) & (z > 0)),
        np.flatnonzero(at.post & (x < 0) & (z < 0)),
        np.flatnonzero(at.post & (x > 0) & (z < 0)),
    ]

    # Four top corners: TL-F(-1,1,1), TR-F(1,1,1), TL-B(-1,1,-1), TR-B(1,1,-1)
    top_pts = np.array([[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]], np.float32)
    top_corner_d = [
        np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2).astype(np.float32)
        for c in top_pts
    ]
    top_corner_idx = [np.flatnonzero(d < 0.92) for d in top_corner_d]
    top_corner_r = [d[idx] for d, idx in zip(top_corner_d, top_corner_idx)]

    geese_x = np.array([-0.68, -0.23, 0.23, 0.68], np.float32)

    return {
        "hero": Hero("voice", 260, 950),
        "score": Score(),
        "at": at,
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain.astype(np.float32),
        "floor_idx": floor_idx,
        "roof_idx": roof_idx,
        "front_roof": front_roof,
        "posts_idx": posts_idx,
        "post_list": post_list,
        "top_corner_idx": top_corner_idx,
        "top_corner_r": top_corner_r,
        "geese_x": geese_x,
        "diags": np.flatnonzero(cube.diagonals & (z > 0)),
        # State
        "clock": 0.0,
        "climb_y": -0.78,
        "climb_post": 2,
        "grip_hand": 0,
        "grip_hit": 0.0,
        "falling": 0.0,
        "fall_y": 1.0,
        "fall_hit": 0.0,
        "necks": np.zeros(4, np.float32),
        "wake_idx": 0,
        "jab": np.zeros(4, np.float32),
        "wing_phase": 0.0,
        "wing_kick": 0.0,
        "kick_wave": 9.0,
        "bass": 0.0,
        "honk_burst": 0.0,
        "note_cool": 9.0,
        "snap_side": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st["climb_y"] = -0.78
        st["falling"] = 0.0
        st["fall_hit"] = 0.0
        st["necks"][:] = 0.0
        st["jab"][:] = 0.0
        st["honk_burst"] = 0.0
        st["kick_wave"] = 9.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy) if f.energy > 0.002 else 0.0
    if alive <= 0.001:
        return

    st["clock"] += beats * way
    st["note_cool"] += beats
    st["kick_wave"] = 0.0 if ear.kick else st["kick_wave"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    storm = s.storm
    drive = s.drive
    # Stay sparse in the quiet intro/breakdowns, wake up for full choruses even before drop 2
    raging = (storm > 0.5 and s.drops > 0) or (storm > 0.68 and s.opened >= 16 and drive > 0.6)
    full_drop = storm > 0.5 and s.drops > 0
    act = s.scene % 4 if raging else -1
    wing_k = f.knob["wings"]
    beak_k = f.knob["beaks"]

    pre_drop = s.togo < 8.0 and s.since > 4.0
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.20, 1.0)) if pre_drop else 1.0
    drop_surge = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0

    # --- Controls ---
    if f.pad["honk"].pressed:
        st["honk_burst"] = 1.0
        st["jab"][:] = np.maximum(st["jab"], 0.95)
        st["necks"][:] = 1.0
    st["honk_burst"] *= np.exp(-beats / 1.3)

    # --- Drop trigger: all geese erupt, climber peels off and plummets ---
    if s.drop:
        st["necks"][:] = 1.0
        st["jab"][:] = 1.0
        st["wing_kick"] = 1.0
        st["falling"] = 1.0
        st["fall_y"] = max(0.55, st["climb_y"])
        st["fall_hit"] = 0.0
        st["climb_y"] = -0.88
        st["climb_post"] = 3 if st["climb_post"] == 2 else 2

    # --- Hero notes wake goose necks and snap orange beaks ---
    if h.note and st["note_cool"] > 0.38:
        st["note_cool"] = 0.0
        k = st["wake_idx"] % 4
        st["wake_idx"] += 1
        st["necks"][k] = 1.0
        bk = int(np.clip(h.pitch * 3.99, 0, 3)) if raging else (k % 2)
        st["jab"][bk] = 1.0

    if pre_drop:
        awake_n = int(np.clip((8.0 - s.togo) / 1.6 + 1, 1, 4))
        for k in range(awake_n):
            st["necks"][k] = max(st["necks"][k], 0.88)
    elif not raging:
        st["necks"] *= np.exp(-beats / (5.0 if s.calm > 4 else 2.8))
    else:
        st["necks"] += (0.85 - st["necks"]) * (1.0 - np.exp(-beats / 1.5))

    if ear.snap and (raging or (s.drops > 0 and drive > 0.45)):
        st["snap_side"] ^= 1
        st["jab"][st["snap_side"]] = 1.0
        if raging and s.drops >= 2:
            st["jab"][2 + (st["snap_side"] ^ 1)] = 0.9
    st["jab"] *= np.exp(-beats / 0.50)

    wing_rate = (1.5 if (raging and s.drops == 2) else 1.0) * (0.55 + 0.45 * drive)
    st["wing_phase"] += beats * wing_rate * way
    if ear.beat and raging:
        st["wing_kick"] = 1.0
    st["wing_kick"] *= np.exp(-beats / 0.48)

    # --- Climber motion (hand over hand on each kick, then plummets on drop) ---
    if f.pad["climber"].held:
        st["climb_y"] = min(0.95, st["climb_y"] + beats * 0.44)
        st["grip_hit"] = 1.0
    elif st["falling"] > 0.01:
        st["fall_y"] -= beats * 0.72
        if st["fall_y"] <= -0.96:
            st["fall_y"] = -0.96
            st["falling"] = 0.0
            st["fall_hit"] = 1.0
    else:
        if ear.kick and not raging:
            st["climb_y"] += 0.16
            st["grip_hand"] ^= 1
            st["grip_hit"] = 1.0
            if st["climb_y"] > 0.92:
                st["climb_y"] = -0.84
                st["climb_post"] = 3 if st["climb_post"] == 2 else 2
        elif not raging and drive > 0.25:
            st["climb_y"] = min(0.92, st["climb_y"] + beats * 0.03)
    st["grip_hit"] *= np.exp(-beats / 0.45)
    st["fall_hit"] *= np.exp(-beats / 1.2)

    x, y, z = st["x"], st["y"], st["z"]

    # =========================================================================
    # 1. TEMPLE HILL (Sculpted wine & Roman slate stone blocks along the floor)
    # =========================================================================
    fl = st["floor_idx"]
    fx, fz = x[fl], z[fl]
    # Crisp temple ashlar stone blocks with dark mortar gaps between them
    blocks = (np.sin(fx * 4.8 + fz * 2.8) > -0.15).astype(np.float32)
    alt_blocks = (np.sin(fx * 4.8 - fz * 2.8 + 1.4) > 0.15).astype(np.float32)
    front_floor = np.where(fz > 0.25, 1.0, 0.45 + 0.45 * storm)
    hill_amp = (0.32 + 0.62 * storm + 0.32 * st["bass"] * drive) * front_floor * build_hold * alive
    add_idx(rgb, fl, c["wine"], blocks * hill_amp)
    add_idx(rgb, fl, c["slate"], alt_blocks * (1.0 - 0.5 * blocks) * (0.30 + 0.48 * storm) * front_floor * build_hold * alive)

    if st["fall_hit"] > 0.02:
        crash_r = (1.0 - st["fall_hit"]) * 2.9
        dist_fl = np.hypot(fx + 0.85, fz + 0.85)
        ring = np.clip(1.0 - np.abs(dist_fl - crash_r) * 4.2, 0.0, 1.0) * st["fall_hit"]
        add_idx(rgb, fl, c["climb"], ring * 1.3 * alive)

    # Temple column plinths (low bases + rising kick-bolts, leaving dark space in the middle)
    pi = st["posts_idx"]
    py, px, pz = y[pi], x[pi], z[pi]
    tall = (py + 1.0) * 0.5
    if raging:
        plinth_h = 0.25 + 0.22 * st["bass"] + (0.24 if act == 3 else 0.0)
        plinth = np.clip((plinth_h - tall) * 8.5, 0.0, 1.0)
        p_front = np.where(pz > 0, 1.0, 0.58 + 0.25 * (s.drops >= 2))
        col_tone = c["wine"] if act != 3 else (c["wine"] * 0.5 + c["torch"] * 0.5)
        add_idx(rgb, pi, col_tone, plinth * p_front * (0.62 + 0.42 * storm) * build_hold * alive)

        if st["kick_wave"] < 0.90:
            gap = 1.65 * st["kick_wave"] - tall
            bolt = np.clip(gap * 12.0, 0.0, 1.0) * np.clip(1.0 - gap / 0.28, 0.0, 1.0)
            bolt_col = c["torch"] if act == 3 else c["wine"] * 0.45 + c["beak"] * 0.55
            add_idx(rgb, pi, bolt_col, bolt * p_front * 1.0 * build_hold * alive)

    # =========================================================================
    # 2. ROOSTING GEESE (Front top edge: crisp tucked white shapes with dark gaps)
    # =========================================================================
    fr = st["front_roof"]
    frx = x[fr]
    roost_light = np.zeros(fr.size, np.float32)
    beak_front = np.zeros(fr.size, np.float32)
    for k, gx in enumerate(st["geese_x"]):
        nk = float(st["necks"][k])
        width = 0.125 + 0.04 * nk
        body = np.clip((width - np.abs(frx - gx)) * 22.0, 0.0, 1.0)
        hook_pos = gx + (0.09 if k < 2 else -0.09) * nk
        hook = np.clip((0.055 - np.abs(frx - hook_pos)) * 28.0, 0.0, 1.0) * nk
        roost_light = np.maximum(roost_light, body * (0.52 + 0.38 * nk) + hook * 0.48)
        tip_pos = gx + (0.14 if k < 2 else -0.14) * nk
        tip = np.clip((0.045 - np.abs(frx - tip_pos)) * 32.0, 0.0, 1.0) * nk * beak_k
        beak_front = np.maximum(beak_front, tip)

    if not raging:
        add_idx(rgb, fr, c["goose"], roost_light * (0.78 + 0.30 * h.level) * (0.7 + 0.3 * build_hold) * alive)
        add_idx(rgb, fr, c["beak"], beak_front * (0.75 + 0.35 * h.level) * alive)

    # =========================================================================
    # 3. THE DROP ALARM: SCULPTED WHITE WINGS BEATING THE ROOF & UPPER POSTS
    # =========================================================================
    wing_env = max(storm if raging else 0.0, st["honk_burst"] * 0.9)
    if wing_env > 0.03:
        ri = st["roof_idx"]
        rx, rz = x[ri], z[ri]
        wp = st["wing_phase"] * np.pi
        flap = 0.5 + 0.5 * np.sin(wp)  # 0 = wings tucked/up, 1 = wings spread wide

        if act == 1 or (s.drops == 2 and act == 0):
            # Counter-rocking wings: left side opens while right side pulls in
            side_wave = np.sin(wp + np.where(rx > 0, np.pi, 0.0))
            reach = (0.28 + 0.58 * np.maximum(0.0, side_wave)) * wing_k
            # Crisp wing arc along front & side roof rails, dark center gap
            wing_roof = np.clip((reach - (1.0 - np.abs(rx)) * 0.85) * 7.5, 0.0, 1.0) * (np.abs(rx) > 0.14)
        elif act == 2:
            # Sentinel flock: sharp wing crests only near corners & center front
            corner_d = np.minimum(np.abs(np.abs(rx) - 1.0), np.abs(np.abs(rz) - 1.0))
            reach = (0.18 + 0.42 * flap) * wing_k
            wing_roof = np.clip((reach - np.abs(rx) * 0.5) * 6.5, 0.0, 1.0) * ((np.abs(rx) > 0.25) | (rz > 0.7))
            wing_roof *= (np.sin(rx * 11.0 + rz * 9.0) > -0.1)
        elif act == 3:
            # Rome Wakes: wide beating roof wings with feathered slits
            reach = (0.32 + 0.56 * max(flap, st["wing_kick"])) * wing_k
            dist = np.abs(rx) * 0.55 + (1.0 - rz) * 0.42
            feathers = (np.sin(dist * 18.0 - wp * 1.5) > -0.15).astype(np.float32)
            wing_roof = np.clip((reach * 1.1 - dist) * 6.5, 0.0, 1.0) * (0.35 + 0.65 * feathers)
        else:
            # Act 0 (The Alarm): two great sculpted wings beating outward from front center
            span = (0.24 + 0.68 * max(flap, st["wing_kick"])) * wing_k
            # Leave a crisp dark spine gap right in the middle of x=0 so two wings read clearly
            wing_d = np.abs(rx) * 0.68 + (1.0 - rz) * 0.46
            wing_roof = np.clip((span * 1.15 - wing_d) * 7.0, 0.0, 1.0) * (np.abs(rx) > 0.08)
            wing_roof *= np.where(np.abs(wing_d - span * 0.58) < 0.11, 0.12, 1.0)

        z_weight = np.where(rz > 0.25, 1.0, 0.88 if full_drop else 0.55)
        roof_gain = wing_env * (0.85 + 0.28 * st["wing_kick"] + 0.25 * drop_surge) * build_hold * alive
        add_idx(rgb, ri, c["goose"], wing_roof * z_weight * roof_gain)

        # Downstroke along the upper posts: distinct sweeping blade, NOT a full post fill!
        fp = st["posts_idx"]
        fpy, fpx, fpz = y[fp], x[fp], z[fp]
        if act == 2:
            # Tall upright sentinel necks on front posts, shorter echoes behind
            neck_h = (0.34 + 0.54 * max(st["wing_kick"], h.level)) * wing_k
            down_wing = np.clip((fpy - (0.90 - neck_h * 1.25)) * 9.0, 0.0, 1.0) * np.where(fpz > 0, 1.0, 0.55)
        else:
            # A sculpted wing-tip blade sweeping down the upper half of posts on downstroke
            phase_off = np.where(fpx > 0, np.pi, 0.0) if (act == 1 or s.drops == 2) else 0.0
            stroke = 0.5 + 0.5 * np.sin(wp + phase_off)
            tip_y = 0.92 - (0.40 + 0.72 * np.maximum(stroke, st["wing_kick"])) * wing_k
            down_wing = np.clip((fpy - tip_y) * 9.5, 0.0, 1.0) * np.clip((tip_y + 0.72 - fpy) * 4.5, 0.28, 1.0)
            down_wing *= np.where(np.sin(fpy * 15.0 + wp * 2.0) > -0.25, 1.0, 0.2)
        post_z = np.where(fpz > 0, 1.0, 0.62 if full_drop else 0.25)
        add_idx(rgb, fp, c["goose"], down_wing * post_z * wing_env * (0.80 + 0.28 * drop_surge) * build_hold * alive)

        # Crisp hi-hat feather flickers on front diagonals
        if ear.air > 0.30 and st["diags"].size:
            spark = (st["grain"][st["diags"]] + 0.41 * int(st["clock"] * 4)) % 1.0 < (0.25 * ear.air * wing_env)
            add_idx(rgb, st["diags"], c["goose"], spark.astype(np.float32) * 0.95 * build_hold * alive)

    # =========================================================================
    # 4. THE DARK CLIMBER (Crisp crimson grips on rear post; peels off & falls!)
    # =========================================================================
    if st["falling"] > 0.01:
        fall_posts = (2, 3) if s.drops >= 2 else (st["climb_post"],)
        for pid in fall_posts:
            idx = st["post_list"][pid]
            rgb[idx] *= 0.15  # clear the falling post so the plummeting intruder reads starkly
            dy = y[idx] - st["fall_y"]
            streak = np.clip(1.0 - np.abs(dy) * 5.2, 0.0, 1.0) + np.clip(1.0 - dy / 0.55, 0.0, 1.0) * (dy > 0) * 0.65
            add_idx(rgb, idx, c["climb"], streak * 1.4 * alive)
    elif not raging or f.pad["climber"].held:
        pid = 0 if f.pad["climber"].held else st["climb_post"]
        idx = st["post_list"][pid]
        cy = st["climb_y"]
        hand_a = np.clip(1.0 - np.abs(y[idx] - (cy + 0.14)) * 8.5, 0.0, 1.0)
        hand_b = np.clip(1.0 - np.abs(y[idx] - (cy - 0.18)) * 8.5, 0.0, 1.0)
        grip = (hand_a * (1.0 if st["grip_hand"] == 0 else 0.55)
                + hand_b * (1.0 if st["grip_hand"] == 1 else 0.55)) * (0.85 + 0.65 * st["grip_hit"])
        add_idx(rgb, idx, c["climb"], grip * alive)
        dust = (y[idx] < cy - 0.24) & (y[idx] > cy - 0.78) & (st["grain"][idx] > 0.58)
        add_idx(rgb, idx, c["slate"], dust.astype(np.float32) * 0.85 * alive)

    rgb *= s.light

    # =========================================================================
    # 5. HERO: RISING QUESTION-MARK NECKS & VIVID JABBING ORANGE BEAKS
    # =========================================================================
    # Vivid orange beaks OVERWRITE the white wings so they cut cleanly in pure orange!
    for k in range(4):
        j = float(st["jab"][k])
        if j < 0.05:
            continue
        if not raging and k >= 2 and st["honk_burst"] < 0.1:
            continue
        idx = st["top_corner_idx"][k]
        r = st["top_corner_r"][k]
        reach = (0.24 + 0.64 * j) * beak_k
        beak_shape = np.clip((reach - r) * 16.0, 0.0, 1.0)
        # Hard dark collar separates the orange beak from the white wing behind it
        if raging:
            collar = np.clip((reach + 0.14 - r) * 18.0, 0.0, 1.0) * (1.0 - beak_shape)
            rgb[idx] *= (1.0 - 0.85 * collar * j)[:, None]
        core = np.clip((reach * 0.34 - r) * 20.0, 0.0, 1.0)
        tone = c["beak"] * (1.0 - 0.35 * core[:, None]) + c["torch"] * (0.35 * core[:, None])
        mix = np.clip(beak_shape * min(1.0, j * 1.15), 0.0, 1.0)[:, None]
        rgb[idx] = rgb[idx] * (1.0 - mix) + tone * (mix * (1.15 if k < 2 else 0.90) * s.hero_light * alive)

    # In intro/calm/build: question-mark goose necks rise up the front posts on melodic phrases
    if not raging and (h.level > 0.12 or pre_drop):
        for side_i, pid in enumerate((0, 1)):
            nk = max(float(st["necks"][side_i * 2]), float(st["necks"][side_i * 2 + 1]))
            if nk > 0.18:
                idx = st["post_list"][pid]
                # Curved neck segment near upper front post + sharp orange beak bar at top
                neck_bar = np.clip((y[idx] - (0.88 - 0.58 * nk * beak_k)) * 12.0, 0.0, 1.0) * (y[idx] < 0.86)
                add_idx(rgb, idx, c["goose"], neck_bar * (0.45 + 0.55 * h.level) * s.hero_light * alive)
                beak_bar = np.clip(1.0 - np.abs(y[idx] - 0.82) * 20.0, 0.0, 1.0) * nk
                mix = (beak_bar * 0.95)[:, None]
                rgb[idx] = rgb[idx] * (1.0 - mix) + c["beak"] * (mix * s.hero_light * alive)

    f.light("honk", c["beak"], 0.25 + 0.75 * max(st["honk_burst"], float(st["jab"][:2].max())))
    f.light("climber", c["climb"], 0.25 + 0.75 * max(float(f.pad["climber"].held), st["grip_hit"]))
