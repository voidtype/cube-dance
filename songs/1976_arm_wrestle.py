"""Arm wrestling, eye to eye over a small oak table. Thick terracotta and teal forearms rise from
a compact oak table at the center of the front floor rail and lock in one clenched white-hot fist
along the top rail, pivoting left and right with the dirtybird bassline while two unblinking golden
eyes stare across the top corners.

Before each drop the match deadlocks center and dims into white-knuckle tension. On the drop the
whole joined arm slams down a front post onto the floor corner, the oak table jumps off the ground,
and across the drops they play best of three: terracotta pins right, teal slams back left, and the
decider erupts across the whole frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Eye I Eye",
    "artist": "Claude VonStroke",
    "bpm": 123.0,
    "seconds": 394,
}
SWATCHES = {
    "terra": "#ff521e",
    "teal": "#00dccb",
    "knuckle": "#fff0d6",
    "table": "#c87828",
    "eye": "#ffd840",
}
KNOBS = {
    "bias": Knob(0.0, -1.0, 1.0),
    "strain": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "slam": Pad("fire", "knuckle"),
    "rematch": Pad("toggle", "eye"),
}


def _add(rgb, tone, mask, idx=None):
    hit = np.flatnonzero(mask > 0.008)
    if hit.size:
        rgb[hit if idx is None else idx[hit]] += mask[hit, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = np.flatnonzero(z > 0.72)
    front_top = np.flatnonzero((z > 0.72) & (y > 0.78))
    front_bot = np.flatnonzero((z > 0.72) & (y < -0.78))
    top_rails = np.flatnonzero((y > 0.78) & (~at.post))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    # Compact small oak table centered on front floor rail (|x| < 0.72)
    small_table = np.flatnonzero((z > 0.72) & (y < -0.78) & (np.abs(x) < 0.74))
    grain = (0.60 + 0.40 * np.sin(x[small_table] * 12.0 + 2.2 * at.grain[small_table])).astype(np.float32)
    # Two unblinking eyes at the front-top corners
    eye_l_d = np.linalg.norm(p - np.array([-1.0, 1.0, 1.0], np.float32), axis=1).astype(np.float32)
    eye_r_d = np.linalg.norm(p - np.array([1.0, 1.0, 1.0], np.float32), axis=1).astype(np.float32)
    eye_l = np.flatnonzero(eye_l_d < 0.34)
    eye_r = np.flatnonzero(eye_r_d < 0.34)
    # Slam impact corners (front-bottom left & right)
    pad_l_d = np.linalg.norm(p - np.array([-1.0, -1.0, 1.0], np.float32), axis=1).astype(np.float32)
    pad_r_d = np.linalg.norm(p - np.array([1.0, -1.0, 1.0], np.float32), axis=1).astype(np.float32)
    return {
        "hero": Hero("stab", 320, 1150),
        "score": Score(),
        "at": at,
        "x": x, "y": y, "z": z,
        "front": front,
        "front_top": front_top,
        "front_bot": front_bot,
        "small_table": small_table,
        "grain": grain,
        "top_rails": top_rails,
        "posts": posts,
        "front_posts": front_posts,
        "eye_l": eye_l, "eye_l_d": eye_l_d[eye_l],
        "eye_r": eye_r, "eye_r_d": eye_r_d[eye_r],
        "pad_l_d": pad_l_d,
        "pad_r_d": pad_r_d,
        "depth": np.where(z > 0.65, 1.0, np.where(z > -0.65, 0.55, 0.32)).astype(np.float32),
        "post_z": np.where(z[posts] > 0.5, 1.15, 0.55).astype(np.float32),
        # Match state
        "lean": 0.0,
        "slam_age": 99.0,
        "slam_side": 1.0,
        "kick_t": 9.0,
        "clap_t": 9.0,
        "gaze": 0.0,
        "gaze_side": 1.0,
        "clock": 0.0,
        "surge": 0.0,
        "match_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    bias = float(f.knob["bias"])
    strain = float(f.knob["strain"])
    flip = -1.0 if f.pad["rematch"].active else 1.0

    if f.discontinuity:
        st.update(lean=0.0, slam_age=99.0, kick_t=9.0, clap_t=9.0, gaze=0.0, surge=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = min(1.0, max(0.32 if f.energy > 0.01 else 0.0, 3.2 * f.energy))
    raging = s.storm > 0.5 and s.drops > 0
    act = s.scene % 4

    # Hold the build down cleanly over the last 8 beats before drop
    pre_drop = (s.togo < 9.0) and (s.since > 8.0) and not raging
    deadlock = float(np.clip((9.0 - s.togo) / 7.5, 0.0, 1.0)) if pre_drop else 0.0
    build_dim = 1.0 - 0.72 * deadlock

    # --- Drop Slam & Pad Slam ---
    if s.drop or f.pad["slam"].pressed:
        st["slam_age"] = 0.0
        if s.drop:
            st["match_n"] += 1
        # Best of three: odd drops slam right (+1, terra), even drops slam left (-1, teal)
        side = (1.0 if (st["match_n"] % 2 == 1) else -1.0) * flip
        if f.pad["slam"].pressed and not s.drop:
            side = -st["slam_side"]
        st["slam_side"] = side
        st["lean"] = side * 1.05

    st["slam_age"] += beats
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else st["kick_t"] + beats
    st["clap_t"] = 0.0 if ear.snap else st["clap_t"] + beats

    # Hero ("stab"): Eye I Eye stabs surge the wrestle and shoot a golden gaze across the top
    if h.note:
        st["gaze"] = 1.0
        st["gaze_side"] = -st["gaze_side"]
        push = (0.38 if raging else 0.25) * strain * (1.0 if h.pitch > 0.45 else -1.0) * flip
        st["surge"] = float(np.clip(st["surge"] + push, -0.78, 0.78))
    st["gaze"] = max(st["gaze"] * np.exp(-beats / 0.55), 0.40 * h.level * h.on)
    st["surge"] *= np.exp(-beats / 2.4)

    # Match choreography: lean angle (-1 = pinned left, 0 = locked top-center, +1 = pinned right)
    if pre_drop:
        target_lean = 0.04 * np.sin(st["clock"] * 6.5) * deadlock + bias * 0.2
    elif st["slam_age"] < 3.6:
        # Slammed flat onto the corner! On Match 3 (decider), slams right then rebounds left!
        if st["match_n"] >= 3 and st["slam_age"] >= 1.8:
            target_lean = -st["slam_side"] * 1.0
        else:
            target_lean = st["slam_side"] * 1.0
    elif raging:
        if act == 0:
            target_lean = st["slam_side"] * (0.58 + 0.30 * np.sin(st["clock"] * 0.55)) + st["surge"] * 0.45 + bias * 0.4
        elif act == 1:
            tug = 0.65 * np.sin(st["clock"] * 0.75) + 0.25 * (ear.thump - ear.crack) * flip
            target_lean = tug * strain + st["surge"] * 0.4 + bias * 0.5
        elif act == 2:
            lunge = 0.54 * np.sin(st["clock"] * 0.48) * (0.55 + 0.45 * ear.rumble)
            target_lean = lunge * strain + st["surge"] * 0.45 + bias * 0.4
        else:
            side_now = st["slam_side"] if ((ear.beats // 8) % 2 == 0) else -st["slam_side"]
            target_lean = side_now * (0.76 + 0.16 * ear.thump) + bias * 0.3
    else:
        # Intro / breakdown: unmistakable lean left and right, trembling slightly
        target_lean = (0.42 * np.sin(st["clock"] * 0.36) + 0.18 * np.sin(st["clock"] * 0.92)) * strain + st["surge"] * 0.35 + bias * 0.5

    target_lean = float(np.clip(target_lean, -1.0, 1.0))
    tau = 0.10 if st["slam_age"] < 2.0 else 0.26
    st["lean"] += (target_lean - st["lean"]) * (1.0 - np.exp(-beats / tau))
    # Smooth muscle tremble (<= 2.5 Hz so zero strobe)
    tremble = (0.025 + 0.04 * ear.rumble * s.drive + 0.03 * deadlock) * strain * np.sin(st["clock"] * 7.2)
    lean = float(np.clip(st["lean"] + tremble, -1.05, 1.05))

    col_l = c["terra"] if flip > 0 else c["teal"]
    col_r = c["teal"] if flip > 0 else c["terra"]

    # --- 1. The Small Oak Table (compact center of front floor rail, jumps off ground on slam!) ---
    hop = 0.0
    if st["slam_age"] < 4.5:
        hop = float(abs(np.sin(st["slam_age"] * np.pi * 0.90)) * np.exp(-st["slam_age"] / 1.8) * 0.85)
    elif raging and st["kick_t"] < 0.72:
        hop = float(np.sin((st["kick_t"] / 0.72) * np.pi) * 0.32 * s.drive)
    table_y = -0.96 + hop
    # Compact tabletop right in front of the crowd
    st_idx = st["small_table"]
    tbl_pow = (0.58 + 0.35 * ear.thump * s.drive) * st["grain"] * alive * build_dim * (1.20 if raging else 0.85)
    _add(rgb, c["table"], tbl_pow, st_idx)
    if hop > 0.04:
        # Jumping wooden table bounces visibly up the front posts (and side posts on big slams)
        slab_m = np.clip(1.0 - np.abs(y[st["posts"]] - table_y) / 0.20, 0.0, 1.0)
        p_wt = st["post_z"] if st["slam_age"] < 4.5 else np.where(z[st["posts"]] > 0.5, 1.15, 0.25).astype(np.float32)
        _add(rgb, c["table"] * 0.72 + c["knuckle"] * 0.28, slab_m * (0.70 + 0.55 * hop) * p_wt * alive * build_dim, st["posts"])

    # --- 2. The Pivoting Joined Forearms & Clenched Fist (Front Face Star!) ---
    # Pivots from elbow center (0, -1, +1) by angle theta = lean * 1.18 rad (~68 deg)
    # Left half of the beam is terracotta, right half is teal, seam is knuckle-white fist!
    arm_bright = alive * (1.15 if raging else (0.92 * (1.0 - 0.35 * deadlock)))
    muscle = 0.78 + 0.32 * ear.rumble * s.drive + 0.20 * ear.thump
    slammed = abs(lean) > 0.84

    # Project the pivoting arm onto the FRONT face (front top rail + front posts + front bottom rail)
    fr = st["front"]
    fx, fy = x[fr], y[fr]
    ang = np.float32(lean * 1.18)
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    # Signed lateral offset from the arm centerline passing through (0, -1)
    # Positive = right side (teal), Negative = left side (terracotta)
    signed = fx * ca - (fy + 1.0) * sa
    # Half-width of each forearm (thins during pre-drop deadlock, bulges with bass in chorus)
    arm_w = (0.34 if raging else 0.28) * (1.0 - 0.42 * deadlock) + 0.08 * ear.rumble * s.drive
    fist_w = 0.13 + 0.06 * st["gaze"] - 0.04 * deadlock
    above_table = (fy > -0.82) | (np.abs(fx) < 0.72)

    if not slammed:
        # Crisp terracotta left forearm + teal right forearm + white knuckle fist locked right at center!
        l_mask = ((signed < -fist_w * 0.6) & (signed > -arm_w - fist_w)) & above_table
        r_mask = ((signed > fist_w * 0.6) & (signed < arm_w + fist_w)) & above_table
        knuck = np.clip(1.0 - np.abs(signed) / fist_w, 0.0, 1.0) * (fy > 0.25)
        # Subtle muscle sinew texture along the arms
        vein = (0.76 + 0.24 * np.sin(fy * 7.0 - st["clock"] * 2.8 * way))
        _add(rgb, col_l, l_mask.astype(np.float32) * vein * muscle * arm_bright, fr)
        _add(rgb, col_r, r_mask.astype(np.float32) * vein * muscle * arm_bright, fr)
        _add(rgb, c["knuckle"], knuck * (1.15 + 0.35 * st["gaze"]) * alive * (1.0 - 0.20 * deadlock), fr)

        # Two grounded elbows gripping the bottom-left and bottom-right of the front posts (compact cuffs!)
        fp = st["front_posts"]
        elbow = (y[fp] < -0.35 + 0.25 * ear.thump * s.drive)
        _add(rgb, col_l, (elbow & (x[fp] < 0)).astype(np.float32) * 0.85 * arm_bright * (1.0 - 0.5 * deadlock), fp)
        _add(rgb, col_r, (elbow & (x[fp] > 0)).astype(np.float32) * 0.85 * arm_bright * (1.0 - 0.5 * deadlock), fp)
    else:
        # SLAMMED! The joined arm crashes flat down the pinned post onto the floor corner!
        win_col = col_l if lean > 0 else col_r
        win_side = 1.0 if lean > 0 else -1.0
        pin_d = st["pad_r_d"] if win_side > 0 else st["pad_l_d"]
        fist_slam = np.clip((0.58 + 0.22 * ear.thump - pin_d) * 5.0, 0.0, 1.0)
        _add(rgb, c["knuckle"], fist_slam * 1.40 * alive)
        # Winner's color dominates the pinned post & floor side
        win_post = (np.sign(x[st["front_posts"]]) == win_side) & (y[st["front_posts"]] < 0.55)
        _add(rgb, win_col, win_post.astype(np.float32) * 1.20 * alive, st["front_posts"])
        win_fl = (np.sign(x[st["front_bot"]]) == win_side) | (np.abs(x[st["front_bot"]]) < 0.50)
        _add(rgb, win_col, win_fl.astype(np.float32) * 1.15 * alive, st["front_bot"])

    # --- 3. Chorus Groove & 3D Depth (kicks, claps & dirtybird bass across the whole cube!) ---
    if raging:
        go = s.drive * alive * build_dim
        bp = st["posts"]
        # Kick: crisp opposing terracotta/teal power rings slamming down the 4 posts toward the table
        if st["kick_t"] < 0.90:
            ky = 1.0 - 2.2 * st["kick_t"]
            ring = np.clip(1.0 - np.abs(y[bp] - ky) / 0.28, 0.0, 1.0)
            left_m = (x[bp] < 0).astype(np.float32)
            _add(rgb, col_l, ring * left_m * st["post_z"] * go * 1.10, bp)
            _add(rgb, col_r, ring * (1.0 - left_m) * st["post_z"] * go * 1.10, bp)

        # Clap: crisp knuckle-white smack on the side top rails
        if st["clap_t"] < 0.55:
            tr = st["top_rails"]
            snap_v = float(np.exp(-st["clap_t"] / 0.20))
            side_r = (np.abs(z[tr]) < 0.85).astype(np.float32)
            _add(rgb, c["knuckle"], side_r * snap_v * go * 1.15, tr)

        # Bass wobble: rhythmic terracotta vs teal bands sweeping the side/back top rails (act-varied)
        tr = st["top_rails"]
        side_only = (z[tr] < 0.72)
        if act in (0, 2):
            wob = np.clip(np.sin(z[tr] * 4.5 + st["clock"] * 2.2 * way * st["slam_side"]) - 0.15, 0.0, 1.0).astype(np.float32)
        else:
            wob = np.clip(np.sin(x[tr] * 4.5 - st["clock"] * 2.6 * way) - 0.15, 0.0, 1.0).astype(np.float32)
        wob *= side_only.astype(np.float32) * (0.45 + 0.55 * ear.rumble) * go * 0.90
        _add(rgb, col_l, wob * (x[tr] < 0).astype(np.float32), tr)
        _add(rgb, col_r, wob * (x[tr] >= 0).astype(np.float32), tr)

    # Drop slam shockwave sweeping out from the pinned corner across the cube!
    if st["slam_age"] < 3.4:
        age = st["slam_age"]
        pin_d = st["pad_r_d"] if st["slam_side"] > 0 else st["pad_l_d"]
        wave = np.clip(1.0 - np.abs(pin_d - age * 1.50) / 0.34, 0.0, 1.0)
        fade = float(np.exp(-age / 1.3))
        win_col = col_l if st["slam_side"] > 0 else col_r
        _add(rgb, win_col * 0.62 + c["knuckle"] * 0.38, wave * fade * 1.45 * alive * st["depth"])

    rgb *= s.light

    # --- 4. Hero last: "Eye I Eye" — two unblinking golden eyes staring across the front corners ---
    eye_pow = alive * s.hero_light * (0.65 + 0.55 * st["gaze"]) * (1.0 - 0.30 * deadlock)
    el_iris = np.clip((0.24 + 0.09 * st["gaze"] - st["eye_l_d"]) * 8.0, 0.0, 1.0)
    _add(rgb, c["eye"], el_iris * eye_pow * (1.15 if st["gaze_side"] < 0 else 0.78), st["eye_l"])
    er_iris = np.clip((0.24 + 0.09 * st["gaze"] - st["eye_r_d"]) * 8.0, 0.0, 1.0)
    _add(rgb, c["eye"], er_iris * eye_pow * (1.15 if st["gaze_side"] > 0 else 0.78), st["eye_r"])

    # Gaze dart shooting straight eye-to-eye across the front top rail on every stab
    if st["gaze"] > 0.12:
        ft = st["front_top"]
        dart_x = st["gaze_side"] * (1.0 - 2.0 * min(1.0, (1.0 - st["gaze"]) * 1.5))
        beam = np.clip(1.0 - np.abs(x[ft] - dart_x) / (0.28 + 0.22 * h.level), 0.0, 1.0)
        _add(rgb, c["eye"] * 0.68 + c["knuckle"] * 0.32, beam * st["gaze"] * alive * s.hero_light * (1.15 if raging else 0.85), ft)

    f.light("slam", c["knuckle"], 0.25 + 0.75 * float(np.exp(-st["slam_age"] / 1.5)))
    f.light("rematch", col_l if flip > 0 else col_r, 0.45 + 0.55 * float(f.pad["rematch"].active))
