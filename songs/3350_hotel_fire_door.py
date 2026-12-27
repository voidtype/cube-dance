"""The brass fire-door of a grand hotel opening out onto the night terrace.

On the front face, two dark bronze fire-door leaves meet down the centre: only their hot brass
leading edges and the burning furnace seam between them glow in the dark, with crisp horizontal
push-bars mid-way up the front posts. Every kick nudges the doors slightly ajar and rattles the
push-bars; rolling bass widens the ember threshold along the floor; claps sweep cool electric-aqua
terrace draughts across the upper side rails; each vocal or organ hook slides a champagne-white
transom bar horizontally across the front face by pitch.

In the build the doors latch dead shut, narrowing all light to one thin searing coral crack down
the front centre. At the drop both brass door-rims fly wide open from the centre round the front
posts onto the side rails, unleashing thick rising ember tongues on the front posts and bright aqua
terrace gusts, then shifting every eight bars between wide-open doorway, opposing swinging leaves,
a crisp striped brass-and-aqua rooftop awning, and a tilted aqua cross-draught slicing the frame.
Even drops flip the terrace wind to the front posts over a deep coral hearth.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Out The Fire (At The Hotel)", "artist": "Franky Rizardo", "bpm": 128.0, "seconds": 317}
SWATCHES = {
    "brass": "#ff9a24",
    "ember": "#ff2a06",
    "champagne": "#fff0c8",
    "aqua": "#00d8e8",
    "night": "#0c3c5c",
}
KNOBS = {
    "doors": Knob(1.0, 0.2, 1.5),
    "heat": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "burst": Pad("fire", "brass"),
    "latch": Pad("hold", "aqua"),
}
HALF = 1.3


def paint(rgb, idx, tone, amt):
    j = np.flatnonzero(amt > 0.008)
    if j.size:
        rgb[idx[j]] += tone * amt[j].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = z > 0.90
    back = z < -0.90
    front_rails = np.flatnonzero(cube.rails & front)
    front_top = np.flatnonzero(cube.rails & front & (y > 0.90))
    front_bot = np.flatnonzero(cube.rails & front & (y < -0.90))
    front_posts = np.flatnonzero(cube.posts & front)
    back_posts = np.flatnonzero(cube.posts & back)
    all_posts = np.flatnonzero(cube.posts)
    top_rails = np.flatnonzero(cube.rails & (y > 0.90))
    bot_rails = np.flatnonzero(cube.rails & (y < -0.90))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.90) & ~front & ~back)
    front_corners = np.flatnonzero(cube.corners & front)
    back_corners = np.flatnonzero(cube.corners & back)
    return {
        "hero": Hero("voice", 310, 1050),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "front_rails": front_rails,
        "front_top": front_top,
        "front_bot": front_bot,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "all_posts": all_posts,
        "top_rails": top_rails,
        "bot_rails": bot_rails,
        "side_rails": side_rails,
        "front_corners": front_corners,
        "back_corners": back_corners,
        "angle_l": 0.08,
        "angle_r": 0.08,
        "clock": 0.0,
        "kick": 0.0,
        "snap": 0.0,
        "bass": 0.0,
        "burst": 0.0,
        "hook": 0.0,
        "hook_x": 0.0,
        "wave": 9.0,
        "gust": 9.0,
        "gust_dir": 1.0,
    }


def door_rim(p, side, angle, reach, thick=0.14):
    """Leading brass edge of a hinged door leaf at front post (side*HALF, +HALF), swinging inward."""
    qx = (p[:, 0] - side * HALF) * (-side)
    qz = HALF - p[:, 2]
    ca, sa = np.float32(np.cos(angle)), np.float32(np.sin(angle))
    along = qx * ca + qz * sa
    perp = np.abs(-qx * sa + qz * ca)
    # Only the sharp leading rim near along == reach (so the door panel stays dark, not a wash)
    rim = np.clip((0.18 - np.abs(along - reach)) * 14.0, 0.0, 1.0)
    plane = np.clip((thick - perp) * 16.0, 0.0, 1.0)
    return rim * plane


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(angle_l=0.08, angle_r=0.08, kick=0.0, snap=0.0, bass=0.0, burst=0.0, hook=0.0, wave=9.0, gust=9.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = max(0.30, min(1.0, 3.0 * f.energy))
    doors_k = f.knob["doors"]
    heat_k = f.knob["heat"]
    latched = f.pad["latch"].held

    if s.drop:
        st["burst"] = 1.0
        st["wave"] = 0.0
    if f.pad["burst"].pressed and st["burst"] < 0.35:
        st["burst"] = 1.0
        st["wave"] = 0.0

    st["kick"] = 1.0 if (ear.kick or s.drop) else st["kick"] * np.exp(-beats / 0.50)
    if ear.kick or s.drop:
        st["wave"] = 0.0
    st["wave"] += beats
    if ear.snap:
        st["snap"] = 1.0
        st["gust"] = 0.0
        st["gust_dir"] *= -1.0
    else:
        st["snap"] *= np.exp(-beats / 0.55)
    st["gust"] += beats
    st["burst"] *= np.exp(-beats / 2.2)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))

    raging = (s.storm > 0.5 and s.drops > 0) or st["burst"] > 0.15
    if latched:
        raging = False
    even_drop = s.drops > 0 and s.drops % 2 == 0
    act = (s.scene + (1 if even_drop else 0)) % 4
    near_drop = (s.togo < 12.0) and not raging
    squeeze = float(np.clip(1.0 - s.togo / 12.0, 0.0, 1.0)) if near_drop else 0.0
    build_hold = 1.0 - 0.55 * squeeze
    if s.drive < 0.45 and not raging:
        build_hold *= 0.72

    # --- Door angles: tightly closed in build, nudging on intro kicks, flying wide on drops ---
    if latched or near_drop:
        want_l = want_r = 0.02
    elif raging:
        open_max = min(1.52, 1.42 * doors_k)
        if s.since < 3.0 or st["burst"] > 0.35:
            want_l = want_r = open_max
        elif act == 0:
            want_l = want_r = open_max * (0.90 + 0.10 * st["kick"])
        elif act == 1:
            sw = 0.5 + 0.5 * np.sin(np.pi * st["clock"] / 4.0)
            want_l = open_max * (0.12 + 0.88 * sw)
            want_r = open_max * (0.12 + 0.88 * (1.0 - sw))
        elif act == 2:
            want_l = want_r = open_max * (0.95 - 0.20 * st["snap"])
        else:
            want_l = want_r = open_max * (0.55 + 0.40 * np.cos(np.pi * st["clock"] / 8.0))
    else:
        want_l = want_r = (0.08 + 0.30 * st["kick"] * s.drive) * doors_k if s.drive > 0.4 else 0.04

    rate = 0.16 if raging else 0.32
    step = 1.0 - np.exp(-beats / rate)
    st["angle_l"] += (want_l - st["angle_l"]) * step
    st["angle_r"] += (want_r - st["angle_r"]) * step

    p, x, y, z = st["p"], st["x"], st["y"], st["z"]
    go = max(s.drive, 1.0 if raging else 0.0)
    power = alive * build_hold
    primary = c["aqua"] if (raging and even_drop) else c["brass"]
    fire_col = c["ember"]
    cool_col = c["brass"] if (raging and even_drop) else c["aqua"]

    # --- 1. Swinging brass door rims (two crisp blades, NOT filled panels!) ---
    reach = 1.24 * min(1.18, 0.85 + 0.15 * doors_k)
    rim_l = door_rim(p, -1.0, st["angle_l"], reach, thick=0.16)
    rim_r = door_rim(p, 1.0, st["angle_r"], reach, thick=0.16)
    rims = np.maximum(rim_l, rim_r)
    rim_idx = np.flatnonzero(rims > 0.02)
    if rim_idx.size:
        rim_gain = (0.70 + 0.40 * st["kick"]) * power * (1.15 if raging else 0.90) * heat_k
        rgb[rim_idx] += primary * (rims[rim_idx] * rim_gain)[:, None]

    # --- 2. Front doorway furnace crack (narrow in build/intro, wide glowing threshold in drop) ---
    fr = st["front_rails"]
    if near_drop or latched:
        # Tight searing centre crack on front top & bottom rails — everything else dark!
        seam_w = 0.14 + 0.12 * (1.0 - squeeze) + 0.08 * st["kick"]
        crack = np.clip((seam_w - np.abs(x[fr])) * 10.0, 0.0, 1.0)
        paint(rgb, fr, fire_col, crack * (0.55 + 0.35 * st["kick"]) * alive * heat_k)
        paint(rgb, fr, c["champagne"], np.clip((0.06 - np.abs(x[fr])) * 24.0, 0.0, 1.0) * 0.65 * alive)
    elif not raging:
        # Intro / breakdown: crisp centre ember seam + rolling bass licks along front floor only
        seam_w = 0.18 + 0.32 * st["bass"] * go
        crack = np.clip((seam_w - np.abs(x[fr])) * 9.0, 0.0, 1.0)
        paint(rgb, fr, fire_col, crack * (0.45 + 0.50 * st["bass"]) * power * heat_k)
        # Bass breath along bottom front rail only (keeps top front sparse for the hero!)
        fb = st["front_bot"]
        if go > 0.3:
            lick = np.clip((0.55 + 0.55 * st["bass"] - np.abs(x[fb])) * 8.0, 0.0, 1.0)
            ripple = 0.45 + 0.55 * (np.sin(5.5 * np.abs(x[fb]) - 2.8 * st["clock"]) > -0.1)
            paint(rgb, fb, c["brass"], lick * ripple * (0.35 + 0.50 * st["bass"]) * go * power * heat_k)
    else:
        # Drop: doorway wide open! Bold furnace heat pouring across the front floor & top lintel rims
        fb = st["front_bot"]
        ripple = 0.40 + 0.60 * np.clip(np.sin(4.5 * np.abs(x[fb]) - 3.2 * st["clock"]) * 3.0, 0.0, 1.0)
        paint(rgb, fb, fire_col, (0.55 + 0.50 * st["bass"]) * ripple * alive * heat_k)
        paint(rgb, fb, primary, np.clip((0.35 + 0.45 * st["kick"] - np.abs(x[fb])) * 6.0, 0.0, 1.0) * 0.85 * alive)
        # Spill partially down the two side bottom rails (not the back!)
        sr = st["side_rails"]
        low_side = y[sr] < -0.90
        reach_z = np.clip((z[sr] + 0.35 + 0.75 * st["bass"]) * 3.5, 0.0, 1.0) * low_side
        paint(rgb, sr, fire_col, reach_z * (0.40 + 0.45 * st["bass"]) * alive * heat_k)

    # --- 3. Front-post brass push-bars & rising kick flames ---
    fp = st["front_posts"]
    if near_drop or latched:
        # Just a tight brass keyhole bar mid-post
        key = np.clip((0.14 - np.abs(y[fp])) * 16.0, 0.0, 1.0)
        paint(rgb, fp, c["brass"], key * (0.45 + 0.35 * st["kick"]) * alive * (1.0 - 0.4 * squeeze))
    else:
        # Push-bar mid-height on front posts rattles on kicks
        bar_h = (0.16 + 0.24 * st["kick"] * go) if not raging else (0.28 + 0.30 * st["kick"])
        bar = np.clip((bar_h - np.abs(y[fp])) * 12.0, 0.0, 1.0)
        paint(rgb, fp, primary, bar * (0.50 + 0.55 * st["kick"]) * power * heat_k)
        # Rising ember flame tongues on every kick
        if st["wave"] < 1.25 and (go > 0.35 or raging):
            posts = st["all_posts"] if (raging and act in (0, 2)) else fp
            head = -1.25 + 2.35 * st["wave"]
            gap = head - y[posts]
            tongue = np.clip(gap * 12.0, 0.0, 1.0) * np.clip(1.0 - gap / (0.62 if raging else 0.42), 0.0, 1.0)
            fade = np.clip(1.25 - st["wave"], 0.0, 1.0)
            # In drop act 0/2 front posts burn bright coral, back posts cooler accent
            tone_p = fire_col if not (raging and even_drop) else c["aqua"]
            paint(rgb, posts, tone_p, tongue * fade * go * power * (1.20 if raging else 0.90) * heat_k)

    # --- 4. Clap / snare: crisp electric-aqua terrace wind sweeping across the upper side/top rails ---
    if st["gust"] < 1.25 and not near_drop and not latched and (go > 0.25 or raging):
        tr = st["top_rails"]
        sweep = -HALF + 2.6 * (st["gust"] / 1.05)
        pos = x[tr] * st["gust_dir"]
        band = np.clip((0.36 - np.abs(pos - sweep)) * 9.0, 0.0, 1.0)
        fade = np.clip(1.25 - st["gust"], 0.0, 1.0)
        paint(rgb, tr, cool_col, band * fade * (1.05 if raging else 0.78) * power)
    elif not near_drop and not raging:
        # Subtle cool aqua breeze dots moving slowly along the side rails so sides aren't dead
        sr = st["side_rails"]
        breeze = np.clip((0.26 - np.abs(((z[sr] * 0.5 - st["clock"] * 0.14) % 1.0) - 0.5) * 2.0) * 8.0, 0.0, 1.0)
        paint(rgb, sr, c["aqua"], breeze * (0.28 + 0.40 * ear.air) * power)

    # --- 5. Drop-specific acts (distinct 8-bar architecture, crisp dark gaps, NO white flash!) ---
    if raging:
        # Drop launch: bold brass & aqua burst on the front corner hinges and outward along front rails
        if st["burst"] > 0.02:
            b = st["burst"]
            fc = st["front_corners"]
            paint(rgb, fc, primary, np.full(fc.size, b * 1.15 * alive, np.float32))
            # Expanding ember-brass ring from doorway centre out toward the front posts
            ring_x = 1.35 * (1.0 - b)
            ring = np.clip((0.32 - np.abs(np.abs(x[fr]) - ring_x)) * 10.0, 0.0, 1.0)
            paint(rgb, fr, c["champagne"] if b > 0.55 else primary, ring * b * 1.1 * alive)

        if act == 0:
            # Wide-open terrace doorway: brass upper lintel bars + aqua offbeat corner beacons
            ft = st["front_top"]
            open_gap = (np.abs(x[ft]) > 0.32).astype(np.float32)  # crisp dark doorway centre overhead
            paint(rgb, ft, primary, open_gap * (0.65 + 0.45 * st["kick"]) * alive * heat_k)
            hat = np.clip(2.4 * ear.air - 0.12, 0.0, 1.0)
            paint(rgb, st["front_corners"], cool_col, np.full(st["front_corners"].size, (0.30 + 0.65 * hat) * alive, np.float32))
        elif act == 1:
            # Opposing swinging door leaves: aqua hinge corners pulse on claps + warm side rail notches
            fc = st["front_corners"]
            side_pick = (x[fc] > 0) if (int(st["clock"] // 4) % 2 == 0) else (x[fc] < 0)
            paint(rgb, fc, cool_col, side_pick.astype(np.float32) * (0.45 + 0.65 * st["snap"]) * alive)
            sr = st["side_rails"]
            notch = np.clip((0.22 - np.abs(z[sr] - 0.4 * np.sin(np.pi * st["clock"] / 4.0))) * 10.0, 0.0, 1.0)
            paint(rgb, sr, primary, notch * 0.85 * alive * heat_k)
        elif act == 2:
            # Striped penthouse terrace awning across top rails (hard 45% duty stripes with black gaps)
            tr = st["top_rails"]
            phase = (x[tr] * 1.1 + z[tr] * 0.55 - st["clock"] * 0.25) % 1.0
            warm_s = (phase < 0.28).astype(np.float32)
            cool_s = ((phase >= 0.50) & (phase < 0.74)).astype(np.float32)
            paint(rgb, tr, primary, warm_s * (0.75 + 0.35 * st["kick"]) * alive * heat_k)
            paint(rgb, tr, cool_col, cool_s * (0.70 + 0.35 * st["snap"]) * alive)
        else:
            # Act 3: Tilted cool-aqua cross-draught plane slicing through the warm cube
            q = turned(p, st["clock"] * 0.34, 0.68, 0.35)
            cut = inside(slab(q, 0.13 + 0.06 * st["snap"]))
            cut_idx = np.flatnonzero(cut > 0.02)
            if cut_idx.size:
                rgb[cut_idx] += cool_col * (cut[cut_idx] * (0.85 + 0.30 * st["kick"]) * alive)[:, None]
            # Hot ember anchors on opposite front corners
            fc = st["front_corners"]
            diag = ((x[fc] > 0) == (y[fc] > 0)).astype(np.float32)
            paint(rgb, fc, fire_col, diag * (0.55 + 0.50 * st["kick"]) * alive * heat_k)

        if even_drop:
            # Crisp back-post anchor stripes so even drops feel architecturally deeper
            bp = st["back_posts"]
            bars = (np.sin(y[bp] * 4.5 - st["clock"] * 1.5) > 0.35).astype(np.float32)
            paint(rgb, bp, fire_col, bars * 0.70 * alive * heat_k)

    # Fade cleanly into drops; make room for the hero
    rgb *= s.light * (1.0 - 0.32 * h.shine * (0.45 if raging else 0.85))

    # --- 6. Hero: champagne-white brass transom bar gliding across the front face on each note ---
    if h.note:
        st["hook"] = 1.0
        st["hook_x"] = (h.pitch * 2.0 - 1.0) * 1.00
    else:
        st["hook"] = max(st["hook"] * np.exp(-beats / 0.50), 0.55 * h.level if h.on else 0.0)

    if st["hook"] > 0.05:
        ft = st["front_top"]
        span_x = 0.22 + 0.28 * st["hook"]
        bar = np.clip((span_x - np.abs(x[ft] - st["hook_x"])) * 12.0, 0.0, 1.0)
        hl = st["hook"] * s.hero_light * alive
        paint(rgb, ft, c["champagne"], bar * hl * 1.35)
        # Short matching reflection on the front floor directly underneath
        fb = st["front_bot"]
        foot = np.clip((0.16 - np.abs(x[fb] - st["hook_x"])) * 14.0, 0.0, 1.0)
        paint(rgb, fb, c["champagne"], foot * hl * 0.85)
