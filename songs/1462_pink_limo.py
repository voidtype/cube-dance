"""A flamingo-pink stretch limousine far too long for the city, sliding around the bottom of the cube.

In the intro and breakdown, one absurdly long glossy flamingo-pink slab with a row of warm
champagne-lit windows, bright pearl headlights and magenta tail-lights wraps around two or three
bottom edges at once—its tail still arriving at one front corner as its nose turns the next—while
streetlamp reflections glide down the front posts with the beat. Before a drop the limo brakes
across the front face and the streetlamps dim. At the drop the sunroofs pop open all down its back,
blasting champagne light up the posts as hot-pink arms ringed with gleaming gold bracelets shoot
up to the ceiling on every kick, while snares fire pearl paparazzi flashes across the front top
rail. Scenes shift from cruising party arms to a front-stage VIP showcase, mirrored ceiling
party-bus windows and fast corner drifts; the second drop flips to golden VIP sleeves with hot-pink
and pearl bracelets and a second champagne-gold limo chasing nose-to-tail.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Ladies Night - Drumsound & Bassline Smith VIP",
    "artist": "Demo and Cease",
    "bpm": 174.0,
    "seconds": 277,
}
SWATCHES = {
    "flamingo": "#ff2088",
    "magenta": "#b5005c",
    "champagne": "#ffe8a4",
    "gold": "#ffb200",
    "pearl": "#fff4fa",
}
KNOBS = {
    "stretch": Knob(1.0, 0.4, 1.3),
    "cruise": Knob(1.0, 0.2, 2.2),
}
PADS = {
    "sunroof": Pad("fire", "gold"),
    "brake": Pad("hold", "flamingo"),
}


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    rgb[idx] += much[lit].astype(np.float32)[:, None] * tone


def perimeter_coord(x, z):
    """Distance 0..4 clockwise along a square perimeter: 0..1 front (z=+1, x:-1->+1), 1..2 right, 2..3 back, 3..4 left."""
    u = np.empty_like(x, dtype=np.float32)
    on_front = z >= np.abs(x)
    on_right = x > np.abs(z)
    on_back = -z >= np.abs(x)
    on_left = -x > np.abs(z)
    u[on_front] = 0.5 * (x[on_front] + 1.0)
    u[on_right] = 1.0 + 0.5 * (1.0 - z[on_right])
    u[on_back] = 2.0 + 0.5 * (1.0 - x[on_back])
    u[on_left] = 3.0 + 0.5 * (z[on_left] + 1.0)
    return u % 4.0


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    floor = np.flatnonzero((~at.post) & (y < -0.78))
    ceil = np.flatnonzero((~at.post) & (y > 0.78))
    fceil = np.flatnonzero((~at.post) & (y > 0.78) & (z > 0.72))
    posts = np.flatnonzero(at.post)
    fposts = np.flatnonzero(at.post & (z > 0.72))
    fcorners = np.flatnonzero(at.corner & (z > 0.5))

    u_floor = perimeter_coord(x[floor], z[floor])
    u_ceil = perimeter_coord(x[ceil], z[ceil])

    h_post = ((y[posts] + 1.0) * 0.5).astype(np.float32)
    p_front = z[posts] > 0.0
    p_right = x[posts] > 0.0
    post_corner = np.where(p_front & (~p_right), 0,
                  np.where(p_front & p_right, 1,
                  np.where((~p_front) & p_right, 2, 3))).astype(np.int32)

    return {
        "hero": Hero("lead", 380, 1050),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "floor": floor,
        "ceil": ceil,
        "fceil": fceil,
        "posts": posts,
        "fposts": fposts,
        "fcorners": fcorners,
        "u_floor": u_floor,
        "u_ceil": u_ceil,
        "h_post": h_post,
        "p_front": p_front,
        "post_corner": post_corner,
        "grain": at.grain,
        "clock": 0.0,
        "nose": 1.35,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "hook": 0.0,
        "hook_pos": 0.5,
        "pop": 9.0,
        "pop_cd": 0.0,
        "arm_h": np.zeros(4, np.float32),
        "beat_n": 0,
    }


def draw_limo(rgb, idx, u_arr, nose, length, c, power, bass, hook, gold_body=False):
    """Draw a stretch limousine along perimeter coordinate u_arr in [0, 4)."""
    behind = (nose - u_arr) % 4.0
    in_car = behind <= length
    if not np.any(in_car):
        return
    sel = np.flatnonzero(in_car)
    s_pos = behind[sel]
    dst = idx[sel]

    body = np.clip(s_pos * 22.0, 0.0, 1.0) * np.clip((length - s_pos) * 22.0, 0.0, 1.0)
    head = np.clip((0.15 - s_pos) * 20.0, 0.0, 1.0)
    tail = np.clip((s_pos - (length - 0.15)) * 20.0, 0.0, 1.0)

    # Row of discrete champagne-lit windows down the stretch chassis
    in_cabin = (s_pos > 0.30) & (s_pos < length - 0.24)
    win_u = (s_pos - 0.30) * 4.2
    win_mask = in_cabin & (np.abs((win_u % 1.0) - 0.5) < 0.27)
    win = win_mask.astype(np.float32)

    shell_col = c["gold"] if gold_body else c["flamingo"]
    trim_col = c["flamingo"] if gold_body else c["magenta"]
    win_col = c["pearl"] if gold_body else c["champagne"]

    chassis = body * (1.0 - 0.72 * win) * (1.0 - head) * (1.0 - tail)
    paint(rgb, shell_col, chassis * power * (0.82 + 0.32 * bass), dst)
    paint(rgb, win_col, win * body * power * (0.88 + 0.45 * hook), dst)
    paint(rgb, c["pearl"], head * power * 1.25, dst)
    paint(rgb, trim_col, tail * power * (0.95 + 0.35 * bass), dst)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, nose=1.35, kick=9.0, snap=9.0, bass=0.0,
            hook=0.0, pop=9.0, beat_n=0,
        )
        st["arm_h"][:] = 0.0

    alive = max(0.20, min(1.0, 0.20 + 2.6 * f.energy))
    k_stretch = float(f.knob["stretch"])
    k_cruise = float(f.knob["cruise"])
    braking = bool(f.pad["brake"].held)

    st["clock"] += beats * way
    st["pop_cd"] = max(0.0, st["pop_cd"] - f.dt)
    if f.pad["sunroof"].pressed and st["pop_cd"] <= 0.0:
        st["pop"] = 0.0
        st["pop_cd"] = 0.45

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] *= -1.0
    else:
        st["snap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.10 if ear.rumble > st["bass"] else 0.38)))
    if h.note:
        st["hook"] = 1.0
        st["hook_pos"] = float(h.pitch)
    else:
        st["hook"] = max(st["hook"] * np.exp(-beats / 0.55), 0.42 * h.level if h.on else 0.0)

    raging = s.storm > 0.45 or (s.drops > 0 and s.drive > 0.62)
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    pre_drop = s.togo < 8.5 and s.since > 4.0

    if s.drop:
        st["pop"] = 0.0
        st["arm_h"][:] = 1.0
    st["pop"] += beats * 1.1

    # --- Absurdly overlong limo (~2.75 edges out of 4.0, always bending around 2 corners!) ---
    length = float(np.clip(2.75 * k_stretch, 1.1, 3.35))
    if braking or pre_drop:
        # Brake smoothly right across the front face
        diff = ((1.65 - st["nose"] + 2.0) % 4.0) - 2.0
        st["nose"] = (st["nose"] + diff * (1.0 - np.exp(-beats / 1.4))) % 4.0
    elif raging and act == 1:
        target_nose = 1.75 + 0.55 * np.sin(st["clock"] * np.pi / 8.0)
        diff = ((target_nose - st["nose"] + 2.0) % 4.0) - 2.0
        st["nose"] = (st["nose"] + diff * (1.0 - np.exp(-beats / 0.6))) % 4.0
    else:
        spd = 0.17 if not raging else (0.38 if act == 3 else 0.24)
        st["nose"] = (st["nose"] + beats * way * spd * k_cruise) % 4.0

    nose = st["nose"]
    go = max(s.drive, s.storm)
    k_pump = np.exp(-st["kick"] / 0.50)

    # --- 1. The Stretch Limousine on the Bottom Square ---
    pre_dim = 0.52 + 0.48 * max(0.0, (s.togo - 1.0) / 7.5) if pre_drop else 1.0
    limo_pwr = alive * pre_dim * (0.82 + 0.30 * go)
    if second and raging:
        # Second drop: pink limo + golden VIP limo chasing tail-to-nose!
        draw_limo(rgb, st["floor"], st["u_floor"], nose, min(1.85, length * 0.68), c, limo_pwr, st["bass"], st["hook"], gold_body=False)
        draw_limo(rgb, st["floor"], st["u_floor"], (nose + 2.0) % 4.0, min(1.85, length * 0.68), c, limo_pwr * 1.02, st["bass"], st["hook"], gold_body=True)
    else:
        draw_limo(rgb, st["floor"], st["u_floor"], nose, length, c, limo_pwr, st["bass"], st["hook"], gold_body=False)

    # Scene 2 (Double-decker): mirrored pink & champagne party-bus strip opposite on the ceiling
    if raging and act == 2:
        draw_limo(rgb, st["ceil"], st["u_ceil"], (4.0 - nose) % 4.0, min(2.3, length * 0.80), c, alive * 0.88, st["bass"], st["hook"], gold_body=second)

    # --- 2. Pre-Drop City Streetlamps gliding down front posts (keeps front alive & stylish before drop!) ---
    if not raging and st["pop"] >= 3.0:
        fp = st["fposts"]
        # Passing city streetlamp reflections sliding down the front posts as the limo drives
        lamp_y = ((st["y"][fp] * 1.15 + st["clock"] * 0.42 * k_cruise) % 1.0) - 0.5
        lamp = np.clip((0.11 - np.abs(lamp_y)) * 18.0, 0.0, 1.0)
        # Stronger when beat/drive is playing in intro/build, dims down in last 8 beats before drop
        lamp_pwr = (0.28 + 0.52 * s.drive) * pre_dim * alive
        paint(rgb, c["champagne"], lamp * lamp_pwr * 0.72, fp)
        paint(rgb, c["magenta"], np.clip((0.20 - np.abs(lamp_y)) * 10.0, 0.0, 1.0) * lamp_pwr * 0.45, fp)

    # --- 3. Popped Sunroofs: Arms & Gold Bracelets Shooting up the Posts! ---
    corners_u = np.array([0.0, 1.0, 2.0, 3.0], np.float32)
    under_limo = ((nose - corners_u) % 4.0) <= length
    if second and raging:
        under_limo = np.ones(4, dtype=bool)

    if raging or st["pop"] < 3.0:
        base_arm = np.where(under_limo, 0.80, 0.36).astype(np.float32)
        base_arm[0] = max(base_arm[0], 0.74)
        base_arm[1] = max(base_arm[1], 0.74)
        if act == 1:
            base_arm = np.array([0.94, 0.94, 0.48, 0.48], np.float32)
        kick_boost = 0.28 * k_pump * np.array([1.0, 1.0, 0.88, 0.88], np.float32)
        pop_boost = 0.45 * np.exp(-st["pop"] / 1.2)
        want_arm = np.clip(base_arm + kick_boost + pop_boost, 0.0, 1.0)
    else:
        # Closed sunroofs before drop: subtle neon bounce at the base of front posts
        want_arm = np.where(under_limo & np.array([True, True, False, False]), 0.14 * pre_dim * (0.4 + 0.6 * st["bass"]), 0.0).astype(np.float32)

    arm_rate = 0.14 if (raging or st["pop"] < 2.0) else 0.50
    st["arm_h"] += (want_arm - st["arm_h"]) * (1.0 - np.exp(-beats / arm_rate))

    posts = st["posts"]
    p_h = st["h_post"]
    lim = st["arm_h"][st["post_corner"]]
    p_wt = np.where(st["p_front"], 1.0, 0.72).astype(np.float32)

    in_arm = np.clip((lim - p_h) * 22.0, 0.0, 1.0) * (lim > 0.05)
    dist_tip = lim - p_h
    jingle = 0.032 * np.sin(st["clock"] * np.pi * 2.0 + st["post_corner"] * 1.5)
    b1 = np.clip((0.042 - np.abs(dist_tip - (0.05 + jingle))) * 34.0, 0.0, 1.0)
    b2 = np.clip((0.040 - np.abs(dist_tip - (0.16 - jingle))) * 34.0, 0.0, 1.0)
    b3 = np.clip((0.038 - np.abs(dist_tip - (0.27 + jingle))) * 34.0, 0.0, 1.0)
    b4 = np.clip((0.036 - np.abs(dist_tip - (0.38 - jingle))) * 34.0, 0.0, 1.0)
    bracelets = np.maximum(np.maximum(b1, b2), np.maximum(b3, b4)) * (lim > 0.30)

    arm_shaft = in_arm * (1.0 - 0.88 * bracelets) * np.clip((dist_tip - 0.02) * 14.0, 0.0, 1.0)
    sleeve = 0.55 + 0.45 * np.clip((0.35 - np.abs((p_h * 5.0 - st["clock"] * 0.8) % 1.0 - 0.5)) * 10.0, 0.0, 1.0)

    if second and raging:
        # Second drop flips colours: champagne-gold party arms with hot-pink & pearl bracelets!
        paint(rgb, c["gold"], arm_shaft * sleeve * p_wt * alive * 0.88, posts)
        paint(rgb, c["flamingo"], bracelets * p_wt * alive * 1.25, posts)
        paint(rgb, c["pearl"], (b1 + b3 * 0.7) * p_wt * alive * 0.85, posts)
    else:
        paint(rgb, c["flamingo"], arm_shaft * sleeve * p_wt * alive * 0.94, posts)
        paint(rgb, c["gold"], bracelets * p_wt * alive * 1.30, posts)
        paint(rgb, c["pearl"], b1 * p_wt * alive * 0.85, posts)

    # --- 4. Ceiling Gold Bracelet Clinks & Snare Paparazzi Flashes (in drops / pop!) ---
    if raging or st["pop"] < 2.2:
        sn = st["snap"]
        if sn < 1.0:
            sn_fade = np.clip(1.0 - sn / 1.0, 0.0, 1.0)
            sx = st["snap_dir"] * (-1.05 + 2.10 * min(1.0, sn * 1.55))
            fc = st["fceil"]
            streak = np.clip((0.38 - np.abs(st["x"][fc] - sx)) * 11.0, 0.0, 1.0)
            paint(rgb, c["gold"], streak * sn_fade * 1.20 * alive, fc)
            paint(rgb, c["pearl"], np.clip((0.15 - np.abs(st["x"][fc] - sx)) * 18.0, 0.0, 1.0) * sn_fade * 1.10 * alive, fc)

        if st["pop"] < 2.2:
            pfade = np.clip(1.0 - st["pop"] / 2.2, 0.0, 1.0)
            cl = st["ceil"]
            w_dist = np.abs(st["u_ceil"] - ((0.5 + st["pop"] * 0.85) % 4.0))
            w_dist = np.minimum(w_dist, 4.0 - w_dist)
            w_dist2 = np.abs(st["u_ceil"] - ((0.5 - st["pop"] * 0.85) % 4.0))
            w_dist2 = np.minimum(w_dist2, 4.0 - w_dist2)
            pop_m = np.maximum(np.clip((0.35 - w_dist) * 10.0, 0.0, 1.0), np.clip((0.35 - w_dist2) * 10.0, 0.0, 1.0))
            paint(rgb, c["champagne"], pop_m * pfade * 1.25 * alive, cl)
            paint(rgb, c["gold"], pop_m * pfade * 0.65 * alive, cl)

        if act == 1 or second:
            fc = st["fceil"]
            beads = np.clip((0.18 - np.abs(((st["x"][fc] * 2.2 - st["clock"] * 0.55) % 1.0) - 0.5)) * 16.0, 0.0, 1.0)
            paint(rgb, c["flamingo"] if second else c["gold"], beads * (0.55 + 0.55 * k_pump) * alive, fc)
            if second and ear.air > 0.2:
                # Golden champagne confetti glints along ceiling rails
                conf = ((st["grain"][st["ceil"]] + 0.37 * int(st["clock"] * 4)) % 1.0) < (0.045 * ear.air)
                idx = st["ceil"][np.flatnonzero(conf)]
                if idx.size:
                    rgb[idx] = np.maximum(rgb[idx], c["champagne"] * (0.85 * alive))

    if braking:
        paint(rgb, c["magenta"], np.full(len(st["fcorners"]), 0.85 * alive, np.float32), st["fcorners"])

    rgb *= s.light

    # --- 5. Hero (Ladies Night synth/vocal hook): bright champagne-pearl VIP accent on front ---
    if st["hook"] > 0.06:
        hk = st["hook"] * alive * s.hero_light
        if raging:
            fc = st["fceil"]
            hx = (st["hook_pos"] * 1.6 - 0.8) * (1.0 if (st["beat_n"] % 2 == 0) else -1.0)
            bar = np.clip((0.26 - np.abs(st["x"][fc] - hx)) * 14.0, 0.0, 1.0)
            paint(rgb, c["pearl"], bar * hk * 1.25, fc)
            paint(rgb, c["champagne"], np.clip((0.40 - np.abs(st["x"][fc] - hx)) * 8.0, 0.0, 1.0) * hk * 0.65, fc)
        else:
            fl = st["floor"]
            front_fl = st["z"][fl] > 0.72
            hx = st["hook_pos"] * 1.6 - 0.8
            bar = np.clip((0.26 - np.abs(st["x"][fl] - hx)) * 14.0, 0.0, 1.0) * front_fl
            paint(rgb, c["pearl"], bar * hk * 1.15, fl)

    f.light("sunroof", c["gold"], 1.0 if st["pop"] < 1.2 else 0.3 + 0.5 * s.storm)
    f.light("brake", c["flamingo"], 1.0 if braking else 0.25 + 0.45 * (not raging))
