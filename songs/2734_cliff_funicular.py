"""A cliffside funicular running in the rain after the last passengers have gone. Two steel cables
run down the front posts, linked by a ticking haulage pulley round the top station rails while deep
fjord mist rolls along the harbour floor. On the left post one lit sea-green and pearl carriage
climbs steadily, its headlamp flaring on every melody note; on the right post, where its twin
should counterbalance it, only an empty dark bracket and faint cold wake slide down in opposite
motion. In the build the lit cabin halts near the summit. At the drop the brake snaps open: the
carriage plunges throwing aquamarine sparks off the rails while its missing twin ignites as a
blazing teal phantom surging up to meet it mid-cliff, and on the second drop twin crossed incline
lines race across the cube."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Without You", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 332}
SWATCHES = {
    "jade": "#00e69a",
    "teal": "#00c4e0",
    "fjord": "#0e6494",
    "pearl": "#eafff5",
    "spark": "#7cffec",
}
KNOBS = {
    "cable": Knob(1.0, 0.3, 1.8),
    "ghost": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "brake": Pad("fire", "spark"),
    "twin": Pad("hold", "teal"),
}


def paint_add(rgb, tone, weight, where=None):
    """Add weighted RGB only on lit LEDs."""
    lit = np.flatnonzero(weight > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = weight[lit].astype(np.float32)
        for ch in range(3):
            rgb[idx, ch] += tone[ch] * w


def paint_mix(rgb, tone, alpha, where=None):
    """Blend saturated colour cleanly over existing light."""
    lit = np.flatnonzero(alpha > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = np.clip(alpha[lit], 0.0, 1.0).astype(np.float32)[:, None]
        rgb[idx] = rgb[idx] * (1.0 - a) + tone * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    fl_post = np.flatnonzero(cube.posts & (x < -0.75) & (z > 0.75))
    fr_post = np.flatnonzero(cube.posts & (x > 0.75) & (z > 0.75))
    bl_post = np.flatnonzero(cube.posts & (x < -0.75) & (z < -0.75))
    br_post = np.flatnonzero(cube.posts & (x > 0.75) & (z < -0.75))
    front_posts = np.flatnonzero(cube.posts & (z > 0.75))
    back_posts = np.flatnonzero(cube.posts & (z < -0.75))
    all_posts = np.flatnonzero(cube.posts)

    front_top = np.flatnonzero(cube.rails & (z > 0.75) & (y > 0.75))
    front_bot = np.flatnonzero(cube.rails & (z > 0.75) & (y < -0.75))
    floor_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.75) & (np.abs(z) < 0.92))
    corners = np.flatnonzero(cube.corners)
    front_corners = np.flatnonzero(cube.corners & (z > 0.5))

    # Distance from summit-left station (-1, +1, +1) for brake-release burst on drop
    d_summit = np.linalg.norm(p - np.array([-1.0, 1.0, 1.0], np.float32), axis=1).astype(np.float32)

    return {
        "hero": Hero("voice", 550, 1120),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "fl_post": fl_post,
        "fr_post": fr_post,
        "bl_post": bl_post,
        "br_post": br_post,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "all_posts": all_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "floor_rails": floor_rails,
        "top_rails": top_rails,
        "side_rails": side_rails,
        "corners": corners,
        "front_corners": front_corners,
        "d_summit": d_summit,
        # Dynamic state
        "clock": 0.0,
        "cable_phase": 0.0,
        "car_y": -0.65,
        "prev_car_y": -0.65,
        "cross_flash": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "drop_age": 99.0,
        "brake_age": 99.0,
        "beat_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st.update(
            clock=0.0, cable_phase=0.0, car_y=-0.65, prev_car_y=-0.65,
            cross_flash=0.0, kick_age=9.0, snap_age=9.0, bass=0.0,
            flare=0.0, drop_age=99.0, brake_age=99.0, beat_n=0,
        )

    cable_k = float(f.knob["cable"])
    ghost_k = float(f.knob["ghost"])
    alive = 0.30 + 0.70 * min(1.0, 3.0 * f.energy)

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if ear.kick else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if ear.beat:
        st["beat_n"] += 1
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.55)

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    if s.drop:
        st["drop_age"] = 0.0
        st["car_y"] = 0.85
        st["cross_flash"] = 1.0
        st["flare"] = 1.0
    st["drop_age"] += beats

    if f.pad["brake"].pressed and st["brake_age"] > 1.2:
        st["brake_age"] = 0.0
    st["brake_age"] += beats

    togo = s.togo
    building = (togo < 8.5 and s.since > 16.0)
    if building:
        build_hold = float(np.clip((togo - 0.5) / 7.5, 0.18, 1.0))
        tense = 1.0 - build_hold
    else:
        build_hold = 1.0
        tense = 0.0

    # --- CARRIAGE MOTION ---
    st["prev_car_y"] = st["car_y"]
    if building:
        st["car_y"] += (0.78 - st["car_y"]) * (1.0 - np.exp(-beats / 0.75))
        pulley_speed = 0.15 * build_hold
    elif not raging:
        rate = (0.12 + 0.14 * drive) * cable_k
        st["cable_phase"] += beats * rate * way
        st["car_y"] = float(0.80 * np.sin(st["cable_phase"] * np.pi))
        pulley_speed = (0.50 + 0.65 * drive) * cable_k
    else:
        rate = (0.34 if (act == 3 or second) else 0.22) * cable_k
        st["cable_phase"] += beats * rate * way
        if st["drop_age"] < 2.2:
            st["car_y"] = 0.85 - 1.67 * min(1.0, st["drop_age"] / 2.0)
        else:
            st["car_y"] = float(0.84 * np.cos(st["cable_phase"] * np.pi))
        pulley_speed = 1.65 * cable_k

    if (st["prev_car_y"] * st["car_y"] <= 0.0) and (abs(st["car_y"] - st["prev_car_y"]) > 0.005) and (raging or f.pad["twin"].held):
        st["cross_flash"] = 1.0
    st["cross_flash"] *= np.exp(-beats / 0.75)

    car_y = st["car_y"]
    twin_y = -car_y
    dir_sign = 1.0 if (car_y >= st["prev_car_y"]) else -1.0

    # --- 1. CLIFF HARBOUR MIST & WET STEEL TRACKS (gives rich fjord-blue foundation) ---------
    fl = st["floor_rails"]
    mist_wave = np.clip(np.sin(st["x"][fl] * 2.2 + st["z"][fl] * 1.8 - st["clock"] * 0.55) * 1.3 + 0.25, 0.0, 1.0)
    fl_front = np.where(st["z"][fl] > 0.4, 1.0, 0.62)
    mist_lvl = (0.48 + 0.42 * st["bass"] * (0.4 + 0.6 * drive) + (0.32 if raging else 0.0)) * alive * (0.32 + 0.68 * build_hold)
    paint_add(rgb, c["fjord"], mist_wave * fl_front * mist_lvl, fl)
    if raging or drive > 0.45:
        spray = np.clip(np.sin(st["x"][fl] * 3.4 - st["clock"] * 1.5) * 1.6 - 0.35, 0.0, 1.0)
        paint_add(rgb, c["jade"], spray * fl_front * (0.35 + 0.55 * st["bass"]) * (1.0 if raging else 0.55 * build_hold) * alive, fl)

    # Rain-slick fjord steel tracks faintly gleaming down the front posts & rain streaks on rear posts
    for post_idx in (st["fl_post"], st["fr_post"]):
        cable_sheen = (0.26 + 0.16 * np.sin(st["y"][post_idx] * 6.0 + st["clock"] * 1.4)) * alive * (0.35 + 0.65 * build_hold)
        paint_add(rgb, c["fjord"], cable_sheen, post_idx)
    bp = st["back_posts"]
    rain = ((st["y"][bp] * 1.3 + st["clock"] * 0.75 + (st["x"][bp] > 0) * 0.45) % 1.0 < 0.32).astype(np.float32)
    paint_add(rgb, c["fjord"], rain * (0.38 + 0.28 * drive) * alive * build_hold, bp)

    # --- 2. THE SUMMIT HAULAGE PULLEY (all top rails, front rail brightest & sharpest) -------
    tr = st["top_rails"]
    ft = st["front_top"]
    teeth_all = ((st["x"][tr] * 2.2 + st["z"][tr] * 2.2 - st["clock"] * pulley_speed * dir_sign) % 1.0 < (0.48 if raging else 0.36)).astype(np.float32)
    tr_front = np.where(st["z"][tr] > 0.5, 1.0, 0.52)
    pulley_pow = (0.50 + 0.45 * ear.thump * drive + (0.35 if raging else 0.0)) * alive * (0.28 + 0.72 * build_hold)
    paint_add(rgb, c["teal"] if raging else c["fjord"], teeth_all * tr_front * pulley_pow, tr)
    if (ear.thump > 0.30 or raging) and not building:
        hub = np.clip(1.0 - np.abs(st["x"][ft]) / (0.34 if raging else 0.26), 0.0, 1.0)
        paint_mix(rgb, c["spark"], hub * (0.35 + 0.65 * ear.thump) * (0.90 if raging else 0.58 * drive) * alive, ft)

    # --- 3. THE MISSING TWIN'S COUNTERWEIGHT TRACK (front-right post) ------------------------
    fry = st["y"][st["fr_post"]]
    show_twin = raging or f.pad["twin"].held
    if not show_twin:
        # "Without You": two crisp hollow bracket grips with darkness INSIDE + cold wake behind it
        bracket = np.clip(1.0 - np.abs(np.abs(fry - twin_y) - 0.30) / 0.09, 0.0, 1.0)
        wake = np.clip(1.0 - np.abs(fry - (twin_y - dir_sign * 0.34)) / 0.34, 0.0, 1.0) * 0.45
        g_pow = (0.78 + 0.22 * drive) * min(1.4, ghost_k) * alive * (0.45 + 0.55 * build_hold)
        paint_mix(rgb, c["teal"], np.clip(bracket * g_pow, 0, 0.90), st["fr_post"])
        paint_add(rgb, c["fjord"], wake * g_pow, st["fr_post"])
    else:
        # IN THE DROP (or twin pad held): blazing electric-teal phantom carriage + glowing trail!
        twin_body = np.clip(1.0 - np.abs(fry - twin_y) / (0.46 * min(1.3, ghost_k)), 0.0, 1.0)
        twin_core = np.clip(1.0 - np.abs(fry - twin_y) / 0.16, 0.0, 1.0)
        twin_wake = np.clip(1.0 - np.abs(fry - (twin_y + dir_sign * 0.48)) / 0.48, 0.0, 1.0) * 0.68
        paint_mix(rgb, c["teal"], np.clip((twin_body + twin_wake) * (0.90 + 0.10 * ear.thump) * alive, 0, 1), st["fr_post"])
        paint_mix(rgb, c["pearl"], twin_core * (0.76 + 0.24 * st["flare"]) * alive, st["fr_post"])

    # --- 4. PRE-DROP DRIVING RHYTHMS (loud verses 111s-190s stay kinetic & 22-28% lit!) ------
    if not raging and drive > 0.30 and not building:
        sr = st["side_rails"]
        z_pulse = 1.0 - min(2.3, st["kick_age"] * 2.5)
        side_hit = np.clip(1.0 - np.abs(st["z"][sr] - z_pulse) / 0.36, 0.0, 1.0) * (st["kick_age"] < 0.95)
        paint_add(rgb, c["teal"], side_hit * 0.78 * drive * alive, sr)
        if st["snap_age"] < 0.75:
            fb = st["front_bot"]
            sp = np.clip(1.0 - np.abs(st["x"][fb] - (-1.0 + 2.2 * st["snap_age"])) / 0.34, 0.0, 1.0)
            paint_mix(rgb, c["spark"], sp * (1.0 - st["snap_age"] / 0.75) * 0.85 * drive * alive, fb)

    # --- 5. DROP SCENES: FULL 3D MOUNTAIN RAILWAY, SPARKS & CROSSINGS ------------------------
    if raging:
        # Opening brake-release shockwave bursting from the top-left summit station!
        if st["drop_age"] < 4.5:
            reach = 0.25 + st["drop_age"] * 1.05
            burst = np.clip(1.0 - np.abs(st["d_summit"] - reach) / 0.36, 0.0, 1.0)
            fade = float(np.clip((4.5 - st["drop_age"]) / 2.2, 0.0, 1.0))
            paint_mix(rgb, c["jade"], burst * 0.95 * fade * alive)
            paint_mix(rgb, c["spark"], np.clip(burst * 1.8 - 0.8, 0.0, 1.0) * 0.78 * fade * alive)

        # Mid-cliff crossing flare!
        if st["cross_flash"] > 0.06:
            mid_ring = np.clip(1.0 - np.abs(st["y"]) / (0.28 + 0.40 * (1.0 - st["cross_flash"])), 0.0, 1.0)
            front_w = np.where(st["z"] > -0.2, 1.0, 0.60)
            paint_mix(rgb, c["spark"], mid_ring * front_w * st["cross_flash"] * 0.88 * alive)

        # Station corner lanterns pulse strongly on every kick!
        if st["kick_age"] < 0.80:
            k_fade = 1.0 - st["kick_age"] / 0.80
            paint_mix(rgb, c["teal"], np.full(st["front_corners"].size, 0.85 * k_fade * alive, np.float32), st["front_corners"])

        # Snare brake-spark showers across front bottom rail and side rails
        if st["snap_age"] < 0.85:
            fade = 1.0 - st["snap_age"] / 0.85
            spread = st["snap_age"] * 1.4
            fb = st["front_bot"]
            spark_b = np.clip(1.0 - np.abs(np.abs(st["x"][fb]) - (1.0 - spread)) / 0.28, 0.0, 1.0)
            paint_mix(rgb, c["spark"], spark_b * fade * 0.95 * alive, fb)
            sr = st["side_rails"]
            spark_s = np.clip(1.0 - np.abs(st["z"][sr] - (1.0 - spread * 1.3)) / 0.32, 0.0, 1.0)
            paint_add(rgb, c["jade"], spark_s * fade * 0.88 * alive, sr)

        # 8-bar scene shifts with bold 3D depth across the cube!
        if act == 0:
            # Steep diagonal funicular incline beam + rushing side-rail sparks!
            q = turned(st["xyz"], 0.12 * np.sin(st["clock"] * 0.35), 0.0, 0.62 if not second else 0.72)
            incline = inside(slab(q - np.array([0.0, 0.40 * car_y, 0.0], np.float32), 0.20), 0.04)
            front_w = np.where(st["z"] > -0.3, 1.0, 0.58)
            paint_mix(rgb, c["jade"], incline * front_w * (0.68 + 0.32 * ear.thump) * alive)
            sr = st["side_rails"]
            streak = ((st["z"][sr] * 1.6 + st["clock"] * 1.25 * cable_k) % 1.0 < 0.42).astype(np.float32)
            paint_add(rgb, c["teal"], streak * (0.65 + 0.35 * st["bass"]) * alive, sr)
            if second:
                q2 = turned(st["xyz"], -0.12 * np.sin(st["clock"] * 0.35), 0.0, -0.72)
                incline2 = inside(slab(q2 - np.array([0.0, 0.40 * twin_y, 0.0], np.float32), 0.18), 0.04)
                paint_mix(rgb, c["teal"], incline2 * front_w * 0.85 * alive)
        elif act == 1:
            # Twin crossed mountain inclines slicing through all edges in 3D!
            q1 = turned(st["xyz"], 0.22 * np.sin(st["clock"] * 0.3), 0.15, 0.72)
            q2 = turned(st["xyz"], -0.22 * np.sin(st["clock"] * 0.3), -0.15, -0.72)
            t1 = skin(q1[:, 1] - 0.55 * car_y, 0.20)
            t2 = skin(q2[:, 1] - 0.55 * twin_y, 0.18)
            front_w = np.where(st["z"] > -0.2, 1.0, 0.60)
            paint_mix(rgb, c["jade"], t1 * front_w * (0.82 + 0.18 * ear.thump) * alive)
            paint_mix(rgb, c["teal"], t2 * front_w * 0.85 * alive)
            # Crossing intersection glows blazing pearl!
            cross = t1 * t2
            paint_mix(rgb, c["pearl"], cross * 0.95 * alive)
        elif act == 2:
            # Four-track mountain switchyard: all four posts carry glowing counterweighted cabins!
            for post_idx, py_target, tone in ((st["bl_post"], twin_y, c["teal"]), (st["br_post"], car_y, c["jade"])):
                cab = np.clip(1.0 - np.abs(st["y"][post_idx] - py_target) / 0.46, 0.0, 1.0)
                paint_mix(rgb, tone, cab * (0.78 + 0.22 * ear.thump) * alive, post_idx)
            sr = st["side_rails"]
            link = ((st["z"][sr] * 1.5 - st["clock"] * 1.15 * cable_k) % 1.0 < 0.44).astype(np.float32)
            paint_add(rgb, c["spark"], link * (0.60 + 0.40 * ear.thump) * alive, sr)
        else:
            # Runaway brake sparks cascading down all four posts & sweeping across front floor
            ap = st["all_posts"]
            fall = ((st["y"][ap] * 1.35 + st["clock"] * 1.65 * cable_k) % 1.0 < 0.36).astype(np.float32)
            front_w = np.where(st["z"][ap] > 0.0, 1.0, 0.58)
            paint_add(rgb, c["spark"], fall * front_w * (0.72 + 0.28 * ear.thump) * alive, ap)
            fb = st["front_bot"]
            spray_b = ((st["x"][fb] * 1.8 - st["clock"] * 1.4) % 1.0 < 0.45).astype(np.float32)
            paint_mix(rgb, c["jade"], spray_b * (0.65 + 0.35 * st["bass"]) * alive, fb)

    # Emergency brake fire pad
    if st["brake_age"] < 2.4:
        fade = 1.0 - st["brake_age"] / 2.4
        fp = st["front_posts"]
        wave = np.clip(1.0 - np.abs(st["y"][fp] - (1.0 - st["brake_age"] * 1.0)) / 0.32, 0.0, 1.0)
        paint_mix(rgb, c["spark"], wave * fade * 0.95 * alive, fp)

    rgb *= s.light

    # --- 6. THE HERO: THE LIT SEA-GREEN & PEARL CARRIAGE ON THE FRONT-LEFT POST --------------
    fly = st["y"][st["fl_post"]]
    car_size = 0.40 + 0.12 * st["flare"] + (0.08 if raging else 0.0)
    car_body = np.clip(1.0 - np.abs(fly - car_y) / car_size, 0.0, 1.0)
    car_lamp = np.clip(1.0 - np.abs(fly - (car_y + dir_sign * 0.12)) / 0.14, 0.0, 1.0)
    car_pow = (0.88 + 0.12 * st["flare"]) * alive * s.hero_light
    paint_mix(rgb, c["jade"], np.clip(car_body * car_pow, 0, 1), st["fl_post"])
    paint_mix(rgb, c["pearl"], np.clip(car_lamp * (0.78 + 0.22 * st["flare"]) * alive * s.hero_light, 0, 1), st["fl_post"])
    if raging:
        # Motion trail streaming behind the plunging lit carriage!
        trail = np.clip(1.0 - np.abs(fly - (car_y - dir_sign * 0.45)) / 0.42, 0.0, 1.0) * 0.60
        paint_add(rgb, c["jade"], trail * alive * s.hero_light, st["fl_post"])

    # Pitch-mapped warm pearl melody glint sweeping across the front top cable
    if h.shine > 0.06:
        note_x = -0.82 + 1.64 * float(h.pitch)
        glint = np.clip(1.0 - np.abs(st["x"][ft] - note_x) / 0.26, 0.0, 1.0)
        paint_mix(rgb, c["pearl"], glint * h.shine * 0.92 * alive * s.hero_light, ft)
