"""Flying west just fast enough to hold off the morning. A crisp white dart holds dead still on
the front face while dark indigo country streams rapidly underneath along the floor, and a single
hot tangerine sunrise line leans in over the back face. Each phrase the engines sag and the line
gains a hand's width, gold licking the dart's tail, before thrust pushes it back. At the drop the
jet breaks Mach: crisp shock-cones peel back across the cube, the dawn sinks backwards below the
floor through electric violet into dark, and supersonic contrails and banked midnight horizons
tear past. On the second drop twin formation wings slam the dawn beneath the floor twice as fast."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "A Day That Never Comes", "artist": "Calyx & TeeBee", "bpm": 172.0, "seconds": 252}
SWATCHES = {
    "dart": "#eef7ff",
    "tangerine": "#ff5200",
    "gold": "#ffbe24",
    "violet": "#8020ff",
    "indigo": "#1c28a8",
    "afterburn": "#78d8ff",
}
KNOBS = {
    "mach": Knob(1.0, 0.3, 1.8),
    "dawn": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "afterburn": Pad("fire", "dart"),
    "bank": Pad("hold", "violet"),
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

    floor_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))
    front_posts = np.flatnonzero(cube.posts & (z > 0.75))
    front_top = np.flatnonzero(cube.rails & (z > 0.75) & (y > 0.75))
    front_bot = np.flatnonzero(cube.rails & (z > 0.75) & (y < -0.75))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.75) & (np.abs(z) < 0.92))
    all_posts = np.flatnonzero(cube.posts)

    # Coordinate along the leaning sunrise terminator: high in east-back (+x, +y, -z)
    dawn_coord = (0.56 * x + 0.46 * y - 0.68 * z).astype(np.float32)

    # The crisp white dart on the front face
    dart_nose = np.flatnonzero((z > 0.75) & (y > 0.75) & (x > -0.52) & (x < 0.36))
    dart_wings = np.flatnonzero(cube.posts & (z > 0.75) & (y > -0.35) & (y < 0.65))
    dart_tail = np.flatnonzero((z > 0.75) & (y > 0.75) & (x >= 0.16) & (x < 0.76))

    d_dart = np.linalg.norm(p - np.array([0.0, 0.35, 1.0], np.float32), axis=1).astype(np.float32)

    return {
        "hero": Hero("stab", 420, 1000),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "floor_rails": floor_rails,
        "top_rails": top_rails,
        "front_posts": front_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "side_rails": side_rails,
        "all_posts": all_posts,
        "dawn_coord": dawn_coord,
        "dart_nose": dart_nose,
        "dart_wings": dart_wings,
        "dart_tail": dart_tail,
        "d_dart": d_dart,
        # Dynamic state
        "clock": 0.0,
        "ground": 0.0,
        "dawn_pos": 0.42,
        "sink_age": 99.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "bank_angle": 0.0,
        "shocks": [],
        "contrail": 0.0,
        "manual_burn": 99.0,
        "beat_n": 0,
        "flare": 0.0,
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
            clock=0.0, ground=0.0, dawn_pos=0.42, sink_age=99.0,
            kick_age=9.0, snap_age=9.0, bass=0.0, bank_angle=0.0,
            contrail=0.0, manual_burn=99.0, beat_n=0, flare=0.0,
        )
        st["shocks"].clear()

    mach = float(f.knob["mach"])
    dawn_k = float(f.knob["dawn"])
    alive = 0.24 + 0.76 * min(1.0, 3.0 * f.energy)

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if ear.kick else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.13)))
    if ear.beat:
        st["beat_n"] += 1
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.50)

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    if s.drop:
        st["sink_age"] = 0.0
        st["shocks"] = [[0.0, 1.15, 0]]
        st["flare"] = 1.0
    st["sink_age"] += beats

    if f.pad["afterburn"].pressed and st["manual_burn"] > 1.2:
        st["manual_burn"] = 0.0
        st["shocks"] = st["shocks"][-1:] + [[0.0, 1.05, 0]]
    st["manual_burn"] += beats

    togo = s.togo
    building = (togo < 8.5 and s.since > 16.0)
    if building:
        build_hold = float(np.clip((togo - 0.5) / 7.5, 0.20, 1.0))
        tense = 1.0 - build_hold
    else:
        build_hold = 1.0
        tense = 0.0

    speed = (0.58 + 0.65 * drive + (1.45 if raging else 0.0)) * mach * way
    st["ground"] += beats * speed
    st["contrail"] += beats * (1.2 + 1.5 * drive) * mach * way

    want_bank = 0.68 if f.pad["bank"].held else (0.52 * np.sin(st["clock"] * 0.24) if (raging and act == 1) else 0.0)
    st["bank_angle"] += (want_bank - st["bank_angle"]) * (1.0 - np.exp(-beats / 0.65))

    # --- 1. DARK INDIGO COUNTRY STREAMING UNDERNEATH (crisp bands with real dark gaps) -------
    fl = st["floor_rails"]
    stream = st["x"][fl] * 2.8 - st["z"][fl] * 1.9 - st["ground"] * 1.45
    # Hard-sided ridge bands so ~40% of floor rails are lit and ~60% stay dark
    ridges = np.clip(np.sin(stream * 2.2) * 2.4 - 0.85, 0.0, 1.0)
    towns = (st["at"].grain[fl] > 0.91).astype(np.float32) * np.clip(np.sin(stream * 5.0 + st["at"].grain[fl] * 30.0) * 2.0 - 0.5, 0.0, 1.0)
    fl_front = np.where(st["z"][fl] > 0.4, 1.0, 0.48)
    ground_pow = (0.55 + 0.40 * drive + (0.35 if raging else 0.0)) * alive * (0.40 + 0.60 * build_hold)
    paint_add(rgb, c["indigo"], ridges * fl_front * ground_pow, fl)
    if raging:
        v_wave = np.clip(np.sin(stream * 1.8 + st["bass"] * 2.2) * 2.4 - 1.15, 0.0, 1.0)
        paint_add(rgb, c["violet"], v_wave * fl_front * (0.60 + 0.40 * st["bass"]) * alive, fl)
    else:
        paint_add(rgb, c["gold"], towns * 0.55 * alive * build_hold, fl)

    # --- 2. ONE HOT TANGERINE LINE: THE EDGE OF THE SUNRISE ----------------------------------
    phrase_wave = 0.5 - 0.5 * np.cos(st["clock"] * np.pi / 16.0)
    sag = 0.55 * phrase_wave + 0.42 * tense
    if not raging:
        # Engines sag and the sunrise gains a hand's width; next phrase thrust pushes it back!
        target_pos = 0.72 - sag * 0.68 + 0.14 * ear.thump * drive
        st["dawn_pos"] += (target_pos - st["dawn_pos"]) * (1.0 - np.exp(-beats / 0.42))
        d_line = st["dawn_coord"] - st["dawn_pos"]
        # Crisp razor-sharp tangerine line (no broad wash lighting the entire back cube!)
        rim = np.clip(1.0 - np.abs(d_line) / (0.16 * dawn_k), 0.0, 1.0)
        # Thin hot rim just behind the terminator, then black beyond
        behind_band = np.clip(1.0 - np.abs(d_line - 0.14 * dawn_k) / (0.12 * dawn_k), 0.0, 1.0)
        dawn_bright = (0.80 + 0.20 * drive) * alive * (0.55 + 0.45 * build_hold)
        paint_mix(rgb, c["tangerine"], np.clip((rim * 0.95 + behind_band * 0.48) * dawn_bright, 0, 1))
        gold_edge = np.clip(1.0 - np.abs(d_line + 0.05) / (0.06 * dawn_k), 0.0, 1.0)
        paint_mix(rgb, c["gold"], np.clip(gold_edge * (0.55 + 0.45 * sag) * dawn_bright, 0, 0.85))
        # When engines sag deep, gold visibly licks the dart's tail on the front top rail!
        if sag > 0.32:
            tail_lick = np.clip((sag - 0.32) / 0.58, 0.0, 1.0) * (0.65 + 0.35 * np.sin(st["clock"] * 5.0))
            tx = st["x"][st["dart_tail"]]
            t_mask = np.clip(1.0 - np.abs(tx - 0.44) / 0.24, 0.0, 1.0)
            paint_mix(rgb, c["gold"], t_mask * tail_lick * 0.88 * alive, st["dart_tail"])
    else:
        # IN THE DROP: the sunrise sinks backwards BELOW THE FLOOR, shifting tangerine -> violet -> dark!
        sink_dur = 3.8 if second else 7.0
        if st["sink_age"] < sink_dur:
            sink_y = 0.65 - (st["sink_age"] / sink_dur) * 2.15
            d_sink = (st["y"] - 0.25 * st["z"]) - sink_y
            band = np.clip(1.0 - np.abs(d_sink) / 0.20, 0.0, 1.0)
            fade = float(np.clip(1.0 - st["sink_age"] / sink_dur, 0.0, 1.0))
            v_mix = 1.0 - fade
            tone = c["tangerine"] * (1.0 - v_mix) + c["violet"] * v_mix
            paint_mix(rgb, tone, band * 0.95 * fade * alive)
        elif act == 3:
            # Tiny suppressed tangerine glow flickering low under the back floor rails
            suppress = (0.35 + 0.65 * (1.0 - ear.thump)) * np.clip(np.sin(st["x"][fl] * 5.0 + st["clock"] * 2.2) * 2.0 - 0.7, 0.0, 1.0)
            paint_mix(rgb, c["tangerine"], suppress * 0.55 * alive * (st["z"][fl] < 0.0), fl)

    # --- 3. PRE-DROP THRUST & SNARE PULSES ---------------------------------------------------
    if not raging and drive > 0.35 and not building:
        sr = st["side_rails"]
        z_wave = 1.0 - min(2.3, st["kick_age"] * 3.0)
        thrust = np.clip(1.0 - np.abs(st["z"][sr] - z_wave) / 0.22, 0.0, 1.0) * (st["kick_age"] < 0.85)
        paint_add(rgb, c["afterburn"], thrust * 0.78 * drive * alive, sr)
        if st["snap_age"] < 0.55:
            fp = st["front_posts"]
            wing_tick = np.clip(1.0 - np.abs(st["y"][fp] - 0.22) / 0.26, 0.0, 1.0) * (1.0 - st["snap_age"] / 0.55)
            paint_add(rgb, c["afterburn"], wing_tick * 0.75 * drive * alive, fp)

    # --- 4. SUPERSONIC DROP WORLD (crisp shapes + clear dark between them!) ------------------
    if raging:
        # Launch crisp Mach shock-cones on kicks (max 2 active so cube stays sharp ~35-45% lit)
        if ear.kick:
            st["shocks"] = st["shocks"][-1:] + [[0.0, 0.95 + 0.20 * ear.thump, st["beat_n"] % 2]]

        if act == 0:
            # Breaking Mach: crisp spaced contrail ribs racing along side rails + violet shock ticks on front posts
            sr = st["side_rails"]
            ribs = ((st["z"][sr] * 1.9 + st["contrail"] * 0.90) % 1.0 < 0.26).astype(np.float32)
            paint_add(rgb, c["violet"], ribs * (0.72 + 0.28 * st["bass"]) * alive, sr)
            fp = st["front_posts"]
            fp_bar = np.clip(np.sin(st["y"][fp] * 5.0 - st["contrail"] * 1.5) * 2.2 - 1.0, 0.0, 1.0)
            paint_add(rgb, c["violet"], fp_bar * (0.72 + 0.28 * ear.thump) * alive, fp)
            if st["snap_age"] < 0.75:
                fb = st["front_bot"]
                slash = np.clip(1.0 - np.abs(np.abs(st["x"][fb]) - (1.0 - st["snap_age"] * 1.25)) / 0.20, 0.0, 1.0)
                paint_add(rgb, c["afterburn"], slash * (1.0 - st["snap_age"] / 0.75) * 0.95 * alive, fb)
        elif act == 1:
            # Steep banked turn: razor-sharp banked horizon cutting across front & sides
            q = turned(st["xyz"], 0.16 * np.sin(st["clock"] * 0.32), 0.12, st["bank_angle"])
            horizon = skin(q[:, 1], 0.13 + 0.08 * ear.thump)
            sky_rim = skin(q[:, 1] - 0.45, 0.12)
            front_w = np.where(st["z"] > 0.0, 1.0, 0.52)
            paint_add(rgb, c["violet"], sky_rim * front_w * (0.72 + 0.28 * st["bass"]) * alive)
            paint_mix(rgb, c["afterburn"], horizon * front_w * (0.80 + 0.20 * ear.thump) * alive)
            if second:
                q2 = turned(st["xyz"], -0.16 * np.sin(st["clock"] * 0.32), -0.12, -st["bank_angle"])
                paint_mix(rgb, c["violet"], skin(q2[:, 1], 0.11) * front_w * 0.88 * alive)
        elif act == 2:
            # Contrail slipstream: crisp cyan ribs overhead + twin violet shock-diamonds on front posts
            tr = st["top_rails"]
            t_ribs = ((st["z"][tr] * 1.7 + st["contrail"] * 1.0) % 1.0 < 0.28).astype(np.float32)
            paint_add(rgb, c["afterburn"], t_ribs * (0.60 + 0.40 * ear.thump) * alive, tr)
            fp = st["front_posts"]
            diamond = np.clip(1.0 - np.abs(np.abs(st["y"][fp]) - (0.24 + 0.54 * st["bass"])) / 0.18, 0.0, 1.0)
            paint_mix(rgb, c["violet"], diamond * 0.92 * alive, fp)
            paint_mix(rgb, c["afterburn"], np.clip(diamond * 2.0 - 1.0, 0.0, 1.0) * 0.85 * alive, fp)
        else:
            # Supersonic low-altitude ridge crests racing past all four posts
            ap = st["all_posts"]
            ridge_h = -0.30 + 0.80 * np.sin(st["x"][ap] * 2.2 + st["z"][ap] * 1.7 - st["ground"] * 0.85) ** 2 + 0.32 * st["bass"]
            crest = np.clip(1.0 - np.abs(st["y"][ap] - ridge_h) / 0.14, 0.0, 1.0)
            band_below = np.clip(1.0 - np.abs(st["y"][ap] - (ridge_h - 0.24)) / 0.14, 0.0, 1.0)
            front_w = np.where(st["z"][ap] > 0.0, 1.0, 0.52)
            paint_add(rgb, c["indigo"], band_below * front_w * 0.82 * alive, ap)
            paint_mix(rgb, c["violet"], crest * front_w * (0.85 + 0.15 * ear.thump) * alive, ap)
            if st["snap_age"] < 0.70:
                ft = st["front_top"]
                streak = np.clip(1.0 - np.abs(st["x"][ft] - (1.0 - 2.3 * st["snap_age"])) / 0.26, 0.0, 1.0)
                paint_mix(rgb, c["afterburn"], streak * (1.0 - st["snap_age"] / 0.70) * 0.90 * alive, ft)

    # Sharp Mach shock-cones peeling backward off the dart
    kept_shocks = []
    for sh in st["shocks"]:
        sh[0] += beats * (1.50 + 0.45 * (1 if second else 0)) * mach
        if sh[0] < 3.2:
            kept_shocks.append(sh)
            ring = np.clip(1.0 - np.abs(st["d_dart"] - sh[0]) / 0.15, 0.0, 1.0)
            fade = float(np.clip((3.2 - sh[0]) / 1.3, 0.0, 1.0))
            tone = c["afterburn"] if sh[2] == 0 else c["violet"]
            front_w = np.where(st["z"] > -0.25, 1.0, 0.60)
            paint_mix(rgb, tone, ring * front_w * sh[1] * fade * 0.90 * alive)
    st["shocks"] = kept_shocks

    if f.pad["bank"].held and not (raging and act == 1):
        q = turned(st["xyz"], 0.0, 0.0, st["bank_angle"])
        paint_mix(rgb, c["violet"], skin(q[:, 1], 0.13) * 0.90 * alive)

    rgb *= s.light

    # --- 5. THE HERO: DEAD-STILL CRISP WHITE DART ON THE FRONT FACE --------------------------
    dart_pow = (0.86 + 0.14 * st["flare"]) * alive * s.hero_light
    nx = st["x"][st["dart_nose"]]
    nose_shape = np.clip(1.0 - np.abs(nx + 0.08) / (0.28 + 0.08 * st["flare"]), 0.0, 1.0)
    paint_mix(rgb, c["dart"], np.clip(nose_shape * dart_pow, 0, 1), st["dart_nose"])
    if raging:
        burn = np.clip(1.0 - np.abs(nx - 0.16) / (0.18 + 0.09 * ear.thump), 0.0, 1.0)
        paint_mix(rgb, c["afterburn"], burn * (0.70 + 0.30 * st["flare"]) * alive * s.hero_light, st["dart_nose"])

    wy = st["y"][st["dart_wings"]]
    wx = st["x"][st["dart_wings"]]
    tilt = (h.pitch - 0.5) * 0.24 * np.sign(wx) + st["bank_angle"] * 0.35 * np.sign(wx)
    wing_span = 0.13 + 0.10 * st["flare"] + (0.07 if raging else 0.0)
    wing_mask = np.clip(1.0 - np.abs(wy - (0.22 + tilt)) / wing_span, 0.0, 1.0)
    paint_mix(rgb, c["dart"], wing_mask * (0.85 + 0.15 * st["flare"]) * alive * s.hero_light, st["dart_wings"])
    if second and raging:
        wing2 = np.clip(1.0 - np.abs(wy - (-0.28 - tilt)) / (0.12 + 0.08 * st["flare"]), 0.0, 1.0)
        paint_mix(rgb, c["afterburn"], wing2 * 0.88 * alive * s.hero_light, st["dart_wings"])
