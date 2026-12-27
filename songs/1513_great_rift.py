"""The Great Rift. The front floor begins as a stark terracotta slab of red earth split down the middle by a
dark tectonic seam that widens phrase by phrase while the two halves shoulder up into terraced ochre cliffs
on the front posts, under a dark sky.

At each drop a string of luminous turquoise soda lakes pours into the dark crack across the floor and a
sparkling pink cloud of individual flamingo dots lifts off up the front posts and streams end-to-end across
the crowd's roof, flaring brighter on every lead note. Across 8-bar acts the rift shifts from flood and
liftoff to tilted canyon strata, counter-migrating flamingo streams, and a cross-split volcanic mesa."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Africa", "artist": "Maduk, Nymfo", "bpm": 174.0, "seconds": 271}
SWATCHES = {
    "earth": "#c82e0c",
    "cliff": "#ff6a1a",
    "lake": "#00f0d8",
    "deep": "#005a78",
    "flamingo": "#ff2e92",
    "plume": "#ffd0ea",
}
KNOBS = {
    "rift": Knob(1.0, 0.3, 1.5),
    "flock": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "quake": Pad("fire", "cliff"),
    "flamingos": Pad("hold", "flamingo"),
}
TAU = 2 * np.pi
N_BIRDS = 16


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += tone * much[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    # Focus the rift & cliffs strongly on the crowd's front face (z > 0) so the cube stays stark & sculptural
    front_floor = np.flatnonzero((y < -1.02) & (z > -0.15))
    front_roof = np.flatnonzero((y > 1.02) & (z > 0.20))
    front_posts = np.flatnonzero(cube.posts & (z > 0.20))
    back_posts = np.flatnonzero(cube.posts & (z < -0.20))
    # Flamingo flight paths along real cube edges: lift off front floor -> climb front posts -> stream across front roof!
    flight_routes = [
        (1, 3, 7),  # up front-left post, sweep left->right across front roof
        (5, 7, 3),  # up front-right post, sweep right->left across front roof
        (1, 5, 7),  # skim front floor lake left->right, climb front-right post
        (5, 1, 3),  # skim front floor lake right->left, climb front-left post
        (3, 7, 6),  # high sweep across front roof -> back-right
        (7, 3, 2),  # high sweep across front roof -> back-left
    ]
    route_cache = {}
    for seq in flight_routes:
        for a, b in zip(seq[:-1], seq[1:]):
            if (a, b) not in route_cache:
                route_cache[(a, b)] = cube.route(a, b)
    bird_route = (np.arange(N_BIRDS) % len(flight_routes)).astype(int)
    bird_u = (rng.random(N_BIRDS) * 2.0).astype(np.float32)
    bird_spd = (0.42 + 0.36 * rng.random(N_BIRDS)).astype(np.float32)
    bird_size = (0.78 + 0.40 * rng.random(N_BIRDS)).astype(np.float32)
    return {
        "hero": Hero("lead", 380, 920),
        "score": Score(fade=False),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "fpost_y": ((y[front_posts] + 1.3) / 2.6).astype(np.float32),
        "bpost_y": ((y[back_posts] + 1.3) / 2.6).astype(np.float32),
        "floor_front_w": np.where(z[front_floor] > 0.65, 1.0, 0.45).astype(np.float32),
        "flight_routes": flight_routes,
        "route_cache": route_cache,
        "bird_route": bird_route,
        "bird_u": bird_u,
        "bird_spd": bird_spd,
        "bird_size": bird_size,
        "clock": 0.0,
        "rms": 0.0,
        "rms_peak": 0.22,
        "bass": 0.0,
        "calm_beats": 0.0,
        "since_drop": 999.0,
        "my_drops": 0,
        "began": 0,
        "raging": 0.0,
        "rift_open": 0.14,
        "quake_age": 9.0,
        "snare": 0.0,
        "note_flash": 0.0,
        "splash": 9.0,
        "flood_age": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(clock=0.0, rms=0.0, rms_peak=0.22, bass=0.0, calm_beats=0.0, since_drop=999.0,
                  my_drops=0, began=0, raging=0.0, rift_open=0.14, quake_age=9.0,
                  snare=0.0, note_flash=0.0, splash=9.0, flood_age=9.0)

    alive = min(1.0, 0.22 + 2.8 * f.energy)
    st["clock"] += beats * way
    st["since_drop"] = min(999.0, st["since_drop"] + beats)
    st["quake_age"] += beats
    st["splash"] += beats
    st["flood_age"] += beats
    st["snare"] *= np.exp(-beats / 0.45)
    st["note_flash"] *= np.exp(-beats / 0.50)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # True un-normalized waveform RMS so quiet intro (0.30) and build (0.65) stay stark
    # while real full-power DnB drops (1.43+) unmistakably flood the rift!
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        raw_rms = float(np.sqrt(np.mean(mono * mono)))
    else:
        raw_rms = float(f.audio.level) * 0.28
    st["rms"] += (raw_rms - st["rms"]) * (1.0 - np.exp(-dt / (0.12 if raw_rms > st["rms"] else 0.45)))
    st["rms_peak"] = max(st["rms_peak"] * np.exp(-dt / 180.0), st["rms"], 0.22)

    quiet_now = f.is_quiet(ahead_s=0.0, window_s=2.0, threshold=0.38)
    heavy_now = (not quiet_now) and (st["rms"] > max(0.18, 0.66 * st["rms_peak"])) and (ear.rumble > 0.30 or st["rms"] > 0.24)
    if not heavy_now:
        st["calm_beats"] += beats
    else:
        st["calm_beats"] = max(0.0, st["calm_beats"] - beats * 0.4)

    # Waveform lookahead: tighten and darken slightly in the final 6-8 beats before a drop!
    d_in = f.drop_in(3.0)
    tense = 0.0
    if d_in is not None and d_in < 2.6 and st["since_drop"] > 20.0:
        tense = float(np.clip(1.0 - d_in / 2.6, 0.0, 1.0))
    elif s.togo < 8.0 and st["since_drop"] > 20.0:
        tense = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0))

    # Fire drop when heavy drums/sub slam in after a calm/build stretch
    audio_drop = (
        st["calm_beats"] > 10.0
        and st["since_drop"] > 24.0
        and heavy_now
        and (ear.drop or ear.kick or ear.beat)
    )
    my_drop = bool(s.drop or audio_drop)
    if my_drop:
        st["my_drops"] += 1
        st["since_drop"] = 0.0
        st["began"] = ear.beats
        st["calm_beats"] = 0.0
        st["flood_age"] = 0.0
        st["quake_age"] = 0.0
        st["splash"] = 0.0
        st["raging"] = 1.0

    is_full = heavy_now or (st["my_drops"] > 0 and st["since_drop"] < 24.0 and st["rms"] > 0.14)
    if tense > 0.40 and st["since_drop"] > 20.0:
        is_full = False
    goal_rag = 1.0 if is_full else 0.0
    st["raging"] += (goal_rag - st["raging"]) * (1.0 - np.exp(-beats / (0.28 if goal_rag > st["raging"] else 1.8)))
    rag = st["raging"]

    if ear.kick and (ear.drive > 0.35 or rag > 0.3):
        st["splash"] = 0.0
    if ear.snap and (ear.drive > 0.35 or rag > 0.3):
        st["snare"] = 1.0
    if h.note:
        st["note_flash"] = 1.0

    if f.pad["quake"].pressed:
        st["quake_age"] = 0.0
        st["splash"] = 0.0

    rift_k = f.knob["rift"]
    flock_k = f.knob["flock"]
    extra_birds = f.pad["flamingos"].held

    # Seam opens a hand's width each 16-beat phrase in the build, then widens into lakes at the drop
    phrase_step = min(4, int(st["clock"] // 16))
    build_seam = (0.12 + 0.16 * phrase_step + 0.10 * tense) * rift_k
    drop_seam = (0.82 + 0.16 * st["bass"] + 0.10 * ear.thump) * rift_k
    target_seam = build_seam * (1.0 - rag) + drop_seam * rag
    st["rift_open"] += (target_seam - st["rift_open"]) * (1.0 - np.exp(-beats / 1.4))
    seam = st["rift_open"]

    xyz, x, y, z = st["xyz"], st["x"], st["y"], st["z"]
    scene = max(0, (ear.beats - st["began"]) // 32)
    act = (scene + max(0, st["my_drops"] - 1)) % 4
    second = st["my_drops"] >= 2
    hold_dim = 1.0 - 0.55 * tense

    # =========================================================================
    # 1. THE RED EARTH FLOOR & DARK RIFT SEAM (front floor slab!)
    # =========================================================================
    ff = st["front_floor"]
    fx, fz = x[ff], z[ff]
    crack_d = np.minimum(np.abs(fx), np.abs(fz)) if (rag > 0.5 and (act == 3 or second)) else np.abs(fx)
    earth_w = alive * hold_dim * (0.58 + 0.30 * rag)
    # Crisp red earth outside the dark seam; total darkness inside the crack before the drop!
    is_earth = np.clip((crack_d - seam) * 18.0, 0.0, 1.0)
    earth_pulse = 0.62 + 0.38 * ear.thump * (0.3 + 0.7 * rag)
    paint(rgb, c["earth"], is_earth * earth_pulse * earth_w * st["floor_front_w"], ff)
    # Crisp bright ochre fault lip right at the torn edge of the rift
    lip = np.clip((0.08 - np.abs(crack_d - seam)) * 22.0, 0.0, 1.0)
    paint(rgb, c["cliff"], lip * (0.65 + 0.40 * ear.thump) * earth_w * st["floor_front_w"], ff)

    # =========================================================================
    # 2. THE TWO HALVES SHOULDER UP INTO TERRACED OCHRE CLIFFS (front posts!)
    # =========================================================================
    # Before drop: grows modestly up front posts as seam opens. After drop: towering terraced strata!
    cliff_h = (0.18 + 0.34 * min(1.0, seam / 0.75) + 0.34 * rag) * (0.88 + 0.12 * ear.thump)
    py = st["fpost_y"]
    in_cliff = np.clip((cliff_h - py) * 14.0, 0.0, 1.0)
    # Crisp geological strata bands with real dark crevices between layers (keeps LED coverage lean!)
    band_wave = np.sin(py * 22.0 - st["bass"] * 2.2)
    strata = np.clip((band_wave - 0.15) * 4.5, 0.0, 1.0)
    cliff_w = alive * hold_dim * (0.45 + 0.55 * rag)
    paint(rgb, c["cliff"], in_cliff * strata * 0.92 * cliff_w, st["front_posts"])
    paint(rgb, c["earth"], in_cliff * (1.0 - strata) * (band_wave > -0.35) * 0.42 * cliff_w, st["front_posts"])

    # Sharp ochre crest line on top of each cliff
    crest = np.clip((0.065 - np.abs(py - cliff_h)) * 22.0, 0.0, 1.0)
    paint(rgb, c["cliff"], crest * (0.75 + 0.40 * ear.thump) * alive * hold_dim, st["front_posts"])

    # Quake / kick fault tremor shooting up the front cliff posts
    if st["quake_age"] < 1.3:
        q_pos = st["quake_age"] * 1.15
        q_band = np.clip((0.14 - np.abs(py - q_pos)) * 16.0, 0.0, 1.0) * (1.0 - st["quake_age"] / 1.3)
        paint(rgb, c["cliff"], q_band * 1.10 * alive, st["front_posts"])

    # =========================================================================
    # 3. THE DROP: STRING OF TURQUOISE SODA LAKES ALONG THE CRACK!
    # =========================================================================
    if rag > 0.03:
        go = rag * alive * hold_dim
        in_crack = np.clip((seam - 0.05 - crack_d) * 18.0, 0.0, 1.0)
        # String of distinct turquoise lakes separated by dark land bridges along the crack!
        beads = np.clip(np.cos(fx * 4.2 - st["clock"] * np.pi * 0.30) - 0.10, 0.0, 1.0) * 1.15
        splash_boost = 0.0
        if st["splash"] < 1.0:
            sr = 0.12 + 1.45 * st["splash"]
            splash_boost = np.clip((0.18 - np.abs(np.abs(fx) - sr)) * 16.0, 0.0, 1.0) * (1.0 - st["splash"])
        lake_lvl = in_crack * (0.28 + 0.85 * beads) * (0.78 + 0.42 * st["bass"]) + splash_boost * 0.90
        paint(rgb, c["deep"], in_crack * (beads > 0.05) * 0.45 * go * st["floor_front_w"], ff)
        paint(rgb, c["lake"], lake_lvl * 1.08 * go * st["floor_front_w"], ff)

        # Drop flood burst pouring outward across the front face on drop impact!
        if st["flood_age"] < 2.2:
            fa = st["flood_age"]
            front_r = 0.22 + 1.35 * fa
            f_wave = np.clip((0.24 - np.abs(np.abs(x) - front_r)) * 14.0, 0.0, 1.0) * (1.0 - fa / 2.2) * (z > 0.2)
            paint(rgb, c["lake"], f_wave * 1.10 * alive)

        # 4 Distinct 8-Bar Acts during full-power drops (sparse, crisp, sculptural!)
        if act == 1:
            # Tilted canyon escarpment slab cutting front face + turquoise waterfall down front posts
            ang = st["clock"] * np.pi / 12.0
            step_slab = inside(slab(turned(xyz, ang, 0.48, 0.22), 0.10)) * (z > -0.1)
            paint(rgb, c["cliff"], step_slab * 0.72 * go)
            fall = (py + st["clock"] * 0.70) % 0.50
            stream = np.clip((0.08 - fall) * 20.0, 0.0, 1.0)
            paint(rgb, c["lake"], stream * 0.95 * go, st["front_posts"])
        elif act == 2:
            # Alternating left/right turquoise gorge bars on front roof & back posts
            side_sign = 1.0 if (ear.beats // 4 % 2 == 0) else -1.0
            gorge = (x[st["front_roof"]] * side_sign > 0.35).astype(np.float32)
            paint(rgb, c["lake"], gorge * (0.60 + 0.45 * ear.thump) * go, st["front_roof"])
            bp_bar = np.clip((0.18 - np.abs(st["bpost_y"] - 0.5)) * 14.0, 0.0, 1.0)
            paint(rgb, c["earth"], bp_bar * 0.55 * go, st["back_posts"])
        elif act == 3:
            # Cross-split volcanic mesa: crisp turquoise horizon band sweeping vertically on front posts
            hy = 0.20 * np.sin(st["clock"] * np.pi / 4.0)
            band = np.clip((0.14 - np.abs(y[st["front_posts"]] - hy)) * 16.0, 0.0, 1.0)
            paint(rgb, c["lake"], band * 0.95 * go, st["front_posts"])
            bp_crest = np.clip((0.12 - np.abs(st["bpost_y"] - cliff_h * 0.8)) * 18.0, 0.0, 1.0)
            paint(rgb, c["cliff"], bp_crest * 0.65 * go, st["back_posts"])

        # Snare startles a sharp pink wingbeat flash along one segment of the front roof
        if st["snare"] > 0.10:
            rx = x[st["front_roof"]]
            sweep_x = np.sin(st["clock"] * np.pi * 0.5) * 0.85
            wing = np.clip((0.52 - np.abs(rx - sweep_x)) * 12.0, 0.0, 1.0)
            paint(rgb, c["flamingo"], wing * st["snare"] * 0.95 * go, st["front_roof"])

    rgb *= s.light

    # =========================================================================
    # 4. HERO LAYER: SPARKLING PINK CLOUD OF FLAMINGO DOTS LIFTING OFF!
    # =========================================================================
    # Before drop: only 2-4 scout dots darting when hero notes sound!
    # After drop: full flock of 16 crisp pink dots lifting off from end to end!
    if rag > 0.35 or extra_birds:
        bird_count = N_BIRDS
    elif h.on or st["note_flash"] > 0.15:
        bird_count = 3
    else:
        bird_count = 0

    speed_mul = (0.48 + 0.92 * rag + 0.45 * st["snare"]) * (1.45 if extra_birds else 1.0)
    st["bird_u"] = (st["bird_u"] + beats * st["bird_spd"] * speed_mul * way) % 2.0

    if bird_count > 0:
        bird_w = s.hero_light * alive * flock_k * (0.65 + 0.48 * rag + 0.35 * st["note_flash"])
        if extra_birds:
            bird_w = max(bird_w, 1.12 * alive * flock_k)

        edge_birds = {}
        routes = st["flight_routes"]
        for bi in range(bird_count):
            u_val = float(st["bird_u"][bi])
            leg = int(u_val)
            along = u_val - leg
            seq = routes[st["bird_route"][bi]]
            key = (seq[leg], seq[leg + 1])
            edge_birds.setdefault(key, []).append((along, float(st["bird_size"][bi])))

        base_rad = (0.028 + 0.012 * rag + 0.012 * st["note_flash"]) * (0.80 + 0.25 * flock_k)
        for key, items in edge_birds.items():
            spot, prog = st["route_cache"][key]
            best_dot = np.zeros(spot.size, np.float32)
            best_core = np.zeros(spot.size, np.float32)
            for along, smul in items:
                gap = prog - along
                r = base_rad * smul
                d_head = np.clip((r - np.abs(gap)) / (r * 0.42), 0.0, 1.0)
                d_tail = np.clip(1.0 + gap / (r * 1.4), 0.0, 1.0) * (gap < -r * 0.4) * 0.35
                dot = np.maximum(d_head, d_tail)
                core = np.clip((r * 0.46 - np.abs(gap)) / (r * 0.25), 0.0, 1.0)
                np.maximum(best_dot, dot, out=best_dot)
                np.maximum(best_core, core, out=best_core)
            lit_b = np.flatnonzero(best_dot > 0.04)
            if lit_b.size:
                idx = spot[lit_b]
                d_b = best_dot[lit_b][:, None]
                rgb[idx] *= (1.0 - 0.78 * d_b)
                rgb[idx] += c["flamingo"] * (d_b * 1.15 * bird_w)
                if st["note_flash"] > 0.08 or h.on or rag > 0.4:
                    c_b = best_core[lit_b][:, None]
                    rgb[idx] += c["plume"] * (c_b * (0.35 + 0.65 * st["note_flash"]) * bird_w)

    f.light("quake", c["cliff"], 0.25 + 0.75 * max(0.0, 1.0 - st["quake_age"] / 1.5))
    f.light("flamingos", c["flamingo"], 0.30 + 0.70 * (1.0 if extra_birds else rag))
