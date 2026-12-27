"""The hills on the old map turn over: sepia contour ridges lie along the floor and lower front rails
while one small crimson dot walks the summits. Rolling bass lifts the ridges like breathing ribs and
hot amber ink cracks split the valleys as the beat builds. At the drop the whole range stands up:
massive moss and amber shoulders heave through the wireframe, a segmented spine unbends up the front
to the roof, and the crimson dot rides the crest. On the second drop the whole range overturns along a
tilted molten ridge."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Awakened", "artist": "Dub Motion", "bpm": 175.1, "seconds": 274}
SWATCHES = {
    "sepia": "#8c4610",
    "parchment": "#dfa24e",
    "moss": "#22b832",
    "amber": "#ff6a00",
    "bone": "#ffe4a8",
    "crimson": "#ff0c22",
}
KNOBS = {
    "heave": Knob(1.0, 0.3, 1.8),
    "cracks": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "quake": Pad("fire", "amber"),
    "awaken": Pad("hold", "moss"),
}


def add(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if not lit.size:
        return
    m = mask[lit].astype(np.float32)[:, None]
    if idx is None:
        rgb[lit] += col * m
    else:
        rgb[idx[lit]] += col * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    depth = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.64, 0.42)).astype(np.float32)
    posts = np.flatnonzero(cube.posts)
    front_posts = np.flatnonzero(cube.posts & (z > 0.35))
    low_front = np.flatnonzero(cube.rails & (y < -0.55) & (z > 0.25))
    top_front = np.flatnonzero((y > 0.85) & (z > 0.35))
    # Topographic ridge lines along the wireframe
    ridge_a = (0.26 * np.sin(3.6 * x + 1.5 * z) + 0.16 * np.cos(2.8 * z - 2.2 * x)).astype(np.float32)
    ridge_b = (0.18 * np.sin(5.4 * x - 3.0 * z + 0.8)).astype(np.float32)
    # Front-face routes for the crimson traveller (corners: 1=(-,-,+), 5=(+,-,+), 3=(-,+,+), 7=(+,+,+))
    routes = (
        cube.route(1, 5),  # front bottom
        cube.route(3, 7),  # front top (neck crest)
        cube.route(1, 3),  # front left post
        cube.route(5, 7),  # front right post
    )
    return {
        "hero": Hero("stab", 280, 920),
        "score": Score(),
        "grain": at.grain,
        "x": x,
        "y": y,
        "z": z,
        "depth": depth,
        "posts": posts,
        "front_posts": front_posts,
        "low_front": low_front,
        "top_front": top_front,
        "ridge_a": ridge_a,
        "ridge_b": ridge_b,
        "routes": routes,
        "clock": 0.0,
        "bass": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "snare_side": 1.0,
        "rise": 9.0,
        "quake": 9.0,
        "quake_cd": 0.0,
        "dot_u": 0.25,
        "dot_pause": 0.0,
        "dot_flare": 0.0,
        "dot_dir": 1.0,
        "stand": 0.0,
        "turn": 0.0,
        "beat_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(
            clock=0.0, bass=0.0, kick=9.0, snare=9.0, rise=9.0,
            quake=9.0, quake_cd=0.0, dot_pause=0.0, dot_flare=0.0, stand=0.0, turn=0.0, beat_n=0,
        )

    alive = min(1.0, 0.22 + 2.8 * f.energy)
    heave_k = f.knob["heave"]
    crack_k = f.knob["cracks"]

    st["clock"] += beats * way
    st["quake_cd"] = max(0.0, st["quake_cd"] - f.dt)
    if f.pad["quake"].pressed and st["quake_cd"] <= 0.0:
        st["quake"] = 0.0
        st["quake_cd"] = 0.45

    if s.drop:
        st["rise"] = 0.0
        st["stand"] = 1.0
        st["dot_flare"] = 1.0
        st["beat_n"] = 0

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick"] + beats)
    if ear.snap:
        st["snare"] = 0.0
        st["snare_side"] = -st["snare_side"]
    else:
        st["snare"] = min(9.0, st["snare"] + beats)

    st["rise"] = min(9.0, st["rise"] + beats)
    st["quake"] = min(9.0, st["quake"] + beats)

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]
    raging = (s.storm > 0.45 and s.drops > 0) or f.pad["awaken"].held
    want_stand = 1.0 if raging else 0.0
    st["stand"] += (want_stand - st["stand"]) * (1.0 - np.exp(-beats / (0.30 if want_stand > st["stand"] else 2.2)))
    stand = st["stand"]
    map_amt = 1.0 - stand

    pre_drop = (s.togo < 8.0) and (not raging) and (s.since > 4.0)
    squeeze = float(np.clip((s.togo - 0.5) / 7.5, 0.22, 1.0)) if pre_drop else 1.0

    # Crimson traveller dot movement
    if h.note:
        st["dot_flare"] = 1.0
        if raging and st["beat_n"] % 4 == 0:
            st["dot_dir"] = -st["dot_dir"]
    st["dot_flare"] *= np.exp(-beats / 0.50)
    if bass > 0.65 and not raging:
        st["dot_pause"] = max(st["dot_pause"], 0.55)
    st["dot_pause"] = max(0.0, st["dot_pause"] - beats)
    speed = (0.26 if raging else 0.12) * (0.12 if st["dot_pause"] > 0.1 else 1.0) * (1.0 + 0.8 * st["dot_flare"])
    st["dot_u"] += way * st["dot_dir"] * beats * speed
    if st["dot_u"] > 0.93:
        st["dot_u"], st["dot_dir"] = 0.93, -1.0
    elif st["dot_u"] < 0.07:
        st["dot_u"], st["dot_dir"] = 0.07, 1.0

    x, y, z = st["x"], st["y"], st["z"]
    depth = st["depth"]
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4
    kick_env = float(np.exp(-st["kick"] / 0.36)) if st["kick"] < 1.8 else 0.0
    snare_env = float(np.exp(-st["snare"] / 0.34)) if st["snare"] < 1.6 else 0.0

    # --- 1. THE OLD MAP: crisp sepia contour strokes along the floor & lower front ---
    if map_amt > 0.02:
        rib_lift = (0.28 + 0.56 * bass * heave_k + 0.24 * kick_env * s.drive) * squeeze
        front_bias = np.where(z > 0.25, 0.28, -0.08)
        elev = -0.52 + rib_lift + front_bias + st["ridge_a"] * (0.72 + 0.45 * bass * heave_k) + st["ridge_b"] * 0.32
        elev = elev + 0.14 * np.sin(0.55 * st["clock"] + 1.8 * x) * (0.35 + 0.65 * bass)
        below = np.clip((elev - y) * 14.0, 0.0, 1.0)
        # Distinct sepia contour strokes over dark parchment terrain
        stroke = np.clip(1.35 - np.abs(((y - elev) * 4.2) % 1.0 - 0.5) * 6.2, 0.0, 1.0)
        crest = np.clip(1.0 - np.abs(y - elev) / 0.12, 0.0, 1.0)

        base_pwr = map_amt * alive * depth * squeeze
        add(rgb, c["sepia"], below * (0.24 + 0.76 * stroke) * (0.72 + 0.38 * bass) * base_pwr)
        add(rgb, c["parchment"], crest * (0.78 + 0.42 * kick_env * s.drive + 0.25 * h.level) * base_pwr)

        # Valley ink cracks in hot amber during drums / builds
        if (s.drive > 0.18 or pre_drop) and crack_k > 0.02:
            valley = np.clip(1.0 - np.abs(st["ridge_a"] + 0.08 * np.sin(st["clock"])) / (0.10 + 0.08 * bass), 0.0, 1.0)
            crack_zone = (y < elev + 0.30) & (y > -1.04)
            crack_pwr = (0.40 + 0.70 * kick_env + 0.55 * snare_env) * max(s.drive, 0.55 if pre_drop else 0.0)
            add(rgb, c["amber"], valley * crack_zone * crack_pwr * crack_k * map_amt * alive * depth)

        # Active pre-drop drum sections: crisp kick bolts up posts & snare shear on front rails
        if s.drive > 0.45 and not pre_drop:
            if st["kick"] < 1.1:
                ps = st["posts"]
                gap = 1.85 * st["kick"] - (y[ps] + 1.0) * 0.5
                bolt = np.clip(gap * 12.0, 0.0, 1.0) * np.clip(1.0 - gap / 0.36, 0.0, 1.0)
                add(rgb, c["amber"], bolt * s.drive * map_amt * alive * depth[ps], ps)
            if snare_env > 0.05:
                rail_hit = (np.abs(y) < 0.85) & (np.abs(x - st["snare_side"] * 0.45) < 0.50) & (z > 0.2)
                add(rgb, c["parchment"], rail_hit.astype(np.float32) * snare_env * s.drive * map_amt * alive * 0.95)

    # --- 2. THE AWAKENED RANGE: bold moss shoulders, amber fault rims, segmented spine ---
    if stand > 0.02:
        st["turn"] += beats * way * (0.30 + 0.35 * bass)
        t = st["turn"]
        stride = float(np.sin(st["clock"] * np.pi / 2.0))
        front_w = np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.72, 0.48)).astype(np.float32)

        # Sculpt the awakened mountain directly with fast plane distances
        if act == 0:
            # Twin monumental MOSS shoulders rising high on left & right sides, wrapping over top edges
            lift = 0.22 + 0.28 * bass * heave_k + 0.16 * kick_env
            slope = 0.58 * np.abs(x) - 0.10 * z
            d = np.abs(y - (lift + slope - 0.30)) - (0.38 + 0.10 * bass)
            body = np.clip(0.5 - d / 0.06, 0.0, 1.0) * (np.abs(x) > 0.16)
            rim = np.clip(1.0 - np.abs(d) / 0.10, 0.0, 1.0) * (np.abs(x) > 0.10)
        elif act == 1:
            # The Stride: left and right shoulders alternate heaving up and down every 2 beats
            lift_l = 0.14 + 0.48 * stride * heave_k
            lift_r = 0.14 - 0.48 * stride * heave_k
            target_y = np.where(x < 0, lift_l, lift_r) + 0.36 * np.abs(x) - 0.15
            d = np.abs(y - target_y) - (0.34 + 0.10 * kick_env)
            body = np.clip(0.5 - d / 0.06, 0.0, 1.0)
            rim = np.clip(1.0 - np.abs(d) / 0.10, 0.0, 1.0)
        elif act == 2:
            # Overturn (signature opening of Drop 2!): bold tilted molten ridge slashing diagonally across the cube!
            ang = 0.55 + 0.32 * np.sin(t * 0.75)
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            plane = ca * y + sa * x - 0.18 * z - 0.16 * stride * heave_k
            d = np.abs(plane) - (0.40 + 0.10 * bass * heave_k)
            body = np.clip(0.5 - d / 0.06, 0.0, 1.0)
            rim = np.clip(1.0 - np.abs(d) / 0.12, 0.0, 1.0)
        else:
            # Canyon Split: steep twin cliff walls pushing outward on bass & kick
            gap_w = 0.44 + 0.32 * bass * heave_k + 0.16 * kick_env
            d = np.abs(np.abs(x) - gap_w - 0.24) - (0.32 + 0.08 * bass)
            body = np.clip(0.5 - d / 0.05, 0.0, 1.0) * (y > -0.78)
            rim = np.clip(1.0 - np.abs(d) / 0.10, 0.0, 1.0) * (y > -0.88)

        strata = 0.65 + 0.35 * np.sin(6.5 * y + 2.8 * x - 1.5 * st["clock"])
        storm_pwr = stand * alive * front_w

        # Drop 1: lush deep moss shoulders + hot amber fault rims
        # Drop 2: overturned hot amber molten ridge + deep moss flanks + crimson fault veins
        if not second:
            add(rgb, c["moss"], body * strata * (0.95 + 0.30 * bass) * storm_pwr)
            rim_col = c["amber"]
        else:
            add(rgb, c["amber"], body * strata * (0.85 + 0.25 * bass) * storm_pwr)
            add(rgb, c["moss"], (body * (1.0 - strata) * 0.9 + np.clip(0.5 - (d - 0.25) / 0.08, 0.0, 1.0) * (1.0 - body) * 0.75) * storm_pwr)
            rim_col = c["crimson"] * 0.55 + c["amber"] * 0.65

        rim_m = rim * (0.95 + 0.35 * kick_env) * max(0.35, crack_k) * storm_pwr
        lit_rim = np.flatnonzero(rim_m > 0.02)
        if lit_rim.size:
            w = np.minimum(1.0, rim_m[lit_rim])[:, None]
            rgb[lit_rim] = rgb[lit_rim] * (1.0 - 0.65 * w) + rim_col * w

        # The Spine: distinct segmented vertebrae climbing up the front posts on every kick
        fp = st["front_posts"]
        vy = y[fp]
        seg = np.clip(np.sin(9.5 * vy - 4.2 * st["clock"]) * 2.0 - 0.20, 0.0, 1.0)
        kick_pos = -1.0 + min(2.1, st["kick"] * 2.5)
        kick_pulse = np.clip(1.0 - np.abs(vy - kick_pos) / 0.42, 0.0, 1.0) if st["kick"] < 1.05 else np.zeros_like(vy)
        if not second:
            pick = 1.0 if (st["beat_n"] // 4) % 2 == 0 else -1.0
            post_w = np.where(x[fp] * pick > 0, 1.0, 0.42).astype(np.float32)
        else:
            post_w = np.where((x[fp] > 0) == (st["beat_n"] % 2 == 0), 1.0, 0.65).astype(np.float32)

        sp_amber = (seg * 0.68 + kick_pulse * 0.80) * post_w * stand * alive
        lit_sp = np.flatnonzero(sp_amber > 0.02)
        if lit_sp.size:
            idx_sp = fp[lit_sp]
            w = np.minimum(1.0, sp_amber[lit_sp])[:, None]
            rgb[idx_sp] = rgb[idx_sp] * (1.0 - 0.55 * w) + c["amber"] * w
        add(rgb, c["bone"], kick_pulse * seg * 0.55 * post_w * stand * alive, fp)

        # Crown ridge along top front rail (frames the crimson rider)
        tf = st["top_front"]
        crown = np.clip(1.0 - np.abs(x[tf]) / (0.75 + 0.30 * bass), 0.0, 1.0)
        add(rgb, c["moss"] if not second else c["amber"], crown * (0.48 + 0.42 * bass) * stand * alive, tf)

        # Snare fault fracture: razor-sharp horizontal/diagonal amber-bone crack across the front
        if snare_env > 0.05 and crack_k > 0.05:
            shear_y = (0.38 if st["snare_side"] > 0 else -0.38) + 0.34 * x * st["snare_side"]
            fault = np.clip(1.0 - np.abs(y - shear_y) / 0.16, 0.0, 1.0) * (z > 0.15)
            lit_f = np.flatnonzero(fault > 0.02)
            if lit_f.size:
                wf = (fault[lit_f] * snare_env * stand * alive)[:, None]
                rgb[lit_f] = rgb[lit_f] * (1.0 - 0.55 * wf) + (c["amber"] * 0.65 + c["bone"] * 0.45) * wf

        # Bottom front rail: rhythmic sepia bedrock + sharp amber kick seams
        lf = st["low_front"]
        cr = np.clip(np.sin(5.2 * x[lf] + st["clock"] * 1.4) * 1.8 - 0.25, 0.0, 1.0)
        rgb[lf] += c["sepia"] * np.float32((0.32 + 0.35 * bass) * stand * alive)
        add(rgb, c["amber"], cr * (0.25 + 0.85 * kick_env) * stand * alive, lf)

        # Subtle hat dust sparks along upper front edges
        if ear.air > 0.30:
            spark = ((st["grain"] + 0.41 * int(st["clock"] * 2)) % 1.0 < 0.010 * ear.air) & (y > -0.2) & (z > 0.0)
            add(rgb, c["parchment"], spark.astype(np.float32) * 0.80 * stand * alive)

    # --- 3. THE UPHEAVAL SHOCKWAVE (Drop onset + Quake pad, rich amber/moss without whiteout) ---
    for age, strength in ((st["rise"], 1.0), (st["quake"], 0.85)):
        if age < 2.0:
            front_y = -1.15 + 1.55 * age
            fade = float(np.clip(1.0 - age / 2.0, 0.0, 1.0))
            lead = np.clip(1.0 - np.abs(y - front_y) / 0.18, 0.0, 1.0) * fade
            trail = np.clip(1.0 - np.abs(y - (front_y - 0.26)) / 0.26, 0.0, 1.0) * fade
            lit_l = np.flatnonzero(lead > 0.02)
            if lit_l.size:
                wl = (lead[lit_l] * strength * alive * 0.92)[:, None]
                rgb[lit_l] = rgb[lit_l] * (1.0 - 0.6 * wl) + (c["amber"] * 0.72 + c["bone"] * 0.28) * wl
            add(rgb, c["moss"], trail * strength * 0.82 * alive * depth)

    # Fade background before a drop (hero stays last)
    rgb *= s.light * (1.0 - 0.30 * h.shine * (0.30 if raging else 0.70))

    # --- 4. THE HERO: THE CRIMSON TRAVELLER DOT ---
    # Walks the front bottom ridge on the map; rides the top-front neck crest when awakened!
    led, along = st["routes"][1] if stand > 0.5 else st["routes"][0]
    dot_pos = st["dot_u"]
    radius = (0.07 + 0.08 * st["dot_flare"] + 0.035 * h.level) * f.size
    gap = np.abs(along - dot_pos)
    halo = np.clip(1.0 - gap / (radius * 1.4), 0.0, 1.0)
    core = np.clip(1.0 - gap / (radius * 0.45), 0.0, 1.0)
    hero_pwr = min(1.15, 0.78 + 0.42 * st["dot_flare"] + 0.25 * h.level) * alive * s.hero_light
    rgb[led] *= (1.0 - 0.85 * halo * s.hero_light)[:, None]
    add(rgb, c["crimson"], halo * hero_pwr, led)
    add(rgb, c["bone"], core * (0.20 + 0.45 * st["dot_flare"]) * hero_pwr, led)

    # On a sharp hero note, send a short crimson pulse up the nearest front post toward the dot
    if st["dot_flare"] > 0.12:
        p_led, p_along = st["routes"][2] if dot_pos < 0.5 else st["routes"][3]
        p_wave = np.clip(1.0 - np.abs(p_along - (1.0 - st["dot_flare"] * 0.65)) / 0.14, 0.0, 1.0)
        rgb[p_led] *= (1.0 - 0.6 * p_wave * st["dot_flare"])[:, None]
        add(rgb, c["crimson"], p_wave * st["dot_flare"] * 0.90 * alive * s.hero_light, p_led)

    f.light("quake", c["amber"], 0.25 + 0.75 * max(0.0, 1.0 - st["quake"] / 1.8))
    f.light("awaken", c["moss"], 0.25 + 0.75 * stand)
