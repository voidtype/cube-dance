"""Lighting a flame with nothing but the sun: a shallow silver parabolic bowl opens on the floor,
and straight shafts of pale daylight slant down from the roof, reflecting inward and missing one
another by less each phrase while a curl of lilac smoke rises off the unlit front torch tip.
At the drop every ray converges to one blinding white bead that bursts into saffron flame, lifting
to ignite the four top corners in turn. On the second drop all four braziers roar at once as twin
crossed solar beams sweep the wireframe."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Begin", "artist": "Emperor, Georgia Yates", "bpm": 173.84, "seconds": 360}
SWATCHES = {
    "silver": "#96c2e0",
    "daylight": "#dcf2ff",
    "smoke": "#b862ff",
    "bead": "#fffaf0",
    "saffron": "#ffaa06",
    "brazier": "#ff3c00",
}
KNOBS = {
    "focus": Knob(1.0, 0.3, 1.8),
    "smoke": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "spark": Pad("fire", "bead"),
    "torch": Pad("hold", "saffron"),
}
# Top corners in lighting order: front-left (3), front-right (7), back-right (6), back-left (2)
TOP_CORNERS = (3, 7, 6, 2)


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
    depth = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.46, 0.24)).astype(np.float32)
    front_posts = np.flatnonzero(cube.posts & (z > 0.35))
    top_front = np.flatnonzero((y > 0.85) & (z > 0.35))
    c_pos = (cube.corner_xyz / 1.3).astype(np.float32)
    brazier_d = []
    for ci in TOP_CORNERS:
        d = np.linalg.norm(p - c_pos[ci], axis=1).astype(np.float32)
        near = np.flatnonzero(d < 0.92)
        brazier_d.append((near, d[near]))
    top_routes = (
        cube.route(3, 7),
        cube.route(7, 6),
        cube.route(6, 2),
        cube.route(2, 3),
    )
    # Focal point anchored directly on the front bottom rail center so it's always physically on LEDs!
    focus_d = np.sqrt(np.square(x) + np.square(y + 1.0) + np.square(z - 1.0)).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1200),
        "score": Score(),
        "grain": at.grain,
        "x": x,
        "y": y,
        "z": z,
        "depth": depth,
        "front_posts": front_posts,
        "top_front": top_front,
        "braziers": brazier_d,
        "top_routes": top_routes,
        "focus_d": focus_d,
        "clock": 0.0,
        "bass": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "snare_flip": 1.0,
        "ignite": 9.0,
        "spark": 9.0,
        "spark_cd": 0.0,
        "lit_n": 0,
        "drop_num": 0,
        "brazier_heat": np.zeros(4, np.float32),
        "torch_leg": 0,
        "torch_u": 0.0,
        "fire": 0.0,
        "voice_flare": 0.0,
        "beat_n": 0,
        "sweep": 0.0,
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
            clock=0.0, bass=0.0, kick=9.0, snare=9.0, ignite=9.0, spark=9.0,
            spark_cd=0.0, lit_n=0, drop_num=0, torch_leg=0, torch_u=0.0, fire=0.0,
            voice_flare=0.0, beat_n=0, sweep=0.0,
        )
        st["brazier_heat"][:] = 0.0

    alive = min(1.0, 0.20 + 2.8 * f.energy)
    focus_k = f.knob["focus"]
    smoke_k = f.knob["smoke"]

    st["clock"] += beats * way
    st["spark_cd"] = max(0.0, st["spark_cd"] - f.dt)
    if f.pad["spark"].pressed and st["spark_cd"] <= 0.0:
        st["spark"] = 0.0
        st["spark_cd"] = 0.48

    if s.drop:
        st["ignite"] = 0.0
        st["fire"] = 1.0
        st["beat_n"] = 0
        st["torch_leg"] = 0
        st["torch_u"] = 0.0
        dn = s.drops
        if f.track and f.track.phrase and getattr(f.track, "phrases", None):
            el = f.track.elapsed or 0.0
            dn = max(dn, sum(
                ph.kind == "chorus" and (not i or f.track.phrases[i - 1].kind != "chorus")
                for i, ph in enumerate(f.track.phrases) if ph.time <= el + 0.5
            ))
        st["drop_num"] = dn
        st["lit_n"] = 4 if dn >= 2 else 1
        if dn >= 2:
            st["brazier_heat"][:] = 1.0
        else:
            st["brazier_heat"][:] = 0.0
            st["brazier_heat"][0] = 1.0

    if ear.beat:
        st["beat_n"] += 1
        if (s.storm > 0.45 and s.drops > 0) and st["lit_n"] < 4 and st["beat_n"] % 4 == 0:
            st["lit_n"] += 1

    st["kick"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick"] + beats)
    if ear.snap:
        st["snare"] = 0.0
        st["snare_flip"] = -st["snare_flip"]
    else:
        st["snare"] = min(9.0, st["snare"] + beats)
    st["ignite"] = min(9.0, st["ignite"] + beats)
    st["spark"] = min(9.0, st["spark"] + beats)

    if h.note:
        st["voice_flare"] = 1.0
    st["voice_flare"] *= np.exp(-beats / 0.58)

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    bass = st["bass"]
    raging = (s.storm > 0.45 and s.drops > 0) or f.pad["torch"].held
    want_fire = 1.0 if raging else 0.0
    st["fire"] += (want_fire - st["fire"]) * (1.0 - np.exp(-beats / (0.28 if want_fire > st["fire"] else 2.2)))
    fire = st["fire"]
    cool = 1.0 - fire

    pre_drop = (s.togo < 8.0) and (not raging) and (s.since > 4.0)
    squeeze = float(np.clip((s.togo - 0.5) / 7.5, 0.20, 1.0)) if pre_drop else 1.0

    x, y, z = st["x"], st["y"], st["z"]
    depth = st["depth"]
    second = st["drop_num"] >= 2
    act = (s.scene + (2 if second else 0)) % 4
    kick_env = float(np.exp(-st["kick"] / 0.36)) if st["kick"] < 1.8 else 0.0
    snare_env = float(np.exp(-st["snare"] / 0.34)) if st["snare"] < 1.6 else 0.0

    # --- 1. THE SHALLOW SILVER BOWL ON THE FLOOR (crisp rim, opens from front-center) ---
    open_w = 1.0 if fire > 0.3 else min(1.0, 0.45 + 0.55 * (s.opened / 24.0))
    bowl_rim = -0.95 + 0.20 * (x * x + 0.30 * z * z) + 0.08 * bass
    # Shallow gleaming arc across the front floor rail and lower front/side corners
    in_arc = (np.abs(x) < open_w + 0.15) & (z > -0.25)
    rim_line = np.clip(1.0 - np.abs(y - bowl_rim) / 0.065, 0.0, 1.0) * in_arc
    basin = np.clip((bowl_rim - y) * 18.0, 0.0, 1.0) * (z > 0.25) * in_arc
    shimmer = 0.70 + 0.30 * np.sin(5.2 * x - 2.2 * st["clock"])
    bowl_pwr = alive * depth * (0.65 * squeeze if cool > 0.5 else 0.90)
    bowl_col = c["silver"] * (1.0 - 0.40 * fire) + c["saffron"] * (0.40 * fire)
    add(rgb, bowl_col, basin * shimmer * (0.35 + 0.30 * bass) * bowl_pwr)
    add(rgb, c["daylight"], rim_line * (0.45 + 0.45 * kick_env * s.drive + 0.25 * snare_env) * bowl_pwr)

    # --- 2. PRE-DROP: CONVERGING DAYLIGHT THREADS & CURLING LILAC SMOKE ---
    if cool > 0.02:
        if pre_drop:
            miss = 0.04 + 0.36 * squeeze
        else:
            phrase_prog = min(1.0, (s.opened % 32) / 28.0)
            miss = 0.56 - 0.36 * phrase_prog + 0.10 * np.sin(st["clock"] * 0.5)

        # Two crisp, narrow pale daylight threads slanting down from the roof onto the bowl and leaning inward
        slope_x = 0.48 + 0.24 * (1.0 - miss)
        d_left = np.abs((x + miss) + slope_x * (y + 0.35))
        d_right = np.abs((x - miss) - slope_x * (y + 0.35))
        ray_w = (0.068 + 0.042 * kick_env * s.drive) * focus_k
        rays = np.maximum(
            np.clip(1.0 - d_left / ray_w, 0.0, 1.0),
            np.clip(1.0 - d_right / ray_w, 0.0, 1.0),
        ) * (y > bowl_rim - 0.04) * (z > 0.15)
        ray_pwr = cool * alive * (0.50 + 0.50 * squeeze)
        add(rgb, c["daylight"], rays * (0.58 + 0.42 * kick_env * s.drive + 0.22 * h.level) * ray_pwr)

        # Intense pre-drop builds: crisp daylight kick pulses down front posts & silver snare glints
        if s.drive > 0.42 and not pre_drop:
            if st["kick"] < 0.95:
                fp = st["front_posts"]
                beam_y = 1.0 - min(2.05, st["kick"] * 2.6)
                pulse = np.clip(1.0 - np.abs(y[fp] - beam_y) / 0.28, 0.0, 1.0)
                add(rgb, c["daylight"], pulse * s.drive * cool * alive * 0.85, fp)
            if snare_env > 0.06:
                glint = (np.abs(x - st["snare_flip"] * 0.65) < 0.36) & (y > 0.25) & (z > 0.35)
                add(rgb, c["silver"], glint.astype(np.float32) * snare_env * s.drive * cool * alive * 0.80)

        # Curling lilac smoke ribbon rising from the waiting torch tip up the front edges
        if smoke_k > 0.02:
            curl_x = 0.22 * np.sin(3.6 * y - 1.4 * st["clock"])
            smoke_band = np.clip(1.0 - np.abs(np.abs(x - curl_x) - 0.88) / 0.26, 0.0, 1.0)
            wisp = np.clip(np.sin(5.4 * y - 1.9 * st["clock"] + 2.2 * x) * 1.6 - 0.2, 0.0, 1.0)
            smoke_mask = smoke_band * wisp * (y > -0.35) * (z > 0.30)
            voice_boost = 0.30 + 0.72 * max(h.level, st["voice_flare"])
            add(rgb, c["smoke"], smoke_mask * voice_boost * smoke_k * cool * alive * (0.52 + 0.48 * squeeze))

    # --- 3. THE IGNITED FLAME & FOUR TOP CORNER BRAZIERS (Drop / Storm) ---
    if fire > 0.02:
        st["sweep"] += beats * way * (0.48 + 0.42 * bass)
        lit_target = 4 if (second or f.pad["torch"].held) else st["lit_n"]
        goal = (np.arange(4) < lit_target).astype(np.float32)
        st["brazier_heat"] += (goal - st["brazier_heat"]) * (1.0 - np.exp(-beats / 0.40))

        torch_speed = (0.50 if second else 0.25) * (1.0 + 0.6 * st["voice_flare"])
        st["torch_u"] += beats * torch_speed * (1.0 if not f.reverse else -1.0)
        if st["torch_u"] >= 1.0:
            st["torch_u"] -= 1.0
            st["torch_leg"] = (st["torch_leg"] + 1) % 4
        elif st["torch_u"] < 0.0:
            st["torch_u"] += 1.0
            st["torch_leg"] = (st["torch_leg"] - 1) % 4

        # Four top corner braziers (bold saffron & hot brazier-orange)
        for k, (near, d) in enumerate(st["braziers"]):
            heat = float(st["brazier_heat"][k])
            if heat < 0.02:
                continue
            is_front = k < 2
            r_outer = (0.54 + 0.16 * bass + 0.16 * kick_env + 0.10 * st["voice_flare"]) * heat * focus_k * (1.15 if is_front else 0.88)
            r_core = r_outer * 0.50
            flicker = 0.78 + 0.22 * np.sin(8.0 * d - 5.5 * st["clock"] + 1.7 * k)
            outer = np.clip((r_outer - d) / 0.11, 0.0, 1.0) * flicker
            core = np.clip((r_core - d) / 0.09, 0.0, 1.0)
            w_front = 1.0 if is_front else 0.72
            add(rgb, c["brazier"], outer * (0.95 + 0.32 * kick_env) * fire * alive * w_front, near)
            lit_c = np.flatnonzero(core > 0.02)
            if lit_c.size:
                idx_c = near[lit_c]
                wc = (core[lit_c] * fire * alive * w_front)[:, None]
                rgb[idx_c] = rgb[idx_c] * (1.0 - 0.55 * wc) + c["saffron"] * wc

        # Scene choreography
        fp = st["front_posts"]
        vy = y[fp]
        if act == 0:
            # Ignition Tour: flame curtains leap down from front braziers on kicks; bass stokes updrafts
            drop_y = 1.0 - min(2.0, st["kick"] * 2.4)
            tongue = np.clip(1.0 - np.abs(vy - drop_y) / 0.38, 0.0, 1.0) if st["kick"] < 0.95 else np.zeros_like(vy)
            updraft = np.clip((0.35 + 0.55 * bass - (vy + 1.0) * 0.5) * 3.0, 0.0, 1.0) * (np.sin(7.0 * vy - 4.0 * st["clock"]) > -0.15)
            add(rgb, c["saffron"], tongue * 0.98 * fire * alive, fp)
            add(rgb, c["brazier"], updraft * 0.65 * fire * alive, fp)
        elif act == 1:
            # Crown of Fire: rhythmic saffron pillars alternate left/right front posts + lilac vapor in gaps
            side_on = 1.0 if (st["beat_n"] // 2) % 2 == 0 else -1.0
            pillar = np.clip(1.0 - np.abs(vy - 0.12 * np.sin(st["clock"])) / (0.64 + 0.25 * kick_env), 0.0, 1.0)
            pw = np.where(x[fp] * side_on > 0, 1.0, 0.30).astype(np.float32)
            add(rgb, c["saffron"], pillar * pw * (0.82 + 0.38 * bass) * fire * alive, fp)
            if smoke_k > 0.05:
                vapor = (np.abs(vy) < 0.45) * (1.0 - pw) * (0.45 + 0.55 * h.level)
                add(rgb, c["smoke"], vapor * 0.72 * smoke_k * fire * alive, fp)
        elif act == 2:
            # Solar Lens Sweep (signature opening of Drop 2!): twin crossed saffron & daylight beams pivot across the wireframe!
            ang = 0.68 * np.sin(st["sweep"] * 0.85) + 0.35
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            b1 = np.abs(ca * x + sa * y)
            b2 = np.abs(ca * x - sa * y)
            bw = (0.14 + 0.08 * kick_env) * focus_k
            beam1 = np.clip(1.0 - b1 / bw, 0.0, 1.0) * np.where(z > 0.2, 1.0, 0.48)
            beam2 = np.clip(1.0 - b2 / bw, 0.0, 1.0) * np.where(z > 0.2, 0.95, 0.42)
            add(rgb, c["saffron"], beam1 * (0.95 + 0.35 * bass) * fire * alive)
            add(rgb, c["daylight"], beam2 * (0.80 + 0.35 * kick_env) * fire * alive)
        else:
            # Brazier Relay: blazing arcs pulse across front & top rails on every half-bar
            wave = np.clip(np.sin(4.5 * x - 3.2 * st["clock"] * st["snare_flip"]) * 1.9 - 0.35, 0.0, 1.0)
            relay_mask = wave * ((np.abs(y) > 0.78) | (np.abs(x) > 0.85)) * np.where(z > 0.2, 1.0, 0.42)
            add(rgb, c["saffron"], relay_mask * (0.75 + 0.45 * kick_env) * fire * alive)
            add(rgb, c["brazier"], relay_mask * bass * 0.60 * fire * alive)

        # Snare heat-arc: crisp white-daylight flash leaping across the top-front rail between the front braziers
        if snare_env > 0.05:
            tf = st["top_front"]
            arc = np.clip(1.0 - np.abs(x[tf] - st["snare_flip"] * (0.45 - 0.85 * (1.0 - snare_env))) / 0.45, 0.0, 1.0)
            add(rgb, c["daylight"], arc * snare_env * 1.05 * fire * alive, tf)

        # Subtle ember sparks on hats near top corners
        if ear.air > 0.30:
            sp = ((st["grain"] + 0.37 * int(st["clock"] * 2)) % 1.0 < 0.009 * ear.air) & (y > 0.1) & (z > 0.0)
            add(rgb, c["bead"], sp.astype(np.float32) * 0.90 * fire * alive)

    # --- 4. IGNITION BEAD & SPARK PAD BURST ---
    for age, strength in ((st["ignite"], 1.0), (st["spark"], 0.85)):
        if age < 2.0:
            r_wave = 0.18 + 1.55 * age
            fade = float(np.clip(1.0 - age / 2.0, 0.0, 1.0))
            shell = np.clip(1.0 - np.abs(st["focus_d"] - r_wave) / 0.25, 0.0, 1.0) * fade
            core_bead = np.clip(1.0 - st["focus_d"] / 0.48, 0.0, 1.0) * float(np.clip(1.0 - age / 0.65, 0.0, 1.0))
            add(rgb, c["saffron"], shell * strength * 0.95 * alive * np.where(z > -0.2, 1.0, 0.55))
            add(rgb, c["bead"], core_bead * strength * 1.15 * alive)

    # Dim background slightly for the hero & fade out before drops
    rgb *= s.light * (1.0 - 0.28 * h.shine * (0.30 if raging else 0.65))

    # --- 5. THE HERO: CARRIED TORCH FLAME (in drop) / FOCAL EMBER ON FRONT RAIL (before drop) ---
    if fire > 0.45:
        led, along = st["top_routes"][st["torch_leg"]]
        rad = (0.11 + 0.09 * st["voice_flare"] + 0.04 * h.level) * f.size
        gap = np.abs(along - st["torch_u"])
        flame = np.clip(1.0 - gap / (rad * 1.45), 0.0, 1.0)
        heart = np.clip(1.0 - gap / (rad * 0.48), 0.0, 1.0)
        pwr = min(1.25, 0.85 + 0.45 * st["voice_flare"] + 0.28 * h.level) * alive * s.hero_light
        rgb[led] *= (1.0 - 0.72 * flame * s.hero_light)[:, None]
        add(rgb, c["saffron"], flame * pwr, led)
        add(rgb, c["bead"], heart * (0.45 + 0.55 * st["voice_flare"]) * pwr, led)
        if st["torch_leg"] >= 2 and (st["voice_flare"] > 0.08 or h.level > 0.35):
            tf = st["top_front"]
            vpos = (h.pitch * 1.6 - 0.8)
            vflare = np.clip(1.0 - np.abs(x[tf] - vpos) / (0.28 + 0.22 * st["voice_flare"]), 0.0, 1.0)
            add(rgb, c["saffron"], vflare * max(st["voice_flare"], h.level * 0.75) * 0.95 * alive * s.hero_light, tf)
    else:
        # Before ignition: vivid lilac-and-white focal ember anchored right on the center front bottom rail!
        focal_r = (0.28 + 0.22 * st["voice_flare"] + 0.14 * h.level) * f.size
        tip = np.clip(1.0 - st["focus_d"] / focal_r, 0.0, 1.0)
        core = np.clip(1.0 - st["focus_d"] / (focal_r * 0.42), 0.0, 1.0)
        pwr = (0.65 + 0.65 * st["voice_flare"] + 0.35 * h.level) * alive * s.hero_light
        add(rgb, c["smoke"], tip * pwr)
        add(rgb, c["bead"], core * (0.45 + 0.65 * st["voice_flare"]) * pwr)

    f.light("spark", c["bead"], 0.25 + 0.75 * max(0.0, 1.0 - st["spark"] / 2.0))
    f.light("torch", c["saffron"], 0.25 + 0.75 * fire)
