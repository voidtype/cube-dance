"""A desert that won't stay mapped: a sand-gold parchment sheet with neat sepia-inked borders lies across
the front frame while a rhythmic thumper taps in the front-left corner and a huge subterranean ridge
travels underneath, lifting and snapping the inked lines. Before the drop the map shudders and dims; on
the drop the sheet tears open from below and a stark black ring of a mouth rises through the front face,
lined with rotating, gnashing spice-blue and ice-cyan needles while torn dune-orange shreds cling to the
corners. Noisia's growling neurofunk bass opens and brightens the needle jaws, kicks lunge spice-blue
rings up the posts, and snares snap razor-sharp cyan teeth across the front."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Arrakis - Noisia Remix", "artist": "Black Sun Empire, Noisia", "bpm": 174.0, "seconds": 375}
SWATCHES = {
    "sand": "#e6b050",
    "ink": "#7a3b12",
    "thumper": "#ffe082",
    "dune": "#ff6a14",
    "spice": "#0084ff",
    "needle": "#b0f2ff",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.60
    back = pz < -0.60
    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & (py < -0.84))
    front_roof = np.flatnonzero(front & (py > 0.84))
    thumper_corner = np.flatnonzero((px < -0.62) & (py < -0.55) & (pz > 0.60))

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    # Polar angle around front face for the rotating ring of spice-blue worm needles!
    f_ang = np.arctan2(f_py, f_px).astype(np.float32)
    # Precomputed trig for 16 sharp teeth around the mouth ring (avoids per-frame trig on 11k LEDs)
    teeth_cos = np.cos(f_ang * 16.0).astype(np.float32)
    teeth_sin = np.sin(f_ang * 16.0).astype(np.float32)
    # Distance from front-bottom-left thumper corner (-1, -1)
    thump_d = np.hypot(f_px + 1.0, f_py + 1.0).astype(np.float32)

    # Inner rim of front face for the needle-lined mouth opening (~13% of cube)
    inner_mask = front & (~at.corner) & (
        (at.post & (np.abs(px) < 0.915))
        | ((~at.post) & (np.abs(py) < 0.915))
    )
    if np.count_nonzero(inner_mask) < 400:
        inner_mask = front & (~at.corner) & (pz < 0.92)
    mouth_rim = np.flatnonzero(inner_mask)
    m_ang = np.arctan2(py[mouth_rim], px[mouth_rim]).astype(np.float32)
    m_cos = np.cos(m_ang * 18.0).astype(np.float32)
    m_sin = np.sin(m_ang * 18.0).astype(np.float32)

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "teeth_cos": teeth_cos,
        "teeth_sin": teeth_sin,
        "thump_d": thump_d,
        "mouth_rim": mouth_rim,
        "m_cos": m_cos,
        "m_sin": m_sin,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "thumper_corner": thumper_corner,
        "phase": 0.0,
        "breach_t": 9.0,
        "thump_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_y": 0.0,
        "snare_n": 0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["breach_t"] = st["thump_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["breach_t"] = 0.0
    st["breach_t"] += beats

    if ear.beat:
        st["thump_t"] = 0.0
    st["thump_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    breach = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - breach

    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: SAND-GOLD MAP, INKED BORDERS, THUMPER & TRAVELLING WORM RIDGE --------
    if calm > 0.03:
        vis = max(alive, 0.22)
        # Travelling huge smooth ridge underneath the desert map (sweeping diagonally across front)
        ridge_pos = math.sin(st["phase"] * 0.24) * 1.15
        ridge_d = np.abs(f_px * np.float32(0.75) + f_py * np.float32(0.65) - np.float32(ridge_pos))
        ridge = np.clip(1.0 - ridge_d * np.float32(2.6), 0.0, 1.0)
        # Inked borders snap to dark where the ridge lifts the page!
        snapped = (ridge_d > 0.18).astype(np.float32)

        map_gain = np.float32((0.36 + 0.18 * drive) * vis * calm * narrow)
        # Neat sepia borders along the outer corners & sand-gold page lifted by the ridge
        paint(rgb, c["ink"], snapped * np.float32(0.32 * vis * calm * narrow), st["front_all"])
        paint(rgb, c["sand"], ridge * map_gain * np.float32(1.45), st["front_all"])
        # Hot dune-orange crest where the ridge snaps the inked lines
        crest = np.clip(1.0 - ridge_d * np.float32(7.0), 0.0, 1.0)
        paint(rgb, c["dune"], crest * np.float32(0.75 * vis * calm * narrow), st["front_all"])

        # Fremen thumper tapping in the front-bottom-left corner + expanding call ring!
        t_env = math.exp(-st["thump_t"] / 0.35) if st["thump_t"] < 1.5 else 0.0
        paint(rgb, c["thumper"], (0.35 + 0.85 * t_env) * vis * calm * narrow, st["thumper_corner"])
        if t_env > 0.04:
            ring_r = np.float32(0.15 + 1.45 * st["thump_t"])
            ring = np.clip(1.0 - np.abs(st["thump_d"] - ring_r) * np.float32(5.5), 0.0, 1.0)
            paint(rgb, c["thumper"], ring * np.float32(0.75 * t_env * vis * calm * narrow), st["front_all"])

    # --- 2. THE DROP & STORM: TORN SHEET & BLACK MOUTH LINED WITH SPICE-BLUE NEEDLES ------------
    if breach > 0.03:
        tear_env = math.exp(-st["breach_t"] / 1.4) if st["breach_t"] < 4.5 else 0.0
        # Rotating ring of 18 razor-sharp spice-blue crystalline worm needles lining the black mouth!
        spin = st["phase"] * (0.95 if act in (0, 2) else -1.15)
        cs, sn = np.float32(math.cos(spin)), np.float32(math.sin(spin))
        raw_teeth = st["m_cos"] * cs + st["m_sin"] * sn
        # Sharp serrated needles (real black gaps between every tooth!)
        needles = np.clip((raw_teeth - np.float32(0.05)) * np.float32(1.6), 0.0, 1.0)
        tips = np.clip((raw_teeth - np.float32(0.58)) * np.float32(2.6), 0.0, 1.0)

        jaw_pow = np.float32((0.92 + 0.45 * h.level + 0.55 * tear_env) * breach * alive)
        paint(rgb, c["spice"], needles * jaw_pow, st["mouth_rim"])
        paint(rgb, c["needle"], tips * (jaw_pow * np.float32(1.05)), st["mouth_rim"])

        # Torn shreds of hot dune-orange & sand parchment clinging to the outer front corners!
        paint(rgb, c["dune"], (0.58 + 0.45 * tear_env) * breach * alive, st["front_corners"])

        # Advancing segmented worm body pulsing along the side rails (3D tunnel depth!)
        seg_z = (st["phase"] * 0.42) % 1.0
        segs = np.clip(np.sin((st["s_z01"] - np.float32(seg_z)) * np.float32(18.0)) - np.float32(0.35), 0.0, 1.0) * np.float32(1.6)
        paint(rgb, c["spice"], segs * np.float32((0.68 + 0.35 * st["bass"]) * breach * alive), st["side_all"])

        # Second+ drop in acts 1 & 3: outer ring of teeth counter-rotates on the full front frame!
        if second and act in (1, 3):
            cs2, sn2 = np.float32(math.cos(-spin * 0.8)), np.float32(math.sin(-spin * 0.8))
            outer_t = np.clip((st["teeth_cos"] * cs2 + st["teeth_sin"] * sn2 - np.float32(0.45)) * np.float32(2.2), 0.0, 1.0)
            paint(rgb, c["needle"], outer_t * np.float32(0.75 * breach * alive), st["front_all"])

    # --- 3. MONSTER NEUROFUNK DRUMS & BASS (whenever s.drive is high) ---------------------------
    go = drive * alive * (0.20 + 0.92 * breach) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
        st["snare_y"] = (-0.55, 0.05, 0.58)[st["snare_n"] % 3]
    else:
        st["snare_t"] += beats

    # KICK: tectonic spice-blue lunge rocketing up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        lunge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["spice"] if breach > 0.4 else c["dune"], lunge * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["needle"] if breach > 0.4 else c["sand"], lunge * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: razor-sharp crystalline ice-cyan needle jaw-snap ripping across the front face!
    if st["snare_t"] < 0.82 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        jaw_snap = np.clip(1.0 - np.abs(f_py - np.float32(st["snare_y"])) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["needle"], jaw_snap * np.float32(1.15 * go * s_env), st["front_all"])
        paint(rgb, c["dune"], 0.65 * go * s_env, st["front_roof"])

    # BASS: deep subterranean electric spice-blue roar along front floor & lower posts
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["spice"] if breach > 0.4 else c["ink"], 0.90 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: NOISIA GROWLING REESE BASS (stays on top via s.hero_light) ----------------
    # Filter openness (h.pitch) + growl level (h.level) fires crystalline spice-blue fangs!
    if h.level > 0.25 and (breach > 0.3 or h.on):
        b_pow = (h.level - 0.15) * s.hero_light * max(alive, 0.22) * (0.35 + 0.80 * breach)
        fang_y = np.float32((h.pitch - 0.5) * 1.5)
        fang = np.clip(1.0 - np.abs(f_py - fang_y) * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["spice"], fang * np.float32(b_pow * 0.95), st["front_all"])
        paint(rgb, c["needle"], np.clip((fang - 0.45) * 1.9, 0.0, 1.0) * np.float32(b_pow * 0.85), st["front_all"])
