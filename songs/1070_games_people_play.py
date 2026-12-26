"""Two cars, one parking space: an open bay sits marked on the front bottom rail while a mustard bonnet on
the left and a teal bonnet on the right creep up, nose in, back out and blink amber indicators and headlamps
at each other. On the drop both lunge at once, cramming into the front face at mad colliding angles with
kick engine jolts, blaring twin horn-beams on the snare, bass tarmac rumble, and a bright hot-pink scooter
slipping past them on the vocal hook. At the second drop the wedged cars flip vertically up the front posts
with alternating corner hazards while twin pink scooters weave across the frame."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Games People Play", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 273}
SWATCHES = {
    "mustard": "#f0b418",
    "teal": "#00c8ad",
    "indicator": "#ff6a00",
    "horn": "#fff5d6",
    "scooter": "#ff2994",
    "tarmac": "#351b54",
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
    front = pz > 0.55
    floor = py < -0.82
    roof = py > 0.82
    front_all = np.flatnonzero(front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)
    floor_idx = np.flatnonzero(floor)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    # Parking bay lines on front floor at x = +-0.38, plus small ticks on front posts
    ff_x = np.ascontiguousarray(px[front_floor])
    bay_lines = np.clip(1.0 - np.minimum(np.abs(ff_x - 0.38), np.abs(ff_x + 0.38)) * 12.0, 0.0, 1.0).astype(np.float32)
    # Indicator lamps: front-bottom-left corner area and front-bottom-right corner area
    ind_l = np.flatnonzero((px < -0.65) & (py < -0.45) & (pz > 0.55))
    ind_r = np.flatnonzero((px > 0.65) & (py < -0.45) & (pz > 0.55))
    # Upper front corners for hazard / horn flare
    top_l = np.flatnonzero((px < -0.55) & (py > 0.55) & (pz > 0.55))
    top_r = np.flatnonzero((px > 0.55) & (py > 0.55) & (pz > 0.55))
    # Left & right car zones (front + side rails) for quiet creeping
    left_side = np.flatnonzero((px < 0.05) & (py < 0.15))
    right_side = np.flatnonzero((px > -0.05) & (py < 0.15))
    crowd_boost = np.where(front, 1.25, 0.48).astype(np.float32)
    return {
        "hero": Hero("voice", 320, 1100),
        "score": Score(),
        "px": px,
        "py": py,
        "pz": pz,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "front_all": front_all,
        "front_floor": front_floor,
        "ff_x": ff_x,
        "bay_lines": bay_lines,
        "front_roof": front_roof,
        "fr_x": np.ascontiguousarray(px[front_roof]),
        "floor_idx": floor_idx,
        "floor_w": (0.35 + 0.65 * np.clip((pz[floor_idx] + 1.0) * 0.5, 0.0, 1.0)).astype(np.float32),
        "posts": posts,
        "post_y": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "ind_l": ind_l,
        "ind_r": ind_r,
        "top_l": top_l,
        "top_r": top_r,
        "left_side": left_side,
        "ls_x": np.ascontiguousarray(px[left_side]),
        "ls_y": np.ascontiguousarray(py[left_side]),
        "ls_z": np.ascontiguousarray(pz[left_side]),
        "right_side": right_side,
        "rs_x": np.ascontiguousarray(px[right_side]),
        "rs_y": np.ascontiguousarray(py[right_side]),
        "rs_z": np.ascontiguousarray(pz[right_side]),
        "crowd_boost": crowd_boost,
        "phase": 0.0,
        "cram": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_side": 0,
        "bass": 0.0,
        "scoot_x": -0.9,
        "scoot_dir": 1.0,
        "scoot_flare": 0.0,
        "scoot2_x": 0.9,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    px, py, pz = st["px"], st["py"], st["pz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = st["scoot_flare"] = 0.0
        st["cram"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["cram"] = 0.0
    st["cram"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Hold down right before the drop so the drop opens wide (>10% brighter)
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.35, 1.0)) if pre_drop else 1.0
    if s.calm > 4.0 and storm < 0.3:
        narrow *= 0.80

    # --- 1. THE PARKING BAY LINES (always anchors the front bottom edge) ------------------------
    bay_glow = (0.42 + 0.55 * storm + 0.30 * ear.thump * drive) * alive * narrow
    paint(rgb, c["indicator"], st["bay_lines"] * np.float32(bay_glow), st["front_floor"])

    # --- 2. QUIET / BUILD: TWO CARS CREEPING, NOSING IN & BACKING OUT ---------------------------
    calm = 1.0 - storm
    if calm > 0.02:
        # Creep in, back out, creep in closer — mustard on left, teal on right
        creep_l = -0.68 + 0.28 * math.sin(st["phase"] * 0.42) + 0.08 * math.sin(st["phase"] * 1.1)
        creep_r = 0.68 - 0.28 * math.sin(st["phase"] * 0.42 + 0.7) - 0.08 * math.cos(st["phase"] * 1.1)
        if pre_drop:
            # Both tense up and pause right at the kerb edges before lunging
            creep_l, creep_r = -0.82, 0.82
        # Mustard bonnet (left front corner + front rail + left side rail)
        ml = np.clip(1.0 - np.abs(st["ls_x"] - creep_l) * 2.5, 0.0, 1.0) * np.clip(1.0 - (st["ls_y"] + 0.85) * 1.4, 0.0, 1.0)
        ml *= np.where(st["ls_z"] > 0.55, 1.10, 0.35)
        paint(rgb, c["mustard"], ml * np.float32((0.52 + 0.20 * drive) * alive * calm * narrow), st["left_side"])
        # Teal bonnet (right front corner + front rail + right side rail)
        tr = np.clip(1.0 - np.abs(st["rs_x"] - creep_r) * 2.5, 0.0, 1.0) * np.clip(1.0 - (st["rs_y"] + 0.85) * 1.4, 0.0, 1.0)
        tr *= np.where(st["rs_z"] > 0.55, 1.10, 0.35)
        paint(rgb, c["teal"], tr * np.float32((0.52 + 0.20 * drive) * alive * calm * narrow), st["right_side"])
        # Smooth beat-synced blinker on left (1-beat cycle, soft cosine so no harsh strobe)
        blink_l = max(0.0, math.sin(st["phase"] * math.pi * 0.5)) ** 2
        blink_r = max(0.0, math.sin(st["phase"] * math.pi * 0.5 + math.pi)) ** 2
        paint(rgb, c["indicator"], 0.72 * blink_l * alive * calm * narrow, st["ind_l"])
        paint(rgb, c["horn"], 0.65 * blink_r * alive * calm * narrow, st["ind_r"])

    # --- 3. THE DROP & STORM: BOTH CARS CRAMMED IN AT MAD COLLIDING ANGLES ----------------------
    if storm > 0.04:
        # Two huge diagonal car chassis wedged into the front face & posts at mad colliding angles!
        lunge = math.exp(-st["cram"] / 1.1) if st["cram"] < 4.0 else 0.0
        jolt = 0.16 * ear.thump * drive + 0.26 * lunge
        # Angle shifts with scene and second drop (vertical stack on 2nd drop!)
        if second and act in (1, 3):
            ang_m = 0.85 + 0.20 * math.sin(st["phase"] * 0.35)
            ang_t = -0.85 - 0.20 * math.cos(st["phase"] * 0.35)
        else:
            ang_m = 0.55 + 0.24 * math.sin(st["phase"] * 0.30 + act)
            ang_t = -0.58 + 0.24 * math.cos(st["phase"] * 0.30 + act)

        cm, sm = np.float32(math.cos(ang_m)), np.float32(math.sin(ang_m))
        ct, st_a = np.float32(math.cos(ang_t)), np.float32(math.sin(ang_t))
        # Mustard chassis wedged diagonally from left-bottom up across the front face & right-top
        mx = (px + np.float32(0.18 - jolt)) * cm + (py + np.float32(0.05)) * sm
        my = -(px + np.float32(0.18 - jolt)) * sm + (py + np.float32(0.05)) * cm
        m_car = np.clip(1.0 - np.abs(my) * np.float32(2.0), 0.0, 1.0) * np.clip(1.0 - np.abs(mx) * np.float32(0.68), 0.0, 1.0)
        # Teal chassis wedged diagonally from right-bottom up across the front face & left-top
        tx = (px - np.float32(0.18 - jolt)) * ct + (py - np.float32(0.05)) * st_a
        ty = -(px - np.float32(0.18 - jolt)) * st_a + (py - np.float32(0.05)) * ct
        t_car = np.clip(1.0 - np.abs(ty) * np.float32(2.0), 0.0, 1.0) * np.clip(1.0 - np.abs(tx) * np.float32(0.68), 0.0, 1.0)

        car_gain = np.float32((0.92 + 0.45 * drive + 0.55 * lunge) * storm * alive)
        paint(rgb, c["mustard"], m_car * st["crowd_boost"] * car_gain)
        paint(rgb, c["teal"], t_car * st["crowd_boost"] * car_gain)
        # Headlight crunch flash right on the drop impact across the top-front corners
        if lunge > 0.05:
            paint(rgb, c["horn"], 0.95 * lunge * alive, st["top_l"])
            paint(rgb, c["horn"], 0.95 * lunge * alive, st["top_r"])

        # Second drop: alternating amber hazard lights on top corners (slow 2-beat pulse)
        if second:
            hz = max(0.0, math.sin(st["phase"] * math.pi * 0.5)) ** 2
            paint(rgb, c["indicator"], 0.95 * hz * storm * alive, st["top_l"])
            paint(rgb, c["indicator"], 0.95 * (1.0 - hz) * storm * alive, st["top_r"])

    # --- 4. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.38 + 0.78 * storm) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.12:
        st["snare_t"] = 0.0
        st["snare_side"] = 1 - st["snare_side"]
    else:
        st["snare_t"] += beats

    # KICK: engine jolt shooting mustard (left) and teal (right) up the posts
    if st["kick_t"] < 1.25 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.42)
        gap = np.float32(1.42 * st["kick_t"]) - st["post_y"]
        surge = np.clip(gap * np.float32(9.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.0), 0.0, 1.0)
        left_mask = (px[st["posts"]] < 0).astype(np.float32)
        paint(rgb, c["mustard"], surge * left_mask * np.float32(1.10 * go * k_env), st["posts"])
        paint(rgb, c["teal"], surge * (1.0 - left_mask) * np.float32(1.10 * go * k_env), st["posts"])

    # SNARE: BLARING CAR HORNS! Bright white-gold headlight cones blast across front & top rails
    if st["snare_t"] < 0.95 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        horn_r = np.float32(0.15 + 1.55 * st["snare_t"])
        blast = np.clip(1.0 - np.abs(np.abs(st["f_px"]) - horn_r) * np.float32(3.8), 0.0, 1.0)
        paint(rgb, c["horn"], blast * np.float32(1.10 * go * s_env), st["front_all"])
        paint(rgb, c["horn"], 0.85 * go * s_env, st["front_roof"])

    # BASS: dark purple tarmac & lower front post rumble
    if st["bass"] > 0.10 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["tarmac"], st["floor_w"] * np.float32(0.90 * b_lvl), st["floor_idx"])
        fp_h = np.clip((np.float32(0.10 + 0.65 * st["bass"]) - st["fp_y"]) * np.float32(3.8), 0.0, 1.0)
        paint(rgb, c["indicator"], fp_h * np.float32(0.45 * b_lvl), st["front_posts"])

    rgb *= s.light

    # --- 5. THE HERO: TINY HOT-PINK SCOOTER SLIPPING IN BEHIND THEM -----------------------------
    speed = (0.35 + 1.15 * storm + 0.45 * drive) * (1.5 if h.on else 1.0)
    st["scoot_x"] += beats * speed * st["scoot_dir"]
    if st["scoot_x"] > 0.95:
        st["scoot_x"], st["scoot_dir"] = 0.95, -1.0
    elif st["scoot_x"] < -0.95:
        st["scoot_x"], st["scoot_dir"] = -0.95, 1.0

    if h.note:
        st["scoot_flare"] = 1.0
    st["scoot_flare"] *= math.exp(-beats / 0.75)

    # Scooter travels along the front top rail in quiet verses (watching), then darts right into the
    # front bay & across the front face during the drop!
    sc_pow = (0.65 + 0.60 * h.level + 0.55 * st["scoot_flare"]) * max(alive, 0.22) * s.hero_light
    sc_w = np.float32(1.0 / (0.14 + 0.12 * st["scoot_flare"] + 0.08 * h.level))
    if storm < 0.45:
        # Watching from top front rail with a bright pink trail
        sc = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(st["scoot_x"])) * sc_w, 0.0, 1.0)
        paint(rgb, c["scooter"], sc * np.float32(sc_pow), st["front_roof"])
    else:
        # Slips right into the front bay (bottom front rail) AND zips up/across the front face!
        sc_bot = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(st["scoot_x"])) * sc_w, 0.0, 1.0)
        paint(rgb, c["scooter"], sc_bot * np.float32(sc_pow * 1.15), st["front_floor"])
        # Vertical pink zip stripe on the front face when the vocal hook hits
        if st["scoot_flare"] > 0.08 or h.level > 0.35:
            sc_f = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["scoot_x"])) * np.float32(6.5), 0.0, 1.0)
            paint(rgb, c["scooter"], sc_f * np.float32(sc_pow * 0.72), st["front_all"])
        # Second drop: a twin pink scooter races the opposite way along the front roof!
        if second:
            st["scoot2_x"] = -st["scoot_x"]
            sc2 = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(st["scoot2_x"])) * sc_w, 0.0, 1.0)
            paint(rgb, c["scooter"], sc2 * np.float32(sc_pow * 0.95), st["front_roof"])
