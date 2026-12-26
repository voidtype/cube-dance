"""Tapping the furnace: a dark cast-iron stack fills the front frame, quiet except for a glowing clay plug
low in the front-left corner while a cold-steel drill leans onto it and chatters. Before the drop the
drill pulls back and heat shimmers. On the drop the plug bursts: white-hot liquid iron pours out in a
blazing rope, races along the floor gutters, forks at every corner, cools to bright foundry orange as it
fills horizontal mould rows up the posts, and skips welding sparks off every turn. Kicks pump fresh
white-hot surges from the tap-hole, snares shower sparks off the corners, and later drops tap both front
corners at once."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tap Ho", "artist": "TC", "bpm": 172.0, "seconds": 275}
SWATCHES = {
    "stack": "#403740",
    "plug": "#ff3808",
    "drill": "#9ed4ff",
    "whitehot": "#fffce8",
    "molten": "#ff7a08",
    "spark": "#ffe652",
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
    front = pz > 0.58
    back = pz < -0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    side_floor = np.flatnonzero((~front) & floor)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Distance from the tap-hole plug at front-bottom-left (-1, -1, +1)
    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    tap_d = np.hypot(f_px + 1.0, f_py + 1.0).astype(np.float32)
    # Distance from mirror tap-hole at front-bottom-right (+1, -1, +1) for later drops
    tap_d2 = np.hypot(f_px - 1.0, f_py + 1.0).astype(np.float32)

    # Diagonal drill leaning from (+0.3, -0.1) down into the tap-hole (-1.0, -1.0)
    drill_d = np.abs((f_px + 1.0) * np.float32(0.56) - (f_py + 1.0) * np.float32(0.82))
    drill_mask = (np.clip(1.0 - drill_d * np.float32(6.0), 0.0, 1.0) * (f_px < 0.45) * (f_py < 0.15)).astype(np.float32)

    # Horizontal pig-iron mould rows stacked up ALL 4 posts (front brightest, back/sides glowing orange!)
    p_y01 = ((py[posts] + 1.0) * 0.5).astype(np.float32)
    p_front = np.where(pz[posts] > 0.55, 1.15, 0.55).astype(np.float32)
    mould_rows = (np.sin(p_y01 * np.float32(24.0)) > -0.15).astype(np.float32)
    fp_y01 = ((py[front_posts] + 1.0) * 0.5).astype(np.float32)

    return {
        "hero": Hero("lead", 350, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": np.ascontiguousarray(at.grain[front_all]),
        "tap_d": tap_d,
        "tap_d2": tap_d2,
        "drill_mask": drill_mask,
        "side_floor": side_floor,
        "sf_z01": ((pz[side_floor] + 1.0) * 0.5).astype(np.float32),
        "posts": posts,
        "p_y01": p_y01,
        "p_front": p_front,
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "mould_rows": mould_rows,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x01": ((px[front_floor] + 1.0) * 0.5).astype(np.float32),
        "front_roof": front_roof,
        "phase": 0.0,
        "pour_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "lead_t": 9.0,
        "lead_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["pour_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["pour_t"] = 0.0
    st["pour_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    pouring = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - pouring
    vis = max(alive, 0.20)

    # --- 1. QUIET / BUILD: DARK FURNACE STACK, GLOWING CLAY PLUG & CHATTERING DRILL -------------
    if calm > 0.03:
        # Dark looming cast-iron stack along the front posts & top chimney
        paint(rgb, c["stack"], 0.42 * vis * calm * narrow, st["front_posts"])
        paint(rgb, c["stack"], 0.30 * vis * calm * narrow, st["front_roof"])

        # Glowing clay tap-hole plug low in the front-bottom-left corner!
        shimmer = 0.78 + 0.22 * math.sin(st["phase"] * 2.1)
        plug_rim = np.clip(1.0 - np.abs(st["tap_d"] - np.float32(0.36)) * np.float32(3.6), 0.0, 1.0)
        plug_core = np.clip(1.0 - st["tap_d"] * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["plug"], (plug_rim + plug_core * np.float32(0.60)) * np.float32(0.95 * shimmer * vis * calm * narrow), st["front_all"])

        # Long steel drill leaning onto the plug: chatter, chatter, stop! (steps back in pre_drop)
        if not pre_drop:
            chatter = 0.35 + 0.65 * (1.0 if (int(st["phase"] * 2.0) % 4 != 3) else 0.0)
            paint(rgb, c["drill"], st["drill_mask"] * np.float32(0.75 * chatter * vis * calm), st["front_all"])

    # --- 2. THE DROP & STORM: WHITE-HOT IRON POURING THROUGH GUTTERS & MOULD ROWS ---------------
    if pouring > 0.03:
        burst = math.exp(-st["pour_t"] / 1.5) if st["pour_t"] < 4.5 else 0.0
        p_pow = (0.95 + 0.42 * ear.thump * drive + 0.55 * burst) * pouring * alive

        # Molten iron rope racing along the front floor gutter from left (0) to right (1)!
        flow_front = min(1.0, st["pour_t"] * 0.75) if st["pour_t"] < 1.5 else 1.0
        in_gutter = (st["ff_x01"] <= flow_front + 0.08).astype(np.float32)
        heat = np.clip(1.0 - st["ff_x01"] * np.float32(0.85), 0.15, 1.0)
        paint(rgb, c["whitehot"], in_gutter * (heat ** 2) * np.float32(1.20 * p_pow), st["front_floor"])
        paint(rgb, c["molten"], in_gutter * np.float32(1.00 * p_pow), st["front_floor"])

        # Forks at every corner into the side & back floor gutters!
        side_flow = (st["phase"] * 0.48) % 1.0
        s_iron = np.clip(1.0 - np.abs(st["sf_z01"] - np.float32(1.0 - side_flow)) * np.float32(2.0), 0.0, 1.0)
        paint(rgb, c["molten"], (np.float32(0.35) + s_iron * np.float32(0.85)) * np.float32(p_pow), st["side_floor"])
        paint(rgb, c["whitehot"], np.clip((s_iron - 0.50) * 2.0, 0.0, 1.0) * np.float32(0.85 * p_pow), st["side_floor"])

        # Fills the cast-iron pig moulds in glowing horizontal rows up ALL 4 posts!
        fill_h = 0.58 + 0.42 * (0.5 + 0.5 * math.sin(st["phase"] * 0.35 + act))
        filled_m = st["mould_rows"] * np.clip((np.float32(fill_h) - st["p_y01"]) * np.float32(5.5), 0.0, 1.0) * st["p_front"]
        paint(rgb, c["molten"], filled_m * np.float32(1.00 * p_pow), st["posts"])
        paint(rgb, c["plug"], filled_m * np.float32(0.48 * p_pow), st["posts"])
        # Rising foundry heat-glow along the front top cornice
        paint(rgb, c["plug"], 0.48 * p_pow, st["front_roof"])

        # Blazing white-hot tap-hole mouth at bottom-left (and bottom-right on 2nd+ drops!)
        mouth = np.clip(1.0 - st["tap_d"] * np.float32(2.0), 0.0, 1.0)
        if second:
            mouth = np.maximum(mouth, np.clip(1.0 - st["tap_d2"] * np.float32(2.0), 0.0, 1.0))
        paint(rgb, c["whitehot"], mouth * np.float32(1.25 * p_pow), st["front_all"])

    # --- 3. RELENTLESS TC JUMP-UP DRUMS & BASS (whenever s.drive is high) -----------------------
    go = drive * alive * (0.18 + 0.94 * pouring) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: white-hot molten surge rocketing up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["molten"] if pouring > 0.4 else c["plug"], surge * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["whitehot"], surge * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: bright golden welding sparks skipping off all 4 front corners & top rail!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["spark"], 0.98 * go * s_env, st["front_corners"])
        sparks = (st["f_grain"] > 0.58).astype(np.float32) * (st["f_py"] > 0.15).astype(np.float32)
        paint(rgb, c["spark"], sparks * np.float32(1.10 * go * s_env), st["front_all"])

    # BASS: deep furnace-orange molten rumble along the front floor gutter
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["plug"], 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: TC'S SCREECHY TAP HO HOOK (stays on top via s.hero_light) -----------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.18):
        l_env = math.exp(-st["lead_t"] / 0.46) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        jet = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["lead_x"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["spark"] if pouring > 0.4 else c["drill"], jet * np.float32(l_env * 0.92), st["front_all"])
        paint(rgb, c["whitehot"], np.clip((jet - 0.5) * 2.0, 0.0, 1.0) * np.float32(l_env * 0.75), st["front_all"])
