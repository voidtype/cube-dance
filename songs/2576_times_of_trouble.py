"""Holding back the lava with fire hoses: a black crusted wall with molten orange cracks shuffles forward
from the back face toward the harbour while four ice-blue seawater jets arc back at it from the front
corners, hissing white steam where they strike. On the drop the lava wall breaks open along its whole
width and pours blazing orange and yellow magma across the front face; all four ice-blue jets swing onto
the breach in bursts of white steam while a cooled basalt-grey stone ridge climbs from the floor to dam
the glow behind it."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Times of Trouble", "artist": "Brookes Brothers, Pierre Da Silva", "bpm": 174.0, "seconds": 225}
SWATCHES = {
    "lava": "#ff4500",
    "magma": "#ffaa14",
    "hose": "#1ec8ff",
    "hiss": "#f0fcff",
    "stone": "#82909e",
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
    side_all = np.flatnonzero((~front) & (~back))
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])

    return {
        "hero": Hero("voice", 280, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_y01": ((f_py + 1.0) * 0.5).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "s_cracks": (at.grain[side_all] > 0.52).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "breach_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "aim_t": 9.0,
        "aim_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["breach_t"] = st["kick_t"] = st["snare_t"] = st["aim_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["breach_t"] = 0.0
    st["breach_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    breached = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - breached
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: CRUSTED LAVA SHUFFLING FORWARD & FOUR ICE-BLUE HOSES FROM CORNERS ----
    if calm > 0.03:
        # Four thin ice-blue seawater jets spraying from the 4 front corners back along the side rails!
        paint(rgb, c["hose"], (0.68 + 0.22 * drive) * vis * calm * narrow, st["front_corners"])

        # Advancing crusted lava wall creeping along side rails (0.0 -> 0.85)
        lava_z = 0.82 if pre_drop else min(0.80, 0.18 + 0.018 * (s.opened % 38))
        in_lava = (st["s_z01"] < lava_z).astype(np.float32) * st["s_cracks"]
        in_hose = (st["s_z01"] > lava_z + 0.05).astype(np.float32)
        hiss_pt = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(lava_z)) * np.float32(10.0), 0.0, 1.0)

        c_g = (0.68 + 0.22 * drive) * vis * calm * narrow
        paint(rgb, c["lava"], in_lava * np.float32(c_g), st["side_all"])
        paint(rgb, c["hose"], in_hose * np.float32(c_g * 0.72), st["side_all"])
        paint(rgb, c["hiss"], hiss_pt * np.float32(0.95 * vis * calm * narrow), st["side_all"])
        # Subtle grey stone harbour wall along front floor
        paint(rgb, c["stone"], 0.35 * vis * calm * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: LAVA BREAKS WIDE OPEN; HOSES SWING ONTO BREACH & STONE RIDGE CLIMBS
    if breached > 0.03:
        burst = math.exp(-st["breach_t"] / 1.5) if st["breach_t"] < 4.5 else 0.0
        b_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * breached * alive

        # Cooled basalt-grey stone ridge climbing edge by edge from the floor (0.15 -> 0.58)
        ridge_h = min(0.56, 0.16 + 0.012 * (s.since % 36))
        is_stone = np.clip((np.float32(ridge_h) - st["f_y01"]) * np.float32(6.5), 0.0, 1.0)
        is_lava = np.float32(1.0) - is_stone

        # Blazing lava & magma pouring across the upper front face above the rising grey ridge!
        paint(rgb, c["lava"], is_lava * np.float32(1.05 * b_pow), st["front_all"])
        paint(rgb, c["magma"], is_lava * np.clip((st["f_y01"] - np.float32(ridge_h + 0.15)) * np.float32(2.5), 0.0, 1.0) * np.float32(0.75 * b_pow), st["front_all"])
        paint(rgb, c["stone"], is_stone * np.float32(0.82 * breached * alive), st["front_all"])

        # All four ice-blue fire hoses swinging together onto one moving spot along the breach!
        spot_x = 0.68 * math.sin(st["phase"] * 0.45 + act)
        jet = np.clip(1.0 - np.abs(f_px - np.float32(spot_x)) * np.float32(3.6), 0.0, 1.0)
        paint(rgb, c["hose"], jet * np.float32(1.15 * b_pow), st["front_all"])
        # White steam hiss right at the ridge-lava contact line!
        contact = np.clip(1.0 - np.abs(st["f_y01"] - np.float32(ridge_h)) * np.float32(9.0), 0.0, 1.0)
        paint(rgb, c["hiss"], contact * np.float32(0.95 * b_pow), st["front_all"])

        # Side rails show the fierce orange-vs-blue clash along the harbour!
        s_wave = (st["phase"] * 0.45) % 1.0
        s_m = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(s_wave)) * np.float32(3.4), 0.0, 1.0)
        paint(rgb, c["lava"] if (act % 2 == 0) else c["hose"], s_m * np.float32(0.85 * breached * alive), st["side_all"])
        if second:
            paint(rgb, c["hiss"], np.clip((s_m - 0.55) * 2.2, 0.0, 1.0) * np.float32(0.72 * breached * alive), st["side_all"])

    # --- 3. FULL-POWER 1.34-LOUDNESS BROOKES BROTHERS DRUMS & BASS (whenever s.drive is high) ---
    go = drive * alive * (0.18 + 0.94 * breached) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: lava & ice-blue clash rocketing up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        clash = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["lava"], clash * np.float32(1.10 * go * k_env), st["front_posts"])
        paint(rgb, c["hose"], clash * np.float32(0.75 * go * k_env), st["front_posts"])

    # SNARE: exploding white steam hiss across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["hiss"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["hose"], 0.72 * go * s_env, st["front_roof"])

    # BASS: solidifying basalt-grey & molten undertone along front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["stone"], 0.75 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: SOULFUL VOCAL SWINGING THE FIRE HOSES (stays on top via s.hero_light) -----
    if h.note:
        st["aim_t"] = 0.0
        st["aim_x"] = (h.pitch - 0.5) * 1.55
    st["aim_t"] += beats

    if st["aim_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        a_env = math.exp(-st["aim_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        stream = np.clip(1.0 - np.abs(f_px - np.float32(st["aim_x"])) * np.float32(5.0), 0.0, 1.0)
        paint(rgb, c["hose"], stream * np.float32(a_env * 0.95), st["front_all"])
        paint(rgb, c["hiss"], np.clip((stream - 0.5) * 2.0, 0.0, 1.0) * np.float32(a_env * 0.80), st["front_all"])
