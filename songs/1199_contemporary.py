"""A white room, one tube, a guard: a cool-white fluorescent strip leans at a slowly increasing slant across
the gallery frame while a uniform-indigo guard paces back and forth across the front in even steps,
pausing to look at it. Each lap the strip tilts a degree further. On the drop the tube steps off the wall
and stalks the cube in stiff 90-degree right angles along the floor, posts and roof while the guard
stands frozen dead still in the front-left corner, being looked at. Surgical kicks step fluorescent bars
up the front posts, snares crack high-voltage acid-lime ballast flashes, and Mefjus's modulating neuro
bass sweeps icy reflections across the gallery floor."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Contemporary", "artist": "Mefjus, Icicle", "bpm": 172.0, "seconds": 346}
SWATCHES = {
    "tube": "#ebf7ff",
    "ballast": "#38d4ff",
    "gallery": "#68788c",
    "guard": "#3a4cff",
    "buzz": "#b8ff30",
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

    # The frozen guard's corner: front-left post (px < -0.65, pz > 0.65)
    guard_post = np.flatnonzero(at.post & (px < -0.65) & (pz > 0.65))
    right_post = np.flatnonzero(at.post & (px > 0.65) & (pz > 0.65))

    # 4 stiff 90-degree L-shaped stalking segments on the cube for the drop!
    # Each is a sharp right-angle pair (e.g. front_floor + right_post, front_roof + right_post, etc.)
    l_segs = (
        np.flatnonzero((front & floor) | (at.post & (px > 0.65) & (pz > 0.65))),
        np.flatnonzero((front & roof) | (at.post & (px > 0.65) & (pz > 0.65))),
        np.flatnonzero((front & roof) | ((~front) & (~back) & roof & (px > 0.65))),
        np.flatnonzero((front & floor) | ((~front) & (~back) & floor & (px > 0.65))),
    )

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "guard_post": guard_post,
        "right_post": right_post,
        "l_segs": l_segs,
        "phase": 0.0,
        "stalk_t": 9.0,
        "stalk_idx": 0,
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
        st["stalk_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["stalk_t"] = 0.0
    st["stalk_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    stalking = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - stalking
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: LEANING FLUORESCENT TUBE & EVEN-STEPPED PACING GUARD -----------------
    if calm > 0.03:
        # Subtle sterile white gallery room corners
        paint(rgb, c["gallery"], 0.26 * vis * calm * narrow, st["front_corners"])

        # Single cool-white fluorescent strip leaning at a slowly increasing slant on the right side!
        # Each lap it leans a degree more (from 0.15 rad up to 0.78 rad before the drop!)
        slant = 0.72 if pre_drop else (0.14 + 0.56 * min(1.0, (s.opened % 48) / 48.0))
        cs, sn = np.float32(math.cos(slant)), np.float32(math.sin(slant))
        d_tube = np.abs((f_px - np.float32(0.55)) * cs + (f_py - np.float32(0.15)) * sn)
        tube_m = np.clip(1.0 - d_tube * np.float32(5.5), 0.0, 1.0)
        paint(rgb, c["tube"], tube_m * np.float32((0.88 + 0.22 * drive) * vis * calm * narrow), st["front_all"])
        paint(rgb, c["ballast"], np.clip(1.0 - d_tube * np.float32(2.6), 0.0, 1.0) * np.float32(0.42 * vis * calm * narrow), st["front_all"])

        # Uniform-indigo guard pacing in even beat-counted steps across the front!
        step_x = -0.82 + 0.95 * (0.5 + 0.5 * math.sin(math.floor(st["phase"] * 0.5) * 0.65))
        guard_m = np.clip(1.0 - np.abs(f_px - np.float32(step_x)) * np.float32(5.5), 0.0, 1.0) * (f_py < 0.35).astype(np.float32)
        paint(rgb, c["guard"], guard_m * np.float32((0.75 + 0.20 * drive) * vis * calm * narrow), st["front_all"])

    # --- 2. THE DROP & STORM: TUBE STALKS IN STIFF RIGHT ANGLES & GUARD STANDS FROZEN STILL -----
    if stalking > 0.03:
        # Guard stands VERY STILL in the front-left corner, being looked at!
        paint(rgb, c["guard"], (0.65 + 0.25 * ear.thump) * stalking * alive, st["guard_post"])

        # Tube steps sharply from one 90-degree right-angle L-shape to the next every 2 beats!
        if ear.beat and (ear.beats % 2 == 0):
            st["stalk_idx"] = (st["stalk_idx"] + 1) % len(st["l_segs"])

        burst = math.exp(-st["stalk_t"] / 1.4) if st["stalk_t"] < 4.5 else 0.0
        t_pow = (0.95 + 0.42 * ear.thump * drive + 0.55 * burst) * stalking * alive
        seg = st["l_segs"][st["stalk_idx"]]
        paint(rgb, c["tube"], min(1.3, 1.05 * t_pow), seg)
        paint(rgb, c["ballast"], min(1.0, 0.55 * t_pow), seg)

        # Second drop (or acts 1 & 3): a SECOND fluorescent tube stalks the opposite right-angle!
        if second or act in (1, 3):
            seg2 = st["l_segs"][(st["stalk_idx"] + 2) % len(st["l_segs"])]
            paint(rgb, c["ballast"], 0.72 * t_pow, seg2)
            paint(rgb, c["tube"], 0.48 * t_pow, seg2)

        # Cold gallery floor reflection moving stiffly along side rails
        s_step = 0.25 * (int(st["phase"] * 0.5) % 4)
        s_bar = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(s_step)) * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["ballast"], s_bar * np.float32(0.75 * stalking * alive), st["side_all"])

    # --- 3. SURGICAL 1.65-LOUDNESS NEUROFUNK DRUMS & BASS (whenever s.drive is high) ------------
    go = drive * alive * (0.18 + 0.94 * stalking) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
        st["snare_y"] = (-0.50, 0.05, 0.58)[st["snare_n"] % 3]
    else:
        st["snare_t"] += beats

    # KICK: crisp cool-white fluorescent tube-step rocketing up the front posts!
    if st["kick_t"] < 1.10 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.50 * st["kick_t"]) - st["fp_y01"]
        step = np.clip(gap * np.float32(11.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c["tube"], step * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["ballast"], step * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: high-voltage fluorescent ballast-buzz (acid-lime + white) snapping horizontally!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        bar = np.clip(1.0 - np.abs(f_py - np.float32(st["snare_y"])) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["buzz"], bar * np.float32(1.05 * go * s_env), st["front_all"])
        paint(rgb, c["tube"], np.clip((bar - 0.45) * 1.9, 0.0, 1.0) * np.float32(0.95 * go * s_env), st["front_all"])
        paint(rgb, c["buzz"], 0.72 * go * s_env, st["front_corners"])

    # BASS: cold icy reflection humming along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["ballast"], 0.85 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: MEFJUS MODULATING NEURO BASS (stays on top via s.hero_light) --------------
    if h.level > 0.25 and (stalking > 0.3 or h.on):
        b_pow = (h.level - 0.15) * s.hero_light * vis * (0.35 + 0.80 * stalking)
        scan_x = np.float32((h.pitch - 0.5) * 1.6)
        beam = np.clip(1.0 - np.abs(f_px - scan_x) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["ballast"], beam * np.float32(b_pow * 0.90), st["front_all"])
        paint(rgb, c["tube"], np.clip((beam - 0.5) * 2.0, 0.0, 1.0) * np.float32(b_pow * 0.85), st["front_all"])
