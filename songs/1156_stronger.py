"""The showman under the paving stone: a bristle of steel-bright nail points lines the front floor while
heavy slabs of chalk, granite and basalt stack up the front posts, sinking and rising with his slow
breath. Before the drop the sledgehammer rises to the top centre and waits. On the drop it strikes down
the middle, splitting the stone stack so both halves roll off the sides while the breath underneath
surges all the way up to the roof in blazing ember orange and warm gold. Kicks pump ember breath up the
front posts, snares crack white-gold hammer impacts outward from centre, sub-bass heats the nail bed,
and the vocal hero lifts bright ember crests across the front."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stronger", "artist": "Sigma", "bpm": 175.0, "seconds": 324}
SWATCHES = {
    "steel": "#d4eeff",
    "chalk": "#e6e2d5",
    "granite": "#8c9ba8",
    "basalt": "#4c566b",
    "hammer": "#fff4cc",
    "ember": "#ff5508",
    "gold": "#ffa820",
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

    # Sharp bristle of steel nail points along the front floor!
    ff_x = np.ascontiguousarray(px[front_floor])
    nails = (np.sin(ff_x * 28.0) > 0.30).astype(np.float32)

    # Poised sledgehammer head at top-centre of front roof
    fr_x = np.ascontiguousarray(px[front_roof])
    hammer_head = np.clip(1.0 - np.abs(fr_x) * 3.8, 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("voice", 350, 1200),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "f_y01": ((py[front_all] + 1.0) * 0.5).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "nails": nails,
        "front_roof": front_roof,
        "hammer_head": hammer_head,
        "phase": 0.0,
        "split_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vox_t": 9.0,
        "vox_y": 0.2,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["split_t"] = st["kick_t"] = st["snare_t"] = st["vox_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["split_t"] = 0.0
    st["split_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    shattered = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - shattered
    vis = max(alive, 0.20)

    # --- 1. THE BED OF STEEL NAILS (always glints along the front floor!) -----------------------
    nail_lvl = (0.65 + 0.35 * shattered + 0.25 * ear.thump * drive) * vis * narrow
    paint(rgb, c["steel"], st["nails"] * np.float32(nail_lvl), st["front_floor"])

    # --- 2. QUIET / BUILD: STACKING CHALK, GRANITE & BASALT + POISED HAMMER ---------------------
    if calm > 0.03:
        # Slow heavy breathing motion: pile sinks an inch and rises again with his breath
        breath = 0.07 * math.sin(st["phase"] * 0.45) + 0.05 * h.level
        fp_y = st["fp_y01"]
        # Three distinct mineral stone layers stacked on the front posts (chalk -> granite -> basalt)
        stack_h = min(0.82, 0.32 + 0.014 * s.opened)
        l_chalk = np.clip(1.0 - np.abs(fp_y - np.float32(0.18 + breath)) * np.float32(6.5), 0.0, 1.0)
        l_gran = np.clip(1.0 - np.abs(fp_y - np.float32(0.42 + breath)) * np.float32(6.5), 0.0, 1.0) * float(stack_h > 0.40)
        l_bas = np.clip(1.0 - np.abs(fp_y - np.float32(0.66 + breath)) * np.float32(6.5), 0.0, 1.0) * float(stack_h > 0.62)

        st_gain = np.float32((0.68 + 0.22 * drive) * vis * calm * narrow)
        paint(rgb, c["chalk"], l_chalk * st_gain, st["front_posts"])
        paint(rgb, c["granite"], l_gran * st_gain, st["front_posts"])
        paint(rgb, c["basalt"], l_bas * (st_gain * np.float32(1.15)), st["front_posts"])

        # As the drop approaches, the hammer goes up to the top-centre and WAITS!
        if pre_drop or s.opened >= 16:
            h_glow = (0.95 if pre_drop else 0.42) * vis * calm * (0.45 + 0.55 * narrow)
            paint(rgb, c["hammer"], st["hammer_head"] * np.float32(h_glow), st["front_roof"])

    # --- 3. THE DROP & STORM: STONE SPLITS OFF BOTH SIDES + EMBER BREATH RISES TO ROOF ----------
    if shattered > 0.03:
        # Right on the drop (split_t < 3.0): broken stone halves roll off backward along the side rails!
        if st["split_t"] < 3.5:
            roll_z = 1.0 - min(1.0, st["split_t"] / 2.6)
            stone_half = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(roll_z)) * np.float32(5.5), 0.0, 1.0)
            fade_s = max(0.0, 1.0 - st["split_t"] / 3.5)
            paint(rgb, c["chalk"], stone_half * np.float32(0.95 * fade_s * alive), st["side_all"])
            paint(rgb, c["granite"], stone_half * np.float32(0.65 * fade_s * alive), st["side_all"])

        # Triumphant EMBER-ORANGE breath lifting right up from the floor to the roof!
        burst = math.exp(-st["split_t"] / 1.5) if st["split_t"] < 4.5 else 0.0
        # Rising buoyant heat-wave travelling upward continuously across the front posts & roof
        rise_y = (st["phase"] * 0.45) % 1.0
        plume = np.clip(1.0 - np.abs(st["fp_y01"] - np.float32(rise_y)) * np.float32(2.0), 0.0, 1.0)
        # Roof crowns with blazing ember orange & gold ("lifts right up to the roof in ember orange")
        breath_pow = (0.88 + 0.38 * ear.thump * drive + 0.55 * burst) * shattered * alive
        paint(rgb, c["ember"], (np.float32(0.45) + plume * np.float32(0.85)) * np.float32(breath_pow), st["front_posts"])
        paint(rgb, c["gold"], plume * np.float32(0.65 * breath_pow), st["front_posts"])
        paint(rgb, c["ember"], min(1.3, 1.05 * breath_pow), st["front_roof"])
        paint(rgb, c["gold"], min(1.0, 0.55 * breath_pow * (0.5 + 0.5 * ear.thump)), st["front_roof"])

        # Subtle glowing ember trail along the side rails on 2nd drop or acts 1 & 3
        if second or act in (1, 3):
            s_wave = np.clip(np.sin(st["s_z01"] * np.float32(9.0) - np.float32(st["phase"] * 1.4)), 0.0, 1.0)
            paint(rgb, c["ember"], s_wave * np.float32(0.58 * shattered * alive), st["side_all"])

    # --- 4. FULL-POWER 1.51-LOUDNESS DNB DRUMS & BASS (whenever s.drive is high) ----------------
    go = drive * alive * (0.20 + 0.92 * shattered) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: huge ember-orange breath surge launching from the nail bed up the front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        surge = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["ember"] if shattered > 0.4 else c["chalk"], surge * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["gold"] if shattered > 0.4 else c["steel"], surge * np.float32(0.60 * go * k_env), st["front_posts"])

    # SNARE: sledgehammer IMPACT splitting outward from x=0 across the front face & corners!
    if st["snare_t"] < 0.85 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        split_x = np.float32(0.12 + 1.45 * st["snare_t"])
        crack = np.clip(1.0 - np.abs(np.abs(st["f_px"]) - split_x) * np.float32(4.5), 0.0, 1.0)
        paint(rgb, c["hammer"], crack * np.float32(1.15 * go * s_env), st["front_all"])
        paint(rgb, c["gold"], 0.78 * go * s_env, st["front_corners"])

    # BASS: red-hot bed of nails glowing along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["ember"] if shattered > 0.4 else c["granite"], 0.78 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 5. THE HERO: ANTHEMIC VOCAL BREATH CREST (stays on top via s.hero_light) ---------------
    if h.note:
        st["vox_t"] = 0.0
        st["vox_y"] = (h.pitch - 0.5) * 1.45
    st["vox_t"] += beats

    if st["vox_t"] < 1.6 and (h.held > 0.05 or h.level > 0.18):
        v_env = math.exp(-st["vox_t"] / 0.52) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        crest = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["vox_y"])) * np.float32(5.2), 0.0, 1.0)
        if shattered > 0.4:
            paint(rgb, c["gold"], crest * np.float32(v_env * 0.95), st["front_all"])
            paint(rgb, c["hammer"], np.clip((crest - 0.5) * 2.0, 0.0, 1.0) * np.float32(v_env * 0.72), st["front_all"])
        else:
            paint(rgb, c["steel"], crest * np.float32(v_env * 0.75), st["front_all"])
