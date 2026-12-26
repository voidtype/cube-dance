"""A bright seaside terrace under a coal-black mood: coral, mint and primrose housefronts stand across the
front face while coal-black blinds pull down from the roof, one house at every sitar figure, with one
stubborn blind always creeping back up. Right before the drop every blind slams shut to full black; then
the drop ignites only the razor-thin burning crimson and molten-orange inner cracks around the locked
front shutters, hammered by kick post-slams, ripping white-hot Venetian blind slats on the snare, and
smouldering sub-bass thresholds. On later drops a trapped flash of seaside mint or primrose fights
through a burning red shutter before being painted black again."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Paint It Black", "artist": "Sigma", "bpm": 175.0, "seconds": 301}
SWATCHES = {
    "coral": "#ff6357",
    "mint": "#40ebb0",
    "primrose": "#ffe04d",
    "crimson": "#ff1108",
    "ember": "#ff6a00",
    "whitehot": "#ffe4cc",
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
    front = pz > 0.65
    roof = py > 0.85
    floor = py < -0.85
    front_all = np.flatnonzero(front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)

    # 3 distinct seaside housefront bays on the FRONT face only (back stays dark night sky!)
    # Left post+bay = coral, centre top/bottom terrace = mint, right post+bay = primrose
    bays = []
    bay_defs = [
        (front & (px < -0.35), "coral"),
        (front & (px >= -0.35) & (px <= 0.35), "mint"),
        (front & (px > 0.35), "primrose"),
    ]
    for mask, col in bay_defs:
        idx = np.flatnonzero(mask)
        from_top = ((1.0 - py[idx]) * 0.5).astype(np.float32)
        bays.append((idx, from_top, col))

    # Razor-thin INNER crack lining the coal-black front doorway (only inner strips of front edges!)
    # Each truss beam spans ~0.85..1.00 in normalized coords, so <0.91 picks just the inner facing strip!
    inner_edge = front & (~at.corner) & (
        (at.post & (np.abs(px) < 0.915))
        | ((~at.post) & (np.abs(py) < 0.915))
    )
    # Fallback in case truss strip threshold is slightly different: ensure crisp ~10-14% of cube
    if np.count_nonzero(inner_edge) < 400:
        inner_edge = front & (~at.corner) & (pz < 0.92)
    inner_crack = np.flatnonzero(inner_edge)
    ic_y = np.ascontiguousarray(py[inner_crack])
    ic_x = np.ascontiguousarray(px[inner_crack])

    # Thin outer corner seams on the back-top/side just for subtle 3D depth (~4% of cube)
    back_seam = np.flatnonzero((pz < -0.75) & roof & (py < 0.92))

    return {
        "hero": Hero("lead", 300, 1250),
        "score": Score(),
        "bays": bays,
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "inner_crack": inner_crack,
        "ic_x": ic_x,
        "ic_y": ic_y,
        "back_seam": back_seam,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "front_posts": front_posts,
        "fp_y": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "blinds": np.array([0.10, 0.06, 0.14], np.float32),
        "rebel": 1,
        "next_bay": 0,
        "phase": 0.0,
        "drop_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_y": 0.0,
        "snare_n": 0,
        "bass": 0.0,
        "door_t": 9.0,
        "door_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["drop_t"] = st["kick_t"] = st["snare_t"] = st["door_t"] = 9.0
        st["blinds"][:] = [0.10, 0.06, 0.14]

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["drop_t"] = 0.0
        st["blinds"][:] = 1.0
    st["drop_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Pre-drop blackout: blinds slam down over the last 8 beats!
    pre_drop = s.togo < 8.0 and s.since > 8.0
    if pre_drop:
        close_goal = float(np.clip(1.0 - (s.togo - 1.2) / 6.8, 0.0, 1.0))
        st["blinds"] = np.maximum(st["blinds"], close_goal).astype(np.float32)

    # --- 1. QUIET / VERSES: FRONT SEASIDE TERRACE WITH PULLING BLACK BLINDS ---------------------
    calm = 1.0 - storm
    if calm > 0.02:
        if h.note and not pre_drop:
            b = st["next_bay"] % 3
            st["next_bay"] += 1
            st["blinds"][b] = min(1.0, st["blinds"][b] + 0.32)
            if st["blinds"].mean() > 0.80 and s.togo > 12.0:
                st["blinds"] *= 0.30
                st["rebel"] = (st["rebel"] + 1) % 3
        if not pre_drop:
            reb = st["rebel"]
            st["blinds"][reb] = max(0.08, st["blinds"][reb] - beats * 0.08)

        terrace_gain = (0.48 + 0.18 * drive) * alive * calm
        for k, (idx, from_top, col) in enumerate(st["bays"]):
            bl = float(st["blinds"][k])
            open_mask = np.clip((from_top - bl) * 14.0, 0.0, 1.0)
            paint(rgb, c[col], open_mask * np.float32(terrace_gain), idx)
            if 0.06 < bl < 0.98:
                hem = np.clip(1.0 - np.abs(from_top - bl) * 20.0, 0.0, 1.0)
                paint(rgb, c["ember"], hem * np.float32(0.55 * alive * calm), idx)

    # --- 2. THE DROP & STORM: COAL-BLACK SHUTTERS WITH RAZOR-THIN BURNING CRIMSON CRACKS --------
    if storm > 0.04:
        surge_d = math.exp(-st["drop_t"] / 1.5) if st["drop_t"] < 4.5 else 0.0
        throb = 0.85 + 0.40 * ear.thump * drive + 0.55 * surge_d
        # Razor-thin inner doorway outline burns hot crimson + molten orange
        paint(rgb, c["crimson"], min(1.3, 1.05 * throb) * storm * alive, st["inner_crack"])
        # Travelling hot-spot along the burning inner crack
        hot = np.clip(np.sin(st["ic_y"] * 3.0 - st["phase"] * 0.9 + st["ic_x"] * 2.0), 0.0, 1.0)
        paint(rgb, c["ember"], hot * np.float32(0.85 * throb * storm * alive), st["inner_crack"])
        # Subtle back roof seam for 3D depth
        paint(rgb, c["crimson"], 0.42 * throb * storm * alive, st["back_seam"])

        # Second/third drop: in act 1 & 3, a trapped flash of seaside mint/primrose fights through a slit
        if second and act in (1, 3):
            rebel_col = "mint" if act == 1 else "primrose"
            rebel_idx, from_top, _ = st["bays"][1 if act == 1 else 0]
            slit = np.clip(1.0 - np.abs(from_top - (0.50 + 0.20 * math.sin(st["phase"] * 0.45))) * 7.5, 0.0, 1.0)
            paint(rgb, c[rebel_col], slit * np.float32(0.85 * storm * alive), rebel_idx)

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.18 + 0.95 * storm) * (0.30 if pre_drop else 1.0)
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
        st["snare_n"] += 1
        st["snare_y"] = (-0.52, 0.05, 0.56)[st["snare_n"] % 3]
    else:
        st["snare_t"] += beats

    # KICK: heavy crimson shockwaves hammering up the front shutter posts + burning front corners
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.38)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y"]
        hammer = np.clip(gap * np.float32(11.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c["crimson"], hammer * np.float32(1.20 * go * k_env), st["front_posts"])
        paint(rgb, c["ember"], hammer * np.float32(0.65 * go * k_env), st["front_posts"])
        paint(rgb, c["ember"], 0.85 * go * k_env, st["front_corners"])

    # SNARE: blinding white-hot Venetian blind slat ripping horizontally across the front face!
    if st["snare_t"] < 0.85 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        slat = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["snare_y"])) * np.float32(7.0), 0.0, 1.0)
        paint(rgb, c["ember"], slat * np.float32(1.15 * go * s_env), st["front_all"])
        paint(rgb, c["whitehot"], np.clip((slat - 0.45) * 1.9, 0.0, 1.0) * np.float32(0.95 * go * s_env), st["front_all"])
        paint(rgb, c["crimson"], 0.72 * go * s_env, st["front_roof"])

    # BASS: smouldering furnace threshold along the front floor sill & lower front posts
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["crimson"], 0.92 * b_lvl, st["front_floor"])
        fp_h = np.clip((np.float32(0.08 + 0.58 * st["bass"]) - st["fp_y"]) * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["ember"], fp_h * np.float32(0.70 * b_lvl), st["front_posts"])

    rgb *= s.light

    # --- 4. THE HERO: SITAR / LEAD RIFF (stays on top via s.hero_light) -------------------------
    if h.note:
        st["door_t"] = 0.0
        st["door_x"] = (h.pitch - 0.5) * 1.5
    st["door_t"] += beats

    if st["door_t"] < 1.6 and (h.held > 0.05 or h.level > 0.18):
        d_env = math.exp(-st["door_t"] / 0.50) * (0.55 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        if storm < 0.45:
            cord = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["door_x"])) * np.float32(6.5), 0.0, 1.0)
            paint(rgb, c["primrose"], cord * np.float32(d_env * 0.75), st["front_all"])
        else:
            crack = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["door_x"])) * np.float32(5.5), 0.0, 1.0)
            paint(rgb, c["ember"], crack * np.float32(d_env * 1.05), st["front_all"])
            paint(rgb, c["whitehot"], np.clip((crack - 0.5) * 2.0, 0.0, 1.0) * np.float32(d_env * 0.85), st["front_all"])
