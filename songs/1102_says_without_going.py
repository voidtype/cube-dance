"""A village signpost that has pointed the way for a century and never been anywhere: an oak-brown post
stands at the front-right with velvety moss creeping up from its foot and four painted-white fingers
pointing out from its head. On long chords a finger quivers toward its distant town. On the drop all four
white fingers break loose and fly around the top edges while the bare front post stands glowing pale gold,
relieved; four-on-the-floor kicks send warm gold and meadow-green pulses up the front posts, claps flash
bright wings across the top front, deep sub-bass swells the mossy floor, and synth chords sweep pale-gold
sunbeams across the front face. On later drops both front posts glow pale gold while the freed fingers
swoop all the way around the front square."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Says Without Going", "artist": "Mat Zo", "bpm": 124.0, "seconds": 449}
SWATCHES = {
    "oak": "#a6591e",
    "moss": "#49a828",
    "finger": "#f7f4e8",
    "gold": "#ffe47a",
    "meadow": "#92e043",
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
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    roof_all = np.flatnonzero(roof)
    floor_all = np.flatnonzero(floor)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)

    # The main signpost: front-right post (px > 0.65, pz > 0.65) and companion front-left post
    sign_post = np.flatnonzero(at.post & (px > 0.65) & (pz > 0.65))
    left_post = np.flatnonzero(at.post & (px < -0.65) & (pz > 0.65))
    sp_y01 = ((py[sign_post] + 1.0) * 0.5).astype(np.float32)
    lp_y01 = ((py[left_post] + 1.0) * 0.5).astype(np.float32)

    # Four signpost fingers radiating from the top-front-right head (x=+1, y=+1, z=+1) and top-front-left
    # Roof perimeter angle 0..1 around the top square so fingers can fly seamlessly around the top edges!
    roof_ang = (np.arctan2(pz[roof_all], px[roof_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)
    # Front square perimeter angle 0..1 for 2nd/3rd drop full front-face swoop!
    front_ang = (np.arctan2(py[front_all], px[front_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)

    # Distance from the signpost head (+1, +1, +1) along the roof edges for perched fingers
    head_d = np.sqrt((px[roof_all] - 1.0) ** 2 + (pz[roof_all] - 1.0) ** 2).astype(np.float32)
    # Two fingers pointing off the front-right head (-x along front roof, -z along right roof)
    # Plus two companion fingers on the front-left head so the front top looks balanced
    f_fr_x = np.flatnonzero(roof & front & (px > 0.15))
    f_fr_z = np.flatnonzero(roof & (px > 0.75) & (pz > 0.15))
    f_fl_x = np.flatnonzero(roof & front & (px < -0.15))
    f_fl_z = np.flatnonzero(roof & (px < -0.75) & (pz > 0.15))
    fingers = (f_fr_x, f_fr_z, f_fl_x, f_fl_z)

    return {
        "hero": Hero("stab", 280, 1400),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "front_ang": front_ang,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "roof_all": roof_all,
        "roof_ang": roof_ang,
        "roof_front": (pz[roof_all] > 0.55).astype(np.float32),
        "floor_all": floor_all,
        "floor_w": (0.28 + 0.72 * np.clip((pz[floor_all] + 1.0) * 0.5, 0.0, 1.0)).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "sign_post": sign_post,
        "sp_y01": sp_y01,
        "left_post": left_post,
        "lp_y01": lp_y01,
        "head_d": head_d,
        "fingers": fingers,
        "phase": 0.0,
        "free_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "quiver_idx": 0,
        "quiver_t": 9.0,
        "chord_y": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["free_t"] = st["kick_t"] = st["snare_t"] = st["quiver_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["free_t"] = 0.0
    st["free_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Hold down before the drop so the liberated pale-gold post & flying arms open wide!
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.30, 1.0)) if pre_drop else 1.0
    freed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - freed

    # --- 1. QUIET / VERSES / BREAKDOWN: OAK SIGNPOST, CREEPING MOSS & QUIVERING FINGERS ---------
    if calm > 0.03:
        # Ancient oak post standing at front-right (and faint twin shadow at front-left)
        oak_gain = (0.52 + 0.18 * drive) * alive * calm * narrow
        paint(rgb, c["oak"], oak_gain, st["sign_post"])
        paint(rgb, c["oak"], oak_gain * 0.28, st["left_post"])

        # Velvety moss slowly creeping up from the foot of the signpost & along the front grass verge
        moss_h = 0.18 + 0.38 * (0.5 + 0.5 * math.sin(st["phase"] * 0.06))
        moss_mask = np.clip((np.float32(moss_h) - st["sp_y01"]) * np.float32(6.0), 0.0, 1.0)
        paint(rgb, c["moss"], moss_mask * np.float32((0.62 + 0.20 * drive) * alive * calm * narrow), st["sign_post"])
        paint(rgb, c["moss"], (0.28 + 0.15 * ear.thump * drive) * alive * calm * narrow, st["front_floor"])

        # Four painted-white fingers perched at the head; on long chords one quivers toward its town!
        q_env = math.exp(-st["quiver_t"] / 1.2) if st["quiver_t"] < 4.0 else 0.0
        for k, f_idx in enumerate(st["fingers"]):
            base_f = 0.45 if k < 2 else 0.26
            quiv = (0.55 * q_env * (0.65 + 0.35 * math.sin(st["phase"] * 6.0))) if k == st["quiver_idx"] else 0.0
            paint(rgb, c["finger"], (base_f + quiv) * alive * calm * narrow, f_idx)

    # --- 2. THE DROP & STORM: FREED FINGERS FLYING + BARE POST GLOWING PALE GOLD, RELIEVED ------
    if freed > 0.03:
        relief = math.exp(-st["free_t"] / 1.8) if st["free_t"] < 5.0 else 0.0
        glow = 0.85 + 0.35 * ear.thump * drive + 0.55 * relief

        # The bare signpost stands there glowing PALE GOLD, relieved! (Both front posts on 2nd+ drop)
        paint(rgb, c["gold"], min(1.3, 1.10 * glow) * freed * alive, st["sign_post"])
        left_gold = (1.00 if second or act in (1, 3) else 0.58) * glow * freed * alive
        paint(rgb, c["gold"], min(1.2, left_gold), st["left_post"])

        # Four white fingers flying freely around the top edges (orbiting roof_ang 0..1)!
        orbit = (st["phase"] * 0.14) % 1.0
        r_ang = st["roof_ang"]
        arms = np.zeros(r_ang.size, np.float32)
        for k in range(4):
            pos = (orbit + k * 0.25) % 1.0
            d = np.abs(((r_ang - np.float32(pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
            arms = np.maximum(arms, np.clip(1.0 - d * np.float32(13.0), 0.0, 1.0))
        r_boost = np.float32(0.55) + np.float32(0.65) * st["roof_front"]
        paint(rgb, c["finger"], arms * r_boost * np.float32((0.95 + 0.45 * relief) * freed * alive), st["roof_all"])

        # On 2nd/3rd drop in acts 1 & 3, the freed fingers also swoop around the entire front square!
        if second and act in (1, 3):
            f_orb = (st["phase"] * 0.16) % 1.0
            f_arms = np.zeros(st["front_ang"].size, np.float32)
            for k in range(2):
                pos = (f_orb + k * 0.5) % 1.0
                d = np.abs(((st["front_ang"] - np.float32(pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
                f_arms = np.maximum(f_arms, np.clip(1.0 - d * np.float32(12.0), 0.0, 1.0))
            paint(rgb, c["finger"], f_arms * np.float32(0.95 * freed * alive), st["front_all"])

    # --- 3. FULL-POWER DRUMS & BASS (whenever s.drive is high) ----------------------------------
    go = drive * alive * (0.22 + 0.92 * freed) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK (124 BPM 4-on-the-floor): warm sunlit gold & meadow-green wave surging up the front posts
    if st["kick_t"] < 1.0 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.42 * st["kick_t"]) - st["fp_y01"]
        pulse = np.clip(gap * np.float32(10.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.1), 0.0, 1.0)
        paint(rgb, c["gold"] if freed > 0.4 else c["oak"], pulse * np.float32(1.10 * go * k_env), st["front_posts"])
        paint(rgb, c["meadow"], pulse * np.float32(0.50 * go * k_env), st["front_posts"])

    # SNARE / CLAP: crisp white-gold wing flash across the front roof & front corners
    if st["snare_t"] < 0.85 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.24)
        wing = np.clip(1.0 - np.abs(np.abs(st["f_px"]) - np.float32(0.18 + 1.15 * st["snare_t"])) * np.float32(4.5), 0.0, 1.0)
        paint(rgb, c["finger"], wing * np.float32(0.95 * go * s_env), st["front_all"])
        paint(rgb, c["gold"], 0.72 * go * s_env, st["front_corners"])

    # BASS: deep mossy meadow swelling along the floor rails & lower front posts
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["moss"], st["floor_w"] * np.float32(0.95 * b_lvl), st["floor_all"])
        fp_h = np.clip((np.float32(0.10 + 0.55 * st["bass"]) - st["fp_y01"]) * np.float32(4.0), 0.0, 1.0)
        paint(rgb, c["meadow"], fp_h * np.float32(0.62 * b_lvl), st["front_posts"])

    rgb *= s.light

    # --- 4. THE HERO: MAT ZO PROGRESSIVE CHORDS (stays on top via s.hero_light) -----------------
    if h.note:
        st["quiver_t"] = 0.0
        st["quiver_idx"] = (st["quiver_idx"] + 1) % 4
        st["chord_y"] = (h.pitch - 0.5) * 1.4
    st["quiver_t"] += beats

    if st["quiver_t"] < 2.2 and (h.held > 0.05 or h.level > 0.18):
        c_env = math.exp(-st["quiver_t"] / 0.72) * (0.52 + 0.65 * h.level) * s.hero_light * max(alive, 0.22)
        if freed > 0.4:
            # Radiant pale-gold sunbeam horizon sweeping across the front face
            ray = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["chord_y"])) * np.float32(5.2), 0.0, 1.0)
            paint(rgb, c["gold"], ray * np.float32(c_env * 0.95), st["front_all"])
            paint(rgb, c["finger"], np.clip((ray - 0.45) * 1.8, 0.0, 1.0) * np.float32(c_env * 0.65), st["front_all"])
        else:
            # Gentle quivering finger highlight on the front top rail
            paint(rgb, c["finger"], c_env * 0.55, st["fingers"][st["quiver_idx"]])
