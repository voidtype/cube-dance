"""A spotted skunk's last warning: broken white dashes stamp left, right, left, right along the front floor
edge. Ignored, the skunk rises into a handstand, fanning a great broken-white tail plume up the front-left
post while startled glints shuffle away toward the opposite side. On the drop a blinding wave of flat
acid-chartreuse and toxic-green fog blasts out of the corner across the front face and side rails,
clearing the other corners at a run. Kicks billow chartreuse waves up the front posts, snares whip crisp
white stripes across the corners and roof, and bass pools heavy toxic mist along the floor."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back Off", "artist": "Cyantific", "bpm": 174.0, "seconds": 242}
SWATCHES = {
    "stripe": "#f5f8f2",
    "stamp": "#bdd6e8",
    "acid": "#b4ff00",
    "toxic": "#3cd41a",
    "flee": "#ff66a3",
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
    left_post = np.flatnonzero(at.post & front & (px < 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])
    # Broken white spotted-skunk dashes along left post & front floor!
    lp_y01 = ((py[left_post] + 1.0) * 0.5).astype(np.float32)
    plume_dashes = (np.sin(lp_y01 * np.float32(28.0)) > -0.05).astype(np.float32)

    ff_x = np.ascontiguousarray(px[front_floor])
    paw_l = (np.clip(1.0 - np.abs(ff_x + np.float32(0.55)) * np.float32(4.2), 0.0, 1.0) * (np.sin(ff_x * np.float32(24.0)) > 0.0)).astype(np.float32)
    paw_r = (np.clip(1.0 - np.abs(ff_x + np.float32(0.15)) * np.float32(4.2), 0.0, 1.0) * (np.sin(ff_x * np.float32(24.0)) > 0.0)).astype(np.float32)

    # Distance from the skunk's spray corner (-1, -1, +1)
    spray_d = np.hypot(f_px + 1.0, f_py + 1.0).astype(np.float32)
    # Precomputed trig for churning acid fog
    fog_a = (f_px * 3.4 - f_py * 2.8).astype(np.float32)

    return {
        "hero": Hero("lead", 280, 900),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "spray_d": spray_d,
        "fog_cos": np.cos(fog_a).astype(np.float32),
        "fog_sin": np.sin(fog_a).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "left_post": left_post,
        "lp_y01": lp_y01,
        "plume_dashes": plume_dashes,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x": ff_x,
        "paw_l": paw_l,
        "paw_r": paw_r,
        "front_roof": front_roof,
        "phase": 0.0,
        "spray_t": 9.0,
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
        st["spray_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["spray_t"] = 0.0
    st["spray_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    sprayed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - sprayed
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: STAMPING LEFT-RIGHT PAWS & HANDSTAND WHITE TAIL PLUME ----------------
    if calm > 0.03:
        # Left, right, left, right paw stamping on the front floor!
        is_l = (int(st["phase"]) % 2 == 0)
        paw_g = (0.72 + 0.25 * drive) * vis * calm * narrow
        paint(rgb, c["stripe"], (st["paw_l"] if is_l else st["paw_r"]) * np.float32(paw_g), st["front_floor"])
        paint(rgb, c["stamp"], (st["paw_r"] if is_l else st["paw_l"]) * np.float32(paw_g * 0.45), st["front_floor"])

        # Ignored -> rises into a handstand, fanning a great broken-white tail plume up the front-left post!
        handstand_h = 0.96 if pre_drop else min(0.95, 0.28 + 0.025 * (s.opened % 32))
        tail = st["plume_dashes"] * np.clip((np.float32(handstand_h) - st["lp_y01"]) * np.float32(6.0), 0.0, 1.0)
        paint(rgb, c["stripe"], tail * np.float32((0.80 + 0.25 * drive) * vis * calm * narrow), st["left_post"])

        # Startled bystander shuffling away toward the right corner!
        shy_x = 0.35 + 0.55 * min(1.0, handstand_h)
        shy = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(shy_x)) * np.float32(6.5), 0.0, 1.0)
        paint(rgb, c["flee"], shy * np.float32(0.75 * vis * calm * narrow), st["front_floor"])

    # --- 2. THE DROP & STORM: FLAT ACID-CHARTREUSE FOG CLEARING ALL CORNERS AT A RUN! -----------
    if sprayed > 0.03:
        burst = math.exp(-st["spray_t"] / 1.4) if st["spray_t"] < 4.5 else 0.0
        # Expanding blast wave from (-1, -1) right on the drop!
        front_edge = min(3.0, 0.35 + 2.2 * st["spray_t"]) if st["spray_t"] < 1.5 else 3.0
        in_fog = np.clip((np.float32(front_edge) - st["spray_d"]) * np.float32(4.0), 0.0, 1.0)

        phi = st["phase"] * 1.1
        churn = np.float32(0.55) + np.float32(0.45) * (st["fog_cos"] * np.float32(math.cos(phi)) + st["fog_sin"] * np.float32(math.sin(phi)))
        f_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * sprayed * alive

        paint(rgb, c["acid"], in_fog * churn * np.float32(1.05 * f_pow), st["front_all"])
        paint(rgb, c["toxic"], in_fog * (np.float32(1.0) - churn * np.float32(0.5)) * np.float32(0.85 * f_pow), st["front_all"])

        # Fog rolling backwards down the side rails chasing the fleeing corners!
        fog_z = (st["phase"] * 0.52) % 1.0
        s_fog = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(1.0 - fog_z)) * np.float32(3.2), 0.0, 1.0)
        paint(rgb, c["acid"], s_fog * np.float32(0.92 * sprayed * alive), st["side_all"])
        if second:
            paint(rgb, c["toxic"], s_fog * np.float32(0.65 * sprayed * alive), st["side_all"])

        # Skunk's proud broken-white handstand plume still standing bold on the front-left post!
        paint(rgb, c["stripe"], st["plume_dashes"] * np.float32(0.85 * sprayed * alive), st["left_post"])

    # --- 3. FULL-POWER 1.46-LOUDNESS CYANTIFIC DRUMS & BASS (whenever s.drive is high) ----------
    go = drive * alive * (0.18 + 0.94 * sprayed) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: billowing acid-chartreuse cloud surging straight up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        billow = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["acid"] if sprayed > 0.4 else c["stripe"], billow * np.float32(1.15 * go * k_env), st["front_posts"])

    # SNARE: crisp white stripe tail-whip flashing across front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["stripe"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["acid"] if sprayed > 0.4 else c["stamp"], 0.70 * go * s_env, st["front_roof"])

    # BASS: heavy pooling toxic-green fog along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["toxic"] if sprayed > 0.4 else c["stamp"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: CYANTIFIC ELECTRO-DNB LEAD (stays on top via s.hero_light) ----------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        jet = np.clip(1.0 - np.abs(f_px - np.float32(st["lead_x"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["acid"] if sprayed > 0.4 else c["flee"], jet * np.float32(l_env * 0.90), st["front_all"])
        paint(rgb, c["stripe"], np.clip((jet - 0.5) * 2.0, 0.0, 1.0) * np.float32(l_env * 0.72), st["front_all"])
