"""The rope between the farmhouse and the barn in a whiteout: everything is the same blank milky grey,
no up, no down, with faint false lamps that glimmer where there's no door. One taut mustard line
crosses the frame at hand height, and a small warm glove goes along it, grip, slide, grip, whatever
the eyes say. The voice brings out more false lamps. At the drop the wind takes the snow and the
floor with it, the whole grey world tilts and spins, and the line alone doesn't move."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Overrule My Senses",
    "artist": "Symptom, Ella",
    "bpm": 174.0,
    "seconds": 359,
}
SWATCHES = {
    "whiteout": "#a2b0c0",
    "lamp": "#80daf0",
    "rope": "#f4c214",
    "glove": "#ff6624",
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

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    # The whirling snow world (front posts, front roof, and near side posts — everything EXCEPT the unmoving rope!)
    world_idx = np.flatnonzero((front & (~floor)) | (at.post & (pz <= 0.62) & (pz > -0.35)))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    wx = np.ascontiguousarray(px[world_idx])
    wy = np.ascontiguousarray(py[world_idx])
    w_front = np.where(pz[world_idx] > 0.62, 1.15, 0.58).astype(np.float32)
    w_ang = np.ascontiguousarray(np.arctan2(wy, wx).astype(np.float32))
    w_lamps = (at.grain[world_idx] > 0.72).astype(np.float32)
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 344, 624),
        "score": Score(),
        "world_idx": world_idx,
        "wx": wx,
        "wy": wy,
        "w_front": w_front,
        "w_ang": w_ang,
        "w_lamps": w_lamps,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "ff_x": ff_x,
        "phase": 0.0,
        "spin": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["spin"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    blizzard = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - blizzard
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    # Spin accelerates dramatically when the drop wind takes the whole grey world with it!
    st["spin"] += dt * (0.35 + 3.2 * blizzard + 1.1 * drive * blizzard)
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. THE UNMOVING TAUT MUSTARD LIFELINE & WARM GLOVE (grip, slide, grip!) ---------------
    # Whatever the eyes say, the taut mustard line across front_floor NEVER moves!
    rope_lvl = (0.72 + 0.28 * blizzard) * vis * narrow
    paint(rgb, c["rope"], rope_lvl, st["front_floor"])

    # Warm glove goes along the rope: grip (hold), slide (advance), grip!
    cyc16 = st["phase"] % 16.0
    step_i = int(cyc16 // 2.0)
    u2 = (cyc16 % 2.0) / 2.0
    # Holds firm for first half of every 2-beat step, then slides smoothly forward!
    slide = float(np.clip((u2 - 0.45) / 0.55, 0.0, 1.0))
    pos_u = (step_i + slide) / 8.0
    gx = -0.86 + 1.72 * pos_u
    grip_pulse = 1.18 if u2 < 0.45 else 0.88
    glove_m = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(gx)) / np.float32(0.24), 0.0, 1.0)
    paint(rgb, c["glove"], glove_m * np.float32(1.25 * grip_pulse * vis * narrow), st["front_floor"])

    # --- 2. QUIET / VERSES: BLANK MILKY GREY WHITEOUT + FAINT FALSE LAMPS ON THE VOICE ---------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Patchy blank milky-grey whiteout drifting slowly (no up, no down)
        drift = np.clip(np.sin(st["wy"] * np.float32(3.5) + st["wx"] * np.float32(2.5) - np.float32(st["spin"])) * np.float32(0.55) + np.float32(0.42), 0.0, 1.0)
        paint(rgb, c["whiteout"], drift * st["w_front"] * np.float32((0.40 + 0.16 * drive) * sc), st["world_idx"])

        # Faint false lamps glimmering where there's no door (voice brings out more!)
        lamp_w = np.float32(0.45) + np.float32(0.55) * np.sin(st["w_ang"] * np.float32(5.0) + np.float32(st["phase"] * 0.7))
        paint(rgb, c["lamp"], st["w_lamps"] * lamp_w * st["w_front"] * np.float32((0.35 + 0.85 * h.level) * sc), st["world_idx"])

    # --- 3. THE DROP: WHOLE GREY WORLD TILTS & SPINS WHILE THE MUSTARD LINE ALONE HOLDS STILL! -
    if blizzard > 0.03:
        # Rotating whiteout blizzard vortex spinning violently around the unmoving mustard rope!
        ca = np.float32(math.cos(st["spin"]))
        sa = np.float32(math.sin(st["spin"]))
        rot_coord = st["wx"] * ca + st["wy"] * sa
        vortex = np.clip(np.sin(rot_coord * np.float32(6.5) - np.float32(st["phase"] * 1.8)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        b_pow = (0.85 + 0.34 * drive + 0.30 * bass) * blizzard * vis
        paint(rgb, c["whiteout"], vortex * st["w_front"] * np.float32(b_pow), st["world_idx"])

        # Swirling phantom false lamps flashing through the spinning blizzard!
        l_spin = np.clip(np.sin(st["w_ang"] * np.float32(3.0) - np.float32(st["spin"] * 1.6)) * np.float32(0.7) + np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["lamp"], st["w_lamps"] * l_spin * st["w_front"] * np.float32((0.88 + 0.45 * h.level) * blizzard * vis), st["world_idx"])

    # --- 4. 174 BPM SYMPTOM DRUMS & SUB --------------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * blizzard) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["glove"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["lamp"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["whiteout"], 0.50 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 5. HERO LEAD (Ella's haunting vocal): rides on top via s.hero_light -------------------
    if h.level > 0.22 and (blizzard > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * blizzard)
        paint(rgb, c["lamp"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["rope"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
