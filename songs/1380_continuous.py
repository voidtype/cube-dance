"""The midnight sun: one low amber ball rolls round the frame just above the floor, dips towards the
edge at each phrase end, and never goes down. Long violet post-shadows swing round opposite it like
clock hands. At the drop it finally touches, skids, throws up copper spray and carries straight on
round."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Continuous - Original Mix",
    "artist": "Mefjus",
    "bpm": 172.0,
    "seconds": 345,
}
SWATCHES = {
    "sun": "#ffae20",
    "violet": "#7430f8",
    "copper": "#ff5814",
    "glint": "#fff2c6",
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

    bottom_ring = np.flatnonzero(floor)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    br_ang = np.ascontiguousarray(at.around[bottom_ring].astype(np.float32))
    br_front = np.where(pz[bottom_ring] > 0.55, 1.25, 0.72).astype(np.float32)

    p_ang = np.ascontiguousarray(at.around[posts].astype(np.float32))
    p_y = np.ascontiguousarray(((py[posts] + 1.0) * 0.5).astype(np.float32))
    p_front = np.where(pz[posts] > 0.55, 1.25, 0.58).astype(np.float32)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_spray = (at.grain[front_posts] > 0.34).astype(np.float32)
    fr_ang = np.ascontiguousarray(at.around[front_roof].astype(np.float32))

    return {
        "hero": Hero("lead", 301, 506),
        "score": Score(),
        "bottom_ring": bottom_ring,
        "br_ang": br_ang,
        "br_front": br_front,
        "posts": posts,
        "p_ang": p_ang,
        "p_y": p_y,
        "p_front": p_front,
        "front_posts": front_posts,
        "fp_y": fp_y,
        "fp_spray": fp_spray,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "fr_ang": fr_ang,
        "front_floor": front_floor,
        "phase": 0.0,
        "sun_ang": 0.0,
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
        st["phase"] = st["sun_ang"] = st["bass"] = 0.0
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

    skid = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - skid
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    # Midnight sun rolls continuously round the frame (faster when skidding on the drop!)
    st["sun_ang"] = (st["sun_ang"] + beats * (0.055 + 0.095 * skid + 0.02 * drive)) % 1.0
    sun_a = st["sun_ang"]
    opp_a = (sun_a + 0.5) % 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # Circular distances from the rolling midnight sun & its opposite violet clock-hand shadow
    d_sun_br = np.abs(((st["br_ang"] - np.float32(sun_a) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    d_sun_p = np.abs(((st["p_ang"] - np.float32(sun_a) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    d_opp_p = np.abs(((st["p_ang"] - np.float32(opp_a) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))

    # --- 1. QUIET / VERSES: LOW AMBER SUN ROLLING ABOVE FLOOR + OPPOSITE VIOLET CLOCK SHADOWS --
    if calm > 0.03:
        sc = vis * calm * narrow
        # Dips toward the floor edge at each 16-beat phrase end, never going down!
        dip = 0.34 - 0.18 * (0.5 - 0.5 * math.cos(2.0 * math.pi * (st["phase"] % 16.0) / 16.0))
        sun_ball_p = np.clip(1.0 - d_sun_p / np.float32(0.22), 0.0, 1.0) * np.clip(1.0 - np.abs(st["p_y"] - np.float32(dip)) / np.float32(0.26), 0.0, 1.0)
        sun_floor = np.clip(1.0 - d_sun_br / np.float32(0.18), 0.0, 1.0)

        paint(rgb, c["sun"], sun_ball_p * st["p_front"] * np.float32(1.22 * sc), st["posts"])
        paint(rgb, c["sun"], sun_floor * st["br_front"] * np.float32(1.10 * sc), st["bottom_ring"])

        # Long violet post-shadows swinging round directly opposite the sun like clock hands!
        opp_shadow = np.clip(1.0 - d_opp_p / np.float32(0.26), 0.0, 1.0)
        paint(rgb, c["violet"], opp_shadow * st["p_front"] * np.float32((0.72 + 0.22 * bass) * sc), st["posts"])
        paint(rgb, c["violet"], (0.24 + 0.14 * drive) * sc, st["front_roof"])

    # --- 2. THE DROP: TOUCHES THE EDGE, SKIDS, THROWS UP COPPER SPRAY & CARRIES STRAIGHT ON! ---
    if skid > 0.03:
        # Blazing amber midnight sun skidding hard along the entire bottom ring!
        sun_skid = np.clip(1.0 - d_sun_br / np.float32(0.24), 0.0, 1.0)
        # Rooster-tail of copper spray trailing directly behind the skidding sun!
        behind_br = (np.float32(sun_a) - st["br_ang"]) % np.float32(1.0)
        tail_br = np.clip(1.0 - behind_br / np.float32(0.45), 0.0, 1.0)

        s_pow = (0.95 + 0.35 * drive + 0.32 * bass) * skid * vis
        paint(rgb, c["copper"], tail_br * st["br_front"] * np.float32(1.15 * s_pow), st["bottom_ring"])
        paint(rgb, c["sun"], sun_skid * st["br_front"] * np.float32(1.30 * skid * vis), st["bottom_ring"])
        paint(rgb, c["glint"], np.clip(1.0 - d_sun_br / np.float32(0.10), 0.0, 1.0) * st["br_front"] * np.float32(1.25 * skid * vis), st["bottom_ring"])

        # Molten copper spray thrown straight UP the front posts as it skids!
        spray_up = np.clip(np.sin((st["fp_y"] - np.float32(st["phase"] * 0.55)) * np.float32(18.0)) * np.float32(0.65) + np.float32(0.45), 0.0, 1.0)
        paint(rgb, c["copper"], spray_up * st["fp_spray"] * np.float32(1.18 * s_pow), st["front_posts"])
        # Deep Arctic twilight violet blazing across the roof & opposite posts!
        paint(rgb, c["violet"], (0.72 + 0.34 * h.level) * skid * vis, st["front_roof"])
        paint(rgb, c["violet"], np.clip(1.0 - d_opp_p / np.float32(0.28), 0.0, 1.0) * st["p_front"] * np.float32(0.85 * skid * vis), st["posts"])

    # --- 3. 172 BPM MEFJUS CONTINUOUS SUB-HEAVY DRUMS ------------------------------------------
    go = drive * alive * (0.18 + 0.78 * skid) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["copper"] if skid > 0.35 else c["sun"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["glint"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["violet"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Mefjus continuous sub/synth): rides on top via s.hero_light -------------
    if h.level > 0.22 and (skid > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * skid)
        paint(rgb, c["glint"], 0.68 * h_pow, st["front_corners"])
        paint(rgb, c["copper"], 0.54 * h_pow, st["front_roof"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
