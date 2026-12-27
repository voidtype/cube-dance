"""A beetle in a matchbox, brought to school: a small plain cardboard drawer, buff and brick, sits
shut on one bottom corner, and something ticks about inside it. Whenever the voice leans in, the
drawer slides open a finger's width and a slit of wet metallic green falls across the nearest post,
then a thumb shuts it. Each peep shows a bit more: a leg, a violet edge, a gold shoulder. The drop
is the lid left open for one second too long, and a jewel beetle the size of the class unfolds its
hard green cases and roars round the ceiling."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Box of Secrets - Cyantific & Wilkinson Remix",
    "artist": "Zarif",
    "bpm": 174.0,
    "seconds": 323,
}
SWATCHES = {
    "box": "#c8683c",
    "emerald": "#10f28a",
    "violet": "#b83cff",
    "gold": "#ffd626",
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

    front_posts = np.flatnonzero(at.post & front)
    left_post = np.flatnonzero(at.post & front & (px < 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Entire ceiling ring where the giant escaped jewel beetle roars round!
    top_ring = np.flatnonzero(roof)

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    tr_ang = np.ascontiguousarray(at.around[top_ring].astype(np.float32))
    tr_front = np.where(pz[top_ring] > 0.55, 1.25, 0.72).astype(np.float32)

    return {
        "hero": Hero("lead", 301, 1033),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "top_ring": top_ring,
        "lp_y": lp_y,
        "fp_y": fp_y,
        "ff_x": ff_x,
        "tr_ang": tr_ang,
        "tr_front": tr_front,
        "phase": 0.0,
        "orbit": 0.0,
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
        st["phase"] = st["orbit"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["orbit"] = (st["orbit"] + beats * (0.14 + 0.04 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    escaped = max(
        float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0)),
        float(np.clip((drive - 0.72) / 0.18, 0.0, 1.0)),
    )
    calm = 1.0 - escaped
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: PLAIN MATCHBOX ON BOTTOM-LEFT CORNER & VOICE-TRIGGERED PEEPS -------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Small plain buff-and-brick matchbox sitting shut on the bottom-left corner, ticking inside!
        tick = 0.78 + 0.22 * math.sin(st["phase"] * 3.14)
        box_m = np.clip((np.float32(-0.15) - st["ff_x"]) / np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["box"], box_m * np.float32(0.95 * tick * sc), st["front_floor"])
        paint(rgb, c["box"], (0.28 + 0.14 * bass) * sc, st["front_floor"])

        # Whenever the voice leans in (or every 4-beat peep), the drawer slides open a finger's width!
        peep = max(float(np.clip((h.level - 0.18) * 2.2, 0.0, 1.0)), 0.45 * max(0.0, math.sin(st["phase"] * 0.78)))
        if peep > 0.05:
            # Slit of wet metallic green falling across the nearest (left) post!
            slit_h = 0.25 + 0.55 * peep
            in_slit = (st["lp_y"] <= np.float32(slit_h)).astype(np.float32)
            paint(rgb, c["emerald"], in_slit * np.float32(1.18 * peep * sc), st["left_post"])
            # Each successive peep reveals a violet edge or a gold shoulder!
            peep_kind = int(st["phase"] // 4.0) % 3
            if peep_kind == 1:
                paint(rgb, c["violet"], np.clip(1.0 - np.abs(st["lp_y"] - np.float32(slit_h * 0.6)) / np.float32(0.18), 0.0, 1.0) * np.float32(1.10 * peep * sc), st["left_post"])
            elif peep_kind == 2:
                paint(rgb, c["gold"], np.clip(1.0 - np.abs(st["lp_y"] - np.float32(slit_h * 0.8)) / np.float32(0.18), 0.0, 1.0) * np.float32(1.15 * peep * sc), st["left_post"])
        # Subtle warm desk reflection along roof
        paint(rgb, c["box"], (0.18 + 0.10 * drive) * sc, st["front_roof"])

    # --- 2. THE DROP / ESCAPE: GIANT JEWEL BEETLE UNFOLDS GREEN CASES & ROARS ROUND CEILING! ---
    if escaped > 0.03:
        # Unfolded hard metallic-green wing-cases arched up both front posts!
        wing_wave = np.float32(0.55) + np.float32(0.45) * np.sin(st["fp_y"] * np.float32(10.0) - np.float32(st["phase"] * 3.2))
        e_pow = (0.90 + 0.32 * drive + 0.26 * bass) * escaped * vis
        paint(rgb, c["emerald"], wing_wave * np.float32(1.12 * e_pow), st["front_posts"])
        paint(rgb, c["violet"], (np.float32(1.0) - wing_wave) * np.float32(0.75 * e_pow), st["front_posts"])

        # Giant jewel beetle roaring round the ENTIRE CEILING RING (top_ring) in emerald, violet & gold!
        ang_b = st["orbit"]
        db = np.abs(((st["tr_ang"] - np.float32(ang_b) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        beetle = np.clip(1.0 - db / np.float32(0.24), 0.0, 1.0)
        shimmer = np.clip(1.0 - db / np.float32(0.12), 0.0, 1.0)
        paint(rgb, c["emerald"], (np.float32(0.32) + np.float32(0.95) * beetle) * st["tr_front"] * np.float32(escaped * vis), st["top_ring"])
        paint(rgb, c["gold"], shimmer * st["tr_front"] * np.float32(1.18 * escaped * vis), st["top_ring"])
        paint(rgb, c["violet"], beetle * (np.float32(1.0) - shimmer) * st["tr_front"] * np.float32(0.95 * escaped * vis), st["top_ring"])

        # Open empty matchbox glowing on the floor below
        paint(rgb, c["box"], (0.42 + 0.30 * bass) * escaped * vis, st["front_floor"])

    # --- 3. 174 BPM CYANTIFIC & WILKINSON DRUMS & SUB ------------------------------------------
    go = drive * alive * (0.18 + 0.78 * escaped) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["emerald"] if escaped > 0.35 else c["box"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["gold"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["violet"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Zarif soaring vocal): rides on top via s.hero_light ---------------------
    if h.level > 0.22 and (escaped > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * escaped)
        paint(rgb, c["gold"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["emerald"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
