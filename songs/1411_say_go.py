"""A sheepdog trial at dusk: a cluster of woolly cream dots dithers in one corner of a moss-green floor
while a low black dash creeps, drops flat and stares. A blue flick on the top edge is the shepherd's
call. At the drop comes the word, and the dash flies out wide, the flock pours like milk along three
edges and squeezes through one narrow gate."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Say Go",
    "artist": "The Upbeats, Mara TK",
    "bpm": 173.0,
    "seconds": 272,
}
SWATCHES = {
    "meadow": "#308240",
    "flock": "#fff4d8",
    "whistle": "#28a2ff",
    "gate": "#f0a030",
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

    left_post = np.flatnonzero(at.post & front & (px < 0))
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_floor = np.flatnonzero(floor & (np.abs(px) > 0.78) & (pz <= 0.62) & (pz > -0.35))
    # Three edges the flock pours along like milk on the drop: left post -> front roof -> right post!
    three_edges = np.flatnonzero(front & (~floor))

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    ff_grain = np.ascontiguousarray(at.grain[front_floor].astype(np.float32))
    fr_x = np.ascontiguousarray(px[front_roof])

    # Linear coordinate [0..3] along the three edges: 0..1 up left post, 1..2 across roof, 2..3 down right post
    te_x = px[three_edges]
    te_y = py[three_edges]
    te_s = np.where(
        te_y > 0.84,
        1.0 + (te_x + 1.0) * 0.5,
        np.where(te_x < 0.0, (te_y + 1.0) * 0.5, 2.0 + (1.0 - te_y) * 0.5),
    ).astype(np.float32)

    return {
        "hero": Hero("lead", 344, 764),
        "score": Score(),
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "three_edges": three_edges,
        "lp_y": lp_y,
        "ff_x": ff_x,
        "ff_grain": ff_grain,
        "fr_x": fr_x,
        "te_s": np.ascontiguousarray(te_s),
        "phase": 0.0,
        "whistle_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["whistle_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    go_run = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - go_run
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snare_t"] = 0.0
        st["whistle_t"] = 0.0
    else:
        st["snare_t"] += beats
        st["whistle_t"] += dt

    ff_x = st["ff_x"]

    # --- 1. QUIET / DUSK TRIAL: WOOLLY DOTS DITHERING, LOW BLACK DOG CREEPING, BLUE WHISTLE ----
    if calm > 0.03:
        sc = vis * calm * narrow
        # Low black sheepdog creeps inward from right -> drops flat and stares at x ~ 0.22!
        cyc8 = (st["phase"] % 8.0) / 8.0
        dog_x = 0.85 - 0.62 * min(1.0, cyc8 / 0.55)
        dog_shadow = np.clip(1.0 - np.abs(ff_x - np.float32(dog_x)) / np.float32(0.24), 0.0, 1.0)

        # Moss-green dusk pasture (with dark crouched dog silhouette carved cleanly out of it!)
        meadow_m = (np.float32(1.0) - np.float32(0.92) * dog_shadow)
        paint(rgb, c["meadow"], meadow_m * np.float32((0.52 + 0.18 * bass) * sc), st["front_floor"])
        paint(rgb, c["meadow"], (0.34 + 0.14 * bass) * sc, st["side_floor"])

        # Cluster of woolly cream dots dithering in the bottom-left corner!
        dither = 0.06 * math.sin(st["phase"] * 3.8)
        in_cluster = np.clip((np.float32(-0.18 + dither) - ff_x) / np.float32(0.32), 0.0, 1.0)
        dots = in_cluster * (np.sin(ff_x * np.float32(28.0) + np.float32(st["phase"] * 2.4)) * np.float32(0.5) + np.float32(0.55))
        paint(rgb, c["flock"], dots * np.float32(1.18 * sc), st["front_floor"])
        # Woolly cluster spills gently up the bottom of left_post
        paint(rgb, c["flock"], np.clip((np.float32(0.28) - st["lp_y"]) / np.float32(0.22), 0.0, 1.0) * np.float32(0.85 * sc), st["left_post"])

        # Shepherd's blue whistle flick on the top edge!
        if st["whistle_t"] < 0.45:
            w_env = math.exp(-st["whistle_t"] / 0.18)
            wx = -0.80 + 1.60 * (st["whistle_t"] / 0.45)
            flick = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(wx)) / np.float32(0.38), 0.0, 1.0)
            paint(rgb, c["whistle"], flick * np.float32(1.15 * w_env * sc), st["front_roof"])
        else:
            # Subtle dusk blue sky hint along roof
            paint(rgb, c["whistle"], (0.18 + 0.12 * h.level) * sc, st["front_roof"])

    # --- 2. THE DROP ("SAY GO!"): FLOCK POURS LIKE MILK ALONG THREE EDGES THROUGH NARROW GATE! -
    if go_run > 0.03:
        # Moss-green pasture base
        paint(rgb, c["meadow"], (0.48 + 0.32 * bass) * go_run * vis, st["front_floor"])
        paint(rgb, c["meadow"], (0.36 + 0.25 * bass) * go_run * vis, st["side_floor"])

        # Flock pours like thick cream milk continuously along ALL THREE edges (0..3 -> left -> roof -> right)!
        flow = (st["phase"] * 0.55) % 3.0
        # Two continuous flowing cream waves pouring smoothly along the 3 edges
        d_flow = (np.float32(flow) - st["te_s"]) % np.float32(3.0)
        milk = np.clip(1.0 - d_flow / np.float32(1.55), 0.0, 1.0) * (np.float32(0.65) + np.float32(0.35) * np.sin(st["te_s"] * np.float32(14.0) - np.float32(st["phase"] * 4.2)))
        paint(rgb, c["flock"], milk * np.float32((1.15 + 0.30 * drive) * go_run * vis), st["three_edges"])

        # Narrow amber gate at the bottom-right corner where the milk-white flock squeezes through!
        gate_m = np.clip(1.0 - np.abs(ff_x - np.float32(0.76)) / np.float32(0.24), 0.0, 1.0)
        squeeze = 0.65 + 0.45 * abs(math.sin(st["phase"] * 2.4))
        paint(rgb, c["gate"], gate_m * np.float32(1.22 * go_run * vis), st["front_floor"])
        paint(rgb, c["flock"], np.clip((ff_x - np.float32(0.45)) / np.float32(0.45), 0.0, 1.0) * np.float32(0.95 * squeeze * go_run * vis), st["front_floor"])

        # Shepherd's blue call flashing across the roof & corners
        paint(rgb, c["whistle"], (0.38 + 0.36 * h.level) * go_run * vis, st["front_roof"])

    # --- 3. 173 BPM THE UPBEATS DRUMS & SUB ----------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * go_run) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["flock"] if go_run > 0.35 else c["meadow"], 0.80 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["whistle"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["whistle"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Mara TK "Say Go" vocal): rides on top via s.hero_light ------------------
    if h.level > 0.22 and (go_run > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * go_run)
        paint(rgb, c["whistle"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["gate"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
