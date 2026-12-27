"""The springboard after the diver has gone: one top edge, nothing else lit, a white plank pinned at
one end, and its free end still thrumming up and down in a tangerine blur that shrinks to nothing.
Heels land, it bows, it thrums again, deeper each time. On the drop the plank bends clean to the
floor and whips back, and it stays going, a fat fan of afterimages slapping the two halves of the
beat, up, down, up."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Just Bounce",
    "artist": "The Prototypes",
    "bpm": 174.0,
    "seconds": 220,
}
SWATCHES = {
    "plank": "#f2f8ff",
    "blur": "#ff7012",
    "gold": "#ffd864",
    "pool": "#186294",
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

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    fr_u = np.ascontiguousarray(((px[front_roof] + 1.0) * 0.5).astype(np.float32))  # 0 at pinned left, 1 at free right!
    ff_u = np.ascontiguousarray(((px[front_floor] + 1.0) * 0.5).astype(np.float32))

    return {
        "hero": Hero("lead", 301, 827),
        "score": Score(),
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_floor": side_floor,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "fr_u": fr_u,
        "ff_u": ff_u,
        "phase": 0.0,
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
        st["phase"] = st["bass"] = 0.0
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

    whip = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - whip
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    rp_y = st["rp_y"]

    # --- 1. QUIET / VERSES: PINNED WHITE PLANK ON ROOF, FREE END THRUMMING IN TANGERINE BLUR ---
    if calm > 0.03:
        sc = vis * calm * narrow
        # Solid white springboard plank pinned at top-left corner along front_roof!
        paint(rgb, c["plank"], (np.float32(1.05) - np.float32(0.30) * st["fr_u"]) * np.float32(sc), st["front_roof"])
        # Subtle pool-water reflection below the board so lit share stays ~21-25%
        paint(rgb, c["pool"], (0.32 + 0.16 * bass) * sc, st["front_floor"])

        # 8-beat dive-and-thrum cycle: heels land -> bows down -> thrums in shrinking tangerine blur!
        u8 = (st["phase"] % 8.0) / 8.0
        depth = 0.28 + 0.36 * drive
        env = math.exp(-u8 * 2.4)
        # Tangerine blur fan thrumming below the free right end of the plank!
        fan_bot = max(0.20, 0.96 - depth * env)
        in_fan = ((rp_y >= np.float32(fan_bot)) & (rp_y <= np.float32(0.98))).astype(np.float32)
        thrum = np.float32(0.55) + np.float32(0.45) * np.sin(rp_y * np.float32(18.0) + np.float32(st["phase"] * 6.0))
        paint(rgb, c["blur"], in_fan * thrum * np.float32(1.18 * (0.35 + 0.65 * env) * sc), st["right_post"])
        # Tip of the plank
        tip_y = 0.94 - depth * env * (0.5 + 0.5 * math.cos(st["phase"] * 4.2))
        paint(rgb, c["plank"], np.clip(1.0 - np.abs(rp_y - np.float32(tip_y)) / np.float32(0.10), 0.0, 1.0) * np.float32(1.15 * sc), st["right_post"])

    # --- 2. THE DROP: BENDS CLEAN TO FLOOR & WHIPS BACK — FAT FAN OF TANGERINE AFTERIMAGES! ----
    if whip > 0.03:
        # 2-beat UP, DOWN, UP cantilever whip slapping both halves of the beat!
        u2 = (st["phase"] % 2.0) / 2.0
        cos_b = math.cos(2.0 * math.pi * u2)  # +1 at roof, -1 at floor, +1 at roof
        tip_y = 0.50 + 0.46 * cos_b
        down_slap = max(0.0, -cos_b)
        up_slap = max(0.0, cos_b)

        w_pow = (0.92 + 0.34 * drive + 0.28 * bass) * whip * vis
        # Fat tangerine fan of afterimages sweeping full-height along right_post (0.0 -> 1.0)!
        after_stripes = np.float32(0.50) + np.float32(0.50) * np.sin(rp_y * np.float32(16.0) - np.float32(st["phase"] * 5.2))
        paint(rgb, c["blur"], after_stripes * np.float32(1.18 * w_pow), st["right_post"])
        # Bright white plank tip slapping up & down!
        paint(rgb, c["plank"], np.clip(1.0 - np.abs(rp_y - np.float32(tip_y)) / np.float32(0.22), 0.0, 1.0) * np.float32(1.30 * whip * vis), st["right_post"])

        # Top edge (UP half of the beat) & Floor edge (DOWN half of the beat) slapped alternately!
        paint(rgb, c["plank"], (0.52 + 0.65 * up_slap) * whip * vis, st["front_roof"])
        paint(rgb, c["blur"], (0.45 + 0.65 * down_slap) * whip * vis, st["front_floor"])
        paint(rgb, c["gold"], (0.48 + 0.55 * down_slap) * st["ff_u"] * np.float32(whip * vis), st["front_floor"])
        paint(rgb, c["pool"], (0.36 + 0.28 * bass) * whip * vis, st["side_floor"])

        # Left anchor post recoils subtly with the cantilever tension
        paint(rgb, c["blur"], np.clip((st["lp_y"] - np.float32(0.35)) / np.float32(0.65), 0.0, 1.0) * np.float32(0.65 * whip * vis), st["left_post"])

    # --- 3. 174 BPM THE PROTOTYPES DRUMS & SUB -------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * whip) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["blur"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["plank"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["gold"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (The Prototypes bouncy synth): rides on top via s.hero_light -------------
    if h.level > 0.22 and (whip > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * whip)
        paint(rgb, c["gold"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["plank"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
