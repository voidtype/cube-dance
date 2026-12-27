"""Chai in clay cups, and always another: on a single post small terracotta cups are set one on top of
the next, each with a hot ginger-gold line of tea at the brim, clink, clink, up to the roof. The
stack wobbles and a hand adds one more. The rest of the frame is dusty dark. The drop is what you
do with the empties: the lot is hurled at the floor, red shards skitter along the bottom edges on
the bass, and before the dust is down the first new cup lands on the post."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "More Tea",
    "artist": "ill.Gates",
    "bpm": 130.0,
    "seconds": 224,
}
SWATCHES = {
    "clay": "#d85626",
    "tea": "#ffc83a",
    "shard": "#ff2e18",
    "dust": "#8c5234",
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
    # All bottom edges (front + left/right floor edges) where red terracotta shards skitter on the bass!
    bottom_edges = np.flatnonzero(floor & (pz > -0.45))

    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    ff_x = np.ascontiguousarray(px[front_floor])
    be_x = np.ascontiguousarray(px[bottom_edges])
    be_z = np.ascontiguousarray(pz[bottom_edges])
    be_grain = np.ascontiguousarray(at.grain[bottom_edges].astype(np.float32))
    # Distance along bottom edges away from the smash point (front-left corner x=-1, z=+1)
    be_dist = np.ascontiguousarray(np.sqrt((be_x + np.float32(1.0)) ** 2 + (be_z - np.float32(1.0)) ** 2).astype(np.float32))

    return {
        "hero": Hero("lead", 333, 624),
        "score": Score(),
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "bottom_edges": bottom_edges,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "ff_x": ff_x,
        "be_dist": be_dist,
        "be_grain": be_grain,
        "phase": 0.0,
        "smash_t": 9.0,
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
        st["smash_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    smash = max(
        float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0)),
        float(np.clip((drive - 0.72) / 0.22, 0.0, 1.0)) * (0.85 if s.drops >= 1 else 0.0),
    )
    calm = 1.0 - smash
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["smash_t"] = 0.0
    st["smash_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    lp_y = st["lp_y"]

    # --- 1. QUIET / VERSES: STACKING TERRACOTTA CHAI CUPS UP ONE POST, CLINK, CLINK! -----------
    if calm > 0.03:
        # 12-beat stacking cycle: 1 to 6 clay cups stacked up left_post, wobbling at the top!
        cyc12 = st["phase"] % 12.0
        n_cups = min(6, 1 + int(cyc12 // 1.8))
        if pre_drop:
            n_cups = 6  # Precarious full stack wobbling right before the drop!
        stack_h = n_cups * 0.155
        clink_env = math.exp(-((cyc12 % 1.8) / 0.28))

        # Terracotta clay body of each stacked cup + hot ginger-gold tea line at each brim!
        in_stack = (lp_y < np.float32(stack_h)).astype(np.float32)
        cup_local = (lp_y % np.float32(0.155)) / np.float32(0.155)
        cup_body = in_stack * (cup_local < np.float32(0.76)).astype(np.float32)
        tea_brim = in_stack * np.clip((cup_local - np.float32(0.70)) / np.float32(0.22), 0.0, 1.0)

        # Stack wobbles gently when tall (n_cups >= 5)
        wobble = 1.0 - (0.20 * abs(math.sin(st["phase"] * 3.8)) if n_cups >= 5 else 0.0)
        sc = vis * calm * narrow

        paint(rgb, c["clay"], cup_body * np.float32((0.88 + 0.20 * drive) * wobble * sc), st["left_post"])
        paint(rgb, c["tea"], tea_brim * np.float32((1.05 + 0.25 * clink_env) * sc), st["left_post"])

        # Top-most newly-placed cup clinks brightly!
        top_cup = np.clip(1.0 - np.abs(lp_y - np.float32(stack_h - 0.04)) / np.float32(0.08), 0.0, 1.0)
        paint(rgb, c["tea"], top_cup * np.float32(0.95 * clink_env * sc), st["left_post"])

        # Dusty chai-stall floor & warm rising tea steam along the roof & opposite post
        paint(rgb, c["dust"], (0.48 + 0.26 * bass) * sc, st["bottom_edges"])
        paint(rgb, c["dust"], (0.34 + 0.18 * drive) * sc, st["right_post"])
        steam = np.clip((np.float32(0.45) - st["ff_x"]) / np.float32(1.45), 0.0, 1.0)
        paint(rgb, c["tea"], (0.28 + 0.22 * h.level) * sc, st["front_roof"])
        paint(rgb, c["clay"], steam * np.float32(0.42 * sc), st["front_floor"])

    # --- 2. THE DROP: HURL THE LOT AT THE FLOOR, RED SHARDS SKITTER ON THE BASS, NEW CUP LANDS -
    if smash > 0.03:
        # 8-beat smash-skitter-restack cycle (synced to s.drop!)
        cyc = (st["smash_t"] % 8.0) / 8.0
        if cyc < 0.16:
            # The whole terracotta stack plunges down left_post and smashes on the floor!
            u = cyc / 0.16
            hurl_y = 0.92 * (1.0 - u)
            hurl_m = np.clip(1.0 - np.abs(lp_y - np.float32(hurl_y)) / np.float32(0.28), 0.0, 1.0)
            paint(rgb, c["clay"], hurl_m * np.float32(1.18 * smash * vis), st["left_post"])
            paint(rgb, c["tea"], hurl_m * np.float32(0.75 * smash * vis), st["left_post"])
        else:
            # Red terracotta shards skitter outward along ALL bottom edges on the bass!
            skit_u = (cyc - 0.16) / 0.84
            wave_r = 0.25 + 2.45 * (skit_u ** 0.72)
            # Scattered discrete shard clusters riding the bass
            shard_band = np.clip(1.0 - np.abs(st["be_dist"] - np.float32(wave_r)) / np.float32(0.62), 0.0, 1.0)
            shard_bits = (st["be_grain"] > 0.36).astype(np.float32) * (
                np.float32(0.55) + np.float32(0.45) * np.sin(st["be_dist"] * np.float32(16.0) - np.float32(st["phase"] * 5.0))
            )
            sh_pow = (0.95 + 0.45 * bass + 0.35 * drive) * (1.0 - 0.40 * skit_u) * smash * vis
            paint(rgb, c["shard"], shard_band * shard_bits * np.float32(sh_pow), st["bottom_edges"])
            paint(rgb, c["clay"], shard_band * np.float32(0.48 * sh_pow), st["bottom_edges"])

            # Rising warm terracotta dust cloud up BOTH front posts
            dust_h = np.clip((np.float32(0.75 * (1.0 - 0.35 * skit_u)) - lp_y) / np.float32(0.38), 0.0, 1.0)
            paint(rgb, c["dust"], dust_h * np.float32((0.78 + 0.35 * bass) * smash * vis), st["left_post"])
            paint(rgb, c["dust"], np.clip((np.float32(0.68) - st["rp_y"]) / np.float32(0.36), 0.0, 1.0) * np.float32((0.68 + 0.30 * bass) * smash * vis), st["right_post"])

            # Before the dust is down (cyc > 0.68), the first new clay cup lands cleanly on the post!
            if cyc > 0.68:
                land_u = (cyc - 0.68) / 0.32
                cup_y = 0.08 + 0.25 * (1.0 - land_u) ** 2
                new_cup = np.clip(1.0 - np.abs(lp_y - np.float32(cup_y)) / np.float32(0.11), 0.0, 1.0)
                new_brim = np.clip(1.0 - np.abs(lp_y - np.float32(cup_y + 0.07)) / np.float32(0.05), 0.0, 1.0)
                paint(rgb, c["clay"], new_cup * np.float32(1.18 * smash * vis), st["left_post"])
                paint(rgb, c["tea"], new_brim * np.float32(1.28 * smash * vis), st["left_post"])

        # Floor impact glow + ginger-gold steam along top rail during the drop
        paint(rgb, c["shard"], (0.58 + 0.45 * bass) * smash * vis, st["bottom_edges"])
        paint(rgb, c["tea"], (0.54 + 0.36 * h.level) * smash * vis, st["front_roof"])

    # --- 3. 130 BPM ILL.GATES GLITCH-HOUSE DRUMS & BASS ----------------------------------------
    go = drive * alive * (0.26 + 0.86 * smash) * narrow
    if st["kick_t"] < 0.78 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.25)
        paint(rgb, c["shard"] if smash > 0.35 else c["clay"], 0.86 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.62 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["tea"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["tea"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (ill.Gates vocal/synth riff): rides on top via s.hero_light --------------
    if h.level > 0.22 and (smash > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * smash)
        paint(rgb, c["tea"], 0.70 * h_pow, st["front_roof"])
        paint(rgb, c["shard"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
