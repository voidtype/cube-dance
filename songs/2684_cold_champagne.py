"""Emperor penguins coming home, fizzing: a white lid of ice covers the roof with one small hole in
it, and below is near-black blue. Fat dark darts gather at the floor, and on each neuro stab one
goes up at a steep slant, shedding a fine pale-gold wake of bubbles out of its feathers. The wakes
hang there, crossing, prickling, going flat. The drop is the whole colony leaving the bottom
together; the hole pops like a cork and they shoot out and land on their bellies, skidding round
the top ring."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Cold Champagne",
    "artist": "Phace",
    "bpm": 172.0,
    "seconds": 388,
}
SWATCHES = {
    "ice": "#e8f6ff",
    "abyss": "#144890",
    "fizz": "#ffe888",
    "belly": "#f8fcff",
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
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Entire top ring of the cube where penguins land on their bellies and skid round!
    top_ring = np.flatnonzero(roof)

    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_fizz = (at.grain[front_posts] > 0.36).astype(np.float32)
    lp_y = np.ascontiguousarray(((py[left_post] + 1.0) * 0.5).astype(np.float32))
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))
    lp_fizz = (at.grain[left_post] > 0.36).astype(np.float32)
    rp_fizz = (at.grain[right_post] > 0.36).astype(np.float32)

    fr_ax = np.ascontiguousarray(np.abs(px[front_roof]))
    # White ice lid on the front roof with one small dark breathing hole in the center!
    ice_lid = np.clip((fr_ax - np.float32(0.24)) / np.float32(0.10), 0.0, 1.0).astype(np.float32)

    tr_ang = np.ascontiguousarray(at.around[top_ring].astype(np.float32))
    tr_front = np.where(pz[top_ring] > 0.55, 1.25, 0.72).astype(np.float32)

    return {
        "hero": Hero("lead", 301, 785),
        "score": Score(),
        "front_posts": front_posts,
        "left_post": left_post,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "top_ring": top_ring,
        "fp_y": fp_y,
        "fp_fizz": fp_fizz,
        "lp_y": lp_y,
        "rp_y": rp_y,
        "lp_fizz": lp_fizz,
        "rp_fizz": rp_fizz,
        "ice_lid": ice_lid,
        "tr_ang": tr_ang,
        "tr_front": tr_front,
        "phase": 0.0,
        "wake_l": 0.0,
        "wake_r": 0.0,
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
        st["phase"] = st["bass"] = st["wake_l"] = st["wake_r"] = 0.0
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

    # Phace Cold Champagne has no labeled drops, so drive the cork-pop from both storm and high drive!
    pop = max(
        float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0)),
        float(np.clip((drive - 0.68) / 0.20, 0.0, 1.0)),
    )
    calm = 1.0 - pop

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snare_t"] = 0.0
        if int(st["phase"]) % 2 == 0:
            st["wake_l"] = 1.0
        else:
            st["wake_r"] = 1.0
    else:
        st["snare_t"] += beats

    # Pale-gold champagne wakes hang and slowly go flat
    w_decay = math.exp(-dt / 1.35)
    st["wake_l"] *= w_decay
    st["wake_r"] *= w_decay

    # Deep Antarctic blue water below the ice lid
    paint(rgb, c["abyss"], (0.38 + 0.26 * bass) * vis, st["front_floor"])
    paint(rgb, c["abyss"], (0.24 + 0.16 * bass) * vis * calm, st["front_posts"])

    # --- 1. QUIET / VERSES: WHITE ICE LID WITH DARK HOLE + SINGLE PENGUIN FIZZ WAKES -----------
    if calm > 0.03:
        sc = vis * calm
        # White lid of ice covering the roof with one small dark hole in the center!
        paint(rgb, c["ice"], st["ice_lid"] * np.float32((0.85 + 0.15 * drive) * sc), st["front_roof"])

        # Hanging, prickling pale-gold bubble wakes left by penguins darting up on neuro stabs!
        prickle = np.float32(0.55) + np.float32(0.45) * np.sin(st["lp_y"] * np.float32(28.0) - np.float32(st["phase"] * 2.4))
        if st["wake_l"] > 0.04:
            paint(rgb, c["fizz"], st["lp_fizz"] * prickle * np.float32(1.18 * st["wake_l"] * sc), st["left_post"])
        if st["wake_r"] > 0.04:
            prickle_r = np.float32(0.55) + np.float32(0.45) * np.sin(st["rp_y"] * np.float32(28.0) - np.float32(st["phase"] * 2.4))
            paint(rgb, c["fizz"], st["rp_fizz"] * prickle_r * np.float32(1.18 * st["wake_r"] * sc), st["right_post"])

    # --- 2. FULL NEURO GROOVE: COLONY POPS LIKE A CORK & SKIDS ON BELLIES ROUND THE TOP RING! --
    if pop > 0.03:
        # Whole colony shooting upward together in blazing pale-gold champagne fizz columns!
        fizz_stream = np.clip(
            np.sin((st["fp_y"] - np.float32(st["phase"] * 0.48)) * np.float32(20.0)) * np.float32(0.65) + np.float32(0.45),
            0.0, 1.0,
        )
        p_pow = (0.88 + 0.34 * drive + 0.28 * bass) * pop * vis
        paint(rgb, c["fizz"], fizz_stream * st["fp_fizz"] * np.float32(1.22 * p_pow), st["front_posts"])
        paint(rgb, c["abyss"], (np.float32(1.0) - st["fp_fizz"]) * np.float32(0.48 * pop * vis), st["front_posts"])

        # Penguins land on their bellies and skid briskly round the ENTIRE TOP RING!
        skid_u = (st["phase"] * 0.22) % 1.0
        # 4 penguins skidding in formation around the 4-sided top ring
        d_skid = np.abs(((st["tr_ang"] * np.float32(4.0) - np.float32(skid_u * 4.0) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        penguins = np.clip(1.0 - d_skid / np.float32(0.26), 0.0, 1.0)
        paint(rgb, c["ice"], st["tr_front"] * np.float32(0.32 * pop * vis), st["top_ring"])
        paint(rgb, c["belly"], penguins * st["tr_front"] * np.float32(1.18 * pop * vis), st["top_ring"])
        paint(rgb, c["fizz"], penguins * st["tr_front"] * np.float32(0.48 * pop * vis), st["top_ring"])

    # --- 3. 172 BPM PHACE SURGICAL NEUROFUNK DRUMS ---------------------------------------------
    go = drive * alive * (0.20 + 0.78 * pop)
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["fizz"] if pop > 0.35 else c["abyss"], 0.65 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["belly"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["fizz"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Phace neuro stabs): rides on top via s.hero_light -----------------------
    if h.level > 0.22 and (pop > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * pop)
        paint(rgb, c["fizz"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["belly"], 0.52 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
