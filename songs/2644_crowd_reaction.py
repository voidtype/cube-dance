"""The clapometer: a cream half-dial fills the front face with one long scarlet needle lying flat on
its left stop. A nervous little act does its turn down on the floor, and the needle twitches, climbs
a few ticks, sinks back, unimpressed. In the build it creeps past green, past amber, trembling
against its own spring. The drop slams it into the far pin so hard it bends; it swings right off
its pivot and sweeps round all four sides, and the numbers fall off the dial."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Crowd Reaction",
    "artist": "Dimension",
    "bpm": 174.0,
    "seconds": 267,
}
SWATCHES = {
    "dial": "#f4ead0",
    "needle": "#ff1c24",
    "green": "#2eea68",
    "amber": "#ffa814",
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

    # Half-dial arc: left_post -> front_roof -> right_post (u in [0..1] left stop to right pin!)
    dial_idx = np.flatnonzero(front & (~floor))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    dx = px[dial_idx]
    dy = py[dial_idx]
    dial_u = np.where(
        dy > 0.84,
        (1.0 + (dx + 1.0) * 0.5) / 3.0,
        np.where(dx < 0.0, ((dy + 1.0) * 0.5) / 3.0, (2.0 + (1.0 - dy) * 0.5) / 3.0),
    ).astype(np.float32)
    dial_ticks = (np.sin(dial_u * np.float32(42.0)) > 0.22).astype(np.float32)

    p_ang = np.ascontiguousarray(at.around[posts].astype(np.float32))
    p_front = np.where(pz[posts] > 0.55, 1.25, 0.60).astype(np.float32)
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    fp_nums = (at.grain[front_posts] > 0.54).astype(np.float32)
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 312, 829),
        "score": Score(),
        "dial_idx": dial_idx,
        "dial_u": np.ascontiguousarray(dial_u),
        "dial_ticks": dial_ticks,
        "posts": posts,
        "p_ang": p_ang,
        "p_front": p_front,
        "front_posts": front_posts,
        "fp_y": fp_y,
        "fp_nums": fp_nums,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "ff_x": ff_x,
        "phase": 0.0,
        "sweep": 0.0,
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
        st["phase"] = st["sweep"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["sweep"] = (st["sweep"] + dt * (0.55 + 0.35 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    pinned = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - pinned
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / BUILD: CREAM CLAPOMETER DIAL & SCARLET NEEDLE CREEPING PAST GREEN & AMBER --
    if calm > 0.03:
        sc = vis * calm * narrow
        du = st["dial_u"]
        # Cream half-dial ticks across the front arch
        paint(rgb, c["dial"], st["dial_ticks"] * np.float32(0.46 * sc), st["dial_idx"])

        # Needle position: twitches low in quiet verses, creeps past green & amber in build!
        if pre_drop:
            n_u = 0.55 + 0.40 * (1.0 - narrow) + 0.03 * math.sin(st["phase"] * 9.0)
        else:
            twitch = 0.14 * max(0.0, math.sin(st["phase"] * 0.85))
            n_u = min(0.88, 0.10 + 0.48 * drive + twitch)

        # Lit meter scale behind the needle (green zone 0.25..0.58, amber zone 0.58..1.0)!
        below_n = (du <= np.float32(n_u)).astype(np.float32)
        in_green = below_n * ((du >= np.float32(0.20)) & (du < np.float32(0.58))).astype(np.float32)
        in_amber = below_n * (du >= np.float32(0.58)).astype(np.float32)
        paint(rgb, c["green"], in_green * np.float32(0.75 * sc), st["dial_idx"])
        paint(rgb, c["amber"], in_amber * np.float32(0.95 * sc), st["dial_idx"])

        # Long scarlet needle pointer!
        needle_m = np.clip(1.0 - np.abs(du - np.float32(n_u)) / np.float32(0.07), 0.0, 1.0)
        paint(rgb, c["needle"], needle_m * np.float32(1.30 * sc), st["dial_idx"])

        # Nervous little act doing its turn down on the floor!
        act_x = math.sin(st["phase"] * 0.65) * 0.65
        paint(rgb, c["dial"], np.clip(1.0 - np.abs(st["ff_x"] - np.float32(act_x)) / np.float32(0.28), 0.0, 1.0) * np.float32(0.85 * sc), st["front_floor"])

    # --- 2. THE DROP: BENT SCARLET NEEDLE SWEEPS ALL 4 SIDES & NUMBERS FALL OFF THE DIAL! ------
    if pinned > 0.03:
        # Scarlet needle swung right off its pivot, sweeping rapidly round ALL FOUR SIDES!
        d_sw = np.abs(((st["p_ang"] - np.float32(st["sweep"]) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        needle_sweep = np.clip(1.0 - d_sw / np.float32(0.22), 0.0, 1.0)
        p_pow = (0.95 + 0.34 * drive + 0.28 * bass) * pinned * vis
        paint(rgb, c["needle"], needle_sweep * st["p_front"] * np.float32(1.25 * p_pow), st["posts"])
        paint(rgb, c["amber"], np.clip(1.0 - d_sw / np.float32(0.36), 0.0, 1.0) * st["p_front"] * np.float32(0.55 * pinned * vis), st["posts"])

        # Cream dial numbers falling straight down the front posts & piling up on the floor!
        fall = np.clip(np.sin((st["fp_y"] + np.float32(st["phase"] * 0.55)) * np.float32(20.0)) * np.float32(0.75) + np.float32(0.35), 0.0, 1.0)
        paint(rgb, c["dial"], fall * st["fp_nums"] * np.float32(1.18 * pinned * vis), st["front_posts"])
        paint(rgb, c["dial"], (0.55 + 0.35 * bass) * pinned * vis, st["front_floor"])
        paint(rgb, c["needle"], (0.68 + 0.32 * h.level) * pinned * vis, st["front_roof"])

    # --- 3. 174 BPM DIMENSION FESTIVAL DRUMS ---------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * pinned) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["needle"] if pinned > 0.35 else c["amber"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["dial"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["amber"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Dimension festival synth): rides on top via s.hero_light ----------------
    if h.level > 0.22 and (pinned > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * pinned)
        paint(rgb, c["needle"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["dial"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
