"""Oksana's wreath on midsummer night. A woven ring of cornflower blue, crimson poppies and
golden rye drifts along the dark river floor with one leaning candle flame climbing the front
frame to the lead notes. Heavy sub-bass snags the wreath on marsh-green reeds, dunking one side
and kicking it backwards.

On the drop a spinning whirlpool pulls the wreath round and down through the cube, stretching
the candle flame into a blazing tilted gold hoop slicing across the front face. As scenes turn,
twin counter-rotating hoops clash on bass snags, then the wreath bobs up onto the far bank,
dripping cold river drops down the posts while cradled in somebody else's hands."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Oksana", "artist": "Eprom", "bpm": 178.0, "seconds": 145}
SWATCHES = {
    "cornflower": "#1e6bff",
    "poppy": "#ff182e",
    "rye": "#cca028",
    "flame": "#ffe860",
    "spark": "#fff8d6",
    "water": "#0c529c",
    "reed": "#168c48",
}
KNOBS = {
    "current": Knob(1.0, 0.3, 2.2),
    "reeds": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "dunk": Pad("fire", "water"),
    "whirlpool": Pad("hold", "flame"),
}
TAU = np.float32(2.0 * np.pi)


def paint(rgb, col, amt, idx=None):
    """Add colour only where brightness is meaningful."""
    m = np.flatnonzero(amt > 0.02)
    if not m.size:
        return
    a = amt[m].astype(np.float32, copy=False)
    if idx is None:
        rgb[m] += a[:, None] * col
    else:
        rgb[idx[m]] += a[:, None] * col


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)
    around = at.around.astype(np.float32)
    grain = at.grain.astype(np.float32)
    lane = at.lane.astype(np.float32)

    floor_idx = np.flatnonzero(y < -0.82)
    front_idx = np.flatnonzero(z > 0.58)
    posts_idx = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.58))
    corners_idx = np.flatnonzero(at.corner)

    # Outer strips on the posts only for slender river reeds
    outer = (np.abs(x) + np.abs(z)) > 1.84
    reed_posts = np.flatnonzero(at.post & outer)
    reed_y01 = ((y[reed_posts] + 1.0) * 0.5).astype(np.float32)
    reed_lane = lane[reed_posts]
    reed_z = z[reed_posts]

    post_lane = lane[posts_idx]

    return {
        "hero": Hero("lead", 720, 1550),
        "score": Score(),
        "x": x, "y": y, "z": z,
        "around": around, "grain": grain, "lane": lane,
        "floor": floor_idx, "front": front_idx,
        "posts": posts_idx, "post_lane": post_lane,
        "reed_posts": reed_posts, "reed_y01": reed_y01, "reed_lane": reed_lane, "reed_z": reed_z,
        "front_posts": front_posts, "corners": corners_idx,
        "spin": 0.0, "dir": 1.0, "drift": 0.0, "snag": 0.0, "dunk": 0.0,
        "vortex": 0.0, "slam": 0.0, "splash": 0.0, "kick_t": 9.0,
        "bass": 0.0, "candle_a": 0.25, "flare": 0.0,
        "drip_t": 0.0, "hand_t": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(
            spin=0.0, dir=1.0, drift=0.0, snag=0.0, dunk=0.0,
            vortex=0.0, slam=0.0, splash=0.0, kick_t=9.0, bass=0.0, flare=0.0,
        )

    alive = min(1.0, 0.12 + 3.2 * f.energy)
    k_cur = f.knob["current"]
    k_reed = f.knob["reeds"]
    whirl_pad = 1.0 if f.pad["whirlpool"].held else 0.0
    if f.pad["dunk"].pressed:
        st["dunk"] = 1.0
        st["splash"] = 1.0
        st["dir"] *= -1.0
        st["snag"] = 1.0

    raging = (s.storm > 0.5 and s.drops > 0) or whirl_pad > 0.5
    second = s.drops >= 2
    fresh_drop = raging and (s.since < 9.5)
    # Every drop opens on the full whirlpool gold hoop for the first 8+ beats, then cycles scenes
    act = 0 if fresh_drop else (s.scene + (1 if second else 0)) % 4
    drive = max(s.drive, whirl_pad)

    # Hold down before a drop so the whirlpool opens dramatically brighter
    pre_build = (not raging) and (s.togo < 8.5) and (s.since > 10.0)
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.20, 1.0)) if pre_build else 1.0

    if s.drop:
        st["slam"] = 1.0
        st["vortex"] = 1.0
        st["splash"] = 1.0
        st["flare"] = 1.0

    st["slam"] *= np.exp(-beats / 1.5)
    st["dunk"] *= np.exp(-beats / 0.85)
    st["snag"] *= np.exp(-beats / 0.65)
    st["splash"] *= np.exp(-beats / 0.45)
    st["flare"] *= np.exp(-beats / 0.50)
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick_t"] + beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.025 if ear.rumble > st["bass"] else 0.14)))

    # Sub-bass snag reverses wreath spin and tilts/dunks one side into the river
    if ear.rumble > 0.60 and st["snag"] < 0.22 and drive > 0.35:
        st["snag"] = 1.0
        st["dunk"] = max(st["dunk"], 0.72)
        st["dir"] *= -1.0
    if ear.snap and drive > 0.35:
        st["splash"] = max(st["splash"], 0.85 if raging else 0.50)
    if h.note:
        st["flare"] = 1.0

    vortex_goal = 1.0 if raging else 0.0
    st["vortex"] += (vortex_goal - st["vortex"]) * (1.0 - np.exp(-beats / (0.30 if raging else 2.0)))

    spin_rate = (0.38 if raging else (0.14 if drive > 0.3 else 0.06)) * k_cur
    if second and raging:
        spin_rate *= 1.30
    st["spin"] += way * st["dir"] * beats * spin_rate
    st["drift"] += way * beats * (0.10 + 0.12 * drive) * k_cur
    st["drip_t"] += way * beats * (0.85 if raging else 0.35)
    st["hand_t"] += way * beats * 0.5
    if raging:
        st["candle_a"] = (st["candle_a"] + way * st["dir"] * beats * (0.28 * k_cur)) % 1.0
    else:
        st["candle_a"] = 0.25 + 0.16 * np.sin(st["drift"] * 1.6)

    x, y, z = st["x"], st["y"], st["z"]
    around = st["around"]
    vortex = st["vortex"]

    # --- 1. Slender marsh reeds rising ONLY on bass snags (outer post strips) --------------------
    reed_drive = max(st["snag"], max(0.0, st["bass"] - 0.38) * 1.6) * drive
    if k_reed > 0.02 and reed_drive > 0.08 and not fresh_drop:
        ri = st["reed_posts"]
        ry = st["reed_y01"]
        reed_h = (0.12 + 0.58 * reed_drive) * k_reed * build_hold
        if raging and act == 2:
            reed_h *= 0.45
        sway = 0.06 * np.sin(ry * 9.0 + st["drift"] * 4.0 + st["reed_lane"] * TAU)
        in_reed = np.clip((reed_h + sway - ry) * 9.0, 0.0, 1.0)
        stalk = (np.sin(ry * 22.0 + st["reed_lane"] * 11.0) > 0.0).astype(np.float32)
        front_w = np.where(st["reed_z"] > 0.4, 1.0, 0.40).astype(np.float32)
        paint(rgb, c["reed"], in_reed * stalk * front_w * (0.55 + 0.55 * st["snag"]) * alive, ri)

    # --- 2. Black river & drifting midsummer wreath (intro / breakdown) --------------------------
    calm_w = 1.0 - vortex
    if calm_w > 0.02:
        fl = st["floor"]
        rip = np.clip(np.sin(x[fl] * 5.0 + z[fl] * 4.0 - st["drift"] * 6.0) - 0.50, 0.0, 1.0) * 1.6
        paint(rgb, c["water"], rip * (0.40 + 0.40 * st["dunk"]) * calm_w * alive * build_hold, fl)

        wx = 0.24 * np.sin(st["drift"] * 1.4)
        wy = -0.86 - 0.10 * st["dunk"]
        tilt_x = 0.22 * np.sin(st["drift"] * 2.2) + 0.46 * st["dunk"] * st["dir"]
        tilt_z = -0.18 - 0.24 * st["dunk"]
        plane_d = np.abs((y - wy) - tilt_x * (x - wx) - tilt_z * (z - 0.35))
        ring_mask = np.clip(1.0 - plane_d / (0.15 + 0.04 * st["bass"]), 0.0, 1.0)
        front_bias = np.where(z > 0.05, 1.0, 0.30).astype(np.float32)
        w_mask = ring_mask * front_bias * calm_w * alive * build_hold

        sec = ((around - st["spin"]) * 6.0) % 3.0
        paint(rgb, c["cornflower"], (sec < 1.02).astype(np.float32) * w_mask * 0.90)
        paint(rgb, c["poppy"], ((sec >= 1.0) & (sec < 2.0)).astype(np.float32) * w_mask * 0.90)
        paint(rgb, c["rye"], (sec >= 1.98).astype(np.float32) * w_mask * 0.80)

    # --- 3. THE DROP: whirlpool, blazing gold flame hoop, far-bank drips & cradling hands --------
    if vortex > 0.02:
        # First 8+ beats of every drop surge bright & wide so drops stand way above what preceded
        surge = 1.38 if fresh_drop else 0.88
        v_gain = vortex * alive * surge

        if act == 0:
            # Whirlpool drags wreath round & down; candle flame stretched into a tilted GOLD HOOP!
            ang = st["spin"] * TAU
            nx, nz = np.float32(np.cos(ang) * 0.62), np.float32(np.sin(ang) * 0.62)
            hoop_w = np.float32((0.18 if fresh_drop else 0.11) + 0.07 * st["bass"] + 0.06 * ear.thump)
            hoop_d = np.abs(y - (nx * x + nz * z) - np.float32(0.10 * np.sin(ang * 2.0)))
            hoop = np.clip(1.0 - hoop_d / hoop_w, 0.0, 1.0)

            # Crisp helical water & floral vortex spiraling down into the floor
            helix = np.sin(TAU * (around * 2.0 + y * 0.95 - st["spin"] * 2.4))
            swirl = np.clip((helix - (0.36 if fresh_drop else 0.52)) * 2.8, 0.0, 1.0)
            sec = ((around * 4.0 + y * 1.2 - st["spin"] * 3.0) % 3.0)
            paint(rgb, c["water"], swirl * (sec < 1.2) * 0.65 * v_gain)
            paint(rgb, c["cornflower"], swirl * ((sec >= 0.9) & (sec < 2.1)) * 0.92 * v_gain)
            paint(rgb, c["poppy"], swirl * (sec >= 2.1) * 1.00 * v_gain)

            # Gold hoop cuts crisply over the dark blue whirlpool
            rgb *= (1.0 - 0.72 * hoop * vortex)[:, None]
            paint(rgb, c["flame"], hoop * (1.02 + 0.35 * ear.thump) * v_gain)
            if fresh_drop:
                core = np.clip(1.0 - hoop_d / np.float32(0.06), 0.0, 1.0)
                paint(rgb, c["spark"], core * 0.65 * v_gain)

        elif act == 1:
            # Counter-rotating twin hoops: gold flame hoop vs woven cornflower-poppy ring
            a1 = st["spin"] * TAU * 1.15
            a2 = -st["spin"] * TAU * 0.95 + 1.2
            d1 = np.abs(y - (np.cos(a1) * 0.68 * x + np.sin(a1) * 0.68 * z))
            d2 = np.abs(y - (np.cos(a2) * 0.68 * x + np.sin(a2) * 0.68 * z) + 0.16 * np.sin(a1))
            h1 = np.clip(1.0 - d1 / (0.10 + 0.05 * st["bass"]), 0.0, 1.0)
            h2 = np.clip(1.0 - d2 / (0.11 + 0.05 * ear.thump), 0.0, 1.0)
            cross = h1 * h2
            sec = ((around - st["spin"] * 2.0) * 6.0) % 2.0
            paint(rgb, c["cornflower"], h2 * (1.0 - cross) * (sec < 1.05) * 1.02 * v_gain)
            paint(rgb, c["poppy"], h2 * (1.0 - cross) * (sec >= 0.95) * 1.02 * v_gain)
            paint(rgb, c["flame"], h1 * (1.0 - cross) * 1.05 * v_gain)
            paint(rgb, c["spark"], cross * 1.35 * v_gain)

        elif act == 2:
            # Bobs up onto the far bank! High wreath + dripping river trails + cradling hands
            bob_y = 0.65 + 0.13 * np.sin(st["hand_t"] * 2.0) + 0.08 * ear.thump
            wreath_d = np.abs(y - bob_y - 0.12 * x * np.sin(st["hand_t"]))
            wreath = np.clip(1.0 - wreath_d / 0.12, 0.0, 1.0) * np.where(z > -0.1, 1.0, 0.35)
            sec = ((around - st["spin"] * 1.4) * 6.0) % 3.0
            paint(rgb, c["cornflower"], wreath * (sec < 1.05) * 1.05 * v_gain)
            paint(rgb, c["poppy"], wreath * ((sec >= 1.0) & (sec < 2.0)) * 1.05 * v_gain)
            paint(rgb, c["rye"], wreath * (sec >= 1.95) * 0.92 * v_gain)

            pi = st["posts"]
            py = y[pi]
            below = (py < bob_y).astype(np.float32)
            drip_ph = (py * 2.6 + st["drip_t"] * (1.0 + 0.6 * st["post_lane"]) + st["post_lane"] * 3.0) % 1.0
            drop_dot = np.clip(1.0 - drip_ph * 7.5, 0.0, 1.0) * below
            paint(rgb, c["water"], drop_dot * 0.92 * v_gain, pi)
            paint(rgb, c["spark"], (drop_dot ** 2.4) * 0.72 * v_gain, pi)

            fp = st["front_posts"]
            hand_y = bob_y - 0.36 + 0.10 * st["bass"]
            cup = np.clip(1.0 - np.abs(y[fp] - hand_y) / 0.18, 0.0, 1.0)
            paint(rgb, c["rye"], cup * (0.85 + 0.35 * ear.thump) * v_gain, fp)

        else:
            # Act 3: Midsummer tide — twin horizontal wreaths breathing with sub-bass
            spread = 0.45 + 0.36 * st["bass"]
            m_hi = np.clip(1.0 - np.abs(y - spread) / 0.11, 0.0, 1.0)
            m_lo = np.clip(1.0 - np.abs(y + spread) / 0.10, 0.0, 1.0)
            sec = ((around - st["spin"] * 1.8) * 6.0) % 3.0
            paint(rgb, c["cornflower"], m_hi * (sec < 1.05) * 1.05 * v_gain)
            paint(rgb, c["poppy"], m_hi * ((sec >= 1.0) & (sec < 2.0)) * 1.05 * v_gain)
            paint(rgb, c["flame"], m_hi * (sec >= 1.95) * 1.05 * v_gain)
            paint(rgb, c["water"], m_lo * 0.80 * v_gain)
            paint(rgb, c["flame"], m_lo * (sec >= 1.95) * 0.62 * v_gain)

        # Second drop extra: sharp diagonal gold flame arc slashing across front face on bass
        if second and (fresh_drop or st["bass"] > 0.40):
            fi = st["front"]
            sweep = np.sin(st["spin"] * TAU * 1.5)
            slash = np.clip(1.0 - np.abs(x[fi] * 0.75 + y[fi] * 0.65 - sweep * 1.15) / 0.12, 0.0, 1.0)
            paint(rgb, c["flame"], slash * (0.45 + 0.65 * st["bass"]) * v_gain, fi)

        # Kick plunge: crisp gold pulse plunging down front posts on each kick
        if st["kick_t"] < 0.68:
            fp = st["front_posts"]
            ring_y = 1.05 - 2.25 * (st["kick_t"] / 0.68)
            plunge = np.clip(1.0 - np.abs(y[fp] - ring_y) * 5.2, 0.0, 1.0) * (1.0 - st["kick_t"] / 0.68)
            paint(rgb, c["flame"], plunge * 0.95 * v_gain, fp)

    # Snare / dunk water splash: crisp droplets on the front corners
    if st["splash"] > 0.08:
        ci = st["corners"]
        sp = st["splash"] * (st["grain"][ci] > 0.45) * np.where(z[ci] > 0, 1.0, 0.35) * alive * build_hold
        paint(rgb, c["water"], sp * 0.85, ci)
        paint(rgb, c["spark"], sp * (st["splash"] ** 1.5) * 0.92, ci)

    # Drop slam: bright gold whirlpool collar plunging down the cube on the drop beat
    if st["slam"] > 0.04:
        sy = 1.15 - 2.35 * (1.0 - st["slam"])
        collar = np.clip(1.0 - np.abs(y - sy) * 5.0, 0.0, 1.0) * st["slam"]
        paint(rgb, c["flame"], collar * 1.15)
        paint(rgb, c["cornflower"], np.clip(1.0 - np.abs(y - sy - 0.22) * 5.5, 0.0, 1.0) * st["slam"] * 0.85)

    rgb *= s.light

    # --- 4. HERO: Oksana's single leaning candle flame (crisp, bright, front-facing) -------------
    ca = st["candle_a"]
    lean = 0.045 * st["dir"] * (y + 1.0)
    da_lean = np.abs((around - (ca + lean) + 0.5) % 1.0 - 0.5)
    flame_h = (-0.25 if not raging else 0.55) + 0.50 * h.level + 0.48 * st["flare"]
    in_flame_y = np.clip((flame_h - y) * 6.5, 0.0, 1.0) * np.clip((y + 1.05) * 6.5, 0.0, 1.0)
    taper = 0.052 + 0.032 * h.level + 0.035 * st["flare"]
    tongue = np.clip(1.0 - da_lean / taper, 0.0, 1.0) * in_flame_y
    flick = 0.84 + 0.16 * np.sin(st["drip_t"] * 9.0 + y * 7.0)
    hero_gain = (0.82 + 0.58 * h.level + 0.52 * st["flare"]) * flick * alive * s.hero_light
    halo = np.clip(1.0 - da_lean / (taper + 0.04), 0.0, 1.0) * in_flame_y
    rgb *= (1.0 - 0.72 * halo * s.hero_light)[:, None]
    paint(rgb, c["flame"], tongue * hero_gain)
    core = np.clip(1.0 - da_lean / (taper * 0.42), 0.0, 1.0) * in_flame_y
    paint(rgb, c["spark"], core * (0.75 + 0.55 * st["flare"] + 0.42 * h.shine) * alive * s.hero_light)
