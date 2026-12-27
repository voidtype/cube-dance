"""A glass ball that writes down the sunshine: a Campbell-Stokes recorder on the wireframe cube.

A clear glass globe floats in the middle of the frame, lit only as crisp cyan-ice arcs where its
skin cuts the edges, with black air all around it. A wide, soft straw-gold sunbeam enters from one
upper side and converges through the globe onto one tight white-hot focal point crawling along a
curved dark-green card across the front face, burning a fierce red-orange ember track right through
the green. When a cloud passes in the breakdown, the beam cools and the focal point lifts off.

In the driving drum and bass sections, kicks drive golden sun-pulses into the globe, snares slash
a thin white-gold optical needle across the front face, bass swells the glass ring and ember glow,
and vocal phrases surge the focal point along the card. Before the drop, the sunbeam tightens down
to a single taut needle. At the drop it is noon with nothing in the way: the beam snaps into a
blinding vertical shaft, the focal point slices the green card end to end in one bar, and the two
severed halves curl outward up the front posts with burning tips and rising pale smoke wisps.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Metrik Remix", "artist": "Sub Focus/Metrik", "bpm": 174.0, "seconds": 254}
SWATCHES = {
    "straw": "#ffba26",
    "glass": "#52dcff",
    "card": "#069e3c",
    "ember": "#ff2c04",
    "focus": "#fff4cc",
    "smoke": "#6c90b0",
}
KNOBS = {
    "sun": Knob(1.0, 0.2, 1.6),
    "burn": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "cloud": Pad("hold", "glass"),
    "slice": Pad("fire", "focus"),
}
TAU = 2 * np.pi


def paint(rgb, tone, much, where=None):
    """Add a colour only where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * a


def stamp(rgb, tone, much, where, mix=0.85):
    """Replace underlying colour where crisp shapes sit, so green + red never washes to white."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = where[lit]
        a = much[lit].astype(np.float32)
        keep = 1.0 - mix * np.clip(a, 0.0, 1.0)
        for k in range(3):
            rgb[idx, k] = rgb[idx, k] * keep + tone[k] * a


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    # Clear glass globe slightly forward and high so its crisp skin cuts all four front edges
    globe_c = np.array([0.0, 0.24, 0.26], np.float32)
    rel = (p - globe_c).astype(np.float32)
    globe_d = np.linalg.norm(rel, axis=1).astype(np.float32)
    rel_sq = (rel * rel).sum(axis=1).astype(np.float32)

    # Precompute index subsets for fast frame rendering
    globe_idx = np.flatnonzero(np.abs(globe_d - 1.72) < 0.34)
    upper_idx = np.flatnonzero(ny > 0.15)
    post_idx = np.flatnonzero(at.post)
    front_idx = np.flatnonzero(nz > 0.68)
    top_idx = np.flatnonzero(ny > 0.82)

    # Curved dark-green recorder card along the front bottom rail + lower front posts (a crisp U cradle)
    front_bottom = (nz > 0.68) & (ny < -0.80)
    front_lpost = (nz > 0.68) & (nx < -0.80) & (ny <= 0.18)
    front_rpost = (nz > 0.68) & (nx > 0.80) & (ny <= 0.18)
    card_idx = np.flatnonzero(front_bottom | front_lpost | front_rpost)
    cx, cy = nx[card_idx], ny[card_idx]
    u_card = np.where(
        cy < -0.80,
        cx * 0.62,
        np.sign(cx) * (0.62 + np.clip((cy + 0.84) / 1.02, 0.0, 1.0) * 0.38),
    ).astype(np.float32)

    # Front posts (for curling severed card halves and rising smoke)
    fpost_idx = np.flatnonzero(at.post & (nz > 0.68))
    bpost_idx = np.flatnonzero(at.post & (nz < -0.68))

    # Front-face polar coordinates for thin snare optical needles
    front_ang = np.arctan2(ny[front_idx] - 0.12, nx[front_idx]).astype(np.float32)

    return {
        "hero": Hero("voice", 360, 1080),
        "score": Score(),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "rel": rel,
        "rel_sq": rel_sq,
        "globe_d": globe_d,
        "globe_idx": globe_idx,
        "globe_gd": globe_d[globe_idx],
        "globe_front": np.where(nz[globe_idx] > 0.45, 1.0, 0.38).astype(np.float32),
        "globe_ph": (3.0 * nx[globe_idx] + 2.4 * ny[globe_idx]).astype(np.float32),
        "upper_idx": upper_idx,
        "upper_rel": rel[upper_idx],
        "upper_sq": rel_sq[upper_idx],
        "post_idx": post_idx,
        "fpost_idx": fpost_idx,
        "bpost_idx": bpost_idx,
        "front_idx": front_idx,
        "top_idx": top_idx,
        "card_idx": card_idx,
        "u_card": u_card,
        "front_ang": front_ang,
        "grain": at.grain.astype(np.float32),
        "lane": at.lane.astype(np.float32),
        # dynamic state
        "clock": 0.0,
        "pos": -0.78,
        "dir": 1.0,
        "burn_lo": -0.78,
        "burn_hi": -0.78,
        "cloud": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "snare_ang": 0.3,
        "bass": 0.0,
        "flare": 0.0,
        "slice_age": 99.0,
        "noon": 0.0,
        "burst": 99.0,
        "was_drive": 0.0,
        "slice_cd": 9.0,
        "smoke_t": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, pos=-0.78, dir=1.0, burn_lo=-0.78, burn_hi=-0.78,
            cloud=0.0, kick=9.0, snare=9.0, bass=0.0, flare=0.0,
            slice_age=99.0, noon=0.0, burst=99.0, was_drive=0.0, slice_cd=9.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)
    k_sun = f.knob["sun"]
    k_burn = f.knob["burn"]

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["slice_cd"] += dt
    st["slice_age"] += beats
    st["burst"] += beats

    if ear.snap:
        st["snare_ang"] = (st["snare_ang"] + 1.18) % TAU

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.50)

    if s.drive > 0.65 and st["was_drive"] < 0.45 and st["burst"] > 12.0:
        st["burst"] = 0.0
    st["was_drive"] += (s.drive - st["was_drive"]) * (1.0 - np.exp(-beats / 2.0))

    # Drop (Noon): beam snaps down to a needle, slices the card end-to-end in 1 bar
    if s.drop:
        st["slice_age"] = 0.0
        st["noon"] = 1.0
        st["pos"] = -0.96
        st["dir"] = 1.0
        st["burn_lo"], st["burn_hi"] = -0.96, -0.96

    if f.pad["slice"].pressed and st["slice_cd"] > 0.45:
        st["slice_cd"] = 0.0
        st["slice_age"] = 0.0

    noon_goal = 1.0 if (s.drops > 0 and (s.storm > 0.45 or s.since < 40)) else 0.0
    st["noon"] += (noon_goal - st["noon"]) * (1.0 - np.exp(-beats / (0.35 if noon_goal > st["noon"] else 3.0)))
    noon = st["noon"]

    # Cloud passes in breakdowns or via the cloud hold pad
    cloud_goal = 1.0 if f.pad["cloud"].held else (0.78 if (s.calm > 4.0 and noon < 0.3 and h.level < 0.35) else 0.0)
    st["cloud"] += (cloud_goal - st["cloud"]) * (1.0 - np.exp(-beats / (1.2 if cloud_goal > st["cloud"] else 0.45)))
    clear = 1.0 - 0.80 * st["cloud"]

    # Pre-drop tightening over the last 16 beats before the chorus drop
    build_tight = 0.0
    if s.togo < 16.0 and s.since > 8.0:
        build_tight = float(np.clip((16.0 - s.togo) / 14.0, 0.0, 1.0))

    block = (s.scene if s.drops else ear.beats // 32) % 4
    drive = s.drive
    active = max(drive, noon)

    # Focal point crawls along the front curved card (-0.96 .. +0.96)
    if st["slice_age"] < 4.0:
        st["pos"] = -0.96 + 1.92 * min(1.0, st["slice_age"] / 3.8)
        st["burn_lo"], st["burn_hi"] = -0.96, st["pos"]
    else:
        speed = (0.045 + 0.105 * active + 0.075 * h.level) * (1.0 - 0.65 * st["cloud"]) * (1.0 - 0.72 * build_tight)
        st["pos"] += st["dir"] * beats * speed * way
        if h.note and clear > 0.35 and build_tight < 0.5:
            st["pos"] += st["dir"] * (0.065 + 0.055 * active)
        if st["pos"] > 0.94:
            st["pos"], st["dir"] = 0.94, -1.0
            st["burn_lo"], st["burn_hi"] = 0.94, 0.94
        elif st["pos"] < -0.94:
            st["pos"], st["dir"] = -0.94, 1.0
            st["burn_lo"], st["burn_hi"] = -0.94, -0.94
        st["burn_lo"] = min(st["burn_lo"], st["pos"])
        st["burn_hi"] = max(st["burn_hi"], st["pos"])

    if build_tight > 0.05:
        st["pos"] += (0.0 - st["pos"]) * (1.0 - np.exp(-beats / 1.5)) * build_tight

    cool_rate = 0.045 / max(0.25, k_burn)
    st["burn_lo"] += (st["pos"] - st["burn_lo"]) * min(1.0, beats * cool_rate)
    st["burn_hi"] += (st["pos"] - st["burn_hi"]) * min(1.0, beats * cool_rate)

    pre_hold = 1.0 - 0.58 * build_tight
    nx, ny, nz = st["nx"], st["ny"], st["nz"]

    # --- 1. THE SUNBEAM: directional straw beam entering from ONE upper side (black air elsewhere)
    sun_x = -0.78 * st["pos"] + (0.26 * np.sin(st["clock"] * 0.14) if block in (1, 3) else 0.0)
    sun_y = 0.88 + 0.12 * noon
    sun_z = -0.45 * (1.0 - 0.88 * noon)
    sun_dir = np.array([sun_x, sun_y, sun_z], np.float32)
    sun_dir /= np.linalg.norm(sun_dir) + 1e-6

    ui = st["upper_idx"]
    u_proj = st["upper_rel"] @ sun_dir
    u_perp = np.sqrt(np.maximum(0.0, st["upper_sq"] - u_proj * u_proj))

    if noon > 0.35 or st["slice_age"] < 4.5:
        # Noon: razor-sharp blinding vertical needle cutting through top centre + tight golden collar
        n_w = (0.24 + 0.10 * ear.thump) * k_sun
        needle = np.clip(1.0 - u_perp / max(0.12, n_w), 0.0, 1.0) ** 1.5
        collar = np.clip(1.0 - u_perp / max(0.28, 0.52 * k_sun), 0.0, 1.0) * (u_proj > 0.25)
        n_lvl = max(noon, float(np.clip(1.0 - st["slice_age"] / 4.5, 0.0, 1.0))) * alive * clear
        paint(rgb, c["straw"], collar * n_lvl * (0.55 + 0.30 * ear.thump), ui)
        paint(rgb, c["focus"], needle * n_lvl * 1.15, ui)
    else:
        # Wide soft straw beam ONLY on the sunward upper side (keeps >70% of upper frame dark!)
        beam_w = (0.64 - 0.38 * build_tight) * k_sun
        sun_side = np.clip((u_proj - 0.15) / 0.55, 0.0, 1.0)
        soft_beam = np.clip(1.0 - u_perp / max(0.14, beam_w), 0.0, 1.0) ** 1.3 * sun_side
        mote = 0.80 + 0.20 * np.sin(5.5 * u_proj - 1.3 * st["clock"])
        beam_lvl = (0.48 + 0.36 * drive + 0.28 * ear.thump * drive) * alive * clear * pre_hold
        paint(rgb, c["straw"], soft_beam * mote * beam_lvl, ui)

    # Kick shaft: crisp thin golden wave converging down the front & side posts into the globe
    if st["kick"] < 0.85 and active > 0.2 and build_tight < 0.7:
        pi = st["post_idx"]
        wave_r = 2.35 - 1.85 * st["kick"]
        shaft = np.clip(1.0 - np.abs(st["globe_d"][pi] - wave_r) / 0.22, 0.0, 1.0)
        shaft *= np.clip(0.85 - st["kick"], 0.0, 1.0) / 0.85
        fb = np.where(nz[pi] > 0.3, 1.0, 0.35 + 0.30 * noon)
        paint(rgb, c["straw"], shaft * fb * active * alive * clear * pre_hold * (0.90 + 0.25 * noon), pi)

    # --- 2. THE CLEAR GLASS GLOBE: crisp, narrow cyan-ice arcs where the sphere cuts the frame ---
    gi = st["globe_idx"]
    g_rad = 1.72 + 0.07 * st["bass"] * active + 0.04 * ear.thump * active
    g_thick = 0.075 + 0.045 * st["bass"] * active + 0.035 * noon
    globe_rim = skin(st["globe_gd"] - g_rad, g_thick)
    glint = 0.52 + 0.48 * np.square(np.sin(st["globe_ph"] - 0.7 * st["clock"]))
    globe_lvl = (0.55 + 0.32 * active + 0.28 * st["bass"] * active) * alive * st["globe_front"] * (0.42 + 0.58 * pre_hold)
    paint(rgb, c["glass"], globe_rim * glint * globe_lvl, gi)

    # Scene 2 in driving/noon: one crisp refracted straw ring expanding from the globe on front edges
    if block == 2 and active > 0.45 and build_tight < 0.6:
        fi = st["front_idx"]
        ring_r = 1.48 + ((st["clock"] % 4.0) / 4.0) * 0.82
        caustic = skin(st["globe_d"][fi] - ring_r, 0.085)
        paint(rgb, c["straw"], caustic * active * alive * clear * pre_hold * 0.72, fi)

    # --- 3. THE DARK-GREEN CARD & BURNT EMBER TRACK (and severed curling halves at noon) ---------
    ci = st["card_idx"]
    u = st["u_card"]
    if st["slice_age"] < 4.0:
        # Noon cut: blinding focal point slices left-to-right across the card in 1 bar
        cut_done = u < st["pos"]
        intact = (~cut_done).astype(np.float32)
        stamp(rgb, c["card"], intact * 0.88 * alive, ci, mix=0.9)
        cut_edge = np.clip(1.0 - np.abs(u - st["pos"]) / 0.16, 0.0, 1.0)
        ember_cut = cut_done.astype(np.float32) * 0.75 + cut_edge * 0.95
        stamp(rgb, c["ember"], ember_cut * alive, ci, mix=0.92)
    elif noon > 0.30:
        # After the cut: the two severed halves of the green card curl outward up the two FRONT posts
        # with burning red-orange tips, leaving black empty space on the severed middle rail!
        curl = min(1.0, max(0.0, (st["slice_age"] - 3.5) / 5.5))
        st["smoke_t"] += beats * (0.60 + 0.45 * drive) * way

        fpi = st["fpost_idx"]
        fy = ny[fpi]
        # Each half is a crisp ~0.55m green curled strip climbing its front post
        curl_y = -0.68 + 1.25 * curl + 0.14 * np.sin(st["clock"] * 0.75 + np.sign(nx[fpi]) * 1.5)
        body = np.clip((0.30 - np.abs(fy - curl_y)) * 14.0, 0.0, 1.0)
        tip = np.clip((0.10 - np.abs(fy - (curl_y - 0.28))) * 20.0, 0.0, 1.0)
        stamp(rgb, c["card"], body * noon * alive * (0.78 + 0.24 * ear.thump), fpi, mix=0.9)
        stamp(rgb, c["ember"], tip * noon * alive * (0.95 + 0.40 * st["bass"]), fpi, mix=0.95)

        # Crisp pale-blue smoke wisps curling UP above the burning card halves along the front posts & back posts
        above = fy > (curl_y + 0.18)
        wisp_f = above * np.clip(np.sin(4.2 * fy - 1.6 * st["smoke_t"] + 5.0 * st["lane"][fpi]) - 0.38, 0.0, 1.0) * 1.6
        paint(rgb, c["smoke"], wisp_f * noon * alive * (0.72 + 0.35 * ear.air), fpi)

        bpi = st["bpost_idx"]
        by = ny[bpi]
        wisp_b = (by > -0.2) * np.clip(np.sin(3.8 * by - 1.4 * st["smoke_t"] + 5.0 * st["lane"][bpi]) - 0.48, 0.0, 1.0) * 1.5
        paint(rgb, c["smoke"], wisp_b * noon * alive * 0.55, bpi)

        # Two smouldering ember stubs left at the far outer bottom corners where the card split
        stubs = (np.abs(u) > 0.52).astype(np.float32) * (0.65 + 0.35 * np.sin(8.0 * u - 2.0 * st["clock"]))
        stamp(rgb, c["ember"], stubs * noon * alive * (0.68 + 0.35 * st["bass"]), ci, mix=0.9)
    else:
        # Intact crisp dark-green recorder card strip along the front lower U-cradle
        card_lvl = (0.72 + 0.22 * drive) * alive * (0.35 + 0.65 * pre_hold)
        stamp(rgb, c["card"], np.full(ci.size, card_lvl, np.float32), ci, mix=0.9)

        # Burnt ember line crawled by the focal point — REPLACES the green card underneath so it reads pure red-orange!
        in_burn = (u >= st["burn_lo"] - 0.03) & (u <= st["burn_hi"] + 0.03)
        dist_tip = np.abs(u - st["pos"])
        burn_span = max(0.14, (0.36 + 0.36 * drive) * k_burn)
        ember_line = in_burn.astype(np.float32) * np.clip(1.0 - dist_tip / (burn_span * 2.0), 0.22, 1.0)
        ember_line *= (0.72 + 0.28 * np.sin(14.0 * u - 2.6 * st["clock"]))
        ember_lvl = (0.75 + 0.40 * st["bass"] * drive + 0.28 * ear.thump * drive) * alive * clear * (0.45 + 0.55 * pre_hold)
        stamp(rgb, c["ember"], ember_line * ember_lvl, ci, mix=0.94)

    # --- 4. SNARE LENS-FLARE & NOON CROSS-NEEDLES (crisp thin rays, lots of dark around them) ----
    if st["snare"] < 0.60 and active > 0.25 and build_tight < 0.8:
        fi = st["front_idx"]
        ang_diff = np.abs(((st["front_ang"] - st["snare_ang"] + np.pi / 2) % np.pi) - np.pi / 2)
        ray = np.clip(1.0 - ang_diff / (0.12 + 0.06 * noon), 0.0, 1.0)
        decay = np.exp(-st["snare"] / 0.18)
        paint(rgb, c["focus"], ray * decay * active * alive * clear * pre_hold * (0.85 + 0.25 * noon), fi)

    if st["burst"] < 2.2:
        fi = st["front_idx"]
        b_rad = 0.55 + 1.15 * st["burst"]
        b_shell = skin(st["globe_d"][fi] - b_rad, 0.14) * np.clip(1.0 - st["burst"] / 2.2, 0.0, 1.0)
        paint(rgb, c["focus"], b_shell * alive * 0.95, fi)

    if noon > 0.35 and block in (1, 3):
        # Sharp sweeping diagonal noon needle on the front face only (keeps back dark)
        fi = st["front_idx"]
        sweep = np.sin(st["clock"] * (0.55 if block == 1 else 0.85)) * 0.85
        n1 = np.clip(1.0 - np.abs(nx[fi] - ny[fi] * 0.65 - sweep) / 0.11, 0.0, 1.0)
        paint(rgb, c["straw"], n1 * noon * alive * 0.85, fi)

    # Crisp focal sparks on hi-hats (front half only)
    if ear.air > 0.3 and active > 0.25 and clear > 0.3:
        fi = st["front_idx"]
        sp = ((st["grain"][fi] + 0.37 * int(st["clock"] * 4)) % 1.0) < (0.014 * ear.air * active * (1.0 + 0.8 * noon))
        sp_i = fi[sp]
        if sp_i.size:
            rgb[sp_i] = np.maximum(rgb[sp_i], c["focus"] * (0.80 * alive * pre_hold))

    rgb *= s.light

    # --- 5. THE HERO: ONE BLINDING WHITE-HOT FOCAL POINT (always crisp on the front face) --------
    f_width = (0.075 + 0.065 * st["flare"] + 0.035 * ear.thump * active + 0.045 * noon) * (1.0 - 0.30 * build_tight) * k_burn
    f_dist = np.abs(u - st["pos"])
    core = np.clip(1.0 - f_dist / max(0.045, f_width), 0.0, 1.0)
    halo = np.clip(1.0 - f_dist / max(0.10, f_width * 2.1), 0.0, 1.0)

    if st["cloud"] > 0.45 and noon < 0.25:
        fi = st["front_idx"]
        glint_spot = np.clip(1.0 - np.abs(nx[fi] - st["pos"] * 0.7) / 0.16, 0.0, 1.0) * (ny[fi] > 0.5)
        paint(rgb, c["glass"], glint_spot * st["cloud"] * (0.42 + 0.45 * h.level) * alive * s.hero_light, fi)

    f_power = (0.85 + 0.50 * st["flare"] + 0.30 * h.level + 0.45 * noon) * alive * clear * s.hero_light
    if st["slice_age"] < 4.2:
        f_power = 1.45 * alive * s.hero_light
    stamp(rgb, c["ember"], halo * (0.72 * f_power), ci, mix=0.85)
    stamp(rgb, c["focus"], core * f_power, ci, mix=0.98)

    # At noon, crisp zenith sun-point on the top front rail
    if noon > 0.35:
        fi = st["front_idx"]
        zenith = np.clip(1.0 - np.abs(nx[fi] - st["pos"] * 0.30) / (0.18 + 0.10 * st["flare"]), 0.0, 1.0) * (ny[fi] > 0.80)
        stamp(rgb, c["focus"], zenith * noon * (0.85 + 0.35 * st["flare"]) * alive * s.hero_light, fi, mix=0.92)

    f.light("cloud", c["glass"], 0.25 + 0.75 * st["cloud"])
    f.light("slice", c["focus"], 0.25 + 0.75 * max(noon, float(st["slice_age"] < 4.0)))
