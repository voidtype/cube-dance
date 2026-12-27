"""Everybody's earrings go into the fire for a golden calf.

Small gold hoops and trailing chains drop from the roof down the posts, one per piano chord, into
a low crimson crucible along the floor. Out of the fire a square-shouldered beast rises hoof by
hoof on the front face, dull ochre hardening to bright yellow with sharp golden horns at the top
front corners, while thin plum shadows bow low along the sides on every beat.

Before a drop the crucible narrows to a tight smoldering coal and the calf's knees begin to quiver.
At the drop its legs go soft: the golden shoulders plunge straight down the front posts and burst
across the floor as sloshing bright liquid gold, while the bowing plum shadows straighten up tall
and dance on the posts across four eight-bar figures. Even drops throw plum dancer arches across the
roofline while golden drips pour down from all four upper corners.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Idolatry", "artist": "Luis Radio", "bpm": 123.0, "seconds": 378}
SWATCHES = {
    "crucible": "#e81410",
    "ochre": "#c87b08",
    "gold": "#ffbe08",
    "glint": "#fff49c",
    "plum": "#a022f0",
}
KNOBS = {
    "melt": Knob(1.0, 0.2, 1.5),
    "gold": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "offering": Pad("fire", "glint"),
    "bow": Pad("hold", "plum"),
}
HALF = 1.3
POST_XZ = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))


def paint(rgb, idx, tone, amt):
    j = np.flatnonzero(amt > 0.008)
    if j.size:
        rgb[idx[j]] += tone * amt[j].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = z > 0.90
    posts = [
        np.flatnonzero(cube.posts & (np.sign(x) == sx) & (np.sign(z) == sz))
        for sx, sz in POST_XZ
    ]
    return {
        "hero": Hero("stab", 310, 1200),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "posts": posts,
        "top_front": np.flatnonzero(cube.rails & front & (y > 0.90)),
        "bot_front": np.flatnonzero(cube.rails & front & (y < -0.90)),
        "bot_rails": np.flatnonzero(cube.rails & (y < -0.90)),
        "top_rails": np.flatnonzero(cube.rails & (y > 0.90)),
        "front_top_corners": np.flatnonzero(cube.corners & front & (y > 0.85)),
        "all_top_corners": np.flatnonzero(cube.corners & (y > 0.85)),
        "bot_corners": np.flatnonzero(cube.corners & (y < -0.85)),
        "clock": 0.0,
        "kick": 0.0,
        "snap": 0.0,
        "bass": 0.0,
        "cast": 0.14,
        "melt": 0.0,
        "sag": 0.0,
        "splash": 0.0,
        "was_raging": False,
        "rings": [],
        "ring_pick": 0,
        "splashes": [],
        "chord_x": 0.0,
        "chord": 0.0,
    }


def spawn_ring(st, post_idx=None):
    if post_idx is None:
        order = (0, 1, 0, 1, 2, 3)
        post_idx = order[st["ring_pick"] % len(order)]
        st["ring_pick"] += 1
    st["rings"] = st["rings"][-5:] + [[post_idx, 1.25, 0.0]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["splashes"].clear()
        st.update(kick=0.0, snap=0.0, bass=0.0, cast=0.14, melt=0.0, sag=0.0, splash=0.0, chord=0.0, was_raging=False)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = max(0.30, min(1.0, 3.0 * f.energy))
    melt_k = f.knob["melt"]
    gold_k = f.knob["gold"]
    force_bow = f.pad["bow"].held

    st["kick"] = 1.0 if (ear.kick or s.drop) else st["kick"] * np.exp(-beats / 0.48)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.48)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))

    if h.note:
        spawn_ring(st)
        st["chord"] = 1.0
        st["chord_x"] = (h.pitch * 2.0 - 1.0) * 1.00
    else:
        st["chord"] = max(st["chord"] * np.exp(-beats / 0.45), 0.35 * h.level if h.on else 0.0)
    if f.pad["offering"].pressed:
        spawn_ring(st, 0)
        spawn_ring(st, 1)
        st["chord"] = 1.0

    raging = (s.storm > 0.55 and s.drops > 0) and not force_bow
    near_drop = (s.togo < 12.0) and not raging and not force_bow
    squeeze = float(np.clip(1.0 - s.togo / 12.0, 0.0, 1.0)) if near_drop else 0.0

    if s.drop:
        st["melt"] = 1.0
        st["sag"] = 0.0
        st["splash"] = 1.0
        spawn_ring(st, 0)
        spawn_ring(st, 1)
    if st["was_raging"] and not raging:
        # Returning to a verse/build: recast the calf from the crucible hoof by hoof
        st["cast"] = 0.22
    st["was_raging"] = raging

    st["splash"] *= np.exp(-beats / 2.4)
    want_melt = 1.0 if raging else 0.0
    st["melt"] += (want_melt - st["melt"]) * (1.0 - np.exp(-beats / (0.25 if raging else 1.8)))

    if raging:
        st["sag"] = min(1.0, st["sag"] + beats / 2.0)
    else:
        st["sag"] = max(0.0, st["sag"] - beats / 3.0)
        # Gradual hoof-by-hoof casting across the verse/intro (takes ~96 beats or ~40 offerings to reach full horns)
        target_cast = min(1.0, 0.16 + s.opened / 110.0)
        if near_drop:
            target_cast = max(target_cast, 0.92)
        st["cast"] += (target_cast - st["cast"]) * (1.0 - np.exp(-beats / 12.0))

    new_rings = []
    for r in st["rings"]:
        r[2] += beats
        r[1] -= beats * (1.65 if not raging else 2.35)
        if r[1] <= -1.22:
            st["splashes"] = st["splashes"][-4:] + [[r[0], 0.0]]
            st["cast"] = min(1.0, st["cast"] + 0.018)
        else:
            new_rings.append(r)
    st["rings"] = new_rings
    for sp in st["splashes"]:
        sp[1] += beats
    st["splashes"] = [sp for sp in st["splashes"] if sp[1] < 1.0]

    p, x, y, z = st["p"], st["x"], st["y"], st["z"]
    melted = st["melt"]
    solid = 1.0 - melted
    go = max(s.drive, 1.0 if raging else 0.0)
    even_drop = s.drops > 0 and s.drops % 2 == 0
    act = (s.scene + (1 if even_drop else 0)) % 4
    pre_scale = (1.0 - 0.56 * squeeze) * (0.76 if not raging else 1.0)

    # --- 1. Low red crucible (pre-drop) -> Rich golden liquid floor (drop) ---
    if solid > 0.03:
        bf = st["bot_front"]
        cruc_w = (0.30 + 0.32 * (1.0 - squeeze)) if near_drop else (0.64 + 0.38 * st["bass"])
        bed = np.clip((cruc_w - np.abs(x[bf])) * 8.0, 0.0, 1.0)
        coal = 0.50 + 0.50 * np.sin(5.2 * x[bf] - 1.6 * st["clock"])
        paint(rgb, bf, c["crucible"], bed * coal * (0.55 + 0.45 * st["kick"]) * solid * pre_scale * alive)

    if melted > 0.03:
        # Sloshing saturated molten gold along the bottom rails (rich gold, never clipped flat white!)
        br = st["bot_rails"]
        dist = (HALF - z[br]) * 0.50 + np.abs(x[br]) * 0.38
        wave = np.clip(np.sin(3.6 * dist - 2.8 * st["clock"]) * 1.5 + 0.40, 0.0, 1.0)
        # Keep a warm ochre base on the front floor so the liquid pool never vanishes mid-wave
        front_b = z[br] > 0.85
        pool = np.where(front_b, 0.28 + 0.72 * wave, wave * 0.80)
        crest = np.clip((wave - 0.82) * 5.0, 0.0, 1.0)
        boost = (0.72 + 0.34 * st["kick"] + 0.28 * st["bass"] + 0.35 * st["splash"]) * melt_k
        paint(rgb, br, c["gold"], pool * boost * melted * alive * gold_k)
        paint(rgb, br, c["glint"], crest * (0.35 + 0.30 * st["kick"]) * front_b * melted * alive)
        # Bottom corners: crimson crucible rim on odd drops, molten ochre on even drops
        bc_col = c["ochre"] if even_drop else c["crucible"]
        paint(rgb, st["bot_corners"], bc_col, np.full(st["bot_corners"].size, (0.35 + 0.60 * st["kick"]) * melted * alive, np.float32))

    # --- 2. The Golden Calf on the Front Face (rises hoof by hoof -> buckles & collapses at drop) ---
    calf_vis = solid + (1.0 - st["sag"]) * melted
    if calf_vis > 0.03:
        rise = st["cast"] * (1.0 - 0.88 * st["sag"] * melted)
        top_y = -1.00 + 2.10 * rise
        heat = float(np.clip((st["cast"] - 0.40) / 0.50, 0.0, 1.0))
        calf_tone = c["ochre"] * (1.0 - heat) + c["gold"] * heat
        for k in (0, 1):
            idx = st["posts"][k]
            yp = y[idx]
            quiver = 0.08 * np.sin(st["clock"] * 12.0) * squeeze
            hoof = np.clip(((-0.68 + quiver) - yp) * 14.0, 0.0, 1.0) * (yp > -1.24)
            # Upper shoulder block appears once cast climbs past the knees
            if rise > 0.32:
                sh_h = 0.52 * min(1.0, (rise - 0.32) / 0.45)
                shoulder = np.clip((top_y - yp) * 10.0, 0.0, 1.0) * np.clip((yp - (top_y - sh_h)) * 10.0, 0.0, 1.0)
            else:
                shoulder = 0.0
            body = np.maximum(hoof * 0.80, shoulder * (0.68 + 0.42 * st["kick"]))
            paint(rgb, idx, calf_tone, body * calf_vis * pre_scale * alive * gold_k * (1.30 if melted > 0.2 else 1.0))
        if rise > 0.78:
            horn_amt = np.clip((rise - 0.78) / 0.20, 0.0, 1.0) * calf_vis * pre_scale * alive * gold_k
            tf = st["top_front"]
            sh_bar = (np.abs(x[tf]) > 0.68).astype(np.float32) * (0.65 + 0.35 * st["kick"])
            paint(rgb, tf, calf_tone, sh_bar * horn_amt)
            paint(rgb, st["front_top_corners"], c["gold"], np.full(st["front_top_corners"].size, horn_amt * (0.72 + 0.35 * st["kick"]), np.float32))

    # --- 3. Plum Shadows: bowing low pre-drop -> straightening tall & dancing at drop ---
    if solid > 0.03:
        bow_depth = 0.38 * st["kick"] + 0.35 * st["snap"] + (0.45 if force_bow else 0.0)
        bow_top = -0.25 - 0.50 * bow_depth - 0.30 * squeeze
        for k in (2, 3):
            idx = st["posts"][k]
            yp = y[idx]
            hunched = np.clip((bow_top - yp) * 11.0, 0.0, 1.0) * np.clip((yp + 1.15) * 14.0, 0.0, 1.0)
            paint(rgb, idx, c["plum"], hunched * (0.55 + 0.40 * go) * solid * pre_scale * alive)
        if not near_drop and st["cast"] < 0.75:
            # Small bowing figure cues on front posts only while calf is still low
            for k in (0, 1):
                idx = st["posts"][k]
                yp = y[idx]
                nod = np.clip((0.14 - np.abs(yp - (-0.25 - 0.24 * st["snap"]))) * 16.0, 0.0, 1.0)
                paint(rgb, idx, c["plum"], nod * 0.50 * solid * pre_scale * alive)

    if melted > 0.03:
        beat_step = int(st["clock"])
        for k in range(4):
            idx = st["posts"][k]
            yp = y[idx]
            is_front = k < 2
            if act == 0:
                phase = np.pi * (st["clock"] * 0.5 + (0.5 if k % 2 else 0.0))
                leap = max(0.0, np.sin(phase))
                foot_y = -0.82 + 0.34 * leap
                head_y = min(1.20, foot_y + 1.05 + 0.35 * st["kick"])
                vis = 1.12 if is_front else 0.65
            elif act == 1:
                lead_k = (beat_step // 2) % 4
                active = (k == lead_k) or (k == (lead_k + 1) % 4) or (is_front and st["kick"] > 0.30)
                foot_y = -0.84 + 0.26 * st["kick"]
                head_y = 1.16 if active else 0.20
                vis = (1.15 if active else 0.38) * (1.10 if is_front else 0.80)
            elif act == 2:
                foot_y = -0.78
                head_y = 0.70 + 0.52 * max(st["snap"], st["kick"])
                vis = 1.08 if is_front else 0.78
            else:
                jump = abs(np.sin(np.pi * st["clock"] * 0.5 + (0.0 if is_front else np.pi / 2)))
                foot_y = -0.86 + 0.38 * jump
                head_y = min(1.22, foot_y + 1.18)
                vis = 1.15 if is_front else 0.75

            body = np.clip((head_y - yp) * 14.0, 0.0, 1.0) * np.clip((yp - foot_y) * 14.0, 0.0, 1.0)
            waist = 1.0 - 0.70 * np.clip((0.09 - np.abs(yp - (foot_y + 0.42))) * 22.0, 0.0, 1.0)
            paint(rgb, idx, c["plum"], body * waist * vis * (0.72 + 0.42 * st["kick"]) * melted * alive)

        if even_drop or act == 2:
            # Raised plum arms arching across the top rails on claps + golden melt drips from upper corners
            tr = st["top_rails"]
            arms = (np.abs(x[tr]) > 0.58).astype(np.float32) * (0.50 + 0.65 * st["snap"])
            paint(rgb, tr, c["plum"], arms * melted * alive)
            if even_drop:
                # Molten gold beads dripping rhythmically down from all 4 top corners
                drip_y = 1.25 - ((st["clock"] * 0.55) % 1.0) * 2.35
                for k in range(4):
                    idx = st["posts"][k]
                    dy = 1.25 - ((st["clock"] * 0.55 + 0.25 * k) % 1.0) * 2.35
                    bead = np.clip((0.18 - np.abs(y[idx] - dy)) * 15.0, 0.0, 1.0)
                    paint(rgb, idx, c["gold"], bead * 0.95 * melted * alive * gold_k)
            if act == 2:
                q = turned(p, st["clock"] * 0.25, 0.26 * np.sin(st["clock"] * 0.6), 0.22, at=(0.0, -0.74, 0.0))
                sl = inside(slab(q, 0.12))
                si = np.flatnonzero(sl > 0.02)
                if si.size:
                    rgb[si] += c["gold"] * (sl[si] * 0.60 * melted * alive * melt_k)[:, None]
        else:
            hat = np.clip(2.4 * ear.air - 0.14, 0.0, 1.0)
            paint(rgb, st["front_top_corners"], c["gold"], np.full(st["front_top_corners"].size, (0.28 + 0.62 * hat + 0.35 * st["splash"]) * melted * alive * gold_k, np.float32))

    # --- 4. Splash rings where fallen earrings hit the floor ---
    for post_k, age in st["splashes"]:
        fade = np.clip(1.0 - age / 0.95, 0.0, 1.0)
        sx, sz = POST_XZ[post_k]
        br = st["bot_rails"]
        dist = np.hypot(x[br] - sx * HALF, z[br] - sz * HALF)
        ring = np.clip((0.22 - np.abs(dist - 0.95 * age)) * 12.0, 0.0, 1.0)
        paint(rgb, br, c["glint"], ring * fade * (0.75 if raging else 0.60) * alive * gold_k)

    rgb *= s.light * (1.0 - 0.28 * h.shine * (0.4 if raging else 0.75))

    # --- 5. Hero: Falling gold hoops & chains down the posts + tight chord glint along front roof ---
    for post_k, ry, age in st["rings"]:
        idx = st["posts"][post_k]
        yp = y[idx]
        hoop = np.clip((0.14 - np.abs(yp - ry)) * 16.0, 0.0, 1.0)
        chain = np.clip((0.32 - (yp - ry)) * 8.0, 0.0, 1.0) * (yp > ry + 0.10) * (np.sin(yp * 26.0) > 0.1)
        hl = s.hero_light * alive * gold_k
        paint(rgb, idx, c["glint"], hoop * hl * 1.25)
        paint(rgb, idx, c["gold"], chain * hl * 0.72)

    if st["chord"] > 0.06:
        tf = st["top_front"]
        bar = np.clip((0.18 + 0.18 * st["chord"] - np.abs(x[tf] - st["chord_x"])) * 13.0, 0.0, 1.0)
        paint(rgb, tf, c["glint"], bar * st["chord"] * s.hero_light * alive * 1.15)
