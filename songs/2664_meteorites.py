"""What's inside a meteorite: a lump of burnt black iron has come to rest in the frame, dull as coal,
and a thin saw line takes a slice off the front. The cut face is blank, bright steel. Then acid is
washed over it, and slowly, a stroke to each phrase of the voice, long crossed bands come up, straw,
silver and slate, all at the same few angles, a pattern that took millions of years to cool. The
drop etches straight through, and the bands shoot out of the slice and lock across all eight corners."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Meteorites",
    "artist": "London Elektricity, Elsa Esmeralda",
    "bpm": 173.0,
    "seconds": 369,
}
SWATCHES = {
    "coal": "#505460",
    "steel": "#dceaf8",
    "straw": "#f0d47c",
    "slate": "#4478b4",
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

    front_all = np.flatnonzero(front)
    front_corners = np.flatnonzero(at.corner & front)
    all_corners = np.flatnonzero(at.corner)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    # Depth edges shooting back from the front slice to lock across all 8 corners on the drop!
    shoot_edges = np.flatnonzero((floor | roof) & (np.abs(px) > 0.78) & (pz <= 0.62))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    fy01 = np.ascontiguousarray(((fy + 1.0) * 0.5).astype(np.float32))
    se_z = np.ascontiguousarray(((0.62 - pz[shoot_edges]) / 1.62).astype(np.float32))

    # Three iconic 60-degree crossed Widmanstätten octahedral crystal axes on the front slice!
    ax1 = fx * np.float32(0.866) + fy * np.float32(0.500)
    ax2 = fx * np.float32(0.866) - fy * np.float32(0.500)
    ax3 = fy
    band_straw = np.clip((np.sin(ax1 * np.float32(14.5)) - np.float32(0.32)) * np.float32(2.4), 0.0, 1.0).astype(np.float32)
    band_steel = np.clip((np.sin(ax2 * np.float32(14.5) + np.float32(1.05)) - np.float32(0.32)) * np.float32(2.4), 0.0, 1.0).astype(np.float32)
    band_slate = np.clip((np.sin(ax3 * np.float32(13.5) + np.float32(2.10)) - np.float32(0.28)) * np.float32(2.4), 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 387, 785),
        "score": Score(),
        "front_all": front_all,
        "front_corners": front_corners,
        "all_corners": all_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "shoot_edges": shoot_edges,
        "fy01": fy01,
        "se_z": se_z,
        "band_straw": band_straw,
        "band_steel": band_steel,
        "band_slate": band_slate,
        "phase": 0.0,
        "etch_t": 9.0,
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
        st["etch_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    etched = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - etched
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    if s.drop:
        st["etch_t"] = 0.0
    st["etch_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: SAW LINE SLICES COAL IRON -> ACID ETCHES CROSSED CRYSTAL BANDS -----
    if calm > 0.03:
        sc = vis * calm * narrow
        # 24-beat slice-and-etch progression:
        # 0..6: thin bright steel saw line cuts straight down from roof (1.0 -> 0.0)
        # 6..12: acid wash reveals slate-blue bands
        # 12..18: silver steel bands cross through
        # 18..24: warm straw-gold bands complete the Widmanstätten lattice!
        cyc24 = st["phase"] % 24.0
        if cyc24 < 6.0:
            saw_y = 1.0 - (cyc24 / 6.0)
            above = (st["fy01"] > np.float32(saw_y)).astype(np.float32)
            below = (st["fy01"] <= np.float32(saw_y)).astype(np.float32)
            saw_line = np.clip(1.0 - np.abs(st["fy01"] - np.float32(saw_y)) / np.float32(0.08), 0.0, 1.0)
            paint(rgb, c["coal"], below * np.float32(0.32 * sc), st["front_all"])
            paint(rgb, c["steel"], above * np.float32(0.45 * sc), st["front_all"])
            paint(rgb, c["steel"], saw_line * np.float32(1.25 * sc), st["front_all"])
        else:
            e1 = float(np.clip((cyc24 - 6.0) / 4.0, 0.0, 1.0))
            e2 = float(np.clip((cyc24 - 12.0) / 4.0, 0.0, 1.0))
            e3 = float(np.clip((cyc24 - 18.0) / 4.0, 0.0, 1.0))
            paint(rgb, c["slate"], st["band_slate"] * np.float32((0.75 + 0.25 * h.level) * e1 * sc), st["front_all"])
            paint(rgb, c["steel"], st["band_steel"] * np.float32((0.82 + 0.25 * h.level) * e2 * sc), st["front_all"])
            paint(rgb, c["straw"], st["band_straw"] * np.float32((0.92 + 0.25 * h.level) * e3 * sc), st["front_all"])

    # --- 2. THE DROP: ETCHES STRAIGHT THROUGH — BANDS SHOOT OUT & LOCK ALL EIGHT CORNERS! ------
    if etched > 0.03:
        # Shimmering crystalline Widmanstätten lattice across the front slice!
        ph = st["phase"] * 0.9
        w1 = 0.65 + 0.35 * math.sin(ph)
        w2 = 0.65 + 0.35 * math.sin(ph + 2.09)
        w3 = 0.65 + 0.35 * math.sin(ph + 4.18)
        e_pow = (0.92 + 0.30 * drive + 0.25 * bass) * etched * vis

        paint(rgb, c["straw"], st["band_straw"] * np.float32(1.15 * w1 * e_pow), st["front_all"])
        paint(rgb, c["steel"], st["band_steel"] * np.float32(1.12 * w2 * e_pow), st["front_all"])
        paint(rgb, c["slate"], st["band_slate"] * np.float32(1.05 * w3 * e_pow), st["front_all"])

        # Crystal bands shoot straight out the back along shoot_edges and LOCK across ALL 8 CORNERS!
        shoot_u = min(1.0, 0.25 + st["etch_t"] * 0.45)
        beam_z = np.clip((np.float32(shoot_u) - st["se_z"]) / np.float32(0.18), 0.0, 1.0)
        paint(rgb, c["straw"], beam_z * np.float32((0.68 + 0.25 * bass) * etched * vis), st["shoot_edges"])
        # All 8 corners lock sharp in straw & steel crystal!
        paint(rgb, c["steel"], (0.85 + 0.25 * h.level) * etched * vis, st["all_corners"])
        paint(rgb, c["straw"], 0.48 * etched * vis, st["all_corners"])

    # --- 3. 173 BPM LONDON ELEKTRICITY LIQUID DRUMS --------------------------------------------
    go = drive * alive * (0.18 + 0.78 * etched) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["slate"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["steel"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["straw"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Elsa Esmeralda's crystalline vocal): rides on top via s.hero_light ------
    if h.level > 0.22 and (etched > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * etched)
        paint(rgb, c["straw"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["steel"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
