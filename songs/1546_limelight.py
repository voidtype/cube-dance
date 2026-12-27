"""Limelight, the original: a dull brown lump of lime sits in the front-top-right corner while two thin gas jets,
cyan-blue and hot-pink, creep in along the front edges and roast it from brown through orange to incandescent
green-white, throwing a fierce conical beam across the wireframe. Before the drop the beam narrows to a taut
hissing needle; on the drop the lump cracks in two across the front top corners, launching a pair of crossed,
hissing limelight cones that sweep and clash white-hot wherever they fight for the same spot. On the second drop
the duel speeds up and throws ricochet flares off the floor whenever the beams collide."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Vintage",
    "artist": "Phace",
    "bpm": 172.0,
    "seconds": 293,
}
SWATCHES = {
    "lime": "#e8ffc4",
    "beam": "#44ff20",
    "orange": "#ff5e06",
    "brown": "#8c3204",
    "oxy": "#00d8ff",
    "hydro": "#ff2290",
}
KNOBS = {
    "gas": Knob(1.0, 0.2, 1.8),
    "sweep": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "valve": Pad("fire", "lime"),
    "pilot": Pad("hold", "oxy"),
}


def _add(rgb, tone, val, idx=None):
    lit = np.flatnonzero(val > 0.03)
    if lit.size:
        w = val[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += tone[k] * w


def _cone_mask(rel, rel_sq, dvec, spread):
    """Fast 3D spotlight cone cutting the wireframe: 0..1 with a crisp rim."""
    proj = rel @ dvec
    out = np.zeros(rel.shape[0], np.float32)
    m = proj > 0.28
    if not m.any():
        return out
    pm = proj[m]
    perp_sq = np.maximum(0.0, rel_sq[m] - pm * pm)
    rad = np.maximum(0.05, spread * pm)
    rad_sq = rad * rad
    out[m] = np.clip((rad_sq - perp_sq) / (0.28 * rad_sq + 0.018), 0.0, 1.0)
    return out


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    c_r = np.array([1.3, 1.3, 1.3], np.float32)
    c_l = np.array([-1.3, 1.3, 1.3], np.float32)
    rel_r = (xyz - c_r).astype(np.float32)
    rel_l = (xyz - c_l).astype(np.float32)
    rsq_r = np.sum(rel_r * rel_r, axis=1).astype(np.float32)
    rsq_l = np.sum(rel_l * rel_l, axis=1).astype(np.float32)
    dist_r = np.sqrt(rsq_r)
    dist_l = np.sqrt(rsq_l)

    lump_r_idx = np.flatnonzero(dist_r < 0.85)
    lump_l_idx = np.flatnonzero(dist_l < 0.85)

    ftop_idx = np.flatnonzero((~at.post) & (z > 0.75) & (y > 0.75))
    ftop_u = ((x[ftop_idx] + 1.0) * 0.5).astype(np.float32)

    # Side top rails feeding front-right and front-left corners from the back
    rtop_idx = np.flatnonzero((~at.post) & (x > 0.75) & (y > 0.75) & (z <= 0.75))
    rtop_u = ((z[rtop_idx] + 1.0) * 0.5).astype(np.float32)
    ltop_idx = np.flatnonzero((~at.post) & (x < -0.75) & (y > 0.75) & (z <= 0.75))
    ltop_u = ((z[ltop_idx] + 1.0) * 0.5).astype(np.float32)

    frpost_idx = np.flatnonzero(at.post & (z > 0.75) & (x > 0.75))
    frpost_v = ((y[frpost_idx] + 1.0) * 0.5).astype(np.float32)

    flpost_idx = np.flatnonzero(at.post & (z > 0.75) & (x < -0.75))
    flpost_v = ((y[flpost_idx] + 1.0) * 0.5).astype(np.float32)

    fbot_idx = np.flatnonzero((~at.post) & (z > 0.75) & (y < -0.75))
    fbot_x = x[fbot_idx].astype(np.float32)

    return {
        "hero": Hero("bass", 160, 620),
        "score": Score(),
        "grain": at.grain,
        "z_front": np.where(z > 0.15, 1.0, 0.72).astype(np.float32),
        "rel_r": rel_r, "rsq_r": rsq_r, "rel_l": rel_l, "rsq_l": rsq_l,
        "lump_r_idx": lump_r_idx, "lump_r_d": dist_r[lump_r_idx],
        "lump_l_idx": lump_l_idx, "lump_l_d": dist_l[lump_l_idx],
        "ftop_idx": ftop_idx, "ftop_u": ftop_u,
        "rtop_idx": rtop_idx, "rtop_u": rtop_u,
        "ltop_idx": ltop_idx, "ltop_u": ltop_u,
        "frpost_idx": frpost_idx, "frpost_v": frpost_v,
        "flpost_idx": flpost_idx, "flpost_v": flpost_v,
        "fbot_idx": fbot_idx, "fbot_x": fbot_x,
        "clock": 0.0, "sweep": 0.0, "kick": 9.0, "snare": 9.0, "bass": 0.0,
        "heat": 0.10, "cracked": 0.0, "crack_age": 99.0, "valve_age": 99.0, "valve_cd": 9.0,
        "clash_x": 0.0, "clash_y": -0.5, "snap_flip": 1.0, "hiss": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(
            clock=0.0, sweep=0.0, kick=9.0, snare=9.0, bass=0.0,
            heat=0.10, cracked=0.0, crack_age=99.0, valve_age=99.0, hiss=0.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.8 * f.energy) if f.energy > 0.015 else 0.0
    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    st["crack_age"] += beats
    st["valve_age"] += beats
    st["valve_cd"] += dt

    if s.drop:
        st["crack_age"] = 0.0
        st["cracked"] = 1.0
        st["heat"] = 1.0
    if f.pad["valve"].pressed and st["valve_cd"] > 0.40:
        st["valve_age"] = 0.0
        st["valve_cd"] = 0.0
        st["hiss"] = 1.0

    # Stay cracked through Chorus AND high-drive Bridge/Verse neurofunk sections after a drop
    dueling = (s.storm > 0.45 or (s.drops > 0 and s.drive > 0.48 and s.calm < 3.5))
    if f.pad["pilot"].held:
        dueling = False
    want_crack = 1.0 if dueling else 0.0
    st["cracked"] += (want_crack - st["cracked"]) * (1.0 - np.exp(-beats / (0.28 if want_crack > st["cracked"] else 3.0)))

    building = (s.togo < 8.0 and s.since > 8.0) or (not dueling and ear.lift > 0.40 and s.calm > 3.0)
    squeeze = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0)) if (s.togo < 8.0 and s.since > 8.0) else (
        float(np.clip((ear.lift - 0.35) * 1.4, 0.0, 0.65)) if building else 0.0
    )

    gas_k = f.knob["gas"]
    sweep_k = f.knob["sweep"]
    kick_hit = float(np.exp(-st["kick"] / 0.36))
    snare_hit = float(np.exp(-st["snare"] / 0.30))
    valve_boost = float(np.exp(-st["valve_age"] / 1.1))

    if h.note or ear.snap:
        st["hiss"] = max(st["hiss"], 0.95 if h.note else 0.75)
        if ear.snap:
            st["snap_flip"] = -st["snap_flip"]
            st["clash_x"] = float(0.80 * st["snap_flip"] * (0.35 + 0.65 * h.pitch))
            st["clash_y"] = float(-1.05 + 1.25 * h.pitch)
    st["hiss"] = max(st["hiss"] * np.exp(-beats / 0.65), 0.70 * h.level if h.on else 0.0)

    # Heat progression: brown (0) -> orange (0.45) -> incandescent lime-white (0.85..1.0)
    if dueling:
        want_heat = 1.0
    elif s.drops == 0:
        want_heat = float(np.clip(0.12 + 0.78 * min(1.0, s.opened / 40.0) + 0.18 * squeeze, 0.12, 0.96))
    else:
        want_heat = float(np.clip(0.32 + 0.45 * s.drive + 0.25 * squeeze, 0.25, 0.88))
    if f.pad["pilot"].held:
        want_heat = 0.40
    st["heat"] += (want_heat - st["heat"]) * (1.0 - np.exp(-beats / 2.0))
    heat = float(np.clip(st["heat"] + 0.15 * valve_boost, 0.0, 1.0))

    st["sweep"] += beats * way * sweep_k * (0.38 + 0.78 * s.drive + 0.48 * st["bass"])
    t = st["sweep"]

    if heat < 0.48:
        u = heat / 0.48
        lump_col = c["brown"] * (1.0 - u) + c["orange"] * u
    else:
        u = (heat - 0.48) / 0.52
        lump_col = c["orange"] * (1.0 - u) + c["lime"] * u

    if alive > 0.01:
        crack_w = st["cracked"]
        calm_w = 1.0 - crack_w
        hold_back = 1.0 - 0.48 * squeeze if calm_w > 0.5 else 1.0

        # =====================================================================
        # 1. THE TWO GAS JETS (cyan-blue oxy + hot-pink hydro)
        # =====================================================================
        jet_reach = float(np.clip((0.40 + 0.60 * heat + 0.22 * kick_hit) * gas_k, 0.20, 1.15))
        jet_flicker = 0.75 + 0.25 * np.sin(st["clock"] * 9.5) + 0.35 * kick_hit * max(0.3, s.drive)
        jet_pow = alive * hold_back * (0.75 + 0.35 * crack_w)

        if calm_w > 0.02:
            head_u = min(0.98, jet_reach * 0.98)
            u = st["ftop_u"]
            oxy_jet = np.clip((head_u - u) * 14.0, 0.0, 1.0) * np.clip((u - max(0.0, head_u - 0.70 * gas_k)) * 7.0, 0.0, 1.0)
            oxy_tip = np.clip((0.10 - np.abs(u - head_u)) * 22.0, 0.0, 1.0)
            _add(rgb, c["oxy"], (oxy_jet * 0.80 + oxy_tip * 1.15) * jet_flicker * calm_w * jet_pow, st["ftop_idx"])

            head_v = min(0.98, jet_reach * 0.98)
            v = st["frpost_v"]
            hyd_jet = np.clip((head_v - v) * 14.0, 0.0, 1.0) * np.clip((v - max(0.0, head_v - 0.70 * gas_k)) * 7.0, 0.0, 1.0)
            hyd_tip = np.clip((0.10 - np.abs(v - head_v)) * 22.0, 0.0, 1.0)
            _add(rgb, c["hydro"], (hyd_jet * 0.82 + hyd_tip * 1.15) * jet_flicker * calm_w * jet_pow, st["frpost_idx"])

            # Secondary supply line along right-side top rail when drums are rolling in the verse
            if s.drive > 0.35:
                ru = st["rtop_u"]
                pipe = np.clip((ru - 0.15) * 6.0, 0.0, 1.0) * (0.40 + 0.50 * kick_hit) * s.drive
                _add(rgb, c["oxy"], pipe * calm_w * jet_pow * 0.75, st["rtop_idx"])

        if crack_w > 0.02:
            # Cracked: oxy jet rockets up front-left post & left top side rail; hydro jet rockets up front-right post & right top side rail
            bolt = min(1.0, 0.28 + 0.90 * st["kick"])
            v_l = st["flpost_v"]
            v_r = st["frpost_v"]
            oxy_p = np.clip((0.28 + 0.15 * st["bass"] - np.abs(v_l - bolt)) * 12.0, 0.0, 1.0) * (st["kick"] < 1.0)
            oxy_base = np.clip((v_l - 0.30) * 3.5, 0.0, 1.0) * (0.35 + 0.45 * kick_hit)
            _add(rgb, c["oxy"], np.maximum(oxy_p * 1.2, oxy_base) * crack_w * alive, st["flpost_idx"])

            hyd_p = np.clip((0.28 + 0.15 * st["bass"] - np.abs(v_r - bolt)) * 12.0, 0.0, 1.0) * (st["kick"] < 1.0)
            hyd_base = np.clip((v_r - 0.30) * 3.5, 0.0, 1.0) * (0.35 + 0.45 * kick_hit)
            _add(rgb, c["hydro"], np.maximum(hyd_p * 1.2, hyd_base) * crack_w * alive, st["frpost_idx"])

            # Side top rail gas feed lines pulsing on kick into the two cracked burners
            lfeed = np.clip((0.30 - np.abs(st["ltop_u"] - bolt)) * 10.0, 0.0, 1.0) * (st["kick"] < 1.0)
            rfeed = np.clip((0.30 - np.abs(st["rtop_u"] - bolt)) * 10.0, 0.0, 1.0) * (st["kick"] < 1.0)
            _add(rgb, c["oxy"], np.maximum(lfeed, 0.30 * (st["ltop_u"] > 0.35)) * crack_w * alive * 0.85, st["ltop_idx"])
            _add(rgb, c["hydro"], np.maximum(rfeed, 0.30 * (st["rtop_u"] > 0.35)) * crack_w * alive * 0.85, st["rtop_idx"])

            # Hissing arc jumping across the front top rail between the two halves on snare
            if snare_hit > 0.10:
                arc_x = 0.5 + 0.35 * np.sin(st["clock"] * 11.0)
                harc = np.clip((0.34 - np.abs(st["ftop_u"] - arc_x)) * 12.0, 0.0, 1.0) * snare_hit
                _add(rgb, c["lime"], harc * crack_w * alive * 1.15, st["ftop_idx"])

        # =====================================================================
        # 2. THE LIME LUMPS
        # =====================================================================
        lump_rad = 0.48 + 0.18 * heat + 0.10 * kick_hit + 0.08 * valve_boost
        if building and calm_w > 0.5:
            lump_rad *= max(0.60, 1.0 - 0.35 * squeeze)
        r_body = np.clip((lump_rad - st["lump_r_d"]) * 9.0, 0.0, 1.0)
        r_core = np.clip((lump_rad * 0.58 - st["lump_r_d"]) * 13.0, 0.0, 1.0)
        lump_pow = alive * (0.68 + 0.45 * heat + 0.25 * st["hiss"]) * (0.82 if building and calm_w > 0.5 else 1.0)
        _add(rgb, lump_col, r_body * lump_pow, st["lump_r_idx"])
        if heat > 0.52:
            _add(rgb, c["lime"], r_core * (heat - 0.48) * 1.7 * lump_pow, st["lump_r_idx"])

        if crack_w > 0.02:
            l_body = np.clip((lump_rad - st["lump_l_d"]) * 9.0, 0.0, 1.0)
            l_core = np.clip((lump_rad * 0.58 - st["lump_l_d"]) * 13.0, 0.0, 1.0)
            _add(rgb, lump_col, l_body * crack_w * lump_pow, st["lump_l_idx"])
            _add(rgb, c["lime"], l_core * crack_w * 0.98 * lump_pow, st["lump_l_idx"])

        if st["crack_age"] < 3.0:
            crack_u = 1.0 - min(1.0, st["crack_age"] * 0.85)
            arc = np.clip((0.28 - np.abs(st["ftop_u"] - crack_u)) * 16.0, 0.0, 1.0)
            cfade = float(np.clip(1.0 - st["crack_age"] / 3.0, 0.0, 1.0))
            _add(rgb, c["lime"], arc * cfade * 1.45 * alive, st["ftop_idx"])

        # =====================================================================
        # 3. THE LIMELIGHT CONES (wider, unmistakable 3D beams hitting front & 3D frame!)
        # =====================================================================
        if calm_w > 0.02 and heat > 0.28:
            beam_on = float(np.clip((heat - 0.28) / 0.42, 0.0, 1.0)) * calm_w * alive * hold_back
            tx = -0.85 + 0.80 * np.sin(t * 0.55)
            ty = -0.75 + 0.65 * np.cos(t * 0.42)
            tz = 0.70 - 0.65 * (0.5 + 0.5 * np.sin(t * 0.30))
            d_r = np.array([tx - 1.3, ty - 1.3, tz - 1.3], np.float32)
            d_r /= float(np.linalg.norm(d_r)) + 1e-6
            spread = float(np.clip((0.28 + 0.10 * st["bass"] + 0.07 * valve_boost) * gas_k, 0.14, 0.46))
            if building:
                spread *= max(0.42, 1.0 - 0.56 * squeeze)
            cone_r = _cone_mask(st["rel_r"], st["rsq_r"], d_r, spread)
            hiss_tex = 0.76 + 0.24 * (st["grain"] > 0.32)
            _add(rgb, c["beam"], cone_r * hiss_tex * (0.72 + 0.42 * kick_hit) * beam_on * st["z_front"])
            _add(rgb, c["lime"], (cone_r ** 2) * (0.50 + 0.55 * st["hiss"]) * beam_on * st["z_front"])

        if crack_w > 0.02:
            act = (s.scene + max(0, s.drops - 1)) % 4
            second = s.drops >= 2
            go = max(0.60, s.drive)
            boost = 1.0 + 0.35 * float(np.clip(1.0 - st["crack_age"] / 5.0, 0.0, 1.0)) + 0.25 * valve_boost
            speed = 1.45 if second else 1.0

            if act == 0:
                share_x = 0.95 * np.sin(t * 0.75 * speed)
                share_y = -0.75 + 0.70 * np.sin(t * 0.52 * speed)
                split = 0.60 * (1.0 - snare_hit) * abs(np.sin(t * 1.1 * speed))
                tr = np.array([share_x + split, share_y, 0.90], np.float32)
                tl = np.array([share_x - split, share_y, 0.90], np.float32)
            elif act == 1:
                sy = 1.05 * np.sin(t * 0.85 * speed)
                tr = np.array([-1.10, sy, 0.80], np.float32)
                tl = np.array([1.10, -sy, 0.80], np.float32)
            elif act == 2:
                ang = t * 0.70 * speed
                tz = 0.10 + 1.10 * np.cos(ang)
                tr = np.array([-0.85 * np.sin(ang * 1.2), -0.85 + 0.55 * np.sin(ang), tz], np.float32)
                tl = np.array([0.85 * np.sin(ang * 1.2), -0.85 - 0.55 * np.sin(ang), tz], np.float32)
            else:
                locked = (s.ear.beats % 4) < 2
                if locked:
                    jitter = 0.16 * np.sin(st["clock"] * 12.0)
                    tr = np.array([st["clash_x"] + jitter, st["clash_y"], 1.00], np.float32)
                    tl = np.array([st["clash_x"] - jitter, st["clash_y"], 1.00], np.float32)
                else:
                    tr = np.array([-1.20, -1.15, 0.95], np.float32)
                    tl = np.array([1.20, -1.15, 0.95], np.float32)

            if snare_hit > 0.25:
                clash_pt = np.array([st["clash_x"], st["clash_y"], 1.05], np.float32)
                tr = tr * (1.0 - snare_hit) + clash_pt * snare_hit
                tl = tl * (1.0 - snare_hit) + clash_pt * snare_hit

            d_r = tr - np.array([1.3, 1.3, 1.3], np.float32)
            d_r /= float(np.linalg.norm(d_r)) + 1e-6
            d_l = tl - np.array([-1.3, 1.3, 1.3], np.float32)
            d_l /= float(np.linalg.norm(d_l)) + 1e-6

            spread = float(np.clip((0.32 + 0.10 * st["bass"] + 0.09 * kick_hit + 0.08 * valve_boost) * gas_k, 0.18, 0.52))
            cone_r = _cone_mask(st["rel_r"], st["rsq_r"], d_r, spread)
            cone_l = _cone_mask(st["rel_l"], st["rsq_l"], d_l, spread)
            clash = cone_r * cone_l
            solo = np.maximum(cone_r, cone_l) * (1.0 - 0.65 * clash)

            hiss_tex = 0.76 + 0.24 * (st["grain"] > 0.32)
            dpow = crack_w * alive * go * boost
            _add(rgb, c["beam"], solo * hiss_tex * (0.82 + 0.38 * kick_hit) * dpow * st["z_front"])
            _add(rgb, c["orange"], (cone_r * (1.0 - cone_l)) * 0.24 * dpow * st["z_front"])
            _add(rgb, c["oxy"], (cone_l * (1.0 - cone_r)) * 0.22 * dpow * st["z_front"])
            _add(rgb, c["lime"], clash * (1.30 + 0.45 * snare_hit + 0.35 * st["hiss"]) * dpow)

            if second and (snare_hit > 0.12 or kick_hit > 0.35):
                ric = np.clip((0.40 + 0.32 * kick_hit - np.abs(st["fbot_x"] - st["clash_x"])) * 9.0, 0.0, 1.0)
                _add(rgb, c["lime"], ric * max(snare_hit, 0.75 * kick_hit) * 1.15 * dpow, st["fbot_idx"])

    if s.light < 0.999:
        rgb *= s.light

    # =========================================================================
    # THE HERO ON TOP: INCANDESCENT GAS-HISS FLARE IN THE LIME CORE(S)
    # Tinted by temperature when still roasting so brown->orange->lime reads clearly!
    # =========================================================================
    hero_pow = st["hiss"] * s.hero_light * alive
    if hero_pow > 0.04:
        core_col = lump_col if heat < 0.55 else c["lime"]
        core_r = np.clip((0.36 + 0.18 * h.level - st["lump_r_d"]) * 13.0, 0.0, 1.0)
        _add(rgb, core_col, core_r * hero_pow * 1.25, st["lump_r_idx"])
        if st["cracked"] > 0.2:
            core_l = np.clip((0.36 + 0.18 * h.level - st["lump_l_d"]) * 13.0, 0.0, 1.0)
            _add(rgb, c["lime"], core_l * hero_pow * st["cracked"] * 1.25, st["lump_l_idx"])

    f.light("valve", c["lime"], 0.25 + 0.75 * valve_boost)
    f.light("pilot", c["oxy"], 1.0 if f.pad["pilot"].held else 0.35 + 0.45 * (1.0 - st["cracked"]))
