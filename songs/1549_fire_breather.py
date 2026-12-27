"""A fire-breather at the sideshow: cheeks fill as a dark crimson glow swells in the front-bottom-left corner
with a sharp paraffin-blue bead held at the lips. When the beat hits she spits a single roaring flame plume —
fierce yellow core, fiery orange body and sooty crimson edge — diagonally from bottom-left to top-right across
the front of the cube and nothing else. Before the drop and in the metal breakdown she drinks the flame straight
back into her cheeks. At the drop she spins with the plume still lit, carving a ragged blazing spiral around the
wireframe, widening on every kick, cracking paraffin-blue on snares, and twisting into twin helices as scenes turn."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Spitfire - Kill The Noise Remix",
    "artist": "Porter Robinson",
    "bpm": 172.01,
    "seconds": 251,
}
SWATCHES = {
    "cheek": "#b00800",
    "soot": "#5e1202",
    "flame": "#ff5400",
    "core": "#fff278",
    "paraffin": "#14b8ff",
}
KNOBS = {
    "fuel": Knob(1.0, 0.3, 1.6),
    "spin": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "spit": Pad("fire", "core"),
    "inhale": Pad("hold", "cheek"),
}


def _add(rgb, tone, val, idx=None):
    lit = np.flatnonzero(val > 0.03)
    if lit.size:
        w = val[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    mouth = np.array([-1.3, -1.3, 1.3], np.float32)
    lip = np.array([-0.75, -1.00, 1.3], np.float32)
    d_mouth = np.linalg.norm(xyz - mouth, axis=1).astype(np.float32)
    d_lip = np.linalg.norm(xyz - lip, axis=1).astype(np.float32)

    mouth_idx = np.flatnonzero(d_mouth < 1.10)
    lip_idx = np.flatnonzero(d_lip < 0.56)

    # Diagonal plume on the front face: bottom-left (-1,-1,+1) to top-right (+1,+1,+1)
    # f_diag_off = |x - y| is 0 at bottom-left & top-right, and 2 at top-left & bottom-right
    front_idx = np.flatnonzero(z > 0.25)
    fx, fy = x[front_idx], y[front_idx]
    f_diag_u = ((fx + fy + 2.0) * 0.25).astype(np.float32)
    f_diag_off = np.abs(fx - fy).astype(np.float32)

    fcorner_idx = np.flatnonzero(at.corner & (z > 0.2))

    return {
        "hero": Hero("lead", 320, 1200),
        "score": Score(),
        "x": x, "y": y, "z": z,
        "around": at.around.astype(np.float32),
        "around_phase": (at.around * np.float32(25.1327) + at.grain * np.float32(5.0)).astype(np.float32),
        "y55": (y * np.float32(0.55)).astype(np.float32),
        "ragged": (0.78 + 0.22 * (at.grain > 0.30)).astype(np.float32),
        "grain": at.grain,
        "z_front": np.where(z > 0.15, 1.0, 0.70).astype(np.float32),
        "mouth_idx": mouth_idx, "mouth_d": d_mouth[mouth_idx],
        "lip_idx": lip_idx, "lip_d": d_lip[lip_idx],
        "front_idx": front_idx, "fx": fx, "fy": fy,
        "f_diag_u": f_diag_u, "f_diag_off": f_diag_off, "f_grain": at.grain[front_idx],
        "fcorner_idx": fcorner_idx, "fcx": x[fcorner_idx],
        "clock": 0.0, "angle": 0.0, "kick": 9.0, "snare": 9.0, "bass": 0.0,
        "roar": 0.0, "plume_len": 0.0, "spinning": 0.0, "spin_age": 99.0,
        "spit_age": 99.0, "spit_cd": 9.0, "hero_glow": 0.0, "way": 1.0,
        "drop_count": 0, "was_calm": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(
            clock=0.0, angle=0.0, kick=9.0, snare=9.0, bass=0.0, roar=0.0,
            plume_len=0.0, spinning=0.0, spin_age=99.0, spit_age=99.0,
            hero_glow=0.0, drop_count=0, was_calm=False,
        )

    way_ctrl = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.8 * f.energy) if f.energy > 0.015 else 0.0
    st["clock"] += beats * way_ctrl
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    if ear.snap and (s.drive > 0.40 or st["roar"] > 0.50):
        st["way"] = -st["way"]
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    # Roar tracks loudness even during half-time / brostep-metal sections where 4/4 kick drive dips
    loud_now = max(
        s.drive,
        float(np.clip((f.energy - 0.38) / 0.32, 0.0, 1.0)),
        0.85 * st["bass"],
        float(np.clip((float(f.audio.level) - 0.36) / 0.34, 0.0, 1.0)),
    )
    st["roar"] += (loud_now - st["roar"]) * (1.0 - np.exp(-beats / (0.6 if loud_now > st["roar"] else 3.2)))
    roar = st["roar"]

    st["spin_age"] += beats
    st["spit_age"] += beats
    st["spit_cd"] += dt

    # Track how many drops have occurred, even if cued directly past a chorus
    past_chorus = 0
    if f.track and f.track.phrase and f.track.phrases:
        el = f.track.elapsed or 0.0
        past_chorus = sum(
            p.kind == "chorus" and (not i or f.track.phrases[i - 1].kind != "chorus")
            for i, p in enumerate(f.track.phrases)
            if p.time <= el
        )
    if past_chorus > st["drop_count"]:
        st["drop_count"] = past_chorus

    if s.drop:
        st["spin_age"] = 0.0
        st["spinning"] = 1.0
        st["drop_count"] = max(st["drop_count"] + 1, s.drops, past_chorus)
        st["was_calm"] = False

    if roar < 0.40 and st["drop_count"] > 0 and st["spin_age"] > 20.0:
        st["was_calm"] = True
    if st["was_calm"] and roar > 0.68 and (ear.kick or ear.snap):
        st["was_calm"] = False
        st["spin_age"] = 0.0
        st["drop_count"] += 1

    if f.pad["spit"].pressed and st["spit_cd"] > 0.40:
        st["spit_age"] = 0.0
        st["spit_cd"] = 0.0
        st["hero_glow"] = 1.0

    inhaling = f.pad["inhale"].held
    pre_drop = (s.togo < 8.5 and s.since > 8.0)
    in_breakdown = (roar < 0.40) and (s.since > 14.0)
    drinking = inhaling or pre_drop or in_breakdown

    want_spin = (not drinking) and (s.storm > 0.40 or (st["drop_count"] > 0 and roar > 0.44))
    st["spinning"] += ((1.0 if want_spin else 0.0) - st["spinning"]) * (
        1.0 - np.exp(-beats / (0.24 if want_spin else 1.5))
    )

    fuel_k = f.knob["fuel"]
    spin_k = f.knob["spin"]
    kick_hit = float(np.exp(-st["kick"] / 0.65))
    snare_hit = float(np.exp(-st["snare"] / 0.55))
    spit_boost = float(np.exp(-st["spit_age"] / 1.0))

    if h.note:
        st["hero_glow"] = 1.0
    st["hero_glow"] = max(st["hero_glow"] * np.exp(-beats / 0.65), 0.72 * h.level if h.on else 0.0)

    # Diagonal plume reach: modest test-spits in intro, crisp full diagonal spear in Verse 2, sucked back in Bridge/Breakdown
    if drinking:
        target_len = 0.05 if pre_drop else 0.12
    elif want_spin:
        target_len = 0.0
    elif roar > 0.58:
        target_len = min(1.04, 0.78 + 0.24 * st["bass"] + 0.18 * kick_hit)
    else:
        target_len = 0.14 + 0.28 * st["hero_glow"]
    if spit_boost > 0.1:
        target_len = max(target_len, 1.04 * spit_boost)

    rate = 0.25 if target_len > st["plume_len"] else 0.65
    st["plume_len"] += (target_len - st["plume_len"]) * (1.0 - np.exp(-beats / rate))

    st["angle"] += beats * way_ctrl * st["way"] * spin_k * (0.20 + 0.32 * max(s.drive, roar) + 0.16 * st["bass"])

    if alive > 0.01:
        spin_w = st["spinning"]
        calm_w = 1.0 - spin_w
        squeeze = float(np.clip(1.0 - s.togo / 8.5, 0.0, 1.0)) if pre_drop else 0.0
        hold_back = 1.0 - 0.60 * squeeze

        # =====================================================================
        # 1. THE CHEEKS & PARAFFIN BEAD (low front-left corner)
        # =====================================================================
        cheek_swell = 0.50 + 0.45 * (1.0 - min(1.0, st["plume_len"])) + 0.22 * st["bass"] + 0.18 * squeeze
        cheek_rad = (0.54 + 0.34 * cheek_swell) * (0.50 if spin_w > 0.5 else 1.0)
        m_d = st["mouth_d"]
        cheek_mask = np.clip((cheek_rad - m_d) * 5.0, 0.0, 1.0)
        cheek_pow = alive * (0.58 + 0.38 * cheek_swell) * (0.35 + 0.65 * calm_w) * (0.68 if pre_drop else 1.0)
        _add(rgb, c["cheek"], cheek_mask * cheek_pow, st["mouth_idx"])
        if calm_w > 0.1:
            inner = np.clip((cheek_rad * 0.48 - m_d) * 9.0, 0.0, 1.0)
            _add(rgb, c["flame"], inner * (0.40 + 0.42 * kick_hit) * calm_w * alive * hold_back, st["mouth_idx"])

        lip_rad = 0.22 + 0.11 * st["hero_glow"] + 0.08 * snare_hit
        lip_mask = np.clip((lip_rad - st["lip_d"]) * 16.0, 0.0, 1.0)
        lip_pow = alive * (0.82 + 0.52 * st["hero_glow"] + 0.38 * snare_hit) * (0.45 + 0.55 * calm_w)
        _add(rgb, c["paraffin"], lip_mask * lip_pow, st["lip_idx"])

        # =====================================================================
        # 2. SINGLE ROARING DIAGONAL PLUME (razor-sharp diagonal bottom-left -> top-right!)
        # Tight w_diag keeps opposite corners & mid-edges stark dark so the diagonal reads
        # unmistakably AND leaves plenty of brightness headroom for the spinning drop!
        # =====================================================================
        if st["plume_len"] > 0.08 and (calm_w > 0.05 or spit_boost > 0.1):
            p_vis = max(calm_w * hold_back, spit_boost) * alive
            fu, foff, fg = st["f_diag_u"], st["f_diag_off"], st["f_grain"]
            plen = st["plume_len"]
            lick = 0.09 * np.sin(fu * 16.0 - st["clock"] * 7.0 + fg * 4.5)
            w_diag = float(np.clip((0.52 + 0.16 * st["bass"] + 0.12 * kick_hit) * fuel_k, 0.30, 0.85))
            along = np.clip((plen - fu) * 14.0, 0.0, 1.0) * np.clip((fu + 0.04) * 14.0, 0.0, 1.0)
            d_eff = foff + lick
            outer = np.clip((w_diag * 1.24 - d_eff) * 10.0, 0.0, 1.0) * along
            body = np.clip((w_diag - d_eff) * 12.0, 0.0, 1.0) * along
            core = np.clip((w_diag * 0.48 - d_eff) * 16.0, 0.0, 1.0) * along

            wave = np.clip((0.22 - np.abs(fu - min(1.02, 0.10 + 1.15 * st["kick"]))) * 12.0, 0.0, 1.0) * (st["kick"] < 0.95)
            p_pow = p_vis * (0.72 + 0.35 * kick_hit + 0.35 * spit_boost)
            _add(rgb, c["soot"], outer * (1.0 - body) * 0.85 * p_pow, st["front_idx"])
            _add(rgb, c["flame"], body * (1.0 - 0.62 * core) * (0.82 + 0.30 * wave) * p_pow, st["front_idx"])
            _add(rgb, c["core"], np.maximum(core * (0.85 + 0.30 * st["hero_glow"]), body * wave * 0.80) * p_pow, st["front_idx"])

        # =====================================================================
        # 3. THE DROP: SPINNING WITH THE PLUME STILL LIT — RAGGED FIERY SPIRAL!
        # Bold, bright, wide across the whole wireframe so the drop explodes open!
        # =====================================================================
        if spin_w > 0.02:
            act = (s.scene + max(0, st["drop_count"] - 1)) % 4
            second = st["drop_count"] >= 2
            go = max(0.72, roar)
            burst = float(np.clip(1.0 - st["spin_age"] / 6.0, 0.0, 1.0))
            dpow = spin_w * alive * go * (1.08 + 0.42 * burst)

            y = st["y"]
            around = st["around"]
            ang = st["angle"] * (1.28 if second else 1.0)

            lick = np.float32(0.085) * np.sin(st["around_phase"] - np.float32(st["clock"] * 4.2))
            width = float(np.clip((0.18 + 0.06 * st["bass"] + 0.04 * kick_hit + 0.06 * burst) * fuel_k, 0.12, 0.34))

            if act == 0:
                spiral_d = np.abs(((around - ang + st["y55"]) % 1.0) - 0.5) * 2.0 + lick
            elif act == 1:
                d1 = np.abs(((around - ang + st["y55"]) % 1.0) - 0.5) * 2.0 + lick
                d2 = np.abs(((around + ang * 0.85 - st["y55"] + 0.5) % 1.0) - 0.5) * 2.0 - lick
                spiral_d = np.minimum(d1, d2)
                width *= 0.80
            elif act == 2:
                spiral_d = np.abs(((around * 2.0 - ang * 1.35 + st["y55"] * 1.45) % 1.0) - 0.5) * 2.0 + lick
                width *= 0.82
            else:
                blend = 0.5 + 0.5 * np.sin(st["clock"] * 0.785)
                s_sp = np.abs(((around - ang + st["y55"]) % 1.0) - 0.5) * 2.0 + lick
                slash = np.where(st["z"] > 0.15, np.abs(st["x"] * 0.70 - y * 0.70 + 0.30 * np.sin(ang * 3.0)) * 0.78 + lick, 1.0)
                spiral_d = s_sp * (1.0 - blend) + slash * blend

            if second and act == 0:
                d2 = np.abs(((around + ang * 0.7 - st["y55"]) % 1.0) - 0.5) * 2.0 - lick
                spiral_d = np.minimum(spiral_d, d2 + 0.05)

            outer = np.clip((width * 1.35 - spiral_d) * 14.0, 0.0, 1.0) * st["z_front"]
            body = np.clip((width - spiral_d) * 16.0, 0.0, 1.0) * st["z_front"]
            core = np.clip((width * 0.50 - spiral_d) * 20.0, 0.0, 1.0) * st["z_front"]

            kwave = np.clip((0.30 - np.abs(y - (-1.05 + 2.15 * min(1.0, st["kick"] * 1.15)))) * 10.0, 0.0, 1.0) * (st["kick"] < 0.95)

            _add(rgb, c["soot"], outer * (1.0 - body) * 0.92 * dpow)
            _add(rgb, c["flame"], body * (1.0 - 0.58 * core) * st["ragged"] * (0.96 + 0.18 * kick_hit) * dpow)
            _add(rgb, c["core"], np.maximum(core * (1.02 + 0.22 * st["hero_glow"]), body * kwave * 0.88) * dpow)

            if snare_hit > 0.10:
                head_pos = (ang % 1.0)
                head_d = np.abs(((around - head_pos) % 1.0) - 0.5) * 2.0
                spark = np.clip((0.18 - head_d) * 16.0, 0.0, 1.0) * (st["z"] > 0.15)
                _add(rgb, c["paraffin"], spark * snare_hit * 0.95 * dpow)
                fc_side = ((st["fcx"] * st["way"]) > 0.0).astype(np.float32) * snare_hit * 0.85 * dpow
                _add(rgb, c["paraffin"], fc_side, st["fcorner_idx"])

            if st["spin_age"] < 3.5:
                ring_r = 0.30 + 0.85 * st["spin_age"]
                ring_d = np.hypot(st["fx"] + 1.0, st["fy"] + 1.0)
                ring = np.clip((0.26 - np.abs(ring_d - ring_r)) * 16.0, 0.0, 1.0)
                rfade = float(np.clip(1.0 - st["spin_age"] / 3.5, 0.0, 1.0))
                _add(rgb, c["core"], ring * rfade * 1.45 * alive, st["front_idx"])

    if s.light < 0.999:
        rgb *= s.light

    # =========================================================================
    # THE HERO ON TOP: PARAFFIN-BLUE SPARK & HOT YELLOW SPIT FLASH ON FRONT
    # =========================================================================
    hero_pow = st["hero_glow"] * s.hero_light * alive
    if hero_pow > 0.04:
        bead = np.clip((0.24 + 0.12 * h.level - st["lip_d"]) * 16.0, 0.0, 1.0)
        _add(rgb, c["paraffin"], bead * hero_pow * 1.35, st["lip_idx"])
        hy = float(-0.85 + 1.70 * h.pitch)
        hx = float(-0.85 + 1.70 * ((st["clock"] * 0.37) % 1.0))
        d_sp = np.hypot(st["fx"] - hx, st["fy"] - hy)
        flare = np.clip((0.26 + 0.13 * h.level - d_sp) * 14.0, 0.0, 1.0)
        _add(rgb, c["core"], flare * hero_pow * (1.00 if st["spinning"] > 0.5 else 0.55), st["front_idx"])

    f.light("spit", c["core"], 0.25 + 0.75 * spit_boost)
    f.light("inhale", c["cheek"], 1.0 if inhaling else 0.30 + 0.50 * (1.0 - st["spinning"]))
