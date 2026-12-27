"""Shooting day for night: a hard white noon beats on the front top rail and casts warm sand onto the front floor,
while a crisp sheet of deep blue cinema gel slides over the cube edge by edge, turning sun to silver moon.
One uncovered strip on the front face refuses to stay hidden, leaking raw daylight on every vocal note.
Before the drop the gel pulls tight across the frame; at the drop it rips clean off its rails, flapping
crisp blue gel ribbons across blazing daylight with each kick, snare and bass surge. The second drop
tears twin counter-flapping ribbons from both sides, and the third slices clean shutter bands of noon and night."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Feel The Night - Koncept Remix",
    "artist": "Ostbahnhof, Ugo Platana, Koncept",
    "bpm": 175.0,
    "seconds": 320,
}
SWATCHES = {
    "noon": "#fff7dc",
    "sand": "#ff9e24",
    "gel": "#0830ff",
    "moon": "#9ad4ff",
    "rim": "#4a92ff",
}
KNOBS = {
    "gel": Knob(1.0, 0.0, 1.5),
    "wind": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "tear": Pad("fire", "noon"),
    "filter": Pad("hold", "gel"),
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
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    wrap = (np.arctan2(x, z) / np.pi).astype(np.float32)

    front_idx = np.flatnonzero(z > 0.25)
    top_idx = np.flatnonzero((~at.post) & (y > 0.85))
    bot_idx = np.flatnonzero((~at.post) & (y < -0.85))
    post_idx = np.flatnonzero(at.post)
    fpost_idx = np.flatnonzero(at.post & (z > 0.5))
    fcorner_idx = np.flatnonzero(at.corner & (z > 0.2))

    # Curtain coordinate along the front/sides: moves left-to-right and top-to-bottom
    curtain = (0.40 * (1.0 - y) * 0.5 + 0.60 * (0.5 + 0.5 * x)).astype(np.float32)

    return {
        "hero": Hero("voice", 350, 1100),
        "score": Score(),
        "x": x, "y": y, "z": z, "wrap": wrap, "curtain": curtain,
        "front_idx": front_idx, "fx": x[front_idx], "fy": y[front_idx], "fc": curtain[front_idx],
        "top_idx": top_idx, "tx": x[top_idx], "tz": z[top_idx], "tc": curtain[top_idx],
        "bot_idx": bot_idx, "bx": x[bot_idx], "bz": z[bot_idx], "bc": curtain[bot_idx],
        "post_idx": post_idx, "px": x[post_idx], "py": y[post_idx], "pz": z[post_idx], "pw": wrap[post_idx],
        "fpost_idx": fpost_idx, "fpx": x[fpost_idx], "fpy": y[fpost_idx], "fpc": curtain[fpost_idx],
        "fcorner_idx": fcorner_idx, "fcx": x[fcorner_idx],
        "z_front": (z > 0.25).astype(np.float32),
        "z_dim": np.where(z > 0.25, 1.0, 0.0).astype(np.float32),
        "z_soft": np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.55, 0.0)).astype(np.float32),
        "clock": 0.0, "flap": 0.0, "way": 1.0,
        "kick": 9.0, "snare": 9.0, "bass": 0.0,
        "tear": 99.0, "pad_tear": 99.0, "pad_cd": 9.0,
        "gel_pos": 0.05, "slit_x": 0.0, "slit_y": 0.25, "slit_glow": 0.0,
        "slit_mode": 0, "note_n": 0, "torn": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(
            clock=0.0, flap=0.0, kick=9.0, snare=9.0, bass=0.0,
            tear=99.0, pad_tear=99.0, gel_pos=0.05, slit_glow=0.0, torn=0.0,
        )

    way_ctrl = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.5 * f.energy) if f.energy > 0.015 else 0.0
    st["clock"] += beats * way_ctrl
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    if ear.snap and s.drive > 0.45:
        st["way"] = -st["way"]
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["tear"] += beats
    st["pad_tear"] += beats
    st["pad_cd"] += dt

    if s.drop:
        st["tear"] = 0.0
        st["torn"] = 1.0
    if f.pad["tear"].pressed and st["pad_cd"] > 0.40:
        st["pad_tear"] = 0.0
        st["pad_cd"] = 0.0
        st["slit_glow"] = 1.0

    active_drop = s.storm > 0.45 or (s.drops > 0 and s.drive > 0.55 and s.calm < 3.0)
    if f.pad["filter"].held:
        active_drop = False
    target_torn = 1.0 if active_drop else 0.0
    st["torn"] += (target_torn - st["torn"]) * (1.0 - np.exp(-beats / (0.30 if target_torn > st["torn"] else 2.5)))

    building = (s.togo < 8.0 and s.since > 8.0) or (not active_drop and ear.lift > 0.42 and s.calm > 4.0)
    squeeze = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0)) if (s.togo < 8.0 and s.since > 8.0) else (
        float(np.clip((ear.lift - 0.35) * 1.5, 0.0, 0.7)) if building else 0.0
    )

    wind = f.knob["wind"]
    gel_k = f.knob["gel"]
    st["flap"] += beats * way_ctrl * st["way"] * wind * (0.48 + 0.78 * s.drive + 0.52 * st["bass"])

    # Hero (voice): moves the uncovered daylight strip on every note
    if h.note:
        st["note_n"] += 1
        st["slit_glow"] = 1.0
        st["slit_mode"] = st["note_n"] % 3
        st["slit_x"] = float(-0.80 + 1.60 * h.pitch)
        st["slit_y"] = float(-0.70 + 1.40 * h.pitch)
    st["slit_glow"] = max(st["slit_glow"] * np.exp(-beats / 0.80), 0.78 * h.level if h.on else 0.0)

    # =========================================================================
    # ACT A: DAY FOR NIGHT (Intro, Verse, Breakdown, or Filter Pad held)
    # Crisp noon bar on front top rail & sand patch on front floor, progressively
    # covered edge-by-edge by a deep blue gel sheet with a sharp luminous rim.
    # =========================================================================
    calm_w = 1.0 - st["torn"]
    if calm_w > 0.02 and alive > 0.01:
        if f.pad["filter"].held:
            want_gel = 1.02
        elif s.drops == 0:
            steps = min(1.0, (s.opened // 4) / 13.0 + 0.12)
            want_gel = float(np.clip((steps + 0.35 * squeeze) * gel_k, 0.0, 1.12))
        else:
            want_gel = float(np.clip((0.76 + 0.28 * squeeze) * gel_k, 0.0, 1.12))
        st["gel_pos"] += (want_gel - st["gel_pos"]) * (1.0 - np.exp(-beats / 1.4))

        gel_edge = st["gel_pos"] * 1.08 - 0.06
        hold_back = 1.0 - 0.60 * squeeze
        kick_pulse = float(np.exp(-st["kick"] / 0.42))
        w_calm = calm_w * alive * hold_back

        # Top rail: ONLY front top rail (plus small front side tips when drive > 0.4) — keeps dark space real
        tz = st["tz"]
        top_zone = (tz > 0.65).astype(np.float32) + ((tz > 0.15) & (tz <= 0.65) & (s.drive > 0.45)).astype(np.float32) * 0.65
        top_bar = top_zone * (0.48 + 0.55 * kick_pulse * max(0.35, s.drive))
        top_gel = np.clip((gel_edge - st["tc"]) * 18.0, 0.0, 1.0)
        _add(rgb, c["noon"], top_bar * (1.0 - top_gel) * w_calm, st["top_idx"])
        _add(rgb, c["moon"], top_bar * top_gel * 0.72 * w_calm, st["top_idx"])

        # Bottom rail: warm sand on front floor rail, narrower during build
        bz = st["bz"]
        sand_span = 0.95 - 0.50 * squeeze
        bot_zone = ((bz > 0.65) & (np.abs(st["bx"]) < sand_span)).astype(np.float32)
        bot_bar = bot_zone * (0.32 + 0.55 * st["bass"] + 0.25 * kick_pulse * s.drive)
        bot_gel = np.clip((gel_edge - st["bc"]) * 18.0, 0.0, 1.0)
        _add(rgb, c["sand"], bot_bar * (1.0 - bot_gel) * w_calm, st["bot_idx"])
        _add(rgb, c["gel"], bot_bar * bot_gel * 0.78 * w_calm, st["bot_idx"])

        # Front posts: crisp beat drop-bolt + sharp blue gel sheet leading rim + one taut fold band
        fpc = st["fpc"]
        f_under = np.clip((gel_edge - fpc) * 18.0, 0.0, 1.0)
        if st["kick"] < 1.1 and s.drive > 0.25:
            bolt_y = 1.0 - 1.9 * st["kick"]
            bolt = np.clip((0.20 - np.abs(st["fpy"] - bolt_y)) * 14.0, 0.0, 1.0) * s.drive
            _add(rgb, c["noon"], bolt * (1.0 - f_under) * w_calm, st["fpost_idx"])
            _add(rgb, c["moon"], bolt * f_under * 0.85 * w_calm, st["fpost_idx"])

        # Taut narrow fold inside the blue gel on front posts only
        fold_y = 0.55 * np.sin(st["clock"] * 0.30 + st["fpx"] * 1.6)
        fold = f_under * np.clip((0.18 - np.abs(st["fpy"] - fold_y)) * 16.0, 0.0, 1.0)
        _add(rgb, c["gel"], fold * (0.55 + 0.35 * st["bass"]) * w_calm, st["fpost_idx"])

        # Luminous leading rim of the sliding blue gel sheet across front face
        rim = np.clip((0.065 - np.abs(st["fc"] - gel_edge)) * 24.0, 0.0, 1.0)
        _add(rgb, c["rim"], rim * (0.78 + 0.35 * kick_pulse) * calm_w * alive, st["front_idx"])

    # =========================================================================
    # ACT B: TORN GEL RIBBONS IN FULL DAYLIGHT (Drops & High-Drive Sections)
    # Crisp flapping blue gel ribbons with real dark gaps & blazing noon/sand
    # daylight hits on kick, snare and bass. Keeps lit fraction around 35-48%.
    # =========================================================================
    torn_w = st["torn"]
    if torn_w > 0.02 and alive > 0.01:
        act = (s.scene + max(0, s.drops - 1)) % 4
        second = s.drops == 2
        third = s.drops >= 3

        rip_boost = float(np.clip(1.0 - st["tear"] / 5.0, 0.0, 1.0))
        kick_hit = float(np.exp(-st["kick"] / 0.34))
        snare_hit = float(np.exp(-st["snare"] / 0.28))
        go = max(0.55, s.drive)
        power = torn_w * alive * go * (0.90 + 0.35 * rip_boost)

        # 1. DAYLIGHT ON TOP & FLOOR: bright sun window on front/side top rails + sand shockwave on front floor
        tz, tx = st["tz"], st["tx"]
        # Noon window pulses wide on kick, stays focused on front + alternating side rail
        top_win = np.where(tz > 0.6, 1.0, np.where(tz > -0.2, 0.72 * (kick_hit > 0.25), 0.0)).astype(np.float32)
        top_noon = top_win * (0.62 + 0.58 * kick_hit)
        _add(rgb, c["noon"], top_noon * power, st["top_idx"])

        # Warm sand wave racing outward from front centre on kick & glowing with bass
        bz, bx = st["bz"], st["bx"]
        reach_b = min(1.1, 0.22 + 1.05 * st["kick"])
        sand_wave = np.clip((0.26 + 0.16 * st["bass"] - np.abs(np.abs(bx) - reach_b)) * 12.0, 0.0, 1.0) * (st["kick"] < 1.0)
        bot_mask = (bz > 0.6).astype(np.float32) + ((bz > -0.25) & (bz <= 0.6) & (st["bass"] > 0.45)).astype(np.float32) * 0.55
        bot_sand = bot_mask * np.maximum(0.30 * st["bass"] * (np.abs(bx) < 0.75), sand_wave * 1.05)
        _add(rgb, c["sand"], bot_sand * power, st["bot_idx"])

        # Kick daylight shaft shooting down the front posts (plus back posts on even beats in drop 2+)
        if st["kick"] < 0.95:
            shaft_y = 1.05 - 2.05 * st["kick"]
            py, pz = st["py"], st["pz"]
            shaft = np.clip((0.26 + 0.16 * rip_boost - np.abs(py - shaft_y)) * 14.0, 0.0, 1.0)
            p_side = (pz > 0.5).astype(np.float32)
            if second or third:
                p_side = np.maximum(p_side, ((pz < -0.5) & ((s.ear.beats % 2) == 0)).astype(np.float32) * 0.65)
            _add(rgb, c["noon"], shaft * p_side * 1.15 * power, st["post_idx"])

        # 2. TORN BLUE GEL RIBBONS: computed ONLY on posts + front rails for crisp gaps & speed
        phase = st["flap"] * 2.15
        ribbon_vis = float(np.clip(gel_k, 0.0, 1.35))
        if ribbon_vis > 0.02:
            px, py, pz, pw = st["px"], st["py"], st["pz"], st["pw"]
            post_w = np.where(pz > 0.5, 1.0, 0.52).astype(np.float32) * ribbon_vis
            if third and act % 2 == 1:
                band = np.sin(py * 5.2 + phase * 1.65)
                rib = np.clip((band - 0.52) * 14.0, 0.0, 1.0)
                redge = np.clip(1.0 - np.abs(band - 0.54) * 18.0, 0.0, 1.0)
            elif act == 0:
                w1 = 0.58 * np.sin(pw * 4.5 - phase) + 0.18 * np.sin(pw * 9.0 - phase * 1.7)
                w2 = -0.52 * np.sin(pw * 3.8 + phase * 1.15 + 1.4)
                hw = 0.14 + 0.08 * st["bass"]
                d1, d2 = np.abs(py - w1), np.abs(py - w2)
                rib = np.maximum(np.clip((hw - d1) * 20.0, 0.0, 1.0), np.clip((hw * 0.9 - d2) * 20.0, 0.0, 1.0))
                redge = np.maximum(np.clip(1.0 - np.abs(d1 - hw) * 26.0, 0.0, 1.0), np.clip(1.0 - np.abs(d2 - hw * 0.9) * 26.0, 0.0, 1.0))
            elif act == 1:
                # Curtain halves whipping vertically along posts, leaving middle dark/daylight
                gap = 0.34 + 0.36 * (0.5 + 0.5 * np.sin(pw * 3.0 - phase * 1.4)) + 0.16 * kick_hit
                d = np.abs(py) - gap
                rib = np.clip(d * 16.0, 0.0, 1.0) * (np.abs(py) < 0.92)
                redge = np.clip(1.0 - np.abs(d) * 22.0, 0.0, 1.0)
            elif act == 2:
                # Diagonal torn film ribbons slicing down the posts
                s1 = np.sin((px * 0.7 + py * 0.8 + pz * 0.35) * 4.2 - phase * 1.5)
                rib = np.clip((s1 - 0.55) * 14.0, 0.0, 1.0)
                redge = np.clip(1.0 - np.abs(s1 - 0.57) * 18.0, 0.0, 1.0)
            else:
                # Two beats taut diagonal bar, two beats shredded flapping ribbons
                if (s.ear.beats % 4) < 2:
                    pos = 0.58 * np.sin(phase * 0.65)
                    d = np.abs(py - pos - 0.30 * px)
                    rib = np.clip((0.20 - d) * 20.0, 0.0, 1.0)
                    redge = np.clip(1.0 - np.abs(d - 0.20) * 24.0, 0.0, 1.0)
                else:
                    w = np.sin(py * 6.8 + pw * 3.2 - phase * 2.0)
                    rib = np.clip((w - 0.54) * 14.0, 0.0, 1.0)
                    redge = np.clip(1.0 - np.abs(w - 0.56) * 18.0, 0.0, 1.0)

            _add(rgb, c["gel"], rib * post_w * (0.85 + 0.35 * st["bass"]) * power, st["post_idx"])
            _add(rgb, c["rim"], redge * post_w * (0.70 + 0.55 * snare_hit) * power, st["post_idx"])

            # Flapping blue ribbon tail across the front top/bottom rails too (narrow segment)
            tail_x = 0.72 * np.sin(phase * 0.85)
            f_rib = np.clip((0.28 + 0.14 * st["bass"] - np.abs(st["bx"] - tail_x)) * 14.0, 0.0, 1.0) * (bz > 0.6) * ribbon_vis
            _add(rgb, c["gel"], f_rib * 0.90 * power, st["bot_idx"])
            _add(rgb, c["rim"], np.clip(1.0 - np.abs(np.abs(st["bx"] - tail_x) - (0.28 + 0.14 * st["bass"])) * 22.0, 0.0, 1.0) * (bz > 0.6) * ribbon_vis * 0.85 * power, st["bot_idx"])

            if second:
                # Second drop adds a counter-flapping moon-silver twin ribbon on front posts
                tw = 0.62 * np.cos(st["fpx"] * 2.2 + phase * 1.45)
                twin = np.clip((0.14 - np.abs(st["fpy"] - tw)) * 20.0, 0.0, 1.0) * ribbon_vis
                _add(rgb, c["moon"], twin * 0.95 * power, st["fpost_idx"])

        # Snare whip-crack: crisp silver-moon snap on alternating front corners
        if snare_hit > 0.08:
            whip = ((st["fcx"] * st["way"]) > 0.0).astype(np.float32) * snare_hit * 1.05 * power
            _add(rgb, c["moon"], whip, st["fcorner_idx"])

        # Opening drop tear line: crisp blazing daylight rip sweeping outward across front face ONLY
        if st["tear"] < 3.2:
            reach = 0.12 + 0.58 * st["tear"]
            rip_band = np.clip((0.18 - np.abs(np.abs(st["fx"]) - reach)) * 20.0, 0.0, 1.0)
            rip_fade = float(np.clip(1.0 - st["tear"] / 3.2, 0.0, 1.0))
            _add(rgb, c["noon"], rip_band * rip_fade * 1.35 * alive, st["front_idx"])

    # Pre-drop fade to black (hero stays lit longest)
    if s.light < 0.999:
        rgb *= s.light

    # =========================================================================
    # THE HERO: THE UNCOVERED DAYLIGHT STRIP (razor sharp on the front)
    # =========================================================================
    if st["pad_tear"] < 2.0:
        gash_w = 0.12 + 0.22 * (1.0 - st["pad_tear"] / 2.0)
        gash = np.clip((gash_w - np.abs(st["fx"] - 0.22 * st["fy"])) * 24.0, 0.0, 1.0)
        gash_fade = float(np.clip(1.0 - st["pad_tear"] / 2.0, 0.0, 1.0))
        lit = np.flatnonzero(gash > 0.03)
        if lit.size:
            ti = st["front_idx"][lit]
            g = gash[lit] * gash_fade
            rgb[ti] *= (1.0 - 0.75 * g)[:, None]
            _add(rgb, c["noon"], g * 1.35, ti)

    hero_pow = st["slit_glow"] * s.hero_light * alive
    if hero_pow > 0.04:
        width = 0.12 + 0.10 * h.level + (0.05 if st["torn"] > 0.5 else 0.0)
        if building and st["torn"] < 0.5:
            width *= max(0.35, 1.0 - 0.55 * squeeze)
        if st["slit_mode"] == 0:
            slit = np.clip((width - np.abs(st["fx"] - st["slit_x"])) * 24.0, 0.0, 1.0)
            idx = st["front_idx"]
        elif st["slit_mode"] == 1:
            slit = np.clip((width * 1.25 - np.abs(st["fpy"] - st["slit_y"])) * 20.0, 0.0, 1.0)
            idx = st["fpost_idx"]
        else:
            slit = np.clip((width - np.abs(0.7 * st["fx"] + 0.7 * st["fy"] - st["slit_x"] * 0.6)) * 22.0, 0.0, 1.0)
            idx = st["front_idx"]
        lit = np.flatnonzero(slit > 0.03)
        if lit.size:
            ti = idx[lit]
            sl = slit[lit]
            rgb[ti] *= (1.0 - 0.72 * sl * min(1.0, hero_pow))[:, None]
            core = np.clip(sl * 1.5 - 0.4, 0.0, 1.0)
            _add(rgb, c["sand"], sl * (1.0 - core) * hero_pow * 1.1, ti)
            _add(rgb, c["noon"], core * hero_pow * 1.4, ti)

    f.light("tear", c["noon"], 0.25 + 0.75 * float(np.exp(-st["pad_tear"] / 1.0)))
    f.light("filter", c["gel"], 1.0 if f.pad["filter"].held else 0.3 + 0.5 * (1.0 - st["torn"]))
