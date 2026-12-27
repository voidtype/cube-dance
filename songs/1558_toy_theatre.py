"""A toy theatre from a cut-out sheet: thin cardboard flats in primrose yellow, duck-egg teal and tomato red
slide in from the left and right wings on taut white wires at distinct depths — rolling hills, a gently rocking
swing, and a small storybook house. Each piano note nudges a layer sideways on its wire with a crisp spring
bounce. Before each drop the wires pull taut toward the wings; on the drop every wire yanks together and the
layered cardboard cutouts shuffle through one another without muddying into a rolling mechanical stage sea —
duck-egg waves below, primrose swells peeking behind, and a tomato cutout riding the upper crest on every beat."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Childhood Memories (feat. Kito & Sam Frank) - Metrik Remix",
    "artist": "Rockwell feat. Kito & Sam Frank, Rockwell, Kito, Sam Frank",
    "bpm": 174.0,
    "seconds": 297,
}
SWATCHES = {
    "primrose": "#ffe030",
    "duckegg": "#28e8cc",
    "tomato": "#ff2814",
    "sea": "#0674b0",
    "wire": "#f8f4e8",
}
KNOBS = {
    "wires": Knob(1.0, 0.2, 1.8),
    "depth": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "nudge": Pad("fire", "wire"),
    "curtain": Pad("hold", "tomato"),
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

    front_idx = np.flatnonzero(z > 0.35)
    mid_idx = np.flatnonzero((z >= -0.38) & (z <= 0.38))
    back_idx = np.flatnonzero(z < -0.35)
    ftop_idx = np.flatnonzero((~at.post) & (z > 0.65) & (y > 0.75))
    fbot_idx = np.flatnonzero((~at.post) & (z > 0.65) & (y < -0.75))
    fpost_idx = np.flatnonzero(at.post & (z > 0.55))

    return {
        "hero": Hero("stab", 320, 1200),
        "score": Score(),
        "x": x, "y": y, "z": z,
        "z_front": np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.78, 0.55)).astype(np.float32),
        "z_sea": np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.72, 0.0)).astype(np.float32),
        "front_idx": front_idx, "fx": x[front_idx], "fy": y[front_idx],
        "mid_idx": mid_idx, "mx": x[mid_idx], "my": y[mid_idx], "mz": z[mid_idx],
        "back_idx": back_idx, "bx": x[back_idx], "by": y[back_idx],
        "ftop_idx": ftop_idx, "ftx": x[ftop_idx],
        "fbot_idx": fbot_idx, "fbx": x[fbot_idx],
        "fpost_idx": fpost_idx, "fpx": x[fpost_idx], "fpy": y[fpost_idx],
        "clock": 0.0, "wave": 0.0, "kick": 9.0, "snare": 9.0, "bass": 0.0,
        "roar": 0.0, "sea_mix": 0.0, "pull_age": 99.0,
        "nudge_pos": np.zeros(3, np.float32),
        "nudge_vel": np.zeros(3, np.float32),
        "nudge_glow": np.zeros(3, np.float32),
        "nudge_which": 0, "nudge_cd": 9.0, "pad_nudge": 99.0,
        "boat_side": 1.0, "boat_x": 0.55,
        "curtain_pos": 0.0, "drop_count": 0, "was_calm": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(
            clock=0.0, wave=0.0, kick=9.0, snare=9.0, bass=0.0, roar=0.0,
            sea_mix=0.0, pull_age=99.0, pad_nudge=99.0, curtain_pos=0.0,
            drop_count=0, was_calm=False,
        )
        st["nudge_pos"][:] = 0.0
        st["nudge_vel"][:] = 0.0
        st["nudge_glow"][:] = 0.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.8 * f.energy) if f.energy > 0.015 else 0.0
    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    loud_now = max(
        s.drive,
        float(np.clip((f.energy - 0.38) / 0.32, 0.0, 1.0)),
        0.85 * st["bass"],
        float(np.clip((float(f.audio.level) - 0.36) / 0.34, 0.0, 1.0)),
    )
    st["roar"] += (loud_now - st["roar"]) * (1.0 - np.exp(-beats / (0.6 if loud_now > st["roar"] else 3.2)))
    roar = st["roar"]

    st["pull_age"] += beats
    st["pad_nudge"] += beats
    st["nudge_cd"] += dt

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
        st["pull_age"] = 0.0
        st["sea_mix"] = 1.0
        st["drop_count"] = max(st["drop_count"] + 1, s.drops, past_chorus)
        st["was_calm"] = False

    if roar < 0.52 and st["drop_count"] > 0 and st["pull_age"] > 20.0:
        st["was_calm"] = True
    # Only re-enter sea without a Chorus drop if no chorus is coming soon (works when f.track is None too)
    if st["was_calm"] and roar > 0.78 and ear.kick and s.togo > 70.0:
        st["was_calm"] = False
        st["pull_age"] = 0.0
        st["drop_count"] += 1

    # Child's hand nudging a cut-out layer on every piano note (or Nudge pad press)
    if h.note:
        k = st["nudge_which"] % 3
        st["nudge_which"] += 1
        sign = 1.0 if (st["nudge_which"] % 2 == 0) else -1.0
        st["nudge_vel"][k] += sign * (1.35 + 0.65 * h.level)
        st["nudge_glow"][k] = 1.0

    if f.pad["nudge"].pressed and st["nudge_cd"] > 0.38:
        st["pad_nudge"] = 0.0
        st["nudge_cd"] = 0.0
        st["nudge_vel"] += np.array([1.6, -1.6, 1.4], np.float32)
        st["nudge_glow"][:] = 1.0

    step = min(0.25, beats)
    st["nudge_vel"] += (-12.0 * st["nudge_pos"] - 4.2 * st["nudge_vel"]) * step
    st["nudge_pos"] = np.clip(st["nudge_pos"] + st["nudge_vel"] * step, -0.55, 0.55)
    st["nudge_glow"] *= np.float32(np.exp(-beats / 0.85))

    if ear.snap and (s.drive > 0.45 or roar > 0.55):
        st["boat_side"] = -st["boat_side"]
    st["boat_x"] += (0.60 * st["boat_side"] - st["boat_x"]) * (1.0 - np.exp(-beats / 0.85))

    c_goal = 1.0 if f.pad["curtain"].held else 0.0
    st["curtain_pos"] += (c_goal - st["curtain_pos"]) * (1.0 - np.exp(-beats / 0.85))

    # Pull back cleanly to the quiet toy theatre during the build up to any drop (or after a breakdown before the next chorus)
    pre_drop = (s.togo < 16.0 and s.since > 8.0) or (st["was_calm"] and s.togo < 75.0)
    in_breakdown = (roar < 0.50 and s.calm > 2.0 and s.since > 14.0) or (st["drop_count"] > 0 and roar < 0.44 and s.since > 14.0)
    want_sea = (not pre_drop) and (not in_breakdown) and (s.storm > 0.42 or (st["drop_count"] > 0 and (not st["was_calm"]) and roar > 0.54))
    st["sea_mix"] += ((1.0 if want_sea else 0.0) - st["sea_mix"]) * (
        1.0 - np.exp(-beats / (0.30 if want_sea else 2.0))
    )

    wires_k = f.knob["wires"]
    depth_k = f.knob["depth"]
    kick_hit = float(np.exp(-st["kick"] / 0.62))
    snare_hit = float(np.exp(-st["snare"] / 0.52))
    st["wave"] += beats * way * wires_k * (0.38 + 0.70 * max(s.drive, roar) + 0.35 * st["bass"])

    if alive > 0.01:
        sea_w = st["sea_mix"]
        stage_w = 1.0 - sea_w
        squeeze = float(np.clip(1.0 - s.togo / 14.0, 0.0, 1.0)) if pre_drop else 0.0
        hold_back = 1.0 - 0.52 * squeeze

        # =====================================================================
        # ACT A: THE CUT-OUT TOY THEATRE (Intro, Verses, Breakdown, Pre-Drop)
        # Compact, delicate storybook cardboard layers with real dark space
        # around them so the drop sea opens much wider and brighter!
        # =====================================================================
        if stage_w > 0.02:
            sw = stage_w * alive * hold_back
            prog = min(1.0, (s.opened / 24.0) + 0.25) if st["drop_count"] == 0 else 1.0
            wing_pull = 1.0 - 0.45 * squeeze

            # 1. Primrose hill flat (compact left-lower cardboard mound on front face)
            hill_in = float(np.clip(prog * 1.4, 0.30, 1.0)) * wing_pull
            n0 = float(st["nudge_pos"][0]) * wires_k
            hill_edge = -1.02 + 1.15 * hill_in + n0
            fx, fy = st["fx"], st["fy"]
            hill_card = np.clip((hill_edge - fx) * 16.0, 0.0, 1.0) * np.clip((-0.18 + 0.35 * depth_k - fy) * 10.0, 0.0, 1.0)
            _add(rgb, c["primrose"], hill_card * (0.58 + 0.22 * kick_hit * s.drive + 0.22 * st["nudge_glow"][0]) * sw, st["front_idx"])

            # 2. Duck-egg swing (hanging ropes on front top rail + compact swinging seat + thin mid-stage flat)
            swing_in = float(np.clip((prog - 0.15) * 1.4, 0.25, 1.0)) * wing_pull
            n1 = float(st["nudge_pos"][1]) * wires_k
            sway = (0.42 * np.sin(st["clock"] * 0.55) + n1 * 0.85) * wires_k
            rope_l = np.clip((0.10 - np.abs(st["ftx"] - (sway - 0.20))) * 24.0, 0.0, 1.0)
            rope_r = np.clip((0.10 - np.abs(st["ftx"] - (sway + 0.20))) * 24.0, 0.0, 1.0)
            seat = np.clip((0.20 - np.abs(st["fbx"] - sway)) * 20.0, 0.0, 1.0)
            _add(rgb, c["duckegg"], np.maximum(rope_l, rope_r) * (0.64 + 0.28 * st["nudge_glow"][1]) * swing_in * sw, st["ftop_idx"])
            _add(rgb, c["duckegg"], seat * (0.68 + 0.22 * kick_hit) * swing_in * sw, st["fbot_idx"])
            if depth_k > 0.30:
                mid_flat = np.clip((0.16 * depth_k - np.abs(st["mz"] - 0.18 * np.sin(st["clock"] * 0.4 + n1))) * 14.0, 0.0, 1.0)
                _add(rgb, c["duckegg"], mid_flat * (0.48 + 0.20 * st["bass"]) * swing_in * sw, st["mid_idx"])

            # 3. Small tomato-red cardboard house on the front-right wing
            house_in = float(np.clip((prog - 0.30) * 1.5, 0.20, 1.0)) * wing_pull
            n2 = float(st["nudge_pos"][2]) * wires_k
            hx_edge = 1.02 - 0.65 * house_in + n2
            house_front = np.clip((fx - hx_edge) * 16.0, 0.0, 1.0) * np.clip((0.40 * depth_k - np.abs(fy - 0.05)) * 12.0, 0.0, 1.0)
            _add(rgb, c["tomato"], house_front * (0.66 + 0.25 * st["nudge_glow"][2] + 0.18 * snare_hit) * sw, st["front_idx"])

            # Taut crisp wire glint on top rail right before drop
            if squeeze > 0.18:
                wire_bar = np.clip((0.75 - np.abs(st["ftx"])) * 10.0, 0.0, 1.0) * squeeze
                _add(rgb, c["wire"], wire_bar * 0.55 * stage_w * alive, st["ftop_idx"])

        # =====================================================================
        # ACT B: THE MECHANICAL STAGE SEA (Drops & Loud Post-Drop Sections!)
        # Painter's-algorithm layered cardboard waves: exclusive colour bands
        # so duck-egg, deep sea, primrose and tomato stay vivid and never wash white!
        # =====================================================================
        if sea_w > 0.02:
            act = (s.scene + max(0, st["drop_count"] - 1)) % 4
            second = st["drop_count"] >= 2
            go = max(0.72, roar)
            burst = float(np.clip(1.0 - st["pull_age"] / 6.0, 0.0, 1.0))
            dpow = sea_w * alive * go * (1.08 + 0.36 * burst)

            w_t = st["wave"] * (1.28 if second else 1.0)
            x, y, z = st["x"], st["y"], st["z"]
            amp = float(np.clip((0.36 + 0.14 * st["bass"] + 0.10 * kick_hit + 0.12 * burst) * depth_k, 0.22, 0.68))
            n0, n1, n2 = float(st["nudge_pos"][0]), float(st["nudge_pos"][1]), float(st["nudge_pos"][2])
            zf = st["z_sea"]

            if act == 0 or act == 2:
                # Layered cardboard ocean waves rolling across the front & side wireframe (back stays crisp dark!)
                c1 = -0.25 + amp * np.sin(x * 2.4 - w_t * 1.45 + z * 0.85 + n0 * 1.8)
                c2 = 0.14 + amp * 0.85 * np.sin(x * 2.0 + w_t * 1.25 - z * 0.95 + 1.7 + n1 * 1.8)
                in_sea = np.clip((c1 - y) * 14.0, 0.0, 1.0) * np.clip((y - (c1 - 0.62)) * 12.0, 0.0, 1.0)
                crest_rim = np.clip((0.15 - np.abs(y - c1)) * 18.0, 0.0, 1.0)
                in_prim = np.clip((c2 - y) * 14.0, 0.0, 1.0) * np.clip((y - c1) * 14.0, 0.0, 1.0) * np.clip(((c1 + 0.36) - y) * 14.0, 0.0, 1.0)

                _add(rgb, c["sea"], in_sea * (1.0 - 0.75 * crest_rim) * zf * 0.95 * dpow)
                _add(rgb, c["duckegg"], crest_rim * zf * (1.08 + 0.22 * kick_hit) * dpow)
                _add(rgb, c["primrose"], in_prim * zf * (0.98 + 0.20 * kick_hit) * dpow)

                if act == 2:
                    swing_x = 0.82 * np.sin(w_t * 0.95 + n2)
                    above = np.clip((y - np.maximum(c1, c2)) * 10.0, 0.0, 1.0)
                    swing = np.clip((0.26 - np.abs(x - swing_x - 0.22 * y)) * 14.0, 0.0, 1.0) * (z > 0.25) * above
                    _add(rgb, c["tomato"], swing * 1.15 * dpow)
            elif act == 1:
                # Depth-shuffle leapfrog: three crisp narrow Z-planes shuttle back-to-front!
                za = np.sin(w_t * 1.10 + n0)
                zb = np.sin(w_t * 1.10 + 2.09 + n1)
                zc = np.sin(w_t * 1.10 + 4.18 + n2)
                pa = np.clip((0.22 * depth_k - np.abs(z - za)) * 14.0, 0.0, 1.0) * (y < 0.55)
                pb = np.clip((0.20 * depth_k - np.abs(z - zb)) * 14.0, 0.0, 1.0) * (1.0 - pa) * (y > -0.65)
                pc = np.clip((0.20 * depth_k - np.abs(z - zc)) * 14.0, 0.0, 1.0) * (1.0 - np.maximum(pa, pb)) * (y > -0.35)
                _add(rgb, c["duckegg"], pa * (0.98 + 0.22 * kick_hit) * dpow)
                _add(rgb, c["primrose"], pb * (0.98 + 0.20 * kick_hit) * dpow)
                _add(rgb, c["tomato"], pc * (1.02 + 0.22 * snare_hit) * dpow)
            else:
                c1 = -0.28 + amp * np.sin(x * 2.4 - w_t * 1.45 + z * 0.7)
                in_sea = np.clip((c1 - y) * 14.0, 0.0, 1.0) * np.clip((y - (c1 - 0.58)) * 12.0, 0.0, 1.0)
                crest = np.clip((0.15 - np.abs(y - c1)) * 18.0, 0.0, 1.0)
                _add(rgb, c["sea"], in_sea * (1.0 - 0.75 * crest) * zf * 0.92 * dpow)
                _add(rgb, c["duckegg"], crest * zf * 1.08 * dpow)
                above = np.clip((y - c1) * 12.0, 0.0, 1.0) * (z > 0.25)
                shift = 0.70 * np.sin(w_t * 0.90)
                f_prim = np.clip((0.30 - np.abs(x - shift)) * 14.0, 0.0, 1.0) * above
                f_tom = np.clip((0.28 - np.abs(x + shift)) * 14.0, 0.0, 1.0) * above * (1.0 - f_prim)
                _add(rgb, c["primrose"], f_prim * 1.02 * dpow)
                _add(rgb, c["tomato"], f_tom * 1.08 * dpow)

            # Bobbing tomato cardboard house/boat riding high on the front crest (snapping wings on snare!)
            bx = st["boat_x"] + 0.18 * np.sin(w_t * 1.3)
            by = 0.58 + 0.30 * np.sin(w_t * 1.5)
            boat = np.clip((0.38 - np.hypot(st["fx"] - bx, st["fy"] - by)) * 14.0, 0.0, 1.0)
            # Carve out behind the boat so tomato red stays vivid and never muddies white!
            bl = np.flatnonzero(boat > 0.05)
            if bl.size:
                bi = st["front_idx"][bl]
                bm = boat[bl]
                rgb[bi] *= (1.0 - 0.85 * bm)[:, None]
                _add(rgb, c["tomato"], bm * (1.08 + 0.25 * snare_hit) * dpow, bi)

            # Kick pulses a crisp paper-white foam highlight along the front posts (localized, no whitewash!)
            if st["kick"] < 0.85:
                foam_y = -0.90 + 1.85 * min(1.0, st["kick"] * 1.15)
                foam = np.clip((0.14 - np.abs(st["fpy"] - foam_y)) * 18.0, 0.0, 1.0)
                _add(rgb, c["wire"], foam * (0.72 + 0.22 * burst) * dpow, st["fpost_idx"])

            # Second drop: crisp thin white scalloped foam edge riding the front wave crest
            if second:
                fcrest = 0.22 + amp * np.sin(st["fx"] * 3.0 - w_t * 1.65)
                foam_line = np.clip((0.075 - np.abs(st["fy"] - fcrest)) * 26.0, 0.0, 1.0)
                _add(rgb, c["wire"], foam_line * 0.85 * dpow, st["front_idx"])

            # Opening wire-pull flash: sharp crisp paper-white pull racing inward along front top rail ONLY
            if st["pull_age"] < 3.0:
                pfade = float(np.clip(1.0 - st["pull_age"] / 3.0, 0.0, 1.0))
                reach = 1.0 - min(1.0, st["pull_age"] * 0.72)
                pull_t = np.clip((0.24 - np.abs(np.abs(st["ftx"]) - reach)) * 18.0, 0.0, 1.0)
                _add(rgb, c["wire"], pull_t * pfade * 1.35 * alive, st["ftop_idx"])

    if st["curtain_pos"] > 0.03 and alive > 0.01:
        edge = 1.05 - 0.85 * st["curtain_pos"]
        curt = np.clip((np.abs(st["fx"]) - edge) * 16.0, 0.0, 1.0)
        cl = np.flatnonzero(curt > 0.04)
        if cl.size:
            ci = st["front_idx"][cl]
            cm = curt[cl]
            rgb[ci] *= (1.0 - 0.85 * cm)[:, None]
            _add(rgb, c["tomato"], cm * 0.98 * alive, ci)

    if s.light < 0.999:
        rgb *= s.light

    # =========================================================================
    # THE HERO ON TOP: CRISP WHITE WIRE GLINT WHEN THE CHILD'S HAND NUDGES A FLAT
    # =========================================================================
    peak_nudge = float(st["nudge_glow"].max())
    hero_pow = max(peak_nudge, 0.65 * h.level if h.on else 0.0) * s.hero_light * alive
    if hero_pow > 0.05:
        which = int(np.argmax(st["nudge_glow"]))
        nx = float(-0.75 + 1.50 * h.pitch)
        if which == 0:
            glint = np.clip((0.18 - np.abs(st["fbx"] - nx)) * 20.0, 0.0, 1.0)
            _add(rgb, c["wire"], glint * hero_pow * 1.15, st["fbot_idx"])
        elif which == 1:
            glint = np.clip((0.18 - np.abs(st["ftx"] - nx)) * 20.0, 0.0, 1.0)
            _add(rgb, c["wire"], glint * hero_pow * 1.15, st["ftop_idx"])
        else:
            ny = float(-0.70 + 1.40 * h.pitch)
            glint = np.clip((0.18 - np.abs(st["fpy"] - ny)) * 20.0, 0.0, 1.0)
            _add(rgb, c["wire"], glint * hero_pow * 1.15, st["fpost_idx"])

    f.light("nudge", c["wire"], 0.25 + 0.75 * float(np.exp(-st["pad_nudge"] / 1.0)))
    f.light("curtain", c["tomato"], 1.0 if f.pad["curtain"].held else 0.30 + 0.50 * (1.0 - st["sea_mix"]))
