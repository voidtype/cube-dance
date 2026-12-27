"""A black cockerel in a yard of vermilion light. Facing the crowd, the front face and floor rails glow with
slatted vermilion courtyard light while El Gallo Negro appears only as missing colour—a fat chest, a hooked
comb with a razor crimson rim, and a sweeping sickle tail strutting back and forth across the front frame,
bobbing on every kick and pausing to scratch the floor so two bright flint sparks fly up behind his heels.
Before a drop he crouches low at the foot of a front post and the vermilion yard narrows down around him.
At the drop he crows: his black neck shoots straight up the front post and a wide wedge of yellow dawn erupts
out of his beak across the front face and sides. Later scenes let him strut across the sunlit dawn, square off
in mirrored front-post spurs, and double-crow on later drops.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "El Gallo Negro - Original Mix",
    "artist": "Loco Dice",
    "bpm": 123.0,
    "seconds": 569,
}
SWATCHES = {
    "vermilion": "#ff2606",
    "yard": "#9c0c00",
    "dust": "#ff5c14",
    "spark": "#ffd884",
    "dawn": "#ffde1e",
    "beak": "#fff6c2",
}
KNOBS = {
    "strut": Knob(1.0, 0.2, 2.0),
    "dawn": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "crow": Pad("fire", "dawn"),
    "scratch": Pad("hold", "spark"),
}


def _add(rgb, tone, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Front face & yard indices (crowd sees z > 0 straight on)
    front = np.flatnonzero(z > 0.72)
    fx, fy = x[front].astype(np.float32), y[front].astype(np.float32)

    # Slatted courtyard wall / fence pattern across front & front-half of floor
    # Leaves crisp dark gaps so the yard itself is textured, never a flat wash
    slat = (np.sin(fx * 9.5 + fy * 1.4) > -0.25).astype(np.float32)
    front_floor = np.flatnonzero((y < -0.78) & (z > 0.72))
    side_floor = np.flatnonzero((y < -0.78) & (z <= 0.72) & (z > -0.55))
    front_top = np.flatnonzero((y > 0.78) & (z > 0.72))
    side_top = np.flatnonzero((y > 0.78) & (z <= 0.72) & (z > -0.45))

    # Front posts (left = -1, right = +1) for the crowing neck & spurs
    post_l = np.flatnonzero(at.post & (x < -0.55) & (z > 0.55))
    post_r = np.flatnonzero(at.post & (x > 0.55) & (z > 0.55))
    back_posts = np.flatnonzero(at.post & (z < -0.55))

    # Precompute beak-corner vectors for the yellow dawn wedge fanning from top-left (-1, 1, 1) or top-right (1, 1, 1)
    # Direction from beak across the front face (z > 0) and front-half of sides, keeping the back dark!
    wedge_data = []
    for side_sign in (-1.0, 1.0):
        dx = x - side_sign * 0.96
        dy = y - 0.90
        dz = z - 0.96
        dist = np.sqrt(dx * dx + dy * dy + dz * dz + 1e-6).astype(np.float32)
        # Aim diagonally across the front face toward the opposite lower front corner
        aim = np.array([-side_sign * 0.85, -0.48, -0.22], np.float32)
        aim /= np.linalg.norm(aim)
        cos_a = ((dx * aim[0] + dy * aim[1] + dz * aim[2]) / dist).astype(np.float32)
        wedge_data.append((dist, cos_a))

    # Floor & lower-post spark trajectories (precomputed front + side lower LEDs for fast spark arcs)
    spark_idx = np.flatnonzero((y < 0.35) & (z > -0.15))
    sx, sy, sz = x[spark_idx].astype(np.float32), y[spark_idx].astype(np.float32), z[spark_idx].astype(np.float32)

    # Front corners (z > 0): 1=(-,-,+), 5=(+,-,+), 3=(-,+,+), 7=(+,+,+)
    beak_corners = (
        np.flatnonzero(np.linalg.norm(p - np.array([-1.0, 1.0, 1.0], np.float32), axis=1) < 0.42),
        np.flatnonzero(np.linalg.norm(p - np.array([1.0, 1.0, 1.0], np.float32), axis=1) < 0.42),
    )

    return {
        "hero": Hero("lead", 300, 950),
        "score": Score(),
        "at": at,
        "x": x, "y": y, "z": z,
        "front": front, "fx": fx, "fy": fy, "slat": slat,
        "front_floor": front_floor, "side_floor": side_floor,
        "front_top": front_top, "side_top": side_top,
        "post_l": post_l, "post_r": post_r, "back_posts": back_posts,
        "wedge_data": wedge_data,
        "spark_idx": spark_idx, "sx": sx, "sy": sy, "sz": sz,
        "beak_corners": beak_corners,
        # dynamic state
        "clock": 0.0,
        "gx": -0.35,        # rooster x position across front face (-0.95..0.95)
        "gdir": 1.0,        # facing direction (+1 right, -1 left)
        "bob": 0.0,         # head-bob impulse on beat
        "scratch_t": 0.0,   # >0 while paused to scratch
        "sparks": [],       # list of [x, y, vx, vy, age]
        "crow": 99.0,       # beats since drop/crow started
        "crow_side": 0,     # 0=left front post, 1=right front post
        "dawn_open": 0.0,   # 0=vermilion yard, 1=dawn storm
        "kick_env": 0.0,
        "snap_env": 0.0,
        "bass": 0.0,
        "hero_hit": 0.0,
        "crow_cool": 9.0,
        "step_n": 0,
    }


def _spawn_sparks(st, gx, gdir, power=1.0):
    """Kick two hot flint sparks backward and upward off the yard floor behind the cockerel."""
    for k in range(2):
        vx = -gdir * (0.65 + 0.35 * k) * power
        vy = (1.05 + 0.40 * k) * power
        st["sparks"] = st["sparks"][-5:] + [[float(gx - gdir * 0.12), -0.92, float(vx), float(vy), 0.0]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    dt = f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    k_strut = f.knob["strut"]
    k_dawn = f.knob["dawn"]

    if f.discontinuity:
        st["sparks"].clear()
        st.update(
            clock=0.0, gx=-0.35, gdir=1.0, bob=0.0, scratch_t=0.0,
            crow=99.0, dawn_open=0.0, kick_env=0.0, snap_env=0.0,
            bass=0.0, hero_hit=0.0, crow_cool=9.0, step_n=0,
        )

    alive = min(1.0, 3.0 * f.energy + 0.05)
    st["clock"] += beats * way
    st["crow"] += beats
    st["crow_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    raging = s.storm > 0.50 and s.drops > 0
    target_dawn = 1.0 if raging else 0.0
    st["dawn_open"] += (target_dawn - st["dawn_open"]) * (
        1.0 - np.exp(-beats / (0.16 if target_dawn > st["dawn_open"] else 2.6))
    )
    dawn_open = st["dawn_open"]

    # Pre-drop build crouch: pull rooster to his crowing front post and narrow yard brightness
    crouching = (not raging) and (s.togo < 16.0)
    build_hold = float(np.clip(0.28 + 0.72 * (s.togo / 16.0), 0.28, 1.0)) if crouching else 1.0

    # Strutting & scratching rhythm
    scratch_pad = f.pad["scratch"].held
    if ear.kick or (ear.beat and s.drive > 0.45):
        st["kick_env"] = 1.0
        st["bob"] = 1.0
        st["step_n"] += 1
        if scratch_pad:
            st["scratch_t"] = 1.5
            _spawn_sparks(st, st["gx"], st["gdir"], 1.15)
        elif crouching:
            # Crouch tightly at the base of the upcoming crowing post
            goal_x = -0.92 if st["crow_side"] == 0 else 0.92
            st["gx"] += (goal_x - st["gx"]) * 0.45
            st["gdir"] = 1.0 if st["crow_side"] == 0 else -1.0
        else:
            # Every 8 beats, pause for 2 beats to scratch the dirt; otherwise strut boldly
            if st["step_n"] % 8 in (6, 7):
                st["scratch_t"] = 1.6
                _spawn_sparks(st, st["gx"], st["gdir"], 0.95 + 0.25 * s.drive)
            else:
                stride = (0.24 + 0.16 * s.drive) * k_strut * (1 if way >= 0 else -1)
                st["gx"] += st["gdir"] * stride
                if st["gx"] > 0.88:
                    st["gx"], st["gdir"] = 0.88, -1.0
                elif st["gx"] < -0.88:
                    st["gx"], st["gdir"] = -0.88, 1.0
    st["kick_env"] *= np.exp(-beats / 0.52)
    st["bob"] *= np.exp(-beats / 0.38)
    st["scratch_t"] = max(0.0, st["scratch_t"] - beats)

    # Snare triggers crisp double scrape sparks off the floor
    if ear.snap:
        st["snap_env"] = 1.0
        if s.drive > 0.30 or raging:
            _spawn_sparks(st, st["gx"], st["gdir"], 1.0 + 0.3 * dawn_open)
    st["snap_env"] *= np.exp(-beats / 0.36)

    # Drop or manual crow pad: neck rockets up the front post & yellow dawn bursts from beak!
    pad_crow = f.pad["crow"].pressed and st["crow_cool"] > 0.45
    if s.drop or pad_crow:
        st["crow"] = 0.0
        st["kick_env"] = 1.0
        if s.drop:
            st["dawn_open"] = 1.0
            st["crow_side"] = (s.drops - 1) % 2
        else:
            st["crow_cool"] = 0.0
            st["crow_side"] = 1 - st["crow_side"]
        st["gx"] = -0.92 if st["crow_side"] == 0 else 0.92
        st["gdir"] = 1.0 if st["crow_side"] == 0 else -1.0
        _spawn_sparks(st, st["gx"], st["gdir"], 1.35)

    # Hero: Loco Dice hypnotic hook flicks the rooster's comb/beak cry
    if h.note:
        st["hero_hit"] = 1.0
        if not crouching and st["scratch_t"] > 0.1:
            _spawn_sparks(st, st["gx"], st["gdir"], 1.1)
    st["hero_hit"] *= np.exp(-beats / 0.45)

    k_hit = st["kick_env"]
    s_hit = st["snap_env"]
    go = s.drive * alive
    act = (s.scene + (2 if s.drops >= 2 else 0)) % 4
    phrase = (ear.beats // 8) % 4
    side = st["crow_side"]
    gx, gdir = st["gx"], st["gdir"]

    # =========================================================================
    # 1. VERMILION YARD (Intro, Verse, Breakdown, Build — stark negative-space stage)
    #    Front face bathed in warm slatted vermilion; ~16-22% lit, narrows tightly in build.
    # =========================================================================
    yard_mix = 1.0 - 0.78 * dawn_open
    if yard_mix > 0.02:
        if crouching:
            shrink = 0.30 + 0.70 * (s.togo / 16.0)
            y_lim = -0.35 + 1.15 * shrink
            yard_mask = (st["fy"] < y_lim) & ((st["slat"] > 0.5) | (st["fy"] < -0.82))
        else:
            # Slatted vermilion courtyard across front face (lower half fuller, upper posts slatted, top rail sparse)
            yard_mask = ((st["fy"] < -0.10) | ((st["fy"] < 0.75) & (st["slat"] > 0.5)))

        low_heat = np.clip((0.10 - st["fy"]) * 0.95, 0.0, 1.0)
        v_glow = (0.42 + 0.30 * low_heat + 0.30 * k_hit * go) * yard_mask * yard_mix * alive * build_hold
        _add(rgb, c["vermilion"], v_glow * 0.88, st["front"])
        _add(rgb, c["yard"], (0.30 + 0.36 * bass) * yard_mask * yard_mix * alive * build_hold, st["front"])

        # Side floor bass accent only when kick/bass hits hard
        if s.drive > 0.45 and bass > 0.30:
            sf_mask = (st["z"][st["side_floor"]] > 0.05)
            _add(rgb, c["yard"], sf_mask * (0.45 + 0.45 * bass) * yard_mix * go * build_hold, st["side_floor"])

    # =========================================================================
    # 2. THE DAWN STORM (Drops & Chorus — crisp yellow dawn wedge + vermilion yard)
    #    Opens wide on front & sides (~36-48% lit), real darkness behind the wedge!
    # =========================================================================
    if dawn_open > 0.02:
        # --- Act 0: The Crow — razor-sharp wedge of yellow dawn erupting from beak across front ---
        if act == 0 or st["crow"] < 6.0:
            dist, cos_a = st["wedge_data"][side]
            # Wedge shoots out from beak over first 1.2 beats, then breathes with kick & bass
            open_t = min(1.0, st["crow"] / 1.1) if st["crow"] < 6.0 else 1.0
            reach = 1.45 + 1.65 * open_t
            half_cos = 0.82 - 0.24 * open_t - 0.06 * k_hit - 0.05 * bass
            # Strictly keep wedge on front face and front-half sides (back stays stark dark!)
            front_half = st["z"] > 0.12
            wedge = front_half * np.clip((cos_a - half_cos) * 14.0, 0.0, 1.0) * np.clip((reach - dist) * 2.2, 0.0, 1.0)
            rays = 0.70 + 0.30 * np.sin(cos_a * 22.0 - st["clock"] * 2.0)
            _add(rgb, c["dawn"], wedge * rays * (0.85 + 0.35 * k_hit) * dawn_open * alive * k_dawn)
            # Hot beak-core beam near the crowing corner
            core = front_half * np.clip((cos_a - (half_cos + 0.14)) * 16.0, 0.0, 1.0) * np.clip(1.0 - dist / 1.65, 0.0, 1.0)
            _add(rgb, c["beak"], core * (0.80 + 0.40 * k_hit) * dawn_open * alive * k_dawn)
            # Vermilion yard glows along the front floor under the dawn wedge (clear dark on back)
            _add(rgb, c["vermilion"], np.full(len(st["front_floor"]), (0.88 + 0.32 * bass) * dawn_open * alive, np.float32), st["front_floor"])
            # Snare flicks hot dust sparks up the far front post
            if s_hit > 0.10:
                far_post = st["post_r"] if side == 0 else st["post_l"]
                _add(rgb, c["dust"], np.full(len(far_post), s_hit * 0.78 * dawn_open * alive, np.float32), far_post)

        # --- Act 1: Sunlit Strut — golden dawn top, vermilion lower yard, rooster carves both ---
        elif act == 1:
            sky_w = (0.82 + 0.32 * k_hit) * dawn_open * alive * k_dawn
            _add(rgb, c["dawn"], np.full(len(st["front_top"]), sky_w, np.float32), st["front_top"])
            upper = np.clip((st["fy"] + 0.10) * 2.0, 0.0, 1.0)
            lower = 1.0 - upper
            sun_bars = (np.sin(st["fx"] * 5.0 + st["clock"] * 0.9) > -0.35).astype(np.float32)
            _add(rgb, c["dawn"], upper * sun_bars * (0.78 + 0.32 * k_hit) * dawn_open * alive * k_dawn, st["front"])
            _add(rgb, c["vermilion"], lower * (0.82 + 0.32 * bass) * dawn_open * alive, st["front"])
            # Snare cracks bright dust along front-half side top rails
            if s_hit > 0.10:
                _add(rgb, c["dust"], np.full(len(st["side_top"]), s_hit * 0.75 * dawn_open * alive, np.float32), st["side_top"])

        # --- Act 2: Mirrored Front-Post Spurs (8/16-beat rhythmic deep-house blocks) ---
        elif act == 2:
            step = ear.beats % 4
            left_hot = (step % 2 == 0) if phrase < 2 else True
            right_hot = (step % 2 == 1) if phrase < 2 else True
            if left_hot:
                _add(rgb, c["dawn"], np.full(len(st["post_l"]), (0.88 + 0.30 * k_hit) * dawn_open * alive * k_dawn, np.float32), st["post_l"])
            else:
                _add(rgb, c["vermilion"], np.full(len(st["post_l"]), 0.65 * dawn_open * alive, np.float32), st["post_l"])
            if right_hot:
                _add(rgb, c["dawn"], np.full(len(st["post_r"]), (0.88 + 0.30 * k_hit) * dawn_open * alive * k_dawn, np.float32), st["post_r"])
            else:
                _add(rgb, c["vermilion"], np.full(len(st["post_r"]), 0.65 * dawn_open * alive, np.float32), st["post_r"])
            f_x = st["x"][st["front_floor"]]
            spurs = (np.sin(f_x * 6.0 - st["clock"] * 2.0 * (1 if phrase % 2 == 0 else -1)) > -0.25)
            _add(rgb, c["vermilion"], spurs * (0.80 + 0.38 * bass) * dawn_open * alive, st["front_floor"])
            _add(rgb, c["dawn"], np.full(len(st["front_top"]), (0.30 + 0.85 * s_hit) * dawn_open * alive * k_dawn, np.float32), st["front_top"])

        # --- Act 3: 2nd/3rd Drop — Twin Crows & Crossed Dawn Wedges from BOTH Front Posts ---
        else:
            front_half = st["z"] > 0.15
            for s_idx, phase_off in ((0, 0.0), (1, np.pi)):
                dist, cos_a = st["wedge_data"][s_idx]
                pulse = 0.5 + 0.5 * np.sin(st["clock"] * 0.75 + phase_off)
                half_cos = 0.66 - 0.12 * pulse - 0.08 * k_hit
                wedge = front_half * np.clip((cos_a - half_cos) * 12.0, 0.0, 1.0) * np.clip((2.9 - dist) * 1.8, 0.0, 1.0)
                col = c["dawn"] if s_idx == 0 else c["dust"]
                _add(rgb, col, wedge * (0.78 + 0.35 * k_hit) * dawn_open * alive * k_dawn)
            _add(rgb, c["vermilion"], np.full(len(st["front_floor"]), (0.88 + 0.32 * bass) * dawn_open * alive, np.float32), st["front_floor"])
            if s_hit > 0.10:
                _add(rgb, c["beak"], np.full(len(st["front_top"]), s_hit * 0.90 * dawn_open * alive, np.float32), st["front_top"])

    # =========================================================================
    # 3. EL GALLO NEGRO: THE BLACK COCKEREL SILHOUETTE (carved as MISSING COLOUR!)
    #    You see him because he punches a crisp dark void out of the vermilion/dawn!
    # =========================================================================
    crowing_pose = (dawn_open > 0.35 and (act in (0, 3) or st["crow"] < 6.0))
    if crowing_pose:
        # Neck stretches straight UP the crowing front post in a stark solid black silhouette,
        # crowned by a notched crimson comb right at the top corner!
        rise = min(1.0, st["crow"] / 0.75) if st["crow"] < 6.0 else 1.0
        post_idx = st["post_l"] if side == 0 else st["post_r"]
        py = st["y"][post_idx]
        neck_top = -0.85 + 1.80 * rise
        neck_cut = py < neck_top
        rgb[post_idx[neck_cut]] *= 0.02
        # Crimson comb crown right at the top of his stretched neck
        comb = (py >= neck_top - 0.14) & (py <= neck_top + 0.16)
        _add(rgb, c["vermilion"], comb * 1.10 * alive, post_idx)
        if act == 3:
            other_idx = st["post_r"] if side == 0 else st["post_l"]
            o_cut = st["y"][other_idx] < 0.82
            rgb[other_idx[o_cut]] *= 0.04
            o_comb = st["y"][other_idx] >= 0.82
            _add(rgb, c["vermilion"], o_comb * 0.95 * alive, other_idx)
    else:
        # Strutting black cockerel carved directly out of the front face!
        # Coordinates relative to rooster center (gx, -0.62) on the front face
        rx = (st["fx"] - gx) * gdir  # +rx is forward (chest/beak), -rx is tail
        ry = st["fy"] - (-0.62 + 0.12 * st["bob"] - 0.14 * (1.0 if st["scratch_t"] > 0.1 else 0.0))

        # 1) Fat chest: bold oval low and slightly forward
        chest = ((rx - 0.12) / 0.34) ** 2 + ((ry + 0.10) / 0.32) ** 2 < 1.0
        # 2) Hooked comb & head: arched above front of chest
        head = ((rx - 0.28) / 0.22) ** 2 + ((ry - 0.26) / 0.22) ** 2 < 1.0
        # 3) Sickle tail: sweeping plume arching behind and up
        tail = ((rx + 0.34) / 0.32) ** 2 + ((ry - 0.08 - 0.35 * np.maximum(0.0, -rx)) / 0.24) ** 2 < 1.0
        bird = chest | head | tail

        # Carve pitch-black missing colour out of the vermilion / dawn front face!
        cut_idx = st["front"][bird]
        if cut_idx.size:
            rgb[cut_idx] *= 0.03

        # Razor-thin crimson/gold outline along the hooked comb crest so his silhouette pops even in dark gaps
        comb_rim = ((rx > 0.08) & (rx < 0.48) & (ry > 0.34) & (ry < 0.56))
        comb_teeth = np.sin(rx * 28.0) > 0.0
        _add(rgb, c["vermilion"], (comb_rim & comb_teeth) * (0.75 + 0.45 * st["bob"]) * alive * build_hold, st["front"])

    # =========================================================================
    # 4. FLOOR-SCRAPE SPARKS (two hot flint sparks kicking off the floor on every scrape)
    # =========================================================================
    if st["sparks"]:
        kept = []
        for sp in st["sparks"]:
            sp[4] += beats
            if sp[4] < 2.2:
                sp[0] += sp[2] * beats * 0.45
                sp[1] += (sp[3] - 1.35 * sp[4]) * beats * 0.45
                if sp[1] < -1.02:
                    sp[1] = -1.02
                kept.append(sp)
        st["sparks"] = kept
        for sp in kept:
            fade = max(0.0, 1.0 - sp[4] / 2.2)
            d2 = (st["sx"] - sp[0]) ** 2 + (st["sy"] - sp[1]) ** 2
            glow = np.clip(1.0 - d2 / 0.045, 0.0, 1.0) * fade * alive
            _add(rgb, c["spark"], glow * 1.35, st["spark_idx"])

    # Apply pre-drop Score fade (hero beak cry stays on top!)
    rgb *= (1.0 - 0.22 * h.shine * (0.35 if raging else 0.65)) * s.light

    # =========================================================================
    # 5. HERO: Hooked Beak Cry & Spur Glint (always sharp on the front face!)
    # =========================================================================
    hero_power = max(st["hero_hit"], 0.55 * h.level if h.on else 0.0)
    if hero_power > 0.04:
        bright = hero_power * s.hero_light * alive
        if crowing_pose:
            # Blazing white-yellow beak flare at the crowing top front corner + short dart along top rail
            bc = st["beak_corners"][side]
            _add(rgb, c["beak"], np.full(len(bc), bright * 1.20 * k_dawn, np.float32), bc)
            beak_x = -1.0 if side == 0 else 1.0
            dart = np.clip(1.0 - np.abs(st["x"][st["front_top"]] - (beak_x * (1.0 - 0.85 * h.pitch))) * 3.2, 0.0, 1.0)
            _add(rgb, c["dawn"], dart * bright * 1.05 * k_dawn, st["front_top"])
        else:
            # Crisp beak-and-comb glint moving with the strutting cockerel on the front face
            bx = gx + gdir * 0.34
            by = -0.34 + 0.52 * h.pitch
            d_b = np.sqrt((st["fx"] - bx) ** 2 + (st["fy"] - by) ** 2)
            glint = np.clip(1.0 - d_b / 0.36, 0.0, 1.0)
            _add(rgb, c["beak"], glint * bright * 1.15, st["front"])
            _add(rgb, c["dust"], np.clip(1.0 - d_b / 0.55, 0.0, 1.0) * bright * 0.55, st["front"])

    # Pad lights
    f.light("crow", c["dawn"], 0.25 + 0.75 * max(0.0, 1.0 - st["crow"] / 3.0))
    f.light("scratch", c["spark"], 0.25 + 0.75 * (1.0 if scratch_pad or st["scratch_t"] > 0.1 else 0.0))
