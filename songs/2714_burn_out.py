"""Lorry brakes on the long way down a mountain: four black brake drums turn in the bottom corners
while a steep white road centre-line pours down the front frame. Nothing glows at first. Then a
thread of dull cherry shows round one rim, spreads to orange, and every bass stab pumps the pedal
harder until the drums burn yellow and sick incandescent white while grey smoke crawls up the posts.

The drop is no brakes at all: the four bottom drums snap black, the white road line tears loose at
double speed, and the whole weight ploughs into the runaway escape lane, hurling heavy coarse gravel
slabs from the floor straight up to the roof on every kick and jackknifing across the upper truss on
every snare. Later scenes fishtail the gravel bow-wave side to side, bury the roof in stone, and
ignite the sheared hubs in the second drop."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Burn Out",
    "artist": "Alix Perez feat. Phace & Misanthrop, Alix Perez, Phace, Misanthrop",
    "bpm": 172.0,
    "seconds": 293,
}
SWATCHES = {
    "road": "#ebf2fa",
    "cherry": "#b00c08",
    "orange": "#ff4406",
    "sick": "#e8ff7a",
    "smoke": "#7b8796",
    "gravel": "#e89e4a",
}
KNOBS = {
    "pedal": Knob(1.0, 0.2, 1.8),
    "speed": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "gravel": Pad("fire", "gravel"),
    "brake": Pad("hold", "orange"),
}


def _paint(rgb, idx, tone, amount):
    on = np.flatnonzero(amount > 0.005)
    if on.size:
        sel = idx[on]
        a = amount[on]
        rgb[sel, 0] += tone[0] * a
        rgb[sel, 1] += tone[1] * a
        rgb[sel, 2] += tone[2] * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Four bottom corners (y < 0) are the four brake drums; front two first
    bot_corners = [i for i in range(8) if cube.corner_xyz[i, 1] < 0]
    bot_corners.sort(key=lambda i: (-cube.corner_xyz[i, 2], -cube.corner_xyz[i, 0]))
    drums = []
    for ci in bot_corners:
        cpos = (cube.corner_xyz[ci] / 1.3).astype(np.float32)
        d = np.linalg.norm(p - cpos, axis=1).astype(np.float32)
        near = np.flatnonzero(d < 0.72)
        off = p[near] - cpos
        ang = np.arctan2(off[:, 1], off[:, 0] + off[:, 2]).astype(np.float32)
        drums.append((near, d[near], ang, float(cpos[2] > 0)))

    # Road line: steep centre dashes down the front posts + front top/bottom center
    road_idx = np.flatnonzero((z > 0.65) & (at.post | (np.abs(x) < 0.42)))
    # Posts for crawling brake smoke & upward gravel throw
    fpost_idx = np.flatnonzero(at.post & (z > 0.55))
    all_post_idx = np.flatnonzero(at.post)
    # Front & side frame for escape-lane gravel slabs (front strongest)
    front_idx = np.flatnonzero(z > 0.65)
    side_idx = np.flatnonzero((z <= 0.65) & (z > -0.65))
    frame_idx = np.flatnonzero(z > -0.65)
    roof_idx = np.flatnonzero((y > 0.76) & ~at.post)
    top_fcorn_idx = np.flatnonzero(at.corner & (z > 0.55) & (y > 0.5))
    # Bottom corner blackout mask (sheared drums go black in drop!)
    bot_mask = np.zeros(cube.n, bool)
    for near, d_near, _, _ in drums:
        bot_mask[near[d_near < 0.46]] = True
    bot_idx = np.flatnonzero(bot_mask)

    return {
        "hero": Hero("lead", 300, 640),
        "bass": Hero("bass", 45, 250),
        "score": Score(fade=True),
        "drums": drums,
        "bot_idx": bot_idx,
        "road_idx": road_idx,
        "road_y": y[road_idx],
        "road_post": at.post[road_idx].astype(np.float32),
        "fpost_idx": fpost_idx,
        "fpost_y": y[fpost_idx],
        "fpost_lane": at.lane[fpost_idx].astype(np.float32),
        "all_post_idx": all_post_idx,
        "all_post_y": y[all_post_idx],
        "all_post_z": z[all_post_idx],
        "all_post_lane": at.lane[all_post_idx].astype(np.float32),
        "front_idx": front_idx,
        "fx": x[front_idx],
        "fy": y[front_idx],
        "fgrain": at.grain[front_idx],
        "side_idx": side_idx,
        "sy": y[side_idx],
        "sz": z[side_idx],
        "sgrain": at.grain[side_idx],
        "frame_idx": frame_idx,
        "fr_x": x[frame_idx],
        "fr_y": y[frame_idx],
        "fr_front": (z[frame_idx] > 0.65).astype(np.float32),
        "fr_grain": at.grain[frame_idx],
        "roof_idx": roof_idx,
        "roof_x": x[roof_idx],
        "roof_front": (z[roof_idx] > 0.65).astype(np.float32),
        "roof_grain": at.grain[roof_idx],
        "top_fcorn_idx": top_fcorn_idx,
        # Dynamic state
        "clock": 0.0,
        "road_pos": 0.0,
        "drum_spin": 0.0,
        "smoke_scroll": 0.0,
        "heat": 0.0,
        "pedal_stab": 0.0,
        "runaway": 0.0,
        "drop_t": 99.0,
        "slabs": [],  # [height (-1..1.4), tilt, width, power]
        "gravel_cd": 0.0,
        "snare": 9.0,
        "jack_dir": 1.0,
        "bass_hit": 0.0,
        "note_i": 0,
    }


def _launch_slab(st, tilt=0.0, width=0.28, power=1.0):
    st["slabs"] = st["slabs"][-3:] + [[-1.15, float(tilt), float(width), float(power)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)

    if f.discontinuity:
        st["slabs"].clear()
        st.update(clock=0.0, road_pos=0.0, drum_spin=0.0, smoke_scroll=0.0,
                  heat=0.0, pedal_stab=0.0, runaway=0.0, drop_t=99.0, snare=9.0, bass_hit=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)
    st["clock"] += beats * way
    st["drop_t"] += beats
    st["snare"] += beats
    st["gravel_cd"] = max(0.0, st["gravel_cd"] - dt)

    pedal_k = float(f.knob["pedal"])
    speed_k = float(f.knob["speed"])
    brake_held = f.pad["brake"].held

    # Drop transitions into NO BRAKES / RUNAWAY ESCAPE LANE
    if s.drop:
        st["drop_t"] = 0.0
        st["runaway"] = 1.0
        st["heat"] = 0.0
        st["slabs"].clear()
        _launch_slab(st, tilt=0.0, width=0.42, power=1.25)

    run_goal = 1.0 if (s.storm > 0.50 and s.drops > 0) else 0.0
    if brake_held:
        run_goal = 0.0
    rate = 0.12 if run_goal > st["runaway"] else 1.1
    st["runaway"] += (run_goal - st["runaway"]) * (1.0 - np.exp(-beats / rate))
    runaway = float(st["runaway"])
    braking = 1.0 - runaway

    # Pre-drop brake fade: tighten in the final 6 beats so the runaway explosion jumps huge
    pre_hold = float(np.clip((s.togo - 0.6) / 5.5, 0.20, 1.0)) if (s.togo < 6.5 and runaway < 0.4) else 1.0

    # Road pours steadily downhill; TEARS LOOSE at double speed on the drop!
    road_v = (1.15 + 1.45 * runaway) * speed_k
    st["road_pos"] += beats * way * road_v
    st["drum_spin"] += beats * way * (2.8 + 1.8 * s.drive) * speed_k
    st["smoke_scroll"] += beats * way * (0.65 + 0.90 * st["heat"])

    # --- Pedal stabs & thermal buildup during descent/build ---
    if bass.note or h.note or (ear.kick and s.drive > 0.4):
        st["pedal_stab"] = 1.0
        st["bass_hit"] = 1.0
        st["note_i"] += 1
        if braking > 0.4:
            # Each bass stab sinks the pedal further and pumps heat into the brake drums
            st["heat"] = min(1.0, st["heat"] + 0.055 * pedal_k)
    st["pedal_stab"] *= np.exp(-beats / 0.42)
    st["bass_hit"] *= np.exp(-beats / 0.35)

    if braking > 0.3:
        # Heat climbs gradually through descent (cherry -> orange) and hits sick-white in the build
        target_h = 0.0
        if brake_held:
            target_h = 1.0
        elif s.togo < 36.0:
            target_h = float(np.clip(0.35 + 0.65 * (36.0 - s.togo) / 30.0, 0.25, 1.0)) * min(1.2, pedal_k)
        elif s.drive > 0.35:
            target_h = float(np.clip(0.14 + 0.36 * ear.rumble + 0.25 * ear.lift, 0.0, 0.62)) * min(1.2, pedal_k)
        elif alive > 0.35:
            target_h = float(np.clip(0.10 + 0.32 * ear.lift, 0.0, 0.48))
        if target_h > st["heat"]:
            st["heat"] += (target_h - st["heat"]) * (1.0 - np.exp(-beats / (0.8 if brake_held else 7.5)))
        else:
            st["heat"] *= np.exp(-beats / 16.0)

    # Launch escape-lane gravel slabs on kicks & pad fire during runaway
    act = (s.scene + (3 if s.drops >= 2 else 0)) % 4
    if runaway > 0.45:
        if ear.kick or (h.note and len(st["slabs"]) < 2):
            tilt = (0.48 * (1 if st["note_i"] % 2 else -1)) if act == 1 else (0.18 * (h.pitch - 0.5))
            _launch_slab(st, tilt=tilt, width=0.28 + 0.10 * ear.rumble, power=0.95 + 0.25 * ear.thump)
    if f.pad["gravel"].pressed and st["gravel_cd"] <= 0.0:
        st["gravel_cd"] = 0.40  # max < 3/s
        _launch_slab(st, tilt=0.0, width=0.36, power=1.15)

    if ear.snap:
        st["snare"] = 0.0
        st["jack_dir"] = -st["jack_dir"]

    # --- 1. STEEP WHITE MOUNTAIN ROAD LINE (always pouring down the front; 2x faster in drop!) ---
    ry = st["road_y"]
    # Crisp headlight-white centre dashes pouring straight down the front (softened edges to avoid >3/s flicker)
    dash_freq = np.float32(1.15 if runaway < 0.5 else 1.28)
    dash_phase = (ry * dash_freq + np.float32(st["road_pos"] * 0.72)) % 1.0
    dash = np.clip((np.float32(0.36 if runaway < 0.5 else 0.46) - dash_phase) * 14.0, 0.0, 1.0) * np.clip(dash_phase * 14.0, 0.0, 1.0)
    road_w = (0.55 + 0.45 * st["road_post"]) if runaway < 0.5 else (0.72 + 0.28 * st["road_post"])
    road_gain = (0.48 + 0.32 * ear.thump * s.drive) * pre_hold * braking + (0.75 + 0.30 * ear.thump) * runaway
    _paint(rgb, st["road_idx"], c["road"], dash * road_w * np.float32(road_gain * alive))

    # --- 2. DESCENT & OVERHEATING BRAKE DRUMS (braking > 0) ---
    if braking > 0.02:
        br = braking * alive * pre_hold
        heat = float(np.clip(st["heat"], 0.0, 1.0))

        # Four bottom corner brake drums: heat cascades from front-right -> front-left -> back pair
        # Nothing glows at heat < 0.06; dull cherry -> orange -> yellow-sick white!
        for k, (near, d_near, ang, is_front) in enumerate(st["drums"]):
            local_h = float(np.clip((heat - 0.08 * k) * 1.25 + 0.16 * st["pedal_stab"] * (1.0 if is_front else 0.5), 0.0, 1.0))
            if local_h < 0.05:
                continue
            # Spinning brake drum rim (ring at r = 0.20..0.60 with dark spinning cooling vents)
            rim = np.clip((np.float32(0.28 + 0.36 * local_h) - d_near) * 7.5, 0.0, 1.0) * np.clip((d_near - 0.14) * 12.0, 0.0, 1.0)
            vents = 0.58 + 0.42 * (np.sin(ang * 4.0 + np.float32(st["drum_spin"] * (1 if k % 2 == 0 else -1))) > -0.25).astype(np.float32)
            drum_m = rim * vents * np.float32((1.0 if is_front else 0.60) * br)
            # Colour stages: cherry (0..0.45) -> orange (0.28..0.85) -> sick incandescent white (0.62..1.0)
            cherry_w = float(np.clip(local_h * 2.5, 0.0, 1.0)) * (1.0 - 0.55 * float(np.clip((local_h - 0.55) / 0.45, 0.0, 1.0)))
            orange_w = float(np.clip((local_h - 0.24) / 0.45, 0.0, 1.0))
            sick_w = float(np.clip((local_h - 0.58) / 0.38, 0.0, 1.0))
            if cherry_w > 0.02:
                _paint(rgb, near, c["cherry"], drum_m * np.float32(cherry_w * 1.10))
            if orange_w > 0.02:
                _paint(rgb, near, c["orange"], drum_m * np.float32(orange_w * 1.05))
            if sick_w > 0.02:
                hot_rim = np.clip((0.36 - d_near) * 10.0, 0.0, 1.0) * drum_m
                _paint(rgb, near, c["sick"], hot_rim * np.float32(sick_w * (0.95 + 0.45 * st["pedal_stab"])))

        # Grey brake smoke crawling steadily UP the posts once drums get hot (heat > 0.32)
        if heat > 0.30:
            smk_h = float(np.clip((heat - 0.30) / 0.65, 0.0, 1.0))
            py = st["all_post_y"]
            climb_cap = np.float32(-0.95 + 2.05 * smk_h)
            under = np.clip((climb_cap - py) * 5.0, 0.0, 1.0) * np.clip((py + 0.72) * 4.0, 0.0, 1.0)
            plume = 0.35 + 0.65 * np.square(np.sin(py * 3.8 - np.float32(st["smoke_scroll"] * 2.4) + st["all_post_lane"] * 4.5))
            front_w = np.where(st["all_post_z"] > 0.5, 1.0, 0.45).astype(np.float32)
            _paint(rgb, st["all_post_idx"], c["smoke"], under * plume * front_w * np.float32(smk_h * 0.78 * br))

        # Bass pedal stab kicks a cherry-orange heat flare up the lower front posts
        if st["pedal_stab"] > 0.08 and s.drive > 0.35:
            low_f = np.clip((-0.15 - st["fpost_y"]) * 4.0, 0.0, 1.0)
            tone = c["orange"] if heat > 0.40 else c["cherry"]
            _paint(rgb, st["fpost_idx"], tone, low_f * np.float32(st["pedal_stab"] * 0.85 * br))

    # --- 3. THE DROP: NO BRAKES! ESCAPE-LANE GRAVEL SLABS HURLED TO THE ROOF ---
    if runaway > 0.02:
        drop_boost = float(np.clip(1.0 - st["drop_t"] / 10.0, 0.0, 1.0))
        rn = runaway * alive

        # Advance active floor-to-roof gravel slabs
        slab_v = (1.65 + 0.55 * ear.rumble) * speed_k
        for sl in st["slabs"]:
            sl[0] += beats * slab_v
        st["slabs"] = [sl for sl in st["slabs"] if sl[0] < 1.55]

        # Paint chunky coarse gravel slabs flying UP the front & side frame toward the roof
        fr_x, fr_y = st["fr_x"], st["fr_y"]
        fr_w = st["fr_front"] + np.float32(0.50 + 0.30 * drop_boost + (0.25 if act in (2, 3) else 0.0)) * (1.0 - st["fr_front"])
        # Coarse stone grain texture inside each slab (hard edges, gritty chunks)
        grit = (0.45 + 0.55 * (st["fr_grain"] > 0.32)).astype(np.float32)
        slab_acc = np.zeros(fr_y.size, np.float32)
        crest_acc = np.zeros(fr_y.size, np.float32)
        for h_pos, tilt, w_sl, pwr in st["slabs"]:
            target_y = np.float32(h_pos) + np.float32(tilt) * fr_x
            gap = target_y - fr_y  # > 0 behind the leading edge of the slab
            w_eff = np.float32(w_sl * pedal_k)
            body = np.clip((gap + 0.04) * 18.0, 0.0, 1.0) * np.clip((w_eff - gap) * 10.0, 0.0, 1.0)
            crest = np.clip(1.0 - np.abs(gap) * 14.0, 0.0, 1.0)
            fade = float(np.clip(1.55 - h_pos, 0.0, 1.0)) * pwr
            slab_acc = np.maximum(slab_acc, body * np.float32(fade))
            crest_acc = np.maximum(crest_acc, crest * np.float32(fade))

        _paint(rgb, st["frame_idx"], c["gravel"], slab_acc * grit * fr_w * np.float32((1.15 + 0.35 * drop_boost) * rn))
        _paint(rgb, st["frame_idx"], c["road"], crest_acc * fr_w * np.float32((0.55 + 0.30 * ear.thump) * rn))
        # Ashen dust cloud trailing just under the rising gravel slabs
        _paint(rgb, st["frame_idx"], c["smoke"], (slab_acc > 0.15).astype(np.float32) * (1.0 - grit * 0.6) * fr_w * np.float32(0.50 * rn))

        # Roof impact: gravel slabs slamming & scattering across the top truss rails
        roof_hit = float(max((np.clip(1.0 - abs(sl[0] - 0.95) * 3.0, 0.0, 1.0) for sl in st["slabs"]), default=0.0))
        roof_base = max(roof_hit, 0.58 if act == 2 else 0.0, 0.72 * drop_boost)
        if roof_base > 0.05:
            r_grit = (0.45 + 0.55 * (st["roof_grain"] > 0.35)).astype(np.float32)
            r_w = st["roof_front"] + np.float32(0.55 if act in (2, 3) else 0.25) * (1.0 - st["roof_front"])
            _paint(rgb, st["roof_idx"], c["gravel"], r_grit * r_w * np.float32(roof_base * 1.15 * rn))

        # Snare jackknife slam: violent lateral whip across the upper front frame & top front corners
        if st["snare"] < 0.65:
            s_fade = np.float32(np.exp(-st["snare"] / 0.28) * rn)
            whip_x = np.float32(st["jack_dir"] * (-1.0 + 2.2 * min(1.0, st["snare"] / 0.38)))
            whip = np.clip(1.0 - np.abs(st["fx"] - whip_x) * 3.8, 0.0, 1.0) * (st["fy"] > -0.15).astype(np.float32)
            _paint(rgb, st["front_idx"], c["gravel"], whip * s_fade * 0.95)
            _paint(rgb, st["top_fcorn_idx"], c["road"], np.full(st["top_fcorn_idx"].size, float(s_fade) * 0.85, np.float32))

        # Neuro bass / Axle-scrape sparks: raw steel scraping escape kerb (strong in Drop 2 / act 3!)
        drop2 = s.drops >= 2
        scrape = max(bass.level * 0.90, st["bass_hit"] * 0.95, 0.60 if drop2 else 0.0)
        if scrape > 0.18:
            spark_s = ((st["sgrain"] + 0.37 * int(st["clock"] * 4)) % 1.0 < (0.34 if drop2 else 0.22) * scrape).astype(np.float32)
            _paint(rgb, st["side_idx"], c["orange"], spark_s * np.float32(scrape * 1.10 * rn))
            if drop2 or act == 3:
                # Drop 2 / Total Burnout: fiery orange & sick incandescent axle sparks shooting up the posts
                jet = np.clip(1.0 - np.abs(st["all_post_y"] - np.float32(-0.85 + 1.85 * ((st["clock"] * 1.5) % 1.0))) * 3.8, 0.0, 1.0)
                _paint(rgb, st["all_post_idx"], c["orange"], jet * np.float32(scrape * 1.15 * rn))
                _paint(rgb, st["all_post_idx"], c["sick"], jet * np.float32(scrape * 0.85 * rn))

        # THE BRAKES ARE GONE: bottom brake drums stay BLACK on the drop (in Drop 2 they spark hot after beat 1.5!)
        if (not drop2) or st["drop_t"] < 1.5:
            rgb[st["bot_idx"]] *= np.float32(1.0 - 0.92 * runaway)

    # Pre-drop fade from Score
    rgb *= np.float32(s.light)

    # Hero lead / neuro stab accent: sharp headlight/incandescent slash on front posts
    if h.shine > 0.08 or st["bass_hit"] > 0.35:
        hy = np.float32(-0.65 + 1.35 * h.pitch)
        mark = np.clip(1.0 - np.abs(st["fpost_y"] - hy) * 7.5, 0.0, 1.0)
        hlvl = max(h.shine * h.level, 0.55 * st["bass_hit"] * runaway) * alive * s.hero_light * pre_hold
        tone = c["sick"] if (runaway > 0.5 or st["heat"] > 0.55) else c["orange"]
        _paint(rgb, st["fpost_idx"], tone, mark * np.float32(hlvl * 0.95))

    f.light("gravel", c["gravel"], 0.25 + 0.75 * runaway)
    f.light("brake", c["orange"], 0.25 + 0.75 * max(st["heat"], 1.0 if brake_held else 0.0))
