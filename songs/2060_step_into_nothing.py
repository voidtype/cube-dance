"""A step into nothing: the top ring is missing its front edge, and a small gold dot waits at the
precipice, edging well out over the dark front gap and creeping back while the three solid rails and
deep-blue cliff edges frame the chasm below. Every vocal/lead note makes the gold walker hesitate
or flare out over the void.

At the drop the walker sprints straight across the void: discrete crisp planks of white-hot light
snap into existence right under each footfall with real dark space between them, then fade out
behind it, casting brief golden piers down the front posts while kicks sweep the chasm floor and
claps snap golden bridge wires taut. Later scenes race twin runners across opposite spans, build a
stepping-stone staircase up the front arch, and in the second drop two runners sprint from both
precipices to lock a blazing keystone in the centre of the gap.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Faith (Radio Edit)", "artist": "Franky Rizardo", "bpm": 130.0, "seconds": 201}
SWATCHES = {
    "gold": "#ffb818",
    "plank": "#fff9e8",
    "bronze": "#b84e08",
    "abyss": "#0a36d8",
}
KNOBS = {
    "plank": Knob(1.0, 0.3, 1.8),
    "pace": Knob(1.0, 0.5, 2.0),
}
PADS = {
    "leap": Pad("fire", "plank"),
    "abyss": Pad("hold", "abyss"),
}


def paint(rgb, idx, tone, weight):
    """Add weighted RGB to indexed LEDs."""
    lit = np.flatnonzero(weight > 0.015)
    if lit.size:
        rgb[idx[lit]] += weight[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    # Outer rod of the truss for crisp architectural lines instead of washing all 4 inner rails
    ap = np.abs(cube.xyz)
    outer = (ap > 1.24).sum(axis=1) >= 2

    # Three solid top rails (sides + back): full rail strips so the broken top ring reads clearly in 3D
    top_solid = np.flatnonzero((y > 0.84) & (z <= 0.84))
    top_sides = np.flatnonzero((y > 0.84) & (np.abs(z) <= 0.84))

    # Front and back posts
    front_posts = np.flatnonzero(at.post & (z > 0.6))
    front_outer = np.flatnonzero(at.post & (z > 0.6) & outer)
    back_posts = np.flatnonzero(at.post & (z < -0.6))
    all_posts = np.flatnonzero(at.post)

    # Bottom rails
    bot_front = np.flatnonzero((y < -0.84) & (z > 0.84))
    bot_front_outer = np.flatnonzero((y < -0.84) & (z > 0.84))
    bot_all = np.flatnonzero(y < -0.84)

    # Precomputed routes (0..1 includes corner pieces at ~0..0.13 and ~0.87..1.0)
    gap_idx, gap_t = cube.route(3, 7)
    ring_legs = [cube.route(3, 7), cube.route(7, 6), cube.route(6, 2), cube.route(2, 3)]
    arch_legs = [cube.route(1, 3), cube.route(3, 7), cube.route(7, 5)]
    floor_idx, floor_t = cube.route(1, 5)
    back_idx, back_t = cube.route(2, 6)

    # Precipice corners (3 and 7), excluding the front gap edge so the void stays pitch-cut
    c3 = np.linalg.norm(cube.xyz - cube.corner_xyz[3], axis=1).astype(np.float32)
    c7 = np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1).astype(np.float32)
    b_l = np.flatnonzero((c3 < 0.56) & ~((y > 0.84) & (z > 0.84) & (x > -0.86)))
    b_r = np.flatnonzero((c7 < 0.56) & ~((y > 0.84) & (z > 0.84) & (x < 0.86)))

    return {
        "hero": Hero("voice", 250, 950),
        "score": Score(),
        "grain_p": at.grain[all_posts],
        "x": x,
        "y": y,
        "z": z,
        "top_solid": top_solid,
        "top_solid_wave": (x[top_solid] * 2.4 + z[top_solid] * 2.4).astype(np.float32),
        "top_sides": top_sides,
        "front_posts": front_posts,
        "front_outer": front_outer,
        "fp_y": y[front_posts],
        "fp_x": x[front_posts],
        "fo_y": y[front_outer],
        "fo_end": np.clip((np.abs(y[front_outer]) - 0.35) * 1.5, 0.0, 1.0).astype(np.float32),
        "back_posts": back_posts,
        "bp_y": y[back_posts],
        "all_posts": all_posts,
        "ap_y": y[all_posts],
        "ap_front": np.where(z[all_posts] > 0.5, 1.0, 0.50).astype(np.float32),
        "bot_front": bot_front,
        "bf_x": x[bot_front],
        "bot_front_outer": bot_front_outer,
        "bfo_mid": np.clip(0.65 - 0.55 * np.abs(x[bot_front_outer]), 0.0, 1.0).astype(np.float32),
        "bot_all": bot_all,
        "ba_absx": np.abs(x[bot_all]),
        "ba_front": np.where(z[bot_all] > 0.6, 1.0, 0.55).astype(np.float32),
        "gap": (gap_idx, gap_t),
        "ring": ring_legs,
        "arch": arch_legs,
        "floor": (floor_idx, floor_t),
        "back": (back_idx, back_t),
        "brink_l": (b_l, np.clip((0.52 - c3[b_l]) * 3.8, 0.0, 1.0).astype(np.float32)),
        "brink_r": (b_r, np.clip((0.52 - c7[b_r]) * 3.8, 0.0, 1.0).astype(np.float32)),
        # State
        "clock": 0.0,
        "run_pos": 0.0,
        "edge_out": 0.14,
        "edge_dir": 1,
        "planks": [],
        "last_step": -1,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "keystone": 0.0,
        "leap_boost": 0.0,
        "beat_n": 0,
    }


def _drop_plank(st, leg_id, center_t, kind="ring", half_w=0.095):
    st["planks"] = st["planks"][-12:] + [[leg_id, float(center_t), 0.0, kind, float(half_w)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["planks"].clear()
        st.update(clock=0.0, run_pos=0.0, edge_out=0.14, last_step=-1, kick=9.0, snap=9.0,
                  bass=0.0, flare=0.0, keystone=0.0, leap_boost=0.0, beat_n=0)

    alive = min(1.0, 3.2 * f.energy + 0.10)
    plank_life = float(f.knob["plank"])
    pace_k = float(f.knob["pace"])
    abyss_hold = f.pad["abyss"].held

    st["clock"] += beats * way
    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.50)
    st["keystone"] *= np.exp(-beats / 0.65)
    st["leap_boost"] *= np.exp(-beats / 2.2)

    raging = (s.storm > 0.5 and s.drops > 0 and not abyss_hold) or st["leap_boost"] > 0.15
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4 if raging else -1
    block8 = (st["beat_n"] // 8) % 2
    block16 = (st["beat_n"] // 16) % 2

    # Hold the build down tightly in the last 10 beats before a drop so the drop explodes wide
    building = (not raging) and (s.togo < 12) and (s.since > 6)
    hold_down = 1.0
    if building:
        hold_down = 0.25 + 0.75 * np.clip((s.togo - 1.5) / 10.5, 0.0, 1.0)
    if abyss_hold:
        hold_down *= 0.25

    if s.drop:
        st["run_pos"] = 0.18
        st["last_step"] = -1
        st["keystone"] = 1.0
        st["planks"].clear()
        # Crisp discrete stepping planks with real dark void between them
        _drop_plank(st, 0, 0.24, "ring", 0.095)
        _drop_plank(st, 0, 0.76, "ring", 0.095)
        if second:
            _drop_plank(st, 0, 0.50, "floor", 0.12)
            _drop_plank(st, 2, 0.50, "ring", 0.10)
    if f.pad["leap"].pressed:
        st["leap_boost"] = 1.0
        st["keystone"] = max(st["keystone"], 0.85)
        _drop_plank(st, 0, 0.25, "ring", 0.095)
        _drop_plank(st, 0, 0.75, "ring", 0.095)

    gold, plank_c, bronze, abyss = c["gold"], c["plank"], c["bronze"], c["abyss"]
    go = s.drive * alive * hold_down

    # --- 1. THE BROKEN RING & INDIGO CHASM ----------------------------------------------------
    # Three solid top rails (sides + back): crisp warm bronze ring missing its front edge
    solid_lvl = (0.28 + 0.30 * go + (0.28 if raging else 0.0)) * alive * hold_down
    rim_wave = 0.60 + 0.40 * np.sin(st["top_solid_wave"] - st["clock"] * 0.65)
    paint(rgb, st["top_solid"], bronze, rim_wave * solid_lvl)

    # Front chasm edges: crisp sapphire-indigo at top/bottom of front outer posts, dark in the middle
    cliff_lvl = (0.38 + 0.38 * (0.90 if raging else go)) * alive * hold_down
    paint(rgb, st["front_outer"], abyss, st["fo_end"] * cliff_lvl * (0.65 + 0.35 * st["bass"]))

    # Kick: crisp shockwave climbing the front posts (gold in drop, cool abyss-blue in verse)
    if st["kick"] < 0.95 and (s.drive > 0.20 or raging):
        k_front = -1.05 + 2.4 * st["kick"]
        gap_k = k_front - st["fp_y"]
        k_band = np.clip(gap_k * 11, 0, 1) * np.clip(1.0 - gap_k / 0.44, 0, 1)
        k_power = (1.05 if raging else 0.52) * max(s.drive, 0.70 if raging else 0.0) * alive * hold_down
        paint(rgb, st["front_posts"], gold if raging else abyss * 1.1, k_band * k_power)
        if raging:
            bgap = (-1.05 + 2.1 * st["kick"]) - st["bp_y"]
            bband = np.clip(bgap * 11, 0, 1) * np.clip(1.0 - bgap / 0.36, 0, 1)
            paint(rgb, st["back_posts"], abyss, bband * k_power * 0.85)

    # Precipice corners (3 and 7): bronze beacons framing the void
    brink_pulse = (0.40 + 0.35 * ear.thump * s.drive + 0.25 * st["flare"]) * alive * hold_down
    for b_idx, b_mask in (st["brink_l"], st["brink_r"]):
        paint(rgb, b_idx, bronze * 0.75 + gold * 0.25, b_mask * brink_pulse * 0.60)

    # Chasm floor: subtle deep sapphire glow below the gap in calm; crisp sweeping gold bars in drop
    if not raging:
        paint(rgb, st["bot_front_outer"], abyss, st["bfo_mid"] * (0.24 + 0.38 * st["bass"] * s.drive) * alive * hold_down)
    else:
        sweep_r = min(1.05, st["kick"] * 1.75)
        sweep = np.clip(1.0 - np.abs(st["ba_absx"] - sweep_r) * 4.2, 0, 1) * (st["kick"] < 0.78)
        paint(rgb, st["bot_all"], gold, sweep * st["ba_front"] * 1.05 * alive)
        # Bass anchors the bottom front corners in deep cobalt (never mixed with bronze -> no pink!)
        bass_floor = (st["ba_absx"] > 0.55 - 0.30 * st["bass"]) * st["ba_front"] * (0.35 + 0.55 * st["bass"]) * alive
        paint(rgb, st["bot_all"], abyss, bass_floor)

    # Snare / clap: crisp horizontal golden wire snapping across the posts
    if st["snap"] < 0.65 and (raging or (s.drive > 0.45 and not building)):
        snap_fade = np.exp(-st["snap"] / 0.24) * (1.05 if raging else 0.50) * alive * hold_down
        cable_y = 0.28 if block8 == 0 else -0.24
        band = np.clip((0.20 - np.abs(st["ap_y"] - cable_y)) * 16, 0, 1)
        paint(rgb, st["all_posts"], gold * 0.7 + plank_c * 0.3, band * st["ap_front"] * snap_fade)

    # Hi-hat wind: sparse crisp glints on posts
    if ear.air > 0.28 and (raging or s.drive > 0.40) and not building:
        wind = ((st["grain_p"] + 0.29 * int(st["clock"] * 4)) % 1.0) < (0.06 * ear.air * (1.3 if raging else 0.6))
        if wind.any():
            paint(rgb, st["all_posts"], plank_c * 0.8 + gold * 0.2, wind.astype(np.float32) * 0.65 * alive * hold_down)

    # --- 2. THE RUNNER & DISCRETE WHITE-LIGHT PLANKS ------------------------------------------
    max_age = 1.65 * plank_life
    for pl in st["planks"]:
        pl[2] += beats
    st["planks"] = [pl for pl in st["planks"] if pl[2] < max_age]

    if not raging:
        # Gold dot waits at corner 3 (t~0.13), edges clearly OUT over the open void (up to t~0.44!),
        # hesitates, and creeps back to the brink!
        cycle = (st["clock"] * 0.22 * pace_k) % 1.0
        far = 0.42 if building else (0.36 + 0.08 * s.drive)
        if cycle < 0.65:
            target = 0.13 + (far - 0.13) * (cycle / 0.65) ** 1.15
        else:
            target = 0.13 + (far - 0.13) * max(0.0, 1.0 - (cycle - 0.65) / 0.28) ** 1.5
        if h.note and st["edge_out"] < 0.20:
            st["edge_dir"] = -st["edge_dir"]
        st["edge_out"] += (target - st["edge_out"]) * (1 - np.exp(-beats / 0.22))
    else:
        # SPRINTING! Steps cleanly across the gap, slamming a crisp plank under each footfall
        speed = (0.50 if act in (0, 1) else 0.62) * pace_k * (1.15 if second else 1.0)
        st["run_pos"] = (st["run_pos"] + beats * speed * way) % 4.0

        # 3 distinct stepping stones per edge -> unmistakable dark gaps between each plank!
        step_idx = int(np.floor(st["run_pos"] * 3.0))
        if step_idx != st["last_step"]:
            st["last_step"] = step_idx
            leg = (step_idx // 3) % 4
            t_in_leg = 0.22 + 0.28 * (step_idx % 3)  # 0.22, 0.50, 0.78

            if act == 0:
                _drop_plank(st, leg, t_in_leg, "ring", 0.095)
                if leg != 0 and (step_idx % 2 == 0):
                    front_t = t_in_leg if block8 == 0 else 1.0 - t_in_leg
                    _drop_plank(st, 0, front_t, "ring", 0.090)
            elif act == 1:
                front_t = t_in_leg if block8 == 0 else 1.0 - t_in_leg
                _drop_plank(st, 0, front_t, "ring", 0.095)
                _drop_plank(st, 2, 1.0 - front_t, "ring", 0.095)
                if step_idx % 2 == 0:
                    _drop_plank(st, 0, front_t, "floor", 0.095)
            elif act == 2:
                arch_leg = (step_idx // 3) % 3
                _drop_plank(st, arch_leg, t_in_leg, "arch", 0.105)
                if arch_leg != 1:
                    _drop_plank(st, 0, 1.0 - t_in_leg, "ring", 0.090)
            else:
                half_t = 0.20 + 0.14 * (step_idx % 3)  # 0.20, 0.34, 0.48
                if block8 == 1:
                    half_t = 0.68 - half_t
                _drop_plank(st, 0, half_t, "ring", 0.088)
                _drop_plank(st, 0, 1.0 - half_t, "ring", 0.088)
                _drop_plank(st, 1 if block16 == 0 else 3, t_in_leg, "ring", 0.090)
                if abs(half_t - 0.48) < 0.05:
                    st["keystone"] = 0.90

        if h.note:
            note_t = 0.20 + 0.60 * h.pitch
            _drop_plank(st, 0, note_t, "ring", 0.095)
            if second:
                _drop_plank(st, 0, note_t, "floor", 0.090)

    # Render active planks (hard-edged white-hot blocks fading rapidly to gold then black!)
    for leg_id, center_t, age, kind, half_w in st["planks"]:
        if kind == "ring":
            idx, along = st["ring"][leg_id]
        elif kind == "arch":
            idx, along = st["arch"][leg_id]
        else:
            idx, along = st["floor"]
        life = np.clip(1.0 - age / max_age, 0.0, 1.0) ** 1.6
        hot = np.exp(-age / (0.32 * plank_life))
        shape = np.clip((half_w - np.abs(along - center_t)) * 36.0, 0.0, 1.0)
        tone = gold * (1.0 - hot) + plank_c * hot
        paint(rgb, idx, tone, shape * life * 1.25 * alive)

        # Brief golden pier falling slightly down the nearest front post when a front plank snaps in
        if kind == "ring" and leg_id == 0 and age < 0.60 * plank_life:
            px = -1.0 + 2.0 * center_t
            pier_w = np.clip(1.0 - np.abs(st["fp_x"] - px) * 1.05, 0.0, 1.0)
            pier_y = np.clip((st["fp_y"] - (0.38 - 0.42 * hot)) * 3.8, 0.0, 1.0)
            paint(rgb, st["front_posts"], gold * 0.75 + plank_c * 0.25, pier_w * pier_y * hot * 0.50 * alive)

    # Center keystone flash on drop / twin-runner lock
    if st["keystone"] > 0.03:
        g_idx, g_t = st["gap"]
        span = np.clip((0.16 * st["keystone"] + 0.05 - np.abs(g_t - 0.5)) * 28, 0, 1)
        paint(rgb, g_idx, plank_c, span * st["keystone"] * 1.35 * alive)

    rgb *= s.light

    # --- 3. THE GOLD WALKER (HERO, always on top!) --------------------------------------------
    g_idx, g_t = st["gap"]
    hero_gain = s.hero_light * alive
    if not raging:
        pos = st["edge_out"] if st["edge_dir"] > 0 else 1.0 - st["edge_out"]
        dot_d = np.abs(g_t - pos)
        core = np.clip((0.055 + 0.025 * st["flare"] - dot_d) * 50, 0, 1)
        halo = np.clip((0.12 + 0.03 * h.level - dot_d) * 18, 0, 1) * (0.50 + 0.45 * st["flare"])
        rgb[g_idx] *= 1.0 - 0.65 * np.clip(core + halo * 0.5, 0, 1)[:, None]
        paint(rgb, g_idx, gold, halo * hero_gain)
        paint(rgb, g_idx, plank_c * 0.65 + gold * 0.35, core * 1.40 * hero_gain)
    else:
        runners = []
        if act == 0:
            leg = int(st["run_pos"]) % 4
            runners.append((st["ring"][leg], st["run_pos"] % 1.0))
            if leg != 0:
                runners.append((st["gap"], (st["run_pos"] % 1.0) if block8 == 0 else 1.0 - (st["run_pos"] % 1.0)))
        elif act == 1:
            t_f = (st["run_pos"] % 1.0) if block8 == 0 else 1.0 - (st["run_pos"] % 1.0)
            runners.append((st["gap"], t_f))
            runners.append((st["back"], 1.0 - t_f))
        elif act == 2:
            arch_pos = (st["run_pos"] * 0.75) % 3.0
            runners.append((st["arch"][int(arch_pos)], arch_pos % 1.0))
        else:
            half_t = 0.14 + 0.36 * (st["run_pos"] % 1.0)
            if block8 == 1:
                half_t = 0.64 - half_t
            runners.append((st["gap"], half_t))
            runners.append((st["gap"], 1.0 - half_t))

        for (r_idx, r_t), pos in runners:
            d = np.abs(r_t - pos)
            core = np.clip((0.065 + 0.025 * st["flare"] - d) * 45, 0, 1)
            tail = np.clip((0.14 - d) * 14, 0, 1) * 0.50
            paint(rgb, r_idx, gold, tail * hero_gain)
            paint(rgb, r_idx, plank_c, core * 1.40 * hero_gain)

    f.light("leap", plank_c, 0.25 + 0.75 * (1.0 if raging else st["flare"]))
    f.light("abyss", abyss, 0.25 + 0.75 * (1.0 if abyss_hold else 0.3))
