"""A rocket engine bolted to a test stand: a black nozzle bell hangs dark under the roof, strapped
to all four posts by steel clamps while cold white cryogenic wisps drift downward off its lip.

In the driving intro the turbopump spools up with blue pressure pulses on every kick. Through the
breakdown cold cryo wisps pour down the front posts, then in the build the four hydraulic clamps
ratchet tighter and glow amber-orange with strain before snapping dark in the final beats. On the
drop the engine lights: a hard electric blue-white exhaust column stabs straight down the front
posts into the floor flame trench, with bright orange Mach shock diamonds standing dead still inside
the roaring flow as the frame strains upward. The synth lead throttles the diamond stack note for
note; the second drop pushes into twin-column Max-Q overburn with four stacked diamonds and upward
strain ribs along the sides."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rocket - Original Mix", "artist": "W, Blasterjaxx", "bpm": 128.0, "seconds": 314}
SWATCHES = {
    "cryo": "#c6eeff",
    "steel": "#487498",
    "plume": "#0c7cff",
    "core": "#e4f7ff",
    "diamond": "#ff5400",
    "flare": "#ffc230",
}
KNOBS = {
    "throttle": Knob(1.0, 0.2, 1.6),
    "gimbal": Knob(1.0, 0.0, 2.0),
}
PADS = {
    "ignite": Pad("fire", "diamond"),
    "vent": Pad("hold", "cryo"),
}
DIAMONDS_3 = np.array([0.44, -0.02, -0.48], np.float32)
DIAMONDS_4 = np.array([0.52, 0.16, -0.20, -0.56], np.float32)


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
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)

    fpost_idx = np.flatnonzero(at.post & (z > 0.55))
    bpost_idx = np.flatnonzero(at.post & (z < -0.55))
    front_idx = np.flatnonzero(z > 0.65)
    # Flame trench: front bottom rail + lower side depth rails
    trench_idx = np.flatnonzero((y < -0.78) & ~at.post & (z > -0.65))
    # Top test-stand truss rails (center of top-front is the dark black bell silhouette)
    roof_idx = np.flatnonzero((y > 0.78) & ~at.post)
    # Side depth rails (for Max-Q upward strain ribs & build hydraulic struts)
    side_rail_idx = np.flatnonzero(~at.post & (np.abs(z) <= 0.65))
    # Upper and lower steel tie-down clamps on all four posts
    clamp_idx = np.flatnonzero(at.post & ((y > 0.35) | (y < -0.35)))
    top_fcorn_idx = np.flatnonzero(at.corner & (z > 0.55) & (y > 0.5))

    return {
        "hero": Hero("lead", 360, 1280),
        "score": Score(fade=True),
        "fpost_idx": fpost_idx,
        "fpost_x": x[fpost_idx],
        "fpost_y": y[fpost_idx],
        "fpost_lane": at.lane[fpost_idx].astype(np.float32),
        "bpost_idx": bpost_idx,
        "bpost_y": y[bpost_idx],
        "bpost_lane": at.lane[bpost_idx].astype(np.float32),
        "front_idx": front_idx,
        "front_y": y[front_idx],
        "trench_idx": trench_idx,
        "trench_x": x[trench_idx],
        "trench_z": z[trench_idx],
        "trench_front": (z[trench_idx] > 0.65).astype(np.float32),
        "roof_idx": roof_idx,
        "roof_x": x[roof_idx],
        "roof_z": z[roof_idx],
        "roof_front": (z[roof_idx] > 0.65).astype(np.float32),
        "side_idx": side_rail_idx,
        "side_y": y[side_rail_idx],
        "side_z": z[side_rail_idx],
        "clamp_idx": clamp_idx,
        "clamp_y": y[clamp_idx],
        "clamp_abs_y": np.abs(y[clamp_idx]),
        "clamp_front": (z[clamp_idx] > 0.55).astype(np.float32),
        "top_fcorn_idx": top_fcorn_idx,
        # Dynamic state
        "clock": 0.0,
        "flow": 0.0,
        "vent_scroll": 0.0,
        "burn": 0.0,
        "ignite_t": 99.0,
        "ignite_cd": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "creak": 0.0,
        "build_lvl": 0.0,
        "note_y": 0.0,
        "note_hit": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(clock=0.0, flow=0.0, vent_scroll=0.0, burn=0.0, ignite_t=99.0,
                  kick=9.0, snare=9.0, creak=0.0, build_lvl=0.0, note_hit=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)
    st["clock"] += beats * way
    st["kick"] += beats
    st["snare"] += beats
    st["ignite_t"] += beats
    st["ignite_cd"] = max(0.0, st["ignite_cd"] - dt)

    thr_k = float(f.knob["throttle"])
    gim_k = float(f.knob["gimbal"])
    vent_held = f.pad["vent"].held

    if ear.kick:
        st["kick"] = 0.0
    if ear.snap:
        st["snare"] = 0.0
        st["creak"] = 1.0
    st["creak"] *= np.exp(-beats / 0.55)

    if s.drop:
        st["ignite_t"] = 0.0
        st["burn"] = 1.0
    if f.pad["ignite"].pressed and st["ignite_cd"] <= 0.0:
        st["ignite_t"] = 0.0
        st["ignite_cd"] = 0.42  # max < 3/s

    if h.note:
        st["note_hit"] = 1.0
        st["note_y"] = -0.60 + 1.25 * h.pitch
    st["note_hit"] *= np.exp(-beats / 0.45)

    pad_fire = st["ignite_t"] < 2.2
    firing_goal = 1.0 if (s.storm > 0.52 and s.drops > 0) or pad_fire else 0.0
    rate = 0.10 if firing_goal > st["burn"] else 0.70
    st["burn"] += (firing_goal - st["burn"]) * (1.0 - np.exp(-beats / rate))
    burn = float(st["burn"])
    standby = 1.0 - burn

    # Build ramp: tracks tension approaching a drop (0 -> 1 over last 32 beats before drop)
    b_goal = 0.0
    if burn < 0.4:
        if s.togo < 32.0:
            b_goal = float(np.clip((32.0 - s.togo) / 28.0, 0.0, 1.0))
        b_goal = max(b_goal, float(np.clip(ear.lift * 1.1, 0.0, 1.0)))
    st["build_lvl"] += (b_goal - st["build_lvl"]) * (1.0 - np.exp(-beats / 0.8))
    build = float(st["build_lvl"])

    # Pull back tightly in the final 4 beats before ignition so the drop lands massive
    tight_pre = float(np.clip((s.togo - 0.5) / 4.0, 0.15, 1.0)) if (s.togo < 4.5 and burn < 0.5) else 1.0

    st["flow"] += beats * way * (4.4 + 2.4 * ear.rumble) * (0.2 + 0.8 * burn)
    st["vent_scroll"] += beats * way * (0.50 + 0.90 * ear.air + (1.2 if vent_held else 0.0))

    # --- 1. STANDBY / INTRO / BREAKDOWN / BUILD -----------------------------------------
    if standby > 0.02 or vent_held:
        sb = max(standby, 0.85 if vent_held else 0.0) * alive * tight_pre
        fy = st["fpost_y"]

        # Cold white cryogenic LOX wisps drifting down off the black nozzle bell lip
        below_bell = np.clip((0.72 - fy) * 8.0, 0.0, 1.0)
        wisp_phase = (fy * 1.55 + st["vent_scroll"] * (0.65 + 0.55 * st["fpost_lane"]) + st["fpost_lane"] * 3.1) % 1.0
        wisp = np.exp(-np.square((wisp_phase - 0.5) / 0.17)).astype(np.float32) * below_bell
        wisp_lvl = (0.48 + 0.35 * ear.thump * s.drive + (0.60 if vent_held else 0.0)) * sb * (1.0 - 0.45 * build)
        _paint(rgb, st["fpost_idx"], c["cryo"], wisp * np.float32(wisp_lvl))

        # Cryo mist pooling on front bottom rail (ripples gently in breakdown, pulses on intro kick)
        pool = np.clip(1.10 - np.abs(st["trench_x"]) * 0.85, 0.0, 1.0) * st["trench_front"]
        ripple = 0.45 + 0.55 * np.square(np.sin(4.2 * st["trench_x"] - 1.8 * st["vent_scroll"]))
        _paint(rgb, st["trench_idx"], c["cryo"], pool * ripple * np.float32((0.35 + 0.35 * ear.thump * s.drive) * sb))

        # Black nozzle bell silhouette: center of top-front rail (|x| < 0.50) stays dark,
        # framed by cold steel mounting brackets on the outer ends & side roof rails
        collar = (np.abs(st["roof_x"]) > 0.50).astype(np.float32) * st["roof_front"]
        _paint(rgb, st["roof_idx"], c["steel"], collar * np.float32((0.65 + 0.40 * ear.thump * s.drive) * sb))

        # Four hydraulic steel clamps on all four posts (upper & lower jaws)
        # During the build they ratchet inward toward the bell and heat up amber-orange!
        jaw_pos = np.float32(0.72 - 0.22 * build + (0.045 * np.sin(st["clock"] * 18.0) * gim_k if build > 0.15 else 0.0))
        clamp_band = np.clip(1.0 - np.abs(st["clamp_abs_y"] - jaw_pos) * 9.0, 0.0, 1.0)
        clamp_w = (1.0 * st["clamp_front"] + 0.45 * (1.0 - st["clamp_front"])) * np.float32(sb)
        _paint(rgb, st["clamp_idx"], c["steel"], clamp_band * clamp_w * np.float32(0.85 + 0.40 * ear.thump * s.drive))

        # Build creak & ignition pre-heat: amber-orange strain climbing the clamps & front top corners
        strain = max(st["creak"] * (0.45 + 0.65 * build), build * (0.55 + 0.45 * ear.thump))
        if strain > 0.08:
            _paint(rgb, st["clamp_idx"], c["diamond"], clamp_band * st["clamp_front"] * np.float32(strain * 1.15 * sb))
            _paint(rgb, st["clamp_idx"], c["flare"], clamp_band * st["clamp_front"] * np.float32(st["creak"] * 0.90 * sb))
            # Hydraulic strut tension pulsing along side rails during late build
            if build > 0.25:
                strut = np.clip(1.0 - np.abs(st["side_z"] - np.float32(0.65 - 1.3 * ((st["clock"] * 1.2) % 1.0))) * 4.5, 0.0, 1.0)
                _paint(rgb, st["side_idx"], c["diamond"], strut * np.float32(build * 0.72 * sb))

        # Driving standby (e.g., 0-28s intro & 157-187s mid-groove): turbopump blue spool pulses on kicks
        if s.drive > 0.42 and build < 0.55:
            if st["kick"] < 0.75:
                k_fade = np.float32(np.exp(-st["kick"] / 0.28) * sb * 0.95)
                k_y = np.float32(-0.85 + 1.60 * min(1.0, st["kick"] / 0.60))  # spools UP to the nozzle
                k_band = np.clip(1.0 - np.abs(fy - k_y) * 4.5, 0.0, 1.0)
                _paint(rgb, st["fpost_idx"], c["plume"], k_band * k_fade)
                # Bass trench thump on front bottom rail
                _paint(rgb, st["trench_idx"], c["plume"], st["trench_front"] * np.float32(ear.rumble * 0.65 * sb))
            if st["snare"] < 0.45:
                _paint(rgb, st["top_fcorn_idx"], c["cryo"], np.full(st["top_fcorn_idx"].size, float(np.exp(-st["snare"] / 0.16) * sb * 0.85), np.float32))

    # --- 2. FULL BURN (THE DROP): blue-white exhaust column + standing orange Mach diamonds ---
    if burn > 0.02:
        drop2 = s.drops >= 2
        act = (s.scene + (2 if drop2 else 0)) % 4
        ign_boost = float(np.clip(1.0 - st["ignite_t"] / 10.0, 0.0, 1.0))
        b_gain = burn * alive * thr_k

        # Thrust vector gimbal
        if act == 1:
            g_shift = float(np.sin(st["clock"] * np.pi / 4.0)) * 0.60 * gim_k
        else:
            g_shift = 0.14 * float(np.sin(st["clock"] * np.pi / 8.0)) * gim_k

        chop = (0.45 + 0.75 * float(np.exp(-st["kick"] / 0.35))) if act == 2 else 1.0

        # Front exhaust column: hard electric blue-white stabbing downward
        fy = st["fpost_y"]
        fx = st["fpost_x"]
        below_lip = np.clip((0.86 - fy) * 7.0, 0.0, 1.0)
        lr_bal = np.clip(0.85 + np.float32(g_shift) * fx, 0.32, 1.25)
        jet_streak = 0.56 + 0.44 * np.square(np.sin(fy * 5.4 + st["flow"] + st["fpost_lane"] * 2.5))
        plume_f = below_lip * lr_bal * jet_streak * np.float32((0.85 + 0.35 * ear.rumble + 0.30 * ign_boost) * chop * b_gain)
        _paint(rgb, st["fpost_idx"], c["plume"], plume_f)
        throat = np.clip(1.0 - np.abs(fy - 0.74) * 5.8, 0.0, 1.0) * lr_bal
        _paint(rgb, st["fpost_idx"], c["core"], throat * np.float32((0.65 + 0.45 * ear.thump + 0.35 * ign_boost) * b_gain))

        # Standing ORANGE MACH SHOCK DIAMONDS (3 on Drop 1, 4 tighter stacked on Drop 2 Max-Q!)
        diamonds = DIAMONDS_4 if drop2 else DIAMONDS_3
        comp = 1.0 - 0.13 * ear.thump - 0.09 * st["note_hit"]
        d_shift = 0.07 * (h.pitch - 0.5)
        d_mask = np.zeros(fy.size, np.float32)
        d_core = np.zeros(fy.size, np.float32)
        w_base = (0.105 if drop2 else 0.130)
        for k in range(len(diamonds)):
            if act == 2 and (ear.beats % 2 == 1) and (k % 2 == 1):
                continue
            dy = np.abs(fy - np.float32(diamonds[k] * comp + d_shift))
            w_d = np.float32((w_base + 0.040 * ear.thump + 0.030 * ign_boost) * thr_k)
            d_mask = np.maximum(d_mask, np.clip((w_d - dy) / (w_d * 0.52), 0.0, 1.0))
            d_core = np.maximum(d_core, np.clip((w_d * 0.46 - dy) / (w_d * 0.38), 0.0, 1.0))
        # Carve clean blue cutout so the orange Mach diamonds stay razor-crisp even during ignition
        rgb[st["fpost_idx"]] *= (1.0 - 0.88 * d_mask * np.float32(burn))[:, None]
        _paint(rgb, st["fpost_idx"], c["diamond"], d_mask * lr_bal * np.float32((1.20 + 0.45 * ear.thump + 0.30 * ign_boost) * b_gain))
        _paint(rgb, st["fpost_idx"], c["flare"], d_core * lr_bal * np.float32((0.88 + 0.50 * ear.thump) * b_gain))

        # Back twin column: Drop 2 Max-Q (always on in Drop 2) or late-act overburn (act == 3)
        back_w = (0.85 if drop2 else (0.72 if act == 3 else 0.0))
        if back_w > 0.05:
            by = st["bpost_y"]
            b_jet = 0.55 + 0.45 * np.square(np.sin(by * 5.2 + st["flow"] + st["bpost_lane"] * 2.5))
            _paint(rgb, st["bpost_idx"], c["plume"], b_jet * np.float32(0.72 * back_w * b_gain))
            bd = np.zeros(by.size, np.float32)
            for k in range(len(diamonds)):
                bd = np.maximum(bd, np.clip((0.10 - np.abs(by - np.float32(diamonds[k] * comp))) * 15.0, 0.0, 1.0))
            rgb[st["bpost_idx"]] *= (1.0 - 0.85 * bd * np.float32(back_w))[:, None]
            _paint(rgb, st["bpost_idx"], c["diamond"], bd * np.float32(1.05 * back_w * b_gain))

        # Flame Trench Blast on the floor: exhaust slams center and blows left & right on every kick
        tx = np.abs(st["trench_x"])
        trench_front = st["trench_front"]
        if st["kick"] < 0.88:
            blast_pos = np.float32(0.05 + 1.38 * st["kick"])
            blast_wave = np.clip(1.0 - np.abs(tx - blast_pos) * 3.6, 0.0, 1.0) * np.float32(np.exp(-st["kick"] / 0.42))
        else:
            blast_wave = np.zeros_like(tx)
        side_trench = 0.55 if (drop2 or ign_boost > 0.2 or act == 3) else 0.18
        trench_wash = (0.38 + 0.62 * np.clip(1.15 - tx * 0.75, 0.0, 1.0)) * (trench_front + np.float32(side_trench) * (1.0 - trench_front))
        _paint(rgb, st["trench_idx"], c["plume"], (trench_wash * np.float32(0.68 + 0.35 * ign_boost) + blast_wave * trench_front * 0.95) * np.float32(b_gain))
        _paint(rgb, st["trench_idx"], c["core"], (np.clip(1.0 - tx * 2.5, 0.0, 1.0) * trench_front * np.float32(0.80 + 0.45 * ear.thump) + blast_wave * trench_front * 0.60) * np.float32(b_gain))
        _paint(rgb, st["trench_idx"], c["diamond"], blast_wave * (tx > 0.35) * trench_front * np.float32(0.90 * b_gain))

        # Upward frame strain: roof brackets & side shock-ribs straining upward toward liftoff
        strain_pos = (st["clock"] * 1.45) % 1.0
        roof_out = np.abs(st["roof_x"])
        bell_cut = (roof_out > 0.44).astype(np.float32) if ign_boost < 0.72 else np.ones_like(roof_out)
        roof_w = (st["roof_front"] + np.float32(0.45 if drop2 else 0.15) * (1.0 - st["roof_front"])) * bell_cut
        strain_pulse = np.clip(1.0 - np.abs(roof_out - np.float32(0.42 + 0.62 * strain_pos)) * 4.5, 0.0, 1.0)
        _paint(rgb, st["roof_idx"], c["steel"], roof_w * np.float32((0.40 + 0.45 * ear.crack) * b_gain))
        _paint(rgb, st["roof_idx"], c["core"], strain_pulse * roof_w * np.float32((0.68 + 0.55 * ear.crack + 0.40 * ign_boost) * b_gain))

        # Drop 2 Max-Q: blazing orange-gold shock ribs racing back along the upper & lower side depth rails
        if drop2:
            rib_pos = np.float32(0.95 - 1.90 * ((st["clock"] * 1.2) % 1.0))
            rib = np.clip(1.0 - np.abs(st["side_z"] - rib_pos) * 4.2, 0.0, 1.0)
            _paint(rgb, st["side_idx"], c["flare"], rib * (st["side_y"] > 0.5) * np.float32(0.85 * b_gain))
            _paint(rgb, st["side_idx"], c["plume"], rib * (st["side_y"] < -0.5) * np.float32(0.75 * b_gain))

        # Snare / clap: upper front tie-down corners snap bright orange-gold under upward strain
        if st["snare"] < 0.48:
            s_fade = np.float32(np.exp(-st["snare"] / 0.15) * b_gain)
            _paint(rgb, st["top_fcorn_idx"], c["flare"], np.full(st["top_fcorn_idx"].size, float(s_fade) * 1.05, np.float32))

        # Initial ignition shock wave stabbing down from nozzle to floor in first 1.2 beats
        if st["ignite_t"] < 1.3:
            ign_y = np.float32(0.90 - 2.15 * min(1.0, st["ignite_t"] / 0.60))
            shock = np.clip(1.0 - np.abs(st["front_y"] - ign_y) * 4.5, 0.0, 1.0)
            i_fade = np.float32(np.exp(-st["ignite_t"] / 0.45) * alive)
            _paint(rgb, st["front_idx"], c["core"], shock * i_fade * 1.05)
            _paint(rgb, st["front_idx"], c["flare"], shock * i_fade * 0.75)

    # Pre-drop fade from Score
    rgb *= np.float32(s.light)

    # --- 3. HERO LEAD: note-for-note Mach shock ring snapping across the front face ---
    if st["note_hit"] > 0.05 or h.shine > 0.15:
        lvl = max(st["note_hit"], 0.65 * h.level * h.shine) * alive * s.hero_light * tight_pre
        ny = np.float32(st["note_y"])
        ring = np.clip(1.0 - np.abs(st["fpost_y"] - ny) * 6.5, 0.0, 1.0)
        tone = c["flare"] if burn > 0.4 else c["cryo"]
        _paint(rgb, st["fpost_idx"], tone, ring * np.float32(lvl * (1.15 if burn > 0.4 else 0.90)))
        if burn > 0.4 and st["note_hit"] > 0.35:
            _paint(rgb, st["fpost_idx"], c["core"], ring * np.float32(st["note_hit"] * 0.70 * alive * s.hero_light))

    f.light("ignite", c["diamond"], 0.25 + 0.75 * max(burn, float(np.clip(1.0 - st["ignite_t"] / 2.0, 0.0, 1.0))))
    f.light("vent", c["cryo"], 0.25 + 0.75 * (1.0 if vent_held else standby))
