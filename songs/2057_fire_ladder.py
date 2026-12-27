"""A fire engine's telescoping ladder standing on the front of the cube and climbing past the roof.
In the intro a bright red two-rail base locks onto the front bottom rail and lower posts; as the beat
drives in, a crisp silver section ratchets up out of it rung by rung on every kick, followed by a pale
blue top extension poking toward the ceiling while the synth lead lights individual rungs note for note.
In the last two bars before a drop the base pulls dark and tight around the rising pale blue tip.
At the drop the last section punches straight through the roof, throwing open a blazing starlight portal
along the top frame while bright stars pour down the ladder rails like firemen onto red floor splashes.
Later drops swing the aerial turntable across the sides and split twin angled beams through the cube;
in breakdowns the engine idles low in red while slow stars drift down the pale blue rails."""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "To The Stars - Original Mix", "artist": "Feed Me", "bpm": 128.0, "seconds": 408}
SWATCHES = {
    "engine": "#ff1808",
    "crimson": "#9e0400",
    "silver": "#c8d4e0",
    "sky": "#66c8ff",
    "star": "#f5faff",
}
KNOBS = {
    "reach": Knob(1.0, 0.3, 1.5),
    "stars": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "extend": Pad("fire", "sky"),
    "shower": Pad("hold", "star"),
}


def paint(rgb, tone, much, where=None):
    """Add weighted RGB only to active indices."""
    lit = np.flatnonzero(much > 0.005)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = much[lit].astype(np.float32)
        rgb[idx, 0] += tone[0] * w
        rgb[idx, 1] += tone[1] * w
        rgb[idx, 2] += tone[2] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    y01 = ((y + 1.0) * 0.5).astype(np.float32)  # 0 floor -> 1 roof

    front = z > 0.72
    back = z < -0.72
    post = at.post
    f_post = np.flatnonzero(post & front)
    b_post = np.flatnonzero(post & back)
    all_posts = np.flatnonzero(post)

    # Individual posts: FL (0), FR (1), BL (2), BR (3)
    posts = [
        np.flatnonzero(post & (x < 0) & (z > 0)),
        np.flatnonzero(post & (x > 0) & (z > 0)),
        np.flatnonzero(post & (x < 0) & (z < 0)),
        np.flatnonzero(post & (x > 0) & (z < 0)),
    ]
    post_y = [y01[idx] for idx in posts]
    # Outer vs inner strips on front posts so telescoping sections look stepped
    out_r = np.hypot(x, z).astype(np.float32)
    outer_post = []
    inner_post = []
    for idx in posts:
        med = float(np.median(out_r[idx])) if idx.size else 1.4
        outer_post.append(out_r[idx] >= med - 0.01)
        inner_post.append(out_r[idx] < med + 0.02)

    floor_front = np.flatnonzero((y < -0.82) & (z > 0.72))
    floor_side = np.flatnonzero((y < -0.82) & (z <= 0.72) & (z >= -0.72))
    floor_all = np.flatnonzero(y < -0.82)
    roof_front = np.flatnonzero((y > 0.82) & (z > 0.72))
    roof_all = np.flatnonzero(y > 0.82)
    front_corners_top = np.flatnonzero(at.corner & (y > 0.65) & (z > 0.65))
    all_corners_top = np.flatnonzero(at.corner & (y > 0.65))

    return {
        "hero": Hero("lead", 312, 785),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "y01": y01,
        "posts": posts,
        "post_y": post_y,
        "outer_post": outer_post,
        "inner_post": inner_post,
        "f_post": f_post,
        "b_post": b_post,
        "all_posts": all_posts,
        "floor_front": floor_front,
        "floor_side": floor_side,
        "floor_all": floor_all,
        "roof_front": roof_front,
        "roof_all": roof_all,
        "front_corners_top": front_corners_top,
        "all_corners_top": all_corners_top,
        "grain": at.grain,
        "rng": cube.rng,
        # dynamic state
        "clock": 0.0,
        "ext": 0.28,       # ladder extension 0..1.35 (>1.0 = punched through roof)
        "climb": 0.0,      # rung climb phase
        "kick": 9.0,       # beats since kick
        "snap": 9.0,       # beats since snare
        "bass": 0.0,       # smoothed bass rumble
        "punch": 9.0,      # beats since roof punch (drop or extend pad)
        "punch_cool": 9.0, # cooldown for extend pad to prevent strobing
        "note_age": 9.0,
        "note_y": 0.55,
        "note_side": 0,
        "rungs": [],       # [y01, age, side_mask] hero rung hits
        "stars": [],       # [post_idx, y01, speed, bright, kind] fireman stars sliding down
        "splashes": np.zeros(4, np.float32),  # landing impact at foot of each post
        "turntable": 0.0,
    }


def spawn_star(st, post_idx, y_start=1.02, speed=0.58, bright=1.0, kind=0):
    st["stars"] = st["stars"][-17:] + [[int(post_idx), float(y_start), float(speed), float(bright), int(kind)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else (-1 if f.reverse else 1)

    if f.discontinuity:
        st["stars"].clear()
        st["rungs"].clear()
        st["splashes"][:] = 0.0
        st.update(clock=0.0, ext=0.30, kick=9.0, snap=9.0, punch=9.0, note_age=9.0)

    alive = min(1.0, 3.2 * f.energy + 0.08)
    reach_k = f.knob["reach"]
    stars_k = f.knob["stars"]
    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["punch"] += beats
    st["punch_cool"] += beats
    st["note_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.12)))

    raging = s.storm > 0.52 and s.drops > 0
    act = (s.scene + max(0, s.drops - 1)) % 4
    even_drop = s.drops >= 2 and (s.drops % 2 == 0)

    # Pre-drop build tension: narrow/darken base in last 8 beats before a chorus so drop pops hard!
    pre_drop = (not raging) and (s.togo < 8.5) and (s.since > 8.0)
    if pre_drop:
        # 1.0 at 8 beats out -> 0.28 at 1 beat out
        hold_down = float(np.clip((s.togo - 0.8) / 7.2, 0.25, 1.0))
        tension = 1.0 - hold_down
    else:
        hold_down = 1.0
        tension = 0.0

    # --- Drop & Extend pad trigger ---------------------------------------------------------------
    pad_punch = f.pad["extend"].pressed and st["punch_cool"] > 1.2
    if s.drop or pad_punch:
        st["punch"] = 0.0
        if pad_punch:
            st["punch_cool"] = 0.0
        st["ext"] = 1.32
        # Launch an immediate cascade of firemen stars down the front posts (and back on real drop)
        for j in range(4):
            spawn_star(st, j % 2, 1.04 - 0.14 * j, 0.52 + 0.12 * (j % 3), 1.15, 0)
        if s.drop:
            for j in range(2):
                spawn_star(st, 2 + j, 1.00 - 0.18 * j, 0.48 + 0.10 * j, 0.95, 1)

    # --- Ladder telescoping height ---------------------------------------------------------------
    if raging:
        goal_ext = 1.28 * reach_k
    elif pre_drop:
        # Cranks rapidly right up to the ceiling rim as the build peaks
        goal_ext = (0.72 + 0.30 * tension) * reach_k
    elif s.drive > 0.35:
        # Intro / Up sections: rises steadily across 8-beat blocks
        stage = min(1.0, (s.opened + 8) / 48.0)
        goal_ext = (0.42 + 0.56 * stage) * reach_k
    else:
        # Breakdown / quiet intro: engine base + low pale-blue tip idling on front
        goal_ext = 0.52 * reach_k
    st["ext"] += (goal_ext - st["ext"]) * (1.0 - np.exp(-beats / (0.35 if goal_ext > st["ext"] else 2.2)))
    ext = float(np.clip(st["ext"], 0.25, 1.45))

    # Rung ratchet climbs on beats/kicks
    climb_speed = (0.45 if raging else (0.32 if s.drive > 0.35 else 0.10)) * (1.0 + 0.45 * st["bass"])
    st["climb"] += beats * way * climb_speed + (0.14 * way if ear.kick and s.drive > 0.3 else 0.0)

    # --- Hero notes (Feed Me synth lead): light individual rungs & launch a star ------------------
    if h.note:
        st["note_age"] = 0.0
        st["note_y"] = float(np.clip(0.18 + 0.72 * h.pitch, 0.14, 0.92))
        st["note_side"] = (st["note_side"] + 1) % 2
        st["rungs"] = st["rungs"][-5:] + [[st["note_y"], 0.0, st["note_side"]]]
        if raging or s.drive > 0.45 or f.pad["shower"].held:
            spawn_star(st, st["note_side"], st["note_y"], (0.62 + 0.25 * h.pitch) * stars_k, 1.05, 0)

    # Periodic star firemen sliding down during drops, builds, or shower pad
    shower_on = f.pad["shower"].held
    if ear.beat and (raging or shower_on):
        n_spawn = 2 if (raging and s.since < 16) or shower_on else 1
        for k in range(n_spawn):
            if raging and act == 1:
                # Turntable swing: focus left side then right side every 8 beats
                side = (s.ear.beats // 8) % 2
                p_idx = side if k == 0 else (2 + side)
            elif raging and act == 2:
                # 4-post cascade
                p_idx = (s.ear.beats + k * 2) % 4
            else:
                p_idx = (s.ear.beats + k) % 2
            spawn_star(st, p_idx, 1.03, (0.50 + 0.28 * (k % 2) + 0.18 * st["bass"]) * stars_k, 1.0, k % 2)
    if ear.snap and (raging or s.drive > 0.5):
        # Snare pawl locks and releases twin stars down both front posts
        spawn_star(st, 0, 1.02, 0.78 * stars_k, 1.1, 1)
        spawn_star(st, 1, 1.02, 0.78 * stars_k, 1.1, 1)
    elif (not raging) and (not pre_drop) and ear.beat and (s.ear.beats % 4 == 0) and (s.drive < 0.45):
        # Slow peaceful stars drifting down the front rails in breakdowns
        spawn_star(st, (s.ear.beats // 4) % 2, min(0.95, ext), 0.24 * stars_k, 0.85, 1)

    # --- 1. THE FIRE ENGINE CHASSIS & OUTRIGGERS (floor rails) -----------------------------------
    # Bright red engine sits squarely on front floor; expands to side outriggers with bass/storm
    chassis_power = (0.68 + 0.34 * st["bass"] + 0.28 * ear.thump * s.drive) * alive * hold_down
    if raging:
        chassis_power *= 1.18
    # Front bottom rail: bold fire-engine red bar with kick-driven strobe-free hydraulic pulse
    ff = st["floor_front"]
    fx_abs = np.abs(st["x"][ff])
    # Center radiator / bumper glow + outer red jacks
    bumper = np.clip((0.92 + 0.15 * st["bass"] - fx_abs * 0.25), 0.35, 1.0)
    paint(rgb, c["engine"], bumper * chassis_power * (0.85 if not pre_drop else 0.40), ff)

    # Side/back floor outriggers: expand outward on bass & during drops
    if raging or s.drive > 0.35:
        out_reach = (0.95 if raging else 0.42 + 0.35 * st["bass"]) * hold_down
        fs = st["floor_side"]
        # Extend backward from front corners (z = +1 -> -1)
        dist_back = (1.0 - st["z"][fs]) * 0.5
        rig = np.clip((out_reach - dist_back) * 6.0, 0.0, 1.0)
        paint(rgb, c["crimson"] * 0.65 + c["engine"] * 0.35, rig * chassis_power * (0.95 if raging else 0.55), fs)
        if raging:
            # Back bottom rail lit during storm for full-cube weight
            fb = np.flatnonzero((st["y"] < -0.82) & (st["z"] < -0.72))
            paint(rgb, c["crimson"], np.full(fb.size, 0.55 * chassis_power, np.float32), fb)

    # --- 2. TELESCOPING THREE-STAGE LADDER ON THE POSTS ------------------------------------------
    # Section 1 (Red):    0.00 .. h_red
    # Section 2 (Silver): h_red .. h_sil
    # Section 3 (Sky):    h_sil .. h_sky
    h_red = min(0.42, ext * 0.48)
    h_sil = min(0.76, max(h_red, ext * 0.80))
    h_sky = min(1.02, ext)

    # Hydraulic kick bolt shooting up the ladder rails
    kick_bolt_y = st["kick"] * 1.35  # travels full post height in ~0.75 beats
    kick_active = (st["kick"] < 1.1) and (s.drive > 0.25 or raging)

    for pidx in range(4):
        idx = st["posts"][pidx]
        py = st["post_y"][pidx]
        is_front = pidx < 2

        # Front posts are ALWAYS the main ladder; back posts join strongly in drops (or turntable swing)
        if is_front:
            post_w = 1.0
        elif raging:
            if act == 1:
                side = (s.ear.beats // 8) % 2
                post_w = 0.85 if (pidx - 2) == side else 0.32
            else:
                post_w = 0.72
        else:
            post_w = 0.0 if pre_drop else (0.18 * s.drive)

        if post_w < 0.02:
            continue

        # In pre-drop hold-down, narrow the red/silver lower sections so the sky tip stands stark
        red_w = post_w * (0.92 if not pre_drop else 0.25 * hold_down) * alive
        sil_w = post_w * (0.95 if not pre_drop else 0.50 * hold_down) * alive
        sky_w = post_w * (1.05 if raging else (0.95 if pre_drop else 0.80)) * alive

        # Section 1: Bright red base (outer + inner strips for thick ladder base)
        m_red = np.clip((h_red - py) * 18.0, 0.0, 1.0)
        # Crisp clicking rungs cut into the rails (7 rungs per post)
        rung_wave = np.sin(2.0 * np.pi * (py * 7.0 - st["climb"]))
        rung_bar = np.clip((rung_wave - 0.25) * 3.5, 0.0, 1.0)
        rail_base = np.where(st["outer_post"][pidx], 0.55, 0.20) + 0.55 * rung_bar
        paint(rgb, c["engine"], m_red * rail_base * red_w * (0.85 + 0.30 * st["bass"]), idx)

        # Section 2: Silver steel middle extension (crisp bright rungs clicking upward)
        if h_sil > h_red + 0.02:
            m_sil = np.clip((py - h_red + 0.03) * 18.0, 0.0, 1.0) * np.clip((h_sil - py) * 18.0, 0.0, 1.0)
            sil_rung = np.where(st["inner_post"][pidx], 0.38, 0.18) + 0.72 * rung_bar
            paint(rgb, c["silver"], m_sil * sil_rung * sil_w * (0.80 + 0.25 * ear.thump * s.drive), idx)

        # Section 3: Pale blue upper sky extension (poking through the roof)
        if h_sky > h_sil + 0.02:
            m_sky = np.clip((py - h_sil + 0.03) * 18.0, 0.0, 1.0) * np.clip((h_sky - py) * 18.0, 0.0, 1.0)
            sky_rung = 0.35 + 0.75 * np.clip((np.sin(2.0 * np.pi * (py * 9.0 - st["climb"] * 1.4)) - 0.15) * 3.5, 0.0, 1.0)
            paint(rgb, c["sky"], m_sky * sky_rung * sky_w, idx)

        # Hydraulic kick bolt shooting up the ladder rails
        if kick_active:
            bolt = np.clip(1.0 - np.abs(py - kick_bolt_y) / 0.14, 0.0, 1.0) * np.clip(1.1 - st["kick"], 0.0, 1.0)
            paint(rgb, c["silver"] * 0.55 + c["star"] * 0.45, bolt * post_w * alive * (1.1 if raging else 0.75) * hold_down, idx)

    # --- 3. SNARE RUNG PAWL & ROOF STAR-PORTAL (top rails & corners) -----------------------------
    # Snare snaps a bright silver/sky latch across the top front rail and corners
    if st["snap"] < 0.9 and (s.drive > 0.3 or raging):
        snap_fade = float(np.exp(-st["snap"] / 0.24)) * alive * (1.0 if raging else 0.65 * hold_down)
        rf = st["roof_front"]
        sweep = 1.0 - min(1.0, st["snap"] * 1.8)
        latch = np.clip(1.0 - np.abs(np.abs(st["x"][rf]) - sweep) / 0.28, 0.0, 1.0)
        paint(rgb, c["star"], latch * snap_fade * 1.15, rf)
        paint(rgb, c["sky"], np.full(st["front_corners_top"].size, snap_fade * 0.85, np.float32), st["front_corners_top"])

    # When the ladder pushes through the top (drop / punch / shower), the roof opens wide in pale blue & starlight!
    portal = 0.0
    if raging:
        portal = 0.85 + 0.25 * ear.thump
    elif st["punch"] < 3.5:
        portal = float(np.clip(1.0 - st["punch"] / 3.5, 0.0, 1.0)) * 1.1
    elif shower_on:
        portal = 0.75
    elif ext > 0.92:
        portal = float(np.clip((ext - 0.92) / 0.12, 0.0, 0.45))

    if portal > 0.02:
        # Roof burst expanding from front top center across all top rails
        ra = st["roof_all"]
        # Twinkling starlight crust along roof rails
        twinkle = 0.45 + 0.55 * np.square(np.sin(2.0 * np.pi * (st["grain"][ra] * 5.0 + st["clock"] * 0.65)))
        front_bias = np.where(st["z"][ra] > 0.5, 1.0, 0.78 if raging else 0.25)
        paint(rgb, c["sky"], front_bias * (0.45 + 0.55 * twinkle) * portal * alive, ra)
        # Bright star-core burst right after drop punch
        if st["punch"] < 2.2:
            ring_r = 0.25 + 1.35 * st["punch"]
            dist_top = np.hypot(st["x"][ra], st["z"][ra] - 1.0)
            wave = np.clip(1.0 - np.abs(dist_top - ring_r) / 0.35, 0.0, 1.0) * np.clip(1.0 - st["punch"] / 2.2, 0.0, 1.0)
            paint(rgb, c["star"], wave * 1.35 * alive, ra)

    # --- 4. DROP 2+ AERIAL EXTENSION SWEEP (distinct second-drop geometry) -----------------------
    # On even drops, twin tilted silver/sky ladder beams sweep through the front & side wireframe
    if raging and even_drop:
        ang = st["clock"] * 0.32
        nx, ny = float(np.cos(ang)), float(np.sin(ang))
        # Two perpendicular planes cutting the cube, brightest on front & sides
        d1 = np.abs(st["x"] * nx + st["y"] * ny)
        d2 = np.abs(-st["x"] * ny + st["y"] * nx)
        beam1 = np.clip((0.15 + 0.07 * st["bass"] - d1) * 18.0, 0.0, 1.0)
        beam2 = np.clip((0.12 - d2) * 18.0, 0.0, 1.0)
        z_w = np.where(st["z"] > 0.4, 1.0, 0.55)
        paint(rgb, c["sky"], beam1 * z_w * 0.75 * alive, None)
        paint(rgb, c["silver"], beam2 * z_w * 0.55 * alive, None)

    # --- 5. FLOOR LANDING SPLASHES FROM FALLING STARS --------------------------------------------
    st["splashes"] *= np.exp(-beats / 0.42)
    for pidx in range(4):
        sp = float(st["splashes"][pidx])
        if sp > 0.03:
            cx = -1.0 if (pidx % 2 == 0) else 1.0
            cz = 1.0 if (pidx < 2) else -1.0
            fa = st["floor_all"]
            d = np.hypot(st["x"][fa] - cx, st["z"][fa] - cz)
            ring = np.clip((0.45 * (1.2 - sp) + 0.18 - d) * 12.0, 0.0, 1.0) * np.clip(d * 6.0, 0.25, 1.0)
            paint(rgb, c["star"] * 0.65 + c["engine"] * 0.35, ring * sp * alive, fa)

    # Apply Score pre-drop fade to background rig before drawing hero & falling stars
    rgb *= s.light

    # --- 6. STARS POURING DOWN THE LADDER LIKE FIREMEN -------------------------------------------
    kept_stars = []
    for one in st["stars"]:
        p_idx, sy, spd, br, kind = one
        sy -= beats * spd * (1.0 + 0.35 * raging)
        if sy < -0.08:
            st["splashes"][p_idx] = min(1.2, st["splashes"][p_idx] + 0.85 * br)
            continue
        one[1] = sy
        kept_stars.append(one)
        idx = st["posts"][p_idx]
        py = st["post_y"][p_idx]
        # Head at sy, crisp upward comet tail behind it (above sy)
        above = py - sy
        head = np.clip(1.0 - np.abs(above) / 0.065, 0.0, 1.0)
        tail_len = (0.26 + 0.12 * raging) * np.clip(stars_k, 0.5, 1.5)
        tail = np.clip(1.0 - above / tail_len, 0.0, 1.0) * (above >= 0.0) * (above < tail_len) * 0.72
        # Fireman star slides brighter on front posts
        vis = br * alive * s.hero_light * (1.0 if p_idx < 2 else 0.78)
        tone = c["star"] if kind == 0 else (c["star"] * 0.6 + c["sky"] * 0.4)
        paint(rgb, tone, (head * 1.25 + tail * 0.70) * vis, idx)
        # Slight pale-blue shimmer along the trail
        paint(rgb, c["sky"], tail * 0.55 * vis, idx)
    st["stars"] = kept_stars

    # --- 7. HERO SYNTH RIFF: BRIGHT STAR-RUNG HITS ON FRONT LADDER -------------------------------
    kept_rungs = []
    for r in st["rungs"]:
        r[1] += beats
        if r[1] < 1.8:
            kept_rungs.append(r)
            ry, age, side = r
            fade = float(np.exp(-age / 0.38)) * alive * s.hero_light
            # Light matching rung cleats on BOTH front posts, hottest on active side
            for pidx in (0, 1):
                idx = st["posts"][pidx]
                py = st["post_y"][pidx]
                cleat = np.clip(1.0 - np.abs(py - ry) / (0.085 if pidx == side else 0.055), 0.0, 1.0)
                w = fade * (1.35 if pidx == side else 0.75)
                paint(rgb, c["star"], cleat * w, idx)
                paint(rgb, c["sky"], cleat * w * 0.45, idx)
    st["rungs"] = kept_rungs

    # Live hero sustain: keeps the current pitch rung glowing while the synth holds
    if h.shine > 0.04:
        ry = st["note_y"]
        live = float(h.shine * (0.45 + 0.55 * h.level)) * alive * s.hero_light
        for pidx in (0, 1):
            idx = st["posts"][pidx]
            py = st["post_y"][pidx]
            cleat = np.clip(1.0 - np.abs(py - ry) / 0.075, 0.0, 1.0)
            paint(rgb, c["star"], cleat * live * 0.95, idx)
        # When pitch is very high, kiss the front top rail too
        if ry > 0.78:
            rf = st["roof_front"]
            mid = np.clip(1.0 - np.abs(st["x"][rf]) / 0.65, 0.0, 1.0)
            paint(rgb, c["star"], mid * live * 0.75, rf)

    # Pad feedback LEDs
    f.light("extend", c["sky"], 0.25 + 0.75 * float(np.clip(1.0 - st["punch"] / 2.5, 0.0, 1.0)))
    f.light("shower", c["star"], 0.30 + 0.70 * float(raging or shower_on))
