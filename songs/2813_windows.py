"""Letting the heat out of a Victorian palm house. A wrought-iron winding wheel sits on the front-left
post and cranks a notch per snare, lifting a row of thin aqua glass panes hinged along the roof edge
above thick, beaded fern-green air. Sofia's voice holds the wheel taut at half open. Before a drop
the panes pause tight as condensation gathers. On the drop comes the last turn: every aqua pane on
the roof and front walls swings flat open at once, the fern-green steam pours upward out of the cube,
and small white butterflies lift off and flutter across the frame. Later drops widen the conservatory
louvers into slanting aqua daylight shafts and denser butterfly flocks."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {
    "title": "Windows featuring Netsky, Sofia Rubina",
    "artist": "Mutated Forms, Netsky, Sofia Rubina",
    "bpm": 174.0,
    "seconds": 332,
}
SWATCHES = {
    "glass": "#00e8e4",
    "fern": "#28c23e",
    "jade": "#006b42",
    "iron": "#dc8426",
    "moth": "#fff8ee",
}
KNOBS = {
    "louvers": Knob(1.0, 0.2, 1.6),
    "butterflies": Knob(1.0, 0.0, 2.0),
}
PADS = {
    "vent": Pad("fire", "glass"),
    "hold_wheel": Pad("hold", "iron"),
}
TAU = 2 * np.pi


def add(rgb, tone, much, where=None):
    """Add a colour only where brightness is meaningful."""
    lit = np.flatnonzero(much > 0.010)
    if lit.size:
        idx = lit if where is None else where[lit]
        m = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Front-left post holds the wrought-iron winding wheel (z > 0, x < 0)
    wheel_center = np.array([-0.96, -0.18, 0.96], np.float32)
    wheel_dist = np.linalg.norm(p - wheel_center, axis=1).astype(np.float32)
    wheel_idx = np.flatnonzero(wheel_dist < 0.56)
    wheel_ang = np.arctan2(y[wheel_idx] - wheel_center[1],
                           (x[wheel_idx] - wheel_center[0]) + (z[wheel_idx] - wheel_center[2])).astype(np.float32)

    roof = np.flatnonzero(y > 0.78)
    roof_thin = (y[roof] > 0.935).astype(np.float32)
    floor_front = np.flatnonzero((y < -0.82) & (z > 0.25))
    posts = np.flatnonzero(at.post)
    front_all = np.flatnonzero(z > 0.30)
    front_roof = np.flatnonzero((y > 0.80) & (z > 0.30))
    diag_front = np.flatnonzero(cube.diagonals & (z > 0.20))

    pane_u = ((x[roof] + 1.0) * 2.0) % 1.0
    pane_u_side = ((z[roof] + 1.0) * 2.0) % 1.0
    roof_u = np.where(np.abs(z[roof]) > np.abs(x[roof]), pane_u, pane_u_side).astype(np.float32)
    roof_pane_id = np.where(np.abs(z[roof]) > np.abs(x[roof]),
                            np.floor((x[roof] + 1.0) * 2.0),
                            np.floor((z[roof] + 1.0) * 2.0)).astype(int)
    roof_front = np.where(z[roof] > 0.25, 1.0, np.where(z[roof] > -0.25, 0.35, 0.0)).astype(np.float32)

    front_weight = np.where(z > 0.25, 1.0, np.where(z > -0.25, 0.35, 0.08)).astype(np.float32)

    moths = Walkers(cube, count=12)
    front_corners = np.flatnonzero(cube.corner_xyz[:, 2] > 0)
    moths.start[:9] = cube.rng.choice(front_corners, size=9)

    return {
        "hero": Hero("voice", 300, 1000),
        "score": Score(),
        "at": at,
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain,
        "front_weight": front_weight,
        "wheel_idx": wheel_idx,
        "wheel_dist": wheel_dist[wheel_idx],
        "wheel_ang": wheel_ang,
        "roof": roof,
        "roof_thin": roof_thin,
        "roof_u": roof_u,
        "roof_pane_id": roof_pane_id,
        "roof_front": roof_front,
        "front_roof": front_roof,
        "floor_front": floor_front,
        "posts": posts,
        "py": y[posts],
        "p_front": np.where(z[posts] > 0.25, 1.0, 0.20).astype(np.float32),
        "p_outer": (np.abs(x[posts]) + np.abs(z[posts]) > 1.82).astype(np.float32),
        "p_grain": at.grain[posts],
        "front_all": front_all,
        "fx": x[front_all],
        "fy": y[front_all],
        "diag_front": diag_front,
        "moths": moths,
        "clock": 0.0,
        "wheel_notches": 0.0,
        "wheel_turn": 0.0,
        "wheel_glint": 0.0,
        "open_amt": 0.18,
        "steam_y": 0.0,
        "vent_age": 99.0,
        "voice_hold": 0.0,
        "bass": 0.0,
        "pad_cd": 0.0,
        "raging_latched": False,
        "flutter": [],
    }


def render(f, rgb):
    st, c, k, pad = f.state, f.colour, f.knob, f.pad
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, rng = s.ear, f.dt, f.cube.rng
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["flutter"].clear()
        st.update(
            wheel_notches=0.0,
            wheel_turn=0.0,
            wheel_glint=0.0,
            open_amt=0.18,
            vent_age=99.0,
            voice_hold=0.0,
            bass=0.0,
            raging_latched=False,
        )

    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["vent_age"] += beats
    st["wheel_glint"] *= np.exp(-beats / 0.50)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    alive = 0.26 + 0.74 * min(1.0, 3.0 * f.energy)
    louver_k = float(k["louvers"])
    moth_k = float(k["butterflies"])

    chorus_phrase = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    if s.drop or (s.drops > 0 and chorus_phrase and s.togo > 12):
        st["raging_latched"] = True
    elif s.calm > 5.0 or (s.togo < 12 and not chorus_phrase) or (s.storm < 0.25 and s.drive < 0.35 and s.since > 24):
        st["raging_latched"] = False

    raging = st["raging_latched"] or (s.drops > 0 and (s.storm > 0.45 or s.since < 20))
    driving = (s.drive > 0.45) or raging
    big_drop = s.drops >= 2
    act = (s.scene + s.drops) % 4

    pre_dim = 1.0
    approaching = (not raging) and (s.togo < 12)
    if approaching:
        pre_dim = 0.32 + 0.68 * np.clip((s.togo - 1.2) / 10.8, 0.0, 1.0)

    v_want = max(h.level if h.on else 0.0, 0.85 if h.note else 0.0)
    st["voice_hold"] += (v_want - st["voice_hold"]) * (1.0 - np.exp(-beats / (0.25 if v_want > st["voice_hold"] else 1.2)))
    holding_half = pad["hold_wheel"].held or ((not raging) and st["voice_hold"] > 0.35)

    if ear.snap and not pad["hold_wheel"].held:
        st["wheel_notches"] += 1.0 * way
        st["wheel_glint"] = 1.0
        if raging:
            for _ in range(2 if big_drop else 1):
                st["flutter"].append([float(rng.uniform(-0.90, 0.90)), float(rng.uniform(-0.75, 0.20)), 0.0,
                                      float(rng.uniform(-0.18, 0.18)), float(rng.uniform(0.30, 0.52))])

    if s.drop:
        st["vent_age"] = 0.0
        st["wheel_notches"] += 3.0 * way
        st["wheel_glint"] = 1.0
        for _ in range(10 if big_drop else 7):
            st["flutter"].append([float(rng.uniform(-0.95, 0.95)), float(rng.uniform(-0.85, 0.30)), 0.0,
                                  float(rng.uniform(-0.22, 0.22)), float(rng.uniform(0.34, 0.60))])

    if pad["vent"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.50
        st["vent_age"] = 0.0
        st["wheel_notches"] += 2.0 * way
        st["wheel_glint"] = 1.0
        for _ in range(6):
            st["flutter"].append([float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.8, 0.15)), 0.0,
                                  float(rng.uniform(-0.2, 0.2)), float(rng.uniform(0.32, 0.54))])

    st["wheel_turn"] += (st["wheel_notches"] - st["wheel_turn"]) * (1.0 - np.exp(-beats / 0.25))

    if pad["hold_wheel"].held:
        goal_open = 0.45
    elif raging:
        goal_open = 1.0
    elif approaching:
        goal_open = 0.35
    elif holding_half:
        goal_open = 0.48
    elif driving:
        goal_open = 0.30 + 0.25 * ((st["wheel_notches"] % 8) / 8.0)
    else:
        goal_open = 0.20
    goal_open = float(np.clip(goal_open * louver_k, 0.10, 1.15))
    st["open_amt"] += (goal_open - st["open_amt"]) * (1.0 - np.exp(-beats / (0.20 if goal_open > st["open_amt"] else 1.5)))
    open_a = st["open_amt"]

    steam_speed = (1.75 if raging else (0.72 if driving else 0.22)) * (0.5 + 0.7 * open_a)
    st["steam_y"] += beats * steam_speed * way

    # =====================================================================
    # 1. BEADED FERN-GREEN GLASSHOUSE AIR (crisp droplets with dark space!)
    # =====================================================================
    py, p_front = st["py"], st["p_front"]
    bead_wave = np.sin(py * 16.0 - st["steam_y"] * 4.4 + st["p_grain"] * 6.0)
    beads = np.clip(bead_wave * 2.8 - 1.35, 0.0, 1.0)
    if raging:
        # Steam vents rapidly UPWARD on kick & bass, strongest on the outer front post edges
        vent_h = np.clip(-0.10 + 1.10 * (0.45 + 0.45 * st["bass"] + 0.30 * ear.thump), -0.4, 1.0)
        plume = np.clip((py + 0.95) * 0.65, 0.15, 1.0) * np.clip((vent_h + 1.10 - py) * 2.6, 0.0, 1.0)
        fern_amp = (0.62 + 0.45 * st["bass"] + 0.35 * ear.thump) * p_front * alive
        add(rgb, c["fern"], beads * plume * fern_amp, st["posts"])
        # Subtle pulsing fern moss strip on the front floor rail only
        f_wave = np.clip(np.sin(st["x"][st["floor_front"]] * 7.0 + st["clock"] * 2.0) * 2.0 - 0.5, 0.0, 1.0)
        add(rgb, c["jade"], f_wave * (0.42 + 0.35 * st["bass"]) * alive, st["floor_front"])
    else:
        still_top = 0.15 + 0.45 * open_a
        trapped = np.clip((still_top - py) * 4.2, 0.0, 1.0)
        fern_amp = ((0.52 + 0.24 * ear.thump) if driving else 0.38) * pre_dim * p_front * alive
        add(rgb, c["fern"], beads * trapped * fern_amp, st["posts"])

    # =====================================================================
    # 2. HINGED AQUA GLASS ROOF & WALL PANES (thin line -> flat open!)
    # =====================================================================
    ru, rpid, rfront = st["roof_u"], st["roof_pane_id"], st["roof_front"]
    if raging and act == 1:
        pane_open = np.clip(0.28 + 0.72 * (0.5 + 0.5 * np.sin(rpid * 1.4 - st["clock"] * 1.8)), 0.12, 1.0) * open_a
    else:
        pane_open = np.full_like(ru, open_a)

    # Pre-drop: ONLY the razor-thin top ceiling edge lights; drop swings the whole hinged pane flat open!
    hinge_depth = st["roof_thin"] if not raging else np.maximum(st["roof_thin"], np.clip((open_a - 0.55) * 2.2, 0.0, 1.0))
    pane_w = np.clip(0.14 + 0.24 * pane_open, 0.12, 0.38)
    pane_mask = np.clip((pane_w - np.abs(ru - 0.5)) * 24.0, 0.0, 1.0) * hinge_depth
    roof_amp = ((0.85 + 0.30 * ear.thump + 0.25 * st["wheel_glint"]) if raging
                else (0.55 + 0.32 * st["wheel_glint"]) if driving
                else 0.48) * pre_dim * alive
    add(rgb, c["glass"], pane_mask * rfront * roof_amp, st["roof"])

    # Wall louvers on the front posts: ONLY swing out during the drop!
    if raging:
        pane_y = ((py + 1.0) * 1.5) % 1.0
        wall_open = np.clip((open_a - 0.40) / 0.60, 0.0, 1.0)
        if act == 1:
            wall_open = wall_open * (0.50 + 0.50 * np.sin(py * 5.0 + st["clock"] * 2.4))
        w_half = 0.06 + 0.22 * wall_open
        wall_pane = np.clip((w_half - np.abs(pane_y - 0.5)) * 22.0, 0.0, 1.0) * (0.45 + 0.55 * st["p_outer"])
        wall_amp = (0.78 + 0.35 * ear.thump) * p_front * alive * (1.10 if big_drop else 0.88)
        add(rgb, c["glass"], wall_pane * wall_amp, st["posts"])

        if act == 2:
            shaft = np.clip(np.sin((st["fx"] * 2.2 - st["fy"] * 1.9) - st["clock"] * 1.6) * 2.8 - 1.75, 0.0, 1.0)
            add(rgb, c["glass"], shaft * (0.60 + 0.35 * ear.thump) * alive, st["front_all"])

        if act == 3:
            b_pane = np.clip((0.28 - np.abs(((st["x"][st["floor_front"]] + 1.0) * 2.0) % 1.0 - 0.5)) * 20.0, 0.0, 1.0)
            add(rgb, c["glass"], b_pane * (0.72 + 0.35 * ear.thump) * alive, st["floor_front"])

    # Drop swing-open sweep: aqua window-hinge wave flies upward + front corner lacing flashes
    vent = st["vent_age"]
    if vent < 3.0:
        wave_y = -0.95 + vent * 1.0
        band = np.clip((0.26 - np.abs(st["fy"] - wave_y)) * 8.0, 0.0, 1.0)
        v_env = np.exp(-vent / 1.25) * alive
        add(rgb, c["glass"], band * v_env * 1.30, st["front_all"])
        add(rgb, c["fern"], np.clip((wave_y - st["fy"]) * 3.5, 0.0, 1.0) * np.clip((0.45 - (wave_y - st["fy"])) * 3.5, 0.0, 1.0) * v_env * 0.95, st["front_all"])
        add(rgb, c["moth"], np.full(st["diag_front"].size, np.exp(-vent / 0.55) * 0.95 * alive, np.float32), st["diag_front"])

    # =====================================================================
    # 3. WROUGHT-IRON WINDING WHEEL ON THE FRONT-LEFT POST
    # =====================================================================
    wi = st["wheel_idx"]
    wd = st["wheel_dist"]
    wa = st["wheel_ang"]
    spokes = np.clip(np.cos(4.0 * (wa - st["wheel_turn"] * (TAU / 12.0))) * 2.8 - 1.3, 0.0, 1.0)
    rim = np.clip((0.07 - np.abs(wd - 0.38)) * 24.0, 0.0, 1.0)
    hub = np.clip((0.13 - wd) * 16.0, 0.0, 1.0)
    wheel_shape = np.maximum(np.maximum(rim, hub), spokes * (wd < 0.42))
    wheel_pow = (0.82 + 0.55 * st["wheel_glint"] + 0.40 * st["voice_hold"]) * alive * max(0.50, pre_dim)
    rgb[wi] *= (1.0 - 0.65 * wheel_shape)[:, None]
    add(rgb, c["iron"], wheel_shape * wheel_pow, wi)
    if st["wheel_glint"] > 0.08:
        add(rgb, c["moth"], hub * st["wheel_glint"] * 0.72 * alive, wi)

    rgb *= s.light

    # =====================================================================
    # 4. WHITE BUTTERFLIES (bold ivory wing-beats lifting out of the panes!)
    # =====================================================================
    if moth_k > 0.02:
        moth_speed = beats * (0.30 if raging else (0.14 if driving else 0.07)) * (0.6 + 0.4 * moth_k)
        st["moths"].move(moth_speed)
        n_moths = 12 if (raging and big_drop) else (8 if raging else (4 if driving else 2))
        dots = st["moths"].light(size=0.15 if raging else 0.11)[:, :n_moths]
        wings = 0.50 + 0.50 * np.sin(st["clock"] * (8.0 + np.arange(n_moths) * 0.9))
        m_field = (dots * wings[None, :]).max(axis=1)
        m_pow = (1.30 if raging else 0.80) * moth_k * alive * s.hero_light * (0.25 + 0.75 * st["front_weight"])
        add(rgb, c["moth"], m_field * m_pow)

        keep_fl = []
        fx, fy = st["fx"], st["fy"]
        fi = st["front_all"]
        for one in st["flutter"]:
            one[2] += beats
            age = one[2]
            if age < 4.5:
                one[0] += beats * (one[3] + 0.22 * np.sin(age * 4.5 + one[1] * 3.0))
                one[1] += beats * one[4]
                if -1.15 < one[0] < 1.15 and -1.15 < one[1] < 1.15:
                    keep_fl.append(one)
                    d = np.hypot(fx - one[0], fy - one[1])
                    wing_beat = 0.50 + 0.50 * np.sin(age * 11.5)
                    dot = np.clip((0.17 - d) * 14.0, 0.0, 1.0) * wing_beat
                    fade = np.clip((4.5 - age) / 1.2, 0.0, 1.0) * moth_k * alive * s.hero_light
                    rgb[fi] *= (1.0 - 0.55 * dot * fade)[:, None]
                    add(rgb, c["moth"], dot * fade * 1.35, fi)
        st["flutter"] = keep_fl[-14:]

    # =====================================================================
    # 5. HERO OVERLAY: Sofia's voice lights the upper front lintel & wheel
    # =====================================================================
    if st["voice_hold"] > 0.06:
        hx = -0.82 + 1.64 * h.pitch
        fr = st["front_roof"]
        dx_v = np.abs(st["x"][fr] - hx)
        glow_bar = np.clip((0.36 - dx_v) * 5.0, 0.0, 1.0) * st["voice_hold"] * s.hero_light * alive
        add(rgb, c["moth"], glow_bar * 0.82, fr)
        add(rgb, c["glass"], glow_bar * 0.52, fr)

    f.light("vent", c["glass"], 0.3 + 0.7 * float(raging))
    f.light("hold_wheel", c["iron"], 0.25 + 0.75 * float(holding_half))
