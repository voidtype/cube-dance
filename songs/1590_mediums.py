"""A steel ball falling through a tall glass of layered liquids. It drops fast through clear
spirit at the top, slows in cobalt blue water, crawls through viscous green soap, and nearly
stalls in the dark black treacle at the bottom. Each meniscus bows down ahead of the ball
before snapping back in a bright wake as it punches through. In the build the ball bogs down
in the dark treacle and the glass dims. At the drop the whole glass flips upside down: thick
globs of treacle and green soap pour down one side while blue water and spirit surge up the
other, fighting back into order while the steel ball comes hurtling back through every tilted
border."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Mediums",
    "artist": "The Upbeats",
    "bpm": 173.0,
    "seconds": 400,
}
SWATCHES = {
    "steel": "#eef6ff",
    "spirit": "#9cd8ff",
    "water": "#0c74ff",
    "soap": "#18e668",
    "treacle": "#9a3608",
    "wake": "#d6fff4",
}
KNOBS = {
    "viscosity": Knob(1.0, 0.3, 2.0),
    "layers": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "flip": Pad("fire", "water"),
    "drop_ball": Pad("fire", "steel"),
}


def add_rgb(rgb, mask, colour, idx=None):
    lit = np.flatnonzero(mask > 0.025)
    if lit.size:
        m = mask[lit]
        t = lit if idx is None else idx[lit]
        rgb[t, 0] += m * colour[0]
        rgb[t, 1] += m * colour[1]
        rgb[t, 2] += m * colour[2]


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    pn = (p / 1.3).astype(np.float32)
    posts = np.flatnonzero(at.post)
    front_idx = np.flatnonzero(pn[:, 2] > 0.35)
    fposts = np.flatnonzero(at.post & (pn[:, 2] > 0.65))
    fbot = np.flatnonzero(cube.rails & (pn[:, 2] > 0.72) & (pn[:, 1] < -0.72))
    ftop = np.flatnonzero(cube.rails & (pn[:, 2] > 0.72) & (pn[:, 1] > 0.72))
    fc_l = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & (pn[:, 0] < 0))
    fc_r = np.flatnonzero(at.corner & (pn[:, 2] > 0.5) & (pn[:, 0] > 0))
    return {
        "hero": Hero("lead", 400, 1020),
        "score": Score(),
        "at": at,
        "pn": pn,
        "posts": posts,
        "front_idx": front_idx,
        "fposts": fposts,
        "fbot": fbot,
        "ftop": ftop,
        "fc_l": fc_l,
        "fc_r": fc_r,
        "px": pn[:, 0],
        "py": pn[:, 1],
        "pz": pn[:, 2],
        "crowd": np.where(pn[:, 2] > 0.0, 1.0, 0.35).astype(np.float32),
        # Steel ball state: travels right down the front posts (x = +-1.0) so it's always bold!
        "ball_y": 0.92,
        "ball_x": -0.95,
        "ball_side": -1.0,
        "prev_layer": 0,
        "splash_y": 0.50,
        "splash_age": 9.0,
        # Glass turnover / pouring state
        "flip_age": 99.0,
        "flip_sign": 1.0,
        "pour": 0.0,
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_side": 1.0,
        "bass": 0.0,
        "note_ring": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    at = st["at"]
    px, py, pz = st["px"], st["py"], st["pz"]

    if f.discontinuity:
        st.update(
            ball_y=0.92, ball_x=-0.95, prev_layer=0, splash_age=9.0,
            flip_age=99.0, flip_sign=1.0, pour=0.0, clock=0.0,
            kick=9.0, snap=9.0, bass=0.0, note_ring=0.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy)
    visc_k = f.knob["viscosity"]
    lay_k = f.knob["layers"]

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]
    if h.note:
        st["note_ring"] = 1.0
    else:
        st["note_ring"] *= np.exp(-beats / 0.55)

    raging = s.storm > 0.5 or s.since < 16.0
    act = (s.scene + max(0, s.drops - 1)) % 4

    # Pre-drop build compression: ball stalls in dark treacle & glass dims in last 10 beats before drop
    pre_drop = 0.0
    if 0.0 < s.togo < 12.0 and s.since > 8.0:
        pre_drop = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))
    build_hold = 1.0 - 0.62 * pre_drop

    # --- GLASS FLIP ON DROP OR PAD ---
    if s.drop or (f.pad["flip"].pressed and st["flip_age"] > 2.0):
        st["flip_age"] = 0.0
        st["flip_sign"] *= -1.0
        st["ball_y"] = -st["ball_y"]
        st["ball_side"] *= -1.0
        st["ball_x"] = 0.96 * st["ball_side"]
        st["pour"] = 1.0
    st["flip_age"] += beats

    if f.pad["drop_ball"].pressed:
        st["ball_y"] = 0.98
        st["ball_side"] *= -1.0
        st["ball_x"] = 0.96 * st["ball_side"]

    want_pour = 1.0 if (st["flip_age"] < 16.0 or (raging and act in (0, 1, 3))) else 0.0
    st["pour"] += (want_pour - st["pour"]) * (1.0 - np.exp(-beats / 2.0))
    pour = st["pour"]

    # --- 1. BALL KINEMATICS THROUGH THE 4 DENSITY LAYERS ---
    # Borders: +0.50 (spirit/water), +0.02 (water/soap), -0.46 (soap/treacle)
    b0, b1, b2 = 0.50, 0.02, -0.46
    by = st["ball_y"]
    if by > b0:
        layer, speed = 0, 0.90  # clear spirit: fast!
    elif by > b1:
        layer, speed = 1, 0.42 / (0.6 + 0.4 * visc_k)  # blue water: slower
    elif by > b2:
        layer, speed = 2, 0.20 / (0.5 + 0.5 * visc_k)  # green soap: slower still
    else:
        layer, speed = 3, 0.075 / (0.4 + 0.6 * visc_k)  # black treacle: creeps slowly

    hurtling = 1.0 + 1.45 * raging + 0.85 * s.drive + (1.3 if st["flip_age"] < 6.0 else 0.0)
    if pre_drop > 0.3:
        hurtling *= (1.0 - 0.72 * pre_drop)
    kick_push = (0.55 if layer < 3 else 0.16) * ear.thump * s.drive
    st["ball_y"] -= beats * way * (speed * hurtling + kick_push * 0.25)

    target_x = 0.96 * st["ball_side"]
    if raging and act == 2:
        # Sloshing glass: ball swings across front rails & posts
        target_x = 0.96 * np.sin(st["clock"] * 0.46)
    st["ball_x"] += (target_x - st["ball_x"]) * (1.0 - np.exp(-beats / 1.4))

    if st["ball_y"] < -1.02:
        st["ball_y"] = 1.00
        st["ball_side"] *= -1.0
        st["prev_layer"] = 0
    elif st["ball_y"] > 1.05:
        st["ball_y"] = -0.95
        st["prev_layer"] = 3

    if layer != st["prev_layer"]:
        crossed = (b0, b1, b2)[min(2, max(0, min(layer, st["prev_layer"])))]
        st["splash_y"] = crossed
        st["splash_age"] = 0.0
        st["prev_layer"] = layer
    st["splash_age"] += beats

    # --- 2. GLASS ORIENTATION & BOLD MENISCUS BORDERS WITH VISIBLE DENTS ---
    if st["flip_age"] < 2.5:
        t_rot = float(np.clip(st["flip_age"] / 2.5, 0.0, 1.0))
        rot = np.pi * (t_rot * t_rot * (3.0 - 2.0 * t_rot))
    else:
        rot = 0.0

    slosh_amp = (0.07 + 0.12 * s.drive + 0.24 * raging * (1.5 if act == 2 else 0.7)) * (1.0 - 0.6 * pre_drop)
    tilt = slosh_amp * np.sin(st["clock"] * (0.76 if raging else 0.40)) + 0.10 * bass * st["snap_side"]

    ang = rot + tilt
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    u = py * ca + px * sa

    by, bx = st["ball_y"], st["ball_x"]
    # Strong localized dent right on the post the ball is falling down!
    h_prox = np.exp(-((px - np.float32(bx)) ** 2 * 1.1 + (pz - np.float32(1.0)) ** 2 * 0.9)).astype(np.float32)

    crowd = st["crowd"]
    if pour > 0.02 and rot < 0.08:
        shear = np.where(px * st["flip_sign"] > 0.0, 1.0, -1.0).astype(np.float32)
        if act == 1:
            shear = np.sign(np.sin(px * 2.8 + pz * 1.6 + st["clock"] * 0.55)).astype(np.float32)
        u_lay = u + shear * np.float32(0.30 * pour * (0.65 + 0.35 * np.cos(st["clock"] * 0.85)))
    else:
        u_lay = u

    # Draw the 3 bold meniscus borders + a rich liquid skirt just underneath each meniscus!
    borders = (
        (b0, c["spirit"], c["water"], 1.15),
        (b1, c["water"], c["soap"], 1.10),
        (b2, c["soap"], c["treacle"], 1.00),
    )
    rim_w = np.float32((0.075 + 0.028 * raging + 0.022 * ear.thump * s.drive) * lay_k * (1.0 - 0.35 * pre_drop))
    skirt_w = np.float32((0.125 + 0.045 * raging) * lay_k * (1.0 - 0.40 * pre_drop))
    front_only = (pz > 0.2).astype(np.float32)
    for b_pos, c_above, c_below, boost in borders:
        dist_above = by - b_pos
        if -0.10 < dist_above < 0.48:
            dent = float(np.clip(1.0 - abs(dist_above - 0.14) / 0.36, 0.0, 1.0)) * (0.30 + 0.12 * visc_k)
        else:
            dent = 0.0
        rebound = 0.0
        if st["splash_age"] < 1.4 and abs(st["splash_y"] - b_pos) < 0.1:
            rebound = float(np.sin(st["splash_age"] * 8.5) * np.exp(-st["splash_age"] / 0.55)) * 0.16
        b_y = np.float32(b_pos) - np.float32(dent - rebound) * h_prox
        off = u_lay - b_y
        # Bright crisp meniscus rim right at the border
        rim = np.clip(1.0 - np.abs(off) / rim_w, 0.0, 1.0)
        # Rich liquid band hanging just under the meniscus on the front face (clear dark glass elsewhere!)
        skirt = np.clip(1.0 + off / skirt_w, 0.0, 1.0) * (off < 0.0) * (off > -skirt_w) * front_only
        pw = (0.95 + 0.35 * raging + 0.28 * ear.thump * s.drive) * alive * build_hold * boost
        add_rgb(rgb, rim * crowd * pw, c_below * 0.65 + c_above * 0.35)
        add_rgb(rgb, skirt * pw * 0.62, c_below)

    # Subtle icy rim of the clear spirit at the very top front rail
    spirit_rim = (0.28 + 0.25 * s.drive + 0.25 * raging) * alive * build_hold * lay_k
    rgb[st["ftop"]] += c["spirit"] * (0.55 * spirit_rim)

    # --- 3. COUNTER-FLOW POURING GLOBS IN THE DROP (blue water UP vs green soap & treacle DOWN!) ---
    if pour > 0.06:
        p_idx = st["posts"]
        p_x = px[p_idx]
        p_y = py[p_idx]
        p_c = crowd[p_idx]
        heavy_side = (p_x * st["flip_sign"]) < 0.0
        light_side = ~heavy_side
        # Long bold blobs (low spatial frequency so they read clearly from 10m!)
        glob_dn = np.clip(np.sin((p_y * 1.9 + st["clock"] * 1.35) * np.pi) * 1.4 - 0.30, 0.0, 1.0)
        glob_up = np.clip(np.sin((p_y * 2.1 - st["clock"] * 1.75) * np.pi) * 1.4 - 0.30, 0.0, 1.0)
        ppw = pour * (0.85 + 0.35 * raging) * alive * build_hold * lay_k
        # Heavy side pours green soap & dark amber treacle DOWN
        add_rgb(rgb, heavy_side * glob_dn * p_c * ppw, c["soap"], p_idx)
        add_rgb(rgb, heavy_side * (1.0 - glob_dn) * (p_y < 0.25) * p_c * ppw * 0.72, c["treacle"], p_idx)
        # Light side surges vibrant cobalt blue water & icy spirit UP
        add_rgb(rgb, light_side * glob_up * p_c * ppw * 1.20, c["water"], p_idx)
        add_rgb(rgb, light_side * (glob_up > 0.72) * p_c * ppw * 0.55, c["spirit"], p_idx)
    else:
        # Calm / Verse: gentle layered water & soap sheen on the front posts so the 4 bands read clearly
        fi = st["fposts"]
        fy = py[fi]
        in_water = (fy < b0) & (fy > b1)
        in_soap = (fy < b1) & (fy > b2)
        rib_w = np.clip(np.sin(fy * 6.5 - st["clock"] * 1.1) * 1.3 - 0.20, 0.0, 1.0)
        rib_s = np.clip(np.sin(fy * 5.2 + st["clock"] * 0.45) * 1.3 - 0.20, 0.0, 1.0)
        vpw = (0.58 + 0.38 * s.drive) * alive * build_hold * lay_k
        add_rgb(rgb, in_water * rib_w * vpw * 1.15, c["water"], fi)
        add_rgb(rgb, in_soap * rib_s * vpw * 0.95, c["soap"], fi)

    # --- 4. BREAKTHROUGH SPLASH & KICK / SNARE / BASS ---
    if st["splash_age"] < 1.5:
        sf = float(np.exp(-st["splash_age"] / 0.50)) * alive * build_hold
        reach = 0.25 + 1.50 * st["splash_age"]
        d_sp = np.hypot(px - np.float32(bx), (py - np.float32(st["splash_y"])) * 2.0)
        ring = np.clip(1.0 - np.abs(d_sp - reach) / 0.18, 0.0, 1.0) * (pz > 0.25)
        add_rgb(rgb, ring * sf * 1.25, c["wake"])

    go = s.drive * alive * build_hold
    if go > 0.10:
        # KICK: hydraulic pressure pulse down/up the front face, tinted by the layer it crosses
        if st["kick"] < 0.92:
            kp = 1.0 - 2.1 * st["kick"] if st["flip_sign"] > 0 else -1.0 + 2.1 * st["kick"]
            fi = st["front_idx"]
            wave = np.clip(1.0 - np.abs(py[fi] - kp) / (0.16 + 0.06 * raging), 0.0, 1.0)
            kf = float(np.clip((0.92 - st["kick"]) / 0.65, 0.0, 1.0)) * go * (0.75 + 0.40 * raging)
            col_k = c["spirit"] if kp > b0 else (c["water"] if kp > b1 else (c["soap"] if kp > b2 else c["treacle"]))
            add_rgb(rgb, wave * kf, col_k, fi)

        # SNARE: sharp bubble-snap on alternating front corner pair
        if st["snap"] < 0.80:
            snf = float(np.exp(-st["snap"] / 0.36)) * go * (0.85 + 0.35 * raging)
            fc = st["fc_l"] if st["snap_side"] < 0 else st["fc_r"]
            rgb[fc] += c["wake"] * (0.72 * snf)
            rgb[fc] += c["water"] * (0.65 * snf)

        # BASS: heavy viscous treacle/soap churn on the floor (or ceiling when inverted!)
        if bass > 0.16:
            rail = st["fbot"] if st["flip_sign"] > 0 else st["ftop"]
            churn = np.clip(np.sin(px[rail] * 2.8 + st["clock"] * 1.7) * 1.3 + 0.25, 0.0, 1.0)
            bstr = bass * go * (0.75 + 0.45 * raging)
            rgb[rail] += (churn * bstr)[:, None] * c["treacle"]
            rgb[rail] += ((1.0 - churn) * 0.60 * bstr)[:, None] * c["soap"]

        # HATS: fine spirit fizz bubbles on front posts above soap
        if ear.air > 0.20 and pre_drop < 0.5:
            tick = int(st["clock"] * 4)
            fp = st["fposts"]
            fizz = (py[fp] > b1) & (((at.grain[fp] + 0.29 * tick) % 1.0) < (0.08 * ear.air * go))
            if np.any(fizz):
                rgb[fp[fizz]] = np.maximum(rgb[fp[fizz]], c["spirit"] * (0.95 * alive))

    # Pre-drop fade
    rgb *= (s.light * (1.0 - 0.25 * h.shine * (0.25 if raging else 0.55)))

    # --- 5. HERO LAST: THE GLEAMING STEEL BALL (plus twin bearing in 2nd+ drop) ---
    fi = st["front_idx"]
    fx, fy, fz = px[fi], py[fi], pz[fi]
    ball_r = np.float32(0.27 + 0.06 * raging + 0.08 * st["note_ring"])
    trail_len = np.float32((0.52, 0.32, 0.18, 0.08)[layer] * (1.0 + 0.45 * raging))

    balls = [(bx, by, 1.0)]
    if raging and s.drops >= 2 and act in (1, 3):
        balls.append((-bx, -by, 0.85))

    hl = s.hero_light * alive * (0.95 + 0.35 * st["note_ring"])
    for cx, cy, weight in balls:
        dx = fx - np.float32(cx)
        dy_b = fy - np.float32(cy)
        dz = fz - np.float32(1.0)
        d_ball = np.sqrt(dx * dx + dy_b * dy_b + dz * dz * np.float32(0.45))
        core = np.clip((ball_r - d_ball) * 14.0, 0.0, 1.0)
        behind = dy_b
        wake = np.clip(1.0 - np.hypot(dx, dz * np.float32(0.5)) / (ball_r * np.float32(0.85)), 0.0, 1.0)
        wake *= (behind > 0.0) * np.clip(1.0 - behind / (trail_len + np.float32(0.05)), 0.0, 1.0)
        if np.any(wake > 0.03):
            add_rgb(rgb, wake * 0.72 * weight * hl, c["wake"], fi)
        if np.any(core > 0.03):
            idx = fi[core > 0.03]
            cm = core[core > 0.03] * weight * hl
            rgb[idx] = np.maximum(rgb[idx] * (1.0 - 0.72 * cm[:, None]), cm[:, None] * c["steel"] * 1.25)
