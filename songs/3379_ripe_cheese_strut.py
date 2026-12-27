"""A cheese so ripe it has gone out for a walk.

A buttery blue-veined wedge squats in the front-left bottom corner under a crisp pale-cyan glass
dome. Out from under its rim squeezes a fat wobbling chartreuse-mustard ribbon of pong that struts
edge by edge with a two-step and a hip wiggle on the bassline; every corner it taps on the shoulder
flinches bright purple. On every clap somebody slams the glass dome tighter down over the wedge.

In the build the dome clamps down hard and trembles, holding the cube dark around the wedge and one
sneaking ribbon. At the drop the glass dome blasts straight up and off the roof, and four fat
mustard-green ribbons strut out dancing in step, hips first, across four eight-bar funky figures
while the corners faint purple one after another.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Da Fonk (feat. Joni)", "artist": "Mochakk", "bpm": 127.0, "seconds": 366}
SWATCHES = {
    "wedge": "#ffe028",
    "vein": "#1460ff",
    "pong": "#a4f000",
    "glass": "#aef2ff",
    "flinch": "#df18ff",
}
KNOBS = {
    "strut": Knob(1.0, 0.2, 1.6),
    "pong": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "pop": Pad("fire", "glass"),
    "clamp": Pad("hold", "vein"),
}
HALF = 1.3


def paint(rgb, idx, tone, amt):
    j = np.flatnonzero(amt > 0.008)
    if j.size:
        rgb[idx[j]] += tone * amt[j].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    cxyz = cube.corner_xyz.astype(np.float32)
    # Find front-left bottom corner index (-, -, +) robustly from geometry
    home = int(np.argmin(np.linalg.norm(cxyz - np.array([-HALF, -HALF, HALF], np.float32), axis=1)))
    home_pos = cxyz[home]
    # Precompute distances from each of the 8 corners for sharp corner flinches
    corner_dist = [np.linalg.norm(p - cxyz[i], axis=1).astype(np.float32) for i in range(8)]
    corner_near = [(np.flatnonzero(d < 0.62), d[d < 0.62]) for d in corner_dist]
    # Wedge region squatting in home corner (wider on floor than tall)
    w_off = p - home_pos
    w_dist = np.sqrt(np.square(w_off[:, 0] / 0.85) + np.square(w_off[:, 1] / 0.62) + np.square(w_off[:, 2] / 0.85))
    wedge_idx = np.flatnonzero(w_dist < 1.0)
    vein_pat = (np.sin(6.8 * (w_off[wedge_idx, 0] + 0.8 * w_off[wedge_idx, 1] - 0.7 * w_off[wedge_idx, 2])) > 0.35).astype(np.float32)
    # Front-biased corner cycles for the 4 strutting ribbons
    front_corners = [i for i in range(8) if cxyz[i, 2] > 0]
    back_corners = [i for i in range(8) if cxyz[i, 2] < 0]
    # Precompute all valid adjacent transitions (start -> list of next corners, preferring front)
    adj = {}
    for i in range(8):
        nbrs = [i ^ bit for bit in (4, 2, 1)]
        nbrs.sort(key=lambda j: (0 if cxyz[j, 2] > 0 else 1, j))
        adj[i] = nbrs

    posts = [
        np.flatnonzero(cube.posts & (np.sign(x) == sx) & (np.sign(z) == sz))
        for sx, sz in ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    ]
    return {
        "hero": Hero("voice", 360, 950),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "home": home,
        "home_pos": home_pos,
        "cxyz": cxyz,
        "adj": adj,
        "front_corners": front_corners,
        "back_corners": back_corners,
        "corner_near": corner_near,
        "wedge_idx": wedge_idx,
        "wedge_d": w_dist[wedge_idx].astype(np.float32),
        "vein_pat": vein_pat,
        "posts": posts,
        "front_top": np.flatnonzero(cube.rails & (z > 0.90) & (y > 0.90)),
        "front_bot": np.flatnonzero(cube.rails & (z > 0.90) & (y < -0.90)),
        "top_rails": np.flatnonzero(cube.rails & (y > 0.90)),
        "bot_rails": np.flatnonzero(cube.rails & (y < -0.90)),
        "clock": 0.0,
        "kick": 0.0,
        "snap": 0.0,
        "bass": 0.0,
        "dome_r": 0.96,
        "dome_lift": 0.0,
        "dome_glow": 0.0,
        "pop_age": 99.0,
        "flinch": np.zeros(8, np.float32),
        "faint_idx": 0,
        "hook": 0.0,
        "hook_c": home,
        # Four ribbons: [start_corner, end_corner, progress_0_1, prev_corner]
        "ribbons": [
            [home, adj[home][0], 0.10, home],
            [front_corners[1], adj[front_corners[1]][0], 0.35, front_corners[1]],
            [front_corners[2], adj[front_corners[2]][0], 0.60, front_corners[2]],
            [front_corners[3], adj[front_corners[3]][0], 0.85, front_corners[3]],
        ],
    }


def step_ribbon(st, rib, dist, rng, bias_front=True):
    """Advance a pong ribbon along cube edges; trigger a purple flinch whenever it taps a corner."""
    rib[2] += dist
    while rib[2] >= 1.0:
        rib[2] -= 1.0
        cur = rib[1]
        prev = rib[0]
        # Tap this corner on the shoulder -> flinch purple!
        st["flinch"][cur] = 1.0
        choices = [j for j in st["adj"][cur] if j != prev]
        if bias_front:
            front_c = [j for j in choices if st["cxyz"][j, 2] > 0]
            if front_c and rng.random() < 0.72:
                choices = front_c
        nxt = choices[int(rng.integers(len(choices)))]
        rib[3] = prev
        rib[0] = cur
        rib[1] = nxt


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, rng = s.ear, f.dt, f.cube.rng
    beats = dt / s.span
    if f.discontinuity:
        st["flinch"][:] = 0.0
        st.update(kick=0.0, snap=0.0, bass=0.0, dome_r=0.96, dome_lift=0.0, dome_glow=0.0, pop_age=99.0, hook=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = max(0.32, min(1.0, 3.0 * f.energy))
    strut_k = f.knob["strut"]
    pong_k = f.knob["pong"]
    clamped = f.pad["clamp"].held

    st["kick"] = 1.0 if (ear.kick or s.drop) else st["kick"] * np.exp(-beats / 0.45)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.50)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["flinch"] *= np.exp(-beats / 1.15)

    raging = (s.storm > 0.5 and s.drops > 0) and not clamped
    near_drop = (s.togo < 12.0) and not raging
    squeeze = float(np.clip(1.0 - s.togo / 12.0, 0.0, 1.0)) if near_drop else 0.0
    even_drop = s.drops > 0 and s.drops % 2 == 0
    act = (s.scene + (1 if even_drop else 0)) % 4

    # Drop or pop pad blasts the glass dome straight off the roof!
    if s.drop or (f.pad["pop"].pressed and st["pop_age"] > 1.2):
        st["pop_age"] = 0.0
        st["dome_lift"] = 0.0
        st["dome_glow"] = 1.0
        for ci in st["front_corners"]:
            st["flinch"][ci] = 1.0
    st["pop_age"] += beats

    # Dome physics: clamps harder on every clap; blows upward off the cube at the drop!
    if raging or st["pop_age"] < 3.5:
        st["dome_lift"] = min(4.6, st["dome_lift"] + beats * 1.95)
        st["dome_glow"] *= np.exp(-beats / 1.4)
    else:
        st["dome_lift"] += (0.0 - st["dome_lift"]) * (1.0 - np.exp(-beats / 1.5))
        if ear.snap or clamped:
            st["dome_r"] = 0.74 if clamped else 0.78
            st["dome_glow"] = 1.0
        else:
            target_r = 0.80 if near_drop else (0.94 + 0.08 * st["bass"])
            st["dome_r"] += (target_r - st["dome_r"]) * (1.0 - np.exp(-beats / 0.6))
            st["dome_glow"] *= np.exp(-beats / 0.7)

    # Corners faint purple in sequence during the drop!
    if raging and ear.beat:
        order = st["front_corners"] + st["back_corners"]
        st["faint_idx"] = (st["faint_idx"] + 1) % len(order)
        st["flinch"][order[st["faint_idx"]]] = max(st["flinch"][order[st["faint_idx"]]], 0.95)
        if even_drop:
            opp = (st["faint_idx"] + 4) % len(order)
            st["flinch"][order[opp]] = max(st["flinch"][order[opp]], 0.75)

    # Advance strutting pong ribbons: two steps and a wiggle on the bassline
    wiggle_step = 0.14 + 0.65 * abs(np.sin(np.pi * st["clock"] * 0.5)) ** 1.6 + 0.45 * st["bass"]
    pace = beats * strut_k * (0.42 if not raging else 0.72) * wiggle_step
    active_count = 4 if raging else (1 if (near_drop or s.drive < 0.45) else 2)
    for k in range(active_count):
        step_ribbon(st, st["ribbons"][k], pace * (1.0 if k == 0 else 0.92 + 0.06 * k), rng, bias_front=(k < 3))

    p, x, y, z = st["p"], st["x"], st["y"], st["z"]
    pre_scale = (1.0 - 0.52 * squeeze) * (0.72 if not raging else 1.0)

    # --- 1. Blue-veined cheese wedge squatting in the front-left bottom corner ---
    wi = st["wedge_idx"]
    w_shape = np.clip((1.0 - st["wedge_d"]) * 4.5, 0.0, 1.0)
    w_breath = (0.55 + 0.45 * st["bass"] + 0.25 * st["kick"]) * alive * (0.85 if not near_drop else 0.60)
    vein = st["vein_pat"]
    paint(rgb, wi, c["wedge"], w_shape * (1.0 - 0.75 * vein) * w_breath)
    paint(rgb, wi, c["vein"], w_shape * vein * w_breath * 1.15)

    # --- 2. The Glass Dome (clamps down on claps; flies straight off the roof on drops!) ---
    if st["dome_lift"] < 4.2:
        # Spherical shell centered over the cheese corner, rising straight up on the drop
        dc = st["home_pos"] + np.array([0.0, st["dome_lift"], 0.0], np.float32)
        d_shell = np.linalg.norm(p - dc, axis=1) - (st["dome_r"] + 0.28 * min(1.5, st["dome_lift"]))
        rim = skin(d_shell, 0.09 + 0.05 * st["dome_glow"])
        # Keep the dome open below floor level and crisp
        rim_idx = np.flatnonzero(rim > 0.02)
        if rim_idx.size:
            fade_off = float(np.clip(1.0 - st["dome_lift"] / 4.2, 0.0, 1.0))
            gl = (0.50 + 0.75 * st["dome_glow"] + 0.30 * st["snap"]) * fade_off * alive * (0.65 if near_drop else 1.0)
            rgb[rim_idx] += c["glass"] * (rim[rim_idx] * gl)[:, None]

    # --- 3. Strutting Wobbling Mustard-Green Pong Ribbons ---
    rib_len = (0.28 + 0.14 * st["bass"]) * pong_k * (1.15 if raging else 0.90)
    for k in range(active_count):
        start, end, along, _ = st["ribbons"][k]
        spot, prog = f.cube.route(start, end)
        gap = along - prog
        # Fat wobbling ribbon behind the head, with hip-sway ridges along its length
        in_body = np.clip((gap + 0.06) * 20.0, 0.0, 1.0) * np.clip((rib_len - gap) * 10.0, 0.0, 1.0)
        wiggle = 0.55 + 0.45 * np.sin(prog * 22.0 - st["clock"] * 6.5 * strut_k + k * 1.7)
        head = np.clip((0.08 - np.abs(gap)) * 22.0, 0.0, 1.0)
        gain = (0.95 if raging else 0.75) * alive * (pre_scale if not raging else 1.0) * (1.0 + 0.30 * st["kick"])
        paint(rgb, spot, c["pong"], (in_body * wiggle * 0.85 + head * 0.65) * gain)

    # --- 4. Drop Choreography: Four Ribbons Dancing Hips-First across 8-Bar Acts ---
    if raging:
        if act == 1:
            # Hip-sway dance along all four posts (alternating diagonals swaying hips on the beat!)
            sway = np.sin(np.pi * st["clock"] * 0.5)
            for k in range(4):
                idx = st["posts"][k]
                sign = 1.0 if (k % 2 == 0) else -1.0
                hip_y = 0.48 * sway * sign
                hip = np.clip((0.36 + 0.20 * st["bass"] - np.abs(y[idx] - hip_y)) * 10.0, 0.0, 1.0)
                wob = 0.55 + 0.45 * np.sin(y[idx] * 12.0 - st["clock"] * 5.0)
                paint(rgb, idx, c["pong"], hip * wob * (0.95 if k < 2 else 0.65) * alive * pong_k)
        elif act == 2:
            # Massive sub-bass blue-vein funk floor + marching mustard bands across front top rail
            fb = st["front_bot"]
            vein_f = (np.sin(4.6 * x[fb] - 3.0 * st["clock"]) > 0.05).astype(np.float32)
            paint(rgb, fb, c["vein"], vein_f * (0.65 + 0.50 * st["bass"]) * alive)
            ft = st["front_top"]
            march = np.clip(np.sin(4.2 * x[ft] + 2.6 * st["clock"]) * 2.5, 0.0, 1.0)
            paint(rgb, ft, c["pong"], march * (0.75 + 0.35 * st["kick"]) * alive * pong_k)
        elif act == 3:
            # Tilted swaying chartreuse pong ring cutting diagonally through the frame
            q = turned(p, st["clock"] * 0.28, 0.55 + 0.25 * np.sin(st["clock"] * 0.5), 0.30)
            sl = inside(slab(q, 0.13 + 0.06 * st["bass"]))
            si = np.flatnonzero(sl > 0.02)
            if si.size:
                wob = 0.60 + 0.40 * np.sin((x[si] + y[si]) * 8.0 - st["clock"] * 5.0)
                rgb[si] += c["pong"] * (sl[si] * wob * 0.80 * alive * pong_k)[:, None]
        else:
            # Act 0: Funky two-step bass bounces along front bottom & top rails + blue-vein kick accents
            fb = st["front_bot"]
            step_x = 0.65 * np.sin(np.pi * st["clock"] * 0.5)
            pad_b = np.clip((0.46 + 0.30 * st["bass"] - np.abs(x[fb] - step_x)) * 8.0, 0.0, 1.0)
            paint(rgb, fb, c["pong"], pad_b * (0.75 + 0.40 * st["kick"]) * alive * pong_k)
            # Crisp electric-blue vein pulse on front posts mid-height on kicks
            for k in (0, 1):
                idx = st["posts"][k]
                v_band = np.clip((0.28 + 0.22 * st["kick"] - np.abs(y[idx] + 0.15)) * 10.0, 0.0, 1.0)
                paint(rgb, idx, c["vein"], v_band * (0.55 + 0.50 * st["bass"]) * alive)

        # Even drops add bright yellow-cheese bursts on the top rails on claps
        if even_drop and st["snap"] > 0.08:
            tr = st["top_rails"]
            stripes = (np.sin(x[tr] * 6.0 + st["clock"] * 2.0) > 0.25).astype(np.float32)
            paint(rgb, tr, c["wedge"], stripes * st["snap"] * 0.85 * alive)

    # --- 5. Purple Corner Flinches & Faints (every corner tapped by pong flinches bright purple!) ---
    for i in range(8):
        fl = float(st["flinch"][i])
        if fl > 0.03:
            idx, d = st["corner_near"][i]
            reach = 0.34 + 0.24 * fl
            mask = np.clip((reach - d) * 10.0, 0.0, 1.0)
            # Slight shiver on the flinch
            shiver = 0.75 + 0.25 * np.sin(st["clock"] * 10.0 + i * 2.0)
            w = mask * fl * shiver * alive * (1.15 if raging else (0.85 * pre_scale))
            paint(rgb, idx, c["flinch"], w)

    # Fade cleanly into the drop; leave room for the vocal/funk hook
    rgb *= s.light * (1.0 - 0.30 * h.shine * (0.4 if raging else 0.8))

    # --- 6. Hero: Funky vocal/riff flare snaps a neon-purple & butter-yellow strut bar across the front ---
    if h.note:
        st["hook"] = 1.0
        st["hook_c"] = st["front_corners"][int(h.pitch * 3.99) % 4]
        st["flinch"][st["hook_c"]] = max(st["flinch"][st["hook_c"]], 0.90)
    else:
        st["hook"] = max(st["hook"] * np.exp(-beats / 0.45), 0.45 * h.level if h.on else 0.0)

    if st["hook"] > 0.06:
        ft = st["front_top"]
        hx = (h.pitch * 2.0 - 1.0) * 0.95
        bar = np.clip((0.24 + 0.24 * st["hook"] - np.abs(x[ft] - hx)) * 12.0, 0.0, 1.0)
        hl = st["hook"] * s.hero_light * alive
        paint(rgb, ft, c["wedge"], bar * hl * 1.15)
        paint(rgb, ft, c["pong"], np.clip((0.10 - np.abs(x[ft] - hx)) * 24.0, 0.0, 1.0) * hl * 0.85)
