"""Six battery hens on their first day outside. A hard grid of cold steel wire fills the frame under one
harsh white fluorescent tube on the front top rail, with six cramped, pale brownish birds standing
shoulder-to-shoulder along the front floor. As the build opens a gate across the front, the wire retracts
outward and one brave hen steps a foot onto a patch of bright spring green grass, gets shocked, and darts
back inside.

At the drop she bolts flat-out, neck forward and silly, and the other five pile out after her. The steel
wire folds down into the floor, all four bottom rails erupt in deep spring green grass that kicks up the
posts on every beat, and rich russet and sunlit feathers fill in as the six hens sprint, leap, and flap
around the cube. Later scenes split the flock into crossing sprints and high roosting swoops."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Better Life",
    "artist": "Danny Byrd, Maduk, I-Kay",
    "bpm": 175.0,
    "seconds": 267,
}
SWATCHES = {
    "tube": "#dceeff",
    "wire": "#5c8ec4",
    "bare": "#d2965c",
    "grass": "#12e830",
    "russet": "#f04608",
    "comb": "#ffd442",
}
KNOBS = {
    "plumage": Knob(1.0, 0.3, 1.6),
    "pace": Knob(1.0, 0.4, 1.8),
}
PADS = {
    "flap": Pad("fire", "russet"),
    "scatter": Pad("hold", "grass"),
}

FRONT_LOOP = [(1, 5), (5, 7), (7, 3), (3, 1)]
HIGH_LOOP = [(1, 5), (5, 7), (7, 6), (6, 2), (2, 3), (3, 1)]
SIDE_LEFT = [(1, 3), (3, 2), (2, 0), (0, 1)]
SIDE_RIGHT = [(5, 7), (7, 6), (6, 4), (4, 5)]
CROSS_LOOPS = [
    [(1, 5), (5, 7), (7, 3), (3, 1)],
    [(5, 1), (1, 3), (3, 7), (7, 5)],
    [(1, 3), (3, 2), (2, 0), (0, 1)],
    [(5, 7), (7, 6), (6, 4), (4, 5)],
    [(1, 5), (5, 7), (7, 6), (6, 2), (2, 3), (3, 1)],
    [(5, 1), (1, 0), (0, 2), (2, 3), (3, 7), (7, 5)],
]
CELL_X = np.array([-0.76, -0.46, -0.15, 0.15, 0.46, 0.76], np.float32)


def paint(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.012)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += col[k] * w


def blend(rgb, col, alpha, idx=None):
    lit = np.flatnonzero(alpha > 0.02)
    if lit.size:
        a = np.clip(alpha[lit], 0.0, 1.0).astype(np.float32)
        target = lit if idx is None else idx[lit]
        inv = 1.0 - 0.85 * a
        for k in range(3):
            rgb[target, k] = rgb[target, k] * inv + col[k] * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    front_top_all = np.flatnonzero(cube.rails & (y > 0.78) & (z > 0.78))
    tube_idx = front_top_all[z[front_top_all] > z[front_top_all].max() - 0.11]

    front_bot = np.flatnonzero(cube.rails & (y < -0.78) & (z > 0.78))
    front_top = np.flatnonzero(cube.rails & (y > 0.78) & (z > 0.78))
    front_posts = np.flatnonzero(cube.posts & (z > 0.6))
    back_posts = np.flatnonzero(cube.posts & (z < -0.6))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.78))
    posts = np.flatnonzero(cube.posts)
    front_corners = np.flatnonzero(cube.corners & (z > 0.5))
    all_corners = np.flatnonzero(cube.corners)

    # Hard wire cage grid rungs across all 4 posts and side rails
    wire_rungs_all = (np.abs((y[posts] * 4.5 + 0.5) % 1.0 - 0.5) < 0.16).astype(np.float32)
    wire_rungs_side = (np.abs((z[side_rails] * 4.0 + 0.5) % 1.0 - 0.5) < 0.15).astype(np.float32)

    # Tiny paper-sized cell dividers between the 6 hens on front bottom rail
    div_x = np.array([-0.92, -0.61, -0.305, 0.0, 0.305, 0.61, 0.92], np.float32)
    div_d = np.min(np.abs(x[front_bot][:, None] - div_x[None, :]), axis=1)
    cell_div = (div_d < 0.036).astype(np.float32)

    routes = {}
    for a in range(8):
        for bit in (1, 2, 4):
            b = a ^ bit
            routes[(a, b)] = cube.route(a, b)

    # Lush spring green grass across ALL bottom rails + lower corners (brightest in front)
    grass_idx = np.flatnonzero(y < -0.75)
    grass_blade = np.clip(
        2.2 * np.sin(x[grass_idx] * 13.0 + z[grass_idx] * 9.0 + at.grain[grass_idx] * 5.0),
        0.35,
        1.0,
    ).astype(np.float32)
    grass_front = np.where(z[grass_idx] > 0.5, 1.05, np.where(z[grass_idx] > -0.4, 0.80, 0.55)).astype(np.float32)

    # Six hens: [loop_idx, edge_step, along, speed, flap_env, delay]
    hens = [
        [k, 0, 0.12 + 0.14 * k, 0.66 + 0.08 * (k % 3), 0.0, 0.36 * k]
        for k in range(6)
    ]

    return {
        "hero": Hero("voice", 300, 900),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "tube_idx": tube_idx,
        "front_bot": front_bot,
        "front_top": front_top,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "side_rails": side_rails,
        "posts": posts,
        "front_corners": front_corners,
        "all_corners": all_corners,
        "wire_rungs_all": wire_rungs_all,
        "wire_rungs_side": wire_rungs_side,
        "cell_div": cell_div,
        "routes": routes,
        "grass_idx": grass_idx,
        "grass_blade": grass_blade,
        "grass_front": grass_front,
        "hens": hens,
        "clock": 0.0,
        "free": 0.0,
        "gate": 0.0,
        "step_out": 0.0,
        "shock": 0.0,
        "wire_fold": 1.0,
        "kick": 9.0,
        "snare": 9.0,
        "bass": 0.0,
        "voice": 0.0,
        "flap_burst": 0.0,
        "flap_cd": 9.0,
        "feathers": [],
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["feathers"].clear()
        st.update(free=0.0, gate=0.0, step_out=0.0, shock=0.0, wire_fold=1.0, kick=9.0, snare=9.0, bass=0.0, voice=0.0, flap_burst=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    scatter = f.pad["scatter"].held
    plumage_k = f.knob["plumage"]
    pace_k = f.knob["pace"]
    st["clock"] += beats * way
    alive = min(1.0, 0.16 + 3.2 * f.energy)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["flap_cd"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-dt / (0.04 if h.level > st["voice"] else 0.18)))

    raging = (s.storm > 0.34 and s.calm < 8.0 and s.drops > 0) or (s.since < 32 and s.drops > 0)
    approaching = (s.togo < 16.0 and s.since > 20.0)
    goal_free = 0.0 if approaching else (1.0 if raging else 0.0)

    if s.drop:
        st["free"] = 1.0
        st["wire_fold"] = 1.0
        st["flap_burst"] = 1.0
        for k, hen in enumerate(st["hens"]):
            hen[0] = k
            hen[1] = 0
            hen[2] = 0.06
            hen[4] = 1.0 if k < 2 else 0.45

    st["free"] += (goal_free - st["free"]) * (1.0 - np.exp(-beats / (0.18 if goal_free > st["free"] else 1.4)))

    if f.pad["flap"].pressed and st["flap_cd"] > 0.4:
        st["flap_cd"] = 0.0
        st["flap_burst"] = 1.0
        for hen in st["hens"]:
            hen[4] = 1.0
    st["flap_burst"] *= np.exp(-beats / 0.85)

    if ear.snap and s.drive > 0.35 and st["free"] > 0.4:
        pick = int(st["clock"]) % 6
        st["hens"][pick][4] = 1.0
        st["hens"][(pick + 3) % 6][4] = 1.0

    if h.note:
        if st["free"] < 0.45:
            if st["step_out"] < 0.15:
                st["step_out"] = 1.0
                st["shock"] = 1.0
        else:
            st["feathers"] = st["feathers"][-3:] + [[0.0, float(h.pitch), 1.0]]

    st["step_out"] *= np.exp(-beats / 1.5)
    st["shock"] *= np.exp(-beats / 0.45)

    x, y, z = st["x"], st["y"], st["z"]
    posts = st["posts"]
    free = st["free"]
    caged = 1.0 - free

    # =========================================================================
    # MODE 1: THE BATTERY CAGE (full 3D wire grid, 1 cold white tube, 6 hens)
    # =========================================================================
    if caged > 0.02:
        if s.togo < 36.0:
            gate_goal = float(np.clip((36.0 - s.togo) / 28.0, 0.08, 1.0))
        else:
            gate_goal = float(np.clip(0.08 + s.opened / 56.0, 0.08, 0.65))
        st["gate"] += (gate_goal - st["gate"]) * (1.0 - np.exp(-beats / 2.2))
        gate = st["gate"]

        # Hold pre-drop build light down smoothly over the last 12 beats
        build_dim = 1.0
        if s.togo < 12.0:
            build_dim = float(np.clip(0.32 + 0.68 * (s.togo / 12.0), 0.28, 1.0))
        w_cage = caged * alive * build_dim

        # 1. One cold fluorescent tube along the front top rail
        buzz = 0.88 + 0.12 * np.sin(st["clock"] * 19.0)
        if s.togo < 4.0:
            buzz *= 0.55 + 0.45 * (np.sin(st["clock"] * 22.0) > 0.0)
        paint(rgb, c["tube"], np.full(len(st["tube_idx"]), 0.84 * buzz * w_cage, np.float32), st["tube_idx"])

        # 2. Hard 3D cold steel wire grid: all 4 posts + side rails!
        #    As the gate opens, the lower front posts clear out to form an open doorway!
        rattle = 0.16 * ear.thump * s.drive
        gate_y = -1.0 + 1.55 * gate
        yp, zp = y[posts], z[posts]
        front_open = np.where((zp > 0.0) & (yp < gate_y), 0.12, 1.0).astype(np.float32)
        depth_w = np.where(zp > 0.0, 0.82, 0.52).astype(np.float32)
        paint(rgb, c["wire"], st["wire_rungs_all"] * front_open * depth_w * (0.78 + rattle) * w_cage, posts)

        # Side rails get crisp wire rungs too so the cage reads as a real 3D wire box
        sr = st["side_rails"]
        paint(rgb, c["wire"], st["wire_rungs_side"] * 0.48 * w_cage, sr)

        # Cell dividers on front bottom rail retract as gate widens from centre
        fb = st["front_bot"]
        xfb = x[fb]
        open_gap = (np.abs(xfb) > 0.45 * gate).astype(np.float32)
        paint(rgb, c["wire"], st["cell_div"] * open_gap * 0.78 * w_cage, fb)

        # 3. Six bare brownish hens standing shoulder-to-shoulder on the front bottom rail
        hen_x = CELL_X.copy()
        hen_x[3] = CELL_X[3] + 0.24 * st["step_out"]
        for k in range(6):
            d = np.abs(xfb - hen_x[k])
            body = np.clip((0.095 - d) * 16.0, 0.0, 1.0)
            bright = (0.76 + 0.22 * ear.thump * s.drive + (0.35 * st["voice"] if k == 3 else 0.0)) * w_cage
            blend(rgb, c["bare"], body * np.clip(bright, 0.0, 1.0), fb)

        # 4. Patch of bright spring green grass just outside the open front gate!
        grass_w = 0.18 + 0.28 * gate
        grass_teaser = np.clip((grass_w - np.abs(xfb - 0.54)) * 9.0, 0.0, 1.0) * gate
        paint(rgb, c["grass"], grass_teaser * (0.48 + 0.55 * st["shock"]) * w_cage, fb)
        if st["shock"] > 0.08:
            fp = st["front_posts"]
            sh_y = -0.85 + 0.62 * (1.0 - st["shock"])
            sh_m = np.clip((0.14 - np.abs(y[fp] - sh_y)) * 14.0, 0.0, 1.0) * (x[fp] > 0.0) * st["shock"]
            paint(rgb, c["comb"], sh_m * 0.98 * w_cage, fp)

        # Kick pulse up the cage posts when drums are running before the build dips
        if s.drive > 0.40 and s.togo > 12.0 and st["kick"] < 0.65:
            ky = -1.0 + 2.5 * st["kick"]
            kr = np.clip((0.14 - np.abs(yp - ky)) * 12.0, 0.0, 1.0) * (1.0 - st["kick"] / 0.65)
            paint(rgb, c["wire"], kr * 0.70 * s.drive * w_cage * np.where(zp > 0, 1.0, 0.45), posts)

    # =========================================================================
    # MODE 2: FREE RANGE DROP! (wire folds down, lush spring green floor, 6 russet hens!)
    # =========================================================================
    if free > 0.02:
        act = s.scene % 4
        second = s.drops >= 2
        w_free = free * alive
        k_punch = float(np.exp(-st["kick"] / 0.26))
        s_punch = float(np.exp(-st["snare"] / 0.30))

        # 1. Steel wire folds rapidly down into the floor over the first 3.5 beats
        st["wire_fold"] = max(0.0, st["wire_fold"] - beats / 3.5)
        if st["wire_fold"] > 0.02:
            wf = st["wire_fold"]
            yp, zp = y[posts], z[posts]
            fold_y = -1.0 + 2.0 * wf
            falling = (yp < fold_y) & (st["wire_rungs_all"] > 0.5)
            paint(rgb, c["wire"], falling.astype(np.float32) * wf * 0.85 * w_free * np.where(zp > 0, 1.0, 0.55), posts)
            if second:
                rim = np.clip((0.15 - np.abs(yp - fold_y)) * 12.0, 0.0, 1.0) * wf
                paint(rgb, c["tube"], rim * 0.92 * w_free, posts)

        # 2. The whole floor erupts in DEEP SPRING GREEN grass!
        gi = st["grass_idx"]
        gx, gz = x[gi], z[gi]
        sweep = 1.0 if s.since > 3.2 else np.clip((s.since * 1.15 - (1.0 - gz) * 0.65) * 3.2, 0.0, 1.0)
        wave = 0.62 + 0.38 * np.sin(gx * 4.5 + gz * 2.5 - st["clock"] * 2.4)
        grass_power = (0.74 + 0.35 * st["bass"] + 0.34 * k_punch) * wave * st["grass_blade"] * st["grass_front"] * sweep * w_free
        paint(rgb, c["grass"], grass_power, gi)

        # Kicks shoot spring-green grass tufts up all four posts (highest on front!)
        tuft_h = -1.0 + (0.48 + 0.45 * k_punch + (0.35 if scatter else 0.0))
        yp, zp = y[posts], z[posts]
        tuft = np.clip((tuft_h - yp) * 6.0, 0.0, 1.0) * (0.48 + 0.55 * k_punch) * np.where(zp > 0, 1.0, 0.55)
        paint(rgb, c["grass"], tuft * w_free, posts)

        # 3. Six hens bolting flat-out, neck forward, russet feathers filling in fast!
        base_speed = (0.90 if not second else 1.12) * pace_k * (1.35 if scatter else 1.0)
        surge = 1.0 + 0.85 * k_punch + 0.42 * st["bass"]
        for k, hen in enumerate(st["hens"]):
            delay = hen[5]
            if s.since < delay and s.since < 3.5:
                fb = st["front_bot"]
                d = np.abs(x[fb] - CELL_X[k])
                body = np.clip((0.11 - d) * 15.0, 0.0, 1.0)
                blend(rgb, c["bare"], body * 0.92 * w_free, fb)
                continue

            if act == 0:
                loop = FRONT_LOOP if k < 4 else (SIDE_LEFT if k == 4 else SIDE_RIGHT)
            elif act == 1:
                loop = CROSS_LOOPS[k]
            elif act == 2:
                loop = HIGH_LOOP if k % 2 == 0 else FRONT_LOOP
            else:
                loop = CROSS_LOOPS[(k + 1) % 6]

            direction = -way if (scatter and k % 2 == 1) else way
            hen[2] += beats * hen[3] * base_speed * surge * direction
            while hen[2] >= 1.0:
                hen[2] -= 1.0
                hen[1] = (hen[1] + 1) % len(loop)
            while hen[2] < 0.0:
                hen[2] += 1.0
                hen[1] = (hen[1] - 1) % len(loop)

            hen[4] *= np.exp(-beats / 0.60)
            edge_pair = loop[hen[1] % len(loop)]
            if direction < 0:
                edge_pair = (edge_pair[1], edge_pair[0])
                pos = 1.0 - hen[2]
            else:
                pos = hen[2]

            led, along = st["routes"][edge_pair]
            # Rich russet plumage fills in rapidly over the first 4 beats of running!
            feathered = float(np.clip(0.45 + (s.since - delay) / 4.0, 0.45, 1.0))
            plum_col = c["bare"] * (1.0 - feathered) + c["russet"] * feathered

            flap = hen[4]
            body_len = (0.19 + 0.12 * flap + 0.06 * st["voice"]) * plumage_k
            tail_len = (0.28 + 0.18 * feathered + 0.16 * flap) * plumage_k
            gap = along - pos

            beak = np.clip((0.065 - np.abs(gap - 0.085)) * 24.0, 0.0, 1.0)
            body = np.clip((body_len - np.abs(gap)) * 10.0, 0.0, 1.0)
            tail = np.clip(1.0 + gap / max(tail_len, 0.05), 0.0, 1.0) * (gap < -0.04) * (gap > -tail_len)
            tail *= 0.68 + 0.32 * np.sin(along * 24.0 - st["clock"] * 9.0 + k * 2.0)

            hen_bright = (0.94 + 0.36 * flap + 0.28 * st["voice"]) * w_free
            blend(rgb, plum_col, np.clip((body + 0.72 * tail) * hen_bright, 0.0, 1.0), led)
            blend(rgb, c["comb"], np.clip((beak * 1.15 + body * flap * 0.55) * w_free, 0.0, 1.0), led)

        # 4. Snare & flap wing-burst: russet & sunlit golden wings flaring on front corners & front top rail!
        wing = max(s_punch * 0.90, st["flap_burst"]) * plumage_k
        if wing > 0.08:
            fc = st["front_corners"]
            blend(rgb, c["russet"], np.full(len(fc), min(1.0, 0.85 * wing * w_free), np.float32), fc)
            ft = st["front_top"]
            wingspan = np.clip((0.55 * wing - np.abs(np.abs(x[ft]) - 0.45)) * 7.0, 0.0, 1.0)
            paint(rgb, c["comb"], wingspan * wing * 0.92 * w_free, ft)

        # 5. Hero vocal feather gusts blooming warmly up the front posts & across the front top rail!
        for gust in st["feathers"]:
            gust[0] += beats * 1.5
            age, pitch, strength = gust
            if age > 2.6:
                continue
            fade = float(np.clip(1.0 - age / 2.6, 0.0, 1.0)) * strength * plumage_k * w_free
            gy = -0.65 + 1.60 * (age / 2.6) + 0.22 * (pitch - 0.5)
            fp = st["front_posts"]
            plume = np.clip((0.26 - np.abs(y[fp] - gy)) * 8.5, 0.0, 1.0) * (0.55 + 0.45 * st["at"].grain[fp])
            paint(rgb, c["comb"], plume * fade * 0.98, fp)
            if gy > 0.65:
                ft = st["front_top"]
                top_plume = np.clip((0.48 - np.abs(x[ft] - (pitch * 1.6 - 0.8))) * 5.5, 0.0, 1.0)
                paint(rgb, c["russet"], top_plume * fade * 0.92, ft)
        st["feathers"] = [g for g in st["feathers"] if g[0] < 2.6]

    rgb *= s.light
    if st["shock"] > 0.15 and caged > 0.3:
        fb = st["front_bot"]
        sh_dot = np.clip((0.14 - np.abs(x[fb] - 0.48)) * 12.0, 0.0, 1.0)
        blend(rgb, c["comb"], sh_dot * st["shock"] * alive * s.hero_light, fb)
