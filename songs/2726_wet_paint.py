"""WET PAINT, says the sign, and nobody believes it. One front post has just been painted thick
pillar-box red, gleaming with slow wet drips in a slate-dark street. A pale fingertip creeps along
the front rail toward it, hesitates, pulls back, and inches closer every phrase while other passing
fingers appear on snares. At the drop it finally touches: wet red jumps onto the finger, smears in
long guilty strokes across the front rails, and stamps ridged fingerprints over the street. On the
second drop both front posts run wet and smears cross head-on across the front face."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Temptations", "artist": "Break", "bpm": 174.0, "seconds": 273}
SWATCHES = {
    "paint": "#ff0a04",
    "gloss": "#ff6a4a",
    "wet": "#800206",
    "finger": "#f5ead8",
    "slate": "#365475",
}
KNOBS = {
    "wetness": Knob(1.0, 0.3, 1.5),
    "nerve": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "touch": Pad("fire", "paint"),
    "stamp": Pad("hold", "gloss"),
}


def paint_add(rgb, tone, weight, where=None):
    """Add weighted RGB only on lit LEDs."""
    lit = np.flatnonzero(weight > 0.005)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = weight[lit].astype(np.float32)
        for ch in range(3):
            rgb[idx, ch] += tone[ch] * w


def paint_mix(rgb, tone, alpha, where=None):
    """Overwrite-blend saturated paint so red stays pillar-box red instead of clipping to white."""
    lit = np.flatnonzero(alpha > 0.005)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = np.clip(alpha[lit], 0.0, 1.0).astype(np.float32)[:, None]
        rgb[idx] = rgb[idx] * (1.0 - a) + tone * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    fr_post = np.flatnonzero(cube.posts & (x > 0.75) & (z > 0.75))
    fl_post = np.flatnonzero(cube.posts & (x < -0.75) & (z > 0.75))
    front_posts = np.flatnonzero(cube.posts & (z > 0.75))
    all_posts = np.flatnonzero(cube.posts)

    front_top = np.flatnonzero(cube.rails & (z > 0.75) & (y > 0.75))
    floor_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))
    side_rails = np.flatnonzero(cube.rails & (np.abs(x) > 0.75) & (np.abs(z) < 0.92))

    d_fr_top = np.linalg.norm(p - np.array([1.0, 1.0, 1.0], np.float32), axis=1).astype(np.float32)

    # Distinct fingerprint stamp spots across front, sides, and depth rails (well separated)
    stamp_centres = [
        np.array([0.28, 1.0, 1.0], np.float32),    # front top right-mid
        np.array([-0.55, 1.0, 1.0], np.float32),   # front top left
        np.array([-1.0, 0.30, 1.0], np.float32),   # front left post upper
        np.array([-1.0, -0.45, 1.0], np.float32),  # front left post lower
        np.array([0.25, -1.0, 1.0], np.float32),   # front bottom right-mid
        np.array([-0.52, -1.0, 1.0], np.float32),  # front bottom left
        np.array([1.0, 1.0, 0.0], np.float32),     # right top rail
        np.array([-1.0, 1.0, 0.0], np.float32),    # left top rail
        np.array([1.0, -1.0, 0.0], np.float32),    # right bottom rail
        np.array([-1.0, -1.0, 0.0], np.float32),   # left bottom rail
        np.array([0.30, 1.0, -1.0], np.float32),   # back top right
        np.array([-0.30, -1.0, -1.0], np.float32), # back bottom left
    ]
    stamps = []
    for q in stamp_centres:
        dist = np.linalg.norm(p - q, axis=1).astype(np.float32)
        near = np.flatnonzero(dist < 0.48)
        # Sharp concentric fingerprint ridges with dark valleys between ridges
        whorl = np.clip(np.cos(dist[near] * 42.0) * 1.4 + 0.3, 0.0, 1.0).astype(np.float32)
        stamps.append((near, dist[near], whorl))

    # Passing finger routes: corners 0=(-,-,-), 1=(-,-,+), 2=(-,+,-), 3=(-,+,+), 4=(+,-,-), 5=(+,-,+), 6=(+,+,-), 7=(+,+,+)
    passer_edges = [
        cube.route(1, 5),  # front bottom left -> right
        cube.route(3, 1),  # front left post top -> bottom
        cube.route(6, 7),  # right top back -> front
        cube.route(4, 5),  # right bottom back -> front
        cube.route(2, 3),  # left top back -> front
        cube.route(0, 1),  # left bottom back -> front
    ]
    front_top_route = cube.route(3, 7)  # (-,+,+) -> (+,+,+)
    front_bot_route = cube.route(1, 5)  # (-,-,+) -> (+,-,+)
    right_top_route = cube.route(7, 6)  # (+,+,+) -> (+,+,-)
    left_post_route = cube.route(3, 1)  # (-,+,+) -> (-,-,+)

    return {
        "hero": Hero("stab", 300, 950),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "fr_post": fr_post,
        "fl_post": fl_post,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "front_top": front_top,
        "floor_rails": floor_rails,
        "top_rails": top_rails,
        "side_rails": side_rails,
        "d_fr_top": d_fr_top,
        "stamps": stamps,
        "passer_edges": passer_edges,
        "front_top_route": front_top_route,
        "front_bot_route": front_bot_route,
        "right_top_route": right_top_route,
        "left_post_route": left_post_route,
        # Dynamic state
        "clock": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "finger_pos": 0.15,
        "passers": [],
        "touch_wave": 99.0,
        "smear_pos": 1.0,
        "smear_dir": -1.0,
        "smears": [],
        "print_age": np.full(len(stamps), 99.0, np.float32),
        "print_next": 0,
        "roller": 0.0,
        "manual_touch": 99.0,
        "drip_phase": 0.0,
        "beat_n": 0,
        "hero_print": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st.update(
            clock=0.0, kick_age=9.0, snap_age=9.0, bass=0.0,
            finger_pos=0.15, touch_wave=99.0,
            smear_pos=1.0, smear_dir=-1.0, roller=0.0, manual_touch=99.0,
            beat_n=0,
        )
        st["passers"].clear()
        st["smears"].clear()
        st["print_age"][:] = 99.0

    wetness = float(f.knob["wetness"])
    nerve = float(f.knob["nerve"])
    alive = 0.22 + 0.78 * min(1.0, 3.0 * f.energy)

    st["clock"] += beats * way
    st["drip_phase"] += beats * (0.18 + 0.34 * s.drive) * wetness
    st["kick_age"] = 0.0 if ear.kick else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if ear.beat:
        st["beat_n"] += 1

    if s.drop:
        st["touch_wave"] = 0.0
        st["smear_pos"] = 0.96
        st["smear_dir"] = -1.0
        st["passers"].clear()
        # Immediate guilty smear racing leftward from the wet post along front-top and right-top rails
        st["smears"] = [[0, 1.0, 0.0, 0.0], [2, 0.0, 1.0, 0.0]]
        st["print_age"][:] = 99.0
        st["print_age"][0] = 0.0
        st["print_next"] = 1
    if f.pad["touch"].pressed and st["manual_touch"] > 1.2:
        st["manual_touch"] = 0.0
        st["smears"] = st["smears"][-3:] + [[0, 1.0, 0.05, 0.0]]
    st["touch_wave"] += beats
    st["manual_touch"] += beats

    raging = (s.storm > 0.45 and s.drops > 0) or (st["touch_wave"] < 16.0)
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    drive = s.drive

    togo = s.togo
    building = (togo < 8.5 and s.since > 16.0)
    if building:
        build_hold = float(np.clip((togo - 0.5) / 7.5, 0.20, 1.0))
        tense = 1.0 - build_hold
    else:
        build_hold = 1.0
        tense = 0.0

    # --- 1. THE SLATE-DARK STREET (cool blue-slate curb & far railings so red pops hard) -----
    curb_idx = st["floor_rails"]
    curb_dash = (0.50 + 0.50 * np.sin(st["x"][curb_idx] * 8.0 + st["z"][curb_idx] * 8.0 - st["clock"] * 0.55))
    curb_front = np.where(st["z"][curb_idx] > 0.5, 1.0, 0.52)
    curb_kick = 1.0 + 0.45 * np.exp(-st["kick_age"] / 0.45) * drive
    street_lvl = (0.36 + 0.24 * drive) * alive * build_hold
    if raging:
        street_lvl *= 0.55
    paint_add(rgb, c["slate"], curb_dash * curb_front * curb_kick * street_lvl, curb_idx)

    if not raging:
        fl_y = st["y"][st["fl_post"]]
        lamp = (0.42 + 0.38 * np.clip((fl_y + 1.0) * 0.5, 0, 1)) * (0.36 + 0.24 * drive) * alive * build_hold
        paint_add(rgb, c["slate"], lamp, st["fl_post"])
        ft_slate = (0.28 + 0.20 * drive) * alive * build_hold * (1.0 - 0.55 * tense)
        paint_add(rgb, c["slate"], np.full(st["front_top"].size, ft_slate, np.float32), st["front_top"])
        if drive > 0.35 and not building:
            side_wave = np.clip(np.sin(st["z"][st["side_rails"]] * 5.0 - st["clock"] * 1.4), 0, 1)
            paint_add(rgb, c["slate"], side_wave * 0.46 * drive * alive, st["side_rails"])

    # --- 2. THE WET PAINT POST(S): thick, deep, glossy pillar-box red ------------------------
    post_idx = st["front_posts"] if (raging and second) else st["fr_post"]
    py = st["y"][post_idx]
    gloss_y = 0.78 * np.sin(st["clock"] * 0.38)
    # Crisp thin specular highlight sliding along the wet coat (blended, never clips to white)
    gloss_band = np.exp(-np.square((py - gloss_y) / (0.14 * wetness)))
    drip = np.clip(np.sin(py * 5.5 + st["drip_phase"] * 2.4) * 1.6 - 0.55, 0, 1)
    kick_up = np.exp(-np.square((py + 1.0 - min(2.4, st["kick_age"] * 3.0)) / 0.22)) * (st["kick_age"] < 0.85) * drive
    post_power = (0.82 + 0.18 * st["bass"]) * alive * (0.76 + 0.24 * build_hold)
    paint_mix(rgb, c["paint"], np.clip((0.88 + 0.12 * drip) * post_power, 0, 1), post_idx)
    paint_mix(rgb, c["gloss"], np.clip((0.42 * gloss_band + 0.48 * kick_up) * post_power, 0, 0.72), post_idx)

    # Wet crimson pool around the base of the painted post (grows with bass!)
    pool_reach = (0.36 + 0.40 * st["bass"] * drive + (0.32 if raging else 0.0)) * wetness
    pool_d = np.linalg.norm(st["p"] - np.array([1.0, -1.0, 1.0], np.float32), axis=1)
    pool_mask = np.clip((pool_reach - pool_d) * 8.0, 0, 1) * (st["y"] < -0.55)
    paint_mix(rgb, c["wet"], pool_mask * (0.65 + 0.35 * st["bass"]) * alive * (0.50 + 0.50 * build_hold))

    # --- 3. PRE-DROP / BREAKDOWN: PASSING SNARE FINGERS & DRIED SMUDGES ----------------------
    if not raging:
        phrase = (s.opened // 16) % 4
        max_reach = min(0.92, (0.48 + 0.14 * phrase) * (0.75 + 0.25 * nerve))
        if building:
            target = 0.56 + 0.40 * tense
            st["finger_pos"] += (target - st["finger_pos"]) * (1.0 - np.exp(-beats / 0.55))
        else:
            cycle = (st["clock"] * 0.14 * nerve) % 1.0
            if cycle < 0.58:
                want = 0.08 + (cycle / 0.58) * (max_reach - 0.08)
            elif cycle < 0.76:
                want = max_reach - 0.03 * np.sin(st["clock"] * 3.5)
            else:
                want = max_reach * (1.0 - (cycle - 0.76) / 0.24) + 0.08 * ((cycle - 0.76) / 0.24)
            st["finger_pos"] += (want - st["finger_pos"]) * (1.0 - np.exp(-beats / 0.35))
            if h.note:
                st["finger_pos"] = min(0.93, st["finger_pos"] + 0.06 * nerve)

        if (ear.snap or (h.note and drive > 0.45)) and drive > 0.25 and not building:
            if len(st["passers"]) < 5:
                e_idx = int((st["beat_n"] + len(st["passers"]) * 2) % len(st["passer_edges"]))
                st["passers"].append([e_idx, 0.05, 1.0, 0.0])

        if drive > 0.45 and not building:
            fb_idx, fb_u = st["front_bot_route"]
            bot_pos = 0.14 + 0.66 * (0.5 + 0.5 * np.sin(st["clock"] * 0.45 * nerve - 1.2))
            b_tip = np.clip((0.075 - np.abs(fb_u - bot_pos)) * 26.0, 0, 1)
            b_tail = np.clip(1.0 - (bot_pos - fb_u) / 0.22, 0, 1) * (fb_u < bot_pos) * 0.36
            paint_mix(rgb, c["finger"], (b_tip + b_tail) * 0.80 * drive * alive, fb_idx)

        kept = []
        for one in st["passers"]:
            one[3] += beats
            if one[3] < 2.2:
                one[1] = min(0.82, one[1] + beats * 0.42 * nerve)
            else:
                one[1] = max(0.0, one[1] - beats * 0.36 * nerve)
            if one[3] < 4.5 and one[1] > 0.02:
                kept.append(one)
                idx, u = st["passer_edges"][one[0]]
                fade = np.clip((4.5 - one[3]) / 1.2, 0, 1) * alive * build_hold
                blob = np.clip((0.085 - np.abs(u - one[1])) * 26.0, 0, 1)
                trail = np.clip(1.0 - np.abs(u - one[1]) / 0.20, 0, 1) * 0.30
                paint_mix(rgb, c["finger"], (blob + trail) * 0.82 * fade, idx)
        st["passers"] = kept

        if s.drops > 0:
            for near, dist, whorl in st["stamps"][:6]:
                dry = np.clip((0.28 - dist) * 12.0, 0, 1) * whorl
                paint_mix(rgb, c["wet"], dry * 0.55 * alive * build_hold, near)

    # --- 4. THE DROP & RAGING SCENES: SATURATED GUILTY SMEARS & RIDGED PRINTS ----------------
    if raging:
        # Opening touch ripple spreading outward from front-right corner
        if st["touch_wave"] < 4.5:
            reach = 0.22 + st["touch_wave"] * 0.95
            front_ring = np.clip(1.0 - np.abs(st["d_fr_top"] - reach) / 0.24, 0, 1)
            fade = np.clip((4.5 - st["touch_wave"]) / 2.0, 0, 1)
            paint_mix(rgb, c["paint"], front_ring * 0.95 * fade * alive)
            paint_mix(rgb, c["gloss"], np.clip(front_ring * 2.2 - 1.2, 0, 1) * 0.55 * fade * alive)

        speed = (0.58 + 0.48 * drive) * nerve
        st["smear_pos"] += st["smear_dir"] * beats * speed
        if st["smear_pos"] < 0.04:
            st["smear_pos"], st["smear_dir"] = 0.04, 1.0
        elif st["smear_pos"] > 0.96:
            st["smear_pos"], st["smear_dir"] = 0.96, -1.0

        # On kicks, launch a long streaky red smear along one rail (alternating front/side/post)
        if ear.kick and len(st["smears"]) < 5:
            rail_type = st["beat_n"] % 4
            start = 1.0 if (st["beat_n"] // 2 % 2 == 0 or not second) else 0.0
            st["smears"].append([rail_type, start, 1.0 - start, 0.0])

        routes = (st["front_top_route"], st["front_bot_route"], st["right_top_route"], st["left_post_route"])
        kept_smears = []
        for sm in st["smears"]:
            sm[3] += beats
            if sm[3] < 4.2:
                kept_smears.append(sm)
                idx, u = routes[sm[0] % 4]
                prog = min(1.0, sm[3] * 0.95)
                head = sm[1] + (sm[2] - sm[1]) * prog
                # Guilty drag length ~0.55 of the rail with streaky bristle gaps so dark shows through
                dist_behind = (sm[1] - u) if sm[2] < sm[1] else (u - sm[1])
                head_dist = abs(head - sm[1])
                in_stroke = (dist_behind >= -0.02) & (dist_behind <= head_dist + 0.02) & ((head_dist - dist_behind) < 0.62 * wetness)
                bristle = (0.45 + 0.55 * np.sin(u * 30.0 + sm[0] * 1.7)) * np.clip(1.0 - (head_dist - dist_behind) / (0.68 * wetness), 0, 1)
                fade = np.clip((4.2 - sm[3]) / 1.8, 0, 1) * alive
                paint_mix(rgb, c["paint"], in_stroke * bristle * 0.95 * fade, idx)
                tip_hit = np.clip((0.055 - np.abs(u - head)) * 28.0, 0, 1)
                paint_mix(rgb, c["gloss"], tip_hit * 0.65 * fade, idx)
        st["smears"] = kept_smears

        # Active smearing finger streaking across front rails (crisp red tail, tiny gloss leading edge)
        ft_idx, ft_u = st["front_top_route"]
        fb_idx, fb_u = st["front_bot_route"]
        sp = st["smear_pos"]
        for idx, u, pos in ((ft_idx, ft_u, sp), (fb_idx, fb_u, 1.0 - sp if (act in (1, 3) or second) else sp)):
            smudge = np.clip(1.0 - np.abs(u - pos) / (0.28 * wetness), 0, 1)
            head = np.clip((0.05 - np.abs(u - pos)) * 32.0, 0, 1)
            paint_mix(rgb, c["paint"], smudge * (0.75 + 0.25 * st["bass"]) * alive, idx)
            paint_mix(rgb, c["gloss"], head * 0.60 * alive, idx)
            if second:
                pos2 = 1.0 - pos
                smudge2 = np.clip(1.0 - np.abs(u - pos2) / (0.24 * wetness), 0, 1)
                paint_mix(rgb, c["paint"], smudge2 * 0.72 * alive, idx)
                if abs(pos - pos2) < 0.14:
                    mid = np.clip((0.15 - np.abs(u - 0.5)) * 16.0, 0, 1)
                    paint_mix(rgb, c["gloss"], mid * 0.70 * alive, idx)

        # Stamp crisp ridged fingerprints on snares & hero stabs!
        st["print_age"] += beats
        if ear.snap or h.note or (ear.beat and st["beat_n"] % 2 == 0 and s.since < 8.0):
            pool_size = len(st["stamps"]) if (act >= 1 or s.since > 4.0) else 8
            k = st["print_next"] % pool_size
            st["print_age"][k] = 0.0
            st["hero_print"] = k
            st["print_next"] = (st["print_next"] + (5 if second else 3)) % len(st["stamps"])
            if second and ear.snap:
                st["print_age"][(k + 5) % len(st["stamps"])] = 0.0

        # Render fingerprints: crisp dark-valleys + pillar-box red ridges (never white!)
        for k, (near, dist, whorl) in enumerate(st["stamps"]):
            age = float(st["print_age"][k])
            if age < 12.0:
                size = (0.30 + 0.10 * min(1.0, wetness)) * (1.0 + 0.16 * ear.thump)
                disc = np.clip((size - dist) * 18.0, 0, 1)
                ridges = disc * whorl
                fresh = float(np.exp(-age / 2.4))
                dry = float(np.clip((12.0 - age) / 4.5, 0, 1))
                paint_mix(rgb, c["paint"], ridges * (0.48 + 0.52 * fresh) * dry * alive, near)
                if fresh > 0.25:
                    paint_mix(rgb, c["gloss"], np.clip(ridges * 1.4 - 0.4, 0, 1) * fresh * 0.45 * alive, near)

        # 8-bar scene shifts so every block moves differently
        if act == 0:
            # Wet red splash sliding down front-left post on kicks + deep wet bass on floor rails
            fl_y = st["y"][st["fl_post"]]
            splash = np.clip(1.0 - np.abs(fl_y - (0.8 - min(1.8, st["kick_age"] * 2.2))) / 0.34, 0, 1)
            paint_mix(rgb, c["paint"], splash * (0.72 + 0.28 * st["bass"]) * alive, st["fl_post"])
            bass_bar = np.clip(np.sin(st["x"][curb_idx] * 3.8 + st["clock"] * 1.2) * 1.3 - 0.2, 0, 1) * st["bass"]
            paint_mix(rgb, c["wet"], bass_bar * 0.80 * alive, curb_idx)
        elif act == 1:
            # Diagonal paint-roller slab sweeping cleanly across all edges with dark space around it
            st["roller"] += beats * 0.34 * way
            q = turned(st["xyz"], st["roller"], 0.55 + 0.35 * np.sin(st["roller"] * 0.7), 0.25)
            band = inside(slab(q, 0.18 * wetness), 0.03)
            edge_glint = np.clip(1.0 - np.abs(q[:, 1]) / 0.05, 0, 1)
            front_bias = np.where(st["z"] > 0.0, 1.0, 0.55)
            paint_mix(rgb, c["paint"], band * front_bias * (0.62 + 0.38 * ear.thump) * alive)
            paint_mix(rgb, c["gloss"], edge_glint * front_bias * 0.48 * alive)
        elif act == 2:
            # Whole street tagged: opposing red brush strokes along top & floor rails
            top_x = st["x"][st["top_rails"]]
            bot_x = st["x"][st["floor_rails"]]
            top_stripe = ((top_x * 1.5 - st["clock"] * 0.55) % 1.0 < (0.36 * min(1.2, wetness))).astype(np.float32)
            bot_stripe = ((bot_x * 1.5 + st["clock"] * 0.55) % 1.0 < (0.36 * min(1.2, wetness))).astype(np.float32)
            paint_mix(rgb, c["paint"], top_stripe * (0.65 + 0.35 * ear.thump) * alive, st["top_rails"])
            paint_mix(rgb, c["wet"], bot_stripe * (0.70 + 0.30 * st["bass"]) * alive, st["floor_rails"])
        else:
            # Heavy wet red curtains dripping down all four posts on kicks
            all_y = st["y"][st["all_posts"]]
            drip_y = 1.0 - ((st["clock"] * 0.65 + (st["x"][st["all_posts"]] > 0) * 0.5) % 2.2)
            curtain = np.clip((all_y - drip_y) * 6.0, 0, 1) * np.clip(1.0 - (all_y - drip_y) / 0.95, 0, 1)
            front_w = np.where(st["z"][st["all_posts"]] > 0.0, 1.0, 0.58)
            paint_mix(rgb, c["paint"], curtain * front_w * (0.75 + 0.25 * ear.thump) * alive, st["all_posts"])
            paint_mix(rgb, c["gloss"], np.clip(1.0 - np.abs(all_y - drip_y) / 0.09, 0, 1) * front_w * 0.55 * alive, st["all_posts"])

    # Manual touch pad burst
    if st["manual_touch"] < 3.0:
        reach = 0.2 + st["manual_touch"] * 1.1
        ring = np.clip(1.0 - np.abs(st["d_fr_top"] - reach) / 0.24, 0, 1) * (1.0 - st["manual_touch"] / 3.0)
        paint_mix(rgb, c["paint"], ring * 0.95 * alive)
        paint_mix(rgb, c["gloss"], ring * 0.42 * alive)

    # Stamp hold pad
    if f.pad["stamp"].held:
        for near, dist, whorl in st["stamps"][:6]:
            disc = np.clip((0.34 - dist) * 18.0, 0, 1) * whorl
            paint_mix(rgb, c["paint"], disc * 0.90 * alive, near)
            paint_mix(rgb, c["gloss"], disc * 0.38 * alive, near)

    # Fade cleanly before drops
    rgb *= s.light

    # --- 5. HERO ON TOP (survives until the final beat via s.hero_light) ---------------------
    if not raging:
        # The curious pale fingertip hovering closer and closer to the wet red post!
        ft_idx, ft_u = st["front_top_route"]
        tip_dist = np.abs(ft_u - st["finger_pos"])
        tip = np.clip((0.08 - tip_dist) * 28.0, 0, 1)
        tail = np.clip(1.0 - (st["finger_pos"] - ft_u) / 0.24, 0, 1) * (ft_u < st["finger_pos"]) * 0.40
        finger_glow = (0.85 + 0.15 * h.level) * alive * s.hero_light
        paint_mix(rgb, c["finger"], np.clip((tip + tail) * finger_glow, 0, 1), ft_idx)
        # Subtle red wet reflection on the fingertip right before it touches!
        if st["finger_pos"] > 0.62:
            blush = (st["finger_pos"] - 0.62) / 0.36
            paint_mix(rgb, c["paint"], tip * blush * 0.55 * alive * s.hero_light, ft_idx)
    elif h.shine > 0.05:
        # In the drop, each stab leaves a fresh pale-rimmed crimson fingerprint stamp on the front
        k = st["hero_print"] % 6
        near, dist, whorl = st["stamps"][k]
        ring = np.clip(1.0 - np.abs(dist - 0.22) / 0.06, 0, 1) * whorl
        core = np.clip((0.20 - dist) * 18.0, 0, 1) * whorl
        paint_mix(rgb, c["paint"], core * h.shine * 0.90 * alive * s.hero_light, near)
        paint_mix(rgb, c["finger"], ring * h.shine * 0.55 * alive * s.hero_light, near)
