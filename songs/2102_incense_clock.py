"""An incense clock for 'The Seconds': a glowing crimson ember creeps along a lacquer dragon boat on the
top front rail, burning past bronze threads hung down the front posts. Each time the coal severs a thread
(or a vocal note flares it), a pair of bronze balls plummets down both front posts and strikes a porcelain
dish on the floor, sending crisp pale-jade chime rings across the lower frame. In the build the side cube
darkens to a taut burning fuse on the front top edge; at the drop all remaining threads snap at once in a
four-post cascade that shatters the last hour into swinging gong planes, complextro chime cuts, and
counter-turning ember coils across the crowd-facing front."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "The Seconds (feat. Jano)", "artist": "Porter Robinson", "bpm": 128.0, "seconds": 343}
SWATCHES = {
    "coal": "#ff2200",
    "ash": "#7a1406",
    "bronze": "#f09c24",
    "chime": "#d8fff4",
    "smoke": "#ff6414",
}
KNOBS = {
    "burn": Knob(1.0, 0.2, 2.0),
    "chime": Knob(1.0, 0.2, 1.5),
}
PADS = {
    "snap": Pad("fire", "bronze"),
    "gong": Pad("hold", "chime"),
}

KNOTS = np.array([-0.78, -0.47, -0.16, 0.16, 0.47, 0.78], np.float32)


def add(rgb, col, mask, where=None):
    if np.ndim(mask) == 0:
        v = float(mask)
        if v > 0.008:
            if where is None:
                rgb += col * v
            else:
                rgb[where] += col * v
        return
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += mask[lit, None].astype(np.float32) * col


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Key structural index subsets for fast vectorized rendering
    front = z > 0.65
    top_front = np.flatnonzero((y > 0.88) & (z > 0.85))
    top_rails = np.flatnonzero((y > 0.88) & ~at.post)
    bot_rails = np.flatnonzero((y < -0.88) & ~at.post)
    front_posts = np.flatnonzero(at.post & front)
    back_posts = np.flatnonzero(at.post & ~front)
    all_posts = np.flatnonzero(at.post)
    front_all = np.flatnonzero(front)
    diag = np.flatnonzero(cube.diagonals)
    top_front_corners = np.flatnonzero(at.corner & (y > 0.5) & (z > 0.5))
    # Dragon boat prow/tail curling back onto the top side rails from the front corners
    dragon_horns = np.flatnonzero((y > 0.88) & (np.abs(x) > 0.88) & (z > 0.05) & (z <= 0.88))
    front_bot = np.flatnonzero((y < -0.88) & (z > 0.85))
    side_bot = np.flatnonzero((y < -0.88) & (np.abs(x) > 0.88) & (z > -0.25))

    # Distance from floor dish center (front-biased center of floor)
    dish_r = np.sqrt(np.square(x) + np.square(z - 0.35)).astype(np.float32)
    # Height 0 at floor, 1 at ceiling
    y01 = np.clip((y + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    # Distance along top front rail from -1 to +1
    tf_x = x[top_front].copy()
    # Front post heights (1 at top, 0 at bottom) and thin outer-strip mask for fine silk threads
    fp_y01 = y01[front_posts].copy()
    ap_y01 = y01[all_posts].copy()
    ap_front = front[all_posts].copy()
    fp_out = np.abs(x[front_posts]) + np.abs(z[front_posts])
    fp_thin = fp_out > (fp_out.max() - 0.08)

    return {
        "hero": Hero("voice", 310, 1100),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "y01": y01,
        "dish_r": dish_r,
        "front": front,
        "top_front": top_front,
        "tf_x": tf_x,
        "top_rails": top_rails,
        "bot_rails": bot_rails,
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "fp_thin": fp_thin,
        "back_posts": back_posts,
        "all_posts": all_posts,
        "ap_y01": ap_y01,
        "ap_front": ap_front,
        "front_all": front_all,
        "diag": diag,
        "tf_corners": top_front_corners,
        "dragon_horns": dragon_horns,
        "front_bot": front_bot,
        "side_bot": side_bot,
        # Dynamic state
        "coal": -0.92,       # x position of burning ember along top front rail
        "intact": np.ones(len(KNOTS), bool),
        "balls": [],         # [y_pos, vel, all_four_posts_bool, brightness]
        "rings": [],         # [radius, strength, climb_height]
        "clock": 0.0,
        "beat_n": 0,
        "began": 0,
        "kick": 9.0,
        "snap": 9.0,
        "flare": 0.0,
        "bass": 0.0,
        "note_y": 0.3,
        "note_side": 1,
        "swing": 0.0,
        "helix": 0.0,
        "drop_burst": 9.0,
    }


def drop_pair(st, all_four=False, strength=1.0):
    st["balls"] = st["balls"][-7:] + [[1.0, 0.55, all_four, strength]]


def strike_dish(st, strength=1.0, climb=0.55):
    st["rings"] = st["rings"][-5:] + [[0.0, strength, climb]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    burn_k = f.knob["burn"]
    chime_k = f.knob["chime"]

    if f.discontinuity:
        st["coal"] = -0.92
        st["intact"][:] = True
        st["balls"].clear()
        st["rings"].clear()
        st.update(kick=9.0, snap=9.0, flare=0.0, bass=0.0, drop_burst=9.0)

    alive = min(1.0, 3.5 * f.energy)
    raging = s.storm > 0.5 and s.drops > 0
    # Hold the build tight & dim in the last 8-12 beats before a drop so the drop opens >10% brighter
    near_drop = (not raging) and (s.togo < 12.0)
    build_squeeze = np.clip((s.togo - 1.5) / 10.5, 0.18, 1.0) if near_drop else 1.0
    quiet = s.calm > 4.0 and not raging

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["drop_burst"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if ear.beat:
        st["beat_n"] += 1

    if h.note:
        st["flare"] = 1.0
        st["note_y"] = -0.75 + 1.5 * h.pitch
        st["note_side"] = -st["note_side"]
    st["flare"] *= np.exp(-beats / 0.55)

    # --- Drop trigger: all remaining threads snap at once! ---
    if s.drop:
        st["began"] = ear.beats
        st["drop_burst"] = 0.0
        st["intact"][:] = False
        st["coal"] = 0.95
        # Staggered cascade of bronze balls plummeting down all four posts
        st["balls"] = [[0.96, 0.85, True, 1.25], [0.66, 1.05, True, 1.10]]
        strike_dish(st, strength=1.30, climb=0.95)

    if f.pad["snap"].pressed:
        drop_pair(st, all_four=raging, strength=1.15)
        st["flare"] = max(st["flare"], 0.85)

    if f.pad["gong"].held and (not st["rings"] or st["rings"][-1][0] > 0.95):
        strike_dish(st, strength=0.90, climb=0.68)

    # --- Advance the incense coal along the top front dragon boat ---
    if not raging:
        # Reset clock after a drop ends and we settle into a breakdown/verse
        if not st["intact"].any() and st["coal"] > 0.88:
            st["coal"] = -0.92
            st["intact"][:] = True
        speed = (0.012 if quiet else 0.028 * (0.4 + 0.6 * s.drive)) * burn_k
        if near_drop:
            speed *= 1.8
        st["coal"] += beats * speed * way
        if st["coal"] > 0.94:
            st["coal"] = -0.92
            st["intact"][:] = True
        elif st["coal"] < -0.94:
            st["coal"] = 0.92
            st["intact"][:] = True

        # Burn through any knot the coal passes
        for idx, kx in enumerate(KNOTS):
            if st["intact"][idx] and ((way >= 0 and st["coal"] >= kx) or (way < 0 and st["coal"] <= kx)):
                st["intact"][idx] = False
                drop_pair(st, all_four=False, strength=1.05)

        # In driving intro/verse, also drop a ball pair every 4 beats (or on vocal note in calm)
        if ear.beat and s.drive > 0.45 and not near_drop and st["beat_n"] % 4 == 0:
            drop_pair(st, all_four=False, strength=0.95)
        elif h.note and quiet and len(st["balls"]) < 2:
            drop_pair(st, all_four=False, strength=0.85)
    else:
        # In the storm: crisp bronze weight drops every 2 beats
        if ear.beat and st["beat_n"] % 2 == 0 and len(st["balls"]) < 3:
            drop_pair(st, all_four=(st["beat_n"] % 4 == 0), strength=1.05)

    # --- Physics for falling bronze balls -> strike the floor dish ---
    next_balls = []
    for ball in st["balls"]:
        ball[1] += beats * (1.85 if raging else 1.35)
        ball[0] -= beats * ball[1]
        if ball[0] <= 0.0:
            strike_dish(st, strength=ball[3], climb=0.88 if raging else 0.46)
        else:
            next_balls.append(ball)
    st["balls"] = next_balls

    # Kick strikes in loud sections also ring the bronze dish
    if ear.kick and s.drive > 0.45 and not near_drop and len(st["rings"]) < 3:
        strike_dish(st, strength=(0.90 if raging else 0.65) * (0.6 + 0.4 * ear.thump),
                    climb=0.85 if raging else 0.40)

    # =========================================================================
    # 1. THE DRAGON BOAT & INCENSE COAL (Top Front Rail — always anchored here)
    # =========================================================================
    tf = st["top_front"]
    tfx = st["tf_x"]
    coal_x = st["coal"]
    if not raging:
        # Unburnt lacquer incense ahead, dark smoldering ash behind
        ahead = tfx >= coal_x if way >= 0 else tfx <= coal_x
        boat = np.where(ahead, 0.48, 0.16) * (0.55 + 0.45 * build_squeeze) * alive
        ends = np.clip((np.abs(tfx) - 0.78) * 5.0, 0.0, 1.0)
        add(rgb, c["ash"], boat + 0.40 * ends * alive * build_squeeze, tf)
        # Curled dragon head & tail extending slightly back along the top side rails
        dh = st["dragon_horns"]
        curl = np.clip((st["z"][dh] - 0.08) / 0.75, 0.0, 1.0) * (0.38 + 0.25 * st["flare"]) * build_squeeze * alive
        add(rgb, c["ash"], curl, dh)
        # Subtle resting porcelain dish rim along the front floor rail so the basin is always visible
        fb = st["front_bot"]
        dish_idle = (0.16 + 0.18 * (0.5 + 0.5 * np.cos(np.pi * st["x"][fb]))) * build_squeeze * alive
        add(rgb, c["chime"], dish_idle * 0.55, fb)
        add(rgb, c["ash"], dish_idle * 0.65, fb)
        # Remaining intact bronze thread knots along the boat
        knots_m = np.zeros_like(tfx)
        for idx, kx in enumerate(KNOTS):
            if st["intact"][idx]:
                knots_m = np.maximum(knots_m, np.clip(1.0 - np.abs(tfx - kx) / 0.060, 0.0, 1.0))
        add(rgb, c["bronze"], knots_m * (0.95 + 0.25 * ear.thump) * alive, tf)
        # Hanging thin silk thread (single outer strip) & solid bronze weight bead on front posts
        rem = int(st["intact"].sum())
        if rem > 0:
            fp_y = st["fp_y01"]
            hang_low = 0.42 + 0.07 * (6 - rem)
            thread = st["fp_thin"] * (fp_y > hang_low + 0.04) * 0.48 * build_squeeze
            bead = np.clip(1.0 - np.abs(fp_y - hang_low) / 0.075, 0.0, 1.0) * (0.95 + 0.25 * st["flare"])
            add(rgb, c["bronze"], (thread + bead) * alive, st["front_posts"])
        # The glowing ember coal itself
        d_coal = np.abs(tfx - coal_x)
        ember = np.clip(1.0 - d_coal / (0.11 + 0.06 * st["flare"]), 0.0, 1.0)
        core = np.clip(1.0 - d_coal / (0.045 + 0.025 * st["flare"]), 0.0, 1.0)
        add(rgb, c["coal"], ember * (1.15 + 0.40 * st["flare"]) * alive, tf)
        add(rgb, c["chime"], core * (0.45 + 0.55 * st["flare"]) * alive, tf)
    else:
        # In the drop: crimson dragon spine pulses with clear dark cuts along top front rail
        wave = np.sin(5.5 * tfx - 4.2 * st["clock"])
        add(rgb, c["coal"], np.clip(wave * 1.4, 0.0, 1.0) * 1.05 * alive, tf)
        add(rgb, c["bronze"], np.clip(-wave * 1.3 - 0.35, 0.0, 1.0) * 0.90 * alive, tf)

    # =========================================================================
    # 2. FALLING BRONZE WEIGHTS (down front posts, or all 4 posts in drop)
    # =========================================================================
    for by, bvel, all_four, bstr in st["balls"]:
        if all_four:
            posts_i, py = st["all_posts"], st["ap_y01"]
            weight = np.where(st["ap_front"], 1.05, 0.75)
        else:
            posts_i, py = st["front_posts"], st["fp_y01"]
            weight = 1.0
        gap = py - by  # positive above the ball (its trail)
        head = np.clip(1.0 - np.abs(gap) / 0.072, 0.0, 1.0)
        tail = np.clip(1.0 - gap / 0.20, 0.0, 1.0) * (gap > 0.0) * 0.42
        add(rgb, c["bronze"], (head + tail) * bstr * weight * alive, posts_i)
        add(rgb, c["chime"], (head ** 2) * 0.45 * bstr * weight * alive, posts_i)

    # =========================================================================
    # 3. PORCELAIN DISH CHIME RINGS (floor + climbing up posts)
    # =========================================================================
    next_rings = []
    max_r = 2.55 if raging else 1.85
    ring_speed = 2.65 if raging else 1.85
    for r_now, r_str, r_climb in st["rings"]:
        r_now += beats * ring_speed
        if r_now < max_r:
            next_rings.append([r_now, r_str, r_climb])
            fade = np.clip(1.0 - r_now / max_r, 0.0, 1.0) ** 0.85 * r_str * chime_k * alive * build_squeeze
            # Crisp narrow chime ring across floor rails
            br = st["bot_rails"]
            w_floor = 0.16 * chime_k if raging else 0.13 * chime_k
            ring_f = np.clip(1.0 - np.abs(st["dish_r"][br] - r_now) / w_floor, 0.0, 1.0)
            front_boost = np.where(st["z"][br] > 0.5, 1.15, 0.65 if raging else 0.35)
            add(rgb, c["chime"], ring_f * fade * front_boost, br)
            # Once the ring reaches the posts, it climbs cleanly with sharp edges
            if r_now > 0.90:
                climb_y = (r_now - 0.90) * 0.72
                if climb_y < r_climb:
                    ap = st["all_posts"]
                    ring_p = np.clip(1.0 - np.abs(st["ap_y01"] - climb_y) / (0.095 * chime_k), 0.0, 1.0)
                    p_boost = np.where(st["ap_front"], 1.10, 0.65 if raging else 0.0)
                    add(rgb, c["chime"], ring_p * fade * p_boost * 0.92, ap)
    st["rings"] = next_rings

    # =========================================================================
    # 4. DRIVING BEAT LAYERS (non-drop driving verses/intros — crisp, dark gaps)
    # =========================================================================
    if not raging and s.drive > 0.35:
        go = s.drive * alive * build_squeeze
        # Bass weight glows along bottom front dish rim only (front face focus)
        br = st["bot_rails"]
        dish_glow = (st["z"][br] > 0.75) * (0.28 + 0.45 * st["bass"])
        add(rgb, c["ash"], dish_glow * go, br)
        # Kick hammers a crisp bronze notch up the two front posts and pulses the side dish rims
        if st["kick"] < 0.78:
            kf = np.clip(1.0 - st["kick"] / 0.78, 0.0, 1.0)
            reach = 0.08 + 0.46 * (1.0 - kf)
            bar = np.clip(1.0 - np.abs(st["fp_y01"] - reach) / 0.13, 0.0, 1.0)
            add(rgb, c["bronze"], bar * kf * go * 0.95, st["front_posts"])
            add(rgb, c["ash"], (0.35 + 0.40 * st["bass"]) * kf * go, st["side_bot"])
        # Snare / clap snaps hot lacquer-orange at the front top dragon corners
        if st["snap"] < 0.55:
            sf = np.clip(1.0 - st["snap"] / 0.55, 0.0, 1.0)
            add(rgb, c["smoke"], sf * go * 0.92, st["tf_corners"])
        # Hi-hat sparks drift sparsely along top front rail
        hat = ((st["at"].grain[tf] + 0.29 * int(st["clock"] * 4)) % 1.0) < (0.07 * ear.air * go)
        add(rgb, c["smoke"], hat.astype(np.float32) * 0.80 * go, tf)

    # =========================================================================
    # 5. THE DROP / CHORUS (wide & dramatic, but crisp with clear dark truss)
    # =========================================================================
    if raging:
        count = ear.beats - st["began"]
        block8 = (count // 8) % 2
        act = (s.scene + max(0, s.drops - 1)) % 4
        pwr = alive * min(1.0, 0.75 + 0.45 * s.storm)

        # Initial 2-beat impact: sharp crimson-bronze snap downward + rising chime rim (NOT a full wash)
        if st["drop_burst"] < 2.2:
            bf = np.clip(1.0 - st["drop_burst"] / 2.2, 0.0, 1.0)
            wave_y = 0.95 - 0.92 * st["drop_burst"]
            rim_down = np.clip(1.0 - np.abs(st["y"] - wave_y) / 0.20, 0.0, 1.0)
            rim_up = np.clip(1.0 - np.abs(st["y"] + wave_y) / 0.16, 0.0, 1.0)
            rgb *= (1.0 - 0.65 * np.maximum(rim_down, rim_up) * bf)[:, None]
            add(rgb, c["coal"], rim_down * bf * 1.20)
            add(rgb, c["chime"], rim_up * bf * 1.15)

        # Scene-specific geometric motion (clear dark spaces between bold shapes)
        if act == 0:
            # Scene 0: Complextro Gong Pistons — sharp crimson & bronze bands climb/drop with wide black gaps
            st["swing"] += beats * way * (1.25 if block8 else -1.25)
            phase = (st["y"] * 1.35 - st["swing"] * 0.65) % 1.0
            band = (phase < 0.20).astype(np.float32)
            rim = (np.abs(phase - 0.20) < 0.045).astype(np.float32)
            front_w = np.where(st["front"], 1.10, 0.55)
            add(rgb, c["coal"], band * front_w * (0.62 + 0.45 * st["bass"]) * pwr)
            add(rgb, c["bronze"], rim * front_w * (0.85 + 0.35 * ear.thump) * pwr)
        elif act == 1:
            # Scene 1: Swinging Bronze Bell Plane — crisp tilted 3D slab swings like a pendulum
            st["swing"] += beats * way * 0.95
            tilt = 0.85 * np.sin(st["swing"] * np.pi / 4.0) * (-1.0 if block8 else 1.0)
            q = turned(st["xyz"], yaw=0.25 * np.cos(st["swing"] * 0.4), pitch=tilt, roll=0.35 * np.sin(st["swing"] * 0.5))
            bell_skin = skin(slab(q, 0.20 + 0.10 * st["bass"]), 0.09)
            bell_core = inside(slab(q, 0.12 + 0.08 * ear.thump), 0.025)
            add(rgb, c["coal"], bell_core * pwr * 0.95)
            add(rgb, c["bronze"], bell_skin * pwr * 1.10)
        elif act == 2:
            # Scene 2: Shattered Seconds — crisp complextro quadrants alternating crimson & bronze bars
            step = int(st["clock"] * 2.0) % 4
            quad = (st["x"] > 0).astype(int) + 2 * (st["y"] > 0).astype(int)
            active_q = (quad == step) | (quad == ((step + 2) % 4))
            bars = ((st["y"] * 2.4 + st["x"] * 1.6 - st["clock"] * 0.8) % 1.0) < 0.30
            front_w = np.where(st["front"], 1.10, 0.55)
            add(rgb, c["bronze"], active_q * bars * front_w * pwr * 1.00)
            add(rgb, c["coal"], (~active_q) * bars * st["front"] * (0.45 + 0.55 * st["bass"]) * pwr)
        else:
            # Scene 3: Dragon Furnace — twin tight counter-rotating ember & bronze helices
            st["helix"] += beats * way * (0.85 if block8 else -0.85)
            ang = st["at"].around
            h1 = np.abs(((2.0 * ang + 0.85 * st["y"] - st["helix"]) % 1.0) - 0.5)
            h2 = np.abs(((2.0 * ang - 0.85 * st["y"] + st["helix"] * 0.75) % 1.0) - 0.5)
            arm1 = np.clip((0.11 + 0.055 * st["bass"] - h1) * 18.0, 0.0, 1.0)
            arm2 = np.clip((0.095 + 0.05 * ear.thump - h2) * 18.0, 0.0, 1.0)
            add(rgb, c["coal"], arm1 * pwr * 1.05)
            add(rgb, c["bronze"], arm2 * pwr * 0.95)
            add(rgb, c["chime"], arm1 * arm2 * pwr * 1.25)

        # Every drop kick: bold front floor dish rim + lower front post bronze shock
        if st["kick"] < 0.65:
            kf = np.clip(1.0 - st["kick"] / 0.65, 0.0, 1.0)
            br = st["bot_rails"]
            add(rgb, c["bronze"], (st["z"][br] > 0.65) * kf * pwr * 0.90, br)
            add(rgb, c["smoke"], (st["fp_y01"] < 0.36) * kf * pwr * 0.82, st["front_posts"])

        # Every drop snare: front diagonal corner braces snap in pale celadon chime
        if st["snap"] < 0.48:
            sf = np.clip(1.0 - st["snap"] / 0.48, 0.0, 1.0)
            dg = st["diag"]
            sel = (st["z"][dg] > 0.0) if (st["beat_n"] % 2 == 0) else (st["y"][dg] > 0.0)
            rgb[dg] *= (1.0 - 0.65 * sel * sf)[:, None]
            add(rgb, c["chime"], sel * sf * pwr * 1.05, dg)

    # =========================================================================
    # 6. DIM FOR BUILD BLACKOUT, THEN DRAW HERO ON TOP
    # =========================================================================
    rgb *= s.light

    # Hero: vocal / electro lead cuts a bright pale-chime & hot-coal arc on one front post at a time
    hero_pow = max(st["flare"], 0.60 * h.level * h.on) * s.hero_light * alive
    if hero_pow > 0.03:
        fp = st["front_posts"]
        side_m = (st["x"][fp] * st["note_side"]) > 0.0
        dy = np.abs(st["y"][fp] - st["note_y"])
        arc = np.clip(1.0 - dy / (0.20 + 0.10 * hero_pow), 0.0, 1.0) * side_m
        rgb[fp] *= (1.0 - 0.70 * arc * hero_pow)[:, None]
        add(rgb, c["chime"], arc * hero_pow * 1.15, fp)
        tfc = st["tf_corners"]
        c_side = (st["x"][tfc] * st["note_side"]) > 0.0
        add(rgb, c["coal"], c_side * hero_pow * 0.95, tfc)
