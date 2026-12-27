"""A very big bun: two fluffy toasted-gold domes frame the front of the cube, top and bottom, with crisp
cream sesame seeds across the crown. As a build rolls in, the top lid slowly lifts away into a thin rim,
exposing one tiny brown coin-sized patty dead centre on the front bottom rail that squeaks and glints on
every stab before the lid slams shut, offended.

The drop stacks the burger properly in crisp layers with clear dark seams between them: toasted bottom bun,
thick sizzling beef slab, melted orange cheddar slice, second beef slab, and sesame crown, while glossy red
ketchup jets shoot out of all four sides on the drop and every snare. Later scenes chomp the bun down to
squeeze the sauce out, flip the sizzling patties through the frame, and pile a triple-stack on later drops."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Where's the Beef? - Original Mix",
    "artist": "Stanton Warriors",
    "bpm": 128.0,
    "seconds": 272,
}
SWATCHES = {
    "bun": "#e88a18",
    "crust": "#9e3e08",
    "sesame": "#fff4d0",
    "beef": "#b8360e",
    "cheese": "#ff9200",
    "ketchup": "#ff100c",
}
KNOBS = {
    "stack": Knob(1.0, 0.4, 1.5),
    "sauce": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "squirt": Pad("fire", "ketchup"),
    "chomp": Pad("hold", "bun"),
}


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
    posts = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails)
    front_top = np.flatnonzero(cube.rails & (y > 0.7) & (z > 0.7))
    front_bot = np.flatnonzero(cube.rails & (y < -0.7) & (z > 0.7))
    front_posts = np.flatnonzero(cube.posts & (z > 0.5))
    side_top = np.flatnonzero(cube.rails & (y > 0.7) & (np.abs(x) > 0.7))
    side_bot = np.flatnonzero(cube.rails & (y < -0.7) & (np.abs(x) > 0.7))
    top_corners_front = np.flatnonzero(cube.corners & (y > 0.5) & (z > 0.5))
    bot_corners_front = np.flatnonzero(cube.corners & (y < -0.5) & (z > 0.5))

    # Outer strips on the truss give crisp architectural lines instead of washing every bar
    ax = np.abs(x)
    ay = np.abs(y)
    az = np.abs(z)
    outer_face = (az > 0.94) | (ay > 0.94)

    # Crisp sesame seed spots strictly on the front top rail and upper front corners/posts
    rng = cube.rng
    seed_pts = []
    crown = np.flatnonzero((y > 0.65) & (z > 0.65))
    for i in rng.permutation(crown):
        if all(np.linalg.norm(p[i] - q) > 0.24 for q in seed_pts):
            seed_pts.append(p[i])
        if len(seed_pts) == 16:
            break
    if seed_pts:
        seed_d = np.min(
            np.stack([np.linalg.norm(p - q, axis=1) for q in seed_pts]), axis=0
        ).astype(np.float32)
    else:
        seed_d = np.full(cube.n, 9.0, np.float32)
    sesame_idx = np.flatnonzero(seed_d < 0.068)
    sesame_shape = np.clip((0.068 - seed_d[sesame_idx]) * 28.0, 0.0, 1.0).astype(np.float32)

    # Tiny coin-sized brown patty dead centre on the front bottom rail
    coin_idx = np.flatnonzero(cube.rails & (z > 0.75) & (y < -0.75) & (ax < 0.22))
    coin_core = np.clip((0.18 - ax[coin_idx]) * 14.0, 0.0, 1.0).astype(np.float32)

    # Distance from each post along the connected horizontal rails (0 at corners, 1 at rail centre)
    rail_from_corner = (1.0 - np.where(ax < az, ax, az)).astype(np.float32)
    # Distance from middle seam along posts (0 at y=0, 1 at corners) then out along rails (1..2)
    seam_dist = np.where(cube.posts, ay, 1.0 + rail_from_corner).astype(np.float32)

    # Front-focused bun dome mask: front face + front half of side rails, keeping back crisp dark
    front_arc = np.clip((z + 0.15) * 1.4, 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("stab", 340, 1100),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "posts": posts,
        "rails": rails,
        "front_top": front_top,
        "front_bot": front_bot,
        "front_posts": front_posts,
        "side_top": side_top,
        "side_bot": side_bot,
        "top_corners_front": top_corners_front,
        "bot_corners_front": bot_corners_front,
        "outer_face": outer_face,
        "sesame_idx": sesame_idx,
        "sesame_shape": sesame_shape,
        "coin_idx": coin_idx,
        "coin_core": coin_core,
        "seam_dist": seam_dist,
        "front_arc": front_arc,
        "clock": 0.0,
        "lift": 0.0,
        "squeak": 0.0,
        "slam": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "bass": 0.0,
        "squirts": [],
        "squirt_cd": 9.0,
        "flip": 0.0,
        "chomp": 0.0,
        "stack_in": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["squirts"].clear()
        st.update(lift=0.0, squeak=0.0, slam=0.0, kick=9.0, snare=9.0, bass=0.0, flip=0.0, chomp=0.0, stack_in=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = min(1.0, 0.16 + 3.2 * f.energy)
    stack_k = f.knob["stack"]
    sauce_k = f.knob["sauce"]

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["squirt_cd"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    chomp_goal = 1.0 if f.pad["chomp"].held else 0.0
    st["chomp"] += (chomp_goal - st["chomp"]) * (1.0 - np.exp(-beats / 0.18))

    def add_squirt(strength=1.0, y0=0.0, all_sides=True):
        if st["squirt_cd"] < 0.42 and strength < 1.15:
            return
        st["squirt_cd"] = 0.0
        st["squirts"] = st["squirts"][-2:] + [[0.0, strength, y0, all_sides]]

    if f.pad["squirt"].pressed:
        add_squirt(1.2, 0.0, True)

    raging = (s.storm > 0.36 and s.calm < 6.0 and s.drops > 0) or (s.since < 28 and s.drops > 0)
    # Hold the build tight whenever a chorus is approaching (up to 18 beats before drop!)
    approaching = (not raging) and (s.togo < 18.0)

    if s.drop:
        st["lift"] = 0.0
        st["slam"] = 0.0
        st["stack_in"] = 1.0
        add_squirt(1.35, 0.0, True)

    # When approaching a drop (even after a previous drop!), transition back to the lifting bun
    goal_stack = 0.0 if (s.togo < 16.0 and s.since > 18.0) else (1.0 if raging else 0.0)
    st["stack_in"] += (goal_stack - st["stack_in"]) * (
        1.0 - np.exp(-beats / (0.16 if goal_stack > st["stack_in"] else 0.9))
    )

    if h.note:
        st["squeak"] = 1.0
        if goal_stack > 0.5 and sauce_k > 0.05:
            add_squirt(0.85, 0.30 * (h.pitch - 0.5), False)
    st["squeak"] *= np.exp(-beats / 0.38)

    if ear.snap and s.drive > 0.35 and goal_stack > 0.5 and sauce_k > 0.05:
        add_squirt(1.05, 0.0, True)

    x, y, z = st["x"], st["y"], st["z"]
    posts = st["posts"]
    yp, zp = y[posts], z[posts]

    # =========================================================================
    # MODE 1: THE BIG BUN + TINY SQUEAKING COIN (front-focused, crisp dark!)
    # =========================================================================
    bun_vis = 1.0 - st["stack_in"]
    if bun_vis > 0.02:
        pre_slam = (s.togo < 2.4) and (s.togo > 0.0)
        if pre_slam:
            target_lift = 0.0
            st["slam"] = min(1.0, (2.4 - s.togo) / 1.4)
        elif s.togo < 20.0:
            prog = np.clip((20.0 - s.togo) / 17.0, 0.0, 1.0)
            target_lift = 0.25 + 0.72 * prog
            st["slam"] = 0.0
        elif s.calm > 2.0:
            target_lift = 0.58 + 0.16 * np.sin(st["clock"] * 0.45)
            st["slam"] = 0.0
        else:
            target_lift = 0.22 + 0.18 * st["squeak"]
            st["slam"] = 0.0

        st["lift"] += (target_lift - st["lift"]) * (1.0 - np.exp(-beats / (0.12 if pre_slam else 0.65)))
        lift = max(0.0, st["lift"] - 0.55 * st["chomp"])

        # Hold build brightness low and narrow in the final 16 beats so drop jumps > +60% brighter
        build_scale = 1.0
        if s.togo < 16.0:
            build_scale = float(np.clip(0.32 + 0.68 * (s.togo / 16.0), 0.28, 1.0))
        if pre_slam:
            build_scale *= 0.40

        bounce = 0.14 * ear.thump * s.drive
        # Top dome only on the front arch (front top rail + upper front posts + front top corners)
        top_cut = 0.48 + 0.44 * lift - bounce * 0.45 - 0.20 * st["chomp"]
        # Bottom bun sits low on front bottom rail + lower tips of front posts
        bot_cut = -0.72 - 0.20 * lift + bounce * 0.28 + 0.16 * st["chomp"]

        # Arched front dome: ONLY lights front face (z > 0.58) + outer strips
        front_bun = (z > 0.58) & (st["outer_face"] | (z > 0.88))
        arch = 0.09 * np.abs(x)
        top_dome = front_bun & (y > top_cut - arch)
        # Keep the middle of the front bottom rail dark around the tiny coin
        bot_dome = (z > 0.66) & (y < bot_cut + arch * 0.4) & ~((y < -0.78) & (np.abs(x) < 0.24))

        w_bun = bun_vis * alive * build_scale
        # Rich toasted gold (never clips to white!)
        paint(rgb, c["bun"], top_dome.astype(np.float32) * (0.62 + 0.22 * ear.thump * s.drive) * w_bun)
        # Toasted dark-amber crust band along the bottom edge of the lifted top bun
        crust_top = (z > 0.55) & (np.abs(y - (top_cut - arch)) < 0.09)
        blend(rgb, c["crust"], crust_top.astype(np.float32) * (0.75 + 0.25 * st["slam"]) * w_bun)
        paint(rgb, c["bun"], bot_dome.astype(np.float32) * (0.50 + 0.20 * st["bass"] * s.drive) * w_bun)

        # Crisp cream sesame dots scattered on the front top bun dome
        s_idx = st["sesame_idx"]
        s_on = (y[s_idx] > top_cut - 0.06).astype(np.float32)
        twinkle = 0.70 + 0.30 * np.sin(st["clock"] * 2.2 + st["at"].grain[s_idx] * 18.0) + 0.35 * ear.air * s.drive
        blend(rgb, c["sesame"], st["sesame_shape"] * s_on * np.clip(twinkle, 0.0, 1.0) * w_bun, s_idx)

        # When drums are running outside storm (and not in final pre-drop build), keep kick/snare punchy!
        if s.drive > 0.38 and not approaching:
            if st["kick"] < 0.65:
                k_y = -0.95 + 2.7 * st["kick"]
                k_ring = np.clip((0.15 - np.abs(yp - k_y)) * 12.0, 0.0, 1.0) * (1.0 - st["kick"] / 0.65)
                paint(rgb, c["cheese"], k_ring * 0.85 * s.drive * w_bun * (zp > 0.0), posts)
            if st["snare"] < 0.45:
                # Crisp crust-orange accents on side top rails on snare
                sw = (1.0 - st["snare"] / 0.45) * 0.55 * s.drive * w_bun
                paint(rgb, c["crust"], np.full(len(st["side_top"]), sw, np.float32), st["side_top"])

        # --- THE TINY COIN PATTY (front bottom centre, squeaks on hero!) ---
        reveal = np.clip((lift - 0.06) * 2.8, 0.35, 1.0) * (1.0 - st["slam"]) * bun_vis
        if reveal > 0.04:
            sq = st["squeak"]
            c_idx = st["coin_idx"]
            blend(rgb, c["beef"], st["coin_core"] * min(1.0, (0.85 + 0.35 * sq) * reveal * alive), c_idx)
            if sq > 0.08:
                blend(rgb, c["sesame"], st["coin_core"] * sq * 0.95 * reveal * alive, c_idx)
                # Little squeak ripple hopping up the dark middle of the two front posts!
                sq_y = -0.35 + 0.72 * (1.0 - sq)
                sq_ring = np.clip((0.09 - np.abs(y[st["front_posts"]] - sq_y)) * 18.0, 0.0, 1.0) * sq
                paint(rgb, c["sesame"], sq_ring * 0.95 * reveal * alive, st["front_posts"])

    # =========================================================================
    # MODE 2: THE DROP — PROPER STACKED CHEESEBURGER + KETCHUP OUT ALL 4 SIDES
    # =========================================================================
    stk = st["stack_in"]
    if stk > 0.02:
        act = s.scene % 4
        second = s.drops >= 2
        chomp_amt = st["chomp"] * 0.34
        if act == 1:
            chomp_amt += 0.22 * (0.5 - 0.5 * np.cos(np.pi * (st["clock"] % 2.0)))

        if act == 2:
            st["flip"] += beats * 0.5

        k_punch = float(np.exp(-st["kick"] / 0.26))
        b_swell = st["bass"]
        thick = stack_k * (1.0 - 0.20 * chomp_amt)

        # Front top bun crown & front bottom bun heel (focused on front rails + front corner faces,
        # leaving back rails dark for crisp 35-48% drop lit share!)
        w_stk = stk * alive
        bun_top_m = (z > 0.65) & (y > 0.88 - 0.10 * chomp_amt)
        bun_bot_m = (z > 0.65) & (y < -0.88 + 0.10 * chomp_amt)

        paint(rgb, c["bun"], bun_top_m.astype(np.float32) * (0.82 + 0.22 * k_punch) * w_stk)
        paint(rgb, c["bun"], bun_bot_m.astype(np.float32) * (0.72 + 0.22 * b_swell) * w_stk)

        # Crisp cream sesame seeds popping on the front top bun crown
        s_idx = st["sesame_idx"]
        s_top = (y[s_idx] > 0.82).astype(np.float32)
        s_pop = np.clip((0.80 + 0.45 * ear.air + 0.30 * k_punch) * w_stk, 0.0, 1.0)
        blend(rgb, c["sesame"], st["sesame_shape"] * s_top * s_pop, s_idx)

        # --- STACKED LAYERS ON ALL 4 POSTS (brightest on front, clean silhouette on back!) ---
        triple = second and (act == 3)
        if triple:
            p_half = 0.125 * thick * (1.0 + 0.24 * k_punch)
            beef_m = np.maximum(
                np.maximum(
                    np.clip((p_half - np.abs(yp + 0.58)) * 24.0, 0.0, 1.0),
                    np.clip((p_half - np.abs(yp)) * 24.0, 0.0, 1.0),
                ),
                np.clip((p_half - np.abs(yp - 0.58)) * 24.0, 0.0, 1.0),
            )
            c_half = 0.08 * thick * (1.0 + 0.35 * b_swell + 0.25 * st["squeak"])
            cheese_m = np.maximum(
                np.clip((c_half - np.abs(yp + 0.29)) * 26.0, 0.0, 1.0),
                np.clip((c_half - np.abs(yp - 0.29)) * 26.0, 0.0, 1.0),
            )
        else:
            sep = 0.50 * (1.0 - 0.22 * chomp_amt)
            y_lo = -sep * np.cos(np.pi * st["flip"]) if act == 2 else -sep
            y_hi = sep * np.cos(np.pi * st["flip"]) if act == 2 else sep
            p_half = 0.185 * thick * (1.0 + 0.24 * k_punch)
            beef_m = np.maximum(
                np.clip((p_half - np.abs(yp - y_lo)) * 20.0, 0.0, 1.0),
                np.clip((p_half - np.abs(yp - y_hi)) * 20.0, 0.0, 1.0),
            )
            drip = (0.07 + 0.16 * b_swell + 0.12 * st["squeak"]) * sauce_k * (zp > 0.0)
            c_hi = 0.125 * thick * (1.0 + 0.20 * b_swell)
            c_lo = -(0.125 * thick + drip)
            cheese_m = np.clip((yp - c_lo) * 22.0, 0.0, 1.0) * np.clip((c_hi - yp) * 22.0, 0.0, 1.0)

        # Grill sear texture on the beef slabs
        sear = 0.74 + 0.26 * (np.sin(yp * 28.0 + st["clock"] * 2.5) > -0.25)
        pw = w_stk * np.where(zp > 0.0, 1.15, 0.72)
        paint(rgb, c["beef"], beef_m * sear * (0.95 + 0.40 * k_punch) * pw, posts)
        # Melted vivid orange cheddar pops cleanly between the dark seams
        blend(rgb, c["cheese"], np.clip(cheese_m * (0.95 + 0.35 * b_swell + 0.35 * st["squeak"]) * pw, 0.0, 1.0), posts)

        # Big drop arrival flare: melted cheddar & beef hit front corners on the drop!
        if s.since < 3.5:
            drop_hit = float(np.clip(1.0 - s.since / 3.5, 0.0, 1.0)) * w_stk
            blend(rgb, c["cheese"], np.full(len(st["top_corners_front"]), 0.75 * drop_hit, np.float32), st["top_corners_front"])
            blend(rgb, c["beef"], np.full(len(st["bot_corners_front"]), 0.75 * drop_hit, np.float32), st["bot_corners_front"])

    # =========================================================================
    # KETCHUP SHOOTING OUT OF ALL FOUR SIDES (crisp travelling jets, not wash!)
    # =========================================================================
    if st["squirts"] and sauce_k > 0.02:
        for jet in st["squirts"]:
            jet[0] += beats * 2.3
            age, strength, y0, all_sides = jet
            if age > 2.2:
                continue
            fade = float(np.clip(1.0 - age / 2.2, 0.0, 1.0)) * strength * sauce_k * alive
            reach = 0.25 + 1.05 * age
            side_mask = 1.0 if all_sides else np.where(z > 0.15, 1.0, 0.0)
            # Crisp narrow jet bolt travelling out from the middle seam along posts -> corners -> all 4 sides
            d = st["seam_dist"]
            bolt = np.clip((0.24 - np.abs(d - reach)) * 10.0, 0.0, 1.0)
            splat = bolt * fade * side_mask
            blend(rgb, c["ketchup"], np.clip(splat * 1.15, 0.0, 1.0))
        st["squirts"] = [j for j in st["squirts"] if j[0] < 2.2]

    rgb *= s.light
    if st["squeak"] > 0.15 and bun_vis > 0.2:
        c_idx = st["coin_idx"]
        blend(rgb, c["sesame"], st["coin_core"] * st["squeak"] * 0.85 * bun_vis * alive * s.hero_light, c_idx)
