"""Tiresias hits two mating snakes with his stick and is a woman for seven years. In the intro and first verse,
a stiff navy line of a man marches across the crowd-facing front towards two braided copper snakes coiled on the
right front edge; his pale walking stick whacks them and the copper coils recoil apart. At the drop the stiff
line snaps into sweeping fuchsia S-curves and bold gold-and-black leopard rosettes, kicking a pearl-heeled boot
high over the top ring on the backbeat and strutting across the front face. By the final chorus the copper
snakes curl back along the lower front rail and she arches politely up and round them."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Man! I Feel Like A Woman!", "artist": "Shania Twain", "bpm": 125.0, "seconds": 233}
SWATCHES = {
    "navy": "#1a42ff",
    "copper": "#df6818",
    "fuchsia": "#ff1296",
    "gold": "#ffd22a",
    "pearl": "#fff0fa",
}
KNOBS = {
    "sass": Knob(1.0, 0.2, 1.8),
    "snakes": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "kick": Pad("fire", "fuchsia"),
    "whack": Pad("fire", "pearl"),
}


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

    front = z > 0.65
    front_idx = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    all_posts = np.flatnonzero(at.post)
    top_ring = np.flatnonzero((y > 0.88) & ~at.post)
    bot_ring = np.flatnonzero((y < -0.88) & ~at.post)
    front_top = np.flatnonzero((y > 0.88) & (z > 0.85))
    front_bot = np.flatnonzero((y < -0.88) & (z > 0.85))
    diag = np.flatnonzero(cube.diagonals)

    # Precompute leopard-print rosette pattern along the cube frame:
    # Gold rings surrounding crisp dark spot centers so the truss reads as bold leopard print
    rng = cube.rng
    # Deterministic rosette centers on the cube edges (dense enough on front face to read clearly as leopard print)
    centers = []
    for i in rng.permutation(cube.n):
        if len(centers) >= 34:
            break
        q = p[i]
        if all(np.linalg.norm(q - c0) > 0.39 for c0 in centers):
            centers.append(q)
    centers = np.asarray(centers, np.float32)
    d_spot = np.linalg.norm(p[:, None, :] - centers[None, :, :], axis=2).min(axis=1).astype(np.float32)
    # Dark inner pupil (d < 0.085), bold gold/amber rosette halo (0.085 < d < 0.22), dark gap outside
    leopard_ring = np.clip(1.0 - np.abs(d_spot - 0.145) / 0.082, 0.0, 1.0).astype(np.float32)
    leopard_hole = (d_spot < 0.088).astype(np.float32)

    # Top ring angle from front-left to front-right and around
    top_ang = np.arctan2(z[top_ring], x[top_ring]).astype(np.float32)

    return {
        "hero": Hero("voice", 400, 1200),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "front_idx": front_idx,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "top_ring": top_ring,
        "top_ang": top_ang,
        "bot_ring": bot_ring,
        "front_top": front_top,
        "front_bot": front_bot,
        "diag": diag,
        "leopard_ring": leopard_ring,
        "leopard_hole": leopard_hole,
        # Dynamic state
        "clock": 0.0,
        "beat_n": 0,
        "began": 0,
        "man_x": -0.78,
        "man_dir": 1.0,
        "whack": 9.0,
        "scatter": 0.0,
        "boot": 9.0,
        "boot_side": 1,
        "strut": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "flare": 0.0,
        "note_y": 0.2,
        "note_side": 1,
        "bass": 0.0,
        "transform": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    sass_k = f.knob["sass"]
    snake_k = f.knob["snakes"]

    if f.discontinuity:
        st.update(
            man_x=-0.78, man_dir=1.0, whack=9.0, scatter=0.0,
            boot=9.0, kick=9.0, snap=9.0, flare=0.0, bass=0.0, transform=9.0
        )

    alive = min(1.0, 3.5 * f.energy)
    raging = s.storm > 0.5 and s.drops > 0
    # Count choruses reached so far (using deck phrases if seeking mid-song, falling back to s.drops)
    choruses = s.drops
    if f.track and getattr(f.track, "phrases", None):
        el = getattr(f.track, "elapsed", None) or 0.0
        seen = sum(
            p.kind == "chorus" and (not n or f.track.phrases[n - 1].kind != "chorus")
            for n, p in enumerate(f.track.phrases) if p.time <= el
        )
        choruses = max(choruses, seen)
    woman = choruses > 0
    # Final chorus / later phrase: she meets the snakes again and steps politely round them
    last_chorus = raging and (choruses >= 3 or (choruses >= 2 and s.scene >= 1))
    near_drop = (not raging) and (s.togo < 10.0)
    build_hold = np.clip((s.togo - 1.0) / 9.0, 0.22, 1.0) if near_drop else 1.0

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["whack"] += beats
    st["boot"] += beats
    st["transform"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if ear.beat:
        st["beat_n"] += 1
        # Before transformation: Tiresias marches in stiff quantized steps toward the snakes
        if not woman:
            st["man_x"] += 0.24 * st["man_dir"] * way
            if st["man_x"] > 0.48:
                st["man_x"] = 0.48
                st["whack"] = 0.0
                st["scatter"] = 1.0
                st["man_dir"] = -1.0
            elif st["man_x"] < -0.82:
                st["man_x"] = -0.82
                st["man_dir"] = 1.0

    if h.note:
        st["flare"] = 1.0
        st["note_y"] = -0.65 + 1.35 * h.pitch
        st["note_side"] = -st["note_side"]
    st["flare"] *= np.exp(-beats / 0.55)
    st["scatter"] *= np.exp(-beats / 3.8)

    if s.drop:
        st["began"] = ear.beats
        st["transform"] = 0.0
        st["boot"] = 0.0
        st["boot_side"] = -st["boot_side"]
        if s.drops == 1:
            st["whack"] = 0.0
            st["scatter"] = 1.0

    if f.pad["whack"].pressed:
        st["whack"] = 0.0
        st["scatter"] = 1.0
    if f.pad["kick"].pressed:
        st["boot"] = 0.0
        st["boot_side"] = -st["boot_side"]

    # High-kicking boot over the top ring on backbeat / snare in chorus!
    if raging and (ear.snap or (ear.beat and st["beat_n"] % 4 == 2)) and st["boot"] > 1.2:
        st["boot"] = 0.0
        st["boot_side"] = -st["boot_side"]

    # =========================================================================
    # ACT 1: BEFORE FIRST DROP — Stiff Navy Man, Stick Whack & Mating Copper Snakes
    # =========================================================================
    if not woman:
        pwr = alive * build_hold * (0.65 + 0.35 * s.drive)
        # 1a. Stiff rigid vertical navy line of a man on the front face
        fi = st["front_idx"]
        fx, fy = st["x"][fi], st["y"][fi]
        man_dist = np.abs(fx - st["man_x"])
        stiff_line = np.clip(1.0 - man_dist / 0.22, 0.0, 1.0)
        # Keep him crisp and upright (a rigid column on the rails + nearest front post)
        add(rgb, c["navy"], stiff_line * (0.85 + 0.25 * ear.thump) * pwr, fi)
        # Left front post stands as his stern upright posture when he's on the left
        fp = st["front_posts"]
        post_man = np.clip(1.0 - np.abs(st["x"][fp] - st["man_x"]) / 0.95, 0.0, 1.0)
        # Quantized suit-button ticks along his stiff vertical post
        buttons = (((st["y"][fp] + 1.0) * 3.5) % 1.0) < 0.55
        add(rgb, c["navy"], post_man * (0.45 + 0.50 * buttons) * pwr, fp)

        # 1b. Two mating copper snakes coiled tightly around the right front post & lower front corner
        if snake_k > 0.02:
            coil_t = st["clock"] * (0.55 + 0.45 * snake_k)
            if st["scatter"] < 0.25:
                # Braided double helix on right front post + lower front rail
                right_fp = st["x"][fp] > 0.0
                yfp = st["y"][fp]
                s1 = np.clip(1.0 - np.abs(np.sin(yfp * 4.2 - coil_t * 2.2)) / 0.42, 0.0, 1.0)
                s2 = np.clip(1.0 - np.abs(np.cos(yfp * 4.2 - coil_t * 2.2)) / 0.42, 0.0, 1.0)
                add(rgb, c["copper"], right_fp * s1 * 1.05 * snake_k * pwr, fp)
                add(rgb, c["gold"], right_fp * s2 * 0.65 * snake_k * pwr, fp)
                # Coiled tails spilling onto the right half of the front bottom rail
                fb = st["front_bot"]
                tail = (st["x"][fb] > 0.05) * (0.5 + 0.5 * np.sin(st["x"][fb] * 7.5 - coil_t * 2.4))
                add(rgb, c["copper"], tail * 0.90 * snake_k * pwr, fb)
            else:
                # WHACKED! The two copper coils fly apart to opposite posts & upper/lower rails!
                sep = st["scatter"]
                ap = st["all_posts"]
                # Snake A flies left-back, Snake B flies right-front-high
                sa = (st["x"][ap] < 0.0) * np.clip(1.0 - np.abs(st["y"][ap] - (0.65 * sep - 0.2)) / 0.36, 0.0, 1.0)
                sb = (st["x"][ap] > 0.0) * np.clip(1.0 - np.abs(st["y"][ap] + (0.65 * sep - 0.2)) / 0.36, 0.0, 1.0)
                stripes = 0.5 + 0.5 * np.sin(st["y"][ap] * 8.0 - coil_t * 5.0)
                add(rgb, c["copper"], (sa + sb) * (0.55 + 0.55 * stripes) * snake_k * alive, ap)
                add(rgb, c["gold"], (sa + sb) * (stripes > 0.72) * 0.65 * snake_k * alive, ap)

        # 1c. Beat pulse in intro/verse (stomping floor bass line along front bottom rail)
        if s.drive > 0.35 and st["kick"] < 0.65:
            kf = np.clip(1.0 - st["kick"] / 0.65, 0.0, 1.0)
            fb = st["front_bot"]
            stomp = np.clip(1.0 - np.abs(st["x"][fb] - st["man_x"]) / 0.45, 0.0, 1.0)
            add(rgb, c["navy"], stomp * kf * pwr * 0.80, fb)

    # =========================================================================
    # ACT 2: AFTER FIRST DROP, IN CALM VERSES/BRIDGES — Slinky Fuchsia Sway (held back so next drop pops!)
    # =========================================================================
    elif not raging:
        pwr = alive * build_hold * (0.55 + 0.40 * s.drive)
        st["strut"] += beats * way * 0.65
        # Slinky single fuchsia hip-curve swaying along the front posts & front top/bottom rails
        fi = st["front_idx"]
        curve_x = 0.68 * sass_k * np.sin(st["y"][fi] * 2.1 - st["strut"] * 1.4)
        ribbon = np.clip(1.0 - np.abs(st["x"][fi] - curve_x) / 0.34, 0.0, 1.0)
        add(rgb, c["fuchsia"], ribbon * (0.72 + 0.30 * ear.thump) * pwr, fi)
        # Sparse leopard gold glints on the front posts pulsing with the beat
        fp = st["front_posts"]
        spots = st["leopard_ring"][fp] * (0.45 + 0.55 * st["bass"])
        add(rgb, c["gold"], spots * pwr * 0.75 * sass_k, fp)
        # Quiet shadow of copper snakes coiled low on the back/bottom edge
        if snake_k > 0.02 and not near_drop:
            fb = st["front_bot"]
            coils = (np.abs(st["x"][fb]) < 0.45) * (0.5 + 0.5 * np.sin(st["x"][fb] * 9.0 - st["clock"] * 1.8))
            add(rgb, c["copper"], coils * 0.45 * snake_k * pwr, fb)

    # =========================================================================
    # ACT 3: THE CHORUS / DROP — Fuchsia Curves, Leopard Spots, Boot Kick & Polite Step Round Snakes!
    # =========================================================================
    else:
        count = ear.beats - st["began"]
        block8 = (count // 8) % 2
        act = (s.scene + max(0, s.drops - 1)) % 3
        pwr = alive * min(1.0, 0.85 + 0.35 * s.storm)
        st["strut"] += beats * way * (1.25 if block8 else 1.05)

        # Drop transformation burst (first 2.5 beats): sweeping fuchsia & gold curve blooms outward from center
        if st["transform"] < 2.5:
            tf = np.clip(1.0 - st["transform"] / 2.5, 0.0, 1.0)
            rad = 0.25 + 1.15 * st["transform"]
            wave = np.clip(1.0 - np.abs(st["at"].radius * 1.73 - rad) / 0.34, 0.0, 1.0)
            add(rgb, c["fuchsia"], wave * tf * 1.20)
            add(rgb, c["gold"], wave * st["leopard_ring"] * tf * 1.10)

        if last_chorus:
            # --- FINAL CHORUS: Meets the copper snakes again on the front floor & steps politely round them! ---
            # 1. The two copper snakes peacefully coiled along the bottom front rail
            fb = st["front_bot"]
            sx = st["x"][fb]
            sn_zone = np.abs(sx) < 0.86
            s1 = np.clip(0.5 + 0.5 * np.sin(sx * 7.5 - st["clock"] * 2.2), 0.0, 1.0)
            s2 = np.clip(0.5 + 0.5 * np.cos(sx * 7.5 + st["clock"] * 1.6), 0.0, 1.0)
            add(rgb, c["copper"], sn_zone * (0.35 + 0.85 * s1) * snake_k * pwr, fb)
            add(rgb, c["gold"], sn_zone * (s2 > 0.58) * 0.72 * snake_k * pwr, fb)

            # 2. She arches gracefully UP and OVER the snakes (high fuchsia & leopard arch on upper posts + top ring + sides)
            arch_mask = (st["y"] > -0.58) | (st["z"] < 0.25)
            sway = 0.78 * np.sin(st["y"] * 2.3 - st["strut"] * 1.75 * (1 if not block8 else -1))
            curve = np.clip(1.0 - np.abs(st["x"] - sway) / (0.45 * sass_k), 0.0, 1.0)
            front_w = np.where(st["front"], 1.15, 0.68)
            add(rgb, c["fuchsia"], arch_mask * curve * front_w * (0.78 + 0.32 * ear.thump) * pwr)
            # Bold leopard spots across upper/side truss (politely leaving the front-floor snake zone clear!)
            leo = st["leopard_ring"] * arch_mask * (0.72 + 0.50 * st["bass"]) * sass_k
            add(rgb, c["gold"], leo * front_w * pwr * 1.05)
            # Carve dark pupils inside every leopard rosette so they stay crisp & never wash out
            rgb *= (1.0 - 0.78 * st["leopard_hole"] * arch_mask)[:, None]

        elif act == 0:
            # --- SCENE 0: THE STRUT — Sweeping Fuchsia S-Curves + Bold Leopard Rosettes on Front & Sides ---
            dir_s = -1.0 if block8 else 1.0
            sway_x = 0.85 * sass_k * np.sin(st["y"] * 2.35 - dir_s * st["strut"] * 1.75)
            # S-curve ribbon cuts across front face and echoes offset on the back face
            d_curve = np.abs(st["x"] - np.where(st["front"], sway_x, -sway_x))
            ribbon = np.clip(1.0 - d_curve / (0.36 + 0.14 * ear.thump), 0.0, 1.0)
            front_w = np.where(st["front"], 1.15, 0.55)
            add(rgb, c["fuchsia"], ribbon * front_w * pwr * 1.05)

            # Leopard-print gold rosettes bloom boldly on the front & side rails/posts
            leo_band = (np.sin(st["y"] * 1.8 + st["strut"] * 1.3) > -0.35) | (np.abs(st["y"]) > 0.85)
            leo = st["leopard_ring"] * leo_band * (0.72 + 0.52 * st["bass"]) * sass_k
            add(rgb, c["gold"], leo * np.where(st["front"], 1.15, 0.65) * pwr)
            rgb *= (1.0 - 0.80 * st["leopard_hole"] * leo_band)[:, None]

        elif act == 1:
            # --- SCENE 1: CATWALK SASH — Turning 3D Leopard-Print & Fuchsia Sash Slab ---
            yaw = st["strut"] * (0.65 if not block8 else -0.65)
            pitch = 0.55 * np.sin(st["strut"] * 0.85)
            q = turned(st["xyz"], yaw=yaw, pitch=pitch, roll=0.35 * np.cos(st["strut"] * 0.6))
            sash = inside(slab(q, 0.24 + 0.12 * ear.thump), 0.03)
            # Leopard print inside the sash + bright fuchsia hem along its outer edges!
            hem = np.clip(1.0 - np.abs(np.abs(q[:, 1]) - (0.24 + 0.12 * ear.thump)) / 0.085, 0.0, 1.0)
            add(rgb, c["gold"], sash * (0.35 + 0.85 * st["leopard_ring"]) * sass_k * pwr)
            rgb *= (1.0 - 0.80 * sash * st["leopard_hole"])[:, None]
            add(rgb, c["fuchsia"], hem * pwr * 1.15)
            # Strutting front-bottom floor steps on the kick
            fb = st["front_bot"]
            step_x = np.sin(st["strut"] * 1.5) * 0.72
            add(rgb, c["fuchsia"], np.clip(1.0 - np.abs(st["x"][fb] - step_x) / 0.38, 0.0, 1.0) * pwr * 0.90, fb)

        else:
            # --- SCENE 2: FULL CONFIDENCE — Counter-Swaying Twin Fuchsia Curves + Leopard Rings ---
            s_a = 0.82 * np.sin(st["y"] * 2.6 - st["strut"] * 2.0)
            s_b = 0.82 * np.sin(st["y"] * 2.6 + st["strut"] * 1.5)
            r_a = np.clip(1.0 - np.abs(st["x"] - s_a) / 0.26, 0.0, 1.0)
            r_b = np.clip(1.0 - np.abs(st["x"] - s_b) / 0.24, 0.0, 1.0)
            front_w = np.where(st["front"], 1.15, 0.62)
            add(rgb, c["fuchsia"], np.maximum(r_a, r_b * 0.75) * front_w * pwr * 1.05)
            # Leopard spots shimmer on top & bottom rings on the bass
            rings = np.concatenate((st["top_ring"], st["bot_ring"]))
            add(rgb, c["gold"], st["leopard_ring"][rings] * (0.55 + 0.65 * st["bass"]) * sass_k * pwr, rings)
            rgb[rings] *= (1.0 - 0.75 * st["leopard_hole"][rings])[:, None]

        # Kick stomp on lower front posts & corners in every chorus scene
        if st["kick"] < 0.60:
            kf = np.clip(1.0 - st["kick"] / 0.60, 0.0, 1.0)
            fp = st["front_posts"]
            add(rgb, c["fuchsia"], (st["y"][fp] < -0.15) * kf * pwr * 0.85, fp)
            dg = st["diag"]
            add(rgb, c["gold"], (st["z"][dg] > 0.0) * (st["y"][dg] < 0.0) * kf * pwr * 0.85, dg)

    # =========================================================================
    # SIGNATURE EVENTS: THE STICK WHACK & THE HIGH-KICKING BOOT OVER THE TOP RING
    # =========================================================================
    # 1. The stick whack (diagonal pearl-white flash across front face)
    if st["whack"] < 1.1:
        wf = np.clip(1.0 - st["whack"] / 1.1, 0.0, 1.0)
        fi = st["front_idx"]
        # Diagonal line from upper-left to lower-right (where the snakes were)
        stick = np.clip(1.0 - np.abs(st["x"][fi] + st["y"][fi] * 0.85 - 0.15) / 0.16, 0.0, 1.0)
        add(rgb, c["pearl"], stick * wf * 1.35 * alive, fi)

    # 2. The high-kicking boot sweeping up a front post and kicking OVER the top ring!
    if st["boot"] < 1.85:
        bp = st["boot"] / 1.85  # 0 -> 1
        bf = np.clip(1.0 - bp, 0.0, 1.0) ** 0.45 * alive
        side = st["boot_side"]
        if bp < 0.42:
            # Leg sweeps rapidly UP one front post
            u = bp / 0.42
            fp = st["front_posts"]
            on_side = (st["x"][fp] * side) > 0.0
            leg_y = -0.95 + 1.95 * u
            shin = np.clip(1.0 - np.abs(st["y"][fp] - leg_y) / 0.38, 0.0, 1.0) * on_side
            heel = np.clip(1.0 - np.abs(st["y"][fp] - (leg_y + 0.20)) / 0.13, 0.0, 1.0) * on_side
            add(rgb, c["fuchsia"], shin * bf * 1.25, fp)
            add(rgb, c["pearl"], heel * bf * 1.40, fp)
        else:
            # Boot arcs boldly OVER the top ring!
            u = (bp - 0.42) / 0.58
            tr = st["top_ring"]
            boot_x = side * (1.0 - 2.0 * u)
            arc = np.clip(1.0 - np.abs(st["x"][tr] - boot_x) / 0.44, 0.0, 1.0) * np.where(st["z"][tr] > 0.3, 1.20, 0.55)
            heel = np.clip(1.0 - np.abs(st["x"][tr] - (boot_x - side * 0.20)) / 0.16, 0.0, 1.0) * (st["z"][tr] > 0.3)
            rgb[tr] *= (1.0 - 0.70 * np.maximum(arc, heel) * bf)[:, None]
            add(rgb, c["fuchsia"], arc * bf * 1.30, tr)
            add(rgb, c["pearl"], heel * bf * 1.45, tr)

    # =========================================================================
    # DIM FOR BUILD BLACKOUT, THEN SHANIA'S VOCAL HERO ON TOP
    # =========================================================================
    rgb *= s.light

    hero_pow = max(st["flare"], 0.65 * h.level * h.on) * s.hero_light * alive
    if hero_pow > 0.03:
        fp = st["front_posts"]
        side_m = (st["x"][fp] * st["note_side"]) > 0.0
        dy = np.abs(st["y"][fp] - st["note_y"])
        vox = np.clip(1.0 - dy / (0.22 + 0.10 * hero_pow), 0.0, 1.0) * side_m
        rgb[fp] *= (1.0 - 0.65 * vox * hero_pow)[:, None]
        accent = c["fuchsia"] if woman else c["navy"]
        add(rgb, accent, vox * hero_pow * 0.85, fp)
        add(rgb, c["pearl"], (vox ** 1.8) * hero_pow * 1.15, fp)
