"""A clay giant with four glowing letters on its brow: B, R, U, L burn sulphur white in four crisp blocks across
the front top edge. While all four are lit, two heavy mud-brown slabs of clay fist pound up and down the front
posts on every kick, kicking shock rings across the front floor rail while the electro bass swells the wet
terracotta mass. In each breakdown and build, letters are rubbed out one by one so the golem lurches wrong,
its fists twitching asynchronously and sagging low in the dark. At the drop a jagged white finger slashes
across the brow scratching all four letters back in and the giant stands straight up through the roof, pressing
kiln-warm clay shoulders across the top frame. Later acts march the four runes in dirty-electro blocks, twist
heavy clay shoulders through the cube, and awaken all four posts on the second drop.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "B.R.U.L.",
    "artist": "Noisia",
    "bpm": 128.0,
    "seconds": 420,
}
SWATCHES = {
    "clay": "#b86428",
    "mud": "#683516",
    "kiln": "#e48c38",
    "sulphur": "#e8ff94",
    "rune": "#98d824",
    "scratch": "#ffffff",
}
KNOBS = {
    "fists": Knob(1.0, 0.3, 1.8),
    "brow": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "scratch": Pad("fire", "scratch"),
    "erase": Pad("hold", "mud"),
}

# Four distinct letter zones along the front top edge (x in [-0.94, 0.94]): B, R, U, L
LETTER_CENTERS = (-0.68, -0.23, 0.23, 0.68)


def _add(rgb, tone, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Front top brow rail (where B, R, U, L burn)
    brow_idx = np.flatnonzero((y > 0.78) & (z > 0.72))
    bx = x[brow_idx].astype(np.float32)
    blane = at.lane[brow_idx].astype(np.float32)

    # Precompute 4 distinct glyph masks (B, R, U, L) with unmistakable dark gaps between them
    # and distinct internal stroke textures across the parallel truss strips!
    glyphs = []
    for k, cx in enumerate(LETTER_CENTERS):
        u = (bx - cx) / 0.16  # -1..1 inside each letter block
        in_box = np.abs(u) <= 1.0
        if k == 0:    # B: bold stem + two stacked loops (notched right edge)
            stroke = in_box & ((u < -0.35) | (np.abs(u) < 0.75) | (blane > 0.35))
        elif k == 1:  # R: stem + upper loop + diagonal leg
            stroke = in_box & ((u < -0.35) | (blane > 0.45) | ((u > 0.15) & (blane < 0.45)))
        elif k == 2:  # U: two outer uprights + bottom bar (hollow middle)
            stroke = in_box & ((np.abs(u) > 0.30) | (blane < 0.30))
        else:         # L: crisp left upright + base foot
            stroke = in_box & ((u < -0.20) | (blane < 0.34))
        glyphs.append((brow_idx[stroke], bx[stroke]))

    # Four posts (front-left, front-right, back-left, back-right)
    posts = []
    for sx, sz in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        idx = np.flatnonzero(at.post & (x * sx > 0.55) & (z * sz > 0.55))
        posts.append((idx, y[idx].astype(np.float32), sz > 0, sx > 0))

    # Rails & roof (for standing up through the roof!)
    front_floor = np.flatnonzero((y < -0.78) & (z > 0.72))
    side_floor = np.flatnonzero((y < -0.78) & (z <= 0.72) & (z > -0.40))
    roof_sides = np.flatnonzero((y > 0.78) & (z <= 0.72) & (z > -0.55))
    roof_back = np.flatnonzero((y > 0.78) & (z <= -0.55))
    front_all = np.flatnonzero(z > 0.72)

    # Precompute mirrored brow glyphs on front floor for 2nd drop Awakened Colossus
    ff_x = x[front_floor].astype(np.float32)
    floor_glyphs = [front_floor[np.abs(ff_x - cx) < 0.14] for cx in LETTER_CENTERS]

    # Front corners for snare claws
    front_corners = np.flatnonzero(at.corner & (z > 0.55))

    return {
        "hero": Hero("lead", 280, 700),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "brow_idx": brow_idx, "bx": bx,
        "glyphs": glyphs,
        "floor_glyphs": floor_glyphs,
        "posts": posts,
        "front_floor": front_floor, "ff_x": ff_x,
        "side_floor": side_floor,
        "roof_sides": roof_sides, "roof_back": roof_back,
        "front_all": front_all,
        "front_corners": front_corners,
        # dynamic state
        "clock": 0.0,
        "lit_letters": np.ones(4, np.float32),  # 1=burning, 0=rubbed out
        "letter_flare": np.zeros(4, np.float32),
        "fist_y": np.array([0.45, -0.55, 0.30, -0.40], np.float32),
        "fist_side": 0,          # alternates left/right pounding
        "stomp": 9.0,            # beats since last fist slam
        "snap": 9.0,
        "stand": 99.0,           # beats since drop (scratch + stand through roof)
        "risen": 0.0,            # 0=crouched/pounding, 1=stood up through the roof
        "bass": 0.0,
        "kick_env": 0.0,
        "hero_letter": 0,
        "hero_vein": 0.0,
        "scratch_cool": 9.0,
        "rub_count": 0,
        "was_calm": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    dt = f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    k_fists = f.knob["fists"]
    k_brow = f.knob["brow"]

    if f.discontinuity:
        st["lit_letters"][:] = 1.0
        st["letter_flare"][:] = 0.0
        st["fist_y"][:] = np.array([0.45, -0.55, 0.30, -0.40], np.float32)
        st.update(
            clock=0.0, stomp=9.0, snap=9.0, stand=99.0, risen=0.0,
            bass=0.0, kick_env=0.0, hero_vein=0.0, scratch_cool=9.0,
            rub_count=0, was_calm=False,
        )

    alive = min(1.0, 3.0 * f.energy + 0.05)
    st["clock"] += beats * way
    st["stomp"] += beats
    st["snap"] += beats
    st["stand"] += beats
    st["scratch_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    raging = s.storm > 0.50 and s.drops > 0
    erased_pad = f.pad["erase"].held
    # Pre-drop build or calm breakdown rubs out letters one by one!
    in_break = (not raging) and (s.calm > 3.0 or s.togo < 16.0 or s.drive < 0.45)
    if in_break and not st["was_calm"]:
        st["rub_count"] = min(3, st["rub_count"] + 1)
    st["was_calm"] = in_break

    # How many letters are rubbed out right now (0..4)
    if erased_pad:
        missing = 3
    elif raging:
        missing = 0
    elif s.togo < 16.0:
        # Progressively rub out 1 -> 2 -> 3 letters as the drop nears (holds the build down!)
        missing = 1 if s.togo > 11.0 else (2 if s.togo > 5.5 else 3)
    elif s.calm > 3.0 or s.drive < 0.45:
        missing = max(1, st["rub_count"])
    else:
        missing = 0

    # Smoothly fade rubbed-out letters (rub from right to left: L, U, R)
    goal_letters = np.array([1.0 if i < (4 - missing) else 0.0 for i in range(4)], np.float32)
    # During first 1.6 beats of a scratch, reveal B -> R -> U -> L left-to-right as the finger slashes across!
    if st["stand"] < 1.8:
        prog = st["stand"] / 1.4
        goal_letters = np.array([1.0 if (i * 0.25) <= prog else 0.0 for i in range(4)], np.float32)
    st["lit_letters"] += (goal_letters - st["lit_letters"]) * (1.0 - np.exp(-beats / 0.25))
    st["letter_flare"] *= np.exp(-beats / 0.50)

    # Stand-up envelope (0=normal/crouched, 1=stood up through the roof)
    target_risen = 0.0 if erased_pad else (1.0 if raging else 0.0)
    st["risen"] += (target_risen - st["risen"]) * (
        1.0 - np.exp(-beats / (0.18 if target_risen > st["risen"] else 2.2))
    )
    risen = st["risen"]

    # Drop or manual scratch pad
    pad_scratch = f.pad["scratch"].pressed and st["scratch_cool"] > 0.45
    if s.drop or pad_scratch:
        st["stand"] = 0.0
        st["stomp"] = 0.0
        st["kick_env"] = 1.0
        st["letter_flare"][:] = 1.0
        if s.drop:
            st["risen"] = 1.0
            st["rub_count"] = 0
        else:
            st["scratch_cool"] = 0.0

    # Kick / beat drives the pounding clay fists!
    lurching = (missing > 0) and not raging
    if ear.kick or (ear.beat and s.drive > 0.45):
        st["stomp"] = 0.0
        st["kick_env"] = 1.0
        st["fist_side"] = 1 - st["fist_side"]
    st["kick_env"] *= np.exp(-beats / 0.60)

    if ear.snap:
        st["snap"] = 0.0

    # Target fist heights on front posts (and back posts in 2nd drop)
    if lurching:
        # Rubbed-out letter -> giant lurches WRONG: sagging low, twitching asynchronously out of phase!
        t_l = -0.58 + 0.26 * np.sin(st["clock"] * 1.15) * (1.0 - 0.3 * missing)
        t_r = -0.64 + 0.22 * np.sin(st["clock"] * 1.85 + 1.9) * (1.0 - 0.3 * missing)
        targets = np.array([t_l, t_r, -0.75, -0.75], np.float32)
    else:
        # Full golem stomp: alternating heavy mud-brown fists slam down to floor (-0.82) & hoist high (+0.52)
        throw = (0.62 if raging else 0.50) * k_fists
        down = -0.84
        up = min(0.75, -0.10 + throw)
        if st["fist_side"] == 0:
            targets = np.array([down, up, up * 0.8, down * 0.85], np.float32)
        else:
            targets = np.array([up, down, down * 0.85, up * 0.8], np.float32)
    st["fist_y"] += (targets - st["fist_y"]) * (1.0 - np.exp(-beats / (0.16 if not lurching else 0.35)))

    # Hero: Noisia dirty electro lead slashes the jagged finger onto one of the 4 runes
    if h.note:
        idx_l = int(np.clip(h.pitch * 4.0, 0, 3))
        st["hero_letter"] = idx_l
        st["letter_flare"][idx_l] = 1.0
        st["hero_vein"] = 1.0
    st["hero_vein"] *= np.exp(-beats / 0.48)

    k_hit = st["kick_env"]
    s_hit = float(np.exp(-st["snap"] / 0.48))
    go = s.drive * alive
    act = (s.scene + (3 if s.drops >= 2 else 0)) % 4
    bar_block = (ear.beats // 8) % 4
    build_hold = float(np.clip(0.32 + 0.68 * (s.togo / 16.0), 0.30, 1.0)) if (not raging and s.togo < 16.0) else 1.0

    # =========================================================================
    # 1. POUNDING MUD-BROWN CLAY FISTS ON THE POSTS (always active; lurches if erased)
    # =========================================================================
    fist_half = (0.34 + 0.08 * bass + (0.06 if raging else 0.0)) * k_fists
    # In intro/verse/break: ONLY front two posts carry the pounding fists (keeps lit share ~20-26%!)
    # In storm Act 3 (2nd drop): all 4 posts pound!
    n_posts = 4 if (raging and act == 3) else 2
    for p_i in range(n_posts):
        idx_p, py, is_front, _ = st["posts"][p_i]
        fy = st["fist_y"][p_i]
        d = np.abs(py - fy)
        slab_m = np.clip((fist_half - d) * 18.0, 0.0, 1.0)
        # Bright heated kiln-clay knuckle ridge on the bottom slamming face of the fist
        knuckle = np.clip((0.08 - np.abs(py - (fy - fist_half * 0.72))) * 24.0, 0.0, 1.0)
        scale = (0.58 if lurching else (0.95 if raging else 0.78)) * (1.0 if is_front else 0.65)
        w_clay = slab_m * (0.65 + 0.35 * k_hit) * scale * alive * (1.0 if raging else build_hold)
        _add(rgb, c["clay"], w_clay, idx_p)
        _add(rgb, c["mud"], slab_m * (1.0 - knuckle) * 0.45 * scale * alive * (1.0 if raging else build_hold), idx_p)
        _add(rgb, c["kiln"], knuckle * (0.70 + 0.45 * k_hit) * scale * alive * (1.0 if raging else build_hold), idx_p)

    # Fist impact shockwave along the front floor rail when a fist slams down on a kick
    if st["stomp"] < 0.95 and (s.drive > 0.30 or raging):
        slam_x = -0.95 if st["fist_side"] == 0 else 0.95
        ring_r = 0.15 + 1.55 * st["stomp"]
        wave = np.clip(1.0 - np.abs(np.abs(st["ff_x"] - slam_x) - ring_r) * 3.8, 0.0, 1.0) * k_hit
        _add(rgb, c["kiln"], wave * (0.95 if raging else 0.72) * alive * (1.0 if raging else build_hold), st["front_floor"])

    # Heavy mud floor foundation driven by bass (front floor always; side floor in storm)
    if s.drive > 0.30 or raging:
        floor_w = (0.30 + 0.48 * bass) * (0.95 if raging else 0.55 * build_hold) * alive
        _add(rgb, c["mud"], np.full(len(st["front_floor"]), floor_w, np.float32), st["front_floor"])

    # =========================================================================
    # 2. STANDING UP THROUGH THE ROOF (Drops & Storm — 4 distinct heavy acts)
    #    Opens wide across the roof & front frame (~36-50% lit, ~2.5-3.5x brighter than build!)
    # =========================================================================
    if risen > 0.02:
        # --- Act 0: Standing Up Through the Roof — massive clay shoulders pressing the top frame ---
        if act == 0 or st["stand"] < 4.0:
            climb = min(1.0, st["stand"] / 1.35) if st["stand"] < 4.0 else 1.0
            # Clay shoulders surge up both front posts into the roof rails
            for p_i in (0, 1):
                idx_p, py, _, _ = st["posts"][p_i]
                shoulder = np.clip((py - (0.72 - 1.15 * climb)) * 3.5, 0.0, 1.0) * (py > -0.28)
                _add(rgb, c["kiln"], shoulder * (0.78 + 0.32 * bass) * risen * alive, idx_p)
            # Giant breaks through the roof: side roof rails & upper back corners bulge heated kiln clay!
            _add(rgb, c["kiln"], np.full(len(st["roof_sides"]), (0.78 + 0.30 * k_hit) * risen * alive, np.float32), st["roof_sides"])
            back_edge = np.abs(st["x"][st["roof_back"]]) > 0.45
            _add(rgb, c["clay"], back_edge * (0.55 + 0.30 * bass) * climb * risen * alive, st["roof_back"])
            if s_hit > 0.10:
                _add(rgb, c["sulphur"], np.full(len(st["roof_sides"]), s_hit * 0.72 * risen * alive, np.float32), st["roof_sides"])
                _add(rgb, c["sulphur"], np.full(len(st["front_corners"]), s_hit * 0.85 * risen * alive, np.float32), st["front_corners"])
            # Heavy bass weight across side floor rails
            _add(rgb, c["clay"], np.full(len(st["side_floor"]), (0.45 + 0.45 * bass) * risen * alive, np.float32), st["side_floor"])

        # --- Act 1: Electro Brow Stomp — 8/16-beat rhythmic blocks stepping B->R->U->L ---
        elif act == 1:
            step = ear.beats % 4
            # Highlight the active rune's side across front & roof in sharp 4-beat electro steps
            left_on = (step < 2) if bar_block < 2 else (step % 2 == 0)
            for p_i in (0, 1):
                idx_p, py, _, is_right = st["posts"][p_i]
                hot = (not is_right) if left_on else is_right
                if hot:
                    _add(rgb, c["kiln"], np.full(len(idx_p), (0.62 + 0.42 * k_hit) * risen * alive, np.float32), idx_p)
                    # Sulphur rune vein drops straight down the active front post
                    vein = st["at"].lane[idx_p] < 0.38
                    _add(rgb, c["rune"], vein * (0.75 + 0.35 * bass) * risen * alive, idx_p)
            # Roof side rails alternate on snare
            _add(rgb, c["clay"], np.full(len(st["roof_sides"]), (0.50 + 0.45 * bass) * risen * alive, np.float32), st["roof_sides"])
            if s_hit > 0.10:
                _add(rgb, c["sulphur"], np.full(len(st["front_corners"]), s_hit * 1.10 * risen * alive, np.float32), st["front_corners"])

        # --- Act 2: Golem Stride — heavy turning clay shoulder slab lumbering through the cube ---
        elif act == 2:
            yaw = 0.55 * np.sin(st["clock"] * 0.38)
            roll = 0.45 * np.cos(st["clock"] * 0.38)
            d_sh = slab(turned(st["xyz"], yaw, 0.25, roll, at=(0.0, 0.35, 0.25)), 0.36 + 0.12 * k_hit)
            body = inside(d_sh, 0.04) * (st["z"] > -0.35)
            fissure = np.clip(1.0 - np.abs(d_sh) * 12.0, 0.0, 1.0) * (st["z"] > -0.35)
            _add(rgb, c["clay"], body * (0.78 + 0.32 * bass) * risen * alive)
            _add(rgb, c["rune"], fissure * (0.65 + 0.45 * k_hit) * risen * alive)
            if s_hit > 0.10:
                _add(rgb, c["sulphur"], np.full(len(st["roof_sides"]), s_hit * 0.85 * risen * alive, np.float32), st["roof_sides"])

        # --- Act 3: 2nd Drop — Awakened Colossus (all 4 posts pounding + mirrored floor runes) ---
        else:
            # Roof pushes bright heated terracotta across top sides & front
            _add(rgb, c["kiln"], np.full(len(st["roof_sides"]), (0.70 + 0.35 * k_hit) * risen * alive, np.float32), st["roof_sides"])
            # Reflected sulphur-green B-R-U-L seal blazing along the front floor rail
            for k, fg_idx in enumerate(st["floor_glyphs"]):
                pulse = 0.65 + 0.35 * (1.0 if (ear.beats % 4 == k) else bass)
                _add(rgb, c["rune"], np.full(len(fg_idx), pulse * 0.90 * risen * alive * k_brow, np.float32), fg_idx)
            if s_hit > 0.10:
                _add(rgb, c["scratch"], np.full(len(st["front_corners"]), s_hit * 0.95 * risen * alive, np.float32), st["front_corners"])

    # Snare crack on front corners when driving pre-drop
    if not raging and s_hit > 0.12 and s.drive > 0.40:
        _add(rgb, c["rune"], np.full(len(st["front_corners"]), s_hit * 0.65 * go * build_hold, np.float32), st["front_corners"])

    # Apply Score pre-drop fade (the four sulphur-white brow letters stay on top via hero_light!)
    rgb *= (1.0 - 0.24 * h.shine * (0.30 if raging else 0.60)) * s.light

    # =========================================================================
    # 3. THE FOUR GLOWING LETTERS ON THE BROW: B, R, U, L (hero + signature brow!)
    # =========================================================================
    for k, (g_idx, gx) in enumerate(st["glyphs"]):
        lit = float(st["lit_letters"][k])
        if lit < 0.02:
            # Faint smudged mud trace where the letter was rubbed out
            if not raging:
                _add(rgb, c["mud"], np.full(len(g_idx), 0.24 * alive * build_hold, np.float32), g_idx)
            continue
        flare = float(st["letter_flare"][k])
        step_accent = 0.22 if (raging and act == 1 and (ear.beats % 4 == k)) else 0.0
        base = (0.74 if raging else 0.62) + 0.28 * k_hit + step_accent + 0.42 * flare
        bright = lit * base * alive * s.hero_light * k_brow
        rgb[g_idx] *= max(0.15, 1.0 - 0.75 * lit)
        _add(rgb, c["sulphur"], np.full(len(g_idx), bright, np.float32), g_idx)
        if flare > 0.15:
            _add(rgb, c["scratch"], np.full(len(g_idx), flare * 0.80 * alive * s.hero_light, np.float32), g_idx)

    # Jagged white finger slashing left-to-right across the brow at drop / scratch pad!
    if st["stand"] < 1.9:
        fx_tip = -1.05 + 2.15 * min(1.0, st["stand"] / 1.45)
        jag = np.clip(1.0 - np.abs(st["bx"] - fx_tip) * 5.2, 0.0, 1.0) * max(0.0, 1.0 - st["stand"] / 1.9)
        _add(rgb, c["scratch"], jag * 1.40 * alive, st["brow_idx"])
        _add(rgb, c["sulphur"], np.clip(1.0 - np.abs(st["bx"] - fx_tip) * 2.5, 0.0, 1.0) * max(0.0, 1.0 - st["stand"] / 1.9) * 0.85 * alive, st["brow_idx"])

    # Hero lead note: jagged sulphur vein strikes down the front post nearest the struck letter!
    hero_pow = max(st["hero_vein"], 0.50 * h.level if h.on else 0.0)
    if hero_pow > 0.05:
        p_idx, py, _, _ = st["posts"][0 if st["hero_letter"] < 2 else 1]
        # Sharp jagged stylus mark sliding down from the brow
        drop_y = 0.85 - 1.40 * (1.0 - hero_pow)
        mark = np.clip(1.0 - np.abs(py - drop_y) * 3.8, 0.0, 1.0) * (st["at"].lane[p_idx] < 0.48)
        bright = hero_pow * alive * s.hero_light * k_brow
        _add(rgb, c["sulphur"], mark * bright * 1.05, p_idx)
        _add(rgb, c["scratch"], np.clip(1.0 - np.abs(py - drop_y) * 9.0, 0.0, 1.0) * bright * 1.15, p_idx)

    # Pad indicator lights
    f.light("scratch", c["scratch"], 0.25 + 0.75 * max(0.0, 1.0 - st["stand"] / 2.5))
    f.light("erase", c["mud"], 0.25 + 0.75 * (1.0 if erased_pad or missing > 0 else 0.0))
