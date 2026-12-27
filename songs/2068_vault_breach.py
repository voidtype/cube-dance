"""Digging up into a bank vault. In the intro and breakdowns a heavy slab of blue-grey stone seals the lower
front face and front floor of the cube: each kick knocks from under the floor and makes a jagged chalk crack
jump another step across the slab, chalk dust shivering along the fresh fracture edge while everything else
holds dead still between knocks. Before a drop the slab darkens and pulls tight around a leaking hairline of
lamp yellow. At the drop a white-hot pick point punches straight through the front in a burst of lamp yellow
and bullion gold, shattering the slab into blue-grey stone lumps that tumble down the posts. Later acts sweep
a miner's headlamp beam across the frame, lock into alternating electro vault bars, and slide whole masonry
doors apart to expose the glowing gold vault inside.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Feel the Hard Rock - Heiko & Maiko mix",
    "artist": "Hardrox",
    "bpm": 130.0,
    "seconds": 412,
}
SWATCHES = {
    "stone": "#346ea8",
    "slate": "#163458",
    "chalk": "#d8ecff",
    "lamp": "#ffca14",
    "spark": "#fff5cc",
    "gold": "#ff7808",
}
KNOBS = {
    "crack": Knob(1.0, 0.2, 1.8),
    "lamp": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "pick": Pad("fire", "spark"),
    "seal": Pad("hold", "stone"),
}

# Crack routes stay on the front face & front-adjacent rails so the crack never floods the whole cube
# Corner bits: x=4 (+x), y=2 (+y), z=1 (+z).
# Front corners (z=+1): 1=(-,-,+), 5=(+,-,+), 3=(-,+,+), 7=(+,+,+)
CRACK_PATHS = (
    (1, 5),  # front floor beam (where knocks come from)
    (1, 3),  # front-left post
    (5, 7),  # front-right post
    (3, 7),  # front top beam
    (1, 0),  # left floor rail reaching back
    (5, 4),  # right floor rail reaching back
)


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

    # Precompute thin crack strips along CRACK_PATHS (only ~40% of strips on each edge, crisp hairline)
    cracks = []
    for a, b in CRACK_PATHS:
        led, d = cube.route(a, b)
        thin = at.lane[led] < 0.42
        led_t = led[thin]
        d_t = d[thin].astype(np.float32)
        grain_t = at.grain[led_t]
        cracks.append((led_t, d_t, grain_t))

    # Front slab: lower front face (posts up to y=0.25 + front floor rail) with crisp dark mortar joints
    on_front_edge = (z > 0.78) & (y < 0.25)
    u = np.where(np.abs(x) > 0.85, y, x)
    course = np.floor((y + 1.05) * 2.5)
    mortar = (np.abs(((u * 2.2 + 0.5 * (course % 2)) % 1.0) - 0.5) < 0.41) & (
        np.abs(((y * 2.5) % 1.0) - 0.5) < 0.40
    )
    slab_idx = np.flatnonzero(on_front_edge & mortar)
    slab_y = y[slab_idx]
    slab_x = x[slab_idx]
    slab_tone = (0.60 + 0.40 * ((at.lane[slab_idx] * 4.7) % 1.0)).astype(np.float32)

    # Distance from front-bottom breach center (0, -1, 1)
    breach_d = np.sqrt(x * x + (y + 1.0) ** 2 + (z - 1.0) ** 2).astype(np.float32)
    knock_idx = np.flatnonzero((z > 0.72) & (y < -0.70))
    knock_d = np.abs(x[knock_idx]).astype(np.float32)

    # Posts split into 4 individual columns for fast tumbling stone lumps & kick pistons
    posts = []
    for sx, sz in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        idx = np.flatnonzero(at.post & (x * sx > 0.55) & (z * sz > 0.55))
        posts.append((idx, y[idx].astype(np.float32), sz > 0, sx > 0))

    # Rails
    front_floor = np.flatnonzero((z > 0.75) & (y < -0.78))
    front_top = np.flatnonzero((z > 0.75) & (y > 0.78))
    side_floor = np.flatnonzero((y < -0.78) & (z <= 0.75) & (z > -0.65))
    top_all = np.flatnonzero(y > 0.80)
    front_all = np.flatnonzero(z > 0.75)

    # Pick strike routes (mostly front face so the hero always shines to the crowd)
    strike_edges = [
        cube.route(1, 5), cube.route(1, 3), cube.route(5, 7), cube.route(3, 7),
        cube.route(1, 3), cube.route(5, 7), cube.route(1, 0), cube.route(5, 4),
    ]

    # 6 tumbling masonry lumps that fall down the 4 posts (post index, y pos, speed, half-height)
    rng = cube.rng
    lumps = [
        [0, 0.90, 0.58, 0.23],
        [1, 0.35, 0.68, 0.25],
        [0, -0.25, 0.52, 0.21],
        [1, -0.70, 0.62, 0.22],
        [2, 0.65, 0.55, 0.22],
        [3, 0.10, 0.60, 0.24],
    ]
    for lp in lumps:
        lp[2] *= float(rng.uniform(0.9, 1.15))

    return {
        "hero": Hero("lead", 320, 720),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "cracks": cracks,
        "slab_idx": slab_idx,
        "slab_y": slab_y,
        "slab_x": slab_x,
        "slab_tone": slab_tone,
        "breach_d": breach_d,
        "knock_idx": knock_idx,
        "knock_d": knock_d,
        "posts": posts,
        "front_floor": front_floor,
        "front_top": front_top,
        "side_floor": side_floor,
        "top_all": top_all,
        "front_all": front_all,
        "strike_edges": strike_edges,
        "lumps": lumps,
        # dynamic state
        "clock": 0.0,
        "crack_len": 0.35,     # advances in discrete jumps on knocks, capped at len(CRACK_PATHS)
        "knock": 9.0,
        "snap": 9.0,
        "breach": 99.0,
        "breach_open": 0.0,
        "shiver": 0.0,
        "pick_edge": 0,
        "pick_pos": 0.5,
        "pick_glow": 0.0,
        "bass": 0.0,
        "kick_env": 0.0,
        "pick_cool": 9.0,
        "flip": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    dt = f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    k_crack = f.knob["crack"]
    k_lamp = f.knob["lamp"]

    if f.discontinuity:
        st.update(
            clock=0.0, crack_len=0.35, knock=9.0, snap=9.0,
            breach=99.0, breach_open=0.0, shiver=0.0,
            pick_glow=0.0, bass=0.0, kick_env=0.0, pick_cool=9.0,
        )

    alive = min(1.0, 3.0 * f.energy + 0.05)
    st["clock"] += beats * way
    st["knock"] += beats
    st["snap"] += beats
    st["breach"] += beats
    st["pick_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    raging = s.storm > 0.50 and s.drops > 0
    seal_held = f.pad["seal"].held
    target_open = 0.0 if seal_held else (1.0 if raging else 0.0)
    st["breach_open"] += (target_open - st["breach_open"]) * (
        1.0 - np.exp(-beats / (0.14 if target_open > st["breach_open"] else 2.5))
    )
    opened = st["breach_open"]

    # Discrete knock on kick/beat
    if ear.kick or (ear.beat and s.drive > 0.55):
        st["knock"] = 0.0
        st["kick_env"] = 1.0
        st["shiver"] = 1.0
        if not raging:
            # Crack jumps forward slowly in discrete knocks, resetting after full fracture
            step = (0.12 + 0.10 * s.drive) * k_crack
            st["crack_len"] += step
            if st["crack_len"] > len(st["cracks"]) + 0.5:
                st["crack_len"] = 0.45
    st["kick_env"] *= np.exp(-beats / 0.55)
    st["shiver"] *= np.exp(-beats / 0.65)

    if ear.snap:
        st["snap"] = 0.0
        st["flip"] += 1

    # Drop or manual pick pad punches straight through the vault
    pad_punch = f.pad["pick"].pressed and st["pick_cool"] > 0.45
    if s.drop or pad_punch:
        st["breach"] = 0.0
        st["knock"] = 0.0
        st["kick_env"] = 1.0
        st["shiver"] = 1.0
        if s.drop:
            st["breach_open"] = 1.0
            st["crack_len"] = 0.4
        if pad_punch:
            st["pick_cool"] = 0.0
        for j, lp in enumerate(st["lumps"]):
            lp[1] = 0.85 - 0.28 * (j % 3)

    # Hero note: crisp pick strike on front/side edges
    if h.note:
        st["pick_edge"] = (st["pick_edge"] + (1 if h.pitch > 0.45 else 2)) % len(st["strike_edges"])
        st["pick_pos"] = float(np.clip(0.14 + 0.72 * h.pitch, 0.12, 0.88))
        st["pick_glow"] = 1.0
        if not raging:
            st["shiver"] = max(st["shiver"], 0.65)
    st["pick_glow"] *= np.exp(-beats / 0.45)

    # Hold the build lean and dim before a drop so the drop explodes much brighter
    build_hold = 1.0
    if not raging and s.togo < 16.0:
        build_hold = float(np.clip(0.28 + 0.72 * (s.togo / 16.0), 0.28, 1.0))

    x, y, z = st["x"], st["y"], st["z"]
    at = st["at"]
    go = s.drive * alive
    act = (s.scene + (1 if s.drops >= 2 else 0)) % 4
    bar_block = (ear.beats // 8) % 4
    phrase_flip = (ear.beats // 16) % 2
    k_hit = st["kick_env"]
    s_hit = float(np.exp(-st["snap"] / 0.35))

    # =========================================================================
    # 1. SEALED BLUE-GREY VAULT SLAB & CRACKS (intro, verse, breakdown, build)
    #    Sparse (~14-20% lit), rock-still between knocks, darkens in build.
    # =========================================================================
    sealed = 1.0 - opened
    if sealed > 0.02:
        # Blue-grey masonry slab on lower front face; shrinks slightly right before drop
        max_y = 0.25 if s.togo > 16.0 else (-0.25 + 0.50 * (s.togo / 16.0))
        in_slab = st["slab_y"] < max_y
        # Static masonry blocks — only the lowest course shudders on a knock
        knock_shudder = np.clip(-0.45 - st["slab_y"], 0.0, 1.0) * k_hit * 0.45
        stone_w = in_slab * st["slab_tone"] * (0.42 + knock_shudder) * sealed * alive * build_hold
        _add(rgb, c["stone"], stone_w, st["slab_idx"])

        # Knock impact from underneath the floor center (front floor rail)
        if st["knock"] < 0.85 and s.drive > 0.2:
            ring_r = 0.12 + 1.05 * st["knock"]
            pulse = np.clip(1.0 - np.abs(st["knock_d"] - ring_r) * 5.0, 0.0, 1.0) * k_hit
            _add(rgb, c["chalk"], pulse * 0.85 * sealed * alive * build_hold, st["knock_idx"])

        # Hairline chalk cracks stepping discretely along front edges; chalk dust shivers right after knock
        rem = st["crack_len"]
        pre_leak = (0.15 + 0.70 * max(0.0, 1.0 - s.togo / 16.0)) * k_lamp
        for idx_c, (led, d, grain) in enumerate(st["cracks"]):
            if rem <= 0.0:
                break
            prog = min(1.0, rem)
            rem -= 1.0
            active = d <= prog
            if not active.any():
                continue
            # Chalk dust only shivers right after a knock; dead still between knocks
            dust = (grain > (0.82 - 0.32 * st["shiver"])) * active * st["shiver"]
            tip = np.clip(1.0 - np.abs(d - prog) * 16.0, 0.0, 1.0) * (prog < 0.99)
            # Crisp thin crack line, brighter on the active front tip
            line = active * (0.35 + 0.30 * k_hit) + dust * 0.55 + tip * 0.95
            _add(rgb, c["chalk"], line * 0.65 * sealed * alive * build_hold, led)
            # Lamp-yellow glow leaking through the bottom-front crack as pressure builds
            if idx_c == 0 or (idx_c < 3 and s.togo < 16.0):
                _add(rgb, c["lamp"], active * pre_leak * 0.55 * sealed * alive, led)

        # When drive is high pre-drop, snare flicks a crisp slate/chalk bar on front top rail
        if s_hit > 0.12 and s.drive > 0.45:
            half_side = (x[st["front_top"]] > 0) if (st["flip"] % 2 == 0) else (x[st["front_top"]] < 0)
            _add(rgb, c["chalk"], half_side * s_hit * 0.65 * go * sealed * build_hold, st["front_top"])

    # =========================================================================
    # 2. BREACHED VAULT (drops & storm — bold lamp-yellow + gold + falling blue stone lumps)
    #    Targets ~35-50% lit, ~2.5-3.5x brighter than pre-drop build!
    # =========================================================================
    if opened > 0.02:
        # --- Act 0: Breached opening + lamp-yellow kick pillars + falling blue stone lumps ---
        if act == 0:
            # Warm bullion-gold chamber light across front floor & lower side floor rails, pumped by bass
            _add(rgb, c["gold"], np.full(len(st["front_floor"]), (0.72 + 0.42 * bass) * opened * alive * k_lamp, np.float32), st["front_floor"])
            _add(rgb, c["gold"], np.full(len(st["side_floor"]), (0.48 + 0.42 * bass) * opened * alive * k_lamp, np.float32), st["side_floor"])

            # Kick shoots thick lamp-yellow shafts up the two front posts (and lower half of back posts)
            bolt_y = -0.95 + 2.10 * min(1.0, st["knock"] * 1.35)
            for idx_p, py, is_front, _ in st["posts"]:
                # Steady warm vault lamp glow on lower half of front posts + rising kick shaft
                shaft = np.clip(1.0 - np.abs(py - bolt_y) * 2.2, 0.0, 1.0) * (0.45 + 0.65 * k_hit)
                base_glow = np.clip((0.15 - py) * 1.4, 0.0, 1.0) * (0.55 + 0.35 * bass)
                boost = 1.15 if is_front else 0.55
                _add(rgb, c["lamp"], (shaft * 0.90 + base_glow * 0.55) * boost * opened * alive * k_lamp, idx_p)

            # Snare cracks bright chalk-and-spark lintel across front top rail
            ft_w = (0.32 + 0.85 * s_hit) * opened * alive
            _add(rgb, c["lamp"], np.full(len(st["front_top"]), ft_w * 0.55 * k_lamp, np.float32), st["front_top"])
            if s_hit > 0.10:
                _add(rgb, c["spark"], np.full(len(st["front_top"]), s_hit * 0.85 * opened * alive, np.float32), st["front_top"])

        # --- Act 1: Sweeping miner's headlamp beam cutting across blue-grey rubble ---
        elif act == 1:
            yaw = st["clock"] * (0.36 if not phrase_flip else -0.36)
            # Single clean headlamp slab sweeping round the cube (fast!)
            d_beam = slab(turned(st["xyz"], yaw, 0.30, 0.45), 0.32 + 0.14 * k_hit)
            beam = inside(d_beam, 0.05)
            core = inside(d_beam + 0.16, 0.04)
            _add(rgb, c["lamp"], beam * (0.72 + 0.35 * k_hit) * opened * alive * k_lamp)
            _add(rgb, c["spark"], core * (0.55 + 0.40 * bass) * opened * alive)

            # Front floor holds steady gold reflection + snare chalk dust on front top rail
            _add(rgb, c["gold"], np.full(len(st["front_floor"]), (0.55 + 0.45 * bass) * opened * alive * k_lamp, np.float32), st["front_floor"])
            if s_hit > 0.10:
                _add(rgb, c["chalk"], np.full(len(st["front_top"]), s_hit * 0.95 * opened * alive, np.float32), st["front_top"])

        # --- Act 2: Vault Heist Bars (8/16-beat rhythmic electro-house blocks) ---
        elif act == 2:
            step = ear.beats % 4
            # Alternating left/right steel-blue & lamp-yellow post bars
            for idx_p, py, is_front, is_right in st["posts"]:
                lit_bar = (is_right == (step % 2 == 0)) if bar_block < 2 else is_front
                bar_h = (py + 1.0) * 0.5 < (0.45 + 0.55 * max(k_hit, bass))
                if lit_bar:
                    _add(rgb, c["lamp"], bar_h * (0.85 + 0.30 * k_hit) * opened * alive * k_lamp, idx_p)
                else:
                    _add(rgb, c["stone"], np.full(len(idx_p), 0.60 * opened * alive, np.float32), idx_p)

            # Front floor gold ribs moving on the beat; front top rail snaps on snare & hats
            fx = x[st["front_floor"]]
            ribs = (np.sin(fx * 5.2 + st["clock"] * (1.5 if not phrase_flip else -1.5)) > -0.25)
            _add(rgb, c["gold"], ribs * (0.65 + 0.45 * bass) * opened * alive * k_lamp, st["front_floor"])
            hat = max(0.0, 1.0 - abs(f.audio.beat - 0.5) * 4.5) * min(1.0, 2.5 * ear.air)
            if s_hit > 0.10 or hat > 0.10:
                _add(rgb, c["chalk"], np.full(len(st["front_top"]), max(s_hit * 0.95, hat * 0.70) * opened * alive, np.float32), st["front_top"])

        # --- Act 3: Second+ Drop Collapse — blue masonry doors sliding open on front & sides ---
        else:
            split = 0.32 + 0.52 * (0.5 + 0.5 * np.sin(st["clock"] * 0.38)) + 0.16 * k_hit
            # Outer stone doors on front & top/floor edges
            door_f = np.abs(x[st["front_all"]]) > split
            _add(rgb, c["stone"], door_f * (0.65 + 0.25 * bass) * opened * alive, st["front_all"])
            # Blazing lamp-yellow & gold breach exposed between the doors (front face & top/floor center)
            core_f = np.abs(x[st["front_all"]]) <= split + 0.08
            _add(rgb, c["lamp"], core_f * (0.78 + 0.35 * k_hit) * opened * alive * k_lamp, st["front_all"])
            rim_f = np.abs(np.abs(x[st["front_all"]]) - split) < 0.14
            _add(rgb, c["spark"], rim_f * (0.65 + 0.45 * s_hit) * opened * alive, st["front_all"])
            # Side floor gold spill
            _add(rgb, c["gold"], np.full(len(st["side_floor"]), (0.55 + 0.40 * bass) * opened * alive * k_lamp, np.float32), st["side_floor"])

        # --- Tumbling blue-grey stone lumps falling down the 4 posts (Acts 0, 1, 3 & post-drop) ---
        if act != 2 or st["breach"] < 6.0:
            n_lumps = 6 if (st["breach"] < 6.0 or s.drops >= 2) else 4
            for j in range(n_lumps):
                lp = st["lumps"][j]
                lp[1] -= beats * lp[2] * (0.55 + 0.65 * go) * way
                if lp[1] < -1.30:
                    lp[1] = 1.25
                    lp[0] = (lp[0] + 1) % 4
                idx_p, py, is_front, _ = st["posts"][lp[0]]
                d_l = np.abs(py - lp[1])
                chunk = np.clip((lp[3] - d_l) * 18.0, 0.0, 1.0)
                rim = np.clip((0.055 - np.abs(d_l - lp[3])) * 30.0, 0.0, 1.0)
                if chunk.any():
                    # Cut dark space behind the falling blue stone lump so it reads sharply against lamp yellow!
                    rgb[idx_p] *= (1.0 - 0.72 * chunk * opened)[:, None]
                    _add(rgb, c["stone"], chunk * (0.95 if is_front else 0.65) * opened * alive, idx_p)
                    _add(rgb, c["chalk"], rim * 0.75 * opened * alive, idx_p)

    # =========================================================================
    # 3. DROP PUNCH: Pick point punches through front-bottom in lamp-yellow burst
    # =========================================================================
    if st["breach"] < 3.5:
        b = st["breach"]
        front_r = 0.25 + 1.35 * b
        wave = np.clip(1.0 - np.abs(st["breach_d"] - front_r) * 3.0, 0.0, 1.0) * np.clip(1.0 - b / 3.4, 0.0, 1.0)
        core_flash = np.clip(1.0 - st["breach_d"] / (0.70 + 0.40 * b), 0.0, 1.0) * np.exp(-b / 0.90)
        _add(rgb, c["lamp"], wave * 1.15 * k_lamp * alive)
        _add(rgb, c["spark"], core_flash * 1.20 * alive)

    # Apply pre-drop Score fade (hero stays on top)
    rgb *= (1.0 - 0.25 * h.shine * (0.35 if raging else 0.7)) * s.light

    # =========================================================================
    # 4. HERO: Steel pick point & bevelled chisel strike (crisp on crowd's side)
    # =========================================================================
    glow = max(st["pick_glow"], 0.55 * h.level if h.on else 0.0)
    if glow > 0.04:
        led, d = st["strike_edges"][st["pick_edge"]]
        pos = st["pick_pos"]
        gap = np.abs(d - pos)
        tip = np.clip((0.08 - gap) * 24.0, 0.0, 1.0)
        bevel = np.clip(1.0 - gap / 0.28, 0.0, 1.0)
        bright = glow * s.hero_light * alive
        rgb[led] *= (1.0 - 0.55 * bevel * bright)[:, None]
        _add(rgb, c["lamp"], bevel * bright * 0.95 * k_lamp, led)
        _add(rgb, c["spark"], tip * bright * 1.25, led)

    # Pad indicator lights
    f.light("pick", c["spark"], 0.25 + 0.75 * max(0.0, 1.0 - st["breach"] / 2.0))
    f.light("seal", c["stone"], 0.25 + 0.75 * sealed)
