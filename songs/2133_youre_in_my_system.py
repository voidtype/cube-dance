"""A computer virus from 1987: neat rows of small amber letters hang along the upper edges, and
one by one they blink, let go, drop down the front and side posts, and pile up on the floor.
By the build it is a steady amber drizzle. At the drop every remaining letter crashes down at
once into a glowing heap along the bottom frame, and the heap mutates and climbs back up the
posts and upper rails in toxic poison green. In breakdowns the terminal reboots back to neat
amber rows before the next viral avalanche."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "You're in My System", "artist": "TORY", "bpm": 125.0, "seconds": 215}
SWATCHES = {
    "amber": "#ff8c00",
    "gold": "#ffd868",
    "rust": "#a83c00",
    "virus": "#0cff38",
    "acid": "#b0ff84",
    "slime": "#06741e",
}
KNOBS = {
    "drizzle": Knob(1.0, 0.2, 1.6),
    "virus": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "crash": Pad("fire", "virus"),
    "purge": Pad("hold", "amber"),
}
SLOTS_PER_RAIL = 10  # 10 crisp small character cells along each horizontal rail
N_TOP = 4 * SLOTS_PER_RAIL


def paint(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        rgb[idx[lit]] += tone * much[lit].astype(np.float32)[:, None]


def stamp_over(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.02)
    if lit.size:
        w = np.clip(much[lit], 0.0, 1.0).astype(np.float32)[:, None]
        k = idx[lit]
        rgb[k] = rgb[k] * (1.0 - 0.85 * w) + tone * much[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ap = np.abs(cube.xyz)
    outer = (ap > 1.24).sum(axis=1) >= 2

    # Four top rails: 0=front(z+), 1=right(x+), 2=left(x-), 3=back(z-)
    top_defs = [
        ((y > 0.80) & (z > 0.80) & (~cube.posts), x),
        ((y > 0.80) & (x > 0.80) & (~cube.posts), -z),
        ((y > 0.80) & (x < -0.80) & (~cube.posts), z),
        ((y > 0.80) & (z < -0.80) & (~cube.posts), -x),
    ]
    top_rails = []
    for k_r, (mask, coord) in enumerate(top_defs):
        idx = np.flatnonzero(mask)
        u = np.clip((coord[idx] + 1.0) * 0.5, 0.0, 0.9999)
        cell = (u * SLOTS_PER_RAIL).astype(int) + k_r * SLOTS_PER_RAIL
        # Crisp small letter glyph with clean dark character gap around each cell
        in_glyph = ((u * SLOTS_PER_RAIL) % 1.0 > 0.18) & ((u * SLOTS_PER_RAIL) % 1.0 < 0.82)
        top_rails.append((idx, cell, in_glyph.astype(np.float32), 1.0 if k_r == 0 else (0.76 if k_r in (1, 2) else 0.48)))

    # Four bottom rails for the fallen heap: 0=front, 1=right, 2=left, 3=back
    bot_defs = [
        ((y < -0.80) & (z > 0.80) & (~cube.posts), x),
        ((y < -0.80) & (x > 0.80) & (~cube.posts), -z),
        ((y < -0.80) & (x < -0.80) & (~cube.posts), z),
        ((y < -0.80) & (z < -0.80) & (~cube.posts), -x),
    ]
    bot_rails = []
    for k_r, (mask, coord) in enumerate(bot_defs):
        idx = np.flatnonzero(mask)
        u = np.clip((coord[idx] + 1.0) * 0.5, 0.0, 0.9999)
        cell = (u * SLOTS_PER_RAIL).astype(int) + k_r * SLOTS_PER_RAIL
        in_glyph = ((u * SLOTS_PER_RAIL) % 1.0 > 0.12) & ((u * SLOTS_PER_RAIL) % 1.0 < 0.88)
        bot_rails.append((idx, cell, in_glyph.astype(np.float32), 1.0 if k_r == 0 else (0.78 if k_r in (1, 2) else 0.50)))

    # Four vertical posts: 0=front-left, 1=front-right, 2=back-right, 3=back-left
    post_signs = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    posts = []
    for k_p, (sx, sz) in enumerate(post_signs):
        idx = np.flatnonzero(cube.posts & (np.sign(x) == sx) & (np.sign(z) == sz))
        py = y[idx].astype(np.float32)
        glyph = (((py + 1.0) * 5.0) % 1.0 > 0.18).astype(np.float32)
        posts.append((idx, py, glyph, 1.0 if sz > 0 else 0.65))

    corners_idx = np.flatnonzero(cube.corners)
    corners_y = y[corners_idx].astype(np.float32)
    corners_z = z[corners_idx].astype(np.float32)
    outer_idx = np.flatnonzero(outer)

    return {
        "hero": Hero("voice", 280, 1200),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "top_rails": top_rails,
        "bot_rails": bot_rails,
        "posts": posts,
        "corners": corners_idx,
        "corners_y": corners_y,
        "corners_z": corners_z,
        "outer_idx": outer_idx,
        "grain": at.grain,
        "rng": cube.rng,
        # dynamic state
        "attached": np.ones(N_TOP, np.float32),
        "blinking": np.zeros(N_TOP, np.float32),
        "heap": np.zeros(N_TOP, np.float32),
        "falling": [],  # list of [post_id, y, vy, target_cell, is_avalanche]
        "clock": 0.0,
        "beat_n": 0,
        "drop_wait": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "voice": 0.0,
        "bass": 0.0,
        "virus": 0.0,
        "climb": 0.0,
        "avalanche": 99.0,
        "was_raging": False,
        "flip": 1.0,
        "cursor": 0,
    }


def spawn_letter(st, cell_idx=None, avalanche=False):
    """Detach one amber letter (neighbour by neighbour) and send it falling down a post."""
    rng = st["rng"]
    if cell_idx is None:
        # Keep the front top row replenished when it empties in long intros/breakdowns
        front_avail = np.flatnonzero(st["attached"][:SLOTS_PER_RAIL] > 0.5)
        if front_avail.size <= 2:
            st["attached"][:SLOTS_PER_RAIL] = 1.0
            front_avail = np.arange(SLOTS_PER_RAIL)
        avail = np.flatnonzero(st["attached"] > 0.5)
        if not avail.size:
            st["attached"][:] = 1.0
            avail = np.arange(N_TOP)
        # Walk neighbour-by-neighbour along the front row (with occasional side-rail drops)
        if rng.random() < 0.72:
            want = st["cursor"] % SLOTS_PER_RAIL
            # Pick the nearest still-attached neighbour to cursor on the front rail
            dists = np.abs(front_avail - want)
            cell_idx = int(front_avail[int(np.argmin(dists))])
            st["cursor"] = (cell_idx + 1) % SLOTS_PER_RAIL
        else:
            side_avail = avail[avail >= SLOTS_PER_RAIL]
            pool = side_avail if side_avail.size else avail
            cell_idx = int(pool[int(rng.integers(pool.size))])
    st["attached"][cell_idx] = 0.0
    st["blinking"][cell_idx] = 1.0
    # Map rail & position to nearest vertical post (0=FL, 1=FR, 2=BR, 3=BL)
    rail, pos = divmod(cell_idx, SLOTS_PER_RAIL)
    if rail == 0:
        post_id = 0 if pos < SLOTS_PER_RAIL // 2 else 1
    elif rail == 1:
        post_id = 1 if pos < SLOTS_PER_RAIL // 2 else 2
    elif rail == 2:
        post_id = 3 if pos < SLOTS_PER_RAIL // 2 else 0
    else:
        post_id = 2 if pos < SLOTS_PER_RAIL // 2 else 3
    vy = 1.8 + 0.9 * float(rng.random()) if avalanche else (0.95 + 0.55 * float(rng.random()))
    y0 = 1.02 - (0.30 * float(rng.random()) if avalanche else 0.0)
    st["falling"].append([post_id, y0, vy, cell_idx, 1 if avalanche else 0])
    if len(st["falling"]) > 28:
        st["falling"] = st["falling"][-28:]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st["attached"][:] = 1.0
        st["blinking"][:] = 0.0
        st["heap"][:] = 0.0
        st["falling"].clear()
        st.update(
            clock=0.0, beat_n=0, drop_wait=0.0, kick=9.0, snap=9.0,
            voice=0.0, bass=0.0, virus=0.0, climb=0.0, avalanche=99.0, was_raging=False,
        )

    alive = min(1.0, 0.22 + 3.0 * f.energy) if f.energy > 0.01 else 0.14
    st["clock"] += beats * way
    t = st["clock"]

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["flip"] *= -1.0
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["voice"] = 1.0
    st["voice"] *= np.exp(-beats / 0.55)
    st["blinking"] *= np.exp(-beats / 0.45)

    # Detect chorus / drop raging state (handles double-drops & early choruses cleanly)
    in_chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    raging = (not f.pad["purge"].held) and (
        (s.storm > 0.48 and (s.drops > 0 or in_chorus)) or (s.drive > 0.78 and in_chorus)
    )
    entered = raging and not st["was_raging"]
    exited = (not raging) and st["was_raging"]
    st["was_raging"] = raging

    # When leaving a drop into a breakdown (or holding purge): reboot clean amber rows at top!
    if exited or f.pad["purge"].pressed:
        st["attached"][:] = 1.0
        st["heap"] *= 0.25
        st["climb"] = 0.0

    # THE DROP: every remaining letter crashes down at once in an amber avalanche!
    if s.drop or entered or f.pad["crash"].pressed:
        st["avalanche"] = 0.0
        st["climb"] = 0.0
        avail = np.flatnonzero(st["attached"] > 0.5)
        for cell_idx in avail[:16]:
            spawn_letter(st, int(cell_idx), avalanche=True)
        st["attached"][:] = 0.0
        st["heap"][:] = np.maximum(st["heap"], 0.95)
    st["avalanche"] += beats

    target_v = 1.0 if raging else 0.0
    st["virus"] += (target_v - st["virus"]) * (1.0 - np.exp(-beats / (0.28 if target_v > st["virus"] else 1.4)))
    virus = st["virus"]
    amber_mode = 1.0 - virus

    # Hold build down in the last 8 beats before a drop so the avalanche + poison-green climb explodes wide!
    build_hold = 1.0
    if not raging and s.togo < 8.5 and s.since > 4:
        build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.24, 1.0))

    drizzle_k = k["drizzle"]
    virus_k = k["virus"]
    kick_hit = float(np.exp(-st["kick"] / 0.34))
    snap_hit = float(np.exp(-st["snap"] / 0.28))
    go = s.drive * alive
    act = (s.scene + s.drops) % 4
    block8 = (st["beat_n"] // 8) % 2
    block16 = (st["beat_n"] // 16) % 2

    # =========================================================================
    # 1. PRE-DROP DRIZZLE PHYSICS: amber letters let go neighbour by neighbour, then drizzle!
    # =========================================================================
    if not raging:
        st["drop_wait"] += beats * drizzle_k
        # Starts measured (1 every ~2.2 beats), accelerates into a brisk drizzle in the build!
        near_drop = 1.0 if (s.togo < 16.0) else 0.0
        interval = max(0.38, (2.35 - 0.85 * s.drive - 0.90 * near_drop - 0.45 * ear.lift) / max(drizzle_k, 0.25))
        if st["drop_wait"] >= interval or (h.note and st["drop_wait"] > 0.65 and near_drop > 0.5):
            st["drop_wait"] = 0.0
            spawn_letter(st)
    else:
        # Virus climb height rises steadily from bottom (-1.0) to top (+1.0) after the avalanche hits!
        if st["avalanche"] > 0.55:
            st["climb"] = min(1.0, st["climb"] + beats * (0.14 + 0.08 * virus_k))

    # Update falling letter physics along the 4 posts
    kept = []
    for item in st["falling"]:
        post_id, py, vy, cell_idx, is_av = item
        vy += 2.6 * beats  # gravity acceleration!
        py -= vy * beats
        if py <= -0.98:
            # Landed in the floor heap!
            st["heap"][cell_idx] = min(1.0, st["heap"][cell_idx] + (0.95 if is_av else 0.70))
            st["heap"][(cell_idx + 1) % N_TOP] = min(1.0, st["heap"][(cell_idx + 1) % N_TOP] + 0.30)
        else:
            item[1], item[2] = py, vy
            kept.append(item)
    st["falling"] = kept

    # =========================================================================
    # 2. UPPER EDGES: neat rows of amber letters (before drop) -> viral corruption (in drop)
    # =========================================================================
    for k_r, (idx, cell, glyph, rail_w) in enumerate(st["top_rails"]):
        if amber_mode > 0.04:
            att = st["attached"][cell]
            blk = st["blinking"][cell]
            # Crisp small amber letters with subtle phosphor shimmer
            shimmer = 0.82 + 0.18 * np.sin(3.5 * t + cell * 1.7)
            pow_a = amber_mode * alive * build_hold * rail_w * (0.72 + 0.30 * st["voice"] + 0.22 * ear.thump * s.drive)
            paint(rgb, idx, c["amber"], glyph * att * shimmer * pow_a)
            # Newly detaching letter flashes bright gold before letting go
            paint(rgb, idx, c["gold"], glyph * blk * amber_mode * alive * rail_w * 1.15)

        if virus > 0.04:
            # Once the climbing poison-green heap reaches the top (or in acts 2/3), it eats across the top rails!
            reached = float(np.clip((st["climb"] - 0.55) / 0.45, 0.0, 1.0))
            if act in (2, 3) or s.drops >= 2:
                reached = max(reached, 0.72)
            if reached > 0.02:
                # Jagged advancing poison-green text blocks overwriting the upper edge!
                wave = ((cell + int(t * (3.0 if block8 else -3.0))) % 3 != 0).astype(np.float32)
                if act == 2:
                    # Eating inward/outward in crisp 8-beat waves
                    wave = (((cell * 0.35 - t * 0.9 * st["flip"]) % 1.0) < (0.45 + 0.25 * st["bass"])).astype(np.float32)
                v_pow = virus * alive * virus_k * rail_w * reached * (0.48 + 0.58 * kick_hit + 0.30 * st["voice"])
                paint(rgb, idx, c["virus"], glyph * wave * v_pow)
                paint(rgb, idx, c["acid"], glyph * wave * (st["snap"] < 0.35) * virus * alive * rail_w * 0.85)
                # Occasional surviving amber letter getting eaten on the front top rail (cool 1987 virus touch!)
                if k_r == 0 and act in (0, 2):
                    rem = (((cell + int(t * 1.5)) % 5) == 0).astype(np.float32) * (1.0 - wave)
                    paint(rgb, idx, c["amber"], glyph * rem * virus * alive * 0.65)

    # =========================================================================
    # 3. BOTTOM RAILS: fallen amber heap (before drop) -> boiling POISON GREEN heap (in drop)
    # =========================================================================
    for k_r, (idx, cell, glyph, rail_w) in enumerate(st["bot_rails"]):
        hp = st["heap"][cell]
        if amber_mode > 0.04:
            # Fallen amber letters lying in a pile on the floor
            base_pile = np.maximum(hp, 0.22 if k_r == 0 else 0.0)
            b_pow = amber_mode * alive * build_hold * rail_w * (0.55 + 0.35 * st["bass"] * go)
            paint(rgb, idx, c["rust"], glyph * base_pile * b_pow * 0.75)
            paint(rgb, idx, c["amber"], glyph * (hp > 0.45).astype(np.float32) * hp * b_pow * 0.95)
        if virus > 0.04:
            # Boiling poison-green heap surging across the bottom edges on every kick & bass!
            jagged = 0.45 + 0.55 * (((cell + int(t * 2.0)) % 2 == 0) | (kick_hit > 0.45))
            h_pow = virus * alive * virus_k * rail_w * (0.68 + 0.62 * kick_hit + 0.48 * st["bass"])
            paint(rgb, idx, c["slime"], glyph * virus * alive * rail_w * 0.65)
            paint(rgb, idx, c["virus"], glyph * jagged * h_pow)
            paint(rgb, idx, c["acid"], glyph * (kick_hit > 0.55) * virus * alive * rail_w * 0.65 * st["voice"])

    # =========================================================================
    # 4. VERTICAL POSTS: climbing POISON GREEN viral columns (in drop)
    # =========================================================================
    if virus > 0.04:
        for k_p, (idx, py, glyph, post_w) in enumerate(st["posts"]):
            # Height of climbing green tendrils on each post, modulated by act & kick!
            if act == 0:
                # Classic steady climb from floor (-1) up toward ceiling (+1)
                top_y = -0.95 + 1.95 * min(1.0, st["climb"] * 1.15 + 0.25 * kick_hit + 0.20 * st["bass"])
                crawl = ((py + 1.0 - t * 0.85 * virus_k) * 3.2) % 1.0 < (0.52 + 0.22 * st["bass"])
                active = (py < top_y) & crawl
            elif act == 1:
                # Alternating posts climb up vs rain down, flipping every 8 beats!
                going_up = ((k_p + block8) % 2 == 0)
                phase = (py * (1.0 if going_up else -1.0) - t * 1.10 * virus_k) * 2.4
                active = (phase % 1.0) < (0.48 + 0.28 * kick_hit)
                top_y = 1.05
            elif act == 2:
                # Pulsing viral bars surging up from bottom on every kick & voice note
                surge = -0.85 + (1.25 * kick_hit + 0.75 * st["bass"] + 0.55 * st["voice"])
                active = (py < min(1.05, surge)) & (((py * 3.5 - t * 0.9) % 1.0) < 0.65)
                top_y = min(1.05, surge)
            else:
                # Full viral matrix crawl across all 4 posts with offset phases
                phase = (py * 1.8 - t * (1.25 if block16 else -1.15) * virus_k + k_p * 0.37)
                active = (phase % 1.0) < (0.46 + 0.25 * kick_hit)
                top_y = 1.05

            p_pow = virus * alive * virus_k * post_w * (0.78 + 0.52 * kick_hit + 0.35 * st["voice"])
            paint(rgb, idx, c["virus"], glyph * active.astype(np.float32) * p_pow)
            # Bright acid-lime crawling head right at the leading edge of each climb!
            head = np.clip((0.18 - np.abs(py - top_y)) * 10.0, 0.0, 1.0)
            paint(rgb, idx, c["acid"], glyph * head * virus * alive * post_w * (0.95 + 0.45 * st["voice"]))

        # Infected corner junctions: bottom corners glow solid poison green, top corners pop on kicks/snares
        ci = st["corners"]
        cy = st["corners_y"]
        cz = st["corners_z"]
        bot_c = (cy < 0).astype(np.float32)
        top_c = (cy > 0).astype(np.float32) * (0.20 + 0.80 * max(kick_hit, snap_hit)) * (st["climb"] > 0.35)
        c_bias = np.where(cz > 0, 1.0, 0.55).astype(np.float32)
        paint(rgb, ci, c["virus"], (bot_c * (0.55 + 0.45 * st["bass"]) + top_c) * virus * alive * virus_k * c_bias)

        # Off-beat hat acid-lime bit-flip sparks along outer strips
        if ear.air > 0.25 and go > 0.2:
            oi = st["outer_idx"]
            ticks = ((st["grain"][oi] + 0.47 * int(t * 4)) % 1.0) < 0.055 * ear.air
            paint(rgb, oi, c["acid"], ticks.astype(np.float32) * virus * go * 0.85)

    # Global pre-drop fade
    rgb *= s.light

    # =========================================================================
    # 5. FALLING AMBER LETTERS & AVALANCHE (Hero motion drawn crisp on top!)
    # =========================================================================
    for post_id, py, _vy, _cell_idx, is_av in st["falling"]:
        idx, post_y, glyph, post_w = st["posts"][post_id]
        # Crisp bright falling letter block + short amber streak trailing slightly above it
        dy = post_y - py
        head = np.clip((0.14 - np.abs(dy)) * 14.0, 0.0, 1.0)
        tail = np.clip(1.0 - dy / 0.34, 0.0, 1.0) * (dy > 0.04) * glyph * 0.48
        w_fall = alive * s.hero_light * (1.20 if post_id in (0, 1) else 0.85) * (1.25 if is_av else 1.0)
        stamp_over(rgb, idx, c["gold"], head * w_fall)
        paint(rgb, idx, c["amber"], tail * w_fall)

    # Hero voice highlight in the drop: bright acid-lime infected cursor racing up both front posts!
    if virus > 0.35 and (st["voice"] > 0.12 or h.on):
        cur_y = -0.95 + ((t * 1.45) % 2.0)
        for p_id in (0, 1):
            idx, post_y, glyph, _ = st["posts"][p_id]
            pkt = np.clip((0.24 - np.abs(post_y - cur_y)) * 10.0, 0.0, 1.0) * glyph
            stamp_over(rgb, idx, c["acid"], pkt * virus * alive * s.hero_light * (0.65 + 0.65 * st["voice"]))

    f.light("crash", c["virus"], 0.25 + 0.75 * virus)
    f.light("purge", c["amber"], 0.25 + 0.75 * amber_mode)
