"""The triple jump: cobalt runway, three rising bounds on three shouted beats, sandy gold pit, white tape.

A deep cobalt-blue stadium runway runs across the front bottom rail up to a sharp white chalk
take-off board. On each run-up, an electric cyan-white sprinter accelerates along the front floor
edge and launches into hop, step, jump — three parabolic bounds, each longer and higher than the
last, landing on three shouted beats. Before the drop, the early attempts fall short across the
front face in crisp puffs of sandy gold. In the hushed build before a drop, the stadium narrows
down to the taut cobalt run-up and pulsing chalk take-off board.

At the drop it is the world-record attempt: three huge bounds vault once round the entire cube
frame, exploding into a wide sandy-gold landing plume on the front face while a crisp white
measuring tape with hash-marks snaps straight out from the take-off board to the mark. Kicks drive
the cobalt track, snares pop chalk distance ticks, and every shouted vocal flare stretches the mark.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Yeah 3x", "artist": "Chris Brown", "bpm": 130.0, "seconds": 241}
SWATCHES = {
    "cobalt": "#1462ff",
    "jumper": "#18e6ff",
    "sand": "#ffaa14",
    "chalk": "#f2f7ff",
    "foul": "#ff3222",
}
KNOBS = {
    "sand": Knob(1.0, 0.2, 1.8),
    "tape": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "bound": Pad("fire", "jumper"),
    "measure": Pad("hold", "chalk"),
}


def paint(rgb, tone, much, where=None):
    """Add colour only where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * a


def stamp(rgb, tone, much, where, mix=0.90):
    """Overwrite underlying colour cleanly so white tape and sandy gold stay sharp."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = where[lit]
        a = much[lit].astype(np.float32)
        keep = 1.0 - mix * np.clip(a, 0.0, 1.0)
        for k in range(3):
            rgb[idx, k] = rgb[idx, k] * keep + tone[k] * a


def corner_id(cube, sx, sy, sz):
    for i, xyz in enumerate(cube.corner_xyz):
        if (xyz[0] > 0) == (sx > 0) and (xyz[1] > 0) == (sy > 0) and (xyz[2] > 0) == (sz > 0):
            return i
    return 0


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    nx, ny, nz = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    FLB = corner_id(cube, -1, -1, 1)
    FRB = corner_id(cube, 1, -1, 1)
    FLT = corner_id(cube, -1, 1, 1)
    FRT = corner_id(cube, 1, 1, 1)
    BLB = corner_id(cube, -1, -1, -1)
    BRB = corner_id(cube, 1, -1, -1)
    BLT = corner_id(cube, -1, 1, -1)
    BRT = corner_id(cube, 1, 1, -1)

    # Runway: front bottom rail (primary) + left/right floor edges
    run_idx = np.flatnonzero((ny < -0.80) & (nz > 0.68))
    run_u = ((nx[run_idx] + 1.0) * 0.5).astype(np.float32)  # 0 at FLB -> 1 at FRB
    floor_idx = np.flatnonzero(ny < -0.80)
    floor_front = (nz[floor_idx] > 0.68).astype(np.float32)

    # Full perimeter path around the cube for the giant 3-bound world-record jump & measuring tape!
    # Unwrapped perimeter angle around y-axis starting at FLB (u=0 -> front -> right -> back -> left -> 1)
    # Using exact square perimeter coordinate so speed is uniform along all 4 sides
    big = np.maximum(np.abs(nx), np.abs(nz)) + 1e-6
    ax, az = nx / big, nz / big
    # Front (z=+1): x from -1 to +1 -> 0.00..0.25
    # Right (x=+1): z from +1 to -1 -> 0.25..0.50
    # Back  (z=-1): x from +1 to -1 -> 0.50..0.75
    # Left  (x=-1): z from -1 to +1 -> 0.75..1.00
    perim = np.where(
        az >= np.abs(ax),
        (1.0 + ax) * 0.125,
        np.where(
            ax >= np.abs(az),
            0.25 + (1.0 - az) * 0.125,
            np.where(
                az <= -np.abs(ax),
                0.50 + (1.0 - ax) * 0.125,
                0.75 + (1.0 + az) * 0.125,
            ),
        ),
    ).astype(np.float32)

    # Precomputed subsets for fast frame rendering
    front_idx = np.flatnonzero(nz > 0.68)
    top_idx = np.flatnonzero(ny > 0.80)
    post_idx = np.flatnonzero(at.post)
    rail_idx = np.flatnonzero(cube.rails)

    # Front take-off board near left-front (x around -0.58 on front bottom rail)
    board_idx = np.flatnonzero((nz > 0.68) & (ny < -0.78) & (np.abs(nx + 0.58) < 0.14))

    # Front-face routes for crisp measuring tape & vault arcs
    tape_route_f = cube.route(FLB, FRB)
    tape_route_r = cube.route(FRB, BRB)
    tape_route_u = cube.route(FLB, FLT)
    tape_route_t = cube.route(FLT, FRT)
    # Single outer rod on front bottom rail for razor-sharp measuring tape (so gold sand & cobalt stay visible too!)
    front_bot_tape = np.flatnonzero((nz > 0.88) & (ny < -0.88))
    tape_along = ((nx[front_bot_tape] + 1.0) * 0.5).astype(np.float32)

    return {
        "hero": Hero("voice", 320, 960),
        "score": Score(),
        "p": p,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "perim": perim,
        "run_idx": run_idx,
        "run_u": run_u,
        "floor_idx": floor_idx,
        "floor_front": floor_front,
        "front_idx": front_idx,
        "top_idx": top_idx,
        "post_idx": post_idx,
        "rail_idx": rail_idx,
        "board_idx": board_idx,
        "tape_routes": (tape_route_f, tape_route_r, tape_route_u, tape_route_t),
        "front_bot_tape": front_bot_tape,
        "tape_along": tape_along,
        "grain": at.grain.astype(np.float32),
        # dynamic state
        "clock": 0.0,
        "beat_c": 0,
        "cycle": 0.0,       # 0..8 beats per triple-jump attempt
        "last_bound": -1,
        "puffs": [],        # list of [x, y, z, age_beats, size, strength]
        "tape_snap": 0.0,   # 0..1 animated extension of white measuring tape
        "tape_age": 99.0,
        "tape_mark": 0.85,
        "kick": 9.0,
        "snare": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "big_mode": 0.0,
        "bound_cd": 9.0,
        "dir": 1.0,
    }


def add_puff(st, x, y, z, size, strength):
    st["puffs"] = st["puffs"][-4:] + [[float(x), float(y), float(z), 0.0, float(size), float(strength)]]


def draw_jumper_arc(rgb, st, px, py, pz, radius, tone, power, front_only=False):
    """Light the wireframe where the leaping athlete sphere cuts the edges."""
    if front_only:
        idx = st["front_idx"]
        q = st["p"][idx]
    else:
        idx = None
        q = st["p"]
    dx = q[:, 0] - np.float32(px)
    dy = q[:, 1] - np.float32(py)
    dz = q[:, 2] - np.float32(pz)
    d = np.sqrt(dx * dx + dy * dy + dz * dz)
    blob = np.clip(1.0 - d / max(0.18, radius), 0.0, 1.0) ** 1.3
    if idx is None:
        paint(rgb, tone, blob * power)
    else:
        stamp(rgb, tone, blob * power, idx, mix=0.88)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st["puffs"].clear()
        st.update(
            clock=0.0, beat_c=0, cycle=0.0, last_bound=-1, tape_snap=0.0,
            tape_age=99.0, kick=9.0, snare=9.0, bass=0.0, flare=0.0, big_mode=0.0,
        )

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = 0.22 + 0.78 * min(1.0, 3.2 * f.energy)
    k_sand = f.knob["sand"]
    k_tape = f.knob["tape"]

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["tape_age"] += beats
    st["bound_cd"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    if ear.beat:
        st["beat_c"] += 1

    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.45)

    # Drop: THE BIG ONE! World-record triple jump once round the whole frame + snapping white tape!
    if s.drop:
        st["big_mode"] = 1.0
        st["cycle"] = 0.0
        st["last_bound"] = -1
        st["tape_age"] = 0.0
        st["tape_snap"] = 0.0
        st["tape_mark"] = 0.96
        st["dir"] = 1.0 if (s.drops % 2 == 1) else -1.0
        add_puff(st, 0.95 * st["dir"], -1.25, 1.25, 1.05, 1.35)

    if f.pad["bound"].pressed and st["bound_cd"] > 0.35:
        st["bound_cd"] = 0.0
        st["cycle"] = 4.0  # jump immediately into hop-step-jump!
        add_puff(st, 0.2, -1.25, 1.25, 0.85, 1.2)

    raging = s.drops > 0 and (s.storm > 0.45 or s.since < 24)
    st["big_mode"] += ((1.0 if raging else 0.0) - st["big_mode"]) * (1.0 - np.exp(-beats / (0.35 if raging else 2.2)))
    big = st["big_mode"]

    # Pre-drop tightening: hold the stadium back over the last 8-12 beats before a drop!
    # Focuses down onto the cobalt runway & pulsing take-off board so every drop opens way brighter!
    build_hold = 0.0
    if not raging and s.togo < 12.0 and s.since > 8.0:
        build_hold = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))

    scene = (s.scene + max(0, s.drops - 1)) % 4 if raging else 0
    drive = s.drive
    dim = 1.0 - 0.58 * build_hold

    # --- Advance triple-jump cycle (8 beats per attempt) -----------------------------------------
    prev_cyc = st["cycle"]
    cyc_spd = 1.0 if not raging else (1.0 if scene != 3 else 1.33)
    st["cycle"] = (st["cycle"] + beats * cyc_spd) % 8.0
    cyc = st["cycle"]

    # --- 1. THE COBALT STADIUM RUNWAY & CHALK TAKE-OFF BOARD -------------------------------------
    fi = st["floor_idx"]
    # Crisp segmented stadium track lanes along the front bottom rail (and side rails during drops)
    lane_bias = np.where(st["floor_front"] > 0.5, 1.0, 0.14 + 0.50 * big)
    track_lvl = (0.48 + 0.34 * drive + 0.38 * big + 0.32 * ear.thump * max(drive, big)) * alive * lane_bias * dim
    # Keep cobalt crisp with subtle track lane dashes on the floor
    dash = np.where(st["floor_front"] > 0.5, 0.92, (np.sin(st["perim"][fi] * 48.0 - st["clock"] * 2.0) > -0.10).astype(np.float32))
    paint(rgb, c["cobalt"], dash * track_lvl * (0.85 + 0.28 * st["bass"]), fi)

    # White chalk take-off board near front-left (pulses taut on beats during the build!)
    bi = st["board_idx"]
    board_lvl = (0.72 + 0.35 * ear.thump + 0.35 * build_hold) * alive
    stamp(rgb, c["chalk"], np.full(bi.size, board_lvl, np.float32), bi, mix=0.95)
    # Tiny red foul-line edge glint on hard kicks during the run-up
    if st["kick"] < 0.35 and cyc < 4.0 and drive > 0.35:
        paint(rgb, c["foul"], np.full(bi.size, (0.35 - st["kick"]) * 2.0 * alive * dim, np.float32), bi)

    # --- 2. BEFORE DROP: RUN-UP -> HOP, STEP, JUMP (falls short on front face in sandy gold) -----
    # ---    IN DROP:     THE BIG ONE! Three giant bounds around the ENTIRE frame + white tape! ---
    d_sign = st["dir"]
    if not raging:
        if build_hold > 0.25:
            # Taut pre-drop sprint: athlete accelerates cleanly down the front cobalt rail toward take-off
            run_x = -1.25 + 2.35 * ((st["clock"] * 0.5) % 1.0)
            draw_jumper_arc(rgb, st, run_x, -1.26, 1.28, 0.42, c["jumper"], 1.15 * alive * s.hero_light, front_only=True)
        elif cyc < 4.0:
            # Beats 0..4: Cobalt run-up down the front floor edge from left (-1.28) to take-off board (-0.58)
            prog = cyc / 4.0
            rx = -1.28 + 0.72 * prog
            # Crisp runner dot + cobalt wake behind
            ru = st["run_u"]
            r_pos = (rx + 1.3) / 2.6
            wake = np.clip(1.0 - (r_pos - ru) / 0.22, 0.0, 1.0) * (ru <= r_pos)
            paint(rgb, c["jumper"], wake * (0.85 + 0.35 * ear.thump) * alive * dim, st["run_idx"])
            draw_jumper_arc(rgb, st, rx, -1.25, 1.28, 0.36, c["chalk"], 1.05 * alive, front_only=True)
            st["last_bound"] = -1
        else:
            # Beats 4..8: HOP (4..5), STEP (5..6), JUMP (6..7.5) — three rising arcs on the FRONT face!
            # Each arc is longer and higher than the last, landing with a puff of sandy gold!
            if cyc < 5.0:
                b_idx, u = 0, cyc - 4.0
                x0, x1, h_max = -0.58, -0.18, 0.65
            elif cyc < 6.2:
                b_idx, u = 1, (cyc - 5.0) / 1.2
                x0, x1, h_max = -0.18, 0.36, 1.35
            elif cyc < 7.6:
                b_idx, u = 2, (cyc - 6.2) / 1.4
                x0, x1, h_max = 0.36, 1.02, 2.25
            else:
                b_idx, u = 3, 1.0
                x0, x1, h_max = 1.02, 1.02, 0.0

            if b_idx != st["last_bound"] and b_idx in (1, 2, 3):
                # Just landed a bound -> puff of sandy gold!
                land_x = (-0.18, 0.36, 1.02)[b_idx - 1]
                p_sz = (0.48, 0.68, 0.92)[b_idx - 1]
                add_puff(st, land_x, -1.26, 1.28, p_sz, 0.95 + 0.25 * b_idx)
                st["last_bound"] = b_idx

            if b_idx < 3:
                jx = x0 + (x1 - x0) * u
                jy = -1.26 + h_max * (4.0 * u * (1.0 - u))
                draw_jumper_arc(rgb, st, jx, jy, 1.28, 0.52 + 0.14 * b_idx, c["jumper"], (1.15 + 0.35 * st["flare"]) * alive, front_only=True)
                # Crisp parabolic height-ring on front posts so every hop/step/jump reads clearly
                if jy > -0.7:
                    f_i = st["front_idx"]
                    arch_h = np.clip(1.0 - np.abs(st["ny"][f_i] - jy / 1.3) / 0.22, 0.0, 1.0)
                    paint(rgb, c["cobalt"], arch_h * 0.62 * alive * dim, f_i)
    else:
        # === THE DROP: ONCE ROUND THE ENTIRE FRAME IN THREE GIANT BOUNDS! ===
        # Beats 0..2: HOP (front face, perim 0.00 -> 0.28, climbs to y=+0.5)
        # Beats 2..4: STEP (right & back, perim 0.28 -> 0.64, climbs to y=+1.1)
        # Beats 4..6: JUMP (back, left & soaring high over front top -> lands on front pit perim 0.64 -> 1.18!)
        # Beats 6..8: LANDING + WHITE MEASURING TAPE SNAPS OUT TO THE MARK!
        if cyc < 2.0:
            b_idx, u = 0, cyc / 2.0
            p0, p1, h_max = 0.02, 0.28, 1.55
        elif cyc < 4.0:
            b_idx, u = 1, (cyc - 2.0) / 2.0
            p0, p1, h_max = 0.28, 0.64, 2.20
        elif cyc < 6.0:
            b_idx, u = 2, (cyc - 4.0) / 2.0
            p0, p1, h_max = 0.64, 1.16, 2.58
        else:
            b_idx, u = 3, (cyc - 6.0) / 2.0
            p0, p1, h_max = 1.16, 1.16, 0.0

        # Detect landing transitions for huge sandy-gold puffs + tape snap!
        if b_idx != st["last_bound"] and b_idx in (1, 2, 3):
            if b_idx == 1:
                add_puff(st, 1.26 * d_sign, -1.10, 1.22, 0.92, 1.25)
            elif b_idx == 2:
                add_puff(st, -0.35 * d_sign, -1.10, -1.22, 0.92, 1.15)
            elif b_idx == 3:
                # BIG LANDING RIGHT ON THE FRONT FACE! White tape snaps out to the mark!
                add_puff(st, 0.65 * d_sign, -1.05, 1.28, 1.35, 1.55)
                st["tape_age"] = 0.0
                st["tape_snap"] = 0.0
                st["tape_mark"] = 0.84 + 0.14 * min(1.0, h.level + 0.35 * st["flare"])
            st["last_bound"] = b_idx
        elif cyc < prev_cyc:
            st["last_bound"] = -1

        # Draw the giant bounding arc(s) slicing through the wireframe cube!
        if b_idx < 3:
            ang_p = ((p0 + (p1 - p0) * u) % 1.0)
            if d_sign < 0:
                ang_p = (0.25 - ang_p) % 1.0
            # Map perimeter coordinate to 3D position on cube walls
            def perim_to_xz(pr):
                if pr < 0.25:
                    return -1.3 + 2.6 * (pr / 0.25), 1.3
                if pr < 0.50:
                    return 1.3, 1.3 - 2.6 * ((pr - 0.25) / 0.25)
                if pr < 0.75:
                    return 1.3 - 2.6 * ((pr - 0.50) / 0.25), -1.3
                return -1.3, -1.3 + 2.6 * ((pr - 0.75) / 0.25)

            jx, jz = perim_to_xz(ang_p)
            jy = -1.26 + h_max * (4.0 * u * (1.0 - u))
            j_rad = 0.72 + 0.18 * b_idx + 0.15 * st["flare"]
            draw_jumper_arc(rgb, st, jx, jy, jz, j_rad, c["jumper"], 1.25 * alive)

            # Scene 1: Mirror Duel — second jumper bounds in opposite direction across the front!
            if scene == 1:
                jx2, jz2 = perim_to_xz((0.25 - ang_p) % 1.0)
                draw_jumper_arc(rgb, st, jx2, jy, jz2, j_rad * 0.90, c["cobalt"], 1.05 * alive)

            # Wake arc along perimeter behind the jumper so the bound trajectory reads as a bold sweeping arc!
            dp = ((ang_p - st["perim"]) * d_sign) % 1.0
            wake = (dp < 0.18) & (np.abs(st["ny"] - jy / 1.3) < 0.55)
            wake_a = wake.astype(np.float32) * np.clip(1.0 - dp / 0.18, 0.0, 1.0)
            paint(rgb, c["cobalt"], wake_a * (0.85 + 0.35 * ear.thump) * alive)

        # Scene 2: High-Vault Stadium Crown — top square lights progressively on hop, step, jump!
        if scene == 2:
            ti = st["top_idx"]
            tier = min(3, b_idx + 1) / 3.0
            crown = (np.abs(st["nx"][ti]) < 0.35 + 0.65 * tier) & (st["nz"][ti] > -0.35)
            paint(rgb, c["jumper"], crown.astype(np.float32) * (0.45 + 0.45 * ear.thump) * alive * big, ti)

        # Front stadium posts: cobalt altitude bars rising with the 3 bounds so the front is ALWAYS busy!
        pi = st["post_idx"]
        alt_h = -0.85 + (0.65 if b_idx == 0 else 1.25 if b_idx == 1 else 1.85)
        bar = np.clip((alt_h - st["ny"][pi]) * 4.0, 0.0, 1.0) * (st["ny"][pi] > -0.92)
        p_bias = np.where(st["nz"][pi] > 0.4, 1.0, 0.38)
        paint(rgb, c["cobalt"], bar * p_bias * (0.35 + 0.40 * ear.thump) * alive * big, pi)

    # --- 3. SANDY GOLD LANDING PUFFS (spray outward & upward from every landing spot!) -----------
    keep_puffs = []
    for puff in st["puffs"]:
        px, py, pz, age, sz, strn = puff
        age += beats
        if age < 3.0:
            puff[3] = age
            keep_puffs.append(puff)
            # Expanding sandy-gold dust shell lifting slightly upward as it dissipates
            rad = (0.22 + 0.85 * age * sz) * k_sand
            lift_y = py + 0.55 * age
            dx = st["p"][:, 0] - np.float32(px)
            dy = st["p"][:, 1] - np.float32(lift_y)
            dz = st["p"][:, 2] - np.float32(pz)
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            shell = np.clip(1.0 - np.abs(d - rad) / max(0.18, 0.32 * sz), 0.0, 1.0)
            core_s = np.clip(1.0 - d / max(0.20, 0.45 * sz), 0.0, 1.0) * np.exp(-age / 0.55)
            # Sandy sparkle grain
            sand_g = 0.65 + 0.35 * (st["grain"] > 0.35)
            fade = np.clip(1.0 - age / 3.0, 0.0, 1.0) * strn * alive
            paint(rgb, c["sand"], (shell * 0.85 + core_s * 0.75) * sand_g * fade)
    st["puffs"] = keep_puffs

    # --- 4. SNARE CHALK DISTANCE TICKS (sharp white stadium ticks on top/front edges) ------------
    if st["snare"] < 0.50 and (raging or drive > 0.45) and build_hold < 0.6:
        ti = st["top_idx"]
        ticks = (np.sin(st["nx"][ti] * 14.0 + st["nz"][ti] * 8.0) > 0.45).astype(np.float32)
        decay = np.exp(-st["snare"] / 0.16)
        fb = np.where(st["nz"][ti] > 0.3, 1.0, 0.35)
        paint(rgb, c["chalk"], ticks * decay * fb * (0.75 + 0.35 * big) * alive * dim, ti)

    rgb *= s.light

    # --- 5. THE WHITE MEASURING TAPE LINE: SNAPS OUT TO THE MARK ON THE DROP! --------------------
    # Snaps taut from the take-off board along the front runway rail with crisp hash-mark notches,
    # then retracts cleanly after 3 beats so the giant bounds and sandy-gold plumes dominate!
    tape_on = (st["tape_age"] < 3.2 and raging) or f.pad["measure"].held
    if tape_on:
        if f.pad["measure"].held:
            st["tape_snap"] = min(1.0, st["tape_snap"] + beats * 3.4)
            t_fade = 1.0
        else:
            st["tape_snap"] = min(1.0, st["tape_age"] / 0.38)  # snaps out taut in <half a beat!
            t_fade = float(np.clip((3.2 - st["tape_age"]) / 0.85, 0.0, 1.0))

        mark = st["tape_mark"] * st["tape_snap"]
        t_power = t_fade * (0.95 + 0.35 * st["flare"]) * alive * s.hero_light * k_tape

        # Crisp white measuring tape with ruler hash marks along the front bottom runway
        idx_f = st["front_bot_tape"]
        along_f = st["tape_along"]
        on_tape = along_f <= mark
        hashes = np.where((along_f * 12.0) % 1.0 < 0.62, 1.0, 0.10)
        pin = np.clip(1.0 - np.abs(along_f - mark) / 0.065, 0.0, 1.0)
        stamp(rgb, c["chalk"], (on_tape * hashes * 0.92 + pin * 1.15) * t_power, idx_f, mix=0.96)
        stamp(rgb, c["sand"], pin * t_power * 0.95, idx_f, mix=0.50)

        # Single bright distance marker flag on the front top rail at the exact mark x-coordinate
        if raging or f.pad["measure"].held:
            idx_t, along_t = st["tape_routes"][3]
            flag = np.clip(1.0 - np.abs(along_t - mark) / 0.09, 0.0, 1.0)
            tick_t = (along_t <= mark) & (((along_t * 8.0) % 1.0) < 0.24)
            stamp(rgb, c["chalk"], (flag * 1.15 + tick_t * 0.65) * t_power, idx_t, mix=0.90)

    # --- 6. HERO SHOUTED VOCAL FLARE ("Yeah! Yeah! Yeah!") on front corners ----------------------
    if st["flare"] > 0.08:
        fi_f = st["front_idx"]
        # Crisp electric cyan-white burst climbing the front posts on each shouted "Yeah!"
        shout_y = -0.8 + 1.6 * (1.0 - st["flare"])
        ring_v = np.clip(1.0 - np.abs(st["ny"][fi_f] - shout_y) / 0.20, 0.0, 1.0) * (np.abs(st["nx"][fi_f]) > 0.78)
        stamp(rgb, c["jumper"], ring_v * st["flare"] * alive * s.hero_light * (0.85 + 0.35 * big), fi_f, mix=0.88)

    f.light("bound", c["jumper"], 0.25 + 0.75 * max(big, st["flare"]))
    f.light("measure", c["chalk"], 0.25 + 0.75 * (1.0 if tape_on else 0.0))
