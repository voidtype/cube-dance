"""A stack of discs, three pegs, and one rule, never a big one on a small one: heavy square rings in
graphite with hot-orange rims are piled on the first post, widest at the foot. One lifts, crosses
the top edge, comes down on the next post, clack. Small one, middle one, small one again, never a
wasted move, with the fourth post left bare. The drop does it at a speed no hand could, rings
flicking over the roof in a blur of orange, and lands on the last beat with the whole tower
standing on the third post."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Brainwork - Original Mix",
    "artist": "Mefjus",
    "bpm": 172.0,
    "seconds": 352,
}
SWATCHES = {
    "graphite": "#8290a6",
    "rim": "#ff6e0c",
    "clack": "#ffeca8",
    "blur": "#ff921c",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def _build_hanoi_moves(n=4):
    """Return exact Towers of Hanoi (src, dst, disc) moves and peg stacks before each move."""
    moves = []
    def rec(k, a, c, b):
        if k == 0:
            return
        rec(k - 1, a, b, c)
        moves.append((a, c, k))
        rec(k - 1, b, c, a)
    rec(n, 0, 2, 1)
    # Build forward + return so it loops seamlessly forever
    pegs = [list(range(n, 0, -1)), [], []]
    seq = []
    for src, dst, disc in moves:
        snap = [list(p) for p in pegs]
        pegs[src].pop()
        pegs[dst].append(disc)
        seq.append((src, dst, disc, snap, len(pegs[src]), len(pegs[dst]) - 1))
    # Return from peg 2 -> peg 0
    ret = []
    def rec2(k, a, c, b):
        if k == 0:
            return
        rec2(k - 1, a, b, c)
        ret.append((a, c, k))
        rec2(k - 1, b, c, a)
    rec2(n, 2, 0, 1)
    for src, dst, disc in ret:
        snap = [list(p) for p in pegs]
        pegs[src].pop()
        pegs[dst].append(disc)
        seq.append((src, dst, disc, snap, len(pegs[src]), len(pegs[dst]) - 1))
    return seq


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    # Three Hanoi pegs: Peg 0 = front-left, Peg 1 = front-right, Peg 2 = back-right (4th back-left post left bare!)
    peg0 = np.flatnonzero(at.post & (px < 0) & (pz > 0))
    peg1 = np.flatnonzero(at.post & (px > 0) & (pz > 0))
    peg2 = np.flatnonzero(at.post & (px > 0) & (pz < 0))
    pegs = (peg0, peg1, peg2)
    peg_ys = tuple(np.ascontiguousarray(((py[pg] + 1.0) * 0.5).astype(np.float32)) for pg in pegs)
    peg_w = (1.15, 1.15, 0.72)

    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    fr_u = np.ascontiguousarray(((px[front_roof] + 1.0) * 0.5).astype(np.float32))

    return {
        "hero": Hero("lead", 344, 549),
        "score": Score(),
        "pegs": pegs,
        "peg_ys": peg_ys,
        "peg_w": peg_w,
        "hanoi": _build_hanoi_moves(4),
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "fr_u": fr_u,
        "phase": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def _paint_disc(rgb, c, py_arr, post_idx, slot, disc_size, amp):
    """Paint one graphite disc with hot-orange rims at vertical slot (0..3) on a peg."""
    y0 = 0.12 + slot * 0.22
    half_h = 0.095 + 0.014 * disc_size
    dy = np.abs(py_arr - np.float32(y0))
    body = np.clip(1.0 - dy / np.float32(half_h), 0.0, 1.0)
    rim = np.clip(1.0 - np.abs(dy - np.float32(half_h * 0.72)) / np.float32(0.044), 0.0, 1.0)
    paint(rgb, c["graphite"], body * np.float32(1.05 * amp), post_idx)
    paint(rgb, c["rim"], rim * np.float32(1.28 * amp), post_idx)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    solve = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - solve
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    pegs = st["pegs"]
    peg_ys = st["peg_ys"]
    peg_w = st["peg_w"]
    hanoi = st["hanoi"]

    # --- 1. QUIET / VERSES: EXACT 4-DISC TOWERS OF HANOI, ONE MOVE EVERY 4 BEATS ---------------
    if calm > 0.03:
        sc = vis * calm * narrow
        move_i = int(st["phase"] // 4.0) % len(hanoi)
        u4 = (st["phase"] % 4.0) / 4.0
        src, dst, disc, snap, src_slot, dst_slot = hanoi[move_i]

        # Paint all stationary discs sitting on the 3 pegs
        for pg_i in range(3):
            stack = snap[pg_i]
            top_skip = (pg_i == src)
            for sl, d_sz in enumerate(stack):
                if top_skip and sl == len(stack) - 1:
                    continue
                _paint_disc(rgb, c, peg_ys[pg_i], pegs[pg_i], sl, d_sz, sc * peg_w[pg_i])

        # Animate the moving disc: lift (0..0.32) -> cross roof (0.32..0.68) -> drop & clack (0.68..1.0)!
        if u4 < 0.32:
            lu = u4 / 0.32
            y_cur = (0.12 + src_slot * 0.22) * (1.0 - lu) + 0.94 * lu
            dy = np.abs(peg_ys[src] - np.float32(y_cur))
            paint(rgb, c["rim"], np.clip(1.0 - dy / np.float32(0.11), 0.0, 1.0) * np.float32(1.25 * sc * peg_w[src]), pegs[src])
        elif u4 < 0.68:
            cu = (u4 - 0.32) / 0.36
            x_u = cu if src < dst else (1.0 - cu)
            paint(rgb, c["rim"], np.clip(1.0 - np.abs(st["fr_u"] - np.float32(x_u)) / np.float32(0.22), 0.0, 1.0) * np.float32(1.25 * sc), st["front_roof"])
        else:
            du = (u4 - 0.68) / 0.32
            y_dst = 0.12 + dst_slot * 0.22
            y_cur = 0.94 * (1.0 - du) + y_dst * du
            dy = np.abs(peg_ys[dst] - np.float32(y_cur))
            paint(rgb, c["rim"], np.clip(1.0 - dy / np.float32(0.11), 0.0, 1.0) * np.float32(1.25 * sc * peg_w[dst]), pegs[dst])
            if du > 0.78:
                # Crisp CLACK flash on landing!
                paint(rgb, c["clack"], np.clip(1.0 - dy / np.float32(0.14), 0.0, 1.0) * np.float32(1.15 * sc), pegs[dst])

        # Machined graphite base & subtle transfer rail connecting the 3 pegs
        paint(rgb, c["graphite"], (0.52 + 0.20 * bass) * sc, st["front_floor"])
        paint(rgb, c["graphite"], (0.34 + 0.14 * drive) * sc, st["front_roof"])

    # --- 2. THE DROP: SUPERHUMAN SPEED — ORANGE BLUR OVER ROOF -> LANDS ON 3RD POST! -----------
    if solve > 0.03:
        cyc16 = st["phase"] % 16.0
        s_pow = (0.95 + 0.32 * drive + 0.28 * bass) * solve * vis

        if cyc16 < 13.5:
            # Blazing orange blur of rings flicking back and forth across the roof at superhuman speed!
            blur_w = np.float32(0.50) + np.float32(0.50) * np.sin(st["fr_u"] * np.float32(14.0) - np.float32(st["phase"] * 6.5))
            paint(rgb, c["blur"], blur_w * np.float32(1.22 * s_pow), st["front_roof"])
            paint(rgb, c["rim"], (np.float32(1.0) - blur_w) * np.float32(0.85 * solve * vis), st["front_roof"])

            # Rapid-fire Hanoi stacks cycling across all 3 pegs (4th post stays bare!)
            fast_i = int(st["phase"] * 1.5) % len(hanoi)
            _, _, _, snap, _, _ = hanoi[fast_i]
            for pg_i in range(3):
                for sl, d_sz in enumerate(snap[pg_i]):
                    _paint_disc(rgb, c, peg_ys[pg_i], pegs[pg_i], sl, d_sz, 1.15 * solve * vis * peg_w[pg_i])
        else:
            # LANDS ON THE LAST BEAT with the entire 4-disc tower standing tall on Peg 1 & Peg 2!
            clack_env = math.exp(-(cyc16 - 13.5) / 1.2)
            for sl, d_sz in enumerate((4, 3, 2, 1)):
                _paint_disc(rgb, c, peg_ys[1], pegs[1], sl, d_sz, 1.25 * solve * vis)
                _paint_disc(rgb, c, peg_ys[2], pegs[2], sl, d_sz, 0.95 * solve * vis)
            paint(rgb, c["clack"], 1.15 * clack_env * solve * vis, st["front_corners"])
            paint(rgb, c["rim"], 0.72 * solve * vis, st["front_roof"])

        paint(rgb, c["graphite"], (0.64 + 0.34 * bass) * solve * vis, st["front_floor"])

    # --- 3. 172 BPM MEFJUS NEUROFUNK DRUMS -----------------------------------------------------
    go = drive * alive * (0.18 + 0.78 * solve) * narrow
    if st["kick_t"] < 1.00 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        paint(rgb, c["rim"] if solve > 0.35 else c["graphite"], 0.64 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.80 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.28)
        paint(rgb, c["clack"], 0.78 * go * s_env, st["front_corners"])
        paint(rgb, c["blur"], 0.52 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Mefjus surgical neuro bass): rides on top via s.hero_light --------------
    if h.level > 0.22 and (solve > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * solve)
        paint(rgb, c["blur"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["clack"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
