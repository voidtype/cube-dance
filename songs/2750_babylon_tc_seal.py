"""Babylon (TC Remix): a heavy-torque remix of the Babylonian cylinder seal, re-fired in royal
Ishtar Gate lapis glaze, molten gold and electric cyan. A cyan-rimmed roller descends from the top
front crown, ratcheting round the front face to stamp 16 bold cuneiform wedges and bass-split forks
into glazed lapis clay. Kicks hammer alternating gold press-bars forward along the lower depth rails,
while snares shear ivory chisels across the upper lintel. At the first drop the seal splits down the
middle into twin counter-rolling presses; the huge second drop unleashes four rollers and rotating
kiln reliefs across the cube."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Babylon - TC Remix", "artist": "DC Breaks, TC", "bpm": 174.0, "seconds": 217}
SWATCHES = {
    "lapis": "#1448ff",
    "cobalt": "#0a209e",
    "gold": "#ffaa00",
    "cyan": "#00eeff",
    "ivory": "#fff5d2",
}
KNOBS = {
    "chisel": Knob(1.0, 0.4, 1.6),
    "torque": Knob(1.0, 0.4, 1.8),
}
PADS = {
    "shatter": Pad("fire", "cyan"),
    "reverse": Pad("toggle", "gold"),
}


def _add(rgb, idx, tone, weight):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        sel = idx[lit]
        w = w[lit]
        for k in range(3):
            rgb[sel, k] += tone[k] * w


def _max(rgb, idx, tone, weight):
    w = weight.astype(np.float32, copy=False)
    lit = np.flatnonzero(w > 0.008)
    if lit.size:
        sel = idx[lit]
        w = w[lit]
        for k in range(3):
            rgb[sel, k] = np.maximum(rgb[sel, k], tone[k] * w)


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    outer = (np.abs(cube.xyz) > 1.27).sum(axis=1)

    # Front face perimeter (16 bold cuneiform cells going clockwise from top-front crown)
    face = np.flatnonzero((z > 0.76) & (cube.posts | cube.corners | (np.abs(x) < 0.85)))
    a, b = x[face], y[face]
    r = np.maximum(np.abs(a), np.abs(b)) + 1e-6
    # Start u=0 at top-front centre (b > 0, a = 0), going clockwise around front square
    u = np.where(
        np.abs(b) >= np.abs(a),
        np.where(b > 0, 1.0 + a / r, 5.0 - a / r),
        np.where(a > 0, 3.0 - b / r, 7.0 + b / r),
    ) * 2.0
    u = (u + 0.5) % 16.0
    cell = np.clip(u.astype(np.int32), 0, 15)
    local = (u - cell.astype(np.float32)).astype(np.float32)
    lane = (outer[face] * 0.5).astype(np.float32)

    # Depth rails (connecting front to back) split into lower/upper and left/right for alternating kick/snare
    depth_bot_l = np.flatnonzero(cube.rails & (x < -0.78) & (y < 0.0))
    depth_bot_r = np.flatnonzero(cube.rails & (x > 0.78) & (y < 0.0))
    depth_top_l = np.flatnonzero(cube.rails & (x < -0.78) & (y > 0.0))
    depth_top_r = np.flatnonzero(cube.rails & (x > 0.78) & (y > 0.0))
    depth_all = np.flatnonzero(cube.rails & (np.abs(x) > 0.78))

    # Rear posts & corners for glazed Ishtar Gate relief in drops
    rear = np.flatnonzero((z < -0.76) & (cube.posts | cube.corners) & (outer >= 1))
    rear_rails = np.flatnonzero((z < -0.76) & cube.rails)

    return {
        "score": Score(),
        "hero": Hero("lead", 300, 860),
        "face": face,
        "cell": cell,
        "u": u.astype(np.float32),
        "local": local,
        "lane": lane,
        "fx": a,
        "fy": b,
        "trim": cube.diagonals[face],
        "step": np.arange(16, dtype=np.int32),
        "heat": np.zeros(16, np.float32),
        "fork": np.zeros(16, bool),
        "depth_bot": [
            (depth_bot_l, cube.xyz01[depth_bot_l, 2].astype(np.float32)),
            (depth_bot_r, cube.xyz01[depth_bot_r, 2].astype(np.float32)),
        ],
        "depth_top": [
            (depth_top_l, cube.xyz01[depth_top_l, 2].astype(np.float32)),
            (depth_top_r, cube.xyz01[depth_top_r, 2].astype(np.float32)),
        ],
        "depth_all": depth_all,
        "depth_z": cube.xyz01[depth_all, 2].astype(np.float32),
        "depth_up": (y[depth_all] > 0),
        "rear": rear,
        "rear_y": cube.xyz01[rear, 1].astype(np.float32),
        "rear_rails": rear_rails,
        "rear_x": cube.xyz01[rear_rails, 0].astype(np.float32),
        # Dynamic state
        "clock": 0.0,
        "kick": 9.0,
        "kick_side": 0,
        "snare": 9.0,
        "snare_side": 0,
        "hit": 9.0,
        "split": 99.0,
        "shatter_cd": 0.0,
        "start": 0,
        "pitch": 0.5,
        "low": 0.0,
        "place": 1.0,
        "pos": 1.0,
        "recoil": 0.0,
        "quad": False,
        "drop_open": 0.0,
    }


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    if f.discontinuity:
        v.update(
            hero=Hero("lead", 300, 860),
            kick=9.0,
            snare=9.0,
            hit=9.0,
            split=99.0,
            start=0,
            place=1.0,
            pos=1.0,
            recoil=0.0,
            clock=0.0,
            quad=False,
            low=0.0,
            drop_open=0.0,
        )
        v["heat"].fill(0.0)
        v["fork"].fill(False)

    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt
    b = dt / s.span
    way_t = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.0 * f.energy)

    v["clock"] += b * way_t
    v["shatter_cd"] = max(0.0, v["shatter_cd"] - dt)
    if e.kick and v["kick"] > 0.45:
        v["kick"] = 0.0
        v["kick_side"] = 1 - v["kick_side"]
    else:
        v["kick"] += b
    if e.snap and v["snare"] > 0.45:
        v["snare"] = 0.0
        v["snare_side"] = 1 - v["snare_side"]
    else:
        v["snare"] += b

    # Smooth sub/bass envelope (TC's remix is huge sub: 0.62) — prevents >3/s flashing!
    v["low"] += (e.rumble - v["low"]) * (1.0 - np.exp(-dt / (0.10 if e.rumble > v["low"] else 0.28)))
    v["hit"] += b
    v["split"] += b
    v["recoil"] *= np.exp(-b / 0.25)

    pad_shatter = f.pad["shatter"].pressed and v["shatter_cd"] <= 0.0
    if s.drop or pad_shatter:
        if pad_shatter:
            v["shatter_cd"] = 0.42
        v.update(split=0.0, start=e.beats, place=1.0, pos=1.0, hit=0.0, recoil=0.8)
        v["quad"] = (s.drops >= 2) if s.drop else (v["quad"] or s.drops >= 2)
        if s.drop and f.track and f.track.phrase:
            v["quad"] = any(p.kind == "chorus" and p.time < f.track.phrase.time for p in f.track.phrases)
        v["heat"].fill(0.88)
        v["fork"][:] = (v["step"] % 2 == 0)

    age = v["split"]
    n, low = e.beats - v["start"], v["low"]
    fan = float(min(1.0, max(0.0, (10.0 - age) / 2.5)))
    raging = (s.storm > 0.50 and s.drops > 0) or fan > 0.05
    drop_goal = 1.0 if raging else 0.0
    v["drop_open"] += (drop_goal - v["drop_open"]) * (1.0 - np.exp(-b / (0.30 if drop_goal > v["drop_open"] else 1.8)))
    dopen = v["drop_open"]
    go = max(s.drive, fan)

    # Hold pre-drop build cleanly down over the last 8 beats so drops surge well over +10% brighter
    pre_drop = (s.togo < 8.5 and s.since > 12 and fan < 0.05)
    build_dim = float(0.24 + 0.76 * (np.clip((s.togo - 0.8) / 7.5, 0.0, 1.0) ** 1.35)) if pre_drop else 1.0

    # Scene progression every 8 bars (critical for the 88-second second drop!)
    style = (s.scene + int(v["quad"])) % 4
    turn = bool((n // 8 % 2) ^ int(f.pad["reverse"].active))
    way = -1.0 if turn else 1.0
    torque = float(k["torque"])

    # Roller advancement: TC ratcheting double-press with mechanical recoil on lead notes!
    v["heat"] *= np.exp(-b / (4.8 + 8.5 * go))
    note = h.note or (h.on and abs(h.pitch - v["pitch"]) > 0.20 and v["hit"] > 0.28)
    if note:
        v["hit"], v["pitch"] = 0.0, float(h.pitch)
        v["recoil"] = 0.65 * torque
        jump = 1 + int(h.pitch > 0.50) + int(style == 1 and raging)
        v["place"] += way * jump * (0.75 + 0.25 * torque)
    elif e.beat and v["hit"] > 0.95 and go > 0.35 and not pre_drop:
        v["place"] += way * (1.0 if not raging else (1.0 + 0.5 * (style == 2)))

    v["pos"] += (v["place"] - v["pos"]) * (1.0 - np.exp(-b / (0.11 / max(0.5, torque))))
    pos = v["pos"] - way * 0.35 * v["recoil"]

    # During drop arrival (age < 8 beats): seal shatters from top crown and rockets down both sides!
    if age < 8.0:
        roll = 8.0 * (1.0 - (1.0 - age / 8.0) ** 1.45)
        pos = 1.0 + way * roll
        v["place"] = v["pos"] = pos

    # Active cylinder seal rollers on the front face
    heads = [pos]
    if raging:
        if style == 0:
            heads.append(2.0 - pos)
        elif style == 1:
            heads.append(pos + 8.0)
        elif style == 2:
            heads.append(pos + 8.0)
            if v["quad"]:
                heads.extend((pos + 4.0, pos + 12.0))
        else:
            heads.append(2.0 - pos)
        if v["quad"] and (age < 12.0 or style in (0, 3)) and len(heads) < 4:
            heads.extend((pos + 8.0, 10.0 - pos))

    shine = float(max(np.exp(-v["hit"] / 0.48), 0.62 * h.level))
    for centre in heads:
        j = int(round(centre)) % 16
        v["heat"][j] = 1.0
        if note or fan > 0.1:
            v["fork"][j] = (v["pitch"] > 0.44) if fan < 0.1 else ((n + j) % 2 == 0)

    # --- 1. FRONT FACE: 16 GLAZED LAPIS & MOLTEN GOLD CUNEIFORM TABLET IMPRESSIONS ---------------
    i, cell, u = v["face"], v["cell"], v["u"]
    local = v["local"] if not turn else (1.0 - v["local"])
    hot = v["heat"][cell]

    # Bold cuneiform wedges: leading bevel is pure molten gold, body behind it is royal lapis (never mixed to white!)
    chisel = float(k["chisel"]) * (0.68 + 0.32 * build_dim)
    bevel = 0.15 + 0.08 * dopen
    width = np.clip((0.30 + 0.32 * v["lane"] + 0.18 * low + 0.12 * dopen) * chisel, 0.20, 0.78)
    slit = v["fork"][cell] & (np.abs(local - 0.44) < (0.06 + 0.07 * low))
    gold_zone = (local < bevel) & (hot > 0.12)
    lapis_zone = (local >= bevel) & (local < width) & ~slit & (hot > 0.12)

    baked = (0.34 + 0.36 * go + 0.32 * dopen + 0.18 * low) * (0.48 + 0.52 * hot) * build_dim * alive
    _add(rgb, i, c["lapis"], lapis_zone * baked)
    _add(rgb, i, c["gold"], gold_zone * (0.62 + 0.45 * dopen) * (0.50 + 0.50 * hot) * build_dim * alive)

    # Cool untouched clay ridges in raking light (deep royal cobalt so front stays architectural)
    ridge = (local < 0.14) & (hot <= 0.12)
    _add(rgb, i, c["cobalt"], ridge * (0.48 + 0.35 * go) * build_dim * alive)

    # --- 2. DEPTH RAILS: ALTERNATING KICK HYDRAULIC PRESS & SNARE CHISEL SHEAR -------------------
    # Kick: alternating left/right lower depth rail presses molten gold toward the crowd (z: 0 -> 1)
    if v["kick"] < 1.25 and go > 0.10 and not pre_drop:
        idx_k, dz = v["depth_bot"][v["kick_side"]]
        front_k = min(1.0, v["kick"] * 1.15)
        bar_k = (np.abs(dz - front_k) < (0.24 + 0.10 * low)) * float(np.clip(1.25 - v["kick"], 0.0, 1.0))
        _max(rgb, idx_k, c["gold"], bar_k * (0.78 + 0.25 * dopen) * go * alive)

    # Snare: alternating left/right upper depth rail shears backward in crisp cyan/ivory
    if v["snare"] < 1.05 and go > 0.12 and not pre_drop:
        idx_s, dz = v["depth_top"][v["snare_side"]]
        front_s = 1.0 - min(1.0, v["snare"] * 1.25)
        bar_s = (np.abs(dz - front_s) < 0.20) * float(np.exp(-v["snare"] / 0.45))
        _max(rgb, idx_s, c["cyan"], bar_s * (0.82 + 0.20 * dopen) * go * alive)
        _max(rgb, idx_s, c["ivory"], (np.abs(dz - front_s) < 0.08) * float(np.exp(-v["snare"] / 0.35)) * go * alive)

    # Glazed lapis & gold relief blocks along depth rails (sparse in driven verses, bold in drops)
    depth_vis = max(dopen, 0.38 * go * build_dim if s.drive > 0.35 else 0.0)
    if depth_vis > 0.04:
        dz_all = v["depth_z"]
        scroll = 0.28 * v["clock"] * way * (1.0 if style != 2 else -1.5)
        block_p = (dz_all * 3.0 + scroll + np.where(v["depth_up"], 0.5, 0.0)) % 1.0
        gold_cap = (block_p < (0.09 + 0.05 * dopen)) & (dz_all > 0.12)
        lapis_blk = (block_p >= (0.09 + 0.05 * dopen)) & (block_p < (0.28 + 0.16 * low + 0.10 * dopen)) & (dz_all > 0.12)
        _add(rgb, v["depth_all"], c["lapis"], lapis_blk * (0.58 + 0.30 * low) * depth_vis * alive)
        _add(rgb, v["depth_all"], c["gold"], gold_cap * (0.68 + 0.30 * dopen) * depth_vis * alive)

    # --- 3. REAR ISHTAR RELIEF (opens wide in drops — clear separation of gold cap & lapis body) -
    rear_vis = max(dopen, 0.22 * go * build_dim if s.drive > 0.55 and not pre_drop else 0.0)
    if rear_vis > 0.04:
        notch = (v["rear_y"] * (3.5 + 0.5 * style) + 0.28 * v["clock"] * way) % 1.0
        g_rear = notch < (0.10 + 0.04 * dopen)
        l_rear = (notch >= (0.10 + 0.04 * dopen)) & (notch < (0.30 + 0.20 * low + 0.08 * dopen))
        _add(rgb, v["rear"], c["lapis"], l_rear * (0.72 + 0.20 * dopen) * rear_vis * alive)
        _add(rgb, v["rear"], c["gold"], g_rear * (0.80 + 0.20 * dopen) * rear_vis * alive)
        if dopen > 0.08:
            rnotch = (v["rear_x"] * 3.5 - 0.32 * v["clock"] * way) % 1.0
            rg = rnotch < 0.09
            rl = (rnotch >= 0.09) & (rnotch < (0.28 + 0.16 * low))
            _add(rgb, v["rear_rails"], c["lapis"], rl * 0.65 * dopen * alive)
            _add(rgb, v["rear_rails"], c["gold"], rg * 0.72 * dopen * alive)

    # --- 4. PRE-DROP BLACKOUT & HERO LAYER (electric cyan + ivory cylinder seal rollers on front) -
    rgb *= s.light

    distance = np.full_like(u, 9.0)
    for centre in heads:
        off = np.abs(u - (centre + 0.5) % 16.0)
        np.minimum(distance, np.minimum(off, 16.0 - off), out=distance)

    radius = 0.76 + 0.24 * shine + 0.20 * fan
    body = distance < radius
    rims = np.abs(distance - radius * 0.78) < 0.11
    groove = np.abs(distance - radius * 0.30) < 0.075

    roller_light = (0.62 + 0.36 * shine + 0.22 * fan) * s.hero_light * max(alive, 0.24) * (build_dim ** 0.4)
    rgb[i] *= np.where(distance > radius + 0.22, 1.0, 0.05)[:, None]
    _max(rgb, i, c["cyan"], (body & ~groove) * 0.94 * roller_light)
    _max(rgb, i, c["ivory"], (rims | (distance < 0.16)) * 0.96 * roller_light)
    _max(rgb, i, c["gold"], v["trim"] * body * shine * 0.85 * s.hero_light * alive)

    f.light("shatter", c["cyan"], 0.25 + 0.75 * max(fan, dopen * 0.5))
    f.light("reverse", c["gold"], 0.20 + 0.80 * float(f.pad["reverse"].active))
