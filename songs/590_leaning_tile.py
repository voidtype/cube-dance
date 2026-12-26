"""One closed line of sixty-four ivory tiles runs floor, post, ceiling, post, twice, back to where it began.
A standing tile is a thin ivory tick. A tile that has fallen is a long block of lit mahogany.

Early on only the first floor edge stands there in the dark, and one tile leans, nudged a little further by each
note of the arpeggio, and doesn't go. While the drums play a draught runs down the row: each tile in turn rocks,
shows its mahogany side and settles again. On the drop a slab as tall as the cube tips over and hits the floor, and the
fall sets off from under it: two tiles a beat, so eight bars bring it home, where it pushes the first one again.
Tiles stand back up half a lap behind. Later drops start two falls that run apart and meet, then a line of giant
tiles that topple across the whole frame, then a fall that keeps leaping to the far side.
The varnished beam over the front reflects the row beneath it, and every kick makes the standing tiles nod.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Domino (Original Mix)", "artist": "Oxia", "bpm": 128.88, "seconds": 435}
SWATCHES = {"ivory": "#ffefd0", "mahogany": "#b01c04", "varnish": "#ff5a14", "pip": "#fff9ee"}
KNOBS = {"ivory": Knob(0.9, 0.2, 1.4), "wood": Knob(1.0, 0.2, 1.3), "trail": Knob(30, 10, 52)}
PADS = {"push": Pad("fire", "ivory"), "slab": Pad("fire", "mahogany")}

LOOP = [1, 5, 7, 6, 4, 0, 2, 3]  # every corner once: floor, post, ceiling, post, floor, post, ceiling, post
TILES, N = 8, 64
SLIM = 0.17  # how much of its place a standing tile fills


def setup(cube):
    # Where each light is along the line, 0 to 64. A corner belongs half to each of its two edges.
    where = np.full(cube.n, -9.0, np.float32)
    best = np.full(cube.n, 9.0)
    for i, a in enumerate(LOOP):
        idx, along = cube.route(a, LOOP[(i + 1) % 8])
        half = np.abs(along - 0.5)
        take = half < best[idx]
        where[idx[take]] = (i + np.clip(along[take], 0, 0.9999)) * TILES
        best[idx[take]] = half[take]
    # The front beam isn't on the line. It's polished, and reflects the row on the floor below.
    idx, along = cube.route(3, 7)
    bare = where[idx] < 0
    where[idx[bare]] = np.clip(along[bare], 0, 0.9999) * TILES
    dim = np.ones(cube.n, np.float32)
    dim[idx[bare]] = 0.55
    where = np.where(where >= 0, (where - 3) % N, where)  # the first tile stands out on the open edge
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": Place(cube), "where": where, "on": where >= 0, "dim": dim,
            "place": np.clip(where, 0, 63.999).astype(int), "part": np.clip(where, 0, 63.999) % 1.0,
            "front": 0.0, "lean": 0.12, "push": 0.0, "slab": 99.0, "hop": 0.0, "thump": 0.0, "calm": 0.0, "leap": 0,
            "sway": 0.0, "stood": 0.0, "act": 0, "ran": 0.0, "wind": 0.0}


def render(f, rgb):
    s, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    h = s["hero"]
    score = s["score"].follow(f, h)
    ear, beats = score.ear, f.dt / score.span
    if f.discontinuity:
        s.update(slab=99.0, ran=0.0, lean=0.12, calm=0.0)
    alive = min(1.0, 4 * f.energy)
    way = -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))

    s["slab"] += beats
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-beats / 0.3)
    s["hop"] = 1.0 if h.note else s["hop"] * np.exp(-beats / 0.3)
    ease("calm", float(score.calm > 3), 2.0, 0.3)
    if score.drop or f.pad["slab"].pressed or f.pad["push"].pressed:
        if not f.pad["push"].pressed:
            s["slab"] = 0.0
        if s["calm"] > 0.3 or s["ran"] == 0:
            s["front"], s["ran"] = 0.0, 1e-3
        s["act"] = max(0, score.drops - 1)
        s["ran"] = max(s["ran"], 1e-3)
    # Outside the drops the line keeps falling only while there's weight under it
    falling = s["ran"] > 0 and score.drive > 0.4 and score.drops + f.pad["push"].pressed + (s["ran"] > 0) > 0
    s["stood"] = 0.0 if falling else s["stood"] + beats
    if s["ran"] == 0 and score.drops and score.storm > 0.6 and score.drive > 0.8 and ear.beat:
        s["front"], s["ran"] = 0.0, 1e-3  # the weight is back without a drop: somebody pushes it again
    if s["ran"] > 0 and score.calm > 8 and score.since > 8:
        s["ran"] = 0.0  # they've all stood up again
        s["lean"] = 0.1
    step = 2 * beats * way if falling else 0.0
    s["front"] += step
    s["ran"] += abs(step)

    # --- how far over each tile is, 0 upright and 1 flat -----------------------------
    tiles = np.arange(N)
    kind = (s["act"] + (score.scene if score.storm > 0.6 else 0)) % 4 if score.drops else 0
    trail = k["trail"]
    over = np.zeros(N)
    head = np.zeros(N)
    if s["ran"] > 0:
        run = s["front"]
        if kind == 1:    # two falls leave from one place, meet across the cube, and part again
            fold = np.minimum(tiles, N - tiles)
            behind = [run % 32 - fold]
            behind.append(behind[0] + 32)
            trail = trail * 0.5
        elif kind == 3:  # every four tiles it leaps to the other side
            leap = (tiles + 32 * ((tiles // 4) % 2)) % N
            behind = [(run - leap) % N]
        else:
            behind = [(run * (1 if way > 0 else -1) - tiles * way) % N]
        for b in behind:
            b = np.where(b > s["ran"] + 0.5, -1.0, b)
            tip = np.clip(b / 1.1, 0, 1) ** 2 * np.clip((trail - b) / 1.5, 0, 1)
            over = np.maximum(over, tip)
            head = np.maximum(head, np.clip(1 - np.abs(b - 0.9) / 1.6, 0, 1))
    fade = np.exp(-max(0.0, s["stood"] - 2) / 4)
    over = over * fade

    # The one that leans. Each note nudges it, it rocks back, and near the drop it is all but gone.
    if h.note:
        s["push"] += 0.16
        s["lean"] = min(0.62, s["lean"] + 0.012)
    s["push"] *= np.exp(-beats / 0.35)
    s["sway"] += beats * 0.25
    near = np.clip(1 - score.togo / 16, 0, 1) if score.togo < 90 else ear.lift
    if s["ran"] == 0:
        rock = 0.05 * np.sin(2 * np.pi * s["sway"])
        over[0] = np.clip(s["lean"] + s["push"] + rock + 0.2 * near, 0, 0.88)
        # its neighbours feel the draught
        over[1:4] = np.array([0.35, 0.2, 0.1]) * s["push"] * 2

    # --- the line -----------------------------------------------------------------
    p, part = s["place"], s["part"]
    nod = 0.36 * s["thump"] * (tiles % 2 == ear.beats % 2) * (over < 0.12) * score.drive
    long = SLIM + (0.90 - SLIM) * over + nod
    body = s["on"] & (part > 0.04) & (part < 0.04 + long[p]) if way > 0 else s["on"] & (part < 0.96) & (part > 0.96 - long[p])
    # Before the first fall only the first edge stands. Each beat lets another tile of the line show.
    queue = (tiles + 3) % N
    shown = np.ones(N) if score.drops else np.clip(8 + score.opened - queue, 0, 1)
    if score.drops and s["ran"] == 0:
        shown = np.clip(8 + 56 * (1 - s["calm"]) - queue, 0, 1)
    stand = np.where(over < 0.12, 0.34 + 0.46 * s["thump"] * (tiles % 4 == ear.beats % 4), 0.0)
    ivory = stand + 1.1 * head + (0.9 * (over > 0.12) if s["ran"] == 0 else 0)
    if s["ran"] == 0:
        ivory[0] = 0.0
    wood = np.clip(over * 1.4 - 0.15, 0, 1) * (1 - head) * (0.42 + 0.20 * s["thump"])
    if s["ran"] == 0:
        wood[:] = 0
    # In a long drop the arpeggio plays back along the fallen tiles, four at a time
    lit = (tiles + int(s["front"])) % 8 == int(h.pitch * 7.9)
    gleam = wood * lit * s["hop"] * 1.6
    if s["ran"] == 0:  # its lit head reaches out over the gap, and the wood shows behind it
        out = 1.5 * over[0]
        near_it = s["on"] & (((s["where"] + 1) % N) < 3.5)
        from_it = (s["where"] + 1) % N - 1
        wooden = near_it & (from_it > -0.1) & (from_it < out)
        tip_ = near_it & (np.abs(from_it - out - 0.12) < 0.15)
        rgb *= (1 - (wooden | tip_))[:, None]
        rgb += c["varnish"] * (wooden * s["dim"] * alive * (0.55 + 0.45 * s["hop"]))[:, None]
        rgb += c["pip"] * (tip_ * s["dim"] * alive * 1.1)[:, None]
    if s["ran"] == 0 and not score.drops:  # the draught, two gusts round the line, gone in the last bar
        s["wind"] = (s["wind"] + beats) % 4
        gust = np.clip(np.cos(2 * np.pi * (tiles / 8 - s["wind"] / 4)) + 0.35, 0, 1.35) / 1.35
        hush = np.clip((score.togo - 3) / 3, 0, 1)
        side = 0.62 * gust * hush * score.drive * min(1.0, 0.35 + score.opened / 24)
        side[0] = 0.0
        back = s["on"] & (part > 0.04 + long[p]) & (part < 0.04 + long[p] + side[p])
        tone = back * s["dim"] * alive * (shown * (0.45 + 0.40 * s["thump"] + 0.25 * gust))[p]
        rgb += c["mahogany"] * tone[:, None] * 1.5
    small = 0.34 if kind == 2 and s["ran"] > 0 else 1.0
    level = (body * s["dim"] * alive * small)[:, None]
    rgb += c["ivory"] * (ivory * shown * k["ivory"])[p][:, None] * level
    rgb += c["mahogany"] * (wood * shown * k["wood"])[p][:, None] * level * 1.5
    rgb += c["varnish"] * (gleam * shown)[p][:, None] * level

    # --- giant tiles: walls right across the cube, falling into each other -----------------
    x, y = f.cube.xyz[:, 0] * way, f.cube.xyz[:, 1] + 1.3
    if kind == 2 and s["ran"] > 0:
        beat = s["front"] / 2 % 8
        for i in range(4):
            fall = np.clip((beat - i) / 1.2, 0, 1) ** 2 * np.clip((7.8 - beat) / 0.6, 0, 1)
            a = fall * (1.12 if i < 3 else 1.5)
            foot = -1.25 + 0.66 * i
            u, v = (x - foot) * np.sin(a) + y * np.cos(a), (x - foot) * np.cos(a) - y * np.sin(a)
            wall = (np.abs(v) < 0.13) & (u > -0.1) & (u < 2.15)
            tone = c["ivory"] * (1 - fall) + c["mahogany"] * 1.4 * fall
            rgb += tone * (wall * alive * fade * (0.62 + 0.3 * s["thump"]))[:, None]
            crown = wall & (u > 1.9)
            rgb += c["pip"] * (crown * alive * fade * 0.6)[:, None]
    # In a breakdown the great slab of the next drop stands at one side, and leans when it's nudged
    foot = -1.2
    if s["calm"] > 0.02 and score.drops + (score.togo < 90):
        a = 0.05 + 0.30 * near + 0.10 * s["push"] + 0.03 * np.sin(2 * np.pi * s["sway"])
        u, v = (x - foot) * np.sin(a) + y * np.cos(a), (x - foot) * np.cos(a) - y * np.sin(a)
        slab = (np.abs(v) < 0.15) & (u > -0.2) & (u < 2.75)
        rgb += c["mahogany"] * (slab * s["calm"] * alive * (0.45 + 0.4 * s["hop"]))[:, None]
        rgb += c["pip"] * (slab * (np.abs(u % 0.65 - 0.32) < 0.07) * s["calm"] * alive * 0.6)[:, None]
    rgb *= score.light

    # --- the slab of the drop -------------------------------------------------------------
    t = s["slab"]
    if t < 5:
        a = np.clip(t / 1.0, 0, 1) ** 2 * np.pi / 2
        a -= 0.16 * np.abs(np.sin(np.pi * (t - 1))) * np.exp(-2 * (t - 1)) if t > 1 else 0  # it bounces once
        u, v = (x - foot) * np.sin(a) + y * np.cos(a), (x - foot) * np.cos(a) - y * np.sin(a)
        slab = (np.abs(v) < 0.15) & (u > -0.2) & (u < 2.75)
        gone = np.clip((5 - t) / 2.5, 0, 1)
        rgb *= (1 - slab * gone)[:, None]
        rgb += (c["ivory"] * np.clip(1.6 - t, 0, 1) + c["mahogany"] * 1.3 * np.clip(t - 0.6, 0, 1)) * (slab * gone)[:, None]
        # pips on its face
        pip = slab & (np.abs(u % 0.65 - 0.32) < 0.07)
        rgb += c["pip"] * (pip * gone * 0.8)[:, None]
        if t > 1:  # the floor jumps: a ripple out along the sills from where the top landed
            ring = np.hypot(x - 1.3, f.cube.xyz[:, 2])
            rgb += c["varnish"] * ((np.abs(ring - 1.6 * (t - 1)) < 0.12) * (y < 0.35) * gone)[:, None]

    # The leaning tile stays lit when the rest has gone dark, and goes last
    if s["ran"] == 0 and score.light < 0.98:
        rgb += c["pip"] * (tip_ * alive * (1 - score.light) * score.hero_light)[:, None]
    f.light("push", c["ivory"], 0.2 + 0.8 * s["lean"])
