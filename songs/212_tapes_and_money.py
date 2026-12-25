"""A bank vault full of cassettes. Every edge is a shelf of ten coloured tape spines with dark gaps.

The count: each note of the tune pulls the next spine out, white hot, and its tray slides through the
three shelves beside it. Ten notes fill a shelf, a paper band snaps round it and the count moves on.
The intro stocks one shelf at a time, a spine a beat. In the drop a corner deals spines down its three
edges, one a beat, and they stack up at the far ends; then notes are riffled like a bill counter, sheets
hinged on one edge; then two reels turn on facing sides with tape running between them.
The breakdown is the locked door: a cold combination dial ticking to and fro, bolts in the posts.
Before a drop the light drains into one corner. Then each drop throws a solid block for one beat, cracks it
into spines on the next, and sends the pieces flying. The first is a corner of shelves in tape colours. Out
of the breakdown it's two corners, banknote green against gold. The next is a tilted brick of cash with a
paper band round it, thumbed open into layers. The last is two giant cassettes ramming into each other,
white where they overlap; those two then keep swapping places, a jerk a beat, and in the late choruses the
bill counter turns from two hinges at once. The cash pad stands a green brick of notes across the cube, any time.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Tapes & Money", "artist": "TEED", "bpm": 127, "seconds": 220}
SWATCHES = {"paper": "#fff0cf", "orange": "#ff5a08", "teal": "#00b8a0", "pink": "#ff1868", "yellow": "#ffb400",
            "note": "#12d84a", "mint": "#6dff9a", "steel": "#2448ff"}
KNOBS = {"count": Knob(1.0, 0, 1.5), "vault": Knob(1.0, 0.2, 1.4)}
PADS = {"burst": Pad("fire", "orange"), "cash": Pad("hold", "note")}
TAPES, CASH = ("orange", "teal", "pink", "yellow"), ("note", "yellow", "mint", "note")
SLOTS = 10
# What each drop goes through, eight bars at a time
ACTS = {"corner": ("deal", "riffle", "reels", "deal", "reels", "riffle"),
        "pair": ("riffle", "reels", "deal", "riffle"),
        "brick": ("swap", "riffle", "deal", "reels"),
        "crash": ("swap", "riffle", "reels", "swap")}


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = np.clip((p[np.arange(cube.n), axis] + 1) / 2, 0, 0.9999)
    slot = (u * SLOTS).astype(int)
    cell = g.edge * SLOTS + slot
    mid = np.zeros((12 * SLOTS, 3))
    np.add.at(mid, cell, p)
    mid /= np.maximum(np.bincount(cell, minlength=len(mid)), 1)[:, None]
    # Sheets hinged on each of the four edges that run along x: the angle and distance from the hinge
    leaves = []
    for up, out in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        a, b = 1 - up * g.y, 1 - out * g.z
        leaves.append((np.arctan2(a, b) / (np.pi / 2), np.hypot(a, b) > 0.55))
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "at": g, "axis": axis, "slot": slot, "cell": cell, "u": u,
        "spine": (np.abs(u * SLOTS % 1 - 0.5) < 0.37).astype(np.float32),
        "gap": [np.linalg.norm(mid - c, axis=1) / 2 for c in np.sign(cube.corner_xyz)],
        "deck": cube.rng.integers(0, 4, 12 * SLOTS), "leaves": leaves,
        "wheel": np.arctan2(g.y, g.z) / (2 * np.pi) % 1.0,
        "edge_axis": np.array([axis[g.edge == e][0] for e in range(12)]),
        "count": -1, "shelf": np.zeros(12 * SLOTS), "white": np.zeros(12 * SLOTS), "tray": 0.0, "band": 0.0,
        "full": 0, "stock": np.zeros(12 * SLOTS), "stocked": 0, "cards": [], "dealer": 0, "dealt": 0,
        "sheets": [], "hinge": 0, "tape": 0.0, "dial": 0.0, "dial_to": 0.0, "burst": 9.0, "thump": 0.0,
        "locked": False, "paid": False, "tapes": 0, "cash": 0,
        "show": "corner", "xyz": np.stack((g.x, g.y, g.z), 1).astype(np.float32) * 1.3,
    }


def render(f, rgb):
    s, g, h, k = f.state, f.state["at"], f.state["hero"], f.knob
    sc = s["score"].follow(f, h)
    ear, c = sc.ear, f.colour
    beats = 0.0 if f.freeze else f.dt / sc.span
    if f.discontinuity:
        s["cards"].clear(), s["sheets"].clear()
        for name in ("shelf", "white", "stock"):
            s[name][:] = 0
        s["burst"], s["tray"], s["band"] = 9.0, 0.0, 0.0
        s["locked"] = s["paid"] = False
    alive = min(1.0, 3 * f.energy)
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-beats / 0.35)
    thump, spine, cell = s["thump"], s["spine"], s["cell"]
    # Out of a breakdown the vault pays out in cash. Any other drop is tape.
    s["locked"] = s["locked"] or sc.calm > 10
    if sc.drop:
        s["paid"], s["locked"] = s["locked"], False
        s["cash" if s["paid"] else "tapes"] += 1
        s["show"] = (("brick", "pair") if s["paid"] else ("crash", "corner"))[s["cash" if s["paid"] else "tapes"] % 2]
    cash = f.pad["cash"].held or s["paid"]
    tint = np.array([c[n] for n in (CASH if cash else TAPES)])
    acts = ACTS[s["show"]]
    act = "vault" if sc.drive < 0.4 else "stock" if not sc.drops else acts[int(sc.scene) % len(acts)]
    level = alive * k["vault"] * (0.78 + 0.45 * thump) * (1 - 0.25 * h.shine)

    # --- stocking the shelves: one spine a beat, and only the last shelf or so stays lit
    s["stock"] *= np.exp(-beats / 9)
    if ear.beat and act == "stock":
        n = s["stocked"]
        s["stocked"] += 1
        s["stock"][(n // SLOTS * 5 % 12) * SLOTS + n % SLOTS] = 1.0
    if act == "stock":
        rgb += tint[s["deck"][cell]] * (spine * s["stock"][cell] * level)[:, None]

    # --- the deal: a corner, and the one across the cube from it, send a spine down each edge
    if ear.beat and act == "deal":
        n = s["dealt"] % 8
        if n == 0:
            s["dealer"] = (s["dealer"] + 3) % 8
            for card in s["cards"]:
                card[3] = min(card[3], 1.0)
        s["dealt"] += 1
        for turn in range(3):
            a = s["dealer"] ^ (7 if n % 2 else 0)
            s["cards"].append([a, a ^ (4, 2, 1)[turn], 0.0, 99.0, 0.95 - 0.115 * (n // 2), (n // 2 + turn) % 4])
    for card in s["cards"]:
        card[2] += beats
        card[3] = card[3] - beats if act == "deal" else min(card[3], 1.0) - beats
    s["cards"] = [card for card in s["cards"] if card[3] > 0][-48:]
    for a, b, age, left, stop, hue in s["cards"]:
        idx, along = f.cube.route(a, b)
        at = stop * (1 - max(0.0, 1 - age / 0.8) ** 2)
        body = np.abs(along - at) < 0.045 * f.size
        power = (0.7 + 0.8 * np.exp(-age / 0.7)) * min(1.0, left)
        rgb[idx] += tint[hue] * (body * power * level)[:, None]

    # --- the bill counter: a sheet turned on its hinge every half beat
    if act == "riffle":
        if ear.beat:
            if ear.beats % 8 == 0:
                s["hinge"] = (s["hinge"] + 1) % 4
            # Late on, every other sheet turns on the hinge across the cube, against the first
            other = (s["hinge"] + 2) % 4 if sc.drops > 2 else s["hinge"]
            s["sheets"] += [[-0.0, s["hinge"], ear.beats % 4], [-0.5, other, (ear.beats + 1) % 4]]
    for sheet in s["sheets"]:
        sheet[0] += beats
    s["sheets"] = [one for one in s["sheets"] if one[0] < 2.2][-10:]
    for age, hinge, hue in s["sheets"]:
        if age > 0:
            angle, far = s["leaves"][hinge]
            x = min(age / 2, 1.0)
            turn = x * x * (3 - 2 * x)
            sheet = (np.abs(angle - turn) < 0.045 * f.size) & far
            rgb += tint[hue] * (sheet * level * 1.1 * min(1.0, (2.2 - age) * 4))[:, None]

    # --- reels: a pack of tape on each side, one winding down as the other fills
    s["tape"] += beats * (-1 if f.reverse else 1)
    if act == "reels":
        wound = 0.5 - 0.5 * np.cos(np.pi * s["tape"] / 16)
        side = s["axis"] != 0
        for right, pack, hue in ((False, 1 - wound, 0), (True, wound, 1)):
            teeth = (s["wheel"] * 3 - s["tape"] * 0.375) % 1.0 < 0.12 + 0.36 * pack
            rgb += tint[hue] * (side * ((g.x > 0) == right) * teeth * level)[:, None]
        run = (s["u"] * 2.5 - s["tape"] * 0.5) % 1.0 < 0.22
        rgb += tint[3] * (~side * run * ((g.y > 0) == (g.z > 0)) * level * 0.9)[:, None]

    # --- the swap: two cassettes on opposite arms, a jerk a beat, white as they pass through each other
    if act == "swap":
        step = s["tape"] // 1 + min(1.0, (s["tape"] % 1) / 0.35)
        there = []
        for turn, up in ((step * np.pi / 8, 0.45), (np.pi - step * np.pi / 8, -0.45)):
            at = (1.25 * np.cos(turn), up, 1.25 * np.sin(turn))
            there.append(inside(box(turned(s["xyz"], turn, at=at), 0.62, 1.0, 1.6)))
        both = there[0] * there[1]
        for one, hue in zip(there, (0, 1) if cash else (2, 1)):
            rgb += tint[hue] * (one * (1 - both) * (0.75 + 0.25 * spine) * level)[:, None]
        rgb += c["paper"] * (both * level * 1.2)[:, None]

    # --- the locked door: a dial that ticks to and fro, and bolts that draw back as the drop comes
    if act == "vault":
        if s["tape"] // 2 != (s["tape"] - beats) // 2:
            n = int(s["tape"] // 2)
            s["dial_to"] += (0.19 if n // 4 % 2 else -0.125)
        s["dial"] += (s["dial_to"] - s["dial"]) * (1 - np.exp(-beats / 0.12))
        off = np.abs((g.around - s["dial"] + 0.5) % 1.0 - 0.5)
        rgb += c["steel"] * ((off < 0.035) * alive * 1.1)[:, None]
        ticks = (g.y > 0.9) * ((g.around * 20) % 1.0 < 0.22)
        rgb += c["steel"] * (ticks * alive * 0.35)[:, None]
        bolt = 0.42 * np.clip((sc.togo - 2) / 14, 0, 1)
        rgb += c["yellow"] * (g.post * (np.abs(g.y) < bolt) * spine * alive * 0.3)[:, None]

    # --- the door goes: spines light and go out again in a shell flying from the corner
    if sc.drop or f.pad["burst"].pressed:
        s["burst"] = 0.0
        s["dealt"] = 0
    s["burst"] += beats
    if sc.togo < 4 and sc.calm <= 10:  # the light drains into the corner the drop will come out of
        rgb *= (s["gap"][0][cell] < 0.25 + sc.togo * 0.3)[:, None]
    if s["burst"] < 7:
        rgb *= 0.0 if s["burst"] < 2 else min(1.0, max(0.0, s["burst"] - 3) / 2)
        blast(s, rgb, tint, c, alive)
    rgb *= sc.light

    # --- the cash pad: a brick of notes with a paper band stands across the cube and turns a jerk a beat
    if f.pad["cash"].held:
        step = s["tape"] // 1 + min(1.0, (s["tape"] % 1) / 0.35)
        brick = turned(s["xyz"], np.pi / 4 + step * np.pi / 8)
        lit = np.abs(brick[:, 0]) < 0.42
        rgb *= np.where(lit, 0.0, 0.5)[:, None]
        rgb += np.where((np.abs(brick[:, 1]) < 0.2)[:, None], c["paper"], c["note"]) * (lit * (0.8 + 0.3 * thump))[:, None]

    # --- the count, always on top
    if h.note:
        s["count"] += 1
        n = s["count"] % (12 * SLOTS)
        if n % SLOTS == 0:
            s["shelf"][:] = 0
        s["shelf"][n] = s["white"][n] = s["tray"] = 1.0
        if n % SLOTS == SLOTS - 1:
            s["band"], s["full"] = 1.0, n // SLOTS
    s["white"] *= np.exp(-beats / 0.5)
    if not h.on:
        s["tray"] *= np.exp(-beats / 0.3)
    s["band"] *= np.exp(-beats / 0.8)
    if s["count"] >= 0:
        n = s["count"] % (12 * SLOTS)
        power = k["count"] * alive * sc.hero_light
        here = g.edge == n // SLOTS
        if sc.light < 0.6 and sc.calm <= 10:
            power *= sc.light
        rgb[here] *= 0.15 if s["burst"] > 1 else 1.0  # the shelf being counted is cleared of everything else
        lit = spine * s["shelf"][cell]
        hot = s["white"][cell]
        # Behind the locked door the tapes have lost their colour
        ink = c["steel"] * 1.2 if act == "vault" and not f.pad["cash"].held else tint[s["deck"][cell]]
        rgb += ink * (lit * (1 - hot) * 0.85 * power)[:, None]
        rgb += c["paper"] * (spine * hot * 1.4 * power)[:, None]
        tray = (s["axis"] == s["edge_axis"][n // SLOTS]) & (s["slot"] == n % SLOTS) & ~here
        rgb += c["paper"] * (tray * spine * s["tray"] * 0.9 * power)[:, None]
        rgb += c["paper"] * ((g.edge == s["full"]) * s["band"] * power)[:, None]
    f.light("burst", c["orange"], 0.2 + 0.8 * thump)
    f.light("cash", c["note"], 1.0 if cash else 0.3)


def blast(s, rgb, tint, c, alive):
    """The drop. One beat of solid block, one beat cracked into spines, then five of flying pieces."""
    b, show, cell, spine, xyz = s["burst"], s["show"], s["cell"], s["spine"], s["xyz"]
    crack = 1.0 if b < 1 else spine
    fade = min(1.0, (7 - b) / 1.5) * alive * 1.2
    out = max(0.0, b - 2)
    if show in ("corner", "pair"):
        near = [s["gap"][0], s["gap"][7]] if show == "pair" else [s["gap"][0]]
        for n, d in enumerate(near):
            if b < 2:
                lit = d < (0.96 if show == "pair" else 1.12)
                ink = tint[(1, 0)[n]] if show == "pair" else tint[np.array((3, 2, 0, 1))[s["axis"]]]
                rgb += ink * (lit[cell] * crack * fade)[:, None]
            else:  # a new shell every two beats, two corners a beat apart, hard front and tail
                behind = ((out + n) % 2) * 1.0 + 0.3 - d
                shell = (behind > 0) & (behind < (0.5 if show == "pair" else 0.55))
                ink = tint[(1, 0)[n]] if show == "pair" else tint[s["deck"][cell]]
                rgb += ink * (shell[cell] * (1.0 if show == "pair" else spine) * fade)[:, None]
    elif show == "brick":
        jerk = b // 1 + min(1.0, b % 1 / 0.3) - 1 if b >= 1 else 0.0
        p = turned(xyz, 0.35, 0.0, 0.5 + jerk * np.pi / 8)
        band = np.abs(p[:, 0]) < 0.38
        # The stack of notes, then the same stack thumbed open into ever wider layers
        lit = np.abs(p[:, 1]) < 0.72 + 0.06 * out
        if b >= 1:
            gap = 0.24 + 0.05 * out
            lit = lit & (np.abs(p[:, 1] / gap % 1 - 0.5) < 0.34 - 0.03 * out)
        rgb += np.where(band[:, None], c["paper"], np.where((p[:, 0] > 0)[:, None], tint[0], tint[1])) * (lit * fade)[:, None]
    else:
        push = 1 - (1 - min(b, 1.0)) ** 3
        reach = 0.65 * push - 0.1 - 0.22 * out
        one = inside(box(turned(xyz, 0.0, 0.0, 0.15, (reach - 1.3, 0.95, 0.0)), 1.3, 0.95, 1.7))
        two = inside(box(turned(xyz, 0.0, 0.0, -0.15, (1.3 - reach, 0.0, 1.3)), 1.3, 1.8, 1.4))
        both = one * two
        rgb += tint[2] * (one * (1 - both) * crack * fade)[:, None]
        rgb += tint[1] * (two * (1 - both) * crack * fade)[:, None]
        rgb += c["paper"] * (both * fade * 1.2)[:, None]
