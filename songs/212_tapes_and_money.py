"""A bank vault full of cassettes. Every edge is a shelf of ten coloured tape spines with dark gaps.

The count: each note of the tune pulls the next spine out, white hot, and its tray slides through the
three shelves beside it. Ten notes fill a shelf, a paper band snaps round it and the count moves on.
The intro stocks one shelf at a time, a spine a beat. In the drop a corner deals spines down its three
edges, one a beat, and they stack up at the far ends; then notes are riffled like a bill counter, sheets
hinged on one edge; then two reels turn on facing sides with tape running between them.
The breakdown is the locked door: a cold combination dial ticking to and fro, bolts in the posts.
The first chorus bursts the shelves open from one corner, in tape colours. The drop after the breakdown
bursts from two corners at once in banknote green and gold and goes straight to the bill counter, and later
drops take turns between the reels and the deal.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tapes & Money", "artist": "TEED", "bpm": 127, "seconds": 220}
SWATCHES = {"paper": "#fff0cf", "orange": "#ff5a08", "teal": "#00b8a0", "pink": "#ff1868", "yellow": "#ffb400",
            "note": "#12d84a", "mint": "#6dff9a", "steel": "#2448ff"}
KNOBS = {"count": Knob(1.0, 0, 1.5), "vault": Knob(1.0, 0.2, 1.4)}
PADS = {"burst": Pad("fire", "orange"), "cash": Pad("hold", "note")}
TAPES, CASH = ("orange", "teal", "pink", "yellow"), ("note", "yellow", "mint", "note")
SLOTS = 10
# What each drop goes through, eight bars at a time
ACTS = (("deal", "riffle", "reels", "deal", "reels", "riffle"), ("riffle", "reels", "deal", "riffle"),
        ("reels", "deal", "riffle", "reels"))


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
        "locked": False, "paid": False, "tapes": 0,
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
        s["tapes"] += not s["paid"]
    cash = f.pad["cash"].held or s["paid"]
    tint = np.array([c[n] for n in (CASH if cash else TAPES)])
    acts = ACTS[1] if s["paid"] else ACTS[0 if s["tapes"] % 2 else 2]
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
            s["sheets"] += [[-0.0, s["hinge"], ear.beats % 4], [-0.5, s["hinge"], (ear.beats + 1) % 4]]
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
        rgb += c["yellow"] * (g.post * (np.abs(g.y) < bolt) * spine * alive * 0.45)[:, None]

    # --- the door goes: spines light and go out again in a shell flying from the corner
    if sc.drop or f.pad["burst"].pressed:
        s["burst"] = 0.0
        s["dealt"] = 0
    s["burst"] += beats
    if s["burst"] < 7:
        rgb *= min(1.0, s["burst"] / 6)
        d = np.minimum(s["gap"][0], s["gap"][7]) if s["paid"] else s["gap"][0]
        behind = (s["burst"] % 2) * 1.15 + 0.5 - d  # a new shell every two beats
        shell = np.where(behind > 0, np.clip(1.7 - behind * 3.0, 0, 1), 0) * min(1.0, (7 - s["burst"]) / 2)
        rgb += tint[s["deck"][cell]] * (spine * shell[cell] * 1.5 * alive)[:, None]
    rgb *= sc.light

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
        rgb[here] *= 0.15  # the shelf being counted is cleared of everything else
        lit = spine * s["shelf"][cell]
        hot = s["white"][cell]
        rgb += tint[s["deck"][cell]] * (lit * (1 - hot) * 0.85 * power)[:, None]
        rgb += c["paper"] * (spine * hot * 1.4 * power)[:, None]
        tray = (s["axis"] == s["edge_axis"][n // SLOTS]) & (s["slot"] == n % SLOTS) & ~here
        rgb += c["paper"] * (tray * spine * s["tray"] * 0.9 * power)[:, None]
        rgb += c["paper"] * ((g.edge == s["full"]) * s["band"] * power)[:, None]
    f.light("burst", c["orange"], 0.2 + 0.8 * thump)
    f.light("cash", c["note"], 1.0 if cash else 0.3)
