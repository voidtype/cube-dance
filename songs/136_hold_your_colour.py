"""One saturated colour is always being held somewhere on the cube, and it's never let go, only
traded: the next colour eats outward from one corner behind a thin black gap until the old is gone.

The voice is a pair of hands. Each syllable takes hold of one edge from both ends and squeezes; the
longer it's held the closer the hands get, and where they meet it burns. High notes take the top.
Intro: the colour is a closed fist in a single corner, breathing out along three arms. With the beat
it's thrown, whole, from corner to corner on every snare; after the first chorus a rival fist wants
it too, and the pair trade ends of one edge, burning a third colour as they pass. The breakdown is a
held breath: blocks in the middle of the edges, filling slowly and sinking, seen only where a slow
sheet of light turns through them. Each drop is a grip closing out of the dark. First one giant fist
on one corner, then a leaning half of the cube that each snare wrenches to another side. The second
time two fists on opposite corners, two colours pulling against each other over a black gap. The
last time four fists against four: each snare one side swells hollow and squeezes the other back,
and where they overlap it burns. There the voice holds two edges at once, right across the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "10_Pendulum_-_Hold_Your_Colour", "artist": "", "bpm": 173.93, "seconds": 328}
SWATCHES = {"red": "#ff0a1e", "cobalt": "#0a2cff", "acid": "#8dff00", "magenta": "#ff00a8",
            "orange": "#ff5a00", "sea": "#00ffb0"}
KNOBS = {"hold": Knob(1.0, 0.3, 1.5), "hands": Knob(1.0, 0, 1.5)}
PADS = {"trade": Pad("fire", "magenta"), "clench": Pad("hold", "red")}
ORDER = ("red", "cobalt", "acid", "magenta", "orange", "sea")  # each is far from the one before
SIDES = np.array([(1, .55, .35), (-.4, .5, 1), (-1, -.45, .4), (.35, -.6, -1), (.5, 1, -.45), (-.6, -1, -.3)], np.float32)
SIDES /= np.linalg.norm(SIDES, axis=1, keepdims=True)


def hard(d, edge=0.03):
    """1 where d is negative, with a hard side."""
    return np.clip(0.5 - d / (2 * edge), 0, 1)


def setup(cube):
    # For the hands: each edge with its corner pieces, and how far each light is from the middle
    edges, pairs = [], []
    for a in range(8):
        for b in (a ^ 4, a ^ 2, a ^ 1):
            if a < b:
                idx, way = cube.route(a, b)
                pairs.append((a, b))
                edges.append((idx, np.abs(way - 0.5) * 2, (cube.corner_xyz[a][1] + cube.corner_xyz[b][1]) / 2.6))
    tiers = [[i for i, e in enumerate(edges) if lo <= e[2] <= hi] for lo, hi in ((-2, -.5), (-.5, .5), (.5, 2))]
    at = Place(cube)
    team = np.bitwise_count(np.arange(8)) % 2 == 0  # four corners that never touch, against the other four
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "team": team[at.near][:, None],
            "ours": at.gaps[:, team].min(axis=1), "theirs": at.gaps[:, ~team].min(axis=1), "rival": 3, "rival_was": 3, "edges": edges, "across": [pairs.index((b ^ 7, a ^ 7)) for a, b in pairs], "tiers": tiers,
            "hands": [], "turn": 0, "fist": 1, "was": 1, "throw": 9.0, "colour": 0, "front": 9.0, "from": 1,
            "seen": 0, "beats": 0.0, "kick": 0.0, "snap": 0.0, "side": 0, "lean": SIDES[0].copy(), "swap": 0.0,
            "inward": False, "breath": 0.0, "push": 0.0, "sheet": 0.0, "steps": 0, "since_snap": 9.0, "raging": False, "event": 99.0, "events": 0}


def trade(q, corner):
    q["colour"] += 1
    q["front"], q["from"] = 0.0, corner


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        q["hands"].clear()
        q.update(front=9.0, throw=9.0, beats=0.0, breath=0.0, seen=s.scene, raging=False, event=99.0, events=0)
    alive = min(1.0, 4 * f.energy)
    q["beats"] += beats
    q["kick"] = 1.0 if ear.kick else q["kick"] * np.exp(-beats / 0.7)
    q["snap"] = 1.0 if ear.snap else q["snap"] * np.exp(-beats / 0.7)
    q["since_snap"] += beats
    snap = ear.snap and q["since_snap"] > 1.4  # the backbeat, not every ghost note
    if snap:
        q["since_snap"] = 0.0
    for name in ("throw", "front"):
        q[name] = min(9.0, q[name] + beats * {"throw": 1.6, "front": 0.55}[name])

    # --- trading the colour ----------------------------------------------------
    q["event"] += beats
    raging = bool(s.drops) and s.storm > (0.6 if q["raging"] else 0.8)
    # A chorus that comes straight out of a busy verse is an event too, on its first beat
    land = s.drop or raging and not q["raging"] and q["event"] > 32
    q["raging"] = raging
    # Levels are relative, so a soft opening sounds as full as a loud one: the fist keeps the first four acts
    act = "storm" if raging else "beat" if s.drive > 0.45 and (s.drops or s.opened >= 128) else \
          "breath" if s.drops else "fist"
    if land:
        q["events"] += 1
        q["event"], q["side"] = 0.0, 0
        trade(q, q["fist"])
        while q["colour"] % 6 != (2, 5, 3)[(q["events"] - 1) % 3]:  # a drop takes one of the brightest
            q["colour"] += 1
        q["front"], q["seen"], q["inward"], q["swap"], q["push"] = 9.0, s.scene, False, 0.0, 0.0
    elif q["front"] > 7 and alive > 0.3 and not (raging and q["events"] % 3 == 0 and q["event"] < 32) and (s.scene != q["seen"] or q["beats"] > 32 and act in ("fist", "breath")):
        q["seen"], q["beats"] = s.scene, 0.0
        trade(q, q["fist"])
        if act == "fist":  # the fist opens and another corner closes on it
            q["was"], q["fist"], q["throw"] = q["fist"], q["fist"] ^ (1, 4, 2)[q["colour"] % 3], 0.0
    if f.pad["trade"].pressed:
        trade(q, q["fist"])
    new, old, older, next_, third = (c[ORDER[(q["colour"] + i) % 6]] for i in (0, -1, -2, 1, 2))
    far = g.gaps[:, q["from"]]  # 0 to 1.73 edges
    taken = q["front"] * 0.3
    mine = hard(far - taken, 0.01)[:, None]
    gap = 1 - hard(np.abs(far - taken) - 0.045, 0.01) if taken < 1.9 else 1.0
    paint = new * mine + old * (1 - mine)
    versus = next_ * mine + new * (1 - mine)  # the other side trades behind the same front
    hot = third + (1 - third) * 0.35  # where two of them hold the same place

    # --- where it's held -------------------------------------------------------
    k, sn = q["kick"], q["snap"]
    lit = np.zeros(g.n, np.float32)
    if act == "fist":
        # Closed, then breathing out along its arms with the voice
        q["breath"] += beats / 16
        air = 0.5 - 0.5 * np.cos(q["breath"] * 2 * np.pi)
        reach = 0.17 + 0.22 * air + 0.12 * h.level
        if q["throw"] < 1:
            lit = np.maximum(hard(g.gaps[:, q["was"]] - reach * (1 - q["throw"]), .01), hard(g.gaps[:, q["fist"]] - reach * q["throw"], .01))
        else:
            lit = hard(g.gaps[:, q["fist"]] - reach, .01)
        lit = lit * (0.6 + 0.3 * air)
    elif act == "breath":
        # In over 12 beats, held for 12, out over 8
        q["breath"] = (q["breath"] + beats / 32) % 1
        p = q["breath"]
        full = np.clip(min(p / 0.375, (1 - p) / 0.25), 0, 1)
        full = full * full * (3 - 2 * full)
        lit = hard((1 - g.arm) - (0.05 + 0.45 * full), 0.015) * (0.2 + 0.25 * full)
        q["sheet"] += beats * np.pi / 48
        away = np.abs(turned(xyz, q["sheet"], 0.9, 0.0)[:, 1]) - 0.55
        lit = lit * hard(away, 0.02)
        rim = skin(away, 0.05) * 0.45
        lit = np.maximum(lit, rim)
        paint = np.where((rim > 0.1)[:, None], versus, paint)
    elif act == "beat":
        if snap:
            q["steps"] += 1
            q["was"], q["throw"], q["rival_was"] = q["fist"], 0.0, q["rival"]
            if not q["events"]:
                q["fist"] ^= (4, 1, 2, 5, 4, 3)[q["steps"] % 6]  # sometimes straight across a side
            elif q["steps"] % 4 or q["fist"] ^ q["rival"] not in (1, 2, 4):  # the rival finds another edge
                if q["fist"] ^ q["rival"] in (1, 2, 4):
                    q["fist"], q["rival"] = q["rival"], q["fist"]
                else:
                    q["rival"] = q["fist"] ^ (1, 4, 2)[q["steps"] % 3]
            else:
                q["rival"] = q["fist"] ^ {1: 4, 4: 2, 2: 1}[q["fist"] ^ q["rival"]]
        p = min(1.0, q["throw"])
        p = p * p * (3 - 2 * p)
        a, b = f.cube.corner_xyz[q["was"]], f.cube.corner_xyz[q["fist"]]
        d = np.linalg.norm(xyz - (a + (b - a) * p), axis=1)
        lit = hard(d - ((1.08 if q["events"] else 0.92) + 0.4 * k), 0.03) * (0.7 + 0.3 * k)
        # its empty place: a thin outline where it was let go
        lit = np.maximum(lit, skin(np.linalg.norm(xyz - a, axis=1) - 1.05 - 0.5 * p, 0.10) * (1 - p))
        if q["events"]:
            a, b = f.cube.corner_xyz[q["rival_was"]], f.cube.corner_xyz[q["rival"]]
            other = hard(np.linalg.norm(xyz - (a + (b - a) * p), axis=1) - (0.8 + 0.2 * sn), 0.03) * 0.85
            paint = np.where((other > lit)[:, None], versus, paint)
            paint = np.where(((other > 0.3) & (lit > 0.3))[:, None], hot, paint)
            lit = np.maximum(lit, other)
    else:
        kind = (max(1, q["events"]) - 1) % 3
        if snap:
            q["side"] = (q["side"] + 1) % 6
            q["inward"] = not q["inward"]
        q["lean"] += (SIDES[q["side"]] - q["lean"]) * (1 - np.exp(-beats / 0.28))
        lean = q["lean"] / (np.linalg.norm(q["lean"]) + 1e-6)
        depth = xyz @ lean.astype(np.float32)
        if kind == 0:
            cut = 0.75 - 0.4 * k
            lit = hard(cut - depth) * (0.6 + 0.4 * k)
            lit = np.maximum(lit, skin(depth - cut, 0.10))
            lit = np.maximum(lit, skin(depth + 1.45 + 0.3 * sn, 0.07) * 0.7)  # the side that wants it back
            if s.scene:  # later a ball swims through: it's another colour where the two meet
                turn = q["event"] * np.pi / 16
                spot = np.array([1.2 * np.cos(turn), 0.9 * np.sin(turn * 0.5), 1.2 * np.sin(turn)], np.float32)
                into = np.linalg.norm(xyz - spot, axis=1) - 0.95
                paint = np.where((into < 0)[:, None], versus, paint)
                lit = np.maximum(lit, skin(into, 0.10))
        elif kind == 1:
            q["push"] += ((0.22 if q["inward"] else -0.22) - q["push"]) * (1 - np.exp(-beats / 0.35))
            turn = q["event"] * np.pi / 32
            across = xyz @ np.array([np.cos(turn), 0.5, np.sin(turn)], np.float32)
            off = across - q["push"]
            wide = 1.15 - 0.35 * k
            ours, theirs = hard(wide - off), hard(wide + off)
            rope = np.maximum(skin(off - wide, 0.09), skin(off + wide, 0.09))
            lit = np.maximum(np.maximum(ours, theirs) * (0.55 + 0.4 * k), rope)
            side = (off > 0)[:, None]
            paint = np.where(side, paint, versus)
        else:
            q["swap"] += ((1.0 if q["inward"] else 0.0) - q["swap"]) * (1 - np.exp(-beats / 0.25))
            # The side that's winning swells hollow, the other is squeezed into its corners
            win = q["swap"]
            shapes = []
            for d, w in ((q["ours"], 1 - win), (q["theirs"], win)):
                out = 0.14 + 0.6 * w + 0.12 * k  # apart, until a kick drives them into each other
                shapes.append(hard(d - out, 0.012) * hard(0.5 * w - 0.02 - d, 0.012))
            ours, theirs = shapes
            if s.scene % 2:  # a turning wall: behind it only the winners' rims are left
                turn = q["event"] * np.pi / 32
                wall = xyz @ np.array([np.cos(turn), 0.45, np.sin(turn)], np.float32)
                keep = hard(wall - 0.25, 0.02)
                ours, theirs = (np.maximum(v * keep, skin(d - r, 0.03) * 0.7) for v, d, r in
                                ((ours, q["ours"], 0.74 - 0.6 * win), (theirs, q["theirs"], 0.14 + 0.6 * win)))
            enemy = old * mine + older * (1 - mine)
            both = (np.minimum(ours, theirs) > 0.3)[:, None]
            if q["event"] < 32:  # two colours only at first; the third comes when it opens up
                hot = new + (1 - new) * 0.55
            paint = np.where(both, hot, np.where((theirs > ours)[:, None], enemy, paint))
            lit = np.maximum(ours, theirs) * (0.6 + 0.4 * k)
    dim = 1 - (0.3 if act == "storm" else 0.35) * h.shine
    u = q["event"]
    if act == "storm" and u < 3:  # the drop: a grip closes out of the dark, then opens from the inside
        opened = max(0.0, u - 1)
        if kind == 2:
            grip, hollow = hard(q["ours"] - 0.54, 0.01), hard(0.8 * opened - q["ours"], 0.01)
            shell, mixed = grip * hollow, new
        else:
            near = far_from = g.gaps[:, q["fist"]]
            mixed = new
            if kind == 1:
                far_from = g.gaps[:, q["fist"] ^ 7]
                mixed = np.where((near < far_from)[:, None], new, next_)
                near = np.minimum(near, far_from)
            size = (1.05 if kind == 0 else 0.96) + (0.25 if kind == 0 else 0.0) * opened
            hollow = hard(1.8 * opened - near, 0.01)
            shell = hard(near - size, 0.01) * hollow
        flash = mixed + (1 - mixed) * 0.2 * np.exp(-u / 0.8)
        lit = lit * (1 - hollow)
        paint = np.where((shell > 0.3)[:, None], flash, paint)
        lit = np.maximum(lit, shell)
        dim = 1.0
    if f.pad["clench"].held:  # over everything, a drop's grip and the dark before it too
        lit, dim = hard(g.arm - 0.3) * 0.9, 1.0
        paint = np.broadcast_to(new, paint.shape)
    rgb += paint * (lit * gap * dim * alive * f.knob["hold"])[:, None]
    # The black gap has a lit lip, so a trade reads from far away
    if taken < 1.9:
        rgb += new * (skin(far - taken + 0.07, 0.03) * 0.6 * alive)[:, None]
    rgb *= max(s.light, 0.6) if f.pad["clench"].held else s.light

    # --- the voice: two hands on one edge ---------------------------------------
    if h.note:
        tier = q["tiers"][min(2, int(np.clip(h.pitch, 0, 0.999) * 3))]
        q["turn"] += 1
        for hand in q["hands"]:
            hand[2] = True
        q["hands"] = q["hands"][-1:] + [[tier[(q["turn"] * 3) % len(tier)], 0.0, False, 1.0]]
    heart = new + (1 - new) * 0.22  # paler, but still the same colour
    torn = act == "storm" and q["events"] % 3 == 2 and q["event"] >= 3  # each hand takes the colour of the side it's on
    for hand in q["hands"]:
        hand[1] += beats
        if hand[2] or not h.on:
            hand[3] *= np.exp(-beats / 0.6)
        inner = 0.72 * np.exp(-hand[1] / 1.1)
        closed = np.clip(1 - inner / 0.25, 0, 1) * 0.35  # they've met: it burns
        power = hand[3] * (0.7 + 0.3 * h.level) * s.hero_light * alive * f.knob["hands"]
        both = act == "storm" and q["events"] % 3 == 0
        for edge in (hand[0], q["across"][hand[0]])[:2 if both else 1]:
            idx, out, _ = q["edges"][edge]
            grip = hard(np.abs(out - inner - 0.14) - 0.14 * f.size, 0.02)
            tail = hard(inner - out, 0.02) * 0.22
            if torn:
                own = paint[idx]
                pale = own + (1 - own) * 0.22
            else:
                own, pale = new, heart
            rgb[idx] *= (1 - 0.8 * min(1.0, hand[3]) * s.hero_light)
            rgb[idx] += grip[:, None] * (pale + (1 - pale) * closed) * power + tail[:, None] * own * power
    q["hands"] = [x for x in q["hands"] if x[3] > 0.03]
    np.clip(rgb, 0, 1, out=rgb)
