"""A roulette wheel, built on the cube's long diagonal. Six edges make a zigzag rim that never touches
the two corners at its ends: those are the hubs, and the three edges at each are the spokes. The rim has
nineteen hard pockets, red, black (truly off) and one green zero.

The bass is the croupier. Every growl knocks the wheel on by a pocket and makes the white ball skip over
the frets the other way, and the pocket it lands in lights up. The intro is a dark table: the ball rolls
alone while each kick puts a gold chip on somebody's stack, and one player is far ahead. ALL IN: before the drop every chip on the table is
pushed along the frame into one corner. The drop is the payout, counted out on the beat:
three solid gold edges, then six, then the last three, cream wherever they cross a red pocket of the wheel.

Every eight bars is a new bet on a new diagonal: the wheel; the table, where the bass throws down stacks
of chips and the croupier's rake sweeps them off; two hubs turning against each other; and everything on
one number, a single wedge hunting through the dark. Every other game lands on zero, and the house's
green takes over from the red. "No more bets": the last beat of each game is dark but for the ball, then that
table pays in its own way: a stack slammed up from the floor, both hubs at once, a giant chip flying through.
The later games raise the stakes: the giant chip tumbles through the wheel, bets land in pairs, a second wedge
hunts the first. In a breakdown a lamp, one flat sheet of light, turns slowly and shows only what it cuts.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "All In (Original Mix)", "artist": "DCarls", "bpm": 100, "seconds": 215}
SWATCHES = {"red": "#ff0612", "ball": "#fff4e2", "gold": "#ff9a12", "zero": "#00e052"}
POCKETS = 19
FACING = (6, 5, 4, 7, 2, 1, 0, 3, 10, 11, 8, 9)  # the edge straight across the cube from each edge


def wheel(cube, hub):
    """The cube as a wheel about the diagonal from this corner: turns round it, the rim, the way the ball rolls."""
    c = cube.corner_xyz
    axis = c[hub] / np.linalg.norm(c[hub])
    u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    turn = lambda p: np.arctan2(p @ v, p @ u) / TAU % 1.0
    ring = sorted((k for k in range(8) if k not in (hub, hub ^ 7)), key=lambda k: turn(c[k]))
    rim = np.zeros(cube.n, bool)
    side = np.full(cube.n, -9)  # which of the rim's six edges
    line = np.zeros((6, cube.n), bool)  # hub to hub through each rim edge: a spoke, that edge, a spoke
    path = []
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        rim[cube.route(a, b)[0]] = True
        side[cube.route(a, b)[0]] = k
        near_hub, far_hub = (a, b) if bin(a ^ hub).count("1") == 1 else (b, a)
        for one, two in ((hub, near_hub), (a, b), (far_hub, hub ^ 7)):
            line[k, cube.route(one, two)[0]] = True
        path.append(c[a] + (c[b] - c[a]) * np.linspace(0, 1, 60, endpoint=False)[:, None])
    path = np.concatenate(path)
    where = turn(path)
    order = np.argsort(where)
    near = np.abs(cube.xyz - c[hub]).sum(1) < np.abs(cube.xyz - c[hub ^ 7]).sum(1)
    return {"turn": turn(cube.xyz).astype(np.float32), "rim": rim, "spoke": ~rim, "side": np.where(near, 1, -1),
            "path": path[order], "where": where[order], "sixth": side, "line": line, "at": np.repeat(np.arange(6), 60)[order], "hub": hub, "deep": (cube.xyz @ axis).astype(np.float32),
            "u": u, "v": v, "axis": axis}


def setup(cube):
    x = cube.xyz.astype(np.float32)
    steps = np.stack([np.abs(x - c).sum(1) for c in cube.corner_xyz]) / 2.6  # edges to walk from each corner
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "xyz": x, "steps": steps,
            "wheels": [wheel(cube, h) for h in (7, 6, 3, 5)],
            "stripe": [((x[:, a] + 1.4) / 0.26 % 1.0 < 0.68) for a in range(3)],
            "ang": 0.0, "goal": 0.0, "ball": 0.2, "to": 0.2, "vel": 0.0, "trail": np.zeros(cube.n, np.float32),
            "won": np.zeros(cube.n, np.float32), "stack": np.zeros(4), "tall": np.zeros(4), "chips": 0,
            "bets": np.zeros(12), "laid": 0, "pay": 99.0, "pile": None, "rest": False, "woke": False, "scene": 0, "push": 0.0, "wait": 0.0, "knock": 0.0, "fret": 0.0, "roll": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, n = s.ear, f.dt / s.span
    if f.discontinuity:
        st["trail"][:] = st["won"][:] = 0
        st["bets"][:] = st["stack"][:] = 0
        st.update(chips=0, laid=0, pay=99.0, pile=None, rest=False, woke=False, scene=s.scene, push=0.0)
    alive = min(1.0, 4 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    playing = s.drops > 0 or (song.phrase.kind != "intro" if song else s.opened > 40)  # the table is open
    calm = float(np.clip((s.calm - 3) / 5, 0, 1))
    # The bass is back after a breakdown: that table pays as well
    turn = s.scene != st["scene"]
    count = (ear.beats - s._began) % 32
    back = (st["rest"] and playing and ear.beat and count < 24 and count % 4 == 0
            and (ear.drop or s.calm == 0 or ear.drive > 0.5))
    st["rest"] = (st["rest"] or s.calm > 9) and not back and not s.drop and not (s.calm == 0 and st["pay"] < 8)
    st["woke"] = back or st["woke"] and s.calm > 0 and (st["pay"] < 8 or ear.drive > 0.3)
    if st["woke"]:
        calm = 0.0
    game = s.scene + max(0, s.drops - 1)              # each drop starts on a different bet
    w = st["wheels"][game % 4]
    house = (game // 4 + max(0, s.drops - 1)) % 2 == 1
    main, other = (c["zero"], c["red"]) if house else (c["red"], c["zero"])
    late = game >= 4
    if s.togo > 5 and st["push"] == 0 and st["pay"] > 8:
        st["pile"] = None
    corner = w["hub"] ^ 2 if st["pile"] is None else st["pile"]  # the number everything is on: always on the rim

    # --- the bass knocks the wheel one way and the ball the other -------------
    st["pay"] += n
    if s.drop:
        st["pay"], st["scene"] = 0.0, s.scene
        st["stack"][:] = st["bets"][:] = 0
    elif back:
        st["pay"], st["scene"] = 0.0, s.scene
        st["bets"][:] = 0
    elif turn:
        st["scene"] = s.scene
        st["bets"][:] = 0
        if playing and not calm:
            st["pay"] = 0.0
    st["goal"] += n * (0.012 + 0.05 * s.storm) * alive
    st["to"] -= n * (0.035 + 0.06 * s.storm + 0.04 * (not playing)) * (1 - 0.6 * calm) * alive
    if h.note:
        st["goal"] += 1 / POCKETS
        st["to"] -= (3 if playing else 1) / POCKETS
        st["knock"] = 1.0
        st["bets"][st["laid"] * 5 % 12] = 1.0
        if late:
            st["bets"][(st["laid"] * 5 + 6) % 12] = 1.0
        st["laid"] += 1
    st["ang"] += (st["goal"] - st["ang"]) * (1 - np.exp(-n / 0.10))
    was = st["ball"]
    st["ball"] += (st["to"] - st["ball"]) * (1 - np.exp(-n / 0.16))
    st["knock"] *= np.exp(-n / 0.5)
    st["fret"] = 1.0 if ear.snap else st["fret"] * np.exp(-n / 0.3)
    turned = (w["turn"] - st["ang"]) % 1.0 * POCKETS
    pocket, inside = turned.astype(int) % POCKETS, turned % 1.0
    solid = (inside > 0.09) & (inside < 0.91)
    red, zero = pocket % 2 == 1, pocket == 0
    landed = int((st["ball"] - st["ang"]) % 1.0 * POCKETS) % POCKETS
    st["won"] *= np.exp(-n / 0.7)
    if h.note:
        np.maximum(st["won"], 1.0 * (w["rim"] & solid & (pocket == landed)), out=st["won"])

    # the push before the drop clears the table, and so does "no more bets", the last beat of a game
    far = st["steps"][corner]
    push = float(np.clip((5 - s.togo) / 3.6, 0, 1)) if s.togo < 5 else 0.0
    if push == 0 and st["push"] > 0.9 and st["pay"] > 4 and st["wait"] < 3 and s.togo > 90:
        push, st["wait"] = st["push"], st["wait"] + n  # the bass is late: the chips sit there until it lands
    else:
        st["wait"] = 0.0
    st["push"] = push
    if push > 0:
        st["pile"] = corner
    shut = playing and calm < 0.5 and st["pay"] > 6 and count == 31
    table = (1 - push) * alive * (not shut)
    chip = st["stripe"][1]
    look = game % 4

    # --- the table -------------------------------------------------------------
    if not playing:
        # One chip on a stack for every kick. Four stacks, the fifth round starts again
        if ear.beat:
            k = (0, 2, 0, 1, 0, 2, 0, 3)[st["chips"] % 8]
            st["stack"][k] = st["stack"][k] % 10 + 1
            st["chips"] += 1
        st["tall"] += (st["stack"] - st["tall"]) * (1 - np.exp(-n / 0.12))
        level = (st["xyz"][:, 1] + 1.4) / 0.26
        high = st["tall"][g.quarter]
        gold = g.post & chip & (level < high)
        top = gold & (level > high - 1.1)
        lead = g.post & (g.quarter == 0) & (level < high)  # the player who is ahead: one solid gold column
        rgb += (0.42 * gold + 0.3 * lead + top * (0.3 + 0.28 * ear.thump) * ~lead)[:, None] * c["gold"] * (1 - push) * alive
        rgb += (w["rim"] & zero & solid)[:, None] * c["zero"] * 0.6 * (1 - push) * alive
    elif calm > 0.5:
        # A lamp over a dark table: a sheet that turns with the ball and shows only what it cuts
        lean = (st["ball"] * 0.5 + 0.1) * TAU
        normal = np.cos(lean) * w["u"] + np.sin(lean) * w["v"] + 0.35 * w["axis"]
        cut = np.abs(st["xyz"] @ (normal / np.linalg.norm(normal)).astype(np.float32))
        lamp = cut < 0.20 + 0.24 * h.level
        rgb += (lamp & w["rim"] & red & solid)[:, None] * main * 0.9 * table
        rgb += (lamp & w["spoke"])[:, None] * c["ball"] * (0.45 + 0.4 * h.level) * table
        rgb += (w["rim"] & zero & solid)[:, None] * c["zero"] * 0.7 * table
    elif look == 0:
        beat = 0.5 + 0.5 * max(st["knock"], 0.5 * h.level)
        rgb += ((w["rim"] & red & solid) * beat * table)[:, None] * main
        rgb += ((w["rim"] & zero & solid) * table)[:, None] * other
        hub = (st["steps"][w["hub"]] < 0.15 + 0.55 * ear.thump) | (st["steps"][w["hub"] ^ 7] < 0.15 + 0.55 * ear.thump)
        rgb += (hub * (0.15 + 0.6 * ear.thump) * table)[:, None] * c["gold"]
        if late:
            # The giant chip tumbles through the wheel, a push for every growl. Cream where it cuts a pocket
            tip = st["ang"] * TAU * 1.6
            normal = np.cos(tip) * w["axis"] + np.sin(tip) * w["u"]
            disc = np.abs(st["xyz"] @ normal.astype(np.float32)) < 0.24
            hit = disc & w["rim"] & red & solid
            rgb *= 1 - disc[:, None]
            rgb += (disc & ~hit)[:, None] * c["gold"] * 0.8 * table
            rgb += hit[:, None] * c["ball"] * 0.9 * table
    elif look == 1:
        # Each growl throws a stack on an edge. The rake takes them, once every four bars
        rake = (ear.beats - s._began) % 16 + min(1.0, f.audio.beat)
        st["bets"] *= np.exp(-n / (4 if late else 10))
        # The last three bets stay on the table, and the newest is one solid edge with its answer across the cube
        last = [(st["laid"] - k) * 5 % 12 for k in (1, 2, 3)]
        st["bets"][last] = np.maximum(st["bets"][last], 0.75)
        newest = (g.edge == last[0]) | (g.edge == FACING[last[0]])
        edge = np.maximum(st["bets"][g.edge], 0.85 * newest)
        colour = np.where((g.edge % 2 == 0)[:, None], main, c["gold"])
        x = st["xyz"][:, 0] * (1 if game // 4 % 2 == 0 else -1)
        line = -1.6 + 3.2 * np.clip((rake - 13) / 2.6, 0, 1)
        kept = x > line if rake > 13 else True
        along = stripes(st) | newest
        fresh = np.clip(edge * 2.2 - 0.9, 0, 1) * (edge > 0.42)
        rgb += (along * fresh * kept * (0.6 + 0.4 * (edge > 0.93)) * table)[:, None] * colour
        if rake > 13:
            rgb += ((np.abs(x - line) < 0.06) * 0.9 * table)[:, None] * c["ball"]
        elif rake < 0.3:
            st["bets"] *= 0.5
    elif look == 2:
        # Two hubs, turning against each other like a wheel and its cone
        # Each fan reaches past the middle, and where the two cross the chips turn cream
        fans = []
        for hub, way in ((w["hub"], 1), (w["hub"] ^ 7, -1)):
            reach = st["steps"][hub]
            blade = (w["turn"] - way * st["ang"] * 1.5) % (1 / 3) * 3
            rows = (reach * 5 - st["ang"] * POCKETS) % 1.0 < 0.72
            fans.append((blade < 0.4) & (reach < 1.45 + 0.55 * h.level) & rows)
        one, two = fans
        glow = (0.6 + 0.4 * st["knock"]) * table
        rgb += (one & ~two)[:, None] * main * glow
        rgb += (two & ~one)[:, None] * c["gold"] * glow
        rgb += (one & two)[:, None] * c["ball"] * glow
    else:
        # Everything on one number: a single wedge, hub to hub, that follows the ball
        gap = np.abs((w["turn"] - st["ball"] + 0.5) % 1.0 - 0.5)
        wide = 0.045 + 0.06 * h.level
        # One solid line from hub to hub, along the rim edge the ball is on. Each growl moves the bet, and a stack of chips covers it from across the wheel
        spot = min(len(w["where"]) - 1, int(np.searchsorted(w["where"], st["ball"] % 1.0)))
        bet = w["line"][w["at"][spot]]
        if not late:
            cover = w["sixth"] == (w["at"][spot] + 3) % 6
            rgb += cover[:, None] * c["gold"] * (0.75 * table)
        wedge = (gap < wide) | bet
        rgb += (wedge * (0.6 + 0.4 * st["knock"]) * table)[:, None] * main
        if late:
            # A second bet comes the other way round, and they flare cream as they pass
            rival = np.abs((w["turn"] + 1.5 * st["ball"] + 0.5) % 1.0 - 0.5) < 0.07
            rgb *= 1 - (rival & wedge)[:, None]
            rgb += (rival & ~wedge & stripes(st))[:, None] * other * 0.9 * table
            rgb += (rival & wedge)[:, None] * c["ball"] * 0.9 * table
        rgb += ((~wedge & (gap > wide + 0.02) & (gap < wide + 0.045)) * 0.8 * st["fret"] * table)[:, None] * c["gold"]
    if playing and calm < 0.5 and look != 1:
        # The snare rattles the frets
        rattle = w["rim"] & ((inside < 0.07) | (inside > 0.93))
        if look == 3:
            rattle &= ~wedge
        rgb += rattle[:, None] * c["ball"] * (0.7 * st["fret"] * table)
    rgb *= s.light

    # --- all in: every chip is pushed into one corner ------------------------
    along = stripes(st)
    if push > 0:
        edge_of = 3.0 * (1 - push)
        rgb += ((along & (far > edge_of) & (far < edge_of + 0.9 - 0.45 * push)) * 0.9 * alive * (s.togo > 1))[:, None] * c["gold"]
        rgb += ((far < 0.32) * push**2 * alive)[:, None] * c["gold"] * s.hero_light
    pay, kind = st["pay"], 0 if s.since < 8 and s.drops < 2 else look
    if pay < 3:
        # The payout, one hard shape a beat. Behind it the wheel is already turning
        step, solid_ = int(pay), pay < 1
        if kind == 0:    # counted out of the winning corner: three edges, six, three
            won, tint = (far >= step) & (far < step + 1.02), c["gold"]
        elif kind == 1:  # a stack slammed up from the floor
            up = st["xyz"][:, 1]
            won, tint = (up > (-2.0, -0.45, 1.05)[step]) & (up < (-0.45, 1.05, 2.0)[step]), c["gold"]
        elif kind == 2:  # both hubs at once, then the rim between them
            won, tint = w["rim"] if step == 1 else w["spoke"], np.where((w["side"] > 0)[:, None], main, c["gold"])
        else:            # one giant chip flies from hub to hub
            won, tint, solid_ = np.abs(w["deep"] - 1.75 + 1.17 * pay) < 0.62, c["gold"], True
        rgb *= 1 - won[:, None]
        cross = won & w["rim"] & red & solid
        body = won & ~cross & (True if solid_ else along)
        bright = (1 - 0.3 * (pay % 1.0)) * alive
        rgb += body[:, None] * tint * bright + cross[:, None] * c["ball"] * bright
    elif look == 0 and not late and calm < 0.5 and pay < 32 and not shut:
        # and it goes on paying: a row of chips runs out of the corner every other bar
        d = far - (pay - 3) % 8 * 0.8
        rgb += ((along & (d < 0) & (d > -0.45)) * 0.9 * alive * (1 - push))[:, None] * c["gold"]

    # --- the ball, on top -------------------------------------------------------
    st["trail"] *= np.exp(-n / (0.22 + 0.5 * calm + 0.6 * (not playing)))
    way = max(1, min(6, int(abs(st["ball"] - was) * 60) + 1))
    for q in range(1, way + 1):
        spot = (was + (st["ball"] - was) * q / way) % 1.0
        there = w["path"][min(len(w["where"]) - 1, np.searchsorted(w["where"], spot))].astype(np.float32)
        off = st["xyz"] - there
        gap = np.einsum("ij,ij->i", off, off)
        st["trail"][gap < 0.17**2] = q / way
        if not playing:  # on the quiet table the ball has a reflection straight across the wheel
            there = w["path"][min(len(w["where"]) - 1, np.searchsorted(w["where"], (spot + 0.5) % 1.0))]
            away = st["xyz"] - there.astype(np.float32)
            st["trail"][np.einsum("ij,ij->i", away, away) < 0.17**2] = q / way
    now = gap < (0.19 + 0.09 * st["knock"]) ** 2
    show = alive * s.hero_light * (1 - push)
    rgb *= 1 - (gap < 0.42**2)[:, None] * 0.9 * show  # a moat of dark, so it always reads
    rgb += (st["won"] * 0.75 * show * (gap >= 0.42**2))[:, None] * (c["gold"] if look != 3 else c["ball"])
    rgb += (np.where(now, 1.0, 0.65 * st["trail"] ** 2) * show)[:, None] * c["ball"]


def stripes(st):
    """Chips seen edge on, stacked along whichever way each edge runs."""
    if "along" not in st:
        axis = np.abs(st["xyz"]).argmin(axis=1)
        st["along"] = np.choose(axis, st["stripe"])
    return st["along"]
