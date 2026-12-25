"""A roulette wheel, built on the cube's long diagonal. Six edges make a zigzag rim that never touches
the two corners at its ends: those are the hubs, and the three edges at each are the spokes. The rim has
nineteen hard pockets, red, black (truly off) and one green zero.

The bass is the croupier. Every growl knocks the wheel on by a pocket and makes the white ball skip over
the frets the other way, and the pocket it lands in lights up. The intro is a dark table: the ball rolls
alone while each kick puts a gold chip on a stack. ALL IN: before the drop every chip on the table is
pushed along the frame into one corner. The drop is the payout, rows of gold chips bursting back out of
that corner with the red wheel spinning up behind them.

Every eight bars is a new bet on a new diagonal: the wheel; the table, where the bass throws down stacks
of chips and the croupier's rake sweeps them off; two hubs turning against each other; and everything on
one number, a single wedge hunting through the dark. Every other game lands on zero, and the house's
green takes over from the red. In a breakdown the wheel runs down and the ball dawdles over its last few pockets.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "All In (Original Mix)", "artist": "DCarls", "bpm": 100, "seconds": 215}
SWATCHES = {"red": "#ff0612", "ball": "#fff4e2", "gold": "#ff9a12", "zero": "#00e052"}
POCKETS = 19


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
    path = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        rim[cube.route(a, b)[0]] = True
        path.append(c[a] + (c[b] - c[a]) * np.linspace(0, 1, 60, endpoint=False)[:, None])
    path = np.concatenate(path)
    where = turn(path)
    order = np.argsort(where)
    near = np.abs(cube.xyz - c[hub]).sum(1) < np.abs(cube.xyz - c[hub ^ 7]).sum(1)
    return {"turn": turn(cube.xyz).astype(np.float32), "rim": rim, "spoke": ~rim, "side": np.where(near, 1, -1),
            "path": path[order], "where": where[order], "hub": hub}


def setup(cube):
    x = cube.xyz.astype(np.float32)
    steps = np.stack([np.abs(x - c).sum(1) for c in cube.corner_xyz]) / 2.6  # edges to walk from each corner
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "xyz": x, "steps": steps,
            "wheels": [wheel(cube, h) for h in (7, 6, 3, 5)],
            "stripe": [((x[:, a] + 1.4) / 0.26 % 1.0 < 0.68) for a in range(3)],
            "ang": 0.0, "goal": 0.0, "ball": 0.2, "to": 0.2, "vel": 0.0, "trail": np.zeros(cube.n, np.float32),
            "won": np.zeros(cube.n, np.float32), "stack": np.zeros(4), "tall": np.zeros(4), "chips": 0,
            "bets": np.zeros(12), "laid": 0, "pay": 99.0, "scene": 0, "push": 0.0, "wait": 0.0, "knock": 0.0, "fret": 0.0, "roll": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, n = s.ear, f.dt / s.span
    if f.discontinuity:
        st["trail"][:] = st["won"][:] = 0
        st["bets"][:] = st["stack"][:] = 0
        st.update(chips=0, laid=0, pay=99.0, scene=s.scene, push=0.0)
    alive = min(1.0, 4 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    playing = s.drops > 0 or (song.phrase.kind != "intro" if song else s.opened > 40)  # the table is open
    calm = float(np.clip((s.calm - 3) / 5, 0, 1))
    game = s.scene + max(0, s.drops - 1)              # each drop starts on a different bet
    w = st["wheels"][game % 4]
    house = (game // 4 + max(0, s.drops - 1)) % 2 == 1
    main, other = (c["zero"], c["red"]) if house else (c["red"], c["zero"])
    corner = w["hub"] ^ 2                             # the number everything is on: always on the rim

    # --- the bass knocks the wheel one way and the ball the other -------------
    st["pay"] += n
    if s.drop:
        st["pay"], st["scene"] = 0.0, s.scene
        st["stack"][:] = st["bets"][:] = 0
    elif s.scene != st["scene"]:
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

    # the payout uncovers the wheel as it goes, and the push before the drop clears the table
    out = 0.35 + st["pay"] * 1.3
    far = st["steps"][corner]
    open_ = (far < out - 0.35).astype(np.float32) if st["pay"] < 4 else 1.0
    if s.since < 1.2:
        open_ = np.maximum(open_, max(0.0, 1.2 - s.since))  # the number comes up: the wheel shows on the hit, then the chips
    push = float(np.clip((5 - s.togo) / 3.6, 0, 1)) if s.togo < 5 else 0.0
    if push == 0 and st["push"] > 0.9 and st["pay"] > 4 and st["wait"] < 3 and s.togo > 90:
        push, st["wait"] = st["push"], st["wait"] + n  # the bass is late: the chips sit there until it lands
    else:
        st["wait"] = 0.0
    st["push"] = push
    table = open_ * (1 - push) * alive
    chip = st["stripe"][1]
    look = game % 4

    # --- the table -------------------------------------------------------------
    if not playing:
        # One chip on a stack for every kick. Four stacks, the fifth round starts again
        if ear.beat:
            k = st["chips"] % 4
            st["stack"][k] = st["stack"][k] % 10 + 1
            st["chips"] += 1
        st["tall"] += (st["stack"] - st["tall"]) * (1 - np.exp(-n / 0.12))
        level = (st["xyz"][:, 1] + 1.4) / 0.26
        high = st["tall"][g.quarter]
        gold = g.post & chip & (level < high)
        top = gold & (level > high - 1.1)
        rgb += (0.30 * gold + 0.6 * top * ear.thump)[:, None] * c["gold"] * (1 - push) * alive
        rgb += (w["rim"] & zero & solid)[:, None] * c["zero"] * 0.35 * (1 - push) * alive
    elif calm > 0.5:
        # The wheel runs down: only the frets, the zero, and a cold hub
        lit = w["rim"] & zero & solid
        rgb += lit[:, None] * c["zero"] * 0.7 * table_(table)
        rgb += (w["rim"] & red & (inside < 0.28))[:, None] * main * 0.45 * table_(table)
    elif look == 0:
        beat = 0.42 + 0.58 * max(st["knock"], 0.5 * h.level)
        rgb += ((w["rim"] & red & solid) * beat * table)[:, None] * main
        rgb += ((w["rim"] & zero & solid) * table)[:, None] * other
        hub = (st["steps"][w["hub"]] < 0.15 + 0.55 * ear.thump) | (st["steps"][w["hub"] ^ 7] < 0.15 + 0.55 * ear.thump)
        rgb += (hub * (0.15 + 0.6 * ear.thump) * table)[:, None] * c["gold"]
    elif look == 1:
        # Each growl throws a stack on an edge. The rake takes them, once every four bars
        rake = (ear.beats - s._began) % 16 + min(1.0, f.audio.beat)
        st["bets"] *= np.exp(-n / 7)
        edge = st["bets"][g.edge]
        colour = np.where((g.edge % 2 == 0)[:, None], main, c["gold"])
        x = st["xyz"][:, 0] * (1 if game // 4 % 2 == 0 else -1)
        line = -1.6 + 3.2 * np.clip((rake - 13) / 2.6, 0, 1)
        kept = x > line if rake > 13 else True
        along = stripes(st, g)
        fresh = np.clip(edge * 2.2 - 0.9, 0, 1) * (edge > 0.42)
        rgb += (along * fresh * kept * (0.45 + 0.55 * (edge > 0.93)) * table)[:, None] * colour
        if rake > 13:
            rgb += ((np.abs(x - line) < 0.06) * 0.9 * table)[:, None] * c["ball"]
        elif rake < 0.3:
            st["bets"] *= 0.5
    elif look == 2:
        # Two hubs, turning against each other like a wheel and its cone
        spin = st["ang"] * w["side"] * 1.5
        blade = (w["turn"] - spin) % (1 / 3) * 3
        reach = np.minimum(st["steps"][w["hub"]], st["steps"][w["hub"] ^ 7])
        fan = (blade < 0.45) & (reach < 1.05 + 0.45 * h.level)
        rings = (reach * 5 - 1.0 * st["ang"] * POCKETS) % 1.0 < 0.62
        rgb += ((fan & rings) * (0.45 + 0.55 * st["knock"]) * table)[:, None] * np.where((w["side"] > 0)[:, None], main, c["gold"])
    else:
        # Everything on one number: a single wedge, hub to hub, that follows the ball
        gap = np.abs((w["turn"] - st["ball"] + 0.5) % 1.0 - 0.5)
        wide = 0.045 + 0.06 * h.level
        wedge = gap < wide
        rgb += (wedge * (0.5 + 0.5 * st["knock"]) * table)[:, None] * main
        rgb += (((gap > wide + 0.02) & (gap < wide + 0.045)) * 0.8 * st["fret"] * table)[:, None] * c["gold"]
    if playing and calm < 0.5 and look != 1:
        # The snare rattles the frets
        rgb += (w["rim"] & ((inside < 0.07) | (inside > 0.93)))[:, None] * c["ball"] * (0.7 * st["fret"] * table_(table))
    rgb *= s.light

    # --- all in: every chip is pushed into one corner ------------------------
    along = stripes(st, g)
    if push > 0:
        edge_of = 3.0 * (1 - push)
        rgb += ((along & (far > edge_of) & (far < edge_of + 0.9 - 0.45 * push)) * 0.9 * alive)[:, None] * c["gold"]
        rgb += ((far < 0.32) * push**2 * alive)[:, None] * c["gold"] * s.hero_light
    if st["pay"] < 8:
        # and the payout: three rows of chips burst out of it
        first = st["scene"] == 0
        for k in range(3 if first else 1):
            d = far - (out - 0.75 * k)
            rgb += ((along & (d < 0) & (d > -0.42)) * (1.0 - 0.15 * k))[:, None] * c["gold"]
        rgb += ((far < 0.36) * (1 - st["pay"] / 8) * (0.6 + 0.4 * ear.thump))[:, None] * (other if not first else c["gold"])

    # --- the ball, on top -------------------------------------------------------
    st["trail"] *= np.exp(-n / (0.22 + 0.5 * calm))
    way = max(1, min(6, int(abs(st["ball"] - was) * 60) + 1))
    for q in range(1, way + 1):
        spot = (was + (st["ball"] - was) * q / way) % 1.0
        there = w["path"][min(len(w["where"]) - 1, np.searchsorted(w["where"], spot))].astype(np.float32)
        off = st["xyz"] - there
        gap = np.einsum("ij,ij->i", off, off)
        st["trail"][gap < 0.17**2] = q / way
    now = gap < (0.19 + 0.09 * st["knock"]) ** 2
    show = alive * s.hero_light * (1 - push)
    rgb *= 1 - (gap < 0.42**2)[:, None] * 0.9 * show  # a moat of dark, so it always reads
    rgb += (st["won"] * 0.75 * show * (gap >= 0.42**2))[:, None] * (c["gold"] if look != 3 else c["ball"])
    rgb += (np.where(now, 1.0, 0.45 * st["trail"] ** 2) * show)[:, None] * c["ball"]


def table_(t):
    return t[:, None] if np.ndim(t) else t


def stripes(st, g):
    """Chips seen edge on, stacked along whichever way each edge runs."""
    if "along" not in st:
        axis = np.abs(st["xyz"]).argmin(axis=1)
        st["along"] = np.choose(axis, st["stripe"])
    return st["along"]
