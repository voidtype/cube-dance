"""Somebody making a stone axe. A rough grey lump, bigger than the cube can hold, turns slowly in the dark, and you see it
only where the frame runs through its flat facets. Each dry tek of the snare strikes one facet: it flashes, that side of
the lump is gone, and a curved flake drops, skids along the floor rails and lies there glowing dull honey. Tek by tek the
lump gets thinner, meaner and more even, until it's a blade.

On the drop the blade is as tall as the cube: glassy black, seen by its white rippled edge and the faint scars behind
it. It chops down through the frame from corner to corner, bites, lifts, and chops again, throwing the flakes about. Then
the chops come from the other corner, then the finished axe turns on show, then two blades cross. Later drops
start with the pair.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "TEK", "artist": "Monty/Visages", "bpm": 140, "seconds": 252}
SWATCHES = {"stone": "#7d858c", "chalk": "#f4f8ff", "honey": "#d07a14", "ember": "#ff9d2e", "glass": "#33719a"}
SIDES, TEKS = 18, 26        # facets on the lump, teks to finish it
UNIT = 1 / np.sqrt(3)
HANG = -0.75               # where the axe waits between chops, metres past the middle


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    # Facets spread evenly round a ball, then roughened, in opposite pairs so it can end up symmetrical
    k = np.arange(SIDES // 2) + 0.5
    up = 1 - k / (SIDES // 2)
    turn = np.pi * (1 + 5 ** 0.5) * k
    half = np.stack((np.sqrt(1 - up ** 2) * np.cos(turn), np.sqrt(1 - up ** 2) * np.sin(turn), up), 1)
    half += rng.normal(0, 0.10, half.shape)
    half /= np.linalg.norm(half, axis=1)[:, None]
    half[np.abs(half[:, 0]).argmax()] = (1.0, 0.0, 0.0)          # the flat of the axe
    face = np.concatenate((half, -half)).astype(np.float32)
    rough = rng.uniform(1.90, 2.25, SIDES)
    # The finished axe: thin across its first axis, wide along the second, long along the third
    done = np.minimum(np.sqrt((face[:, 0] * 0.32) ** 2 + (face[:, 1] * 2.0) ** 2 + (face[:, 2] * 2.4) ** 2), rough)
    floor = np.flatnonzero(y < -1.0)
    lap = (np.arctan2(z, x) / (2 * np.pi) % 1.0)[floor].astype(np.float32)
    ways = []
    for d in ((1, -1, 1), (-1, -1, 1)):                          # the two chops, each from a top back corner to a front one
        d = np.array(d) * UNIT
        side = np.cross(d, (0.0, 1.0, 0.0))
        side /= np.linalg.norm(side)
        q, r = cube.xyz @ d, cube.xyz @ side
        curve = 0.16 * (r / 1.8) ** 2                             # an axe's edge is bowed
        ways.append(((q + curve).astype(np.float32), (0.045 * np.abs(np.sin(7.5 * r))).astype(np.float32), r.astype(np.float32)))
    return {
        "hero": Hero("drums"), "score": Score(), "face": face, "rough": rough, "done": done, "order": rng.permutation(SIDES),
        "shade": np.concatenate([rng.permutation(np.linspace(0.16, 0.62, SIDES // 2)) for _ in range(2)]).astype(np.float32),
        "cut": rough.copy(), "aim": rough.copy(), "teks": 0, "hit": 0, "flash": 9.0, "wait": 9.0, "spin": 0.4,
        "floor": floor, "lap": lap, "flakes": [], "ways": ways, "chop": [9.0, 9.0], "deep": [1.0, 1.0], "from": [HANG, HANG], "at": [HANG, HANG], "turn": 0, "axe": False,
    }


def fresh(st):
    st["cut"], st["aim"], st["teks"], st["axe"] = st["rough"].copy(), st["rough"].copy(), 0, False


def strike(st, rng, hard):
    """A flake comes off: aim the next facet at the finished shape and drop a piece on the floor."""
    i = st["hit"] = int(st["order"][st["teks"] % SIDES])
    st["teks"] += 1
    part = min(1.0, st["teks"] / TEKS)
    for j in (i, (i + SIDES // 2) % SIDES):                       # its opposite number follows, so it evens out
        st["aim"][j] = st["rough"][j] + (st["done"][j] - st["rough"][j]) * min(1.0, part + (0.35 if j == i else 0.1))
    if st["teks"] >= TEKS:
        st["aim"][:] = st["done"]
    st["flash"] = 0.0
    way = 1 if rng.random() < 0.5 else -1
    st["flakes"] = st["flakes"][-8:] + [[0.0, rng.random(), way * hard * rng.uniform(0.10, 0.24), rng.uniform(0.018, 0.036)]]


def lump(rgb, f, st, light, glassy):
    c, spin = f.colour, st["spin"]
    a, b = spin, 0.55 * np.sin(spin * 0.7)
    yaw = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    tip = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    stand = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])        # the long way up
    out = (f.cube.xyz @ (st["face"] @ (yaw @ tip @ stand).T).T.astype(np.float32)) - st["cut"].astype(np.float32)
    top = out.argmax(axis=1)
    deep = out[np.arange(len(out)), top]
    body = deep < 0
    edge = np.clip(1.4 + deep / 0.05, 0, 1) * (deep < 0.02)
    tone = st["shade"][top]
    hit = np.exp(-st["flash"] / 0.35) * (top == st["hit"]) * (deep > -0.75) * (deep < 0.05)
    if glassy:
        ripple = (np.sin(deep * 34) > 0.55) * 0.55
        rgb += c["glass"] * (body * ripple * light)[:, None]
        rgb += c["chalk"] * (np.clip(1.5 + deep / 0.09, 0, 1) * (deep < 0.03) * light)[:, None]
    else:
        rgb += c["stone"] * (body * tone * light)[:, None]
        rgb += c["stone"] * (0.7 * edge * light)[:, None]
    rgb += c["chalk"] * (1.1 * hit)[:, None]


def blade(rgb, f, st, which, since, deep, glint):
    """One chop, ``since`` beats after it was let go. Falls in a third of a beat, bites, then lifts."""
    q, ripple, across = st["ways"][which]
    c = f.colour
    low = 1.75 if deep >= 1 else 0.25
    if since < 0.34:
        at = st["from"][which] + (low - st["from"][which]) * (since / 0.34) ** 1.4
    elif since < 1.25:
        at = low + 0.07 * np.exp(-(since - 0.34) / 0.12) * np.sin(40 * since)
    else:
        up = np.clip((since - 1.25) / 1.5, 0, 1)
        at = low + (HANG - low) * up * up * (3 - 2 * up) + 0.10 * up * np.sin(since * np.pi / 4)
    st["at"][which] = at
    lift = 1.0 if since < 1.25 else 0.7
    back = at - q                                                 # metres behind the edge
    honed = np.clip(1.5 - np.abs(back - 0.07 - ripple) / (0.075 + ripple), 0, 1)
    bite = np.exp(-max(since - 0.30, 0) / 0.5) if since > 0.30 else 0.5
    scars = (np.sin(back * 21 + 1.3 * np.sin(4 * across)) > 0.35) & (back > 0.22) & (back < 1.45)
    rgb += c["glass"] * (scars * lift * (0.45 + 0.75 * bite) * np.clip(1.5 - back, 0.2, 1))[:, None]
    spine = np.clip(1.5 - np.abs(back - 1.5) / 0.05, 0, 1)
    rgb += c["glass"] * (0.9 * lift * spine)[:, None]
    white = honed * lift * (0.7 + 0.3 * glint + 0.6 * bite)
    rgb *= (1 - np.minimum(white, 1))[:, None]
    rgb += c["chalk"] * np.minimum(white, 1)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        fresh(st)
        st.update(at=[HANG, HANG], flakes=[], chop=[9.0, 9.0], flash=9.0, wait=9.0)
    alive = min(1.0, 5 * f.energy)
    storm = s.drops > 0 and s.storm > 0.6
    st["wait"] += beats
    st["flash"] += beats
    st["spin"] += beats * (0.075 + 0.05 * storm)
    act = (s.scene + (3 if s.drops % 2 == 0 else 0)) % 4 if storm else 9
    tek = ear.snap and st["wait"] > 0.8

    if storm:
        # --- the axe at work: a snare is a full chop, a kick a short one ----------------------
        st["chop"] = [v + beats for v in st["chop"]]
        if s.drop:
            st["chop"], st["wait"], st["deep"] = [0.0, 0.0 if act == 3 else 9.0], 0.0, [1.0, 1.0]
            st["turn"], st["from"] = 0, [-1.1, -1.1]
            for _ in range(4):
                strike(st, rng, 2.0)
        elif tek or (ear.kick and st["wait"] > 0.95):
            full = 1.0 if ear.snap else 0.0
            who = (0, 1) if act == 3 and full else (st["turn"] % 2,) if act == 3 else (act % 2,)
            for i in who:
                st["chop"][i], st["deep"][i], st["from"][i] = 0.0, full, min(st["at"][i], 0.0)
            st["turn"] += 1
            st["wait"] = 0.0
            strike(st, rng, 1.0 + full)
        st["cut"], st["aim"], st["axe"] = st["done"].copy(), st["done"].copy(), True
        if act == 2:
            lump(rgb, f, st, 0.75 + 0.25 * ear.thump, True)
        else:
            for i in ((0, 1) if act == 3 else (act % 2,)):
                blade(rgb, f, st, i, st["chop"][i], st["deep"][i], ear.air)
    else:
        # --- making it ------------------------------------------------------------------------
        if st["axe"] or st["teks"] > TEKS + 16:
            fresh(st)
        if tek:
            st["wait"] = 0.0
            strike(st, rng, 1.0)
        st["cut"] += (st["aim"] - st["cut"]) * (1 - np.exp(-beats / 0.06))
        lump(rgb, f, st, alive * (0.55 + 0.25 * ear.rumble), False)

    # --- flakes: skid along the floor, then lie there --------------------------------------------
    lap, warm, hot = st["lap"], np.zeros(len(st["floor"]), np.float32), np.zeros(len(st["floor"]), np.float32)
    for flake in st["flakes"]:
        flake[0] += beats
        age, start, slide, size = flake
        place = start + slide * (1 - np.exp(-age / 0.9)) + (0.004 * ear.thump * np.sin(start * 90) if storm else 0)
        gap = np.abs((lap - place + 0.5) % 1.0 - 0.5)
        shape = gap < size
        warm = np.maximum(warm, shape * (0.42 + 0.35 * ear.rumble) * np.exp(-age / 40))
        hot = np.maximum(hot, shape * np.exp(-age / 0.7))
    rgb[st["floor"]] *= (1 - np.maximum(warm, hot))[:, None]
    rgb[st["floor"]] += (c["honey"] * (warm * (1 - hot))[:, None] + c["ember"] * hot[:, None]) * max(alive, 0.2)
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
