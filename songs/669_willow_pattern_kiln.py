"""A willow-pattern plate that paints itself, gets fired, and is mended with gold.

Every note of the piano and strings pulls one wet white brush tip along an edge and leaves a curl of
cobalt that dries behind it: first a bridge with three people crossing, then the willow hanging off the
near corner, a pagoda in tiers, a fretted rim. Two white birds sit on the top front edge. The drop fires
the kiln: the same strokes go molten orange from the floor up, and the birds take off round the frame,
leaving two black bird-shaped holes in the glaze. When the beat goes they come home to the holes.
The second drop breaks the plate. Hard black cracks split it, and gold runs along every break.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9219704_Porcelain_Pola___Bryson_Remix", "artist": "", "bpm": 176.06, "seconds": 327}
SWATCHES = {"milk": "#f2f0e2", "cobalt": "#0b2dff", "wash": "#3f7dff", "glaze": "#ff5205",
            "molten": "#ffc04a", "gold": "#ffb000"}

# corners: 1 and 5 are front bottom, 3 and 7 front top, 0 4 2 6 the same behind
PICTURES = (
    ((1, 5, "bridge", 0.0, 1.0), (1, 3, "curl", 0.0, 0.62), (5, 7, "curl", 0.0, 0.40), (5, 4, "curl", 0.0, 0.75),
     (3, 7, "leaf", 0.1, 0.9)),
    ((7, 3, "curl", 0.0, 0.8), (7, 6, "curl", 0.0, 0.9), (7, 5, "strand", 0.0, 0.85), (3, 1, "strand", 0.0, 0.5),
     (6, 4, "strand", 0.0, 0.65), (1, 5, "leaf", 0.15, 0.85)),
    ((5, 7, "tiers", 0.0, 1.0), (1, 3, "tiers", 0.0, 0.7), (3, 7, "curl", 0.15, 0.85), (4, 6, "tiers", 0.0, 0.85),
     (5, 4, "bridge", 0.0, 1.0)),
    ((3, 7, "fret", 0.0, 1.0), (7, 6, "fret", 0.0, 1.0), (6, 2, "fret", 0.0, 1.0), (2, 3, "fret", 0.0, 1.0),
     (5, 7, "curl", 0.0, 0.7), (1, 3, "curl", 0.0, 0.45)),
)
LOOPS = ((3, 7, 6, 2), (7, 3, 1, 5))  # both birds' ways round include the top front edge
PERCH = (0.33, 0.33)  # how far along that edge each one sits, from its own end


def _stroke(cube, a, b, style, t0, t1):
    """The lights of one brushstroke, how far along it each one is, and the bare china line under it."""
    pix, t = cube.route(a, b)
    axis = {4: 0, 2: 1, 1: 2}[a ^ b]
    p = cube.xyz[pix]
    sides = [k for k in (1, 0, 2) if k != axis][:2]  # height first, if the edge has one
    middle = np.sign(cube.corner_xyz[a]) * 1.17
    u, v = (p[:, k] - middle[k] for k in sides)
    out = u * np.sign(middle[sides[0]]) + v * np.sign(middle[sides[1]])
    turn = np.arctan2(v, u)
    k = np.clip((t - t0) / (t1 - t0), 0, 1)
    if style == "curl":  # winds round the four bars and thins to a point
        on = np.cos(turn - 2 * np.pi * 2.2 * t) > -0.15 + 0.95 * k**2
    elif style == "bridge":  # a deck with legs under it
        on = (u > 0.05) | (t * 7 % 1 < 0.24)
    elif style == "strand":  # leaves down each bar, every bar a different length
        on = (k < 0.55 + 0.45 * np.cos(turn * 1.5 + 0.7) ** 2) & ((t * 9 + turn / 3) % 1 < 0.62)
    elif style == "tiers":  # roofs: wide at the eaves
        step = t * 4 % 1
        on = (step < 0.20) | ((step < 0.62) & (out < -0.05))
    elif style == "fret":
        step = t * 8 % 1
        on = np.where(step < 0.5, out > 0.05, out < -0.05) | (np.abs(step - 0.5) < 0.07)
    else:
        on = (t * 5 % 1 < 0.45) & (np.abs(u) + np.abs(v) > 0.2)
    inside = (t >= t0) & (t <= t1)
    keep, line = on & inside, inside & (out > 0.22)
    return pix[keep], k[keep].astype(np.float32), pix[line], k[line].astype(np.float32), pix[inside]


def _along(cube, loop, at):
    """The point this many edges round a loop of four corners."""
    k = int(at) % 4
    a, b = (cube.corner_xyz[loop[j % 4]] for j in (k, k + 1))
    return (a + (b - a) * (at % 1)) * 0.9


def setup(cube):
    rng = cube.rng
    # A few flat cuts through the plate: which shard each light is on, and how close to a break
    crack, shard = np.full(cube.n, 9.0, np.float32), np.zeros(cube.n, int)
    for k in range(5):
        way = rng.normal(size=3)
        way /= np.linalg.norm(way)
        d = cube.xyz @ way - rng.uniform(-0.7, 0.7)
        crack, shard = np.minimum(crack, np.abs(d)), shard * 2 + (d > 0)
    tone = rng.random(64)[shard]
    return {
        "hero": Hero("stab", 330, 1500), "score": Score(), "at": Place(cube),
        "strokes": [[_stroke(cube, *w) for w in pic] for pic in PICTURES],
        "crack": crack, "chip": tone, "from": np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1),
        "ledge": cube.route(3, 7)[0],
        "homes": [np.linalg.norm(cube.xyz - _along(cube, loop, p), axis=1) for loop, p in zip(LOOPS, PERCH)],
        "drawn": np.zeros(6), "age": np.full(6, 99.0), "next": 0, "pic": 0, "scene": 0, "wait": 0.0,
        "old": None, "fly": list(PERCH), "heat": 0.0, "rise": 0.0, "seam": 0.0, "burnt": 0.0, "fires": 0, "lit": False, "flap": 0.0,
    }


def _bird(d, open_):
    """Two wings with a gap for the body, wide or folded."""
    return ((d < open_) & (d > 0.09)).astype(np.float32)


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["drawn"][:], m["age"][:] = 0, 99
        m.update(next=0, old=None, heat=0.0, seam=0.0, wait=0.0, fly=list(PERCH), burnt=0.0, fires=0, lit=False)
    fired = s.drops > 0 or s.opened > 96
    m["heat"] += (s.storm * fired - m["heat"]) * (1 - np.exp(-beats / (0.3 if s.since < 4 else 3)))
    heat = m["heat"]
    m["burnt"] += beats * (heat > 0.6)
    struck = s.drop or heat > 0.5 and not m["lit"]
    if struck:
        m["rise"], m["lit"] = 0.0, True
    elif m["lit"] and heat < 0.3:  # the kiln has gone out. Only a proper firing counts.
        m["fires"] += m["burnt"] > 48
        m["lit"], m["burnt"], m["seam"] = False, 0.0, 0.0
    m["rise"] += beats

    # --- painting -----------------------------------------------------------------
    pic = m["strokes"][m["pic"]]
    m["wait"] += beats
    full = m["next"] >= len(pic)
    if full and m["wait"] > (16 if heat > 0.5 else 12) or s.scene != m["scene"] and m["next"] > 2:
        m["old"] = [m["pic"], m["drawn"].copy(), 1.0]
        m["pic"] = (m["pic"] + 1) % len(PICTURES)
        m["drawn"][:], m["age"][:] = 0, 99
        m["next"], pic, full = 0, m["strokes"][m["pic"]], False
    m["scene"] = s.scene
    if struck:  # everything the plate still lacks is there when the kiln door shuts
        m["drawn"][:len(pic)], m["next"], full, m["wait"] = 1.0, len(pic), True, 0.0
    if not full and m["wait"] > 0.7 and (h.note or m["wait"] > 6 and ear.beat):
        m["age"][m["next"]], m["wait"] = 0.0, 0.0
        m["next"] += 1
    m["age"] += beats
    begun = np.arange(6) < m["next"]
    m["drawn"] = np.where(begun, np.minimum(1.12, m["drawn"] + beats / 2.6), 0.0)

    if m["old"]:
        m["old"][2] -= beats / 3
        if m["old"][2] <= 0:
            m["old"] = None
    paint = np.zeros(g.n, np.float32)
    tip = np.zeros(g.n, np.float32)
    china = np.zeros(g.n, np.float32)
    if m["old"]:
        n, drawn, left = m["old"]
        for (pix, k, *_), d in zip(m["strokes"][n], drawn):
            gone = k > 1 - left  # wiped off from where the stroke began
            paint[pix[gone & (k < d)]] = 0.6
    for (pix, k, line, lk, _), d in zip(pic, m["drawn"]):
        if d <= 0:
            continue
        back = d - k
        paint[pix] = np.maximum(paint[pix], (back > 0) * (0.62 + 0.38 * np.exp(-np.maximum(back, 0) / 0.3)))
        if d < 1.1:
            tip[pix] = np.maximum(tip[pix], (back > 0) * (back < 0.11))
        china[line] = np.maximum(china[line], lk < d)

    # The birds' shapes: open on the beat, folded between
    m["flap"] = 1.0 if ear.beat else m["flap"] * np.exp(-beats / 0.45)
    for j, loop in enumerate(LOOPS):
        home = PERCH[j]
        gone = (m["fly"][j] - home) % 4
        if heat > 0.5:
            m["fly"][j] = (m["fly"][j] + beats * (0.25 if not m["fires"] else 0.34)) % 4
        elif gone > 1e-6:  # fly on until home comes round
            step = beats * 0.3
            m["fly"][j] = home if gone + step >= 4 else (m["fly"][j] + step) % 4
    away = [min((x - y) % 4, (y - x) % 4) * 2.6 for x, y in zip(m["fly"], PERCH)]
    hole = np.zeros(g.n, bool)
    for d, far in zip(m["homes"], away):
        hole |= d < 0.36 if far > 0.3 or heat > 0.3 else d < 0.42

    # --- colour: cobalt, or whatever the kiln has reached ---------------------------
    pulse = 0.5 + 0.5 * ear.thump
    level = m["rise"] / 3.0 if m["rise"] < 3 else 9.0  # the fire takes three beats to the top
    hot = heat * np.clip((level - g.up) * 12, 0, 1)
    front = heat * (np.abs(level - g.up) < 0.05)
    cold = paint * (1 - hot) * (0.72 + 0.28 * h.shine) * alive
    rgb += c["cobalt"] * cold[:, None]
    rgb += c["milk"] * (china * (0.20 + 0.10 * h.level) * (1 - hot) * alive)[:, None]
    if heat > 0.02:
        second = m["fires"] >= 1
        m["seam"] = m["seam"] + beats * 0.55 if second else 0.0
        # the glaze runs and floods the edges it was painted on. The strokes stay the hottest part.
        flood = np.zeros(g.n, np.float32)
        flood[m["ledge"]] = 1
        for (*_, all_), d in zip(pic[:4], m["drawn"]):
            if d > 0:
                flood[all_] = np.minimum(1.0, d)
        glow = hot * (0.34 * flood * (0.5 + 0.5 * pulse) + 0.66 * paint * pulse)
        if second:
            split = m["crack"] < 0.075
            glow = glow * ~split * np.where(m["chip"] > 0.5, 1.0, 0.45)
        rgb += c["glaze"] * glow[:, None]
        # a hotter belt climbs the plate once a bar
        belt = np.abs((m["rise"] / 4 % 1) * 1.3 - 0.15 - g.up) < 0.09
        rgb += c["molten"] * (belt * (paint + flood > 0) * hot * 0.8)[:, None]
        rgb += c["molten"] * (front * 0.9)[:, None]
        # flames licking up the feet of the posts, each bar of the truss its own height
        lick = 0.05 + (0.16 + 0.34 * g.lane) * (0.35 * ear.rumble + 0.65 * ear.thump)
        rgb += c["glaze"] * (g.post * (g.up < lick + 0.09) * heat * 0.8)[:, None]
        if second:  # gold finds its way along the breaks, from the near top corner
            run = (m["crack"] < 0.04) & (m["from"] < m["seam"])
            rgb[run] = c["gold"] * (0.75 + 0.35 * ear.crack) * heat
            lead = (m["crack"] < 0.075) & (np.abs(m["from"] - m["seam"]) < 0.2)
            rgb[lead] = c["milk"]
    rgb[hole] = 0
    rgb *= s.light

    # --- the brush tip and the birds, over everything ----------------------------------
    now = s.hero_light * alive
    wet = tip > 0
    rgb[wet] = c["milk"] * now * (1 - 0.35 * heat)
    for j, loop in enumerate(LOOPS):
        d = np.linalg.norm(f.cube.xyz - _along(f.cube, loop, m["fly"][j]), axis=1)
        flying = away[j] > 0.02 or heat > 0.5
        open_ = 0.22 + (0.26 * m["flap"] if flying else 0.09 * h.level)
        wing = _bird(d, open_)
        tips = wing * (d > open_ - 0.08)
        rgb += (c["milk"] - rgb) * (wing * now)[:, None]
        rgb += (c["wash"] - rgb) * (tips * now * 0.8 * (1 - heat))[:, None]
