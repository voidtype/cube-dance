"""A willow-pattern plate that paints itself, gets fired, and is mended with gold.

Every note of the piano and strings pulls one wet white brush tip along an edge and leaves a curl of
cobalt that dries behind it: first a bridge with three people crossing, then the willow hanging off the
near corner, a pagoda in tiers, a fretted rim. Two white birds sit on the top front edge. When the hats
wind up, embers wake along the front floor and the painting wipes itself away to a last stroke or two.
The weight fires the kiln: solid molten orange climbs all four posts from a burning floor in one beat,
and the birds take off, leaving two black bird-shaped holes in the glaze on the top front edge. When the
beat goes they come home to the holes. The second firing breaks the plate: hard black cracks split it,
and gold runs along every break.
"""
from collections import deque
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


def _merge(strokes):
    """One picture's strokes as flat arrays, so a frame draws them in one go: which light, how far along, which stroke."""
    def flat(pix, along):
        which = np.concatenate([np.full(len(w[pix]), n) for n, w in enumerate(strokes)])
        return np.concatenate([w[pix] for w in strokes]), np.concatenate([w[along] for w in strokes]), which
    flood = np.concatenate([w[4] for w in strokes]), np.concatenate([np.full(len(w[4]), n) for n, w in enumerate(strokes)])
    return flat(0, 1), flat(2, 3), flood


def setup(cube):
    rng, xyz = cube.rng, np.asarray(cube.xyz, np.float32)
    # A few flat cuts through the plate: which shard each light is on, and how close to a break
    crack, shard = np.full(cube.n, 9.0, np.float32), np.zeros(cube.n, int)
    for k in range(5):
        way = rng.normal(size=3)
        way /= np.linalg.norm(way)
        d = cube.xyz @ way - rng.uniform(-0.7, 0.7)
        crack, shard = np.minimum(crack, np.abs(d)), shard * 2 + (d > 0)
    tone = rng.random(64)[shard]
    # The lights a bird can touch while it's on each side of its loop
    lights = []
    for loop in LOOPS:
        for k in range(4):
            a, b = _along(cube, loop, k), _along(cube, loop, k + 0.9999)
            t = np.clip(((cube.xyz - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            pix = np.flatnonzero(np.linalg.norm(cube.xyz - a - t[:, None] * (b - a), axis=1) < 0.55)
            lights.append((pix, xyz[pix]))
    home = np.min([np.linalg.norm(cube.xyz - _along(cube, loop, p), axis=1) for loop, p in zip(LOOPS, PERCH)], axis=0)
    at = Place(cube)
    up = at.up.astype(np.float32)
    split = crack < 0.075
    return {
        "hero": Hero("stab", 330, 1500), "score": Score(), "n": cube.n, "up": up,
        "strokes": [_merge([_stroke(cube, *w) for w in pic]) for pic in PICTURES], "count": [len(pic) for pic in PICTURES],
        "crack": np.flatnonzero(split), "deep": crack[split], "from": np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1)[split],
        "shard": np.where(split, 0.0, np.where(tone > 0.5, 1.0, 0.5)).astype(np.float32),
        "ledge": cube.route(3, 7)[0], "holes": np.flatnonzero(home < 0.40), "lights": lights,
        # What the fire takes whole: all four posts, and the near floor and rim
        "kiln": (at.post | at.corner | (at.z > 0.7)).astype(np.float32),
        "tone": np.clip(1 - 1.5 * up, 0, 1) ** 2, "hearth": np.flatnonzero((up < 0.16) & (at.z > 0.7)),
        "feet": np.flatnonzero(at.post & (up < 0.62)), "lane": at.lane.astype(np.float32), "grain": at.grain,
        "drawn": np.zeros(6), "age": np.full(6, 99.0), "next": 0, "pic": 0, "scene": 0, "wait": 0.0,
        "old": None, "fly": list(PERCH), "heat": 0.0, "rise": 99.0, "seam": 0.0, "fires": 0, "lit": False, "flap": 0.0,
        "now": 0.0, "hiss": 0.0, "usual": 0.0, "most": 1e-3, "past": deque(), "clock": 0.0, "stoke": 0.0, "out": 0.0, "body": 0.0,
    }


def listen(m, f, s, beats):
    """Weighs the low end by the bar. True on the hit where the full weight lands, and only there."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64 or beats <= 0:
        return False
    mono = np.asarray(wave).mean(axis=1)
    total = np.cumsum(mono, dtype=np.float64)
    low = float(np.sqrt(np.mean(np.square((total[12:] - total[:-12]) / 12))))
    whole = float(np.sqrt(np.mean(np.square(mono))))
    m["clock"] += beats
    now, past = m["clock"], m["past"]
    while past and past[0][0] < now - 4:
        past.popleft()
    before = max((v for at, v in past if at < now - 0.25), default=9.0)
    past.append((now, low))
    m["most"] = max(low, m["most"] * np.exp(-f.dt / 300))
    bar = 1 - np.exp(-beats / 4)
    m["now"] += (low - m["now"]) * bar
    m["hiss"] += (max(whole * whole - low * low, 0.0) ** 0.5 - m["hiss"]) * bar
    m["usual"] += (m["hiss"] - m["usual"]) * (1 - np.exp(-beats / (48 if now > 24 else 6)))
    # Bright and busy with nothing underneath: somebody is stoking the kiln
    winding = now > 32 and not m["lit"] and m["hiss"] > 1.24 * m["usual"] and m["now"] < 0.42 * m["hiss"]
    m["stoke"] = min(24.0, m["stoke"] + beats) if winding else max(0.0, m["stoke"] - 2 * beats)
    # A mix this heavy for eight beats is a firing too, for when the music starts in the middle of one
    m["body"] = m["body"] + beats if m["now"] > 1.3 * m["hiss"] and m["now"] > 0.4 * m["most"] else 0.0
    m["out"] = m["out"] + beats if m["now"] < 0.3 * m["most"] else 0.0
    return bool(now > 4 and low > 0.35 and low > 0.6 * m["most"] and low > 1.45 * before and m["rise"] > 24)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats, up = s.ear, f.dt / s.span, m["up"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["drawn"][:], m["age"][:] = 0, 99
        m["past"].clear()
        m.update(next=0, old=None, heat=0.0, seam=0.0, wait=0.0, fly=list(PERCH), fires=0, lit=False, rise=99.0,
                 now=0.0, hiss=0.0, usual=0.0, clock=0.0, stoke=0.0, out=0.0, body=0.0)
    m["rise"] += beats
    landed = listen(m, f, s, beats)
    struck = landed and (not m["lit"] or m["rise"] > 100)
    if struck or not m["lit"] and m["body"] > 8:
        m["fires"] += 1
        m["lit"], m["seam"], m["stoke"], m["out"] = True, 0.0, 0.0, 0.0
        if struck:
            m["rise"], m["heat"] = 0.0, 1.0
    elif m["lit"] and m["out"] > 3 and m["rise"] > 16:  # the kiln has gone out
        m["lit"] = False
    m["heat"] += (m["lit"] - m["heat"]) * (1 - np.exp(-beats / 3))
    heat = m["heat"] if m["heat"] > 0.02 else 0.0

    # --- painting -----------------------------------------------------------------
    count = m["count"][m["pic"]]
    m["wait"] += beats
    full = m["next"] >= count
    hush = m["stoke"] > 12  # the painting wipes itself away before the fire
    if not hush and (full and m["wait"] > (16 if heat > 0.5 else 12) or s.scene != m["scene"] and m["next"] > 2):
        m["old"] = [m["pic"], m["drawn"].copy(), 1.0]
        m["pic"] = (m["pic"] + 1) % len(PICTURES)
        m["drawn"][:], m["age"][:] = 0, 99
        m["next"], count, full = 0, m["count"][m["pic"]], False
    m["scene"] = s.scene
    if struck:  # everything the plate still lacks is there when the kiln door shuts
        m["drawn"][:count], m["next"], full, m["wait"] = 1.0, count, True, 0.0
    if not full and not hush and m["wait"] > 0.7 and (h.note or m["wait"] > 6 and ear.beat):
        m["age"][m["next"]], m["wait"] = 0.0, 0.0
        m["next"] += 1
    m["age"] += beats
    m["drawn"] = np.where(np.arange(6) < m["next"], np.minimum(1.12, m["drawn"] + beats / 2.6), 0.0)
    if m["old"]:
        m["old"][2] -= beats / 3
        if m["old"][2] <= 0:
            m["old"] = None
    left = np.ones(6, np.float32)
    if m["stoke"] > 12:
        left[:] = np.clip((14 + 1.3 * np.arange(6)[::-1] - m["stoke"]) / 2, 0, 1)  # the last ones painted go first
        left[0] = 1.0

    paint, tip = np.zeros(m["n"], np.float32), None
    if m["old"]:
        n, drawn, remains = m["old"]
        pix, k, which = m["strokes"][n][0]
        paint[pix[(k > 1 - remains) & (k < drawn[which])]] = 0.6  # wiped off from where the stroke began
    (pix, k, which), (line, lk, lw), (all_, aw) = m["strokes"][m["pic"]]
    drawn = m["drawn"].astype(np.float32)
    back = drawn[which] - k
    on = back > 0
    paint[pix[on]] = ((0.62 + 0.38 * np.exp(-back / 0.3)) * left[which])[on]
    wet = on & (back < 0.11) & (drawn[which] < 1.1)
    tip = pix[wet]

    # The birds: open on the beat, folded between
    m["flap"] = 1.0 if ear.beat else m["flap"] * np.exp(-beats / 0.45)
    for j in range(2):
        gone = (m["fly"][j] - PERCH[j]) % 4
        if heat > 0.5:
            m["fly"][j] = (m["fly"][j] + beats * (0.25 if m["fires"] < 2 else 0.34)) % 4
        elif gone > 1e-6:  # fly on until home comes round
            step = beats * 0.3
            m["fly"][j] = PERCH[j] if gone + step >= 4 else (m["fly"][j] + step) % 4

    # --- colour: cobalt, or whatever the kiln has reached ---------------------------
    pulse = 0.5 + 0.5 * ear.thump
    level = 0.12 + m["rise"] if m["rise"] < 1 else 9.0  # one beat from the floor to the top
    hot = np.clip((level - up) * 12, 0, 1) * np.float32(heat)
    rgb += c["cobalt"] * (paint * (1 - hot) * np.float32((0.72 + 0.28 * h.shine) * alive))[:, None]
    dry = lk < drawn[lw]
    rgb[line[dry]] += c["milk"] * ((0.20 + 0.10 * h.level) * alive * (1 - heat) * left[lw[dry]])[:, None]
    if m["stoke"] > 1:  # embers, waking up along the near floor
        i = m["hearth"]
        ember = np.clip(m["grain"][i] * 3 - 2.4 + m["stoke"] / 10 + 0.5 * ear.crack, 0, 1)
        rgb[i] += c["glaze"] * (ember * np.float32(alive * (0.10 + 0.015 * m["stoke"])))[:, None]
    if heat:
        second = m["fires"] >= 2
        first = float(np.exp(-max(0.0, m["rise"] - 12) / 6))  # solid for a few bars, then it runs along the strokes
        flood = np.zeros(m["n"], np.float32)
        flood[all_] = np.minimum(1, drawn[aw])
        flood[m["ledge"]] = 1
        glow = 0.40 * flood * (0.5 + 0.5 * pulse) + 0.60 * paint * pulse
        glow = np.maximum(glow, m["kiln"] * np.float32((0.22 + 0.68 * first) * (0.80 + 0.20 * ear.thump)))
        if second:
            glow *= m["shard"]
        glow *= hot
        rgb += c["glaze"] * glow[:, None]
        rgb += c["molten"] * (glow * m["tone"] * np.float32(0.35 + 0.35 * ear.thump))[:, None]
        if m["rise"] < 1:  # the fire's front, going up
            rgb += c["molten"] * (np.abs(level - up) < 0.07)[:, None]
        else:  # a hotter belt climbs the plate once a bar
            belt = np.abs((m["rise"] / 4 % 1) * 1.3 - 0.15 - up) < 0.08
            rgb += c["molten"] * (belt * glow * 0.7)[:, None]
        # flames licking up the feet of the posts, each bar of the truss its own height
        i = m["feet"]
        lick = 0.05 + (0.16 + 0.34 * m["lane"][i]) * np.float32(0.35 * ear.rumble + 0.65 * ear.thump)
        rgb[i] += c["glaze"] * ((up[i] < lick + 0.09) * (0.6 * heat * (1 - first)))[:, None]
        if second:  # gold finds its way along the breaks, from the near top corner
            m["seam"] += beats * 0.55
            i, deep, away = m["crack"], m["deep"], m["from"]
            rgb[i[(deep < 0.04) & (away < m["seam"])]] = c["gold"] * (0.75 + 0.35 * ear.crack) * heat
            rgb[i[np.abs(away - m["seam"]) < 0.2]] = c["milk"]
    rgb[m["holes"]] = 0
    rgb *= s.light

    # --- the brush tip and the birds, over everything ----------------------------------
    now = s.hero_light * alive
    rgb[tip] = c["milk"] * now * (1 - 0.35 * heat)
    for j, loop in enumerate(LOOPS):
        k = int(m["fly"][j]) % 4
        pix, xyz = m["lights"][4 * j + k]
        off = xyz - _along(f.cube, loop, m["fly"][j]).astype(np.float32)
        d = np.sqrt(np.einsum("ij,ij->i", off, off))
        away = abs((m["fly"][j] - PERCH[j] + 2) % 4 - 2)
        open_ = 0.22 + (0.26 * m["flap"] if away > 0.01 or heat > 0.5 else 0.09 * h.level)
        wing = (d < open_) & (d > 0.09)
        rgb[pix[wing]] = c["milk"] * now
        tips = wing & (d > open_ - 0.08)
        rgb[pix[tips]] = (c["milk"] * (0.2 + 0.8 * heat) + c["wash"] * (0.8 - 0.8 * heat)) * now
