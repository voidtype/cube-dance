"""An axion is a particle nobody has seen, so the show never draws it. It only draws what it does.

The field is a violet lattice of short dashes along a few edges. Something flies through it: a hole
opens in the dashes, they crowd up on either side, and close again behind it. That's the intro, and
the calm parts, where it circles slowly and the lattice breathes round nothing.
Each growl also burns a track: the edge it was on and the one diagonally opposite go solid, and
stretch from the middle as the bass opens. Once the two have collided the tracks are green.
Each growl of the bass is a ripple: one bold hard band let go from where the particle was at that
moment, magenta when the bass is closed and icy when it opens, with the last ones fading ahead of it.
When the weight first lands, one icy corner bursts. From then on it outruns its own ripples: it
bolts across, or drops straight down, and drags a hard wake that lights the lattice inside it
magenta. The growl pries the wake open.
When the weight goes, a detector looks for it: a sheet turns slowly through the cube. Ahead of it
there's only the faint lattice, behind it only the ripples.
The chorus is black, then two opposite corners go solid green and their shells run into each other.
Now there are two particles on collision course, and where their wakes overlap, dark matter turns
into light at last. Eight bars on they have caught each other and circle as a pair with the solid corners they pass, and each growl
swells them until they touch, in green. Snares throw off a pair of photons that run apart along
one edge, pale before the chorus and green ever after.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "01 - Axion (KOAN Sound remix)", "artist": "", "bpm": 140, "seconds": 201}
SWATCHES = {"field": "#5a12ff", "crest": "#ff1fb4", "ice": "#b9c8ff", "photon": "#a8ff2e"}
KNOBS = {"field": Knob(1.0, 0, 1.6), "ripples": Knob(1.0, 0.2, 1.6), "wake": Knob(1.0, 0, 1.5)}
PADS = {"ripple": Pad("fire", "crest"), "photons": Pad("fire", "photon"), "collide": Pad("hold", "photon")}

FIELDS = [(0,), (0, 6), (3, 9), (1, 4, 11), (2, 7), (5, 8, 10)]  # which edges carry the lattice


def setup(cube):
    ways = [(a, a ^ d) for a in range(8) for d in (1, 2, 4)]
    at = Place(cube)
    tracks = []  # for each edge: how far every light on it, or on the one opposite, is from the middle
    centre = np.array([(cube.xyz[at.edge == e].min(axis=0) + cube.xyz[at.edge == e].max(axis=0)) / 2
                       if (at.edge == e).any() else np.full(3, 9.0) for e in range(12)])
    for e in range(12):
        far = int(np.argmin(np.linalg.norm(centre + centre[e], axis=1)))
        axis = int(np.argmin(np.abs(centre[e])))
        tracks.append(np.where((at.edge == e) | (at.edge == far), np.abs(cube.xyz[:, axis]), 9.0).astype(np.float32))
    return {
        "tracks": tracks, "centre": centre, "track": 0, "burn": 0.0, "held": 99.0, "press": 0.0, "pole": 0,
        "hero": Hero("bass", 60, 420), "score": Score(), "at": at,
        "sum": cube.xyz.sum(axis=1).astype(np.float32), "ways": ways,
        "routes": [cube.route(*w) for w in ways], "corner": np.asarray(cube.corner_xyz, float),
        "path": 0, "go": 0.0, "flights": [], "ripples": [], "pairs": [],
        "full": 0.0, "wait": 9.0, "clock": 0.0, "bang": 99.0, "bang_gap": None,
        "chorus": 0.0, "met": 0.0, "bound": 0.0, "lull": 0.0, "ran": 0.0, "open": 0.4,
        "loud": 0.0, "usual": 0.0, "most": 1e-3, "arrived": False, "big": 0.0, "long": 0.0, "solo": False,
    }


def gap(xyz, p):
    v = xyz - np.asarray(p, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def band(d, half):
    """A hard-sided band this far either side of a surface."""
    return inside(np.abs(d) - half, 0.012)


def launch(m, rng, fall):
    """A straight shot from the middle of one side's edge, across, and out near the far corner,
    or straight down (or up) beside one post."""
    if fall:
        way = np.array([0, -2.6 if rng.random() < 0.6 else 2.6, 0])
        x, z = m["corner"][rng.integers(0, 8)][[0, 2]] * 0.72
        m["flights"].append({"from": np.array([x, -way[1] / 2, z]), "way": way, "q": -0.05})
        return
    a = rng.integers(0, 8)
    c, d = m["corner"][a], m["corner"][a ^ (4, 2, 1)[rng.integers(0, 3)]]
    start = c + (d - c) * rng.uniform(0.25, 0.75)
    end = -start * 0.8 + rng.uniform(-0.45, 0.45, 3)
    m["flights"].append({"from": start, "way": end - start, "q": -0.05})


def cone_skin(xyz, fl, spread, q):
    """Metres to the wake behind a flight whose tip has got to q."""
    way = fl["way"] / np.linalg.norm(fl["way"])
    v = xyz - (fl["from"] + fl["way"] * q).astype(np.float32)
    back = -(v @ way.astype(np.float32))
    side = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - back * back, 0))
    return np.where(back > 0, (side - spread * back) / float(np.hypot(1, spread)), 9.0).astype(np.float32)


def render(f, rgb):
    m, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, xyz, rng = s.ear, cube.xyz, cube.rng
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        for name in ("flights", "ripples", "pairs"):
            m[name].clear()
        m.update(full=0.0, bang=99.0, chorus=0.0, met=0.0, bound=0.0, lull=0.0, ran=0.0, wait=9.0, arrived=False, big=0.0, long=0.0, usual=0.0, loud=0.0, most=1e-3, burn=0.0, held=99.0, press=0.0)
    alive = min(1.0, 4 * f.energy)
    m["clock"] += beats * (-1 if f.reverse else 1)
    heavy = ear.drive > 0.75 and f.energy > 0.2 and s.opened >= 4
    m["full"] += (heavy - m["full"]) * (1 - np.exp(-beats / (0.7 if heavy else 3)))
    full, level = float(m["full"]), float(h.level)
    # How much weight there is next to what came before. The first real jump is an arrival.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.1 * f.energy
    m["loud"] += (now - m["loud"]) * (1 - np.exp(-beats / 1.5))
    m["usual"] += (now - m["usual"]) * (1 - np.exp(-beats / (24 if m["long"] > 24 else 4)))
    m["most"] = max(m["loud"], m["most"] * np.exp(-beats / 600), 1e-3)
    m["long"] += beats
    jump = m["long"] > 32 and m["loud"] > 1.5 * m["usual"] and heavy and not m["arrived"]
    if jump or m["long"] > 160:
        m["arrived"] = True
    goal = np.clip((m["loud"] / m["most"] - 0.62) / 0.2, 0, 1) if m["arrived"] else 0.0
    m["big"] += (goal - m["big"]) * (1 - np.exp(-beats / 1.5))
    big = float(m["big"])
    song = f.track.phrase if f.track and f.track.phrase else None
    two = bool(song and song.kind == "chorus" or not song and s.drops and s.since < 64) and heavy or f.pad["collide"].active
    m["chorus"] += (two - m["chorus"]) * (1 - np.exp(-beats / 0.5))
    both = float(m["chorus"])
    # Eight bars into a chorus the two of them are caught in each other's orbit
    m["met"] = max(0.0, m["met"] + (beats if two else -2 * beats))
    m["bound"] += ((m["met"] > 32 and both > 0.3) - m["bound"]) * (1 - np.exp(-beats / 0.3))
    bound = float(m["bound"])
    m["ran"] += beats * (big > 0.4 and not two)
    # The weight has gone again: the search
    lost = m["arrived"] and big < 0.4 and not two and f.energy > 0.1
    m["lull"] += (lost - m["lull"]) * (1 - np.exp(-beats / 1.0))
    lull = float(m["lull"])
    # Black for the last beat before a chorus, unless the deck is looping there
    hush = 1.0 if getattr(s, "_looped", False) else float(np.clip((s.togo - 1.1) / 0.15, 0, 1))

    # --- the thing itself, which is only ever a position ------------------------
    m["go"] += beats / 8
    if m["go"] >= 1:
        m["go"] %= 1.0
        m["path"] += 1
    # Calm: slides along an edge that carries the lattice, bulging in and out of it
    edges = FIELDS[(m["path"] // 4 + s.scene) % len(FIELDS)]
    e = edges[m["path"] % len(edges)]
    on = g.edge == e
    if not on.any():
        on = g.edge == 0
    lo, hi = xyz[on].min(axis=0), xyz[on].max(axis=0)
    axis = int(np.argmax(hi - lo))
    p = (lo + hi) / 2
    go = m["go"] if m["path"] % 2 else 1 - m["go"]
    p[axis] = -1.45 + 2.9 * go
    if s.drop or jump:
        m["bang"], m["solo"] = 0.0, not s.drop
        m["pole"] = int(np.argmin(np.linalg.norm(m["corner"] - p, axis=1)))
        near = m["corner"][m["pole"]]
        m["bang_gap"] = gap(xyz, near), gap(xyz, -near)  # a chorus has one from each side
        m["flights"].clear()
        m["ripples"].clear()
        m["wait"] = 0.0
    m["bang"] += beats

    # --- wakes ------------------------------------------------------------------
    m["wait"] += beats
    fall = big > 0.4 and not two and m["ran"] // 32 % 2 == 1  # every other eight bars they rain down
    if full > 0.5 and bound < 0.5 and lull < 0.5 and (ear.beat and m["wait"] > (1.4 if fall else 3.4 if big > 0.4 else 7.4) or m["wait"] > 9):
        m["wait"] = 0.0
        launch(m, rng, fall)
    for fl in m["flights"]:
        fl["q"] += beats / 2.6
    m["flights"] = [fl for fl in m["flights"] if fl["q"] < 1.75]
    if m["flights"]:
        fl = m["flights"][-1]
        if fl["q"] < 1.1:
            p = fl["from"] + fl["way"] * fl["q"]

    # --- the lattice, shoved aside by it ------------------------------------------
    off = xyz - np.asarray(p, np.float32)
    r = np.sqrt(np.einsum("ij,ij->i", off, off))
    hole = float(0.24 + 0.16 * level + 0.10 * ear.thump)
    push = np.exp(-np.square(r / (hole * 2.2))) * hole * 1.1 / (r + 0.08)
    moved = m["sum"] - off.sum(axis=1) * push + 0.05 * m["clock"]
    dash = (moved / 0.29 % 1.0 < 0.34).astype(np.float32)
    lit = np.isin(g.edge, edges)
    near = np.exp(-np.square(r / 0.75))
    if lull > 0.02:  # the detector's sheet, on a slow turn and a tilt
        a, tip = 2 * np.pi * m["clock"] / 32, 0.55 * np.sin(2 * np.pi * m["clock"] / 52)
        n = np.array([np.cos(a) * np.cos(tip), np.sin(tip), np.sin(a) * np.cos(tip)], np.float32)
        sheet = xyz @ n + 0.35 * float(np.sin(2 * np.pi * m["clock"] / 20))
        ahead = inside(-sheet)
        lit = np.maximum(lit, lull * ahead)
    world = dash * (lit * (0.30 + 0.7 * near) * (1 - 0.55 * full) + (1 - lit) * near * 0.5) * (r > hole * 0.8)
    if lull > 0.02:
        world *= (1 - lull * (1 - ahead)) * (1 - 0.35 * lull)
    rgb += (world * alive * k["field"])[:, None] * c["field"]
    # The crowded edge of the hole glows
    lip = skin(r - hole, 0.07) * (0.35 + 0.65 * ear.thump) * (0.4 + 0.6 * lit)
    rgb += (lip * alive * 0.8)[:, None] * c["crest"]

    # --- snares: a pair of photons runs apart ---------------------------------------
    if (ear.snap and full > 0.4 and len(m["pairs"]) < 3) or f.pad["photons"].pressed:
        close = [np.linalg.norm((m["corner"][a] + m["corner"][b]) / 2 - p) for a, b in m["ways"]]
        m["pairs"].append([int(np.argsort(close)[rng.integers(0, 6)]), 0.0])
    spark = c["ice"] + (c["photon"] - c["ice"]) * np.float32(max(both, s.drops > 0))  # green once they have collided
    clear = np.ones(cube.n, np.float32)  # the solid edges below leave a gap round each photon
    for pair in m["pairs"]:
        pair[1] += beats / 1.5
        idx, along = m["routes"][pair[0]]
        light = inside(np.abs(np.abs(along - 0.5) - 0.5 * pair[1]) - 0.05, 0.008)
        clear[idx] *= 1 - inside(np.abs(np.abs(along - 0.5) - 0.5 * pair[1]) - 0.10, 0.008)
        rgb[idx] += (light * (0.6 + 0.4 * both))[:, None] * spark
    m["pairs"] = [q for q in m["pairs"] if q[1] < 1.05]
    rgb *= s.light

    # --- the growl: ripples let go where it was ----------------------------------------
    if h.note and f.energy > 0.05 or f.pad["ripple"].pressed:
        m["ripples"].append({"gap": gap(xyz, p), "r": 0.1, "hue": float(np.clip(0.5 + 5 * (h.pitch - m["open"]), 0, 1))})
        m["ripples"] = m["ripples"][-3:]
    m["open"] += (h.pitch - m["open"]) * (1 - np.exp(-beats / 24)) * h.on
    crest = np.zeros(cube.n, np.float32)
    ice = np.zeros(cube.n, np.float32)
    for i, w in enumerate(reversed(m["ripples"])):
        w["r"] = float(w["r"] + beats * (0.75 + 0.35 * full))
        fade = float(np.clip(1.3 - w["r"] / 2.6, 0, 1))
        if i == 0:  # the note still sounding is wide, and swells with the growl
            shell = band(w["gap"] - w["r"], 0.05 + (0.09 + 0.06 * lull) * level) * fade * (0.6 + 0.4 * level)
        else:
            shell = band(w["gap"] - w["r"], 0.03) * fade * 0.4
        crest = np.maximum(crest, shell * (1 - w["hue"]))
        ice = np.maximum(ice, shell * w["hue"])
    m["ripples"] = [w for w in m["ripples"] if w["r"] < 3.9]
    power = float(k["ripples"] * s.hero_light * alive * (1 - 0.35 * full * (1 - lull)) * (1 - 0.7 * bound))
    crest, ice = crest * power, ice * power
    if lull > 0.02:  # only what the sheet has already passed can be heard, and the growl thickens it
        behind = 1 - lull * ahead
        line = band(sheet, 0.045 + 0.10 * level) * lull * alive * s.hero_light
        crest *= behind
        ice = np.maximum(ice * behind, line * (0.3 + 0.6 * level))

    # --- the track: two opposite edges burnt solid, longer the wider the growl is open ----
    m["held"] += beats
    pressed = f.pad["ripple"].pressed
    m["press"] = 1.0 if pressed else max(0.0, m["press"] - beats / 3)
    if pressed or h.note and m["held"] > 3.5:
        m["track"], m["held"] = int(np.argmin(np.linalg.norm(m["centre"] - p, axis=1))), 0.0
    m["burn"] = max(level, m["burn"] - beats / 6)
    calm = (1 - both) * (1 - 0.6 * lull) * alive * s.hero_light
    burnt = inside(m["tracks"][m["track"]] - (0.35 + 1.0 * max(m["burn"], m["press"])), 0.012)
    burnt = burnt * clear * max(calm * (0.45 + 0.35 * m["burn"]), m["press"])
    crest *= 1 - burnt
    ice *= 1 - burnt
    rgb *= (1 - burnt)[:, None]
    rgb += burnt[:, None] * (c["photon"] if s.drops else c["crest"])

    # --- the wake, and what happens where two of them meet ------------------------------
    spread = 0.26 + 0.44 * level
    for fl in m["flights"]:
        fade = float(full * (0.4 + 0.6 * max(big, both)) * k["wake"] * s.hero_light * min(1, (1.75 - fl["q"]) / 0.4))
        d1 = cone_skin(xyz, fl, spread, fl["q"])
        fade *= 1 - bound
        half = 0.06 + 0.10 * big
        rim = 0.55 + 0.45 * level
        wake = np.maximum(band(d1 + half, half) * rim, inside(d1) * (0.22 + 0.55 * dash) * big)
        crest = np.maximum(crest, wake * fade)
        if both > 0.03:
            other = {"from": -fl["from"], "way": -fl["way"] * np.array([1, -1, 1])}
            other["from"] = fl["from"] * np.array([-1, 1, -1])
            d2 = cone_skin(xyz, other, spread, fl["q"])
            ice = np.maximum(ice, band(d2 + half, half) * fade * both * rim)
            deep = np.maximum(d1, d2)
            meet = band(deep + 0.22, 0.22) * fade * both
            crest *= 1 - meet
            ice *= 1 - meet
            rgb *= (1 - meet)[:, None]
            rgb += (meet * (0.45 + 0.55 * max(ear.thump, level)))[:, None] * c["photon"]
    # --- caught: two great bubbles circle each other, and light is made where they overlap ----
    if bound > 0.02:
        a = 2 * np.pi * m["clock"] / 16
        u = np.array([np.cos(a), 0.7 * np.sin(a * 0.75), np.sin(a)])
        u *= 0.8 / np.linalg.norm(u)
        size = 1.86 + 0.40 * level
        one, other = gap(xyz, u) - size, gap(xyz, -u) - size
        meet = inside(np.maximum(one, other), 0.012) * band(xyz @ (u / 0.8).astype(np.float32), 0.10 + 0.45 * level) * bound * s.hero_light
        shown = bound * s.hero_light * k["wake"]
        crest = np.maximum(crest, band(one + 0.07, 0.07) * shown) * (1 - meet)
        ice = np.maximum(ice, band(other + 0.07, 0.07) * shown) * (1 - meet)
        rgb *= (1 - meet)[:, None]
        rgb += (meet * (0.5 + 0.5 * level))[:, None] * c["photon"]
    # The two corners they hit in stay solid through the chorus, then go round with the pair
    if both > 0.03 and m["bang"] > 3.5:
        a = m["pole"]
        if bound > 0.5:
            a = int(np.argmax(m["corner"] @ u))
        poles = inside(np.minimum(g.gaps[:, a], g.gaps[:, a ^ 7]) * 2.6 - (0.62 + 0.55 * level), 0.012)
        poles *= clear * both * s.hero_light * min(1.0, m["bang"] - 3.5) * (0.6 + 0.4 * level)
        crest *= 1 - poles
        ice *= 1 - poles
        rgb *= (1 - poles)[:, None]
        rgb += poles[:, None] * c["photon"]
    rgb += crest[:, None] * c["crest"] + ice[:, None] * c["ice"]
    rgb *= hush

    # --- the drop: they hit. Two opposite corners go solid, all else black, then each lets go of
    # a shell, and where those run through each other it's green again. The first arrival is one corner. ----
    if m["bang"] < 4.5:
        t = m["bang"]
        one, other = m["bang_gap"]
        rgb *= float(np.clip((t - 1) / 2.5, 0.04, 1))
        if t < 1:
            far = one if m["solo"] else np.minimum(one, other)
            rgb += inside(far - 1.5 - 0.25 * t, 0.012)[:, None] * c["ice" if m["solo"] else "photon"]
        else:
            front, out = 1.75 + 0.8 * (t - 1), min(1.0, 4.5 - t)
            a = band(one - front + 0.3, 0.3) * out
            b = band(other - front + 0.3, 0.3) * out * (not m["solo"])
            both_lit = a * b
            rgb += (a - both_lit)[:, None] * c["crest"] + (b - both_lit)[:, None] * c["ice"]
            rgb += both_lit[:, None] * c["photon"]
    np.clip(rgb, 0, 1, out=rgb)
