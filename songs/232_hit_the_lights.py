"""The hour before doors: somebody at the desk is testing a theatre rig, calling every lamp by type.

1. FILAMENTS. The frame is hung with sixty tungsten lamps, five to an edge with dark gaps between. Every
   note of the lead throws the next breaker: a lamp and its opposite strike white, then cool through
   amber to a dull red. Nothing in the tungsten world switches off, it only cools.
2. GHOST LIGHT. An empty theatre leaves one bulb burning. That's the breakdown: one small warm bulb
   carried slowly round a dark frame, with a cold blue follow spot looking for it.
3. THE CALL. When the weight lands, four breakers go clunk, clunk, clunk, clunk, a bank of lamps each half beat.
   The first drop throws whole borders at random, the second climbs from the floor, smaller calls go by corner.
   Then each eight bars calls one type: moving heads (hard beams from the top corners that snap to a new
   aim and burn where they cross), strips (three gel circuits stepping along the borders), spots (two
   iris circles that hunt apart and meet), wash (one gelled side, cut by barn doors).
4. ALL ON. After the second drop the types are called in changing pairs, with the audience blinders in the corners.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside

API = 1
SONG = {"title": "Hit The Lights", "artist": "Bensley", "bpm": 172, "seconds": 226}
SWATCHES = {"lamp": "#ffd8a0", "congo": "#2a08e8", "rose": "#ff1470", "steel": "#38c8ff", "straw": "#ff9a18"}
KNOBS = {"filament": Knob(1.0, 0.0, 1.4), "beam": Knob(1.0, 0.3, 1.6)}
PADS = {"breakers": Pad("fire", "lamp"), "blinders": Pad("hold", "straw")}
LAMPS = 5  # to an edge


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = (p[np.arange(cube.n), axis] + 1) / 2
    cell = np.clip((along * LAMPS).astype(int), 0, LAMPS - 1)
    lens = np.abs(along * LAMPS - cell - 0.5) < 0.33  # the dark gap between two lamps
    lamp = at.edge * LAMPS + cell
    middle = np.array([p[lamp == i].mean(axis=0) for i in range(12 * LAMPS)])
    # The lamp straight across the cube from each one
    across = np.linalg.norm(middle[:, None] + middle[None], axis=2).argmin(axis=1)
    level = np.abs(middle[:, 1])
    top = np.flatnonzero((middle[:, 1] > 0.8) & (level > 0.8))
    patch = top[np.argsort(np.arctan2(middle[top, 2], middle[top, 0]))]
    heads = np.asarray(cube.corner_xyz)
    heads = heads[heads[:, 1] > 0]
    heads = heads[np.argsort(np.arctan2(heads[:, 2], heads[:, 0]))]
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
        "lamp": lamp, "lens": lens.astype(np.float32), "cell": cell, "middle": middle, "across": across, "patch": patch,
        "bank": banks(cube, middle),
        "rail": np.abs(at.y) > 0.8, "heads": heads,
        "far": np.stack([np.square(cube.xyz - a).sum(axis=1) for a in heads]).astype(np.float32),
        "heat": np.zeros(12 * LAMPS), "breaker": 0, "aim": np.tile([0.0, -1.0, 0.0], (4, 1)),
        "clunk": 9.0, "banks": 4, "calls": 0, "beats": 0, "rest": 0.0, "quick": 0.0, "usual": 0.0, "aims": np.arange(4), "house": 0.0, "walk": 0.0, "doors": 0.0,
        "blind": 0.0, "flare": 0.0, "patching": 0, "order": 0, "step": 0, "side": 0,
    }


def banks(cube, middle):
    """Which of the four breakers each lamp hangs on: whole edges at random, then by height, then by corner."""
    mixed = np.argsort(cube.rng.random(12))[np.arange(12 * LAMPS) // LAMPS] % 4
    y = middle[:, 1]
    climb = np.where(y < -0.8, 0, np.where(y > 0.8, 3, np.where(y < 0.1, 1, 2)))
    turn = np.floor((np.arctan2(middle[:, 2], middle[:, 0]) / (np.pi / 2) + 0.5)).astype(int) % 4
    return np.stack((mixed, climb, turn))


def tungsten(h):
    """The colour of a filament at this heat, 0-1: dull red, amber, then nearly white."""
    return np.stack((np.minimum(1, 1.25 * h), 0.80 * h**1.8, 0.50 * h**3.6), -1)


def ring(v):
    """A place on the frame's middle square, walking its outline. v counts sides."""
    c = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
    i, t = int(v) % 4, v % 1.0
    return c[i] + (c[(i + 1) % 4] - c[i]) * t


def moving_heads(f, m, rgb, k):
    gels = (f.colour["steel"], f.colour["rose"], f.colour["steel"], f.colour["rose"])
    total = np.zeros(len(rgb), np.float32)
    for i, (a, d) in enumerate(zip(m["heads"], m["aim"])):
        d = d / (np.linalg.norm(d) + 1e-6)
        q = m["xyz"] - a.astype(np.float32)
        t = q @ d.astype(np.float32)
        r = np.sqrt(np.maximum(m["far"][i] - t * t, 0))
        lit = inside(r - 0.10 - 0.22 * np.maximum(t, 0), 0.03) * (t > -0.05)
        rgb += (lit * k)[:, None] * gels[i] * 0.8
        total += lit
    rgb += (np.clip(total - 1, 0, 1) * k)[:, None] * f.colour["lamp"]  # where two beams cross


def strips(f, m, rgb, k):
    # The gels run against each other, and each time strips are called they are patched another way
    way = np.where(m["at"].y > 0, 1, -1)
    if m["patching"] == 0:
        on = (m["cell"] - way * m["step"]) % LAMPS < 2
    elif m["patching"] == 1:  # closing in to the middle of each border and opening again
        on = np.abs(m["cell"] - LAMPS // 2) == (2, 1, 0, 1)[m["step"] % 4]
    else:  # whole borders in turn
        on = (m["at"].edge + m["step"] // 2) % 3 == 0
    up, rail = m["at"].y > 0, m["rail"]
    for part, gel in ((rail & up, "straw"), (rail & ~up, "congo"), (~rail, "rose")):
        rgb += (on & part)[:, None] * (m["lens"] * k)[:, None] * f.colour[gel]


def spots(f, m, rgb, k):
    u = m["walk"]
    meet = 0.5 - 0.5 * np.cos(np.pi * u / 4)  # together every eight beats
    total = np.zeros(len(rgb), np.float32)
    for sign, gel in ((1, "rose"), (-1, "steel")):
        x, z = ring(0.5 + u / 8 + (1 + sign * (1 - meet)) % 4)
        y = sign * 0.95 * (1 - meet)
        lit = inside(ball(m["xyz"] - np.array([x * 1.25, y * 1.25, z * 1.25], np.float32), 0.62 + 0.14 * m["flare"]), 0.03)
        rgb += (lit * k)[:, None] * f.colour[gel]
        total += lit
    rgb += (np.clip(total - 1, 0, 1) * k)[:, None] * f.colour["lamp"]


def wash(f, m, rgb, k):
    at, side = m["at"], m["side"]
    depth = (at.x, at.z, -at.x, -at.z)[side]
    wide = (at.z, at.x, at.z, at.x)[side]
    gap = 0.25 + 0.9 * m["doors"]
    lit = inside(0.8 - depth, 0.03) * inside(np.abs(np.where(at.y > 0, wide, at.y * 1.0)) - gap, 0.02)
    rgb += (lit * k)[:, None] * f.colour["congo" if side % 2 else "rose"]
    rgb += (inside(np.abs(np.abs(wide) - gap) - 0.05, 0.02) * (depth > 0.8) * k)[:, None] * f.colour["lamp"]


CALLS = (moving_heads, strips, spots, wash)


def render(f, rgb):
    m, h = f.state, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, at, c = s.ear, m["at"], f.colour
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["heat"][:] = 0
        m.update(clunk=9.0, banks=4, calls=0, beats=0, rest=0.0, house=0.0, blind=0.0, quick=0.0, usual=0.0)

    # --- is the weight in? ----------------------------------------------------
    # A step up in plain loudness counts too: this song's first chorus is quieter than what follows it
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else f.audio.level * 0.3
    m["quick"] += (loud - m["quick"]) * (1 - np.exp(-beats / 0.7))
    m["usual"] += (loud - m["usual"]) * (1 - np.exp(-beats / 12))
    leap = m["beats"] > 16 and m["quick"] > 1.3 * m["usual"] + 0.01
    heavy = ear.drive > 0.7
    m["house"] += (heavy - m["house"]) * (1 - np.exp(-beats / (0.3 if heavy else 3.0)))
    landed = s.drop or leap and ear.beat or m["rest"] > 10 and (ear.drop or heavy and ear.beat)
    m["rest"] = 0.0 if heavy or landed else m["rest"] + beats
    if (landed and m["clunk"] > 16) or f.pad["breakers"].pressed:
        m.update(clunk=0.0, banks=0, beats=0, calls=m["calls"] + 1)
        m["order"] = (max(s.drops, 1) - 1) % 2 if s.drop else 2  # each big drop is thrown another way
    m["clunk"] += beats
    m["beats"] += ear.beat
    m["walk"] += beats
    scene = m["beats"] // 32
    # The intro belongs to the bare lamps. Mixed in halfway, the desk starts calling after sixteen bars.
    house = m["house"] if m["calls"] or m["beats"] >= 64 else 0.0
    if s.since < 48 and alive > 0.5:  # a chorus keeps the rig up even when its bass is thin
        house = max(house, 0.7)

    # --- the filaments --------------------------------------------------------
    heat = m["heat"]
    heat *= np.exp(-beats / (2.2 if m["clunk"] < 1.6 else 0.8))  # the breakers hold, then the rig takes over
    while m["banks"] < 4 and m["clunk"] >= 0.5 * m["banks"]:
        bank = m["bank"][m["order"]]
        heat[bank == m["banks"]] = 1.0
        if m["banks"] == 0:  # the first one takes its neighbour with it, and the corner lamps
            heat[bank == 1] = 1.0
            m["blind"] = 1.0
        m["banks"] += 1
    if h.note and alive > 0.2:
        i = m["patch"][(m["breaker"] * 3) % len(m["patch"])]
        m["breaker"] += 1
        heat[[i, m["across"][i]]] = 1.0
    if ear.kick and house < 0.5 and m["clunk"] > 6:
        post = np.flatnonzero(np.abs(m["middle"][:, 1]) < 0.75)
        post = post[np.argsort(m["middle"][post, 1] + 10 * np.arctan2(m["middle"][post, 2], m["middle"][post, 0]).round(1))]
        heat[post[(ear.beats // 4 * 3) % len(post)]] = 0.8

    # --- the call -------------------------------------------------------------
    if ear.beat:
        m["step"] += 1
        m["aims"][m["step"] % 2::2] += 1  # the heads move in turn, two a beat
        m["side"] = m["step"] // 8 % 4
    m["flare"] = max(ear.crack, 0.0)
    m["doors"] += ((m["step"] % 4) / 3 - m["doors"]) * (1 - np.exp(-beats / 0.12))
    for i in range(4):
        a, w = m["heads"][i], m["aims"][i]
        goal = m["heads"][(i + 1 + w % 3) % 4] * np.array([1, (-1, 0.1, -1, -0.4)[(w + i // 2) % 4], 1])
        d = goal - a
        m["aim"][i] += (d / np.linalg.norm(d) - m["aim"][i]) * (1 - np.exp(-beats / 0.18))
    up = house * alive * f.knob["beam"] * np.clip((m["clunk"] - 1.6) / 0.4, 0, 1) * (0.8 + 0.2 * ear.thump)
    if up > 0.01:
        first = (scene + 2 * (m["calls"] // 3)) % 4
        m["patching"] = int(scene // 4 + m["calls"]) % 3
        CALLS[first](f, m, rgb, up)
        if m["calls"] >= 3:  # later on they're called in pairs
            CALLS[(first + 1 + m["calls"] % 3) % 4](f, m, rgb, 0.75 * up)

    # --- the ghost light, when the house is empty -----------------------------
    ghost = (1 - house) * np.clip((m["clunk"] - 2) / 2, 0, 1)
    if ghost > 0.01:
        x, z = ring(m["walk"] / 16)
        bulb = np.array([x, 0.99 * np.sign(np.sin(m["walk"] * np.pi / 64) + 1e-6), z]) * 1.28
        gap = np.linalg.norm(m["xyz"] - bulb.astype(np.float32), axis=1)
        x, z = ring(m["walk"] / 16 + 0.9 + 0.7 * np.sin(m["walk"] / 9))
        spot = np.array([x, bulb[1] / 1.28, z], np.float32) * 1.28
        rgb += (inside(ball(m["xyz"] - spot, 0.62), 0.03) * 0.8 * ghost)[:, None] * c["congo"]
        rgb += (inside(gap - 0.28, 0.03) * ghost * (0.75 + 0.25 * h.level))[:, None] * c["lamp"]

    # --- the blinders ---------------------------------------------------------
    m["blind"] *= np.exp(-beats / 0.8)
    if m["calls"] >= 3 and m["house"] > 0.5 and ear.beat and m["beats"] % 8 == 0 or f.pad["blinders"].held:
        m["blind"] = 1.0
    if m["blind"] > 0.02:
        rgb += (at.arm < 0.22)[:, None] * tungsten(np.array(m["blind"]))
    rgb *= s.light

    # The filaments are the hero: whatever else is on dims for them
    hot = heat[m["lamp"]] * m["lens"] * f.knob["filament"]
    rgb *= (1 - 0.35 * h.shine) * (1 - np.minimum(1, 1.5 * hot))[:, None]
    rgb += tungsten(np.clip(hot, 0, 1)) * s.hero_light
