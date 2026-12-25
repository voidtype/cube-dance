"""A smoky cellar after hours, with one teal lamp hung from the ceiling and a singer it can't stay on.

The singer is a small rose figure on one post. The lamp is a solid beam, seen only where the frame
cuts it, with smoke curling inside. In the intro it's off and there's just a plucked bass string and
the horn. Then it finds her, loses interest and wanders to the wrong corners.
The horn is the hero: a trombone made of a brass post and two rails. Every note throws its slide out
to the pitch with a white glint on the end, and passes the solo to another side of the room.
Hats rattle a tilted ride cymbal. In a breakdown the lamp barely moves and smoke rings climb.
Each drop opens with a stab from the brass section, whole walls of it at once, as the beam flares.
Drop one: someone knocks the lamp and it swings right across the room, pushing a band of brass ahead.
Drop two: a second, wine-red lamp swings against it, and brass burns only where the two beams cross.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score, donut, inside, skin, turned

API = 1
SONG = {"title": "Jazz Tone", "artist": "Zero T", "bpm": 174, "seconds": 243}
SWATCHES = {"teal": "#00b8a0", "brass": "#ff9a1c", "glint": "#ffe9b0", "wine": "#b00838",
            "rose": "#ff3a60", "smoke": "#1c3a78"}
TAU = 2 * np.pi
HOOK = np.array([0.0, 1.75, 0.0], np.float32)


def setup(cube):
    x, y, z = cube.xyz.T
    horns = []
    for out, along in ((z, x), (x, -z), (-z, -x), (-x, z)):  # the four walls, going round
        face = out > 1.08
        horns.append({"rails": face & (np.abs(y) > 1.08), "stay": face & (along < -1.1),
                      "u": ((along + 1.3) / 2.6).astype(np.float32)})
    strings = [np.hypot(x - a, z - b) < 0.24 for a, b in ((1.3, 1.3), (1.3, -1.3), (-1.3, -1.3), (-1.3, 1.3))]
    return {"hero": Hero("lead", 280, 900), "score": Score(), "at": Place(cube), "horns": horns,
            "strings": strings, "rng": np.random.default_rng(7), "notes": [], "wall": 0,
            "aim": np.array([1.3, -1.3, 1.3]), "goal": np.array([1.3, -1.3, 1.3]), "bored": 0.0,
            "clock": 0.0, "pluck": 0.0, "string": 1, "ride": 0.0, "tip": 0.0, "lamp": 0.0, "knock": 0.0}


def beam(xyz, aim, spread):
    """Metres from every light to the side of a lamp's beam, negative inside."""
    way = aim - HOOK
    way = (way / np.linalg.norm(way)).astype(np.float32)
    v = xyz - HOOK
    along = v @ way
    off = np.sqrt(np.maximum(np.square(v).sum(axis=1) - along * along, 0))
    return np.where(along > 0, off - spread * along, 9.0)


def render(f, rgb):
    st, g, c, xyz = f.state, f.state["at"], f.colour, f.cube.xyz
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st["lamp"] = st["knock"] = 0.0
    st["clock"] += beats
    t, alive = st["clock"], min(1.0, 4 * f.energy)
    y = xyz[:, 1]
    if s.drop:
        st["knock"], st["clock"] = 1.0, 0.0
        t = 0.0
    storm, second = s.storm, s.drops >= 2
    stab = float(np.exp(-max(0.0, s.since - 0.5) / 1.4)) if s.since < 8 else 0.0  # the first beats of a drop
    scene = s.scene % 4
    wide = scene % 2 == 0  # swinging across the room, or round it
    floats = 1 - s.drive

    def add(where, name, much):
        lit = np.flatnonzero(where)  # most lights are off, so only touch the rest
        rgb[lit] += (where[lit] * np.float32(much))[:, None] * c[name]

    # The lamp: off until the band has played eight bars, unless we came in later
    ease = 1 - np.exp(-beats / 4)
    st["lamp"] += ((1.0 if s.opened > 24 or s.drops or s.calm > 16 else 0.0) - st["lamp"]) * ease
    st["bored"] -= beats
    if st["bored"] <= 0:
        st["bored"] = 16.0 if floats > 0.5 else 8.0
        near = st["rng"].random() < 0.35  # now and then it remembers the singer
        spot = (1.3, 1.3) if near else ((1.3, -1.3), (-1.3, -1.3), (-1.3, 1.3), (0, -1.3), (-1.3, 0))[st["rng"].integers(5)]
        st["goal"] = np.array([spot[0], -1.3, spot[1]])
    st["aim"] += (st["goal"] - st["aim"]) * (1 - np.exp(-beats / (6 if floats > 0.5 else 2.2)))
    wander = st["aim"] + 0.18 * np.array([np.sin(t * 0.4), 0, np.sin(t * 0.55)])
    st["knock"] *= np.exp(-beats / 24)
    reach = 1.9 + 0.9 * st["knock"]
    phase = TAU * t / 8  # there and back in two bars
    side = 1 if s.scene % 8 < 4 else -1
    swing = np.array([np.cos(phase), 0, 0.62 * side]) if wide else \
        np.array([np.cos(phase / 2), 0, np.sin(phase / 2)])
    knocked = swing * reach + (0, -1.3, 0)
    aim = wander + (knocked - wander) * min(1.0, storm * 1.5)
    d = beam(xyz, aim, 0.40 + 0.14 * storm + (0.06 if second else 0.16) * stab)
    curl = 0.5 + 0.5 * np.sin(5 * y - 0.8 * t + 2.2 * np.sin(2.1 * g.x + 0.3 * t) + 3 * g.z)
    glow = st["lamp"] * alive
    pool = inside(d, 0.03)
    add(pool * np.maximum(0.3 + 0.6 * curl**2, stab) + 0.9 * skin(d, 0.09), "teal", glow * (0.85 + 0.35 * storm))
    # The second lamp, and brass where they cross. In drop one brass is shoved along ahead of the beam
    if storm > 0.02:
        if second:
            other = knocked * ((-1, 1, 1) if wide else (1, 1, -1))
            d2 = beam(xyz, other, 0.54 + 0.06 * stab)
            add(inside(d2, 0.03) * np.maximum(0.35 + 0.6 * curl, stab) + 0.9 * skin(d2, 0.09), "wine", 1.3 * storm * alive)
            both = inside(np.maximum(d, d2), 0.03)
            rgb *= (1 - 0.8 * both * storm)[:, None]
            add(both, "brass", storm * alive * (0.6 + 0.4 * ear.thump))
        else:
            add(skin(d - 0.3, 0.15), "brass", storm * alive * (0.5 + 0.5 * ear.thump))

    # The singer, swaying on her post. She's brighter when the lamp is on her
    sway = -0.35 + 0.12 * np.sin(TAU * t / 8)
    figure = st["strings"][0] & (np.abs(y - sway) < 0.38)
    found = float(pool[figure].mean()) if figure.any() else 0.0
    add(figure, "rose", alive * (1 - 0.8 * storm) * (0.45 + 0.6 * found + 0.25 * h.shine))

    # The upright bass: one string, plucked by the kick, shivering out from the middle
    if ear.kick:
        st["pluck"], st["string"] = 1.0, 1 + st["string"] % 3
    st["pluck"] *= np.exp(-beats / 0.7)
    p = st["pluck"]
    string = st["strings"][st["string"]] & (np.abs(y) < 0.15 + 1.1 * p)
    add(string * (np.cos(9 * y * (1.4 - p)) ** 2 > 0.35), "wine", p * s.drive * (1 - 0.5 * storm))

    # The ride cymbal: a thin tilted disc that rocks when it's hit
    if ear.snap:
        st["ride"] = 1.0
    st["ride"] *= np.exp(-beats / 1.5)
    st["tip"] += beats * 0.12
    if scene in (1, 2) or s.drops == 0 and s.opened > 64:
        rock = 0.45 + 0.25 * st["ride"] * np.sin(TAU * t)
        q = turned(xyz, st["tip"], rock, 0, (0, 0.35, 0))
        edge = np.clip(1.5 - 1.5 * np.abs(q[:, 1]) / 0.09, 0, 1)
        shimmer = (g.grain + t * 0.37) % 1 > 0.55
        add(edge * (0.35 + 0.65 * shimmer), "brass", s.drive * alive * (0.3 + 0.6 * st["ride"] + 0.3 * ear.air))

    # Smoke rings climb in a breakdown
    if floats > 0.3:
        for k in range(2):
            rise = (t / 24 + k / 2) % 1
            q = turned(xyz, 0.6 * k, 0.25 * np.sin(t * 0.2 + k), 0, (0, -1.7 + 3.4 * rise, 0))
            ring = skin(donut(q, 1.2 + 0.7 * rise, 0.16), 0.14)
            thick = floats * alive * np.sin(np.pi * rise)
            add(ring, "smoke", thick * 1.8)
            add(ring * inside(d - 0.25, 0.03), "teal", thick * glow)  # it lights up as it drifts through the beam
    # The band comes in: two facing walls of horns blow at once (one when there are two lamps), slides thrown all the way out
    if stab > 0.03:
        reached = 0.35 + 0.65 * (1 - np.exp(-s.since / 0.15))
        for wall in ((3,) if second else (0, 2)):
            horn = st["horns"][wall]
            add((horn["rails"] & (horn["u"] < reached) | horn["stay"]) * (1 - pool), "brass", stab * alive)
    rgb *= s.light

    # The horn, on top of everything
    if h.note:
        st["wall"] = (st["wall"] + 1) % 4
        st["notes"] = st["notes"][-1:] + [[st["wall"], 0.3 + 0.65 * float(np.clip(h.pitch, 0, 1)), 0.0]]
    if h.shine > 0.05:
        rgb *= 1 - 0.55 * h.shine * s.hero_light
    for i, note in enumerate(st["notes"]):
        note[2] += beats
        wall, slide, age = note
        latest = i == len(st["notes"]) - 1
        bright = max(np.exp(-age / 0.9), 0.9 * h.level * (h.on and latest)) * s.hero_light * alive
        if bright < 0.02:
            continue
        horn = st["horns"][wall]
        tip = slide * (1 - np.exp(-age / 0.12))
        u = horn["u"]
        body = horn["rails"] & (u < tip) | horn["stay"]
        add(body, "brass", 0.85 * bright)
        add(horn["rails"] & (np.abs(u - tip) < 0.09), "glint", 1.3 * bright)
    st["notes"] = [n for n in st["notes"] if n[2] < 16]
    np.clip(rgb, 0, 1, out=rgb)
