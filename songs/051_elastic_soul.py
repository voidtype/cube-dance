"""Everything here is rubber, pinned to the corners of the frame and never quite at rest.

Bands: a dull red strip hangs over three edges from one corner to the far one. A snare plucks it, so
two hot kinks split from the pluck, run to the pins, bounce back upside down (their colour flips) and
cross until they tire. The intro is one band in the dark, then two, then three, and the bass can
only haul on those.
The stretch is the hero: the bass hauls three latex tongues out of one corner along its edges. They
hang on a real spring, so they overshoot, wobble, go pale when taut and slap home. The next pull of
the bass comes from the far corner.
Breakdown: a rubber balloon drifts about off centre, seen only where its skin cuts the frame. After
the second drop it's two, and the bass squeezes them into each other: latex where they overlap.
Between drops: loops of rubber, bouncing balls that stretch as they fly, and the tangled pair.
Before a drop everything thins to one band, hauled from corner to corner, then a dark beat.
Drop one: it's let go, and a slab of light cracks corner to corner and back, shorter each time.
Drop two: two slabs from opposite corners, white where they pass through each other.
Drop three: all twelve edges snap in the middle at once. The halves fly to the corners and rebound,
each direction at its own speed. A tug of war is left behind.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, inside, skin, slab, turned

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Alix Perez - Entanglements - 03 - Elastic Soul", "artist": "", "bpm": 174, "seconds": 290}
SWATCHES = {"latex": "#d6ff1f", "gum": "#ff2f4a", "taut": "#fff3c4", "ink": "#3a1cff"}
KNOBS = {"stretch": Knob(1.0, 0.4, 1.5), "bounce": Knob(0.5, 0.1, 0.9)}
PADS = {"pluck": Pad("fire", "gum"), "let go": Pad("fire", "latex")}
PINS = (0, 6, 3, 5)  # one end of each long diagonal; the other is 7 - pin
WAYS = ((4, 2, 1), (2, 1, 4), (1, 4, 2))
# What each stretch between drops is made of, eight bars each
SCENES = (("plucks",), ("plucks", "loops", "balls", "balloon"), ("tangle", "balls", "loops"),
          ("tangle", "loops", "balls", "tangle", "balloon"))


def setup(cube):
    # Distance along the frame from each corner, in edges: 0 there, 3 in the far corner
    away = np.abs(cube.xyz[:, None] - cube.corner_xyz[None]).sum(axis=2).T / 2.6
    bands = []
    for i, pin in enumerate(PINS):
        for way in WAYS:
            along, at = np.full(cube.n, -1.0, np.float32), pin
            for leg, turn in enumerate(way):
                idx, part = cube.route(at, at ^ turn)
                along[idx] = leg + part
                at ^= turn
            idx = np.flatnonzero(along >= 0)
            bands.append((idx, along[idx]))
    sides = np.abs(cube.xyz) / np.abs(cube.xyz).max(axis=0)
    axis = sides.argmin(axis=1)  # the way each edge runs, and how far from its middle
    middle = sides[np.arange(cube.n), axis].astype(np.float32)
    return {"axis": axis, "middle": middle, "kind": 0, "groove": 1.0, "rolling": True, "quiet": 0.0,
            "calm": 0.0, "roll": 0.0, "hero": Hero("bass", 40, 230), "score": Score(), "away": away.astype(np.float32), "bands": bands,
            "xyz": cube.xyz.astype(np.float32), "plucks": [], "count": 0, "long": 0.0, "speed": 0.0, "pin": 0,
            "sag": 0.0, "sag_speed": 0.0, "turn": 0.0, "breath": 0.0, "thrown": 99.0, "since": 9.0}


def spring(s, x, v, to, dt, stiff, loose):
    """A weight on a rubber band, time in beats. Small steps keep it from blowing up."""
    steps = max(1, int(np.ceil(dt / 0.02)))
    for _ in range(steps):
        s[v] += (stiff * (to - s[x]) - loose * s[v]) * dt / steps
        s[x] += s[v] * dt / steps


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, min(1.0, f.dt / m.span)
    if f.discontinuity:
        s["plucks"].clear()
        s.update(long=0.0, speed=0.0, sag=0.0, sag_speed=0.0, thrown=99.0, groove=1.0, rolling=True, quiet=0.0, calm=0.0)
    alive = min(1.0, 3 * f.energy)
    loose = 5.5 - 5 * f.knob["bounce"]
    second = m.drops >= 2
    haul = float(np.clip((16 - m.togo) / 15, 0, 1))  # the last four bars before a drop, if the deck knows
    # The rolling break against the half-time parts: slow to change its mind, so single hits don't sway it
    s["groove"] += (ear.drive - s["groove"]) * (1 - np.exp(-beats / 6))
    s["rolling"] = s["groove"] > (0.45 if s["rolling"] else 0.72)
    s["quiet"] = 0.0 if s["rolling"] else s["quiet"] + beats
    s["calm"] += (float(not s["rolling"]) - s["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = s["calm"] if s["calm"] > 0.02 else 0.0
    raging = s["rolling"] and m.drops > 0
    menu = SCENES[min(m.drops, 3)]
    scene = menu[m.scene % len(menu)] if raging else "plucks"
    s["thrown"] += beats
    s["since"] += beats
    if m.drop or f.pad["let go"].pressed:
        s["thrown"], s["kind"] = 0.0, max(0, m.drops - 1) % 3
        s["plucks"].clear()
    thrown = s["thrown"]
    settle = float(np.clip((thrown - 5) / 3, 0, 1))  # the let-go has the frame to itself at first

    # --- bands, plucked by the snare
    act = min(3, 1 + m.opened // 32) if not m.drops else 3
    act = 1 if calm > 0.5 or haul > 0 else act
    way = m.scene % 3
    hung = [3 * i + (way + i) % 3 for i in range(act)] if not haul else [0]
    if (ear.snap or f.pad["pluck"].pressed) and settle > 0.3 and alive > 0.1:
        s["count"] += 1
        which = hung[s["count"] % len(hung)]
        s["plucks"] = s["plucks"][-4:] + [[which, (0.8, 1.9, 1.3, 2.3)[s["count"] % 4], 0.0]]
    for which in () if raging else hung:  # a drop keeps only the ones being plucked
        idx, along = s["bands"][which]
        rest = 0.10 + 0.04 * np.sin(np.pi * along + 1.2 * f.t) * np.sin(np.pi * along / 3)
        rgb[idx] += c["gum"] * (rest * (1 - 0.6 * calm) * settle)[:, None]
    for one in s["plucks"]:
        one[2] += beats
        idx, along = s["bands"][one[0]]
        tired = np.exp(-one[2] / 1.5)
        for side in (-1, 1):
            # Unfold the band: a kink that reaches a pin comes back the other way up
            far = one[1] + side * 2.6 * one[2]
            place, flips = 3 - abs(far % 6 - 3), int(np.floor(far / 3)) % 2
            kink = np.clip((0.12 + 0.20 * tired - np.abs(along - place)) * 14, 0, 1)
            tone = c["ink"] * 1.3 if flips else c["gum"] * 1.2
            rgb[idx] += (tone + c["taut"] * 0.5 * np.exp(-one[2] / 0.25)) * (kink * tired * settle)[:, None]
    s["plucks"] = [one for one in s["plucks"] if one[2] < 5]

    # --- hoops: two loops of rubber round the frame, bent by the kick
    if ear.kick:
        s["sag_speed"] += 5.0 * (1 if s["count"] % 2 else -1)
    spring(s, "sag", "sag_speed", 0.0, beats, 30.0, 2.0)
    s["turn"] += beats * (0.05 + 0.03 * second)
    if scene == "loops" and settle > 0:
        for i in range(2):
            p = turned(s["xyz"], yaw=s["turn"] * (1 - 2 * i) + 1.5 * i, pitch=0.62 + 0.3 * i)
            p[:, 1] -= 0.55 * s["sag"] * np.sin(2 * np.arctan2(p[:, 2], p[:, 0])) + 0.25 - 0.5 * i
            hoop = np.clip(slab(p, 0.07) * -25 + 0.5, 0, 1)
            rgb += (c["ink"] if i else c["gum"]) * (hoop * 0.9 * settle * (1 - calm))[:, None]

    # --- rubber balls: they fly from pin to pin, long at full speed and round when they turn
    s["roll"] += beats * (0.22 + 0.10 * ear.thump)
    if scene == "balls" and settle > 0:
        for i in range(3 + 2 * second):
            idx, along = s["bands"][(5 * i + m.scene) % 12]
            phase = s["roll"] * (1, 0.75, 1.25, 0.5, 1.5)[i] + 0.37 * i
            place, fast = 1.5 - 1.5 * np.cos(np.pi * phase), abs(np.sin(np.pi * phase))
            fly = np.clip((0.10 + 0.24 * fast - np.abs(along - place)) * 20, 0, 1) * settle
            rgb[idx] += (c["ink"] * 1.3 if i % 2 else c["gum"] * 1.2) * fly[:, None]

    # --- the balloon: a breakdown, and a scene of a drop. Two of them are the tangle
    pair = scene == "tangle" or m.drops == 2 and calm > 0.3
    show = max(calm * alive, float(scene in ("balloon", "tangle")) * settle) * (1 - haul)
    s["breath"] += beats * (0.10 if calm > 0 else 0.25)
    if m.drops >= 3 and not pair:
        show *= float(np.clip(1 - (s["quiet"] - 40) / 50, 0, 1))  # the last one goes down
    if show > 0.01:
        squash = 0.10 * np.sin(np.pi * s["breath"]) + 0.12 * float(np.clip(s["sag"], -1, 1)) * (1 - calm)
        p = turned(s["xyz"], yaw=0.6 * s["breath"], roll=0.5)
        p = p * np.array([1 + squash, 1 / (1 + squash) ** 2, 1 + squash], np.float32)
        if pair:
            apart = 1.25 - 0.5 * h.level - 0.2 * abs(float(np.clip(s["sag"], -1, 1)))
            one = ball(p - np.array([apart, 0.2, 0], np.float32), 2.05)
            two = ball(p + np.array([apart, 0.2, 0], np.float32), 2.05)
            both = inside(np.maximum(one, two), 0.03)
            skins = c["ink"] * 1.2 * skin(one, 0.16)[:, None] + c["gum"] * skin(two, 0.16)[:, None]
            rgb += (skins * (1 - both)[:, None] + c["latex"] * (both * (0.35 + 0.55 * h.level))[:, None]) * show
        else:
            d = ball(p - np.array([0.55, 0.25, 0], np.float32), 1.95 + 0.12 * np.sin(0.7 * np.pi * s["breath"]))
            out, lining = (c["ink"], c["gum"]) if calm > 0.3 else (c["gum"], c["ink"])  # red once the beat's back
            rgb += out * (skin(d, 0.18 - 0.07 * calm) * show * (1.2 - 0.4 * calm))[:, None]
            rgb += lining * (skin(d + 0.17, 0.05) * show * (1.0 - 0.3 * calm))[:, None]

    rgb *= (1 - 0.45 * h.level * (1 - calm)) * m.light * (1 - 0.9 * haul)

    # --- the let-go: the first beat is the widest and brightest, then each rebound is shorter
    if thrown < 8:
        left = np.exp(-thrown / 3.0)
        fade = float(np.clip((8 - thrown) / 3, 0, 1))
        wide = 0.30 * np.exp(-thrown / 0.6)
        if s["kind"] == 2:
            for i, (tone, pace) in enumerate(((c["gum"], 0.75), (c["latex"], 1.0), (c["ink"] * 1.3, 0.5))):
                place = abs(np.sin(np.pi * thrown * pace / 2)) * (0.35 + 0.65 * left)
                bar = np.clip((0.17 + 1.1 * wide - np.abs(s["middle"] - place)) * 30, 0, 1) * (s["axis"] == i)
                hot = 0.6 * np.exp(-thrown / 0.4)
                rgb += (tone + (c["latex"] - tone) * hot) * (bar * fade)[:, None]
        else:
            place = 3 * left * abs(np.cos(np.pi * thrown / 2))
            fast = abs(np.sin(np.pi * thrown / 2)) * left
            blocks = []
            for i in range(1 + s["kind"]):
                away = s["away"][7 * i if s["kind"] else 0]
                size = (0.24 if s["kind"] else 0.40) + wide + 0.20 * fast
                blocks.append(np.clip((size - np.abs(away - place)) * 25, 0, 1) * fade)
                cord = (away < place) * (np.sin(away * 42 / (0.6 + place)) > 0.55) * 0.35 * fade  # stretched ribs
                rgb += (c["latex"] if i else c["gum"]) * (cord * (1 - blocks[-1]) * (0.6 if s["kind"] else 1))[:, None]
            rgb += c["latex"] * blocks[0][:, None]
            if s["kind"]:
                rgb += c["gum"] * (blocks[1] * (1 - blocks[0]))[:, None]
                rgb += (c["taut"] - c["latex"]) * (blocks[0] * blocks[1])[:, None]

    # --- the hero: the bass hauls on a corner
    if h.note and s["since"] > 0.9:
        s["pin"], s["since"] = s["pin"] + 1, 0.0
        s["speed"] += 3.0
    to = 0.85 * h.level * f.knob["stretch"] * alive * (1 - 0.6 * calm)
    if haul:  # hauled right across the frame before it's let go
        to = 0.5 + 2.4 * haul + 0.15 * h.level
    spring(s, "long", "speed", to, beats, 60.0, 2 * loose)
    s["long"] = float(np.clip(s["long"], 0, 3.0))
    if thrown > 4:
        reach, taut = s["long"], float(np.clip(s["long"] - 0.4, 0, 1))
        # Alone in the dark the bass hauls on one of the hung bands. In a drop, on a whole corner
        thin = not m.drops or calm > 0.5 or haul > 0
        pin = PINS[(m.scene + m.drops) % 4] ^ (7 * (s["pin"] % 2))
        for i in range(2 if second and raging and not thin else 1):  # tug of war: never equal
            if thin:
                part, away = s["bands"][hung[s["pin"] % act]]
                away = away if haul or s["pin"] // act % 2 == 0 else 3 - away
                reach = s["long"] if haul else 1.7 * s["long"]
            else:
                part, away = slice(None), s["away"][pin ^ (7 * i)]
            size = reach if not i else max(0.0, 0.9 - reach)
            body = np.clip((size - away) * 16, 0, 1) * (0.45 + 0.35 * h.level)
            tip = np.clip((0.09 - np.abs(away - size)) * 18, 0, 1) * min(1.0, 4 * size)
            tone = (c["latex"] + (c["taut"] - c["latex"]) * 0.6 * taut) if not i else c["gum"]
            rgb[part] += (tone * (body * min(1.0, 1.3 - 0.25 * reach))[:, None] + c["taut"] * tip[:, None]) * (
                m.hero_light * settle * alive * float(m.togo > 1 or m.drop))  # a dark beat, then the drop
    f.light("pluck", c["gum"], 0.2 + 0.8 * ear.crack)
