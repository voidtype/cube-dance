"""A velvet curtain, a keyhole and a red bulb: glimpses of something moving, never the whole.

The bass is the bulb. It burns in one corner, swells hard-edged with the growl, and each note
throws it to the next corner, a spark running down the cord ahead of it. Its filament is the brightest
thing here.
The intro is a strip of light under a closed door, with the shadow of two feet stepping along it.
The door comes off the latch, a crack of light the whole height of a post, and a keyhole opens in that
wall: only what passes behind it is seen.
In a breakdown the bulb hangs on its cord and the cone of its shade swings slowly across the frame.
Pairs of eyes drift along the rails in the dark, more as it goes on, and shut when the light finds them.
The curtain closes before the drop, all goes black, and it's caught in a white-hot glare that cools to
red as it's yanked open, the folds bunching at the sides. It swishes shut and open again to change the
scene: a body seen by keyhole, then through a blind, then two bodies that glow where they touch, and
then the key turns and the keyhole goes round with it.
At the second drop the door is flung open on its hinge post, a wedge of light with the keyhole's shadow
in it, and we're inside the room. The bodies are lit and the keyhole is a shadow, cut out of them by
whoever is watching, and a second bulb answers from the far corner.
Snares light the lacing in the corners like fishnet, and kicks are heels on the floor.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "Phace & Misanthrop - Sex Sells (Phace & Affe Maria Remix)", "artist": "", "bpm": 172, "seconds": 186}
SWATCHES = {"velvet": "#96000f", "bulb": "#ff1206", "skin": "#ff2f6e", "gold": "#ff9a2e", "filament": "#ffe0b8"}
KNOBS = {"bulb": Knob(1.0, 0, 1.5), "body": Knob(1.0, 0, 1.5), "velvet": Knob(1.0, 0, 1.5)}
PADS = {"curtain": Pad("hold", "velvet"), "peep": Pad("hold", "gold")}
WALK = (0, 1, 3, 2, 6, 7, 5, 4)  # round the corners, always along an edge


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    # The curtain hangs on two facing sides, a stage at the front and one at the back
    front = np.abs(z) > 1.12
    # Eyes go along four rails, each its own way: which lights, how far along in metres
    rails = []
    for a, b in ((2, 6), (5, 4), (7, 3), (0, 1)):
        lights, along = cube.route(a, b)
        rails.append((np.asarray(lights), np.asarray(along, np.float32) * 2.6))
    xyz = cube.xyz.astype(np.float32)
    corner = (np.abs(x) > 1.1) & (np.abs(z) > 1.1) & (np.abs(y) < 1.15)
    return {
        # The crack of a door left ajar: a pair of opposite posts, or the other pair
        "crack": (corner & (x * z > 0), corner & (x * z < 0)),
        # The door: angle round its hinge post, 0 against one wall and 1 against the other
        "door": np.arctan2(z + 1.3, x + 1.3) / (np.pi / 2), "jamb": np.hypot(x + 1.3, z + 1.3) < 0.3,
        "rails": rails, "cord": {(a, b): cube.route(a, b) for a in range(8) for b in (a ^ 1, a ^ 2, a ^ 4)},
        "blink": 0.0, "weight": 0.0, "rage": False, "wild": 0.0, "key": 0.0,
        "hero": Hero("bass", 55, 260), "score": Score(), "at": at, "xyz": xyz,
        "x": x, "y": y, "z": z, "front": front,
        "rail": front & (np.abs(y) > 1.12), "post": at.post & front,
        "net": cube.diagonals, "gaps": (at.gaps * 2.6).astype(np.float32), "floor": y < -1.2,
        "spot": 0, "last": 0, "hop": 9.0, "open": 0.0, "turn": 0.6, "goal": 0.6, "sway": 0.0, "swing": 0.0,
        "net_hit": 0.0, "net_at": 0, "heel": 0.0, "step": 0, "foot": 0.0, "kick": 0.0, "hush": 0.0, "wide": 0.0, "since": 999.0, "acts": 0,
    }


def keyhole(u, v, size):
    """Metres to a keyhole's edge: a round hole with a skirt that widens to the floor."""
    hole = np.hypot(u, v - 0.5) - 0.72 * size
    skirt = np.maximum(np.abs(u) - (0.30 + 0.17 * (0.5 - v)) * size, np.maximum(v - 0.5, -1.45 - v))
    return np.minimum(hole, skirt)


def body(m, xyz, turn, sway, bend=0.75, thick=0.48):
    """Something that sways: an upright ribbon with a waist, bent in an S."""
    c, n = np.cos(turn), np.sin(turn)
    u, y = c * xyz[:, 0] + n * xyz[:, 2], m["y"]
    return np.abs(u - bend * np.sin(1.9 * y + sway)) - thick * (0.75 + 0.35 * np.cos(2.6 * y))


def add(rgb, tone, amount):
    """Add a colour, only where there's any."""
    on = np.flatnonzero(amount > 0.004)
    rgb[on] += tone * amount[on, None].astype(np.float32)


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats, x, y = s.ear, f.dt / s.span, m["x"], m["y"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m.update(hop=9.0, net_hit=0.0, heel=0.0, kick=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1

    def fade(name, over):
        m[name] *= np.exp(-beats / over)

    def ease(name, to, over):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / over))

    # This bass leaves holes in the chorus. A hole isn't a breakdown: only a long lack of weight is.
    ease("weight", ear.drive, 6.0)
    if f.discontinuity:
        m["weight"], m["rage"], m["wild"] = 0.0, False, 0.0
    m["rage"] = bool(s.drops) and m["weight"] > (0.35 if m["rage"] else 0.5)
    ease("wild", float(m["rage"]), 1.5)
    storm = max(s.storm, m["wild"])
    # A gap in the middle of a drop isn't a new one: the watcher only turns up after a real rest
    m["since"] = min(999.0, m["since"] + beats)
    if f.discontinuity:
        m["acts"], m["since"] = 0, 999.0
    if s.drop and (m["since"] > 110 or not m["acts"]):
        m["acts"], m["since"] = m["acts"] + 1, 0.0
    inner = m["acts"] >= 2
    calm = float(np.clip((s.calm - 6) / 6, 0, 1)) * (1 - storm)
    verse = (1 - storm) * (1 - calm)
    act = 3 if s.drops else min(2, s.opened // 16)
    bar = m["since"] % 32
    part = int(m["since"] // 32) if s.drops else 0
    scene = part % 4

    # --- what's struck ---
    for name, over in (("net_hit", 0.55), ("heel", 0.5), ("kick", 0.35), ("blink", 0.4)):
        fade(name, over)
    if ear.beat:
        m["step"] += 1
        m["heel"] = 1.0
        m["goal"] += way * (0.42 if storm > 0.5 else 0.2)
    if ear.kick:
        m["kick"] = 1.0
    if ear.snap and m["net_hit"] < 0.3:
        m["net_hit"], m["net_at"] = 1.0, (m["net_at"] + 3) % 8
        m["blink"] = 1.0
    ease("turn", m["goal"], 0.35)
    ease("foot", m["step"], 0.18)
    ease("key", way * (m["step"] // 4) * np.pi / 2, 0.25)
    m["sway"] += way * beats * (0.55 + 0.5 * h.level * storm)
    m["swing"] += way * beats * np.pi / 8

    # --- the curtain: shut, twitching, then yanked ---
    shut = f.pad["curtain"].held or s.togo < 9 or storm > 0.5 and bar > 30
    ease("open", 0.0 if shut else 0.86 if storm > 0.5 else 0.0 if act < 3 else 0.6, 0.35 if storm > 0.5 else 0.8)
    gap = np.clip(m["open"] + 0.05 * np.sin(m["swing"] * 4) * (m["open"] > 0.1), 0, 0.92)
    across = np.abs(x) / 1.3
    cloth = (across - gap) / (1 - gap)  # 0 at the hem, 1 where it's tied: folds bunch up as it opens
    fold = np.cos(2 * np.pi * (4.5 * cloth + 0.12 * np.sin(m["swing"] * 2 + 2 * x)))
    drape = (cloth > 0) * np.clip(fold * 5, 0, 1) * m["rail"]
    drawn = max(float(shut), np.exp(-s.since / 2.5), np.exp(-bar / 1.5) * storm, 0.30 * (act >= 2), 0.2 * storm)
    if inner and m["since"] < 6 and not f.pad["curtain"].held:  # the door has this moment to itself
        drawn = 0.0
    velvet = k["velvet"] * alive * drawn
    if velvet > 0.01:
        add(rgb, c["velvet"], drape * velvet * 1.1)
        hem = np.clip(1.6 - np.abs(across - gap) / 0.035, 0, 1) * m["rail"]
        add(rgb, c["gold"], hem * velvet * (0.5 + 0.5 * storm))
        add(rgb, c["velvet"], m["post"] * np.clip(np.sin(y * 9) * 5, 0, 1) * velvet * 0.6)

    # --- the strip of light under the door, and the feet ---
    if verse > 0.01:
        side = (y < -1.12) & m["front"]
        walk = (m["foot"] * 0.11) % 1.3 * 3.0 - 1.9
        lift = 0.13 * np.sin(m["foot"] * np.pi)
        feet = (np.abs(x - walk - lift) < 0.13) | (np.abs(x - walk - 0.42 + lift) < 0.13)
        add(rgb, c["gold"], side * ~feet * verse * alive * (0.55 + 0.45 * m["kick"]))
        if act:  # off the latch: one tall crack of light, changing doors every four bars
            add(rgb, c["gold"], m["crack"][m["step"] // 16 % 2] * verse * alive * (0.75 + 0.25 * m["kick"]))

    # --- the glimpse ---
    look = m["turn"]
    if f.pad["peep"].held:  # the pad looks along a diagonal, so there are always two posts in the keyhole
        look = np.pi / 4 + 0.15 * np.sin(m["turn"])
    u = np.cos(look) * x + np.sin(look) * m["z"]
    ease("wide", (1.35 + 0.25 * h.level) if storm > 0.5 else (0.95 if act >= 1 else 0.0) * (1 - calm), 0.6)
    peep = max(m["wide"], 1.25 * f.pad["peep"].held)
    seen = max(storm, (1.0 if act == 3 else 0.75) * verse) * alive * k["body"] * (0.75 + 0.45 * m["kick"])
    # The first beats belong to the curtain or the door, and the door stands open for longer
    seen *= float(np.clip((m["since"] - (6.0 if inner and m["acts"] % 2 == 0 else 1.5)) / 2, 0, 1))
    if storm > 0.5:
        seen *= min(1.0, 0.15 + m["open"])  # behind the curtain there's little to see
    if f.pad["peep"].held:  # the pad opens a keyhole whatever else is going on
        seen = max(seen, alive * k["body"])
    if peep > 0.05 and seen > 0.01:
        if f.pad["peep"].held or storm < 0.5 or scene in (0, 3):
            if storm > 0.5 and scene == 3:  # the key turns, a quarter every bar
                ck, sk = np.cos(m["key"]), np.sin(m["key"])
                hole = keyhole(ck * u + sk * y, ck * y - sk * u, 1.1 + 0.25 * h.level)
            else:
                hole = keyhole(u, y, peep)
            if act < 3 and not f.pad["peep"].held:  # before the first drop only one wall has a keyhole in it
                hole = np.where(m["z"] > 1.12, hole, 9.0)
            one = body(m, m["xyz"], look, m["sway"], 0.35 if f.pad["peep"].held else 0.55, 0.55)  # it moves where the keyhole looks
            if inner and storm > 0.5:  # inside the room, the watcher is a shadow
                flesh = np.maximum(inside(one), inside(body(m, m["xyz"], m["turn"] + 1.57, m["sway"] + 2)))
                add(rgb, c["skin"], flesh * inside(-hole) * seen)
                add(rgb, c["gold"], skin(hole, 0.07) * seen * 0.8)
            else:
                add(rgb, c["skin"], inside(hole) * inside(one) * seen * 1.1)
                add(rgb, c["gold"], skin(hole, 0.10) * seen)
        elif scene == 1:  # through a blind: slats that tilt open with the bass
            slat = np.abs((y * 2.3 + (0.5 if inner else 0.0) * x + 0.15 * m["swing"]) % 1.0 - 0.5)
            slit = np.clip((slat - 0.34 + 0.28 * h.level) * 14, 0, 1)
            wide = inside(body(m, m["xyz"], m["turn"] * 0.5, m["sway"], 0.7, 0.85))
            add(rgb, (c["skin"] if inner else c["gold"]), slit * wide * seen * 0.95)
        else:  # two of them, one standing across two posts while the other circles: each keeps its own colour until they touch
            two = body(m, m["xyz"], 1.57 - m["turn"] * 0.5, -m["sway"] * 1.2 + 1.0, 0.7, 0.47)
            big = body(m, m["xyz"], np.pi / 4 + 0.3 * np.sin(m["turn"]), m["sway"], 0.35, 0.6)
            a, b = inside(big), inside(two)
            touch = a * b
            add(rgb, c["skin"], (a - touch) * seen * 0.9)
            add(rgb, c["velvet"], (b - touch) * seen)
            add(rgb, c["filament"], touch * seen * (0.55 + 0.5 * h.level))

    # --- heels on the floor, fishnet in the corners ---
    if ear.drive > 0.3 and act >= 1 and m["heel"] > 0.02:
        spot = f.cube.corner_xyz[(0, 1, 5, 4)[m["step"] % 4]]
        tap = (np.abs(x - spot[0] * 0.55) < 0.10) & (np.abs(m["z"] - spot[2]) < 0.2) & m["floor"]
        add(rgb, c["filament"], tap * m["heel"] * alive)
    if m["net_hit"] > 0.02:
        a = m["net_at"]
        net = m["net"] & ((m["at"].near == a) | (m["at"].near == a ^ 7) & (storm > 0.5))
        add(rgb, c["skin"], net * m["net_hit"] * alive * (1 - 0.6 * calm))

    # --- the shade swinging on its cord ---
    if calm > 0.01:
        lean = 0.62 * np.sin(m["swing"] * 0.5)
        shade = turned(m["xyz"], 0.35 + 0.02 * m["swing"], 0.0, np.pi + lean, (0.0, 1.7, 0.0))
        beam = cone(shade, 0.52 - 0.34 * float(np.clip((s.calm - 48) / 32, 0, 1)))  # it narrows as the song ends
        add(rgb, c["bulb"], inside(beam) * 0.42 * calm * alive)
        add(rgb, c["gold"], skin(beam, 0.07) * 0.9 * calm * alive)
        # Eyes in the dark. They shut on a snare, and when the light finds them.
        watching = float(np.clip((s.calm - 6) / 8, 0, 4))
        for i, (lights, along) in enumerate(m["rails"]):
            there = min(1.0, watching - i)
            if there <= 0:
                break
            mid = 1.3 + 0.8 * np.sin(m["swing"] * (0.31 + 0.07 * i) + 1.9 * i)
            seat = lights[int(np.abs(along - mid).argmin())]
            lid = min(1.0, 1 - m["blink"] * (m["net_at"] % 4 == i), 12 * float(beam[seat]))
            if lid > 0.15:
                eye = np.abs(np.abs(along - mid) - 0.21) < 0.11 * lid
                rgb[lights[eye]] = c["filament"] * there * calm * alive

    rgb *= float((1 - 0.35 * h.level * storm) * s.light)

    # --- the first beats of a drop: the curtain caught in the glare, or the door flung open ---
    late = m["since"]
    if late < 8:
        def glow(age):  # a filament cooling: white, then red
            hot = np.exp(-max(0.0, age - 0.6) / 0.7)
            return c["bulb"] + (c["filament"] - c["bulb"]) * hot
        lit = alive * s.light
        if m["acts"] % 2:
            for side, wait in ((m["z"] > 1.12, 0.0), (m["z"] < -1.12, 0.5)):
                age = late - wait
                if age < 0:
                    continue
                apart = 0.93 * np.clip((age - 0.8) / 0.7, 0, 1) ** 2
                bunch = np.cos(2 * np.pi * 3.5 * np.clip((across - apart) / (1 - apart), 0, 1))
                cloth_on = side & (across >= apart) & ((bunch > -0.7) | m["post"])
                add(rgb, glow(age + 0.8 * wait), cloth_on * lit * np.clip((5 - age) / 2, 0, 1) * k["velvet"])
        else:
            ajar = 0.40 + 0.14 * min(1.0, late / 0.3) if late < 5 else 0.54 * max(0.0, 1 - (late - 5) / 1.5)
            spill = (m["door"] < ajar) & ~m["jamb"] & (keyhole(m["z"] - 0.1, y, 1.15) > 0)
            hot = np.exp(-max(0.0, late - 1.0) / 1.0)
            add(rgb, c["skin"] + (c["filament"] - c["skin"]) * hot, spill * lit * (0.6 + 0.4 * hot))
            add(rgb, c["gold"], (m["jamb"] & (np.abs(y) < 1.12)) * lit * (ajar > 0.05))

    # --- the bulb ---
    m["hop"] += beats
    if h.note and m["hop"] > 0.45:
        m["last"], m["hop"] = m["spot"], 0.0
        m["spot"] = (m["spot"] + way) % 8
    dark = s.hero_light if s.calm > 10 else min(s.hero_light, s.light)  # one truly black beat
    burn = alive * k["bulb"] * dark * (1 - 0.75 * calm) * (0.45 + 0.75 * max(storm, 0.4 * (act >= 1)))
    gaps = m["gaps"]
    size = (0.30 + (0.75 + 0.75 * h.pitch) * h.level * (0.40 + 0.60 * storm)) * f.size
    for corner, glow, r in ((WALK[m["spot"]], 1.0, size), (WALK[m["last"]], 0.6 * np.exp(-m["hop"] / 0.3), 0.45)):
        if glow < 0.03:
            continue
        for place in (corner, corner ^ 7) if inner and storm > 0.5 and late > 6 else (corner,):
            d = gaps[:, place]
            glass = inside(d - r)
            on = np.flatnonzero(glass)
            rgb[on] *= np.clip(1 - 0.8 * glass[on] * burn * glow, 0, 1)[:, None].astype(np.float32)
            add(rgb, c["bulb"], glass * burn * glow * (0.55 + 0.65 * h.level))
            add(rgb, c["filament"], inside(d - 0.36 * r) * burn * glow * h.level * 1.2)
    if m["hop"] < 0.5 and burn > 0.05:  # the spark that carries the note to the next corner
        a, b = WALK[m["last"]], WALK[m["spot"]]
        for start, end in ((a, b), (a ^ 7, b ^ 7)) if inner and storm > 0.5 else ((a, b),):
            if (start, end) in m["cord"]:
                lights, along = m["cord"][start, end]
                behind = m["hop"] / 0.4 - along
                rgb[lights[(behind > 0) & (behind < 0.16)]] = c["filament"] * min(1.0, burn * 1.5)
    f.light("curtain", c["velvet"], 0.3 + 0.7 * (1 - m["open"]))
