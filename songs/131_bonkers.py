"""A bouncy castle gone mad. Fat balls hop from corner to corner, really falling: they squash on
the floor on the beat and brush the top rail at the peak. Every bounce of the bass punches one
wall, which bulges out of the middle of its four sides, orange or teal, and wobbles back.

The intro is a ball each on two opposite posts, taking turns: as one lands the other is at the top,
riding a solid orange or teal tower that fills with air under it. Then more kids get in. In the breakdown someone has cut the
power: the castle sags to a heap on the floor and a torch looks round in the dark, finding its
striped walls. The blower coughs it up again, puff by puff. At the first drop it bursts up from
one side of the floor and the whole castle jumps. At the second it bursts out of the roof, and
gravity goes with it. At the third two beach balls as big as the cube smack into each other from
opposite corners, again and again, yellow where they squash together.
"""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, cone, inside, skin, slab, turned

API = 1
SONG = {"title": "Bonker.s", "artist": "msft", "bpm": 138, "seconds": 195}
SWATCHES = {"orange": "#ff5a00", "teal": "#00d2b0", "yellow": "#ffd800", "pink": "#ff1f70", "torch": "#fff0d0"}
KNOBS = {"punch": Knob(1.0, 0, 1.5), "balls": Knob(1.0, 0, 1.5)}
PADS = {"pop": Pad("fire", "orange"), "power cut": Pad("hold", "torch"), "flip": Pad("toggle", "teal")}
H = 1.28
RING = np.array([[-H, -H], [H, -H], [H, H], [-H, H]])  # floor corners, going round


def setup(cube):
    p, rng = cube.xyz, cube.rng
    x, y, z = p.T
    # For each wall: how far a light is from the middle of the side it's on, and is it in the wall
    walls = []
    for axis, sign in ((0, 1), (2, 1), (0, -1), (2, -1)):
        there = p[:, axis] * sign > 1.08
        other = p[:, 2 - axis]
        walls.append((there, np.minimum(np.abs(other), np.abs(y))))
    # The ball pit: eight on the posts, six sliding on the rails
    return {
        "hero": Hero("bass", 55, 260), "score": Score(), "at": Place(cube), "walls": walls,
        "stripe": np.floor((np.arctan2(z, x) / (2 * np.pi) + 0.5) * 12 + 0.5).astype(int) % 2 == 0,
        "pit_post": np.repeat(np.arange(4), 2), "pit_late": rng.random(8), "pit_long": np.array([1, 2, 2, 1, 2, 1, 1, 2]),
        "by_post": [np.flatnonzero(np.hypot(x - a, z - b) < 0.45) for a, b in RING],
        "rails": np.flatnonzero(np.abs(y) > 0.9), "first": 0,
        "slide": rng.random(4), "clock": 0.0, "punches": [], "wall": 0, "air": 1.0, "pop": 99.0,
        "thump": 0.0, "look": np.array([0.6, 1.3]), "to": np.array([0.6, 1.3]), "over": 1.0, "puff": 0.0,
    }


def hop(clock, late, start, way, high=1.0):
    """A ball crossing one side of the castle every two beats. Where it is, and how squashed."""
    n = clock / 2 + late
    k, u = int(np.floor(n)), n % 1.0
    a, b = RING[(start + way * k) % 4], RING[(start + way * (k + 1)) % 4]
    across = a + (b - a) * u
    flat = np.exp(-min(u, 1 - u) / 0.07)
    return across[0], -H + 2 * H * high * 4 * u * (1 - u), across[1], flat


def tower(xyz, own, top):
    """One post pumped full of air from the floor up to just under its ball, with a hard top."""
    return inside(xyz[own, 1] - top, 0.03)


def blob(xyz, at, r, flat):
    """A round ball with a hard rim that goes wide and low when it lands."""
    wide, tall = 1 + 0.9 * flat, 1 - 0.45 * flat
    d = np.sqrt(np.square((xyz[:, 0] - at[0]) / wide) + np.square((xyz[:, 1] - at[1]) / tall)
                + np.square((xyz[:, 2] - at[2]) / wide))
    return inside(d - r, 0.03)


def shell(d, outer, inner):
    """The layer of a solid between two depths under its skin, with hard sides."""
    return inside(np.abs(d + (outer + inner) / 2) - (inner - outer) / 2, 0.02)


def beach(xyz, at, r, turn):
    """A huge beach ball: how deep each light is in it, and its panels lit in a thick skin."""
    q = xyz - np.asarray(at, np.float32)
    d = ball(q, r)
    panels = (np.arctan2(q[:, 1], q[:, 0] - q[:, 2]) / (2 * np.pi) * 8 + turn) % 1.0 < 0.55
    return d, np.maximum(shell(d, 0.0, 0.16), shell(d, 0.16, 0.95) * panels)


def render(f, rgb):
    st, c, a, xyz = f.state, f.colour, f.audio, f.cube.xyz
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["punches"].clear()
        st.update(pop=99.0, air=1.0)
    alive = min(1.0, 9 * f.energy)
    # A clock in beats, leaned gently on to the real beat so balls land with the kick
    if not f.freeze:
        st["clock"] += beats
        st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * f.dt)
    clock = st["clock"]
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    thump = st["thump"]
    hush = f.pad["power cut"].held
    said = bool(f.track and f.track.phrase and f.track.phrase.kind == "down")  # the deck says so
    down = s.calm > 6 and (s.drops > 0 or said) or hush
    storm = 0.0 if hush else s.storm
    mad = s.drops >= 2
    # First time round the castle jumps, then the kids. Then the pit, the waterbed and the jump
    # upside down. Last, the giants, and one giant on the waterbed.
    if s.drops >= 3:
        scene = 4 + int(s.since // 32) % 2
    elif mad:
        scene = (2, 3, 1)[int(s.since // 32) % 3]
    else:
        scene = (1, 0)[int(s.since // 16) % 2]

    # Gravity: up is down for two bars at a time once it's gone mad
    wrong = (mad and storm > 0.5 and int(ear.beats // 8) % 2 == 1) != f.pad["flip"].active
    st["over"] += ((-1.0 if wrong else 1.0) - st["over"]) * (1 - np.exp(-beats / 0.25))
    world = xyz * np.array([1, np.sign(st["over"]) or 1, 1], np.float32)

    # --- the power's out: a heap on the floor, a torch, and the blower coughing it up again
    blower = s.togo < 16 or f.is_riser(0.0, 6.0) or ear.lift > 0.5
    if down:
        if blower and ear.beat:
            st["puff"] = 1.0
        rise = 0.07 * st["puff"] * beats * 4 if blower else -0.10 * beats
        st["air"] = float(np.clip(st["air"] + rise, 0.07, 1.0))
    else:
        st["air"] = min(1.0, st["air"] + beats / 2)
    st["puff"] *= np.exp(-beats / 0.4)
    if down:
        air = st["air"]
        lean = 0.10 * (1 - air) * (np.sin(2.2 * g.x + 0.35 * clock) + np.sin(2.9 * g.z - 0.27 * clock))
        rim = -H - 0.04 + 2.6 * air + lean + 0.10 * st["puff"]
        skin_on = inside(world[:, 1] - rim, 0.02)
        folds = (world[:, 1] - rim) / (0.10 + 0.32 * air) % 1.0 < 0.45  # it hangs in creases
        cloth = np.where(st["stripe"][:, None], c["orange"], c["teal"])
        rgb += cloth * (skin_on * folds * (0.16 + 0.35 * st["puff"]))[:, None] * alive
        rgb += c["orange"] * (skin(world[:, 1] - rim, 0.05) * 0.7 * alive)[:, None]
        # The torch swings to a new place now and then, and the bass makes it start
        if ear.beats % 4 == 0 and ear.beat or h.note and h.since > 1 or int(clock / 4) != int((clock - beats) / 4):
            st["to"] = np.array([st["to"][0] + f.cube.rng.choice([-1, 1]) * f.cube.rng.uniform(0.9, 2.0),
                                 f.cube.rng.uniform(0.9, 1.9)])
        st["look"] += (st["to"] - st["look"]) * (1 - np.exp(-beats / 0.7))
        beam = inside(cone(turned(xyz, yaw=st["look"][0], pitch=st["look"][1]), 0.42), 0.03)
        if hush:  # the pad brings a second torch, looking the other way
            beam = np.maximum(beam, inside(cone(turned(xyz, yaw=st["look"][0] + np.pi, pitch=st["look"][1]), 0.42), 0.03))
        found = 0.45 * c["torch"] + 0.75 * cloth
        rgb += found * (beam * alive * (1 - 0.7 * air * blower))[:, None]

    # --- the castle itself, in the drop
    if storm > 0.05 and s.drops and not down:
        if scene == 1:  # the whole castle jumps: floor and roof squash together and spring apart
            tall = H * (0.98 - 0.62 * np.exp(-(clock % 1.0) / 0.22) * np.cos(5 * (clock % 1.0)))
            edge = np.abs(world[:, 1]) - tall
            rgb += c["orange"] * (shell(edge, -0.10, 0.22) * (world[:, 1] > 0) * storm)[:, None]
            rgb += c["teal"] * (shell(edge, -0.10, 0.22) * (world[:, 1] <= 0) * storm)[:, None]
        elif scene == 4 and s.since > 3:  # two giants smack together once a bar, from new corners
            apart = abs(np.sin(np.pi * clock / 4))
            way = np.array([(1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1)][int(clock // 4) % 4]) / np.sqrt(3)
            off = way * (0.25 + 1.75 * apart) * np.array([1, -1 if f.pad["flip"].active else 1, 1])
            size = 1.95 * (0.6 + 0.4 * f.knob["balls"])
            one, lit = beach(xyz, off, size, clock / 4)
            two, also = beach(xyz, -off, size, -clock / 4)
            if f.pad["flip"].active:  # they swap ends
                lit, also = also, lit
            both = inside(np.maximum(one, two), 0.02)
            rgb += c["orange"] * (lit * (1 - both) * storm)[:, None]
            rgb += c["teal"] * (also * (1 - both) * storm)[:, None]
            rgb += c["yellow"] * (both * storm * (0.35 + 0.75 * np.exp(-(clock % 4) / 0.8)))[:, None]
        elif scene == 5:  # one giant rolls round on the waterbed and turns it pink where it sits
            q = turned(world, yaw=0.4 + np.pi / 4 * (clock // 8), roll=0.62 * np.sin(np.pi * clock / 2))
            sheet, round_ = inside(slab(q, 0.19), 0.02), 2 * np.pi * clock / 16
            d, lit = beach(world, (1.3 * np.cos(round_), 0.75 * abs(np.sin(np.pi * clock / 2)) - 0.5,
                                   1.3 * np.sin(round_)), 1.35 * (0.5 + 0.5 * f.knob["balls"]), clock / 4)
            both = sheet * inside(d, 0.02)
            rgb += c["orange"] * (sheet * (1 - both) * storm)[:, None] + c["teal"] * (lit * (1 - both) * storm)[:, None]
            rgb += c["pink"] * (both * storm * 1.2)[:, None]
        elif scene == 3:  # the floor tips like a waterbed, and the next one the other way
            tip = 0.62 * np.sin(np.pi * clock / 2)
            q = turned(world, yaw=np.pi / 2 * (int(clock / 8) % 4) + 0.4, roll=tip)
            rgb += c["teal"] * (inside(slab(q, 0.17), 0.02) * storm * 0.95)[:, None]
            rgb += c["orange"] * (skin(np.abs(q[:, 1]) - 0.42, 0.06) * storm)[:, None]

    # --- balls
    k = f.knob["balls"] * alive * s.light
    kids = 0 if down else 1 + min(2, s.opened // 24) if storm < 0.4 else 3 if scene in (0, 2) else 2 if scene < 4 else 0
    if down and st["air"] > 0.6:
        kids = 1
    looks = (("yellow", 0, 0, 1), ("pink", 0.5, 2, -1), ("orange", 0.0, 2, 1))
    lone = s.drops == 0 and storm < 0.4 and not down
    if lone:  # two posts across from each other, each pumped up under its own ball, turn about
        ready = min(1.0, 40 * f.energy) * s.light * f.knob["balls"]
        for i, tone in enumerate(("orange", "teal")):
            post = (int(clock // 16) + 2 * i) % 4
            _, y, _, flat = hop(clock, 0.5 * i, 0, 1)
            own = st["by_post"][post]
            rgb[own] += c[tone] * (tower(world, own, y - 0.4) * ready * 0.8)[:, None]
            ball_on = blob(world[own], (RING[post][0], y, RING[post][1]), 0.42 * f.size, flat)
            rgb[own] += c["yellow"] * (ball_on * ready)[:, None]
    for name, late, start, way in looks[1 if lone else 0:kids]:
        x, y, z, flat = hop(clock, late, start, way)
        rgb += c[name] * (blob(world, (x, y, z), (0.42 + 0.10 * storm) * f.size, flat) * k * (1.15 if storm > 0.4 else 0.9))[:, None]
        if flat > 0.2 and y < 0:  # the landing pushes the floor away along both sides
            reach = np.abs(np.hypot(world[:, 0] - x, world[:, 2] - z) - 0.55 - 1.1 * (1 - flat))
            rgb += c["teal"] * (skin(reach, 0.12) * (world[:, 1] < -1.1) * flat * k)[:, None]
    if storm > 0.3 and scene == 2 and not down:  # the ball pit goes off
        for i in range(8):
            long = st["pit_long"][i]
            u = (clock / long + (i % 2) * 0.5) % 1.0
            y = -H + 2 * H * (0.36 if long == 1 else 1.0) * 4 * u * (1 - u)
            post, own = RING[st["pit_post"][i]], st["by_post"][st["pit_post"][i]]
            lit = blob(world[own], (post[0], y, post[1]), 0.21, np.exp(-min(u, 1 - u) / 0.06))
            if long == 2 and (st["pit_post"][i] + int(clock // 4)) % 2 == 0:  # two towers at a time
                lit = np.maximum(lit, 0.85 * tower(world, own, y - 0.2))
            rgb[own] += c[("yellow", "pink", "teal", "orange")[i % 4]] * (lit * k * storm)[:, None]
        own = st["rails"]
        for i in range(4):
            u = np.abs((clock / 4 + st["slide"][i]) % 1.0 * 2 - 1) * 2 - 1
            p, q = RING[i], RING[(i + 1) % 4]
            m = (p + q) / 2 + (q - p) / 2 * u
            rgb[own] += c[("pink", "yellow")[i % 2]] * (blob(world[own], (m[0], H, m[1]), 0.24, 0) * k * storm)[:, None]

    # --- the drop: it bursts up out of the floor, too big, and springs back
    if s.drop or f.pad["pop"].pressed:
        st["pop"], st["first"] = 0.0, ear.beats
    st["pop"] += beats
    pop = st["pop"]
    if pop < 4:
        # Out of the floor, then out of the roof, then from two corners at once
        boing = np.exp(-pop / 0.9) * np.cos(1.9 * pop)
        fade = np.clip((4 - pop) / 1.5, 0, 1)
        rgb *= 0.15 + 0.85 * np.clip((pop - 1.5) / 2, 0, 1)
        if s.drops >= 3:
            corner = np.array([-H, -H, H], np.float32)
            one, two = ball(xyz - corner, 2.75 - 0.95 * boing), ball(xyz + corner, 2.75 - 0.95 * boing)
            both = inside(np.maximum(one, two), 0.02)
            rgb += c["orange"] * (shell(one, 0.0, 0.95) * (1 - both) * 1.2 * fade)[:, None]
            rgb += c["teal"] * (shell(two, 0.0, 0.95) * (1 - both) * 1.2 * fade)[:, None]
            rgb += c["yellow"] * (both * 1.3 * fade)[:, None]
        else:
            side = -1 if mad else 1
            d = ball(xyz - np.array([0.6, -H, 0.6], np.float32) * side, 4.2 - 2.2 * boing)
            for tone, outer, inner in (("yellow", 0, 0.8), ("pink" if mad else "orange", 1.05, 1.6), ("teal", 1.85, 2.35)):
                rgb += c[tone] * (shell(d, outer, inner) * 1.2 * fade)[:, None]

    # In the mad half the fuse trips on the last beat of every other bar. The bulges stay lit.
    if mad and storm > 0.5 and pop > 4 and (ear.beats - st["first"]) % 8 == 7:
        rgb *= 0.08
    rgb *= (1 - (0.25 if s.drops >= 3 else 0.45) * h.shine * (storm > 0.4)) * s.light

    # --- the hero: each note of the bass punches a wall
    if h.note:
        st["wall"] += -1 if f.reverse else 1
        st["punches"] = st["punches"][-2:] + [[0.0, st["wall"], h.pitch]]
    st["punches"] = [p for p in st["punches"] if p[0] < 1.8]
    soft = 0.35 if down else 0.55 + 0.45 * storm
    for one in st["punches"]:
        one[0] += beats
        old, (there, off) = one[0], st["walls"][(one[1] * (1 if not mad else 3)) % 4]
        grow = (0.35 + 0.65 * soft) * (1 - np.exp(-old / 0.06)) * np.exp(-old / 0.9) * (0.75 + 0.5 * one[2]) * (1 + 0.35 * np.cos(11 * old))
        fat = inside(off - grow, 0.03) * there
        lip = skin(off - grow, 0.10) * there
        tone = c["orange"] if one[1] % 2 else c["teal"]
        glow = np.exp(-old / 0.9) * soft * f.knob["punch"] * alive * s.hero_light
        rgb *= (1 - np.maximum(fat, lip) * min(1.0, 1.3 * glow))[:, None]  # it shoves the rest aside
        rgb += tone * (fat * glow * 1.1)[:, None] + c["torch"] * (lip * glow)[:, None]
    f.light("pop", c["orange"], 0.2 + 0.8 * thump)
