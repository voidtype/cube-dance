"""The seven days, told in blunt blocks. In the void each brass blast throws a cross of light out of
one corner (the only cross a cube owns: three beams at right angles). Once there is a beat, every
stab drops a slab of hot gold down a post, and every eight bars is another day of creation behind it:
light cut from dark, waters forced apart, land heaved up in steps, a sun and moon that blaze where they
eclipse, creatures loose in the deep, and two monoliths that walk through each other.
A breakdown is the parted sea with a dry road through it. The drop splits the void from corner to
corner with two crosses, then the monoliths collide. In the second drop, and the second week,
each thing returns with its opposite."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Genesis", "artist": "Justice", "bpm": 117.01, "seconds": 234}
SWATCHES = {"gold": "#ffae20", "fire": "#e02a00", "holy": "#fff2cc", "sea": "#006f8f", "moon": "#7b8cff"}
KNOBS = {"brass": Knob(1.0, 0, 1.5), "world": Knob(1.0, 0, 1.5)}
PADS = {"cross": Pad("fire", "holy"), "part the sea": Pad("hold", "sea")}


def setup(cube):
    c = np.asarray(cube.corner_xyz)
    d = np.abs(cube.xyz[:, None] - c[None])  # lights, corners, axes
    s = np.sort(d, axis=2)
    return {
        "hero": Hero("stab", 220, 1300), "score": Score(), "at": Place(cube), "fish": Walkers(cube, 10),
        "reach": s[:, :, 2], "thin": s[:, :, 1] < 0.17,  # along and beside each corner's three beams
        "foot": np.maximum(d[:, :, 0], d[:, :, 2]), "corner_y": c[:, 1],
        "notes": [], "count": 0, "go": 0.0, "kick": 0.0, "cross": [], "part": 0.0, "land": np.zeros(4),
        "post_corner": d[:, :, [0, 2]].max(axis=2)[:, [0, 1, 5, 4]],
    }


ORDER = (2, 5, 3, 4, 7, 0, 6, 1)  # always leaps through the middle of the cube


def beams(s, corner, length):
    return s["thin"][:, corner] * np.clip((length - s["reach"][:, corner]) * 25, 0, 1)


def day(f, rgb, s, which, week, power):
    """One day of creation, drawn into rgb."""
    c, g, xyz, go, kick = f.colour, s["at"], f.cube.xyz, s["go"], s["kick"]
    lurch = np.floor(go) + np.clip((go % 1) * 3, 0, 1)  # moves on the beat, then stands still like stone

    def add(colour, light):
        rgb[:] += colour * (light * power)[:, None]

    if which == 0:  # light divided from darkness: a blunt terminator, turning an eighth a beat
        p = turned(xyz, 0.35 + lurch * np.pi / 8, 0.0, np.pi / 2 + 0.35)
        day_side = inside(np.abs(p[:, 1] - 0.55) - 0.35)
        add(c["gold"], day_side * (0.22 + 0.4 * kick))
        add(c["holy"], skin(p[:, 1] - 0.2, 0.10) * 0.9)
        if week:
            add(c["moon"], inside(np.abs(p[:, 1] + 0.9) - 0.14) * 0.8)
    elif which == 1:  # the firmament: one sea shoved into two
        gap = 0.25 + 0.8 * (1 - kick)
        chop = 0.07 * np.sin(4 * g.x + go * 1.6) + 0.07 * np.sin(5 * g.z - go * 1.1)
        level = xyz[:, 0] if week and int(go) // 16 % 2 else xyz[:, 1]
        depth = np.abs(level + chop) - gap
        add(c["sea"], inside(np.abs(depth - 0.1) - 0.1) * 0.9)
        add(c["holy"], skin(depth, 0.06) * (0.4 + 0.6 * kick))
    elif which == 2:  # dry land: four columns heave up, a step at a time
        for i in range(4):
            tall = -1.3 + 2.6 * s["land"][i]
            on = (s["post_corner"][:, i] < 0.3) * np.clip((tall - xyz[:, 1]) * 20, 0, 1)
            add(c["fire"], on * (0.35 + 0.35 * kick))
            add(c["gold"], on * (tall - xyz[:, 1] < 0.24))
        add(c["sea"], (xyz[:, 1] < -1.1) * 0.35)
    elif which == 3:  # sun and moon, brightest in eclipse
        a = go * np.pi / 8
        sun = ball(xyz - 1.05 * np.array([np.cos(a), 0.75 * np.sin(a), np.sin(a)]), 0.9)
        moon = ball(xyz - 1.05 * np.array([np.cos(-a * 1.5), 0.75, np.sin(-a * 1.5)]), 0.75)
        add(c["gold"], inside(sun) * (0.45 + 0.3 * kick))
        add(c["moon"], inside(moon) * 0.55 if not week else skin(moon, 0.16))
        add(c["holy"], inside(np.maximum(sun, moon)))
    elif which == 4:  # creatures in the deep, darting on the kick
        dots = s["fish"].light(0.24 + 0.1 * kick)
        add(c["sea"], dots[:, :7].max(axis=1) * 1.4)
        add(c["gold"], dots[:, 7:].max(axis=1))
        if week:  # and leviathan's back breaking the surface
            add(c["fire"], skin(ball(xyz - [2 * np.sin(go * 0.4), -1.3, 0], 1.2), 0.16) * 0.8)
    else:  # two monoliths walk through each other
        way = 1.5 * np.cos(lurch * np.pi / 4)
        one = box(xyz - [way, 0, 0], 0.36, 1.5, 1.5)
        two = box(xyz - ([0, 0, way] if not week else [0, way, 0]), 1.5, 1.5 if not week else 0.42, 0.42 if not week else 1.5)
        add(c["fire"], inside(one) * (0.5 + 0.4 * kick))
        add(c["moon"], inside(two) * (0.4 + 0.3 * kick))
        add(c["holy"], inside(np.maximum(one, two)) * 1.2)


def render(f, rgb):
    s, c, g, k = f.state, f.colour, f.state["at"], f.knob
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["notes"].clear(), s["cross"].clear()
        s["part"] = 0.0
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    s["go"] += beats * way * alive
    s["kick"] = 1.0 if ear.beat else s["kick"] * np.exp(-beats / 0.4)
    s["fish"].move(beats * alive * (0.12 + 0.7 * s["kick"]))
    n = int(s["go"])
    s["land"] += ((0.2 + 0.2 * ((n + np.array([0, 3, 1, 2])) % 4 + (n // 4 % 2))) - s["land"]) * (1 - np.exp(-beats / 0.12))

    begun = float(np.clip((sc.opened - 32) / 4, 0, 1)) if not sc.drops else 1.0  # eight bars of void first
    calm = begun * min(1.0, sc.calm / 4) if sc.since > 8 else 0.0
    calm = max(calm, f.pad["part the sea"].held)
    storm = sc.since < 32
    # --- the days
    if begun and calm < 1:
        if storm:
            which, week = 5, sc.drops > 1
        else:
            scene = max(0, sc.opened // 32 - 1)
            which, week = scene % 6, scene // 6 % 2
        opening = float(np.clip(sc.since - 3.5, 0, 1))  # the split has the first bar to itself
        day(f, rgb, s, which, week, k["world"] * alive * begun * (1 - calm) * opening * (1.1 if storm else 0.8))
    # --- the parted sea
    s["part"] = s["part"] + beats if calm > 0 else 0.0
    if calm > 0:
        road = 0.08 + 0.75 * min(1.0, s["part"] / 16)
        swell = -0.1 + 0.2 * np.sin(2.5 * g.z + 0.7 * s["go"]) + 0.5 * np.exp(-np.square((np.abs(g.x) - road) / 0.25))
        wet = np.clip((swell - g.y) * 12, 0, 1) * (np.abs(g.x) > road)
        rgb += c["sea"] * (wet * calm * alive * 0.55)[:, None]
        foam = wet * (np.clip(1 - np.abs(np.abs(g.x) - road) / 0.12, 0, 1) + np.clip(1 - np.abs(swell - g.y) / 0.1, 0, 1))
        rgb += c["holy"] * (np.minimum(foam, 1) * calm * alive * 0.6)[:, None]

    rgb *= (1 - 0.55 * h.shine * (h.since < sc.span)) * sc.light
    # --- the cross: the backbeat's small one, and the two that split the void at a drop
    if sc.drop or f.pad["cross"].pressed:
        s["cross"] = [[0.0, 2, 3.0], [0.0, 5, 3.0]]
        s["notes"].clear()
    elif ear.snap and begun > 0.9 and sc.since > 4 and calm < 0.5:
        s["cross"] = s["cross"][-1:] + [[0.0, ORDER[(s["count"] + 3) % 8], 0.8]]
    for one in s["cross"]:
        one[0] += beats
        big = one[2] > 1
        long = 2.6 * min(1.0, 0.25 + one[0] / 0.5) if big else 0.8
        glow = np.clip((4.2 - one[0]) * 2, 0, 1) if big else 0.6 * np.exp(-one[0] / 0.35)
        ray = beams(s, one[1], long)
        tip = np.clip(1 - np.abs(s["reach"][:, one[1]] - long) / 0.35, 0, 1) if big else 1.0
        rgb += (c["gold"] * (ray * glow)[:, None] + c["holy"] * (ray * tip * glow)[:, None])
    s["cross"] = [one for one in s["cross"] if one[0] < (4.2 if one[2] > 1 else 1.5)]

    # --- the brass
    if h.note:
        s["count"] += 1
        s["notes"] = s["notes"][-3:] + [[0.0, ORDER[s["count"] % 8], h.pitch]]
    for one in s["notes"]:
        newest = one is s["notes"][-1]
        one[0] += beats * (0.35 if newest and h.on else 1.0)
        age, corner = one[0], one[1]
        hot, warm = np.exp(-age / 0.45), np.exp(-age / 0.8)
        if warm < 0.12:
            continue
        if begun < 1 or calm > 0.5:  # in the void, a cross
            shape = beams(s, corner, 0.45 + 2.0 * min(1.0, age / 0.3) * (0.55 + 0.45 * one[2]) * warm**0.4)
        else:  # on the earth, a block that falls down its post and stops dead
            drop = 1.5 * max(0.0, 1 - age / 0.22) ** 2
            size = 0.5 + 0.2 * one[2]
            shape = (s["foot"][:, corner] < size) * (np.abs(f.cube.xyz[:, 1] - s["corner_y"][corner] - drop) < size)
        tone = c["holy"] * (1.1 * hot) + c["gold"] * (0.7 * hot) + c["fire"] * (0.6 * warm * (1 - hot))
        rgb += (shape * k["brass"] * alive * sc.hero_light * f.size)[:, None] * tone
    np.minimum(rgb, 1.0, out=rgb)
