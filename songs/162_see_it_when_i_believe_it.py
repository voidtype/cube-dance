"""Two eclipses, seen down the cube's long diagonal, where its outline is a ring of six edges.

You see the hidden thing only by the light it blocks. 1) First contact: a gold sun sits on one side and a
black moon with a thin violet rim creeps over it, beat by beat, until a sliver is left. 2) Baily's beads,
the hero: each note is sunlight through a valley on the moon's edge, a white-hot bead on the ring, placed
by its pitch. 3) Totality, the first drop: a diamond flares on the ring and two arcs race from it round
the black disc, meet on the far side and flare the next diamond there. Kicks throw corona streamers off
the ring into the dark. Later the ring jumps to other diagonals, breaks into beads, and the discs orbit.
4) The second eclipse is the moon's: the breakdown floats a copper shadow with a thin turquoise edge, and
the second drop is two great globes lit blood red only where they overlap, inside the diamond ring. In
the end the gold ring and the copper ring run at once, on two diagonals.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "See It When I Believe It", "artist": "Mat Zo", "bpm": 125, "seconds": 449}
SWATCHES = {"sun": "#ff8400", "diamond": "#fff0dc", "limb": "#5a2cff", "flame": "#f0123c",
            "copper": "#e62a06", "ozone": "#12e0c8"}
VIEWS = ((1, 1, 1), (-1, 1, 1), (-1, 1, -1), (1, 1, -1))  # the four long diagonals


def setup(cube):
    views = []
    for d in VIEWS:
        d = np.array(d, np.float32) / np.sqrt(3)
        u = np.cross(d, (0, 1, 0))
        u /= np.linalg.norm(u)
        v = np.cross(u, d)
        w, a, b = cube.xyz @ d, cube.xyz @ u, cube.xyz @ v
        views.append({
            "u": a.astype(np.float32), "v": b.astype(np.float32),
            "turn": (np.arctan2(b, a) / (2 * np.pi) % 1).astype(np.float32),
            "ring": (np.abs(w) < 0.86).astype(np.float32),       # the six edges of the outline
            "in": np.clip((np.abs(w) - 0.86) / 1.4, 0, 1).astype(np.float32),  # from the ring to the disc's centre
            "near": w > 0,
        })
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "views": views, "axes": [np.array(a, np.float32) for a in cube.xyz.T],
            "beads": [], "kick": 0.0, "side": 0, "slide": 0.0, "drift": 0.0, "hop": 0, "flare": 0.0}


def gap(turn, at):
    """How far round the ring, 0 to 0.5."""
    d = np.abs(turn - np.float32(at))  # both are 0 to 1
    return np.minimum(d, 1 - d)


def globe_at(axes, at, r):
    x, y, z = (a - np.float32(b) for a, b in zip(axes, at))
    return np.sqrt(x * x + y * y + z * z) - np.float32(r)


def bar(d, half, soft=0.012):
    return np.clip((np.float32(half) - d) * np.float32(1 / soft), 0, 1)


def add(rgb, mask, colour):
    on = np.flatnonzero(mask > 0.004)
    rgb[on] += mask[on, None].astype(np.float32) * colour


def diamond_ring(rgb, v, seat, beat, tail, stone, arc, power):
    """A stone flares at the seat, then two arcs run from it and meet opposite as the beat ends."""
    d = gap(v["turn"], seat)
    head = 0.5 * beat
    behind = head - d
    run = v["ring"] * (behind > 0) * np.clip(1 - behind / tail, 0, 1)
    add(rgb, run * power, arc)
    flare = (1 - beat) ** 2
    add(rgb, v["ring"] * bar(d, 0.02 + 0.035 * flare) * flare * power, stone)
    # the stone's rays reach into the disc
    add(rgb, (v["in"] > 0) * bar(d, 0.05) * bar(v["in"], 0.35 * flare, 0.05) * flare * power, stone)


def discs(v, angle, apart, size):
    """Sun and moon as discs across this view: the uncovered crescent, and the moon's rim."""
    cu, cv = np.cos(angle), np.sin(angle)
    sun = np.hypot(v["u"] - 1.15 * cu, v["v"] - 1.15 * cv) - size
    # the moon comes in from across the disc
    moon = np.hypot(v["u"] - (1.15 - apart) * cu, v["v"] - (1.15 - apart) * cv) - size * 1.03
    return inside(np.maximum(sun, -moon), 0.02), skin(moon, 0.05)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"].clear()
        st["kick"] = st["flare"] = 0.0
    alive = min(1.0, 4 * f.energy)
    beat = float(f.audio.beat) % 1.0
    if ear.beat:
        st["kick"], st["side"] = 1.0, st["side"] + 1
    st["kick"] *= np.exp(-beats / 0.33)
    st["drift"] += beats
    st["flare"] = 1.0 if s.drop else st["flare"] * np.exp(-beats / 1.6)
    kick, side = st["kick"], st["side"]
    lunar = s.drops >= 2
    scene = int(s.scene) % 4
    raging = s.storm > 0.5 and s.drops > 0
    calm = s.calm > 3 and not raging

    # which diagonal we look down
    if raging:
        hop = side // 4 if scene == 1 else scene + s.drops
    else:
        hop = s.drops + (side // 64 if s.drops else 0)
    view = st["views"][hop % 4]
    seat = (0.25 + 0.5 * (side % 2) + (side // 4) / 6) % 1  # contacts swap sides, then step on an edge

    if raging:
        p = alive * (0.75 + 0.25 * s.storm)
        arc, stone = (c["copper"], c["ozone"]) if lunar else (c["sun"], c["diamond"])
        if scene == 2:  # the ring breaks into beads, and every other valley opens on each beat
            cell = (view["turn"] * 12 + 0.5 * (side % 2)) % 1
            add(rgb, view["ring"] * (np.abs(cell - 0.5) < 0.17) * (0.35 + 0.65 * kick) * p, arc)
            add(rgb, view["ring"] * bar(gap(view["turn"], seat), 0.05) * kick * p, stone)
        elif scene == 3 and not lunar:  # the discs circle each other, the crescent wheels round
            spin = st["drift"] * np.pi / 8
            crescent, rim = discs(view, spin, 0.75 + 0.55 * np.cos(st["drift"] * np.pi / 4), 1.25)
            add(rgb, crescent * (0.55 + 0.45 * kick) * p, arc)
            add(rgb, rim * 0.8 * p, c["limb"])
            diamond_ring(rgb, view, seat, beat, 0.10, stone, stone, 0.8 * p)
        else:
            diamond_ring(rgb, view, seat, beat, 0.22, stone, arc, p)
        if lunar and scene != 2:  # two globes, blood red only where one shades the other
            t = st["drift"] * np.pi / 8
            to = np.array([np.cos(t), 0.55 * np.sin(2 * t), np.sin(t)], np.float32)
            both = np.maximum(globe_at(st["axes"], to, 1.55), globe_at(st["axes"], to[::-1], 1.55))
            add(rgb, inside(both) * (0.35 + 0.5 * kick) * p, c["copper"])
            add(rgb, skin(both, 0.05) * 0.8 * p, c["ozone"])
        if s.drops >= 3:  # both eclipses at once
            diamond_ring(rgb, st["views"][(hop + 2) % 4], (seat + 0.5) % 1, beat, 0.14, c["diamond"], c["sun"], p)
        # corona: streamers off the ring, into one face of the disc and then the other
        lean = view["near"] == bool(side % 2)
        streak = (view["in"] > 0) * lean * bar(view["in"], 0.75 * kick, 0.04)
        add(rgb, streak * (0.3 + 0.7 * kick) * p, c["flame"])
        # the drop itself: the whole outline burns once round a black disc
        if st["flare"] > 0.02:
            add(rgb, view["ring"] * bar(gap(view["turn"], seat), 0.52 * min(1.0, 1.4 * st["flare"]))
                * st["flare"], arc)
    elif calm:
        # The moon's own eclipse: a great shadow floats through, its light the colour of every dusk
        t = st["drift"] * np.pi / 32
        at = np.array([1.5 * np.cos(t), 1.1 * np.sin(0.7 * t), 1.5 * np.sin(t)], np.float32)
        globe = globe_at(st["axes"], at, 1.35)
        shade = globe_at(st["axes"], at * 0.25, 1.45 + 0.2 * np.sin(t * 2))
        breath = 0.7 + 0.3 * np.sin(st["drift"] * np.pi / 8)
        add(rgb, inside(np.maximum(globe, -shade)) * 0.55 * breath * alive, c["copper"])
        add(rgb, skin(globe, 0.06) * 0.7 * alive, c["ozone"])
    else:
        # The approach. Each beat the moon takes a step, then waits.
        if s.togo < 90:
            goal = np.clip(s.togo / 64, 0, 1)
        elif s.drops:
            goal = 0.5 + 0.5 * np.cos(side * np.pi / 32)
        else:
            goal = 1 - np.clip(s.opened / 120, 0, 1)
        st["slide"] += (goal - st["slide"]) * (1 - np.exp(-beats / 0.15))
        angle = np.pi / 2 + (side // 16) * np.pi / 3
        crescent, rim = discs(view, angle, 0.14 + 2.3 * st["slide"], 1.2)
        add(rgb, crescent * (0.5 + 0.5 * kick) * alive, c["sun"])
        add(rgb, rim * (0.45 + 0.4 * kick) * alive, c["limb"])
        if s.opened > 60 or s.drops:  # nearly there: a stone tries to catch on the last sliver
            d = gap(view["turn"], angle / (2 * np.pi) % 1)
            add(rgb, view["ring"] * bar(d, 0.035) * kick * (1 - st["slide"]) * alive, c["diamond"])

    # everything steps back for the beads
    rgb *= s.light * (1 - 0.45 * h.shine)
    if h.note:
        n = st["hop"] = st["hop"] + 1
        st["beads"] = st["beads"][-4:] + [[0.0, (h.pitch * 5 / 6 + (n % 3) / 3) % 1, hop % 4]]
    for bead in st["beads"]:
        bead[0] += beats
        live = np.exp(-max(0.0, bead[0] - 0.15) / 0.55)
        if live < 0.03:
            continue
        v = st["views"][bead[2]]
        d = gap(v["turn"], bead[1])
        add(rgb, v["ring"] * bar(d, 0.012 + 0.034 * live) * live * s.hero_light, c["diamond"])
        add(rgb, v["ring"] * bar(np.abs(d - 0.05 - 0.05 * bead[0]), 0.008) * 0.8 * live * s.hero_light,
            c["ozone"] if lunar or calm else c["limb"])
    np.clip(rgb, 0, 1, out=rgb)
