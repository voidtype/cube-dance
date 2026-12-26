"""Two eclipses, seen down the cube's long diagonal, where its outline is a ring of six edges.

You see the hidden thing only by the light it blocks. 1) First contact: a gold sun sits on one side and a
black moon with a thin violet rim creeps over it, beat by beat, until a sliver is left. 2) Baily's beads,
the hero: each note is sunlight through a valley on the moon's edge, a white-hot bead on the ring, placed
by its pitch. Under them the shadow itself crosses the land, a leaning
black gap between a slab of day and one of dusk, a step a beat. 3) Totality: one breath of black with a last
speck of sun, then the ring stands whole round a black disc with one entire edge white hot, and the
moon eats it back to that diamond. After it two arcs race round from diamond to diamond. Kicks throw
corona streamers off the ring; later it breaks into beads and the discs orbit each other. 4) The second
eclipse is the moon's: the breakdown floats a copper shadow, then a white moon is bitten away, and the
drop is a copper ring with two white edges and a turquoise eye. Two globes, one gold, one violet, burn
blood red only where they overlap; sunbeam and shadow sweep the frame back to back. 5) The third drop is
both eclipses at once: half a gold ring, half a copper one, white where the two orbits share an edge.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
CROWD_TURN = 2  # its best side faces the crowd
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
            "beads": [], "kick": 0.0, "side": 0, "slide": 0.0, "shadow": -0.75, "drift": 0.0, "hop": 0, "raging": False}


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


def totality(rgb, views, hop, n, b, c):
    """The first two beats of a drop: a still, stark figure, then the moon takes it back to its diamond."""
    v = views[hop % 4]
    left = 0.52 if b < 1 else 0.52 - 0.40 * np.floor((b - 1) * 4 + 1) / 4  # bitten back in four steps
    if n == 1:  # gold all round, one whole edge white
        d = gap(v["turn"], 0.5)
        stone = bar(d, 0.085, 0.004)
        add(rgb, v["ring"] * bar(d, left, 0.004) * (1 - stone), c["sun"])
        add(rgb, v["ring"] * stone, c["diamond"])
    elif n == 2:  # copper, two white edges facing each other, and an eye that looks out of one corner
        d = gap(v["turn"] * 2 % 1, 1 / 3) / 2
        stone = bar(d, 0.085, 0.004)
        add(rgb, v["ring"] * bar(d, left / 2 + 0.02, 0.004) * (1 - stone), c["copper"])
        add(rgb, v["ring"] * stone, c["diamond"])
        add(rgb, ~v["near"] * bar(-v["in"], -0.62 if b < 1 else -0.8, 0.01), c["ozone"])
    else:  # two orbits, half of each, white hot where they share an edge
        o = views[(hop + 2) % 4]
        both = v["ring"] * o["ring"]
        add(rgb, both, c["diamond"])
        add(rgb, v["ring"] * (1 - both) * bar(gap(v["turn"], 0.0), left / 2, 0.004), c["sun"])
        add(rgb, o["ring"] * (1 - both) * bar(gap(o["turn"], 0.5), left / 2, 0.004), c["copper"])


def umbra(rgb, axes, yaw, at, day, dusk):
    """The moon's shadow crossing the ground: a leaning black gap, a slab of day ahead of it, one of dusk behind."""
    x, y, z = axes
    lean = x * np.float32(0.8 * np.cos(yaw)) + y * np.float32(0.6) + z * np.float32(0.8 * np.sin(yaw)) - np.float32(at)
    add(rgb, bar(np.abs(lean - np.float32(0.50)), 0.29), day)
    if dusk is not None:
        add(rgb, bar(np.abs(lean + np.float32(0.41)), 0.20), dusk)


def discs(v, angle, apart, size):
    """Sun and moon as discs across this view: the uncovered crescent, and the moon's rim."""
    cu, cv = np.cos(angle), np.sin(angle)
    sun = np.hypot(v["u"] - 1.15 * cu, v["v"] - 1.15 * cv) - size
    # the moon comes in from across the disc
    moon = np.hypot(v["u"] - (1.15 - apart) * cu, v["v"] - (1.15 - apart) * cv) - size * 1.03
    return inside(np.maximum(sun, -moon), 0.02), skin(moon, 0.08)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"].clear()
        st["kick"], st["raging"] = 0.0, False
    alive = min(1.0, 4 * f.energy)
    beat = float(f.audio.beat) % 1.0
    if ear.beat:
        st["kick"], st["side"] = 1.0, st["side"] + 1
    st["kick"] *= np.exp(-beats / 0.33)
    st["drift"] += beats
    kick, side = st["kick"], st["side"]
    lunar = s.drops >= 2
    scene = int(s.scene) % 4
    late = s.drops >= 3 or lunar and s.scene >= 4  # both eclipses run together
    # A verse with a beat sits near 0.55: that's an approach, not a totality
    st["raging"] = raging = s.drops > 0 and s.storm > (0.65 if st["raging"] else 0.8)
    calm = s.calm > 3 and not raging

    # which diagonal we look down
    if raging:
        hop = side // 4 if scene == 1 else scene + s.drops
    else:
        hop = s.drops + (side // 64 if s.drops else 0)
    view = st["views"][hop % 4]
    seat = (0.25 + 0.5 * (side % 2) + (side // 4) / 6) % 1  # contacts swap sides, then step on an edge

    if raging and s.since < 2:
        totality(rgb, st["views"], hop, min(s.drops, 3), s.since, c)
    elif raging:
        p = alive * (0.75 + 0.25 * s.storm)
        arc, stone = (c["copper"], c["ozone"]) if lunar else (c["sun"], c["diamond"])
        other = st["views"][(hop + 2) % 4]
        if scene != 2:  # two whole edges stay lit, a bitten arc that steps on every four beats
            held = view["ring"] * bar(gap(view["turn"], (0.25 + (side // 4) / 6) % 1), 1 / 6, 0.004)
            add(rgb, held * (0.6 + 0.3 * kick) * p, arc)
            # and one whole edge across from it, so every side of the cube has something solid
            far = view["ring"] * bar(gap(view["turn"], (0.25 + (side // 4) / 6 + 7 / 12) % 1), 0.083, 0.004)
            add(rgb, far * (0.7 + 0.3 * kick) * p, c["ozone" if lunar else "limb"])
        if scene == 2:  # the ring breaks into beads, and every other valley opens on each beat
            cell = (view["turn"] * 12 + 0.5 * (side % 2)) % 1
            add(rgb, view["ring"] * (np.abs(cell - 0.5) < 0.17) * (0.35 + 0.65 * kick) * p, arc)
            add(rgb, view["ring"] * bar(gap(view["turn"], seat), 0.05) * kick * p, stone)
            if late:  # and a gold arc runs through them on the other orbit
                diamond_ring(rgb, other, seat, beat, 0.16, c["diamond"], c["sun"], p)
        elif scene == 3 and lunar:  # sunbeam and shadow, back to back, step round the frame
            t = (side + 1 - (1 - beat) ** 4) * np.pi / 8
            x, y, z = st["axes"]
            to = np.array([np.cos(t), 0.5 * np.sin(t * 0.5), np.sin(t)], np.float32)
            to /= np.linalg.norm(to)
            along = x * to[0] + y * to[1] + z * to[2]
            off = np.sqrt(np.maximum(x * x + y * y + z * z - along * along, 0))
            cone = off - np.float32(0.42 + 0.22 * kick) * np.abs(along)
            add(rgb, inside(cone) * (along > 0) * (0.6 + 0.4 * kick) * p, c["sun"])
            add(rgb, inside(cone) * (along < 0) * (0.6 + 0.4 * kick) * p, c["copper"])
            add(rgb, skin(cone, 0.07) * (along < 0) * p, c["ozone"])
            if late:
                diamond_ring(rgb, view, seat, beat, 0.10, c["diamond"], c["limb"], p)
        elif scene == 3:  # the discs circle each other, the crescent wheels round
            spin = st["drift"] * np.pi / 8
            crescent, rim = discs(view, spin, 0.75 + 0.55 * np.cos(st["drift"] * np.pi / 4), 1.25)
            add(rgb, crescent * (0.55 + 0.45 * kick) * p, arc)
            add(rgb, rim * 0.8 * p, c["limb"])
            diamond_ring(rgb, view, seat, beat, 0.10, stone, stone, 0.8 * p)
        elif scene == 0 or late or not lunar:
            diamond_ring(rgb, view, seat, beat, 0.22 if scene != 1 or not lunar else 0.07, stone, arc, p)
            if late and scene == 0:
                diamond_ring(rgb, other, (seat + 0.5) % 1, beat, 0.16, c["diamond"], c["sun"], p)
        if lunar and (scene == 1 or scene == 0 and not late):  # two globes, blood red where one shades the other
            t = st["drift"] * np.pi / 8
            to = np.array([np.cos(t), 0.55 * np.sin(2 * t), np.sin(t)], np.float32)
            one, two = globe_at(st["axes"], to, 1.55), globe_at(st["axes"], to[::-1], 1.55)
            both = np.maximum(one, two)
            add(rgb, inside(both) * (0.45 + 0.55 * kick) * p, c["copper"])
            if scene == 1:  # now you see whose shadows they are
                add(rgb, skin(one, 0.12 if late else 0.22) * (two > 0) * p, c["sun"])
                add(rgb, skin(two, 0.12 if late else 0.22) * (one > 0) * p, c["limb"])
            else:
                add(rgb, skin(both, 0.07) * 0.8 * p, c["ozone"])
        if not lunar or late and scene == 0:
            # corona: streamers off the ring, into one face of the disc and then the other
            lean = view["near"] == bool(side % 2)
            streak = (view["in"] > 0) * lean * bar(view["in"], 0.75 * kick, 0.04)
            add(rgb, streak * (0.3 + 0.7 * kick) * p, c["flame"])
    elif calm:
        # The moon's own eclipse: a great shadow floats through, its light the colour of every dusk
        t = st["drift"] * np.pi / 32
        at = np.array([1.5 * np.cos(t), 1.1 * np.sin(0.7 * t), 1.5 * np.sin(t)], np.float32)
        globe = globe_at(st["axes"], at, 1.35)
        shade = globe_at(st["axes"], at * 0.25, 1.45 + 0.2 * np.sin(t * 2))
        breath = 0.7 + 0.3 * np.sin(st["drift"] * np.pi / 8)
        add(rgb, inside(np.maximum(globe, -shade)) * 0.7 * breath * alive, c["sun" if s.drops >= 3 else "copper"])
        add(rgb, skin(globe, 0.10) * 0.8 * alive, c["limb" if s.drops >= 3 else "ozone"])
        # and its edge leans over the land below, day on one side and dusk on the other
        yaw = np.pi / 4 + 0.35 * np.sin(t) + np.pi / 2 * (s.drops % 4)
        umbra(rgb, st["axes"], yaw, 0.75 * np.sin(st["drift"] * np.pi / 16), c["diamond"] * 0.75 * alive,
              c["limb" if s.drops >= 3 else "ozone"] * 0.6 * alive)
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
        moon = s.drops == 1
        crescent, rim = discs(view, angle, 0.14 + 2.3 * st["slide"], 1.05 if moon else 1.2)
        if not s.drops and s.opened < 16:
            rim = rim * 0  # at first there's only a sun, and nothing to believe in
        # before the second drop it's a white moon that goes, into a turquoise dusk
        add(rgb, crescent * (0.3 + 0.35 * kick if moon else 0.5 + 0.5 * kick) * alive, c["diamond" if moon else "sun"])
        add(rgb, rim * (0.45 + 0.4 * kick) * alive, c["ozone" if moon else "limb"])
        if s.opened > 60 or s.drops:  # the shadow takes a step on every beat, then comes back from the next corner
            p = (0.6 + 0.3 * kick) * alive
            goal = 0.75 - 1.5 * abs(side % 16 / 8 - 1)
            st["shadow"] += (goal - st["shadow"]) * (1 - np.exp(-beats / 0.12))
            umbra(rgb, st["axes"], np.pi / 4 + np.pi / 2 * (side // 16 % 4), st["shadow"], c["diamond" if s.drops else "sun"] * p,
                  c["ozone" if s.drops else "limb"] * p if s.togo < 32 or s.drops else None)
        if s.opened > 60 or s.drops:  # nearly there: a stone tries to catch on the last sliver
            d = gap(view["turn"], angle / (2 * np.pi) % 1)
            add(rgb, view["ring"] * bar(d, 0.035) * kick * (1 - st["slide"]) * alive, c["diamond"])

    # everything steps back for the beads, except the two beats that belong to the drop
    rgb *= s.light * (1 - (0.0 if raging and s.since < 2 else 0.45) * h.shine)
    if s.togo < 1.5 and s.since > 19 and not getattr(s, "_looped", False):  # a held breath: only a speck where the diamond will burst
        rgb *= 0
        v = st["views"][(s.drops + 1) % 4]
        add(rgb, v["ring"] * bar(gap(v["turn"], 2 / 3 if s.drops == 1 else 0.5), 0.004 + 0.02 * s.togo), c["diamond"])
    if h.note:  # the pitch says where on the ring. Each bead rolls off the other way from the last
        n = st["hop"] = st["hop"] + 1
        st["beads"] = st["beads"][-4:] + [[0.0, h.pitch * 5 / 6 % 1, hop % 4, 1 if n % 2 else -1]]
    for bead in st["beads"]:
        bead[0] += beats
        live = np.exp(-max(0.0, bead[0] - 0.15) / 0.55)
        if live < 0.03:
            continue
        v = st["views"][bead[2]]
        d = gap(v["turn"], bead[1])
        add(rgb, v["ring"] * bar(d, 0.012 + 0.034 * live) * live * s.hero_light, c["diamond"])
        ahead = gap(v["turn"], (bead[1] + bead[3] * (0.05 + 0.13 * bead[0])) % 1)
        add(rgb, v["ring"] * bar(ahead, 0.014, 0.006) * min(1.0, 1.6 * live) * s.hero_light,
            c["ozone"] if lunar or calm else c["limb"])
    np.clip(rgb, 0, 1, out=rgb)
