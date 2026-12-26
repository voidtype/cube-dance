"""The chemist who dozed off by the fire, dreamed of a snake biting its tail, and woke with the ring.

Six ember dots drift and jig in the dark, and any two that meet on an edge hold hands for a moment.
Before a drop they link up into a chain that wriggles from one side of the truss to the other like a
snake, smoke-blue with a gold eye, chasing a spark it never catches. At the drop it bites: six edges
of the cube snap into the hexagon that hides in every cube, gold and hard, with every second bond
double and the doubles trading places on the beat. It tips over onto a new pair of corners every two bars.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers, skin, turned

API = 1
SONG = {"title": "IMANU & The Glitch Mob - Dream Sequence", "artist": "", "bpm": 135.0, "seconds": 215}
SWATCHES = {"ember": "#ff3c0a", "smoke": "#2f62c4", "gold": "#ff9808", "eye": "#fff0b8"}
KNOBS = {"ring": Knob(1.0, 0.2, 1.4), "wriggle": Knob(1.0, 0.0, 2.0)}
PADS = {"bite": Pad("fire", "gold")}


def setup(cube):
    size = np.abs(cube.xyz)
    order = np.sort(size, axis=1)
    rings = []
    for c in range(4):  # the six edges that touch neither end of a diagonal make a hexagon
        path = [c ^ 4, c ^ 6, c ^ 2, c ^ 3, c ^ 1, c ^ 5]
        loop = np.full(cube.n, -1.0, np.float32)
        for i in range(6):
            idx, along = cube.route(path[i], path[(i + 1) % 6])
            loop[idx] = (i + np.clip(along, 0, 0.999)) % 6
        on = np.flatnonzero(loop >= 0)
        rings.append((on, loop[on], path))
    return {
        "hero": Hero("lead", 300, 1500), "score": Score(), "rings": rings,
        "heart": order[:, 1] > 1.2,                       # the two strips nearest the outside
        "face": np.where(size.argmax(axis=1) == 0, 1.0, np.where(size.argmax(axis=1) == 1, np.where(size[:, 0] > 0.95, -1.0, 1.0), -1.0)),
        "dots": Walkers(cube, 6), "hop": 0.0, "note": 0, "atoms": np.zeros(6), "chain": 0.0,
        "path": [1, 3, 7, 5, 4, 6], "gone": 2.0, "wave": 0.0, "whirl": 0.0, "bite": 99.0, "flip": 0,
        "tip": 0, "swap": 0.0, "roll": 0.0,
    }


def snake(f, st, rgb, much, tail, spark):
    """The chain on its way: beads, links that swing from side to side, an eye, and what it's after."""
    c, path = f.colour, st["path"]
    for i in range(len(path) - 1):
        if not -0.6 < st["gone"] - i < tail + 1:
            continue
        idx, along = f.cube.route(path[i], path[i + 1])
        behind = st["gone"] - i - along
        near = (behind > -0.5) & (behind < tail)
        idx, behind = idx[near], behind[near]
        side = np.sin(6.283 * (behind * 1.1 + st["wave"]))
        swing = (np.abs(side) < 0.25) | (side * st["face"][idx] > 0)
        bead = np.abs(behind % 0.48 - 0.24) < 0.085
        fade = np.clip(1.15 - behind / tail, 0, 1) * (behind > 0) * much
        link = c["smoke"] * (0.9 * swing * ~bead * fade)[:, None] + c["ember"] * (bead * fade)[:, None]
        link[np.abs(behind - 0.02) < 0.085] = c["gold"] * much * 1.2
        link[np.abs(behind + spark) < 0.05] = c["eye"] * much * 0.8
        rgb[idx] += link


def crawl(f, st, edges):
    st["gone"] += edges
    path = st["path"]
    while st["gone"] > len(path) - 2.5:  # always knows the next corner or two
        here, was = path[-1], path[-2]
        turns = [here ^ d for d in (4, 2, 1) if here ^ d != was]
        path.append(int(turns[int(f.cube.rng.integers(2))]))
    while len(path) > 7:
        path.pop(0)
        st["gone"] -= 1


def ring(st, rgb, which, light, tone, keep=None):
    on, loop, _ = st["rings"][which]
    value = light(loop, st["heart"][on])
    rgb[on] += tone * value[:, None]


def render(f, rgb):
    st, c, k, h = f.state, f.colour, f.knob, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(bite=99.0, hop=0.0, chain=0.0)
        st["atoms"][:] = 0
    if s.drop or f.pad["bite"].pressed:
        st["bite"], st["tip"] = 0.0, st["tip"] + 1
    st["bite"] = min(99.0, st["bite"] + beats)
    if h.note:
        st["note"] += 1
        st["hop"] = 1.0
        st["atoms"][st["note"] * 5 % 6] = 1.0
    st["hop"] *= np.exp(-beats / 0.35)
    st["atoms"] *= np.exp(-beats / 0.55)
    st["wave"] -= beats * 0.5 * k["wriggle"]
    big = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) if st["bite"] > 16 else 1.0
    dream = 1 - big

    # --- asleep: dots, then a chain ---------------------------------------------
    linking = s.togo < 40 or ear.lift > 0 or s.calm > 40 or (s.drops == 0 and s.opened >= 32)
    st["chain"] += ((linking and big < 0.5) - st["chain"]) * (1 - np.exp(-beats / 2.0))
    chain = st["chain"]
    if dream > 0.02:
        loose = dream * (1 - chain) * alive
        dots = st["dots"]
        dots.move((0.055 + 0.03 * np.sin(np.arange(6) * 2.1 + st["wave"])) * beats * (1 + 7 * st["hop"]))
        if loose > 0.02:
            glow = 0.80 + 0.25 * np.sin(6.283 * (0.31 * np.arange(6) - st["wave"])) + 0.6 * st["hop"]
            ends = dots.start ^ np.array([4, 2, 1])[dots.axis]
            low, high = np.minimum(dots.start, ends), np.maximum(dots.start, ends)
            place = np.where(dots.start < ends, dots.along, 1 - dots.along)
            size = 0.075 + 0.04 * st["hop"]  # half a dot, in edges
            for i in range(6):
                idx, along = f.cube.route(int(low[i]), int(high[i]))
                at = np.flatnonzero(np.abs(along - place[i]) < size)
                rgb[idx[at]] += c["ember"] * (glow[i] * loose * 1.2)
                for j in range(i):
                    if low[i] == low[j] and high[i] == high[j]:  # two on one edge hold hands
                        idx, along = f.cube.route(int(low[i]), int(high[i]))
                        a, b = sorted((place[i], place[j]))
                        rgb[idx] += c["gold"] * ((along > a) & (along < b) & st["heart"][idx]).astype(np.float32)[:, None] * 0.6 * loose
        held = dream * chain * alive
        crawl(f, st, beats * (0.20 + 0.16 * ear.lift + 0.25 * st["hop"]))
        if held > 0.02:
            snake(f, st, rgb, held * (0.85 + 0.35 * st["hop"]), 2.5, 0.42 - 0.22 * ear.lift)

    # --- awake: the ring --------------------------------------------------------
    if big > 0.02:
        if ear.beat:
            st["flip"] += 1
            if st["flip"] % 8 == 0:
                st["tip"] += 1
        st["swap"] += ((st["flip"] % 2) - st["swap"]) * (1 - np.exp(-beats / 0.08))
        st["whirl"] = (st["whirl"] + beats * (0.75 + 0.5 * ear.rumble)) % 6
        scene = (0, 1, 2, 3)[s.scene % 4] if s.drops < 2 else (3, 2, 0, 1)[s.scene % 4]
        if st["bite"] < 4:
            scene = 0 if s.drops < 2 else 3
        which = st["tip"] % 4
        bite, swap, whirl = st["bite"], st["swap"], st["whirl"]
        level = big * k["ring"] * (0.62 + 0.38 * ear.rumble)
        shut = min(1.0, bite / 0.5)

        def bonds(loop, heart, turn=whirl, way=1):
            odd = (loop.astype(int) % 2) > 0
            double = np.where(odd, swap, 1 - swap)
            if bite < 1.5:
                double = np.ones_like(double)  # it lands with every bond full
            mid = np.abs(loop % 1 - 0.5) < 0.36  # atoms stand clear of the bonds
            body = np.where(heart, 0.62 + 0.38 * double, double) * mid
            run = (way * (loop - turn)) % 3
            hot = 1 + 0.9 * np.clip(1 - run / 0.5, 0, 1)
            drawn = np.abs((loop - 3) % 6 - 3) < 3.05 * shut  # both ways round from the bite
            return body * hot * drawn * level

        if scene == 0:
            ring(st, rgb, which, bonds, c["gold"])
        elif scene == 1:  # asleep again for a moment: the snake goes round and never lets go
            def body(loop, heart):
                behind = (whirl * 1.5 - loop) % 6
                bite_now = 0.75 - 0.6 * ear.thump
                side = np.sin(6.283 * (behind * 1.0 + st["wave"]))
                scale = np.abs(behind % 0.5 - 0.25) < 0.17
                return (behind < 6 - bite_now) * scale * np.where(side > 0, heart, ~heart | (np.abs(side) < 0.3)) * (1.1 - 0.12 * behind) * level * 1.3
            ring(st, rgb, which, body, c["smoke"] * 1.15)
            on, loop, _ = st["rings"][which]
            head = (whirl * 1.5 - loop) % 6 < 0.22
            rgb[on] = np.where(head[:, None], c["gold"] * big * 1.2, rgb[on])
        elif scene == 2:  # the model on his desk: a real hexagon, turning in the air
            st["roll"] += beats * 0.0625
            p = turned(f.cube.xyz, yaw=6.283 * st["roll"], pitch=1.571 + 0.35 * np.sin(6.283 * st["roll"] * 0.5))
            walls = np.stack([np.abs(p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)) for a in (0, np.pi / 3, 2 * np.pi / 3)])
            side = walls.argmax(axis=0)
            d = walls.max(axis=0) - (1.28 + 0.10 * ear.thump)
            lit = skin(d, 0.13)
            much = np.where(side == st["flip"] % 3, 1.25, 0.6)
            on = np.flatnonzero(lit > 0)
            rgb[on] += c["gold"] * (lit[on] * much[on] * level)[:, None]
        else:  # two rings that share two bonds, turning against each other
            ring(st, rgb, which, bonds, c["gold"])
            ring(st, rgb, (which + 2) % 4, lambda loop, heart: bonds(loop, ~heart, 6 - whirl, -1) * 0.85, c["smoke"])

        # atoms: six corners, struck by the lead
        if scene in (0, 3):
            for j, corner in enumerate(st["rings"][which][2]):
                here = f.cube.corner[corner]
                rgb[here] = c["ember"] * (0.55 * level * (shut > 0.9)) + c["eye"] * (st["atoms"][j] * big)

    rgb *= s.light
    if h.on and dream > 0.3 and s.hero_light > 0.02 and chain > 0.3:  # the spark is heard to the end
        i = min(int(st["gone"]), len(st["path"]) - 2)
        idx, along = f.cube.route(st["path"][i], st["path"][i + 1])
        rgb[idx] += c["eye"] * ((np.abs(along - st["gone"] % 1) < 0.075) * h.level * s.hero_light * dream * chain)[:, None]
    np.minimum(rgb, 1.0, out=rgb)
