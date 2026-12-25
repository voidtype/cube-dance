"""A building taken apart. The frame has twenty sockets, and a handful of heavy blocks that slide between them like
a sliding puzzle, always leaving holes, so it's never put back the way it was.

The bass is the machine doing the damage: each growl grabs one block, heats it from rust to white and stretches it.
Intro: two corner stones, then blocks arrive one at a time. Breakdown: the blocks go hollow and hang on
cables, swaying, while the crane carries a tilted crate past. First drop: the charge goes off and the storeys fall, a level a beat, into a pile that is then stacked again.
Then a crane swings a tilted crate that bites a hole out of the walls, everything slides to one side, and a saw cut
splits what's left into slate below and rust above. The second drop runs it backwards: rubble flies UP,
mostly rust by now, and the saw comes first. Later drops keep swapping the order and the direction.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "01 - 01 - Broken Structures", "artist": "", "bpm": 170, "seconds": 132}
SWATCHES = {"slate": "#3d6694", "shade": "#1b3150", "rust": "#c93205", "hot": "#ff7a18", "chalk": "#ffe4c4"}
KNOBS = {"heat": Knob(1.0, 0.2, 1.5), "slate": Knob(1.0, 0.2, 1.5)}
PADS = {"collapse": Pad("fire", "hot"), "hang": Pad("hold", "slate")}
BLOCKS = 12


def setup(cube):
    corner = np.asarray(cube.corner_xyz, np.float32)
    mids, ways = [], [[] for _ in range(20)]
    for a in range(8):
        for d in (1, 2, 4):
            if a < a ^ d:
                k = 8 + len(mids)
                mids.append((corner[a] + corner[a ^ d]) / 2)
                for c in (a, a ^ d):
                    ways[c].append(k)
                    ways[k].append(c)
    s = {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "ways": ways,
         "socket": np.concatenate((corner, np.array(mids, np.float32))), "xyz": np.array(cube.xyz, np.float32),
         "cols": np.array(cube.xyz.T, np.float32, order="C"), "kind": np.arange(BLOCKS) % 3, "clock": 0.0, "count": 0, "grab": 0, "sway": 0.0, "hang": 0.0, "shown": np.zeros(BLOCKS)}
    stack(s, 0)
    return s


def stack(s, up):
    """Every block at the top (1), the bottom (-1) or scattered (0), ready to go."""
    order = np.argsort(-up * s["socket"][:, 1] + 0.01 * np.arange(20) % 0.07, kind="stable")
    if up == 0:  # two corner stones, as far apart as they can be, then the rest
        order = np.array([7, 0, 13, 5, 2, 18, 9, 3, 15, 6, 11, 19])
    s["home"] = order[:BLOCKS].copy()
    s["was"] = s["home"].copy()
    s["go"], s["land"], s["heat"] = np.ones(BLOCKS), np.zeros(BLOCKS), np.zeros(BLOCKS)
    s["scar"] = np.zeros(20)


def reach(cols, spot):
    """How far each light is from a spot, square-on, so a fixed distance is a cube."""
    far = np.abs(cols[0] - np.float32(spot[0]))
    for i in (1, 2):
        np.maximum(far, np.abs(cols[i] - np.float32(spot[i])), out=far)
    return far


def shift(s, pull, count, live, rng):
    """Slide up to ``count`` blocks one socket, the way ``pull`` (metres) points. None wanders."""
    full = set(s["home"][:live].tolist())
    moved = 0
    for b in rng.permutation(live):
        here = int(s["home"][b])
        free = [w for w in s["ways"][here] if w not in full]
        if s["go"][b] < 1 or not free:
            continue
        if pull is None:
            to = free[int(rng.integers(len(free)))]
        else:
            gain = [float((s["socket"][w] - s["socket"][here]) @ pull) for w in free]
            to = free[int(np.argmax(gain))]
            if max(gain) < 0.1:
                continue
        full.discard(here)
        full.add(to)
        s["was"][b], s["home"][b], s["go"][b], s["scar"][here] = here, to, 0.0, 1.0
        moved += 1
        if moved >= count:
            break
    return moved


def render(f, rgb):
    st, c, k, rng = f.state, f.colour, f.knob, f.cube.rng
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        stack(st, 0)
    alive = min(1.0, 0.15 + 2.5 * f.energy)
    second = s.drops > 0 and s.drops % 2 == 0  # every other drop runs backwards
    raging = s.storm > 0.4
    floating = f.pad["hang"].held or (not raging and s.drops > 0 and s.calm > 3)
    st["hang"] += (floating - st["hang"]) * (1 - np.exp(-beats / 2))
    hang = st["hang"]
    part = s.scene % 4 if raging else -1
    if raging:  # each drop tells it in another order
        part = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 1, 3, 0), (0, 3, 1, 2))[(s.drops - 1) % 4][part]
    if s.drop or f.pad["collapse"].pressed:
        stack(st, -1 if second else 1)
        st["heat"][:] = 1.0
        st["count"] = 0

    # --- moving the blocks: on the beat, or slowly by itself when there isn't one ---
    st["clock"] += beats
    st["sway"] += beats
    tick = ear.beat and s.drive > 0.3
    if not tick and st["clock"] > (4 if hang > 0.5 or not raging else 1.6):
        tick = True
    live = BLOCKS if raging else 6 if hang > 0.3 else min(7, 2 + int(st["sway"] // 5)) if not s.drops else 5
    if raging and part == 1:
        live = 5
    if tick or s.drop:
        n, st["clock"] = st["count"], 0.0
        st["count"] += 1
        flip = -1.0 if second else 1.0
        if part == 0 or (raging and s.since < 8 and part != 2):  # fall for eight, stack for eight
            fall = -flip if n // 8 % 2 == 0 else flip
            how = np.array([0.0, fall, 0.0]), (6 if n % 8 < 4 else 3)
        elif part == 2:  # everything slides to one side, a new side every two bars
            how = np.array([(1, 0, 0.0), (0, 0, 1.0), (-1, 0, 0.0), (0, 0, -1.0)][n // 8 % 4]), 5
        else:
            how = None, 3 if raging else 1
        if shift(st, how[0], how[1], live, rng) < 2 and raging:
            shift(st, None, 3, live, rng)  # settled, so something gives way
    before = st["go"].copy()
    st["go"] = np.minimum(1.0, st["go"] + beats / (0.6 if raging else 1.5))
    st["land"] *= np.exp(-beats / 0.5)
    st["land"][(before < 1) & (st["go"] >= 1)] = 1.0
    st["scar"] *= np.exp(-beats / 0.7)
    st["heat"] *= np.exp(-beats / 0.8)
    st["shown"] += ((np.arange(BLOCKS) < live) - st["shown"]) * (1 - np.exp(-beats / 0.3))
    if h.note:  # the next growl grabs the block furthest from the last one
        spots = st["socket"][st["home"][:live]]
        far = np.linalg.norm(spots - st["socket"][st["home"][st["grab"] % live]], axis=1)
        st["grab"] = int(np.argmax(far + rng.random(live)))
    st["grab"] %= live

    # --- the saw cut, tilted, in the scene that has one ---
    sawn = part == 3
    if sawn:
        cut = turned(xyz, 0.12 * st["sway"], 0.45, 0.0)[:, 1] - 0.75 * np.sin(st["sway"] * np.pi / 16)
    ease = st["go"] ** 3 if raging else st["go"] ** 2 * (3 - 2 * st["go"])
    centre = st["socket"][st["was"]] * (1 - ease)[:, None] + st["socket"][st["home"]] * ease[:, None]
    quiet = 1.0 - (0.5 if raging else 0.35) * h.shine
    wall = (1.25 if raging else 0.9) * alive * k["slate"] * quiet
    held = np.zeros(f.cube.n, np.float32)
    ends = np.zeros(f.cube.n, np.float32)
    for b in range(BLOCKS):
        if st["shown"][b] < 0.03:
            continue
        place = centre[b].copy()
        if hang > 0.02:
            place[1] += hang * 0.28 * np.sin(st["sway"] * np.pi / 8 + 1.7 * b)
        whole = reach(st["cols"], place)
        near = np.flatnonzero(whole < 0.68)  # only the lights this block can touch
        d = whole[near]
        mine = b == st["grab"]
        half = 0.40 + (0.22 * h.level * s.hero_light if mine and h.on else 0.0)
        solid = inside(d - half, 0.02)
        rim = solid * (d > half - 0.10)
        # Three kinds of masonry, so you can see it's in the wrong order
        kind = st["kind"][b]
        fill = solid if kind == 0 else solid * (d % 0.2 < 0.12) if kind == 1 else solid * (0.12 + 0.88 * (d > 0.20))
        fill = fill * (1 - hang) + rim * hang
        rusty = (kind == 2) != second
        tone = (c["rust"] if rusty else c["slate"]) * (1.0 if b % 2 else 0.7)
        glow = fill * (wall * st["shown"][b] * (0.75 + 0.6 * st["land"][b]))
        if sawn:
            tone = np.where((cut[near] > 0)[:, None], c["rust"], c["slate"])
        rgb[near] += tone * glow[:, None]
        ends[near] = np.maximum(ends[near], rim * st["shown"][b] * max(st["heat"][b], 0.7 * (st["go"][b] < 1)))
        if hang > 0.02:  # the cable it hangs on
            x, y, z = st["cols"]
            line = np.flatnonzero((np.abs(x - place[0]) < 0.05) & (np.abs(z - place[2]) < 0.05) & (y > place[1] + half))
            rgb[line] += c["rust"] * (hang * st["shown"][b] * 0.45 * alive)
        if mine:
            held[near] = solid * (0.45 + 0.55 * (d % 0.16 < 0.05 + 0.11 * h.level))
    lit = np.flatnonzero(ends > 0.01)
    rgb[lit] += c["hot"] * (ends[lit] * alive * quiet)[:, None]
    # the torn socket a block just left
    for i in np.flatnonzero(st["scar"] > 0.08):
        d = np.abs(reach(st["cols"], st["socket"][i]) - 0.42)
        near = np.flatnonzero(d < 0.05)
        rgb[near] += c["rust"] * (skin(d[near], 0.05) * st["scar"][i] * alive)[:, None]

    if sawn:
        rgb *= (np.abs(cut) > 0.13)[:, None]
        rgb += c["hot"] * (skin(cut, 0.05) * (0.45 + 0.55 * ear.thump) * alive)[:, None]
    crane = 1.0 if part == 1 else hang * (not sawn)
    if crane > 0.3:  # the crane: walls with a crate-shaped hole carried through them
        g = st["at"]
        swing = st["sway"] * np.pi / 16
        crate = box(turned(xyz, 0.7 * swing, 0.5, 0.3, (1.15 * np.sin(swing), 0.9 * np.cos(2 * swing), 1.15 * np.cos(swing))),
                    0.72, 0.72, 0.72)
        walls = np.where(g.quarter % 2 == 0, g.post, (g.up < 0.08) & ~g.post)
        if hang < 0.98:
            rgb += c["shade"] * (walls * wall * (1 - hang))[:, None]
        rgb *= (crate > 0)[:, None]
        rgb += c["hot"] * (skin(crate, 0.09) * (0.6 + 0.4 * ear.thump) * alive * quiet * crane)[:, None]
    rgb *= s.light

    # --- the machine: the block it has hold of, rust to white with the growl ---
    power = h.level * h.shine * alive * k["heat"] * s.hero_light * st["shown"][st["grab"]]
    white = np.clip(1.2 - 2.2 * h.since / s.span, 0.15, 1)
    lit = np.flatnonzero(held)
    grip = held[lit]
    rgb[lit] *= (1 - grip * min(1.0, power))[:, None]
    rgb[lit] += (c["hot"] * (1 - white) + c["chalk"] * white) * (grip * power * 1.15)[:, None]
    f.light("collapse", c["hot"], 0.3 + 0.7 * ear.thump)
