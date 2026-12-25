"""A building taken apart. The frame has twenty sockets, and a handful of heavy blocks that slide between them like
a sliding puzzle, always leaving holes, so it's never put back the way it was.

The bass is the machine doing the damage: each growl grabs one block, heats it from rust to white and stretches it.
Intro: two corner stones, then blocks arrive one at a time while a loose rivet walks the frame. Every drop is one
blow, white on black for a beat. The first shears the building along a slant and the top half falls off. The second is
a wrecking ball that starts on one post and swings through to the far side. The third runs backwards: the lower half
flies UP past a wedge coming down. When the beat only returns, two girders scissor shut. Between them the blocks are
stacked, sawn in two, pushed about by a sliding wall, and at the end hit by two solid crates that turn white where
they meet. Breakdowns are a survey: the building is only there where a thin tilted sheet cuts it, and a crane
carries a hollow crate past, while two posts across from each other, rust and slate, hold up what's left. With the beat still going but no chorus, everything leans on one post.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "01 - 01 - Broken Structures", "artist": "", "bpm": 170, "seconds": 132}
SWATCHES = {"slate": "#3f74b4", "shade": "#1b3150", "rust": "#dc3805", "hot": "#ff7a18", "chalk": "#ffe4c4"}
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
         "cols": np.array(cube.xyz.T, np.float32, order="C"), "kind": np.arange(BLOCKS) % 3, "clock": 0.0, "count": 0, "grab": 0, "sway": 0.0, "hang": 0.0, "shown": np.zeros(BLOCKS),
         "rage": False, "weight": 0.0, "low": 0.0, "up": 0.0, "hush": 0.0, "blow": 99.0, "act": 0, "rivets": Walkers(cube, 3)}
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


def crate(p, half):
    """Metres to a square box, all in 32 bits to be quick."""
    q = np.abs(p)
    return np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2]) - np.float32(half)


def reach(cols, spot):
    """How far each light is from a spot, square-on, so a fixed distance is a cube."""
    far = np.abs(cols[0] - np.float32(spot[0]))
    for i in (1, 2):
        np.maximum(far, np.abs(cols[i] - np.float32(spot[i])), out=far)
    return far


def blow(xyz, act, age):
    """The two solids of a drop, ``age`` beats after it lands. They stand still for the first beat."""
    u = max(0.0, age - 1) / 4
    if act == 0:  # sheared on a slant, and the top half falls off
        q = xyz + np.array([0, 3.6 * u * u, 0], np.float32)
        return inside(np.maximum(0.12 - turned(q, 0.6, 0.0, 0.6)[:, 1], q[:, 1] - 1.45)), None
    if act == 1:  # the ball, from one post through to the one opposite
        at = np.array([1.25 * np.cos(np.pi * u), 0.25 - 1.1 * np.sin(np.pi * u), 1.25 * np.cos(np.pi * u)])
        return inside(ball(xyz - at.astype(np.float32), 2.4 - 1.15 * min(1.0, 3 * u))), None
    if act == 2:  # the lower half goes up while a wedge comes down
        q = xyz - np.array([0, 3.6 * u * u, 0], np.float32)
        w = xyz + np.array([0, 3.6 * u * u, 0], np.float32)
        return (inside(np.maximum(turned(q, -0.9, 0.0, 0.6)[:, 1] + 0.45, -1.45 - q[:, 1])),
                inside(np.maximum(0.8 - turned(w, 0.7, 0.0, 0.7)[:, 1], w[:, 1] - 1.45)))
    lean, half = 0.95 * (1 - u), 0.36 * (1 - 0.8 * u)  # two girders scissor shut
    return inside(slab(turned(xyz, 0.5, 0.0, lean), half)), inside(slab(turned(xyz, 0.5, 0.0, -lean), half))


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
    # --- a drop, or the beat coming back after a long gap, is one blow ---
    fired = f.pad["collapse"].pressed
    back = s.drops > 0 and st["low"] > 16 and ear.drive > 0.6 and (ear.beat or ear.kick) and s.togo > 8
    st["up"] = st["up"] + beats if ear.drive > 0.6 else 0.0
    st["low"] = 0.0 if st["up"] > 2 or st["blow"] < 1 else st["low"] + beats * (ear.drive <= 0.6)
    st["blow"] = 99.0 if f.discontinuity else min(99.0, st["blow"] + beats)
    if s.drop or fired or (back and s.since > 20):
        st["blow"], st["act"] = 0.0, (s.drops - 1) % 4 if s.drop else 3
        st["heat"][:] = 1.0
    age = st["blow"]
    st["weight"] += (ear.drive - st["weight"]) * (1 - np.exp(-beats / 6))
    if f.discontinuity:
        st["rage"], st["low"], st["weight"] = False, 0.0, ear.drive
    if s.drops:  # the deck gives the wait for the next chorus away. Without one it's all in the beat
        st["rage"] = age < 12 or st["weight"] > (0.42 if st["rage"] else 0.6) and s.togo > 90
    else:
        st["rage"] = age < 12 or s.storm > 0.5
    raging = st["rage"]
    second = s.drops > 0 and s.drops % 2 == 0  # every other drop runs backwards
    floating = f.pad["hang"].held or (not raging and s.drops > 0 and st["weight"] < (0.6 if st["hang"] > 0.5 else 0.45))
    st["hang"] += (floating - st["hang"]) * (1 - np.exp(-beats / 2))
    hang = st["hang"]
    part = s.scene % 4 if raging else -1
    if raging:  # each drop tells it in another order
        part = ((0, 1, 2, 3), (3, 2, 4, 0), (2, 0, 3, 4), (4, 3, 1, 2))[(s.drops - 1) % 4][part]
    if s.drop or fired:
        stack(st, -1 if second else 1)
        st["heat"][:] = 1.0
        st["count"] = 0

    # --- moving the blocks: on the beat, or slowly by itself when there isn't one ---
    st["clock"] += beats
    st["sway"] += beats
    leaning = not raging and s.drops > 0 and hang < 0.5
    tick = ear.beat and (s.drive > 0.3 or leaning)
    if not tick and st["clock"] > (4 if hang > 0.5 or not raging else 1.6):
        tick = True
    live = BLOCKS if raging else 6 if hang > 0.3 else min(7, 2 + int(st["sway"] // 5)) if not s.drops else 5
    if raging and part == 1:
        live = 5
    elif raging and part == 4:
        live = 7
    if tick or s.drop:
        n, st["clock"] = st["count"], 0.0
        st["count"] += 1
        flip = -1.0 if second else 1.0
        if part == 0 or (raging and s.since < 8 and part != 2):  # fall for eight, stack for eight
            fall = -flip if n // 8 % 2 == 0 else flip
            how = np.array([0.0, fall, 0.0]), (6 if n % 8 < 4 else 3)
        elif part == 2:  # everything slides to one side, a new side every two bars
            how = np.array([(1, 0, 0.0), (0, 0, 1.0), (-1, 0, 0.0), (0, 0, -1.0)][n // 8 % 4]), 5
        elif leaning:  # everything leans on one post, a new one every four bars
            how = np.array([(1, 0.1, 1.0), (-1, 0.1, 1.0), (-1, 0.1, -1.0), (1, 0.1, -1.0)][n // 16 % 4]), 2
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
    wall = (1.6 if raging else 0.9) * alive * k["slate"] * quiet
    held = np.zeros(f.cube.n, np.float32)
    ends = np.zeros(f.cube.n, np.float32)
    mass = np.zeros(f.cube.n, np.float32)
    for b in range(BLOCKS):
        if st["shown"][b] < 0.03:
            continue
        place = centre[b].copy()
        if hang > 0.02:
            place[1] += hang * 0.28 * np.sin(st["sway"] * np.pi / 8 + 1.7 * b)
        whole = reach(st["cols"], place)
        near = np.flatnonzero(whole < 0.76)  # only the lights this block can touch
        d = whole[near]
        mine = b == st["grab"]
        half = 0.40 + (0.30 * h.level * s.hero_light if mine and h.on else 0.0)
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
        mass[near] = np.maximum(mass[near], fill * st["shown"][b])
        ends[near] = np.maximum(ends[near], rim * st["shown"][b] * max(st["heat"][b], 0.7 * (st["go"][b] < 1)))
        if hang > 0.02:  # the cable it hangs on
            x, y, z = st["cols"]
            line = np.flatnonzero((np.abs(x - place[0]) < 0.05) & (np.abs(z - place[2]) < 0.05) & (y > place[1] + half) & (y % 0.3 < 0.07))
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

    if hang > 0.02:  # the survey: hollow blocks only show where a thin tilted sheet is passing
        sheet = np.abs(turned(xyz, 0.05 * st["sway"], 0.0, 0.5)[:, 1] - 1.35 * np.sin(st["sway"] * np.pi / 16))
        rgb[np.flatnonzero(sheet > 0.42)] *= 1 - 0.94 * hang
        rgb[np.flatnonzero(sheet < 0.03)] = c["chalk"] * (0.55 * hang * alive * quiet)
    if part == 2:  # a wall slides across and shoves them, white where it goes through one
        n = max(0, st["count"] - 1)
        way = np.array([(1, 0, 0.0), (0, 0, 1.0), (-1, 0, 0.0), (0, 0, -1.0)][n // 8 % 4], np.float32)
        push = np.abs(xyz @ way + 1.5 - 3.0 * min(1.0, (n % 8 + min(1.0, st["clock"])) / 7)) < 0.24
        both = push & (mass > 0.3)
        rgb[push] = (c["slate"] if not second else c["rust"]) * (1.1 * alive * quiet)
        rgb[both] = c["chalk"] * (alive * quiet)
    if part == 4:  # two solid crates going opposite ways, white where they meet
        turn = st["sway"] * np.pi / 16
        one, two = (crate(turned(xyz, 0.5 * w, 0.5, 0.35, (0.85 * np.cos(w), 0.7 * np.sin(2 * w), 0.85 * np.sin(w))), 0.98) < 0
                    for w in (turn, 2.2 - turn))
        rgb *= 0.55
        rgb[one] = c["rust"] * (1.15 * alive * quiet)
        rgb[two] = c["slate"] * (1.25 * alive * quiet)
        rgb[one & two] = c["chalk"] * alive
    if sawn:
        rgb *= (np.abs(cut) > 0.13)[:, None]
        rgb += c["hot"] * (skin(cut, 0.05) * (0.45 + 0.55 * ear.thump) * alive)[:, None]
    crane = 1.0 if part == 1 else hang * (not sawn)
    if crane > 0.3:  # the crane: walls with a crate-shaped hole carried through them
        g = st["at"]
        swing = st["sway"] * np.pi / 16
        hung = crate(turned(xyz, 0.7 * swing, 0.5, 0.3, (1.15 * np.sin(swing), 0.9 * np.cos(2 * swing), 1.15 * np.cos(swing))), 0.72)
        walls = np.where(g.quarter % 2 == 0, g.post, (g.up < 0.08) & ~g.post)
        if hang < 0.98:
            rgb += c["shade"] * (walls * wall * (1 - hang))[:, None]
        rgb[np.flatnonzero(hung < 0)] = 0
        rgb[np.flatnonzero(np.abs(hung) < 0.07)] = c["hot"] * ((0.6 + 0.4 * ear.thump) * alive * quiet * crane)
        if s.drops > 2 and part != 1:  # later on there's a second one, on the other side
            other = crate(turned(xyz, -0.7 * swing, 0.3, 0.6, (-1.15 * np.sin(swing), -0.8 * np.cos(2 * swing), -1.15 * np.cos(swing))), 0.6)
            rgb[np.flatnonzero(np.abs(other) < 0.07)] = c["slate"] * (1.2 * alive * quiet * crane)
    # Loose rivets walking the frame, a step on each kick, when there's no chorus to drown them
    if not raging:
        dots = st["rivets"]
        dots.move(beats * (0.08 + 0.5 * ear.thump))
        count = 1 if not s.drops else 3
        for at in dots.at[:count]:
            rgb[np.flatnonzero(reach(st["cols"], at) < 0.11)] = c["chalk"] * alive
    # A gap in the music is a gap in the building
    gone = s.drops > 0 and not raging and f.audio.level < 0.36
    st["hush"] += (gone - st["hush"]) * (1 - np.exp(-f.dt / (0.15 if gone else 0.04)))
    rgb *= s.light * (1 - 0.75 * st["hush"])
    if hang > 0.02:  # the props: what's left stands on one post, and a new one rises across from it to take the load
        g, y = st["at"], st["cols"][1]
        turn, rise = divmod(st["sway"] / 8, 1.0)
        level = -1.3 + 2.7 * min(1.0, rise * 4)  # two beats to go up
        new, old = int(turn) % 4, int(turn - 1) % 4
        steady = hang * max(0.6, alive) * s.light * (1 - 0.3 * st["hush"])
        for q, hue, bright in ((0, c["rust"], 1.25), (2, c["slate"], 0.9)):
            up = np.flatnonzero(g.post & (g.quarter == (new + q) % 4) & (y < level))
            down = np.flatnonzero(g.post & (g.quarter == (old + q) % 4) & (y >= level))
            rgb[up] = rgb[up] * (1 - hang) + hue * (bright * steady)
            rgb[down] = rgb[down] * (1 - hang) + hue * (bright * steady)
            load = up[np.abs(y[up] - 1.15 * np.sin(st["sway"] * np.pi / 8 + q)) < 0.16]
            rgb[load] = c["chalk"] * steady  # the weight, riding up and down it

    # --- the blow: white on black for a beat, then it moves off and cools ---
    if age < 5:
        a, b = blow(xyz, st["act"], age)
        cool = float(np.clip((age - 0.9) / 0.4, 0, 1))
        late = float(np.clip((age - 2.5) / 1.0, 0, 1))
        rgb *= float(np.clip((age - 1.8) / 0.8, 0, 1))  # the blocks come back once it has moved off
        hue = c["chalk"] * (1 - cool) + (c["hot"] * (1 - late) + c["rust"] * late) * cool
        white = a * (mass > 0.3) if b is None else a * b  # where it goes through something it's white hot
        if b is not None:
            rgb *= (1 - b)[:, None]
            rgb += (c["hot"] * (1 - cool) + c["slate"] * cool * 1.2) * b[:, None]
        rgb *= (1 - a)[:, None]
        rgb += hue * a[:, None]
        rgb += (c["chalk"] - rgb) * white[:, None]

    # --- the hang pad: a whole floor swings on the hook, over whatever is playing ---
    if f.pad["hang"].held:
        swing = st["sway"] * np.pi / 8
        floor = np.abs(turned(xyz, 0.35 * swing, 0.0, 0.42)[:, 1] - 0.55 * np.sin(swing))
        rgb[np.flatnonzero(floor < 0.34)] = 0
        rgb[np.flatnonzero(floor < 0.26)] = c["slate"] * 1.5
        rgb[np.flatnonzero(np.abs(floor - 0.23) < 0.03)] = c["chalk"]

    # --- the machine: the block it has hold of, rust to white with the growl ---
    power = h.level * h.shine * alive * k["heat"] * s.hero_light * st["shown"][st["grab"]] * (age >= 1) * (1 - st["hush"])
    white = np.clip(1.2 - 2.2 * h.since / s.span, 0.15, 1)
    lit = np.flatnonzero(held)
    grip = held[lit]
    rgb[lit] *= (1 - grip * min(1.0, power))[:, None]
    rgb[lit] += (c["hot"] * (1 - white) + c["chalk"] * white) * (grip * power * 1.15)[:, None]
    f.light("collapse", c["hot"], 0.3 + 0.7 * ear.thump)
