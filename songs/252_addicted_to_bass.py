"""Acid handcuffs. Two steel cuffs, each a square loop of ratchet teeth, slide over the frame.

The ratchet: in the intro one open cuff bites shut a tooth per kick, then a second joins it.
The lock: two loops on neighbouring faces share exactly one edge, and that edge burns acid.
The key: the acid stab is a cold key, bow, thin shaft and three bits, on one edge at a time.
Each note throws it to another edge, and in the drop it's
rammed into the lock, then out to the bare edge opposite, flipping ends as it goes.
In the breakdown the cuffs hang open as thin tilted hoops, with a few links of chain between.
After the first drop they're only felt: two unseen sheets, lit cold where they cross.
The build: loose acid teeth run round two loops and stack up, one a beat, against the edge
that is about to blow, while the held stab twists the key every other beat.
First drop: both cuffs slam shut as solid acid bars with the key in the bare edge opposite, then
the teeth are cut into them and they slide off and lock somewhere else every bar. Later they
break into links that run against each other, then fly through each other.
Second drop: two thick sheets, acid and rust, smash together white where they cross and shrink a
notch per kick. Still chained they're thrown about, in turn they snap like jaws, a third joins.
Every other beat the shackle clicks: the two opposite edges where the sheets cross most lock solid,
one acid, one rust. In the second build a solid rust lock walks from post to post every four bars.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Addicted To Bass - Valentino Khan Remix", "artist": "Farrago, Amelie Lens, Valentino Khan",
        "bpm": 145.0, "seconds": 242}
SWATCHES = {"steel": "#ff7a68", "gun": "#b80010", "acid": "#ff1a08", "key": "#ffd8d0", "rust": "#ff3a12"}
KNOBS = {"key": Knob(1.0, 0, 1.5), "cuffs": Knob(1.0, 0.2, 1.5)}
PADS = {"lock": Pad("fire", "acid"), "key": Pad("hold", "key")}
TEETH = 24  # round one cuff, six to a side


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    loop = []
    for a in range(3):  # how far round a square loop, 0-1, equal steps along its sides
        u, v = p[:, (a + 1) % 3], p[:, (a + 2) % 3]
        side = np.abs(u) >= np.abs(v)
        q = np.where(side, np.where(u > 0, v, 4 - v), np.where(v > 0, 2 - u, 6 + u))
        loop.append((q / 8 % 1.0).astype(np.float32))
    keys = {}
    for i in range(8):
        for bit in (1, 2, 4):
            led, d = cube.route(i, i ^ bit)
            shape = np.where(d < 0.17, 1.0, np.where(d < 0.62, 0.3, 0.0))
            for b in (0.64, 0.78, 0.92):
                shape[(d > b) & (d < b + 0.075)] = 1.0
            keys[i, bit] = led, shape.astype(np.float32)[:, None]
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "p": p, "loop": loop, "keys": keys, "at": at,
            "corner": [tuple(np.sign(c).astype(int)) for c in cube.corner_xyz],
            "count": 0, "phase": 0.0, "hit": 0.0, "flash": 0.0, "clock": 0.0, "lurch": 0.0, "turn": 0.0,
            "end": 0, "bit": 1, "glow": 0.0, "throw": 0, "beat": 0.0, "tense": False, "stack": 0, "loose": 0.0, "burst": 0.0,
            "shackle": (0, 1, 1, 1), "brand": (0, 1, 1, 1)}


def cuff(st, axis, where, shut=1.0, hinge=0.0, half=0.25, gap=0.3):
    """A square ring of teeth round one axis. ``where`` -1 to 1 slides it, ``shut`` closes the jaw."""
    u = (st["loop"][axis] - hinge + 0.5) % 1.0 - 0.5  # hinge in the middle, both arms grow from it
    on = np.abs(st["p"][:, axis] - where) < half
    teeth = (st["loop"][axis] * TEETH + st["phase"]) % 1.0 > gap
    return (on & teeth & (np.abs(u) <= shut / 2)).astype(np.float32)


def locked(st, a, sa, b, sb):
    """The edge two cuffs share, and where it sits round each of them."""
    on = (np.abs(st["p"][:, a] - sa) < 0.25) & (np.abs(st["p"][:, b] - sb) < 0.25)
    hinge = []
    for axis, other, sign in ((a, b, sb), (b, a, sa)):
        first = other == (axis + 1) % 3
        hinge.append((0.0 if sign > 0 else 0.5) if first else (0.25 if sign > 0 else 0.75))
    return on.astype(np.float32), hinge


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(count=0, phase=0.0, hit=0.0, flash=0.0, glow=0.0, beat=0.0, tense=False, stack=0, loose=0.0, burst=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats * way
    st["beat"] += beats
    if ear.beat and s.since > 0.5:  # the drop is a beat already
        st["count"] += 1
        st["beat"], st["hit"] = 0.0, 1.0
        st["lurch"] += way
    st["hit"] *= np.exp(-beats / 0.3)
    st["flash"] *= np.exp(-beats / 0.8)
    st["burst"] *= np.exp(-beats / 0.8)
    st["turn"] += (st["lurch"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    st["phase"] = st["turn"] * 0.5 + 0.31 * ear.air * s.drive
    # A build is a stab that never lets go. A breakdown has gaps in it.
    tense = h.held > (0.45 if st["tense"] else 0.7)
    if tense and not st["tense"] and (st["loose"] > 16):
        st["stack"] = 0  # a short breath in a long build doesn't undo it
    elif ear.beat:
        st["stack"] += 1
    st["tense"] = tense
    st["loose"] = 0.0 if tense else st["loose"] + beats
    if s.drop:
        st["stack"], st["loose"] = 0, 99.0
        st["count"], st["flash"], st["beat"], st["hit"] = 0, 1.0, 0.0, 1.0
    if f.pad["lock"].pressed:
        st["flash"] = st["burst"] = 1.0
        st["brand"] = None  # picked below, then it stays put while it burns
    n, tick = st["count"], min(st["beat"], 1.0)
    steel, acid, gun = c["steel"], c["acid"], c["gun"]
    level = alive * (0.62 + 0.38 * st["hit"]) * f.knob["cuffs"]
    lock_edge = None
    raging = s.storm > 0.5 and s.drops > 0
    slam = raging and s.since < 1  # the first beat of a drop
    if slam:
        level = alive * f.knob["cuffs"]

    if raging and (s.drops == 1 or s.scene % 2 == 1):
        # Locked on two faces. In turn, one cuff slides off to the far face each bar
        a = s.scene % 3
        b = (a + 1) % 3
        bar, step = n // 4, n % 4
        A, B = 1 - 2 * ((bar + 1) // 2 % 2), 1 - 2 * (bar // 2 % 2)
        edge, (ha, hb) = locked(st, a, A, b, B)
        go, pa, pb = 0.0, A, B
        shut = shut_too = 0.83 if slam else 1.0  # clicks home on the second beat
        gap = 0.0 if slam or n % 32 == 0 else 0.3  # solid bars for one beat, then the teeth are cut
        act = s.scene % 4 if s.drops == 1 else -1
        if act < 0:  # the jaws: open a tooth at a time and snap, later against each other
            shut = shut_too = (1.0, 0.75, 0.5, 0.25)[step]
            if s.scene % 4 == 3:
                shut_too = (0.5, 0.25, 1.0, 0.75)[step]
        elif act < 2:
            go = np.clip((tick - 0.1) / 0.8, 0, 1) ** 2 if step == 3 else 0.0
            pa, pb = (A * (1 - 2 * go), B) if bar % 2 == 0 else (A, B * (1 - 2 * go))
        elif act == 3:  # both at once, through each other and back
            go = np.clip((tick - 0.1) / 0.8, 0, 1) ** 2 if step % 2 else 0.0
            far = go if step < 2 else 1 - go
            far = 1.0 if step == 2 else far
            pa, pb = A * (1 - 2 * far), B * (1 - 2 * far)
            go = max(go, float(step >= 2))
        # The backbeat pries one jaw off the hinge, alternating by phrase.
        if not slam:
            if n // 8 % 2:
                shut *= 1 - 0.56 * ear.crack
            else:
                shut_too *= 1 - 0.56 * ear.crack
        one, two = cuff(st, a, pa, shut, ha, gap=gap), cuff(st, b, pb, shut_too, hb, gap=gap)
        if act == 2 and n % 32:  # broken into links that run round against each other
            run = (n + min(1.0, tick * 3)) / 16
            one *= ((st["loop"][a] - ha - run) * 4 % 1.0 < 0.6)
            two *= ((st["loop"][b] - hb + run) * 4 % 1.0 < 0.6)
        for ring, axis, hinge, tone in ((one, a, ha, steel), (two, b, hb, gun if s.drops == 1 else c["rust"])):
            # Acid runs out of the lock into the teeth on each side of it, further on a kick
            far = np.abs((st["loop"][axis] - hinge + 0.5) % 1.0 - 0.5)
            wet = (far < (1.0 if slam else 0.08 + 0.19 * ear.rumble + 0.16 * ear.thump)).astype(np.float32)[:, None]
            rgb += (ring * level)[:, None] * (tone * (1 - wet) + acid * wet)
        on = max(st["flash"], 0.3 + 0.7 * st["hit"] if step == 0 else 0.45 + 0.4 * st["hit"]) * (go == 0)
        rgb *= 1 - edge[:, None] * (go == 0)
        if act == 3:
            rgb += (one * two * (go > 0) * alive)[:, None] * acid
        rgb += (edge * on * alive)[:, None] * acid
        lock_edge = (a, A, b, B)
    elif raging:
        # Chained together and thrown about, lit where they cut the frame, acid where they cross
        t = st["turn"] * 0.39
        tilt = 0.75 + 0.3 * np.sin(t * 0.7) + 0.33 * ear.crack
        thick = 0.23 + (0.19, 0.13, 0.06)[int(s.since)] if s.since < 3 else 0.26
        one = inside(slab(turned(f.cube.xyz, t, tilt, 0.3), thick))
        two = inside(slab(turned(f.cube.xyz, t + 0.5, tilt + np.pi / 2, 0.3), thick))
        cross = one * two
        rgb += (one * (1 - two) * level)[:, None] * (acid if slam else steel)
        rgb += (two * (1 - one) * level)[:, None] * c["rust"]
        if s.scene % 4 == 2:  # the third one, thrown the other way
            three = inside(slab(turned(f.cube.xyz, 1 - t, 0.4, 1.2), 0.17))
            cross = np.maximum(cross, three * np.maximum(one, two))
            rgb += (three * level)[:, None] * gun * 1.3
        rgb *= 1 - cross[:, None]
        rgb += (cross * alive)[:, None] * (c["key"] if slam else acid)
        if ear.beat and n % 2 == 0:  # the shackle clicks round the two edges where they cross most
            pairs = [(a, 1, (a + 1) % 3, B) for a in range(3) for B in (1, -1)]
            pairs = [q for q in pairs if (q[0], q[3]) != (st["shackle"][0], st["shackle"][1] * st["shackle"][3])]
            best = max(pairs, key=lambda q: float(cross @ locked(st, *q)[0]))
            up = 1 if n % 4 == 0 else -1  # and swaps which end is acid
            st["shackle"] = (best[0], up, best[2], best[3] * up)
        if not slam:
            a, A, b, B = st["shackle"]
            for sign, tone in ((1, acid), (-1, c["rust"])):
                edge = locked(st, a, A * sign, b, B * sign)[0][:, None]
                rgb *= 1 - edge
                rgb += edge * tone * alive * (0.6 + 0.4 * st["hit"])
    elif s.drive > 0.4 and not tense:
        # The ratchet: a tooth or two per kick, then it clicks and starts again on another face
        act, k = n // 16, n % 16
        a, side = (1, 0, 2)[act % 3], (-1, 1)[act // 3 % 2]
        shut = min(1.0, (k + 1) / 12)
        done = k >= 12
        one = cuff(st, a, side, shut, 0.25 * (act % 4) + 0.125, gap=0.3)
        rgb += (one * level)[:, None] * (steel if not done else steel * 0.5 + acid * 0.5 * st["hit"])
        if n >= 32 or s.drops:  # the second cuff slides along the frame towards the first
            b = (a + 1) % 3
            two = cuff(st, b, 1 - 2 * np.clip((k + min(1, tick * 3)) / 14, 0, 1), half=0.2, gap=0.0)
            rgb += (two * level)[:, None] * gun * 1.3
    elif tense:
        # The build: loose teeth run round two loops and stack up against the edge about to blow
        a, A, b, B = 0, 1, 1, 1
        if s.drops % 2:  # the long one: the lock walks round the four posts
            a, b = 2, 0
            A, B = ((1, -1), (1, 1), (-1, 1), (-1, -1))[st["stack"] // 16 % 4]
        edge, hinges = locked(st, a, A, b, B)
        full = 3 + int(7.5 * (1 - np.exp(-st["stack"] / 45)))  # never quite done, however long it takes
        for axis, side, hinge, tone in ((a, A, hinges[0], steel), (b, B, hinges[1], gun * 1.4)):
            u = np.abs((st["loop"][axis] - hinge + 0.5) % 1.0 - 0.5) * TEETH
            on = (np.abs(st["p"][:, axis] - side) < 0.25) & (u % 1.0 > 0.3)
            rgb += (on & (u < full)).astype(np.float32)[:, None] * tone * 0.55 * level
            at = 12 - np.floor((12 - full) * min(1.0, tick * 1.15))  # home as the beat lands
            rgb += (on & (u >= at - 1) & (u < at + 0.3)).astype(np.float32)[:, None] * acid * alive
        if s.drops % 2:  # and the post it has reached is one solid rust bar, a taste of what's coming
            rgb *= 1 - edge[:, None]
            rgb += (edge * level * 0.8)[:, None] * c["rust"]
    elif s.drops:
        # Two sheets nobody can see, only their rims, and cold light where they cross
        t = st["clock"] * 0.05
        one = slab(turned(f.cube.xyz, t, 0.7 + 0.4 * np.sin(t * 1.3), 0.2), 0.3)
        two = slab(turned(f.cube.xyz, 1 - t * 0.7, 1.9 + 0.4 * np.sin(t), 0.5), 0.3)
        rim = np.maximum(inside(np.abs(one) - 0.06), inside(np.abs(two) - 0.06))
        both = inside(np.maximum(one, two))
        rgb += (rim * (1 - both) * alive * 0.7)[:, None] * gun
        rgb += (both * alive * (0.6 + 0.4 * h.level))[:, None] * c["key"]
    else:
        # Hanging open: two thin hoops that swing, and links of chain down the frame between them
        t = st["clock"] * 0.045
        for k, tone in ((0, steel), (1, gun * 1.4)):
            q = turned(f.cube.xyz, t * (1 - 2 * k) + k, 0.65 + 0.5 * np.sin(t * 1.3 + 2 * k), 0.4 * k)
            hoop = inside(slab(q, 0.13)) * (0.55 + 0.45 * np.sin(6.28 * t + 3 * k))
            rgb += (hoop * alive * 0.85)[:, None] * tone
        p, y = st["p"], st["p"][:, 1]
        side = int(st["clock"] // 16) % 4
        post = (np.sign(p[:, 0]) == (1, 1, -1, -1)[side]) & (np.sign(p[:, 2]) == (1, -1, -1, 1)[side]) & st["at"].post
        link = (y * 2.5 - st["clock"] * 0.25) % 1.0 < 0.4
        rgb += (post & link).astype(np.float32)[:, None] * acid * 0.55 * alive
    if not raging and st["flash"] > 0.02:  # the lock pad outside a drop
        edge, _ = locked(st, 0, 1, 1, 1)
        rgb *= 1 - (edge * st["flash"])[:, None]
        rgb += (edge * st["flash"])[:, None] * acid
    rgb *= (1 - 0.45 * h.shine * (0.0 if slam else 0.6 if raging else 1.0)) * s.light

    # The key. Each note turns it: into the lock in a drop, on to the next edge otherwise
    twist = tense and not raging and ear.beat and st["stack"] % 2 == 0 and h.since > s.span
    if h.note or twist or s.drop:
        if s.drop:
            st["throw"] = 0
        st["glow"] = 1.0
        if lock_edge:
            a, A, b, B = lock_edge
            st["throw"] = (st["throw"] + 1) % 4  # the lock, the free edge opposite, then both the other way up
            sign = 1 if st["throw"] % 2 == 0 else -1
            ends = [i for i, q in enumerate(st["corner"]) if q[a] == A * sign and q[b] == B * sign]
            st["end"] = ends[st["throw"] // 2]
            st["bit"] = ends[0] ^ ends[1]
        else:
            st["end"] ^= st["bit"]
            turn = 1 if h.pitch > 0.5 else 2
            st["bit"] = (1, 2, 4)[((1, 2, 4).index(st["bit"]) + turn) % 3]
    hold = 0.55 * h.level if h.on else 0.0
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.45), hold, 1.0 if f.pad["key"].held else 0.0)
    led, shape = st["keys"][st["end"], st["bit"]]
    bright = min(1.0, st["glow"] * f.knob["key"]) * s.hero_light * alive
    rgb[led] = rgb[led] * (1 - bright) + shape * c["key"] * bright

    if st["brand"] is None:
        st["brand"] = lock_edge or (st["shackle"] if raging else (0, 1, 1, 1))
    if st["burst"] > 0.02:  # the pad: a lock and the edge opposite burn, white-hot first, over anything
        a, A, b, B = st["brand"]
        edge = np.maximum(locked(st, a, A, b, B)[0], locked(st, a, -A, b, -B)[0])[:, None] * st["burst"] ** 0.5
        hot = max(0.0, 2 * st["burst"] - 1)
        rgb *= 1 - edge
        rgb += edge * (acid * (1 - hot) + c["key"] * hot)
