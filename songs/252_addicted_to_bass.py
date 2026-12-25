"""Acid handcuffs. Two steel cuffs, each a square loop of ratchet teeth, slide over the frame.

The ratchet: in the intro one open cuff bites shut a tooth per kick, then a second joins it.
The lock: two loops on neighbouring faces share exactly one edge, and that edge burns acid.
The key: the acid stab is a cold key, bow, thin shaft and three bits, on one edge at a time.
Each note throws it to another edge, and in the drop it's
rammed into the lock, then out to the bare edge opposite, flipping ends as it goes.
In the breakdown the cuffs hang open as thin tilted hoops, with a few links of chain between.
First drop: the lock bursts and both cuffs click shut away from it, then slide off and lock
somewhere else every bar. Second drop: still chained together they're thrown about, a lurch per
kick, acid only where one passes through the other, and in turn they snap like jaws.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Addicted To Bass - Valentino Khan Remix", "artist": "Farrago, Amelie Lens, Valentino Khan",
        "bpm": 145.0, "seconds": 242}
SWATCHES = {"steel": "#8fb4ff", "gun": "#3048ff", "acid": "#b4ff00", "key": "#c8f6ff", "rust": "#ff3a12"}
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
            "end": 0, "bit": 1, "glow": 0.0, "throw": 0, "beat": 0.0}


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
        st.update(count=0, phase=0.0, hit=0.0, flash=0.0, glow=0.0, beat=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats * way
    st["beat"] += beats
    if ear.beat:
        st["count"] += 1
        st["beat"], st["hit"] = 0.0, 1.0
        st["lurch"] += way
    st["hit"] *= np.exp(-beats / 0.3)
    st["flash"] *= np.exp(-beats / 0.8)
    st["turn"] += (st["lurch"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    st["phase"] = st["turn"] * 0.5
    if s.drop:
        st["count"], st["flash"] = 0, 1.0
    if f.pad["lock"].pressed:
        st["flash"] = 1.0
    n, tick = st["count"], min(st["beat"], 1.0)
    steel, acid, gun = c["steel"], c["acid"], c["gun"]
    level = alive * (0.62 + 0.38 * st["hit"]) * f.knob["cuffs"]
    lock_edge = None
    raging = s.storm > 0.5 and s.drops > 0

    if raging and (s.drops == 1 or s.scene % 2 == 1):
        # Locked on two faces. In turn, one cuff slides off to the far face each bar
        a = s.scene % 3
        b = (a + 1) % 3
        bar, step = n // 4, n % 4
        go = np.clip((tick - 0.1) / 0.8, 0, 1) ** 2 if step == 3 else 0.0
        A, B = 1 - 2 * ((bar + 1) // 2 % 2), 1 - 2 * (bar // 2 % 2)
        pa, pb = (A * (1 - 2 * go), B) if bar % 2 == 0 else (A, B * (1 - 2 * go))
        edge, (ha, hb) = locked(st, a, A, b, B)
        shut = np.ceil(np.clip(s.since / 2.5, 0.08, 1) * 12) / 12
        if s.drops > 1:  # the jaws: open a tooth at a time, snap on the bar
            shut = (1.0, 0.75, 0.5, 0.25)[step]
            go, pa, pb = 0.0, A, B
        one, two = cuff(st, a, pa, shut, ha), cuff(st, b, pb, shut, hb)
        for ring, axis, hinge, tone in ((one, a, ha, steel), (two, b, hb, gun if s.drops == 1 else c["rust"])):
            # Acid runs out of the lock into the teeth on each side of it, further on a kick
            far = np.abs((st["loop"][axis] - hinge + 0.5) % 1.0 - 0.5)
            wet = (far < 0.2 + 0.12 * st["hit"]).astype(np.float32)[:, None]
            rgb += (ring * level)[:, None] * (tone * (1 - wet) + acid * wet)
        on = max(st["flash"], 0.3 + 0.7 * st["hit"] if step == 0 else 0.45 + 0.4 * st["hit"]) * (go == 0)
        rgb *= 1 - edge[:, None]
        rgb += (edge * on * alive)[:, None] * acid
        lock_edge = (a, A, b, B)
    elif raging:
        # Chained together and thrown about, lit where they cut the frame, acid where they cross
        t = st["turn"] * 0.39
        one = inside(slab(turned(f.cube.xyz, t, 0.75 + 0.3 * np.sin(t * 0.7), 0.3), 0.23))
        two = inside(slab(turned(f.cube.xyz, t + 0.5, 0.75 + 0.3 * np.sin(t * 0.7) + np.pi / 2, 0.3), 0.23))
        rgb += (one * (1 - two) * level)[:, None] * steel + (two * (1 - one) * level)[:, None] * c["rust"]
        rgb += (one * two * alive)[:, None] * acid
        if st["flash"] > 0.02:  # the drop: one edge bursts, then breaks into the tumble
            edge, _ = locked(st, 0, 1, 1, 1)
            rgb *= 1 - 0.8 * st["flash"]
            rgb += (edge * st["flash"])[:, None] * acid
    elif s.drive > 0.4:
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
    rgb *= (1 - 0.45 * h.shine * (0.6 if raging else 1.0)) * s.light

    # The key. Each note turns it: into the lock in a drop, on to the next edge otherwise
    if h.note:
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
