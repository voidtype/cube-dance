"""A long scarf shut in the tram door. A mustard streamer hangs from one clamp on a front post while two grey
doors edge shut across the frame. Then the tram moves off: the scarf is pulled dead straight, up the post, across
the front and away down the side, quivering between the bars of the truss, and every sung note pings a loose thread
off it. On the drop the doors sigh open and it springs back into a wild coil round the whole cube, then
flies off along the edges with nothing holding it. Later drops start with the flight and end in the coil.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let Me Go (Original Mix)", "artist": "Mark Knight, Ben Remember", "bpm": 124, "seconds": 449}
SWATCHES = {"mustard": "#ffae00", "rust": "#c83c00", "thread": "#ffe6a0", "door": "#8f9db0", "window": "#1f5f9c"}
TAUT = [(5, 7), (7, 3), (3, 2), (2, 0)]  # from the clamp on the front post, across and away


def setup(cube):
    ways = {}
    for a in range(8):
        for b in (4, 2, 1):
            i, p = cube.route(a, a ^ b)
            side = np.abs(cube.xyz[i][:, 0 if b == 2 else 1])
            off = np.delete(np.abs(cube.xyz[i]), {4: 0, 2: 1, 1: 2}[b], axis=1).sum(axis=1)
            ways[a, a ^ b] = (i, p.astype(np.float32), ((side - 1.15) / 0.18).astype(np.float32), off > 2.5)
    x, y, z = cube.xyz.T
    level = np.abs(y) > 0.96
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "up": cube.xyz01[:, 1].astype(np.float32),
            "around": (np.arctan2(z, x) / (2 * np.pi) % 1).astype(np.float32), "ways": ways, "rng": cube.rng,
            "across": np.flatnonzero(level & (np.abs(z) > 0.96)), "deep": np.flatnonzero(level & (np.abs(x) > 0.96)),
            "x": x.astype(np.float32), "z": z.astype(np.float32),
            "threads": [], "trail": [(5, 7)], "head": 0.5, "pull": 0.0, "clock": 0.0, "roll": 0.0, "gap": 0.9,
            "coil": 0.0, "nudge": 9.0}


def cloth(rgb, c, i, d, v, length, sway, clock, power):
    """Knitted stripes, a fringed end, and a sideways wave that hops between the bars of the truss."""
    on = np.flatnonzero((d > 0) & (d < length))
    if not len(on):
        return
    i, d, v = i[on], d[on], v[on]
    on = (np.abs(v - sway * np.sin(d * 9.5 - clock)) < 1.3) & ((d < length - 0.22) | (d * 22 % 1 < 0.5))
    i, d = i[on], d[on]
    knit = np.stack((c["mustard"], c["rust"])) * np.float32(power)
    rgb[i] = np.maximum(rgb[i], knit[(d * 4 % 1 < 0.22).astype(int)])


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, beats = o.ear, f.dt / o.span
    if f.discontinuity:
        s["threads"].clear()
        s.update(trail=[(5, 7)], head=0.5, pull=0.0, gap=0.9)
    alive = min(1.0, 4 * f.energy)
    wild = o.storm > 0.5
    calm = not wild and o.drive < 0.4
    s["clock"] += beats
    s["nudge"] = 0.0 if ear.beat else s["nudge"] + beats
    knock = np.exp(-s["nudge"] * 3.5) * o.drive

    if o.drop:
        s["coil"] = 0.0
        s["trail"], s["head"] = [(5, 7), (7, 3)], 0.5
        s["threads"].clear()
    s["coil"] += beats

    # The doors: shut a little further on every beat, slide right open on the drop
    if wild:
        goal = 1.12
    elif calm or o.opened >= 32 or o.drops:
        goal = 0.10
    else:
        goal = 0.95 - 0.85 * (o.opened // 4 + 1) / 8
    slow = 0.55 if wild else 0.35
    s["gap"] += (goal - s["gap"]) * (1 - np.exp(-beats / slow))
    gap = s["gap"] + (-0.16 if wild else 0.05) * knock
    i = s["across"]
    leaf = np.abs(np.abs(s["x"][i]) - gap)
    lit = (leaf < 0.10) * (0.28 + 0.42 * knock)
    rgb[i] += c["door"] * (lit * alive)[:, None]
    if o.since < 3:  # the sigh: a breath of air runs out along the rails behind the doors
        air = np.abs(np.abs(s["x"][i]) - 1.2 * (1 - np.exp(-o.since * 2.2)) * 0.9) < 0.3 * np.exp(-o.since)
        rgb[i[air]] += c["door"] * np.exp(-o.since)

    # Lit windows go by underneath and above while the tram is moving
    s["roll"] += beats * (0.25 if calm else 0.5)
    if not wild:
        i = s["deep"]
        moving = min(1.0, s["pull"])
        glass = (s["z"][i] / 2.6 + s["roll"]) % 1 < 0.17
        rgb[i] += c["window"] * (glass * (0.35 + 0.65 * ear.rumble) * moving * alive)[:, None]
    rgb *= o.light

    # The scarf
    glow = alive * (0.7 + 0.3 * max(h.level, knock)) * o.hero_light
    if not wild:
        if calm or o.opened >= 32 or o.drops:
            s["pull"] = min(2.6, s["pull"] + beats * (0.22 if s["pull"] < 1 else 0.05))
        pull = s["pull"]
        sway = (0.45 + 0.8 * h.level + 0.5 * o.ear.lift) * min(1.0, 0.4 + pull)
        fast = s["clock"] * (7 + 9 * calm)
        if pull < 0.05:  # nothing pulls on it yet: it hangs from the clamp
            way, p, v, _ = s["ways"][7, 5]
            cloth(rgb, c, way, p - 0.45, v, 0.52, 0.8, s["clock"] * 1.57, glow)
        for n, e in enumerate(TAUT):
            if pull > 0.05 and n < pull + 0.5:
                way, p, v, _ = s["ways"][e]
                cloth(rgb, c, way, p + n - 0.45, v, pull, sway, fast, glow)
        way, p, _, _ = s["ways"][5, 7]
        rgb[way[np.abs(p - 0.44) < 0.028]] = c["thread"] * (alive * o.hero_light)
    else:
        coil = o.scene % 2 == (0 if o.drops % 2 else 1)
        if coil:
            # Let go, it recoils like a spring: many tight turns that open and close less and less
            t = s["coil"] if o.scene == 0 else 40.0
            turns = 1.1 + 1.3 * np.exp(-t / 5) * np.cos(t * 1.57) + 0.25 * np.sin(s["clock"] * 0.39)
            up, round_ = s["up"], s["around"]
            way = round_ - np.float32(turns) * up - np.float32(s["clock"] * 0.125 % 1)
            way -= np.floor(way)
            wide = 0.22 + 0.05 * knock + 0.04 * h.level
            on = np.flatnonzero(way < wide)
            stripe = (up[on] * 3 + round_[on] * 6 + s["clock"] * 0.5) % 1 < 0.2
            knit = np.stack((c["mustard"], c["rust"], c["thread"])) * np.float32(glow)
            rgb[on] = knit[np.where(way[on] < 0.014, 2, stripe)]
        else:
            # Flying free: it whips along the edges, surging on each beat
            s["head"] += beats * (0.30 + 1.1 * np.exp(-s["nudge"] * 2.5))
            while s["head"] >= 1:
                s["head"] -= 1
                a, b = s["trail"][0]
                turn = [k for k in (4, 2, 1) if k != a ^ b]
                s["trail"].insert(0, (b, b ^ turn[int(s["rng"].integers(0, 2))]))
                del s["trail"][5:]
            for n in range(len(s["trail"]) - 1, -1, -1):
                way, p, v, _ = s["ways"][s["trail"][n]]
                d = s["head"] + n - p
                cloth(rgb, c, way, d, v, 2.7, 1.0, s["clock"] * 5, glow)
                if n == 0:
                    rgb[way[np.abs(d) < 0.03]] = c["thread"] * glow

    # Threads ping off with the voice
    if h.note and alive > 0.3 and len(s["threads"]) < 5:
        if wild:
            a, b = s["trail"][0]
        else:
            a, b = TAUT[min(3, int(s["pull"] * s["rng"].random() + 0.5))]
        out = [k for k in (4, 2, 1) if k != a ^ b][int(s["rng"].integers(0, 2))]
        s["threads"].append([(b, b ^ out), 0.0])
    for t in s["threads"]:
        t[1] += beats / 0.9
        way, p, _, thin = s["ways"][t[0]]
        head = 1.15 * (1 - (1 - min(1.0, t[1])) ** 2)
        on = thin & (p < head) & (p > head - 0.3 * (1 - t[1] * 0.6))
        rgb[way[on]] = c["thread"] * (o.hero_light * (1 - 0.6 * t[1]))
    s["threads"] = [t for t in s["threads"] if t[1] < 1]
