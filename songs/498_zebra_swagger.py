"""Four odd walkers at a zebra crossing. Each has a post, a colour, a build and a limp of their own: a tall red one
who drags a foot, a squat mustard one with a shuffle, a blue one who comes in late, a violet one who skips.

Every one is a hard block of light with a separate head, and the thick white stripes on the floor turn their colour
as they tread on them. Whoever is singing has a white-hot head that opens with the voice. They never match. At the
drop all four land on one stripe and become a single swaggering bottle-green block, half the cube wide, that rocks
across a corner, strides over the front to the next, dips and leans over on every step. Later they walk as
four again but green and dead in step, then as two blocks passing back to back, and then as one block that still shows its four colours in slices.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Come Together", "artist": "Urbandawn;Tyson Kelly", "bpm": 173.0, "seconds": 238}
SWATCHES = {"red": "#ff1420", "mustard": "#ffa800", "blue": "#1448ff", "violet": "#a81cff", "bottle": "#00963c",
            "paint": "#fff6e8"}
WHO = ("red", "mustard", "blue", "violet")
# When each one's feet come down in four beats, how much weight goes on each, how tall they are and their head
GAIT = (((0.0, 1.0), (1.35, 0.45), (2.0, 1.0), (3.35, 0.45)), ((0.5, 0.7), (1.0, 0.7), (2.75, 1.0)),
        ((1.2, 1.0), (3.2, 0.6)), ((0.0, 0.5), (0.65, 0.9), (2.65, 0.5), (3.0, 1.0)))
TALL = np.array([0.55, -0.35, 0.20, 0.02], np.float32)    # shoulders, in metres
HEAD = np.array([0.26, 0.42, 0.20, 0.34], np.float32)
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * 1.15     # the way round the block: x, z
STANDS = (1.85, 2.15, 3.15, 2.85)         # the big one struts to and fro along the front, between corners 2 and 3


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    upright = np.isin(g.edge, [0, 2, 4, 6])
    P = np.flatnonzero(upright)
    flat = np.stack((x[P], z[P]), 1)
    who = np.linalg.norm(flat[:, None] - CORNERS[None], axis=2).argmin(axis=1)
    off = flat - CORNERS[who]
    F = np.flatnonzero(~upright & (y < -0.9))        # the road
    side = np.select([np.abs(z[F] + 1.15) < 0.25, np.abs(x[F] - 1.15) < 0.25, np.abs(z[F] - 1.15) < 0.25], [0, 1, 2], 3)
    along = np.select([side == 0, side == 1, side == 2], [x[F], z[F], -x[F]], -z[F]) / 1.35
    cell = np.clip(((along + 1) * 4.5).astype(int), 0, 8)    # nine wide bars a side, every other one painted
    return {"hero": Hero("voice", 280, 1200), "growl": Hero("bass", 45, 260), "score": Score(),
            "P": P, "who": who, "py": y[P], "tilt": (off[:, 0] - off[:, 1]) / 0.36, "F": F, "side": side,
            "bar": cell // 2, "paint": (cell % 2 == 1), "x": x, "y": y, "z": z, "slice": np.clip(((y + 1.35) / 0.675).astype(int), 0, 3),
            "t": 0.0, "foot": np.zeros(4, int), "weight": np.zeros(4, np.float32), "lean": np.zeros(4, np.float32),
            "trod": np.zeros((4, 5), np.float32), "sing": 0, "stride": 0, "go": 1.0, "acts": 0, "slam": 0.0, "wait": 0.0}


def strut(st, at, lean, tall, half):
    """A big upright block standing somewhere on the pavement. It leans from the feet."""
    k = int(np.floor(at)) % 4
    a = at - np.floor(at)
    px, pz = CORNERS[k] * (1 - a) + CORNERS[(k + 1) % 4] * a
    way = (CORNERS[(k + 1) % 4] - CORNERS[k]) / 2.3
    slide = lean * (st["y"] + 1.35)
    return ((np.abs(st["x"] - px - slide * way[0]) < half) & (np.abs(st["z"] - pz - slide * way[1]) < half)
            & (st["y"] < tall))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    low = st["growl"]
    low.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["trod"][:] = 0
        st["slam"] = 0.0
    was, st["t"] = st["t"], st["t"] + b
    t, alive = st["t"], min(1.0, 3 * f.energy)
    st["acts"] += s.drop
    storm = s.storm if s.drops else 0.0
    together = storm > 0.5
    scene = (s.scene + (1 if st["acts"] > 1 else 0)) % 4
    if s.drop:
        st["slam"] = 1.0
    st["slam"] *= np.exp(-b / 1.5)
    if h.note and t - st["wait"] > 1.5 or t < st["wait"]:       # somebody else takes the line
        st["wait"] = t
        st["sing"] += 1
    sing = (st["sing"] // 4 * 3) % 4

    # --- feet. Apart, each keeps its own bad time. Together, everyone lands on the beat
    st["weight"] *= np.exp(-b / 0.5)
    st["trod"] *= np.exp(-b / (0.9 if together else 1.6))
    st["go"] = min(1.0, st["go"] + b / 0.42)
    walking = s.drive > 0.35 and alive > 0.3
    if together:
        if ear.beat:
            st["stride"] += 1
            st["go"] = 0.0
            st["foot"][:] = st["stride"]
            st["weight"][:] = 1.0
            if scene == 1:
                st["trod"][:, st["stride"] % 4] = 1.0
        if s.drop:
            st["stride"], st["go"] = 4, 1.0                    # they land on one corner, all at once
    else:
        pace = 1.0 if walking else 0.5
        for i, gait in enumerate(GAIT):
            for when, much in gait:
                if (was * pace - when) // 4 != (t * pace - when) // 4:
                    st["foot"][i] += 1
                    st["weight"][i] = much
                    st["trod"][i, st["foot"][i] % 4] = 0.4 + 0.6 * much
    sway = np.where(st["foot"] % 2, 1.0, -1.0) * np.array([0.22, 0.10, 0.16, 0.13]) * (1.6 if together else 1.0)
    st["lean"] += (sway - st["lean"]) * (1 - np.exp(-b / 0.22))

    # --- the crossing
    F, side, bar = st["F"], st["side"], st["bar"]
    road = st["paint"] * ((0.14 + 0.24 * s.drive + 0.34 * storm) * (0.3 + 0.7 * alive) * s.light)
    tread = st["trod"][side, bar] * st["paint"] * s.light
    if together:
        out = (road * 0.75)[:, None] * c["paint"] + (tread * 0.5)[:, None] * c["paint"]
    else:
        tint = np.array([c[n] for n in WHO], np.float32)
        out = (road * (1 - np.minimum(1, 1.5 * tread)))[:, None] * c["paint"] + tread[:, None] * tint[side]
    rgb[F] = out

    solo = scene != 1
    if together and solo:
        # --- one block, on the beat, with a swagger
        e = st["go"]
        ease = 1 - (1 - e) ** 3 + 0.22 * np.sin(np.pi * e) * e       # it goes a touch too far and comes back
        n = st["stride"]                                     # a rock across the corner, then a stride to the next
        here, there = STANDS[(n - 1) % 4], STANDS[n % 4]
        at = here + (there - here) * ease
        foot = 1.0 if st["stride"] % 2 else -1.0
        lean = 0.11 * foot * np.cos(np.pi * (1 - e)) * (0.6 + 0.4 * low.level)
        dip = np.sin(np.pi * e) * 0.30 * (1 - st["slam"])
        tall = (1.4 if st["stride"] % 8 < 6 else 0.72) - dip         # three corners up straight, one with bent knees
        half = 0.78 + 0.20 * st["slam"]
        big = strut(st, at, lean, tall, half)
        if scene == 3:                                               # and another one coming the other way
            other = strut(st, 5.0 - at, -lean, tall, half * 0.8)
        power = (0.80 + 0.20 * low.level) * (0.4 + 0.6 * alive) * s.hero_light
        if scene == 2:                                               # its four people show, one above the other
            tint = np.array([c[n] for n in WHO], np.float32)
            shift = st["stride"] // 4
            i = np.flatnonzero(big)
            rgb[i] = tint[(st["slice"][i] + shift) % 4] * power
        else:
            rgb[big] = c["bottle"] * power
            if scene == 3:
                rgb[other & ~big] = c["bottle"] * power
        # the hat: a white band on top that opens with the voice
        brim = big & (st["y"] > tall - 0.10 - 0.22 * h.level * h.shine)
        rgb[brim] = c["paint"] * (0.95 * s.hero_light)
        return

    # --- four people, or four in step
    P, who, y = st["P"], st["who"], st["py"]
    if together:
        shoulders, heads = np.full(4, 0.25, np.float32), np.full(4, 0.30, np.float32)
    else:
        shoulders, heads = TALL, HEAD
    top = shoulders - 0.28 * st["weight"]                            # a step sinks into the knee
    edge = (top[who] + st["lean"][who] * st["tilt"]).astype(np.float32)
    body = y < edge
    hips = np.abs(y - (edge - 0.62)) < 0.05                          # a belt, so the block has a middle
    mouth = np.zeros(4, np.float32)
    mouth[sing] = 0.30 * h.level * h.shine
    neck = edge + 0.11
    head = (y > neck) & (y < neck + heads[who] + mouth[who])
    lead = np.zeros(4, np.float32)
    lead[sing] = h.shine
    show = np.ones(4) if s.opened > 24 or s.drops else (np.arange(4) <= s.opened // 8).astype(float)
    near = (0.30 + 0.35 * st["weight"] + 0.25 * lead) * show * (0.35 + 0.65 * s.drive) * (0.3 + 0.7 * alive)
    if together:
        near = np.full(4, 0.55 + 0.45 * low.level) * (0.4 + 0.6 * alive)
        tint = np.repeat(c["bottle"][None], 4, axis=0)
    else:
        tint = np.array([c[n] for n in WHO], np.float32)
    face = np.array([c[n] for n in WHO], np.float32) * (0.75 * show * (0.4 + 0.6 * alive))[:, None]
    face = face * (1 - lead[:, None]) + c["paint"] * lead[:, None]
    rgb[P] = tint[who] * (body & ~hips)[:, None] * (near[who] * s.light)[:, None] + face[who] * head[:, None] * s.hero_light
