"""A lava lamp printed badly, half awake. Fat wax blobs of tangerine and sky swell along the frame, neck
together and pull apart. Where the two inks overlap they print hot pink, and every blob has a second plate
that slips, so colour bleeds out of one side like a poster out of register.

The hero (the fuzzy guitar and the voice on top of it) drops a cream bead of molten wax on a post for each
note, as high as the note is, and knocks the plates out of register. They slide home as it rings.
Intro: one tangerine blob alone on one post, then a sky one across the cube, then more.
Verse: the lamp (blobs climb and sink through each other), then blobs crawling the top and floor rails and
dripping, then two sides that reach for each other and join. Breakdown: only outlines are left, nested
like the never-ending valley on the sleeve, three inks drifting apart.
Drop: all the tangerine bursts from the floor and up the four posts while the sky falls from the roof, and
they collide in pink halfway. The next drop, the lamp has been knocked over: it all happens sideways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lucidity", "artist": "Tame Impala", "bpm": 146.66, "seconds": 273}
SWATCHES = {"tangerine": "#ff5a00", "sky": "#1c9cff", "bleed": "#ff1277", "violet": "#4a12e0",
            "cream": "#fff0c0"}
KNOBS = {"slip": Knob(1.0, 0, 2.5), "wax": Knob(1.0, 0.6, 1.4), "heat": Knob(1.0, 0.3, 2.5)}
PADS = {"knock": Pad("fire", "bleed"), "outline": Pad("hold", "violet")}

TAU = 2 * np.pi
SIDE = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32) * 1.22
SLIPS = np.array([[1, .7, 0], [0, -.8, 1], [-1, .7, 0], [0, .8, -1]], np.float32)


def square(u):
    """A point going round the square of rails, u in laps."""
    u = np.asarray(u) % 1.0 * 4
    k = u.astype(int) % 4
    go = (u - k)[:, None]
    return SIDE[k] * (1 - go) + SIDE[(k + 1) % 4] * go


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "xyz": xyz, "lap": 0.0, "ripple": 0.0,
            "at": np.tile(np.array([1.22, -1.2, 1.22], np.float32), (8, 1)), "size": np.zeros(8, np.float32),
            "bead": np.zeros((5, 3), np.float32), "bead_size": np.zeros(5, np.float32),
            "next": 0, "slip": 0.0, "way": SLIPS[0].copy(), "line": 0.0, "bump": 0.0}


def wax(xyz, at, size):
    """How deep in the wax each light is: over 1 is inside, and close blobs neck together."""
    use = np.asarray(size) > 0.03
    if not use.any():
        return np.zeros(len(xyz), np.float32)
    at, size = np.asarray(at, np.float32)[use], np.asarray(size, np.float32)[use]
    far = xyz @ (-2 * at.T)  # squared distance, multiplied out so it's one product
    far += np.einsum("ij,ij->i", xyz, xyz)[:, None] + np.square(at).sum(axis=1) + 0.004
    return (1 / np.maximum(far, 0.003)) @ np.square(size)


def hard(q, soft=0.10):
    return np.clip((q - 1) * np.float32(1 / soft), 0, 1)


def lamp(p):
    """Tangerine climbs the posts as sky sinks through it."""
    k = np.arange(4)
    ya, yb = 1.25 * np.sin(TAU * (p / 16 + k / 4)), -1.25 * np.sin(TAU * (p / 16 + k / 4 + 0.08 * (k % 2)))
    a = np.column_stack((SIDE[:, 0], ya, SIDE[:, 1]))
    b = np.column_stack((SIDE[:, 0], yb, SIDE[:, 1]))
    return np.concatenate((a, b)), np.array([.52, .32, .52, .32, .32, .50, .32, .50])


def drip(p):
    """Tangerine crawls round the roof, sky the other way round the floor. At a post they let go."""
    k = np.arange(4)
    ua, ub = p / 32 + np.array([0, .13, .5, .63]), -p / 32 + np.array([.2, .33, .7, .83])
    a, b = square(ua), square(ub)
    fall = np.clip(1 - np.abs((ua * 4 + .5) % 1 - .5) * 4, 0, 1) ** 2
    lift = np.clip(1 - np.abs((ub * 4 + .5) % 1 - .5) * 4, 0, 1) ** 2
    c = np.concatenate((np.column_stack((a[:, 0], 1.22 - 1.5 * fall, a[:, 1])),
                        np.column_stack((b[:, 0], -1.22 + 1.5 * lift, b[:, 1]))))
    return c, np.where(np.concatenate((k, k)) % 2, .33, .50)


def reach(p):
    """Two sides stretch towards each other along the four rails between them, join, and let go."""
    k = np.arange(4)
    gap = 0.62 + 0.62 * np.cos(TAU * (p / 8 + k / 8))
    yz = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 1.22
    a = np.column_stack((gap, yz))
    b = np.column_stack((-gap, yz))
    return np.concatenate((a, b)), np.full(8, .43)


def giants(p):
    """All the wax of each colour in one fat blob, rolling round a tilted ring to eat the other."""
    u = p / 32
    pair = np.array([u, -u + 0.5])
    c = square(pair)
    y = 1.1 * np.sin(TAU * (pair + .12))
    big = np.column_stack((c[:, 0], y, c[:, 1]))
    nudge = np.array([[.2, .3, .2], [-.2, -.3, .2], [.2, -.3, -.2], [-.2, .3, -.2]])
    return np.concatenate((big[0] + nudge, big[1] - nudge)), np.full(8, .52)


def burst(b):
    """Beats since the drop, to the wax thrown from the floor and the roof through each other."""
    out = min(1.0, 0.45 + b * 0.55)
    y = -1.3 + 2.5 * np.clip((b - 0.6) / 5.4, 0, 1) ** 0.8
    a = np.column_stack((SIDE[:, 0] * out, np.full(4, y), SIDE[:, 1] * out))
    return np.concatenate((a, a * [1, -1, 1])), np.full(8, .62 - .2 * min(1, b / 3))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["bead_size"][:] = 0
        st["slip"] = 0.0
    calm = s.calm > 8 and s.since > 8
    st["lap"] += beats * f.knob["heat"] * (0.4 if calm else 1.0)
    # The lamp stands up for the first act and lies on its side after the second drop
    tip = max(0, s.drops - 1) % 3
    xyz = st["xyz"] if tip == 0 else np.roll(st["xyz"], (0, 1, -1)[tip], axis=1)

    # Where the wax wants to be
    p = st["lap"]
    if s.since < 7:
        want, size = burst(s.since)
        quick = 0.12
    else:
        loud = s.storm > 0.7 and s.drops > 0
        dance = (giants, reach, giants, drip) if loud else (lamp, drip, reach)
        shape = giants if calm else dance[int(s.scene) % len(dance)]
        want, size = shape(p)
        size = size * (1.12 if loud else 0.88)  # a verse is thinner wax
        quick = 0.9
        if s.drops == 0 and s.opened < 96:  # the intro lets the blobs in one or two at a time
            act = s.opened // 16
            order = np.array([0, 2, 4, 6, 3, 1, 7, 5])
            size = size * (order < 1 + act * 1.6)
    size = size * f.knob["wax"]
    if s.drop:
        st["at"] = want.astype(np.float32)
    ease = 1 - np.exp(-beats / quick)
    st["at"] = st["at"] + (want - st["at"]).astype(np.float32) * ease
    st["size"] = st["size"] + (size - st["size"]).astype(np.float32) * (1 - np.exp(-beats / 0.7))
    st["bump"] = max(s.ear.thump * s.drive, st["bump"] * np.exp(-beats / 0.35))
    swell = st["size"] * (1 + 0.16 * st["bump"])

    # The plates get knocked by a note and slide home
    if h.note or f.pad["knock"].pressed:
        st["way"] = SLIPS[st["next"] % 4]
        st["slip"] = 0.42 if f.pad["knock"].pressed else 0.30
    st["slip"] *= np.exp(-beats / 1.3)
    slip = (0.07 + st["slip"] + (0.28 if calm else 0) + 0.25 * np.exp(-s.since / 3)) * f.knob["slip"]
    off = (st["way"] * slip).astype(np.float32)

    a, b = wax(xyz, st["at"][:4], swell[:4]), wax(xyz, st["at"][4:], swell[4:])
    a2, b2 = wax(xyz, st["at"][:4] + off, swell[:4]), wax(xyz, st["at"][4:] - off, swell[4:])
    A, B, A2, B2 = hard(a), hard(b), hard(a2), hard(b2)

    # Outlines: rings nested inside each other, sinking inwards for ever
    goal = 1.0 if calm or f.pad["outline"].active else 0.0
    st["line"] += (goal - st["line"]) * (1 - np.exp(-beats / 1.5))
    st["ripple"] = (st["ripple"] + beats * 0.25) % 1.0
    line = st["line"]

    def body(q):
        deep = np.log2(np.maximum(q, np.float32(1)))
        rim = np.clip(1.3 - deep * 1.6, 0, 1)  # a bright skin round a darker belly
        solid = 0.55 + 0.6 * rim + 0.25 * st["bump"]
        rings = (((deep * 1.1 - st["ripple"]) % 1.0) < 0.38) * 0.9
        return solid * (1 - line) + rings * line

    both = A * B
    power = (0.5 + 0.85 * s.storm) * (1 - 0.35 * h.shine) * min(1.0, 0.25 + 1.6 * f.energy)
    clear = (1 - A) * (1 - B)
    inks = np.stack((A * (1 - both) * body(a), B * (1 - both) * body(b),
                     both * (0.75 + 0.4 * st["bump"]) + clear * A2 * 0.8,
                     clear * (1 - A2) * B2 * 0.9), 1).astype(np.float32)
    rgb += inks @ (np.stack([c[k] for k in ("tangerine", "sky", "bleed", "violet")]) * np.float32(power))
    rgb *= s.light

    # The hero: a bead of hot wax per note, a post further on, as high as it sounds
    size = st["bead_size"]
    if h.note:
        st["next"] += 1
        k = st["next"] % 5
        side = SIDE[st["next"] % 4]
        st["bead"][k] = (side[0], -1.1 + 2.2 * np.clip(h.pitch, 0, 1), side[1])
        size[k] = 0.20
    now = st["next"] % 5
    size *= np.exp(-beats / np.where(np.arange(5) == now, 2.5 if h.on else 0.6, 0.45)).astype(np.float32)
    if h.on:
        size[now] += (0.22 + 0.12 * h.level - size[now]) * (1 - np.exp(-beats / 0.25))
    size[size < 0.05] = 0
    if size.any():
        far = (st["way"] * (0.10 + 0.8 * st["slip"]) * f.knob["slip"]).astype(np.float32)
        core = hard(wax(xyz, st["bead"], size), 0.2)
        left = hard(wax(xyz, st["bead"] + far, size), 0.2) * (1 - core)
        right = hard(wax(xyz, st["bead"] - far, size), 0.2) * (1 - core)
        glow = s.hero_light
        beads = np.stack((core, left, right), 1).astype(np.float32) * np.float32(glow)
        rgb *= 1 - beads.max(axis=1, keepdims=True)
        rgb += beads @ np.stack((c["cream"], c["bleed"], c["sky"]))
