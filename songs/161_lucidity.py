"""A lava lamp printed badly, half awake. Fat wax blobs of tangerine and sky swell along the frame, neck
together and pull apart. Where the two inks overlap they print hot pink, and every blob has a second plate
that slips, so colour bleeds out of one side like a poster out of register.

The hero (the fuzzy guitar and the voice on top of it) hangs a cream bead of molten wax on a post for each
note. It slides up and down with the pitch while it's held, then lets go and drips to the floor, and every
new note knocks the plates out of register.
Intro: one tangerine blob alone on one post, then sky sinks through it, two posts only, two left dark.
Verses: a post fills with tangerine from the floor while the one across from it fills with sky from the roof,
then the other two, and thin blobs crawl, drip and reach round them. They come in a new order after each chorus. Breakdown and bridges: only outlines are left.
Drop: both inks land in one corner in perfect register, a cream and pink ball. Then the sky plate peels off
and rolls through the cube to the far corner, and later the two trade corners. Second drop: the lamp has been
knocked over, a wall of tangerine runs along the rails and the sky runs through it. Third: the never-ending
valley on the sleeve, shells of the three inks opening out of one corner a step each beat, and it comes back.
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
CORNER = np.array([1.2, -1.2, 1.2], np.float32)
MOLTEN = np.array([[1, .72, .16], [.45, .95, 1], [1, .80, .80]])  # each ink when it's white hot
SLIPS = np.array([[1, .7, 0], [0, -.8, 1], [-1, .7, 0], [0, .8, -1]], np.float32)


def square(u):
    """A point going round the square of rails, u in laps."""
    u = np.asarray(u) % 1.0 * 4
    k = u.astype(int) % 4
    go = (u - k)[:, None]
    return SIDE[k] * (1 - go) + SIDE[(k + 1) % 4] * go


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "xyz": xyz, "xx": np.einsum("ij,ij->i", xyz, xyz), "lap": 0.0, "ripple": 0.0,
            "at": np.tile(np.array([1.22, -1.2, 1.22], np.float32), (8, 1)), "size": np.zeros(8, np.float32),
            "bead": np.zeros((5, 3), np.float32), "bead_size": np.zeros(5, np.float32),
            "next": 0, "fall": np.zeros(5, np.float32), "slip": 0.0, "way": SLIPS[0].copy(), "line": 0.0, "cast": 0.0, "fill": 0.0, "bump": 0.0}


def wax(xyz, xx, at, size):
    """How deep in the wax each light is: over 1 is inside, and close blobs neck together."""
    use = np.asarray(size) > 0.03
    if not use.any():
        return np.zeros(len(xyz), np.float32)
    at, size = np.asarray(at, np.float32)[use], np.asarray(size, np.float32)[use]
    far = xyz @ (-2 * at.T)  # squared distance, multiplied out so it's one product
    far += xx[:, None] + np.square(at).sum(axis=1) + 0.004
    return (1 / np.maximum(far, 0.003)) @ np.square(size)


def hard(q, soft=0.10):
    return np.clip((q - 1) * np.float32(1 / soft), 0, 1)


def lamp(p):
    """Tangerine climbs two posts as sky sinks through it. The other two stay dark."""
    k = np.arange(4)
    ya, yb = 1.25 * np.sin(TAU * (p / 16 + k / 4)), -1.25 * np.sin(TAU * (p / 16 + k / 4 + 0.08))
    a = np.column_stack((SIDE[:, 0], ya, SIDE[:, 1]))
    b = np.column_stack((SIDE[:, 0], yb, SIDE[:, 1]))
    return np.concatenate((a, b)), np.array([.62, 0, .50, 0, .46, 0, .60, 0])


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
    gap = 0.62 + 0.62 * np.cos(TAU * (p / 8 + (k % 2) / 4))
    yz = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 1.22
    a = np.column_stack((gap, yz))
    b = np.column_stack((-gap, yz))
    return np.concatenate((a, b)), np.full(8, .47)


def giants(p):
    """All the wax of each colour in one fat blob, rolling round a tilted ring to eat the other."""
    u = p / 32
    pair = np.array([u, -u + 0.5])
    c = square(pair)
    y = 1.1 * np.sin(TAU * (pair + .12))
    big = np.column_stack((c[:, 0], y, c[:, 1]))
    nudge = np.array([[.2, .3, .2], [-.2, -.3, .2], [.2, -.3, -.2], [-.2, .3, -.2]])
    return np.concatenate((big[0] + nudge, big[1] - nudge)), np.full(8, .52)


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def gap(xyz, xx, at):
    """Metres from every light to a point. xx is each light's own distance from the middle, squared."""
    at = np.asarray(at, np.float32)
    return np.sqrt(np.maximum(xx - xyz @ (2 * at) + at @ at, 0))


def cast(act, xyz, xx, b, wob):
    """The big solids of a drop, beats since it landed: how deep each light is in tangerine and in sky."""
    if act == 0:  # two plates in register in one corner, one rolls off, then they trade corners
        out = []
        swap = smooth((b - 8) / 3.5)
        for go in (swap, smooth((b - 1) / 3.5) - swap):
            at = CORNER * (1 - 2 * go)
            r = 1.45 + 1.05 * np.exp(-b * b / 3) + 1.5 * go * (1 - go)
            out.append(r + wob - gap(xyz, xx, at))
        return out
    if act == 1:  # a wall of wax from one side, and another through it
        x, half = xyz[:, 0] + wob, 0.36 + 0.45 * np.exp(-b / 0.9)
        back = smooth((b - 9) / 6)
        return (half - np.abs(x - 1.3 + 2.6 * (smooth((b - 1) / 6) - back)),
                0.45 - np.abs(x + 1.95 - 2.2 * smooth((b - 2) / 5) + 1.55 * back))
    far = gap(xyz, xx, CORNER) + wob * 0.5  # shells, a step each beat
    step = int(b) + smooth((b % 1.0) / 0.6)
    fat = 0.27 + 0.2 * np.exp(-b / 0.9)
    reach = 2.7 + 0.45 * b
    a = fat - np.abs((far - step * 0.6 + 0.5) % 1.8 - 0.9)
    c = fat - np.abs((far - step * 0.6 + 0.12) % 1.8 - 0.9)
    return np.minimum(a, reach - far), np.minimum(c, reach - far)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["bead_size"][:] = 0
        st["slip"] = st["cast"] = 0.0
    part = f.track.phrase.kind if f.track and f.track.phrase else ""
    calm = s.since > 10 and (s.calm > 8 or part in ("bridge", "outro"))
    st["lap"] += beats * f.knob["heat"] * (0.4 if calm else 1.0)
    # The lamp stands up for the first act and lies on its side after the second drop
    tip = max(0, s.drops - 1) % 3
    xyz = st["xyz"] if tip == 0 else np.roll(st["xyz"], (0, 1, -1)[tip], axis=1)

    # Where the wax wants to be
    p = st["lap"]
    loud = s.storm > 0.7 and s.drops > 0 and not calm
    act = max(0, s.drops - 1) % 3
    dance = ((giants, reach), (giants, drip), (giants, lamp))[act] if loud else (lamp, drip, reach)
    shape = giants if calm else dance[int(s.scene + (0 if loud else s.drops)) % len(dance)]
    want, size = shape(p)
    size = size * (1.2 if loud else 0.92)  # a verse is thinner wax
    if s.drops == 0 and s.opened < 96:  # the intro lets the blobs in one or two at a time
        size = size * (np.array([0, 4, 3, 6, 1, 5, 2, 7]) < 1 + s.opened // 16 * 1.1)
    if s.togo < 4 and s.since > 20:  # the lamp goes out before a drop
        size = size * s.togo / 4
    quick = 0.9
    size = size * f.knob["wax"]
    if s.drop:
        st["cast"] = 1.0
        st["size"] = np.zeros(8, np.float32)
    # The drop's solids stand for sixteen beats, and the valley opens again later in its chorus
    big = s.since < 16 or loud and act == 2 and s.scene % 2 == 1
    st["cast"] = min(1.0, st["cast"] + beats) if big else max(0.0, st["cast"] - beats * 0.6)
    if big and 14.5 < s.since < 16:  # the blobs are back before the solids melt
        size = size * 0.8
    elif big:
        size = size * 0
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

    a, b = wax(xyz, st["xx"], st["at"][:4], swell[:4]), wax(xyz, st["xx"], st["at"][4:], swell[4:])
    a2, b2 = wax(xyz, st["xx"], st["at"][:4] + off, swell[:4]), wax(xyz, st["xx"], st["at"][4:] - off, swell[4:])
    if st["cast"] > 0:
        wob = 0.10 * np.sin(xyz @ np.array([2.1, 3.3, 2.7], np.float32) + np.float32(p * 0.8))
        gone = 1.6 * (1 - st["cast"])
        one, two = cast(act, xyz, st["xx"], s.since, wob - gone * (act == 0))
        if act:
            one, two = one - gone, two - gone
        a, b = np.maximum(a, 1 + 2.5 * one), np.maximum(b, 1 + 2.5 * two)
        rim = 1.35 + 1.2 * st["slip"] * f.knob["slip"]  # a rim of the other plate, wider when it's knocked
        a2, b2 = np.maximum(a2, rim + 2.5 * one), np.maximum(b2, rim + 2.5 * two)
    # Two posts across from each other full of wax, then the other two
    full = not (calm or big) and (s.drops > 0 or s.opened >= 32)
    st["fill"] += (full * min(1.0, s.togo / 4) - st["fill"]) * (1 - np.exp(-beats / 0.8))
    if st["fill"] > 0.02:
        rim = 1.35 + 1.2 * st["slip"] * f.knob["slip"]
        turn = (p / 16) % 2.0
        up = smooth(turn * 5) - smooth((turn - 1) * 5)  # one pair sinks as the other rises
        for k, high in ((0, up), (1, 1 - up)):
            high = high * st["fill"] * 2.9
            if high < 0.05:
                continue
            for q, q2, post, y in ((a, a2, SIDE[k], xyz[:, 1]), (b, b2, SIDE[k + 2], -xyz[:, 1])):
                near = 0.34 - np.maximum(np.abs(xyz[:, 0] - post[0]), np.abs(xyz[:, 2] - post[1]))
                deep = 2.5 * np.minimum(near, high - 1.4 - y)
                np.maximum(q, 1 + deep, out=q)
                np.maximum(q2, rim + deep, out=q2)
    A, B, A2, B2 = hard(a), hard(b), hard(a2), hard(b2)

    # Outlines: rings nested inside each other, sinking inwards for ever
    goal = 1.0 if calm or f.pad["outline"].active else 0.0
    st["line"] += (goal - st["line"]) * (1 - np.exp(-beats / (0.3 if f.pad["outline"].active else 1.5)))
    st["ripple"] = (st["ripple"] + beats * 0.25) % 1.0
    line = st["line"]

    def body(q, there):
        k = np.flatnonzero(there)
        deep = np.log2(np.maximum(q[k], np.float32(1)))
        rim = np.clip(1.3 - deep * 1.6, 0, 1)  # a bright skin round a darker belly
        solid = 0.55 + 0.6 * rim + 0.25 * st["bump"]
        rings = (((deep * 1.1 - st["ripple"]) % 1.0) < 0.38) * 0.9
        out = np.zeros(len(q), np.float32)
        out[k] = solid * (1 - line) + rings * line
        return out

    both = A * B
    power = (0.5 + 0.85 * s.storm) * (1 - 0.35 * h.shine) * min(1.0, 0.25 + 1.6 * f.energy)
    hot = 0.9 * np.exp(-s.since / 0.5)  # the wax lands white hot and cools into its inks
    power += (1.4 - power) * min(1.0, 1.3 * hot)
    clear = (1 - A) * (1 - B)
    inks = np.stack((A * (1 - both) * body(a, A), B * (1 - both) * body(b, B),
                     both * (0.75 + 0.3 * st["cast"] + 0.4 * st["bump"]) + clear * A2 * 0.8,
                     clear * (1 - A2) * B2 * 0.9), 1).astype(np.float32)
    paint = np.stack([c[k] for k in ("tangerine", "sky", "bleed", "violet")])
    paint[:3] += (MOLTEN - paint[:3]) * hot
    rgb += inks @ (paint * power).astype(np.float32)
    rgb *= s.light

    # The hero: a bead of hot wax per note, a post further on, as high as it sounds
    size = st["bead_size"]
    if h.note:
        st["next"] += 1
        k = st["next"] % 5
        side = SIDE[st["next"] % 4]
        st["bead"][k] = (side[0], -1.1 + 2.2 * np.clip(h.pitch, 0, 1), side[1])
        size[k] = 0.20
        st["fall"][k] = 0
    now = st["next"] % 5
    size *= np.exp(-beats / np.where(np.arange(5) == now, 2.5 if h.on else 0.9, 0.9)).astype(np.float32)
    free = np.arange(5) != (now if h.on else -1)  # a bead that isn't held any more drips down the post
    st["fall"] += (free * beats * 1.5).astype(np.float32)
    st["bead"][:, 1] = np.maximum(st["bead"][:, 1] - st["fall"] * np.float32(beats), -1.25)
    if h.on:
        st["fall"][now] = 0
        st["bead"][now, 1] += (-1.1 + 2.2 * np.clip(h.pitch, 0, 1) - st["bead"][now, 1]) * (1 - np.exp(-beats / 0.2))
        size[now] += (0.22 + 0.12 * h.level - size[now]) * (1 - np.exp(-beats / 0.25))
    size[size < 0.05] = 0
    if size.any():
        far = (st["way"] * (0.10 + 0.8 * st["slip"]) * f.knob["slip"]).astype(np.float32)
        core = hard(wax(xyz, st["xx"], st["bead"], size), 0.2)
        left = hard(wax(xyz, st["xx"], st["bead"] + far, size), 0.2) * (1 - core)
        right = hard(wax(xyz, st["xx"], st["bead"] - far, size), 0.2) * (1 - core)
        glow = s.hero_light
        beads = np.stack((core, left, right), 1).astype(np.float32) * np.float32(glow)
        rgb *= 1 - beads.max(axis=1, keepdims=True)
        rgb += beads @ np.stack((c["cream"], c["bleed"], c["sky"]))
