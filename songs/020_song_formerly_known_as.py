"""A swear word the cube keeps trying to say, and a censor who won't let it.

The word is an exclamation mark: a post is its stem, wide at the top, then a gap, and the corner
underneath is its dot. The dot bounces on the kick. The voice is the censor: each phrase slaps a
flat, loud bar over one edge of the cube, with a black moat round it that blots out whatever was
there, and the next note makes it jump out of the way to another edge in a colour that clashes.

Under the bars the scene changes every eight bars: one lone "!" with an upside-down one answering
the snare, a comic-book swear typed one symbol a beat round the four posts, a page of text with
its lines being struck out, and two sheets of colour that shove past each other. A breakdown is
pixelated, like a blurred-out face, with the empty outline of a bar drifting through. In the drop
the box bursts open and all four posts swear at once in crossed pairs, with three bars playing
leapfrog to cover them. A later drop turns the marks upside down and doubles the leaps.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin

API = 1
SONG = {"title": "Regurgitator - Unit - 03 - ! (The Song Formerly Known As)", "artist": "", "bpm": 114.99, "seconds": 206}
SWATCHES = {"pink": "#ff0a78", "acid": "#e6ff00", "blue": "#0a32ff", "orange": "#ff5000",
            "green": "#00e650", "paper": "#fff0dc"}
KNOBS = {"censor": Knob(1.0, 0, 1.3), "word": Knob(0.9, 0.1, 1.3)}
PADS = {"bleep": Pad("fire", "acid"), "uncensored": Pad("hold", "pink")}
CLASH = ("pink", "green", "orange", "blue", "acid")
HALF = 1.3


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T
    # The twelve places a bar can sit: along each edge, thick enough to swallow what's beside it
    bars = []
    for axis in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                mid, size = np.zeros(3), np.full(3, 0.36)
                mid[[i for i in range(3) if i != axis]] = a * HALF, b * HALF
                size[axis] = 0.98
                bars.append((mid, size))
    feet = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    reach = np.stack([np.hypot(x - a * HALF, z - b * HALF) for a, b in feet])
    cell = np.clip(((cube.xyz / HALF + 1) * 2.5).astype(int), 0, 4)
    text = np.where(np.abs(x) > np.abs(z), z * np.sign(x), -x * np.sign(z))
    return {
        "hero": Hero("voice", 340, 1200), "score": Score(), "at": at, "bars": bars, "reach": reach,
        "post": reach.argmin(axis=0), "close": reach.min(axis=0), "cell": cell @ np.array([25, 5, 1]),
        "tile": rng.random(125), "hue": rng.integers(0, 5, 125), "text": text,
        "line": at.quarter + 4 * (y > 0), "rail": (np.abs(y) > 1.12),
        "words": rng.random((8, 24)) > 0.36,
        "blocks": [], "turn": 0, "jump": 9.0, "hit": 0.0, "dot": 9.0, "snap": 0.0, "burst": 9.0,
        "beat": 0, "swear": rng.integers(0, 6, 4), "typed": 9.0, "weight": 0.5, "calm": False, "drift": 0.0,
    }


def mark(st, post, bounce, squash=0.0, flip=False):
    """An exclamation mark on one post. Hard sides, a wedge above and a dot below."""
    y = st["at"].up
    y = 1 - y if flip else y
    r = st["reach"][post]
    wedge = (y > 0.36 + 0.16 * squash) & (r < 0.12 + 0.50 * np.clip(y - 0.3, 0, 1))
    dot = np.hypot(r, (y - 0.06 - 0.17 * bounce) * 2.6) < 0.33
    return (wedge | dot).astype(np.float32)


def paint(rgb, light, colour):
    """Add a shape in one colour, touching only the lights it needs."""
    on = np.flatnonzero(light)
    rgb[on] += light[on, None].astype(np.float32) * np.asarray(colour, np.float32)


def symbol(st, post, kind):
    """What a comic uses instead of the word: ! # % * = :"""
    y, r = st["at"].up, st["reach"][post]
    if kind == 0:
        return mark(st, post, 0)
    on = {1: (y * 4.5 % 1 < 0.5) & (r < 0.45),
          2: (np.hypot(r, (y - 0.08) * 2.6) < 0.42) | (np.hypot(r, (y - 0.92) * 2.6) < 0.42),
          3: np.hypot(r, (y - 0.5) * 2.6) < 0.62,
          4: (np.abs(np.abs(y - 0.5) - 0.17) < 0.08) & (r < 0.5),
          5: (y > 0.55) & (r < 0.6)}[kind]
    return on.astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span * (0 if f.freeze else 1)
    pal = [c[k] for k in CLASH]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["blocks"].clear()
        st.update(jump=9.0, burst=9.0, beat=0, weight=0.5, calm=False, typed=9.0, hit=0.0, snap=0.0)
    if ear.beat:
        st["beat"] += 1
        st["dot"] = st["typed"] = 0.0
        if st["beat"] % 8 == 0:
            st["swear"] = f.cube.rng.integers(0, 6, 4)
    if ear.kick:
        st["dot"] = 0.0
    if ear.snap:
        st["snap"] = 1.0
    if s.drop or f.pad["bleep"].pressed:
        st["burst"] = 0.0
    for name in ("dot", "typed", "jump", "burst"):
        st[name] += beats
    st["snap"] *= np.exp(-beats / 0.5)
    st["hit"] *= np.exp(-beats / 0.6)
    st["drift"] += beats * (-1 if f.reverse else 1)
    n = st["beat"]
    bounce = np.sin(np.pi * min(1.0, st["dot"] / 0.7)) if st["dot"] < 0.7 else 0.0
    storm = s.storm > 0.45 and s.drops > 0 and (s.scene % 4 < 3 or s.since < 32)
    # The funk skips kicks all the time, so it's only a breakdown once the bass has gone too
    st["weight"] += (ear.rumble - st["weight"]) * (1 - np.exp(-beats / 5))
    st["calm"] = calm = s.calm > 4 and st["weight"] < (0.44 if st["calm"] else 0.37)
    word = f.knob["word"] * alive
    scene = s.scene % 4 if s.opened >= 32 else 0

    # --- the word ------------------------------------------------------------------
    if storm:
        flip = s.drops % 2 == 0
        # Crossed pairs shout in turn. The pair that's been shut up keeps only its dot.
        loud = (n // (1 if s.scene % 2 else 2)) % 2
        for p in range(4):
            shape = mark(st, p, bounce, -bounce, flip)
            if p % 2 != loud:
                low = 1 - g.up if flip else g.up
                shape = shape * (low < 0.33) * 0.7
            paint(rgb, shape * word, pal[(p + s.scene) % 5])
    elif calm:
        # Pixelated: big dumb squares, a few swapping on each beat
        level = (st["tile"] + 0.021 * np.floor(st["drift"] + 7 * st["tile"])) % 1.0
        on = np.where(level < 0.18, 0.16 + 2.4 * level, 0.0)[st["cell"]]
        rgb += np.array(pal)[st["hue"]][st["cell"]] * (on * word)[:, None]
        mid = HALF * np.array([np.sin(0.13 * st["drift"]), np.cos(0.09 * st["drift"]), np.sin(0.07 * st["drift"] + 1)])
        ghost = box(xyz - mid.astype(np.float32), 1.0, 0.45, 0.7)
        paint(rgb, skin(ghost, 0.10) * word * 0.8, c["paper"])
    elif scene == 0:
        p = n // 8 % 4
        paint(rgb, mark(st, p, bounce) * word * (0.6 + 0.4 * np.exp(-st["dot"])), c["paper"])
        if s.opened >= 16:
            paint(rgb, mark(st, (p + 2) % 4, 0, flip=True) * word * st["snap"], c["orange"])
    elif scene == 1:
        # Typed one symbol a beat, held for three, then rubbed out from the bottom
        q = n % 8
        for p in range(min(4, q + 1)):
            shape = symbol(st, p, int(st["swear"][p]))
            if q == 7:
                shape = shape * (g.up > st["typed"])
            fresh = np.exp(-st["typed"] / 0.4) if p == q else 0.0
            paint(rgb, shape * word * (0.5 + 0.7 * fresh), pal[(p + n // 8) % 5])
    elif scene == 2:
        # A page of text going past in jerks. The snare strikes a line out.
        shift = n // 2 + min(1.0, st["typed"] * 5) * (n % 2)
        place = ((st["text"] / HALF + 1) * 5 + shift).astype(int) % 24
        ink = st["words"][st["line"], place] & st["rail"]
        paint(rgb, ink * word * 0.55, c["paper"])
        struck = (st["line"] == (n // 2 * 3) % 8) & st["rail"]
        drawn = (st["text"] / HALF + 1) / 2 < ((n % 2) + st["typed"]) * 1.3
        rgb[struck & drawn] = c["orange"] * word * 0.9
    else:
        # Two sheets shove across the cube in steps, and clash where they cross
        ease = 1 - (1 - min(1.0, st["typed"] * 3)) ** 3
        def step(k):
            k = k % 6
            return (k if k < 4 else 6 - k) / 1.5 - 1
        a = step(n - 1) + (step(n) - step(n - 1)) * ease
        b = -(step(n // 2 + 1) if n % 2 else step(n // 2) + (step(n // 2 + 1) - step(n // 2)) * ease)
        one, two = np.abs(g.x - a) < 0.15, np.abs(g.up * 2 - 1 - b) < 0.15
        paint(rgb, (one & ~two) * word * 0.75, c["blue"])
        paint(rgb, (two & ~one) * word * 0.75, c["orange"])
        paint(rgb, (one & two) * word, c["acid"])

    # --- the drop: the box bursts ------------------------------------------------------
    if st["burst"] < 2.5:
        k = st["burst"]
        # Its walls hit the frame, then peel off along each edge to the corners
        open_ = np.abs(g.arm - np.clip(1 - k / 2, 0, 1)) < 0.16
        rgb *= np.clip(k - 1.2, 0, 1) ** 2
        paint(rgb, open_ * (1 - k / 2.5), c["acid"])
        paint(rgb, (g.arm < 0.55 * np.exp(-k)), c["pink"])
    rgb *= s.light

    # --- the censor ----------------------------------------------------------------------
    blocks = st["blocks"]
    count = 3 if storm else 1 if s.opened < 64 else 2
    gap = 0.45 if storm and s.drops > 1 else 0.7
    if h.note:
        st["hit"] = 1.0
        if st["jump"] > gap:
            st["jump"] = 0.0
            st["turn"] += 1
            taken = {b["to"] for b in blocks}
            free = [i for i in range(12) if i not in taken]
            to = int(free[int(f.cube.rng.integers(len(free)))])
            while len(blocks) > count:
                blocks.pop(0)
            if len(blocks) < count:
                mid, size = st["bars"][to]
                blocks.append({"mid": mid * 2.2, "size": size, "to": to, "age": 0.0, "hue": st["turn"] % 5})
            else:  # the one that's been there longest leaps
                b = blocks.pop(0)
                b.update(mid=b["now"][0], size=b["now"][1], to=to, age=0.0, hue=(b["hue"] + 2) % 5)
                blocks.append(b)
    quiet = h.since / s.span
    for i, b in enumerate(blocks):
        b["age"] += beats
        mid, size = st["bars"][b["to"]]
        k = min(1.0, b["age"] / 0.28)
        k = 1 + 2.4 * (k - 1) ** 3 + 1.4 * (k - 1) ** 2  # a slap: it goes past, then sits
        now = b["mid"] + (mid - b["mid"]) * k, b["size"] + (size - b["size"]) * k
        b["now"] = now
        newest = i == len(blocks) - 1
        away = 1 + 0.9 * np.clip((quiet - 3) / 1.5, 0, 1) ** 2  # nobody's talking: it slides off
        grow = 1 + 0.16 * st["hit"] * newest
        d = box(xyz - (now[0] * away).astype(np.float32), *(now[1] * grow))
        moat = np.clip((d - 0.13) / 0.03, 0, 1)
        cut = np.flatnonzero(moat < 1)
        rgb[cut] *= moat[cut, None].astype(np.float32)
        bright = (0.62 + 0.38 * st["hit"] if newest else 0.42) * f.knob["censor"] * alive
        if f.pad["uncensored"].held:
            bright = 0.0
        paint(rgb, inside(d) * bright * s.hero_light, pal[b["hue"]])
    f.light("bleep", c["acid"], 0.3 + 0.7 * st["hit"])
