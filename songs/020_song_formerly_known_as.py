"""A swear word the cube keeps trying to say, and a censor who won't let it.

The word is an exclamation mark: a post is its stem, wide at the top, then a gap, and the corner
underneath is its dot. The dot bounces on the kick. The voice is the censor: each phrase slaps a
flat, loud bar over one edge of the cube, with a black moat round it that blots out whatever was
there, and the next note makes it jump out of the way to another edge in a colour that clashes.

It starts with only the dot, then one lone "!" and one short bar. Every eight bars the scene
changes: a comic-book swear typed one symbol a beat round the four posts, a page of text where the
censor is only the outline of a bar round a black hole, two tilted slabs that jerk past each other
and clash where they cross, and a "!" whose dot won't stay under its stem. When the bass thins out
the cube is pixelated, like a blurred-out face, and the voice lights an empty box tumbling through it.

Before the drop every stem is swallowed and only the four dots are left. Then a colossal bleep: one
slanted acid bar as big as half the cube, and a beat later a second one across it. After it the posts
swear in crossed pairs while their dots run loose along the frame, then a solid turns through the
words and changes the colour of whatever it swallows, and at the end only the runaway dots are left.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, skin, slab, turned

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
        "loose": Walkers(cube, 4), "say": 0.0,
    }


def mark(st, post, bounce, squash=0.0, flip=False, parts="both"):
    """An exclamation mark on one post. Hard sides, a wedge above and a dot below."""
    y = st["at"].up
    y = 1 - y if flip else y
    r = st["reach"][post]
    wedge = (y > 0.36 + 0.16 * squash) & (r < 0.12 + 0.50 * np.clip(y - 0.3, 0, 1))
    dot = np.hypot(r, (y - 0.06 - 0.17 * bounce) * 2.6) < 0.33
    on = dot if parts == "dot" else wedge if parts == "stem" else wedge | dot
    return on.astype(np.float32)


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
    st["say"] += (h.level - st["say"]) * (1 - np.exp(-beats / 0.15))
    n = st["beat"]
    bounce = np.sin(np.pi * min(1.0, st["dot"] / 0.7)) if st["dot"] < 0.7 else 0.0
    storm = s.storm > 0.45 and s.drops > 0 and (s.scene % 4 < 3 or s.since < 32)
    # The beat never stops in this one, so a breakdown is when the bass has thinned out
    st["weight"] += (ear.rumble - st["weight"]) * (1 - np.exp(-beats / 10))
    st["calm"] = calm = s.opened >= 48 and s.since > 40 and st["weight"] < (0.42 if st["calm"] else 0.36)
    word = f.knob["word"] * alive
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    begun = s.opened >= 32 or s.opened >= 4 and kind not in ("", "intro")
    scene, lap = (s.scene % 4 if begun else 0), s.scene // 4
    gulp = 1 < s.togo < 6  # the breath before the drop
    loose = storm and not gulp
    if loose:  # each beat the dots dash along most of an edge, then stop to look round
        ease = lambda v: 1 - (1 - min(1.0, v * 1.7)) ** 2
        st["loose"].move(max(0.0, ease(st["typed"]) - ease(max(0.0, st["typed"] - beats))))

    # --- the word ------------------------------------------------------------------
    if gulp:
        # The stems are gone. One more dot holds its breath on each beat.
        for p in range(4):
            if p >= s.togo - 2:
                paint(rgb, mark(st, p, 0, parts="dot") * word, c["paper"])
    elif storm:
        flip, act = s.drops % 2 == 0, s.scene % 4
        # Crossed pairs shout in turn. What's left of the others is running about.
        loud = (n // 2) % 2
        if act < 2:
            for p in range(4):
                if p % 2 == loud:
                    paint(rgb, mark(st, p, 0, -bounce, flip != (act == 1 and p > 1), "stem") * word,
                          pal[(p + s.scene) % 5])
        if act == 1:
            # A solid turns through the words: they come out the other side in a different colour
            turn = np.floor(st["drift"]) * 0.35 + 0.35 * min(1.0, st["typed"] * 3)
            solid = box(turned(xyz, turn, 0.6, 0.35), 1.7, 0.42, 1.7)
            hot = np.flatnonzero((solid < 0) & (rgb.max(axis=1) > 0.05))
            rgb[hot] = c["acid"] * word
            paint(rgb, (np.abs(solid) < 0.07) * word, c["blue"])
        near = st["loose"].light(0.46 if act == 2 else 0.36).max(axis=1)
        paint(rgb, (near > 0.15) * word, c["paper"])
    elif calm:
        # Pixelated: big dumb squares, a few swapping on each beat
        level = (st["tile"] + 0.021 * np.floor(st["drift"] + 7 * st["tile"])) % 1.0
        on = np.where(level < 0.13, 0.12 + 1.8 * level, 0.0)[st["cell"]]
        rgb += np.where((st["hue"] == 0)[st["cell"], None], c["pink"], c["blue"]) * (on * word)[:, None]
        d = st["drift"]
        mid = 0.5 * np.array([np.sin(0.13 * d), np.cos(0.09 * d), np.sin(0.07 * d + 1)])
        ghost = box(turned(xyz, 0.05 * d, 0.5 + 0.2 * np.sin(0.06 * d), 0.4, mid), 1.25, 0.6, 0.85)
        paint(rgb, (np.abs(ghost) < 0.05 + 0.13 * st["say"]) * word * (0.3 + 0.7 * st["say"]), c["paper"])
    elif scene == 0:
        p = n // 8 % 4
        if lap and begun:
            # The dot won't stay under its stem: it hops from foot to foot
            paint(rgb, mark(st, p, 0, parts="stem") * word * 0.8, pal[(lap + p) % 5])
            paint(rgb, mark(st, (p + n) % 4, bounce, parts="dot") * word, c["paper"])
        else:
            paint(rgb, mark(st, p, bounce, parts="both" if s.opened >= 8 else "dot")
                  * word * (0.6 + 0.4 * np.exp(-st["dot"])), c["paper"])
        if s.opened >= 16:
            paint(rgb, mark(st, (p + 2) % 4, 0, flip=True) * word * st["snap"], c["orange"])
    elif scene == 1:
        # Typed one symbol a beat, held for three, then rubbed out from the bottom
        q = n % 8
        for p in range(min(4, q + 1)):
            at = (p * (3 if lap % 2 else 1) + lap) % 4  # the next swear is typed the other way round
            shape = symbol(st, at, int(st["swear"][p]))
            if q == 7:
                shape = shape * (g.up > st["typed"])
            fresh = np.exp(-st["typed"] / 0.4) if p == q else 0.0
            paint(rgb, shape * word * (0.5 + 0.7 * fresh), pal[(p + n // 8) % 5])
    elif scene == 2:
        # A page of text going past in jerks. The snare strikes a line out.
        shift = n // 2 + min(1.0, st["typed"] * 5) * (n % 2)
        place = ((st["text"] / HALF + 1) * 5 + shift).astype(int) % 24
        ink = st["words"][st["line"], place] & st["rail"]
        if lap:  # by now every other line has been cut
            ink &= st["line"] % 2 == n // 8 % 2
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
        lean = -1 if lap % 2 else 1
        one = slab(turned(xyz, 0.4, 0.0, 1.0 * lean, (1.1 * a, 0, 0)), 0.24) < 0
        two = slab(turned(xyz, 0.4, 0.5 * lean, -0.3, (0, 1.1 * b, 0)), 0.24) < 0
        paint(rgb, (one & ~two) * word * 0.9, c["blue"] if lap % 2 == 0 else c["pink"])
        paint(rgb, (two & ~one) * word * 0.9, c["orange"] if lap % 2 == 0 else c["green"])
        paint(rgb, (one & two) * word, c["acid"])

    # --- the drop: one colossal bleep -------------------------------------------------
    if st["burst"] < 4:
        k, again = st["burst"], s.drops > 0 and s.drops % 2 == 0
        # A slanted bar half the size of the cube. On the next beat another lands across it, then
        # both shut like eyelids. Nothing else is on. A later drop stands the first bar on its end.
        rgb *= k > 3
        shut = np.clip((k - 2) / 1.6, 0, 1) ** 2
        big = slab(turned(xyz, 0.5, 0.0, -1.15 if again else 0.62), ((0.66 if again else 0.55) if k < 1 else 0.44) * (1 - shut) + 0.12 * np.exp(-k * 5)) < 0
        if k < 1:
            paint(rgb, big, c["acid"])
        else:
            other = slab(turned(xyz, 0.5, 0.25, 0.45 if again else -0.95), 0.32 * (1 - shut)) < 0
            paint(rgb, big & ~other, c["acid"])
            paint(rgb, other & ~big, c["green"] if again else c["pink"])
            paint(rgb, big & other, c["blue"])
    rgb *= s.light

    # --- the censor ----------------------------------------------------------------------
    blocks = st["blocks"]
    count = (3, 1, 1, 2)[s.scene % 4] if storm else 2 if begun and scene in (1, 3) else 1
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
        away = 1 + 0.9 * (1 if gulp or calm or st["burst"] < 3 else np.clip((quiet - 3) / 1.5, 0, 1) ** 2)  # nobody's talking: it slides off
        grow = 1 + 0.16 * st["hit"] * newest
        long = now[1] * grow
        if newest:  # it's as long as the syllable is loud
            long[int(np.argmax(size))] *= 0.5 + 0.55 * min(1.0, st["say"] * 1.3)
        d = box(xyz - (now[0] * away).astype(np.float32), *long)
        moat = np.clip((d - 0.13) / 0.03, 0, 1)
        cut = np.flatnonzero(moat < 1)
        rgb[cut] *= moat[cut, None].astype(np.float32)
        bright = (0.5 + 0.5 * st["hit"] if newest else 0.35) * f.knob["censor"] * alive
        if f.pad["uncensored"].held:
            bright = 0.0
        if begun and scene == 2 and not storm:  # on the page it's a hole with a hard rim
            shape, hue = np.abs(d + 0.05) < 0.07, c["pink"]
        else:
            shape, hue = inside(d), pal[b["hue"]] if begun else c["pink"]
        paint(rgb, shape * bright * s.hero_light, hue)
    f.light("bleep", c["acid"], 0.3 + 0.7 * st["hit"])
