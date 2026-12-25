"""Eight security cameras, one in each corner, and one pink figure who is never where they look.

The voice is the figure: a pink length of light that slips on along the frame at each sung note,
trailing a violet veil. In a verse one camera's narrow beam hunts her, a beat behind. In the
breakdown the power is low: a cold searchlight turns and she drifts from post to post behind it.
The drop is a trap that misses. Red dots creep out of all eight cameras, a step a beat, white
brackets squeeze her, and on the one she's gone to the far side, leaving a ghost for them to catch.
Then crossed sheets of red scan the hall with her shadow cut out of them, then the dots tail her.
She has one double to fool them in the first drop and three in the second. After that she wins the
cameras over, one for every miss, until they all shine pink.
"""
from collections import deque

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Watch Me", "artist": "Biig Piig", "bpm": 126, "seconds": 220}
SWATCHES = {"rec": "#ff1000", "pink": "#ff2e9a", "skin": "#ffb4dc", "veil": "#7a18d8", "cctv": "#7fb4d0"}
KNOBS = {"figure": Knob(1.0, 0.2, 1.4), "cameras": Knob(1.0, 0, 1.4), "veil": Knob(0.6, 0, 1.2)}
PADS = {"slip": Pad("fire", "pink"), "blind": Pad("hold", "veil")}
MIRRORS = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], np.float32)  # her doubles


def _way(p, q, half):
    """Corners to pass on the way from p to q, both on the frame, without leaving it."""
    p, q = np.array(p, float), np.array(q, float)
    a, b = int(np.abs(p).argmin()), int(np.abs(q).argmin())
    sp, sq = np.where(p < 0, -half, half), np.where(q < 0, -half, half)
    stops = [p]
    if a != b or any(sp[i] != sq[i] for i in range(3) if i != a):
        here = sp.copy()
        if a != b:
            here[a] = sq[a]
        stops.append(here.copy())
        for i in range(3):
            if i != b and here[i] != sq[i]:
                here[i] = sq[i]
                stops.append(here.copy())
    stops.append(q)
    stops = np.array(stops)
    return stops, np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(stops, axis=0), axis=1))))


def _along(way, q):
    stops, far = way
    return np.array([np.interp(q * far[-1], far, stops[:, i]) for i in range(3)])


def setup(cube):
    half = float(np.abs(cube.corner_xyz).max())
    mids = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                     if abs(x) + abs(y) + abs(z) == 2], float) * half
    at = Place(cube)
    cams = np.asarray(cube.corner_xyz, np.float32)
    off = cube.xyz - cams[at.near]
    dist = np.linalg.norm(off, axis=1)
    return {"hero": Hero("voice", 250, 900), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "half": half, "flat": np.ascontiguousarray(cube.xyz.T, np.float32),
            "far": np.square(cube.xyz).sum(axis=1).astype(np.float32), "mids": mids, "cams": cams, "look": (off / (dist[:, None] + 1e-4)).astype(np.float32), "dist": dist.astype(np.float32),
            "her": np.array([half, 0.0, half]), "goal": None, "gone": 1.0, "pace": 1.0, "turn": 1,
            "veil": np.zeros(cube.n, np.float32), "ghost": np.array([half, 0.0, half]), "faded": 9.0,
            "n": 0, "beat": 9.0, "rest": 9.0, "past": deque(maxlen=400), "clock": 0.0,
            "size": 0.5, "scan": 0.0, "cam": 0, "aim": np.zeros(3), "won": 0, "twirl": 0.0,
            "eyes": np.zeros(8), "dash": np.sin(cube.xyz.sum(axis=1) * 26) > 0, "storming": False}


def _slip(s, spot):
    """Gone from here, there at once. What's left behind is a ghost."""
    s["ghost"], s["faded"], s["rest"] = s["her"].copy(), 0.0, 0.0
    s["her"], s["goal"], s["size"] = np.array(spot, float), None, 0.1


def _glide(s, spot, beats):
    s["goal"], s["gone"], s["pace"] = _way(s["her"], spot, s["half"]), 0.0, beats


def _next(s, step=1):
    """The middle of an edge that touches hers, always a different way on."""
    mids, half = s["mids"], s["half"]
    gap = np.linalg.norm(mids - s["her"], axis=1)
    near = np.flatnonzero((gap > 0.9 * half) & (gap < 1.75 * half))
    s["turn"] += step
    return mids[near[(s["turn"] * 3) % len(near)]] if len(near) else mids[0]


def render(f, rgb):
    st, h, g, c, k = f.state, f.state["hero"], f.state["at"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, xyz, half = s.ear, st["xyz"], st["half"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["past"].clear()
        st["veil"][:] = 0
        st.update(goal=None, faded=9.0, won=0, n=0, storming=False)
    st["clock"] += beats
    st["beat"] += beats
    st["rest"] += beats
    st["faded"] += beats
    alive = min(1.0, 4 * f.energy)
    storming = s.storm > 0.6
    if s.drop or storming != st["storming"]:
        st["n"] = 0
        st["storming"] = storming
    elif ear.beat:
        st["n"] += 1
    if ear.beat or s.drop:
        st["beat"] = 0.0
    n, tick = st["n"], min(1.0, st["beat"])
    ease = 1 - (1 - min(1.0, tick * 2.6)) ** 3  # a servo: a quick step, then still
    act = max(1, s.drops)
    scene = n // 32 % 3 if storming else -1
    floating = not storming and s.calm > 3
    if s.drop and act < 3:
        st["won"] = 0

    # --- where she goes ------------------------------------------------------------------
    fresh = ear.beat or s.drop
    if s.drop or f.pad["slip"].pressed:
        _slip(st, st["mids"][np.linalg.norm(st["mids"] + st["her"], axis=1).argmin()])
    elif scene == 0:
        if fresh and n % 4 == 0:
            far = st["mids"][np.argsort(np.linalg.norm(st["mids"] + st["her"], axis=1))]
            _slip(st, far[(n // 4) % 3])
            if act >= 3:
                st["won"] = min(8, st["won"] + 1)
    elif scene == 2:
        if st["goal"] is None:
            _glide(st, _next(st), 1.5)
    elif floating:
        # Always on a post the searchlight has already left
        lamp = st["scan"] % 1.0
        here = np.arctan2(st["her"][2], st["her"][0]) / (2 * np.pi)
        if st["goal"] is None and (lamp - here) % 1.0 > 0.72 or np.abs(st["her"][1]) > 0.95 * half:
            if st["goal"] is None:
                a = 2 * np.pi * ((np.floor(((lamp + 0.5) % 1.0) * 4) + 0.5) / 4)
                _glide(st, [half * np.sign(np.cos(a)), 0.25 * half, half * np.sign(np.sin(a))], 5.0)
    elif scene < 0 and h.note and st["goal"] is None and st["rest"] > 1:
        _glide(st, _next(st), 1.6)
    if h.note:
        st["twirl"] = 1.0
    st["twirl"] *= np.exp(-beats / 0.45)
    if st["goal"] is not None:
        st["gone"] = min(1.0, st["gone"] + beats / st["pace"])
        q = st["gone"]
        st["her"] = _along(st["goal"], q if scene == 2 else q * q * (3 - 2 * q))
        if q >= 1:
            st["goal"], st["rest"] = None, 0.0

    # --- the sheets of light: she's off as soon as one comes near -------------------------------
    st["scan"] += beats * (1 / 16 if floating else 1 / 12)
    sheets = []
    if scene == 1:
        turn = 2 * np.pi * st["scan"]
        for roll, pitch in ((turn, 0.35), (-0.7 * turn, 1.3))[:1 if n % 32 < 8 else 2]:
            sheets.append((roll, pitch))
        close = min(abs(float(turned(st["her"][None], 0.4, p, r)[0, 1])) for r, p in sheets)
        if close < 0.45 and st["rest"] > 1.5 and fresh:
            safe = np.min([np.abs(turned(st["mids"], 0.4, p, r)[:, 1]) for r, p in sheets], axis=0)
            _slip(st, st["mids"][safe.argmax()])

    st["past"].append((st["clock"], st["her"].copy()))
    squeeze = (1.0, 0.72, 0.46, 0.24)[n % 4] if scene == 0 else 0.62 if scene == 1 else 0.34
    if floating:
        squeeze = 0.42 + 0.10 * np.sin(st["clock"] * np.pi / 8)
    st["size"] += (squeeze * half - st["size"]) * (1 - np.exp(-beats / 0.12))
    size = st["size"] + (0.22 * st["twirl"] if scene != 0 else 0)

    def spot(p, r, edge=0.02):
        """Hard-edged balls of light round one place or several, the brightest where they meet."""
        p = np.atleast_2d(np.asarray(p, np.float32))
        gap = st["far"] + np.square(p).sum(axis=1)[:, None] - 2 * (p @ st["flat"])
        return np.clip(0.5 + (r * r - gap.min(axis=0)) / (4 * r * edge), 0, 1)

    doubles = 1 if not storming else 4 if act > 1 and scene == 0 else 2
    all_of = MIRRORS[:doubles]
    body = spot(st["her"] * all_of, size)

    # --- the cameras -------------------------------------------------------------------------
    blind = 1 - f.pad["blind"].held
    red = np.zeros(g.n, np.float32)
    warm = np.zeros(g.n, np.float32)
    white = np.zeros(g.n, np.float32)
    awake = 8 if s.drops or s.opened == 0 or s.opened > 7 else s.opened
    st["eyes"] *= np.exp(-beats / 0.5)
    if ear.beat:
        if storming:
            st["eyes"][[i for i in range(8) if (bin(i).count("1") + n) % 2 == 0]] = 0.8
        else:
            st["eyes"][(n * 3) % 8] = 1.0
    # Each eye is a small lens, and a pupil that turns to face her
    to = st["her"] - st["cams"]
    to /= np.linalg.norm(to, axis=1)[:, None] + 1e-4
    facing = np.einsum("ij,ij->i", st["look"], to[g.near])
    lens = st["dist"] < 0.13
    pupil = (st["dist"] < 0.40) & (facing > 0.72)
    eye = st["eyes"][g.near]
    on = (g.near * 5 % 8 < awake)
    red += on * (lens * (0.30 + 0.7 * eye) + pupil * (0.12 + 0.75 * eye) * (0.3 if floating else 1))
    if storming:  # on the beat four cameras fire, then the other four
        red = np.maximum(red, (st["dist"] < 0.46) * np.clip(1.3 * eye - 0.1, 0, 1))

    if scene == 0:
        # Dots creep from every camera, a step a beat, and close on the place she has just left
        step = n % 4
        reach = (0.0, 0.34, 0.68, 0.93)
        dots, gone = [], 1.0
        for i, cam in enumerate(st["cams"]):
            her = st["her"] * MIRRORS[i % doubles]
            if step == 0:
                q, aim = 0.93 + 0.07 * ease, st["ghost"] * MIRRORS[i % doubles]
                gone = np.clip(1.4 - tick * 1.4, 0, 1)
            else:
                q, aim = reach[step - 1] + (reach[step] - reach[step - 1]) * ease, her
            start = cam.astype(float).copy()
            start[int(np.abs(aim).argmin())] *= 0.999
            # From a corner, go across first and along her edge last
            b = int(np.abs(aim).argmin())
            stops, here = [start], start.copy()
            for j in range(3):
                if j != b and np.sign(here[j]) != np.sign(aim[j]):
                    here[j] = aim[j]
                    stops.append(here.copy())
            stops.append(np.asarray(aim, float))
            stops = np.array(stops)
            far = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(stops, axis=0), axis=1))))
            dots.append(_along((stops, far), q))
        red = np.maximum(red, spot(dots, 0.30) * gone)
        if step:  # the brackets close in
            white = spot(st["her"] * all_of, size + 0.19) * (1 - spot(st["her"] * all_of, size + 0.04))
    elif scene == 1:
        cut = np.zeros(g.n, np.float32)
        for roll, pitch in sheets:
            cut = np.maximum(cut, inside(slab(turned(xyz, 0.4, pitch, roll), 0.15)))
        shade = spot(st["her"] * all_of, size + 0.35)
        red = np.maximum(red, cut * (0.65 + 0.35 * (1 - tick)) * (1 - shade))
    elif scene == 2:
        # The dots tail her in single file. They hop on half beats, and never close the gap.
        if st["past"]:
            when = np.array([p[0] for p in st["past"]])
            tail = []
            for i in range(8):
                j = min(len(when) - 1, int(np.searchsorted(when, st["clock"] - 0.7 - 0.34 * i)))
                if when[0] <= st["clock"] - 0.7 - 0.34 * i:
                    tail.extend(st["past"][j][1] * all_of)
            if tail:
                red = np.maximum(red, spot(tail, 0.16))
    elif floating:
        lamp = np.abs((g.around - st["scan"] + 0.5) % 1.0 - 0.5)
        beam = inside((lamp - 0.035) * 4, 0.02)
        rgb += c["cctv"] * (beam * 0.5 * alive)[:, None]
    else:
        # One camera at a time throws a narrow beam at where she was a beat ago
        if ear.beat and n % 8 == 0:
            away = np.linalg.norm(st["cams"] - st["her"], axis=1)
            st["cam"] = int(np.argsort(away)[-1 - (n // 8) % 3])
            st["aim"] = -st["her"]
        st["aim"] = st["aim"] + (st["her"] - st["aim"]) * (1 - np.exp(-beats / 1.6))
        eye_at = st["cams"][st["cam"]]
        d = st["aim"] - eye_at
        d = d / (np.linalg.norm(d) + 1e-4)
        rel = xyz - eye_at
        down = rel @ d.astype(np.float32)
        wide = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", rel, rel) - down * down))
        ray = inside(wide - 0.05 - 0.11 * np.maximum(down, 0)) * (down > 0)
        red = np.maximum(red, ray * 0.8 * alive * (1 - spot(st["her"], size + 0.25)))

    if st["won"]:
        theirs = g.near * 3 % 8 < st["won"]
        warm = red * theirs
        red = red * ~theirs
    red *= (0.35 + 0.65 * alive) * k["cameras"] * blind * (1 - 0.35 * h.shine * (scene < 0))
    warm *= k["cameras"] * blind
    rgb += c["rec"] * red[:, None] + (0.55 * c["skin"] + 0.45 * c["pink"]) * warm[:, None]
    rgb += c["cctv"] * (white * 1.0 * blind)[:, None]

    # What she leaves behind: the ghost, dashed, for a beat
    if st["faded"] < 1.5:
        rgb += c["veil"] * (spot(st["ghost"] * all_of, 0.75) * st["dash"] * 0.8 * (1 - st["faded"] / 1.5))[:, None]
    rgb *= s.light

    # --- her, last and on top -----------------------------------------------------------------
    glow = (0.35 + 0.65 * max(h.level * h.shine, st["twirl"], 0.7 * storming)) * alive * k["figure"] * s.hero_light
    st["veil"] *= np.exp(-beats / (3.0 if floating else 0.9))
    st["veil"][st["veil"] < 0.2] = 0  # it ends, it doesn't haze
    np.maximum(st["veil"], body * glow, out=st["veil"])
    rgb *= (1 - body)[:, None]
    rgb += c["veil"] * (st["veil"] * (1 - body) * k["veil"] * s.hero_light)[:, None]
    # A pale heart that sways up and down her as she sings
    sway = st["her"] + 0.45 * size * np.sin(st["clock"] * np.pi / 2) * (np.arange(3) == np.abs(st["her"]).argmin())
    heart = spot(sway * all_of, 0.10 + 0.22 * max(h.level * h.shine, st["twirl"]), 0.05) * body
    rgb += (c["pink"] * (1 - heart[:, None]) + c["skin"] * heart[:, None]) * (body * glow)[:, None]
