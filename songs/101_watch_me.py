"""Eight security cameras, one in each corner, and one pink figure who is never where they look.

The voice is the figure: a pink length of light that slips on along the frame at each sung note,
trailing a violet veil. In a verse one camera's narrow beam hunts her, a beat behind. In the
breakdown the power is low: a cold searchlight turns and she drifts from post to post behind it.
A pale heart jumps up and down her with the tune, note by note.
Each drop is a different shape around her that shuts in four steps: a ball inside a red iris, crosshairs
that turn pale where they meet, a pink and red bullseye that opens from the middle, and four corners that trade places
with the other four. Between them the trap keeps missing. Red dots creep out of the cameras, a step a
beat, white brackets squeeze her, and on the one she's gone, leaving a ghost. Sheets scan the hall with
her shadow cut out of them, and the dots tail her. In the third chorus two cameras have crossed over and
throw pink beams through the red sheet; every miss wins another, until in the last one they're all hers.
"""
from collections import deque

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Watch Me", "artist": "Biig Piig", "bpm": 126, "seconds": 220}
SWATCHES = {"rec": "#ff1000", "pink": "#ff2e9a", "skin": "#ffb4dc", "veil": "#7a18d8", "cctv": "#7fb4d0"}
KNOBS = {"figure": Knob(1.0, 0.2, 1.4), "cameras": Knob(1.0, 0, 1.4), "veil": Knob(0.6, 0, 1.2)}
PADS = {"slip": Pad("fire", "pink"), "blind": Pad("hold", "veil")}
SHOW = {1: (0, 1, 2), 2: (0, 2, 1), 3: (3, 2, 0), 4: (1, 0, 3)}  # trap, sheets, tail, beams, by chorus
SHUT = (1.0, 0.70, 0.42, 0.18, 0.0)  # how open the shape of a drop is, beat by beat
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
            "eyes": np.zeros(8), "dash": np.sin(cube.xyz.sum(axis=1) * 26) > 0, "storming": False, "tune": 0.0}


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
    scene = SHOW[(act - 1) % 4 + 1][n // 32 % 3] if storming else -1
    floating = not storming and s.calm > 3
    if s.drop and act < 3:
        st["won"] = 0
    if storming and act >= 3 and ear.beat and n % 4 == 0:
        st["won"] = min(8, st["won"] + 1)
    hit = s.since if s.drops and s.since < 4 else 9.0

    # --- where she goes ------------------------------------------------------------------
    fresh = ear.beat or s.drop
    if s.drop or f.pad["slip"].pressed:
        _slip(st, st["mids"][np.linalg.norm(st["mids"] + st["her"], axis=1).argmin()])
        if s.drop:
            st["faded"] = -1.0  # the ghost shows once the first beat is over
    elif scene == 0:
        if fresh and n % 4 == 0:
            far = st["mids"][np.argsort(np.linalg.norm(st["mids"] + st["her"], axis=1))]
            _slip(st, far[(n // 4) % 3])
    elif scene == 3:
        if fresh and n % 8 == 0:
            _slip(st, st["mids"][np.linalg.norm(st["mids"] + st["her"], axis=1).argsort()[n // 8 % 3]])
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
        st["tune"] = float(np.clip((h.pitch - 0.32) / 0.14, -1, 1)) * (1 if h.pitch > 0 else 0)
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
    if scene in (1, 3):
        turn = 2 * np.pi * st["scan"]
        for roll, pitch in ((turn, 0.35), (-0.7 * turn, 1.3))[:1 if scene == 3 or n % 32 < 8 else 2]:
            sheets.append((roll, pitch))
    if scene == 1:
        close = min(abs(float(turned(st["her"][None], 0.4, p, r)[0, 1])) for r, p in sheets)
        if close < 0.45 and st["rest"] > 1.5 and fresh:
            safe = np.min([np.abs(turned(st["mids"], 0.4, p, r)[:, 1]) for r, p in sheets], axis=0)
            _slip(st, st["mids"][safe.argmax()])

    st["past"].append((st["clock"], st["her"].copy()))
    squeeze = (0.80, 0.62, 0.42, 0.24)[n % 4] if scene == 0 else 0.62 if scene == 1 else 0.34
    if floating:
        squeeze = 0.42 + 0.10 * np.sin(st["clock"] * np.pi / 8)
    st["size"] += (squeeze * half - st["size"]) * (1 - np.exp(-beats / 0.12))
    size = st["size"] + (0.12 if scene == 0 else 0.22) * st["twirl"]

    def spot(p, r, edge=0.02):
        """Hard-edged balls of light round one place or several, the brightest where they meet."""
        p = np.atleast_2d(np.asarray(p, np.float32))
        gap = st["far"] + np.square(p).sum(axis=1)[:, None] - 2 * (p @ st["flat"])
        return grown(gap.min(axis=0), r, edge)

    def grown(gap, r, edge=0.02):
        return np.clip(0.5 + (r * r - gap) / (4 * r * edge), 0, 1)

    doubles = 1 if not storming or hit < 4 or scene in (1, 3) and act > 2 else min(act + 1, 4) if scene == 0 else 2
    all_of = MIRRORS[:doubles]
    hers_at = (st["her"] * all_of).astype(np.float32)
    round_her = (st["far"] + np.square(hers_at).sum(axis=1)[:, None] - 2 * (hers_at @ st["flat"])).min(axis=0)
    body = grown(round_her, size)

    # --- the cameras -------------------------------------------------------------------------
    blind = 1 - f.pad["blind"].held
    red = np.zeros(g.n, np.float32)
    warm = np.zeros(g.n, np.float32)
    white = np.zeros(g.n, np.float32)
    hers = np.zeros(g.n, np.float32)
    pale = np.zeros(g.n, np.float32)

    def beam_from(cam, aim, spread):
        """A camera's narrow, hard-sided beam."""
        eye_at = st["cams"][cam]
        d = aim - eye_at
        d = d / (np.linalg.norm(d) + 1e-4)
        rel = xyz - eye_at
        down = rel @ d.astype(np.float32)
        wide = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", rel, rel) - down * down))
        return inside(wide - 0.05 - spread * np.maximum(down, 0)) * (down > 0)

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
            white = grown(round_her, size + 0.19) * (1 - grown(round_her, size + 0.04))
    elif scene in (1, 3):
        cuts = [inside(slab(turned(xyz, 0.4, pitch, roll), 0.17)) for roll, pitch in sheets]
        if scene == 3:  # two cameras that are hers by now. They take a step towards her on every beat.
            st["aim"] = st["aim"] + (st["her"] - st["aim"]) * (1 - np.exp(-beats / 0.8)) * (tick < 0.5)
            away = np.argsort(np.linalg.norm(st["cams"] - st["her"], axis=1), kind="stable")
            cuts.append(np.maximum(beam_from(away[5], st["aim"], 0.16), beam_from(away[2], -st["aim"], 0.16)))
        shade = (1 - grown(round_her, size + 0.35)) * (0.7 + 0.3 * (1 - tick))
        cut = cuts[0] * shade
        other = cuts[1] * shade if len(cuts) > 1 else 0 * cut
        both = cut * other  # where two solids meet, the light turns pale
        pale = np.maximum(pale, np.sqrt(both))
        if act > 2:
            hers = np.maximum(hers, other * (1 - cut))
            red = np.maximum(red, cut * (1 - other))
        else:
            red = np.maximum(red, np.maximum(cut, other) * (1 - np.sqrt(both)))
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
        ray = beam_from(st["cam"], st["aim"], 0.11)
        red = np.maximum(red, ray * 0.8 * alive * (1 - spot(st["her"], size + 0.25)))

    if st["won"]:
        theirs = g.near * 3 % 8 < st["won"]
        warm = red * theirs
        red = red * ~theirs
    red *= (0.35 + 0.65 * alive) * k["cameras"] * blind * (1 - 0.35 * h.shine * (scene < 0))
    warm *= k["cameras"] * blind
    rgb += c["rec"] * red[:, None] + (0.55 * c["skin"] + 0.45 * c["pink"]) * warm[:, None]
    rgb += c["cctv"] * (white * 1.0 * blind)[:, None]
    if scene in (1, 3):
        rgb += c["pink"] * (hers * k["cameras"] * blind)[:, None] + c["skin"] * (pale * k["cameras"] * blind)[:, None]

    # What she leaves behind: the ghost, dashed, for a beat
    if 0 <= st["faded"] < 1.5:
        rgb += c["veil"] * (spot(st["ghost"] * all_of, 0.75) * st["dash"] * 0.8 * (1 - st["faded"] / 1.5))[:, None]
    rgb *= s.light
    hold = 0.2 if s.togo < 1 and s.since > 19 else 1.0  # and she all but goes out on the beat before

    # --- the drop: a big shape round her that shuts a step a beat --------------------------------
    if hit < 4:
        i = int(hit)
        q = SHUT[i] + (SHUT[i - 1] - SHUT[i]) * (1 - min(1.0, (hit - i) * 3)) ** 3 if i else 1.0
        gap = np.sqrt(np.square(xyz - st["her"].astype(np.float32)).sum(axis=1))
        shape, lit, ring = (act - 1) % 4, 0, 0
        if shape == 0:  # a ball of her inside a red iris
            lit, ring = inside(gap - 1.95 * q), skin(gap - 1.95 * q - 0.22, 0.12)
            mid = inside(gap - 0.6 * q)
        elif shape == 1:  # crosshairs, pale where the two arms meet
            a = inside(slab(turned(xyz, 0.5, 0.3, 0.75), 0.42 * q))
            b = inside(slab(turned(xyz, 0.5, 0.3, -0.85), 0.27 * q))
            lit, ring, mid = a, b * (1 - a), a * b
        elif shape == 2:  # a bullseye, opening from the middle
            band = (gap + 0.10) % 0.72
            lit = inside(np.abs(band - 0.36) - 0.20) * (gap > 3.4 * (1 - q)) * (gap < 2.78)
            ring = lit * ((gap + 0.10) // 0.72 % 2 == 1)
            lit, mid = lit - ring, lit * (gap < 0.62)
        else:  # four corners against the other four, trading on the beat
            tall = np.array([bin(j).count("1") % 2 == i % 2 for j in range(8)])[g.near]
            lit = inside(st["dist"] - np.where(tall, 1.02, 0.30) * (0.45 + 0.55 * q))
            mid = lit * tall * (st["dist"] > 0.62)
        rgb *= 0.0 if hit < 1 else (1 - np.maximum(lit, ring))[:, None]
        rgb += c["pink"] * (lit * (1 - mid))[:, None] + c["skin"] * mid[:, None] + c["rec"] * np.asarray(ring * np.ones(g.n))[:, None]

    # --- her, last and on top -----------------------------------------------------------------
    glow = (0.35 + 0.65 * max(h.level * h.shine, st["twirl"], 0.7 * storming)) * alive * k["figure"] * s.hero_light * hold
    st["veil"] *= np.exp(-beats / (3.0 if floating else 0.9))
    st["veil"][st["veil"] < (0.35 if storming else 0.2)] = 0  # it ends, it doesn't haze
    np.maximum(st["veil"], body * glow, out=st["veil"])
    rgb *= (1 - body)[:, None]
    rgb += c["veil"] * (st["veil"] * (1 - body) * k["veil"] * s.hero_light)[:, None]
    # A pale heart that jumps along her with the tune, a new place for each note
    sway = st["her"] + 0.62 * size * st["tune"] * (np.arange(3) == np.abs(st["her"]).argmin())
    heart = spot(sway * all_of, 0.10 + 0.22 * max(h.level * h.shine, st["twirl"]), 0.05) * body
    rgb += (c["pink"] * (1 - heart[:, None]) + c["skin"] * heart[:, None]) * (body * glow)[:, None]
