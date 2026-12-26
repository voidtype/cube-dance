"""A cello stood on its spike in the frame. The four posts are its strings, from the fat C (all four rods of
the post) to the thin A (one rod), and a single amber bow crosses them on a slant, changing direction with
every note. A note picks its string, and a white finger stops it: the string shivers in bright bellies below
the finger and is dark above it, while pale rosin falls from the bow. The body, red varnish burnt to amber at
its rim and cut by two f-holes, is only a breath on the kick until the drop, when all four strings are bowed
at once and it swells into view. Later passages are plucked, then crossed by a second bow the other way.

Before every drop the player strips it back to one trembling string. The second drop is all four strings
at full width under two bows, climbing through their harmonics. In the third, white fingers slide down all
of them together. In the last the strings snap: the loose ends whip round the roof and the floor in
opposite directions, and the red varnish turns to gold leaf.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cello Suite", "artist": "Bachelors of Science", "bpm": 175.0, "seconds": 374}
SWATCHES = {"gut": "#ffe2b0", "bow": "#ff9410", "rosin": "#e6e0ff", "varnish": "#a80c02", "burst": "#ff4a06",
            "leaf": "#a85c00", "gilt": "#ffc028", "ember": "#ff2a08"}
BRIDGE = -1.0


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    strings = []
    # Round the cube: thick C, G, D, thin A. Rods are the four chords of the post, outermost first.
    for (px, pz), rods in zip(((-1, 1), (1, 1), (1, -1), (-1, -1)), (4, 3, 2, 1)):
        chords = [(1.33, 1.33), (1.0, 1.33), (1.33, 1.0), (1.0, 1.0)][:rods]
        gap = np.stack([np.hypot(x * px - a, z * pz - b) for a, b in chords])
        idx = np.flatnonzero(gap.min(axis=0) < 0.07)
        side = np.where(gap[:, idx].argmin(axis=0) % 2, 1.0, -1.0)
        strings.append((idx, y[idx], side.astype(np.float32), np.flatnonzero((x * px > 0.9) & (z * pz > 0.9))))
    u = 0.94 * x + 0.34 * z
    rail = np.flatnonzero(np.abs(y) > 0.94)
    # How far along its own rail each light is, for the f-holes
    mid = np.minimum(np.abs(x), np.abs(z))[rail]
    low = y[rail] < 0
    reach = np.sqrt(x[rail] ** 2 + z[rail] ** 2)
    fhole = (np.abs(mid - 0.42 - 0.10 * np.sign(y[rail]) * (np.abs(y[rail]) - 1.15) / 0.15) < 0.055)
    # Whole posts with every rod, and how far round the cube each rail is, 0 to 4 with the strings at whole numbers
    thick = np.flatnonzero((np.abs(x) > 0.86) & (np.abs(z) > 0.86))
    whole = np.where(x[thick] < 0, np.where(z[thick] > 0, 0, 3), np.where(z[thick] > 0, 1, 2))
    front, back = z >= np.abs(x), -z >= np.abs(x)
    right = ~front & ~back & (x > 0)
    walk = np.where(front, (x + 1.3) / 2.6, np.where(right, 1 + (1.3 - z) / 2.6,
                    np.where(back, 2 + (1.3 - x) / 2.6, 3 + (z + 1.3) / 2.6))) % 4
    return {"thick": thick, "whole": whole, "ty": (y[thick] + 1.35) / 2.7, "walk": walk[rail].astype(np.float32),
            "nth": 0, "base": 0, "snap": np.full(4, 99.0), "bare": 0.0, "chord": 0.0, "hero": Hero("voice", 260, 1100), "score": Score(), "at": Place(cube), "strings": strings,
            "u": u, "u2": -0.34 * x + 0.94 * z, "y": y, "rail": rail, "low": low, "reach": reach, "fhole": fhole,
            "grain": rng.random(cube.n).astype(np.float32),
            "amp": np.zeros(4), "finger": np.full(4, 0.9), "tone": np.full(4, 2.0), "pluck": np.full(4, 9.0),
            "now": 0, "bow": 0.0, "way": 1.0, "swell": 0.0, "push": 0.0, "breath": 0.0, "fall": 0.0,
            "shake": 0.0, "weight": 0.0, "count": 0, "tutti": 0.0, "arrivals": 0, "beats": 0, "last": 99.0,
            "loud": 0.0, "usual": 0.0}


def which_drop(f, count):
    """Which drop of the song this is, even when it was mixed in halfway."""
    song = f.track
    if song is not None and song.phrases and song.elapsed is not None:
        n = sum(b.kind == "chorus" and a.kind != "chorus" and b.time <= song.elapsed + 0.5
                for a, b in zip(song.phrases, song.phrases[1:]))
        if n:
            return n
    return count


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, span = s.ear, s.span
    b = f.dt / span
    if f.discontinuity:
        v["amp"][:] = 0
        v["pluck"][:] = 9
        v.update(swell=0.0, push=0.0, tutti=0.0, weight=0.0, last=99.0, beats=0, nth=0, bare=0.0, chord=0.0)
        v["snap"][:] = 99
    alive = min(1.0, 5 * f.energy)
    v["weight"] += (s.drive - v["weight"]) * (1 - np.exp(-b / (0.6 if s.drive > v["weight"] else 3)))
    v["last"] += b
    # The weight may come back later than the deck's chorus, and that's a drop as well
    wave = f.audio.wave
    now = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else 0.0
    v["loud"] += (now - v["loud"]) * (1 - np.exp(-b / 0.7))
    leap = v["loud"] > 1.6 * v["usual"] and v["loud"] > 0.05 and v["usual"] > 0.02
    v["usual"] += (v["loud"] - v["usual"]) * (1 - np.exp(-b / 12))
    if s.drop or (ear.drop or leap and ear.beat and ear.rumble > 0.4) and v["last"] > 24 and (v["arrivals"] or s.opened > 48):
        v["last"], v["beats"], v["tutti"], v["push"] = 0.0, 0, 1.0, 1.0
        v["arrivals"] += 1
        v["amp"][:] = 1.0
        v["finger"][:] = (1.15, 0.75, 0.35, -0.05)
        v["tone"][:] = (1, 2, 3, 4)
        v["way"] = -v["way"]
        v["nth"] = which_drop(f, v["arrivals"]) if s.drop else 0
        v["base"] = {2: 2, 5: 2}.get(v["nth"], 0)
        v["chord"], v["bare"] = 1.0, 0.0
        v["snap"][:] = 0.0 if v["nth"] >= 5 else 99.0
    v["beats"] += ear.beat
    if v["last"] < 16:
        v["weight"] = 1.0
    full = v["weight"]
    scene = (v["beats"] // 32 + v["base"]) % 3 if full > 0.45 else 0
    plucked, crossed = scene == 1, scene == 2
    v["tutti"] *= np.exp(-b / 6)
    nth, gilded = v["nth"], v["nth"] >= 5
    if ear.beat and nth in (2, 3) and v["beats"] % 8 == 0 and v["last"] < 70:
        v["chord"] = max(v["chord"], 0.8)
    v["chord"] *= np.exp(-b / 7)
    if ear.beat and gilded and v["beats"] % (2 if v["last"] < 24 else 4) == 0 and 1.5 < v["last"] < 130:
        v["snap"][v["beats"] // (2 if v["last"] < 24 else 4) % 4] = 0.0  # and there goes another
    v["snap"] += b
    # The last bars before a drop: everything goes but one trembling string
    strip = float(np.clip((32 - s.togo) / 10, 0, 1)) if s.togo < 90 and s.since > 24 else 0.0
    v["bare"] += (strip - v["bare"]) * (1 - np.exp(-b / 0.8))
    rest_of = 1 - v["bare"]
    varnish, burst = (c["leaf"], c["gilt"]) if gilded else (c["varnish"], c["burst"])
    v["push"] *= np.exp(-b / 1.2)

    # --- the player: which string, where the finger is, which way the bow goes -----------------
    if h.note and h.since == 0:
        v["count"] += 1
        j = int(np.clip(h.pitch * 4.6 - 0.2, 0, 3))
        if j == v["now"] and v["count"] % 3 == 0:
            j = (j + 1) % 4
        v["now"], v["way"] = j, -v["way"]
        v["amp"][j], v["pluck"][j] = 1.0, 0.0
        v["finger"][j] = 0.95 - 1.15 * ((h.pitch * 4.6 - 0.2) % 1.0)
        v["tone"][j] = 1 + v["count"] % 3
    held = np.zeros(4)
    held[v["now"]] = 0.85 * h.level * h.on
    v["amp"] = np.maximum(v["amp"] * np.exp(-b / (1.0 if plucked else 1.7)), held)
    v["pluck"] += b
    v["shake"] = (v["shake"] + 1.5 * b) % 1.0
    speed = 0.16 + 0.75 * h.level + 0.5 * v["tutti"]
    v["bow"] += v["way"] * speed * b
    if abs(v["bow"]) > 0.85:  # out of hair: turn round
        v["bow"], v["way"] = float(np.clip(v["bow"], -0.85, 0.85)), -np.sign(v["bow"])

    # --- the body -------------------------------------------------------------------------------
    v["breath"] = 1.0 if ear.beat and s.drive > 0.4 else v["breath"] * np.exp(-b / 0.55)
    v["swell"] += (full - v["swell"]) * (1 - np.exp(-b / (0.5 if full > v["swell"] else 4)))
    size = v["swell"] * (0.62 + 0.13 * v["breath"]) * (1.0 if v["arrivals"] else 0.4) + 0.35 * v["push"]
    r, low = v["rail"], v["low"]
    if size > 0.02:
        # Plucked, only the belly of it rings. Under two bows, the shoulders do
        waist = np.where(low, 0.95 + (0.40 if crossed else 0.68) * size, 0.95 + (0.18 if plucked else 0.60) * size)  # the lower bout is wider
        depth = waist - v["reach"]
        wood = np.clip(depth / 0.03, 0, 1) * ~v["fhole"]
        rim = np.clip(1 - depth / 0.13, 0, 1)[:, None]
        body = varnish * (0.50 + 0.35 * v["breath"]) + (burst * 1.05 - varnish * 0.5) * rim
        rgb[r] += body * (wood * min(1.0, 1.6 * size) * (1 - 0.35 * h.shine * (1 - v["tutti"])) * rest_of * (0.45 if gilded else 1.0))[:, None]

    # --- the bow ----------------------------------------------------------------------------------
    y, height = v["y"], -0.30 + 0.12 * v["bow"]
    tilt = 0.42
    bows = [(v["u"], tilt, v["bow"], 1.0)]
    if crossed:
        bows.append((v["u2"], -tilt, -v["bow"], 1.0))
    hold = (0.55 + 0.6 * max(h.shine, v["tutti"])) * alive * (0.0 if plucked else 1.0) * rest_of
    if hold > 0.01:
        for u, lean, at, k in bows:
            stick = np.abs(y - height - lean * u) < 0.11
            hair = stick * np.clip((1.05 - np.abs(u - at)) / 0.05, 0, 1)
            rgb += (c["ember"] if gilded else c["bow"]) * (hair * hold * 1.15 * k)[:, None]
    rgb *= s.light

    # --- all four strings at once, every rod of them --------------------------------------------------
    if v["chord"] > 0.04 and nth in (2, 3):
        t, amp = v["ty"], v["chord"]
        if nth == 2:  # up through the harmonics, a new one every two beats
            n = 1 + (v["beats"] // 2) % 4
            belly = np.abs(np.sin(np.pi * n * t)) ** 2.4  # dark where the string stands still
            shape = np.clip(0.02 + 1.25 * belly, 0, 1) * (0.88 + 0.12 * np.sin(2 * np.pi * v["shake"] + v["whole"] * 1.6))
            rgb[v["thick"]] += c["gut"] * (shape * amp * alive)[:, None]
        else:  # white fingers slide down them together, dark above
            top = 1.0 - 0.9 * ((v["beats"] % 8 + float(f.audio.beat)) / 8) ** 0.8
            shape = np.where(t < top, 0.70, 0.0) + (np.abs(t - top) < 0.05) * 0.6
            rgb[v["thick"]] += c["gut"] * (shape * amp * alive)[:, None]
    if gilded:  # the loose ends: fast at first, then spent
        lash = np.zeros(len(r), np.float32)
        for j in np.flatnonzero(v["snap"] < 7):
            age = v["snap"][j]
            head = 3.2 * (1 - np.exp(-(age + 0.25) / 1.6))
            for way, on in ((1, ~low), (-1, low)):
                gap = head - (way * (v["walk"] - j)) % 4
                tail = np.clip(1 - gap / (0.25 + 0.75 * np.exp(-age / 1.5)), 0, 1) * (gap > 0) * on
                lash = np.maximum(lash, (0.35 + 0.65 * tail) * (tail > 0) * np.clip((7 - age) / 2.5, 0, 1))
        rgb[r] *= (1 - 0.85 * (lash > 0.05))[:, None]
        rgb[r] += (c["gut"] * 0.45 + c["gilt"] * 0.6) * (lash * alive)[:, None]

    # --- the strings, last, so they stay on top ------------------------------------------------------
    v["fall"] += b
    for j, (idx, sy, side, post) in enumerate(v["strings"]):
        a = v["amp"][j] * rest_of
        rest = 0.045 * alive * (1 + full) * rest_of
        top = v["finger"][j]
        line = np.full(len(idx), rest, np.float32)
        if a > 0.02:
            t = np.clip((sy - BRIDGE) / (top - BRIDGE), 0, 1)
            belly = np.sin(np.pi * v["tone"][j] * t)
            if plucked:  # two kinks run apart from the middle and come back
                run = abs((v["pluck"][j] * 1.6) % 2 - 1)
                kink = np.clip(1.6 - np.abs(np.abs(2 * t - 1) - (1 - run)) / 0.10, 0, 1) * (t > 0) * (t < 1)
                shape = 0.18 * (t > 0) * (t < 1) + kink
            else:
                sway = 1 + 0.35 * side * np.sign(belly) * np.sin(2 * np.pi * v["shake"])
                shape = (0.04 + 1.15 * np.abs(belly) ** 3 * sway) * (t > 0) * (t < 1)
            line += shape * a
            stop = np.abs(sy - top) < 0.07
            line[stop] = max(1.5 * a, rest)
        if v["bare"] > 0.05 and j == 1:  # the one that is left, trembling
            quiver = 0.5 + 0.5 * np.sin(14 * sy + 2 * np.pi * 3 * v["shake"])
            line += v["bare"] * alive * (0.14 + 0.22 * quiver) * (sy < 0.6)
        if v["snap"][j] < 7:  # snapped: what is left of it curls down to the tailpiece, then it is strung again
            age = v["snap"][j]
            stub = 1.4 - 2.3 * min(1.0, (age + 0.15) / 1.2) ** 0.7 if age < 4.5 else -0.9 + 2.3 * min(1.0, (age - 4.5) / 2)
            line = np.where(sy < stub, np.maximum(line, 0.9 * np.exp(-age / 3) + 0.25), 0.0)
        rgb[idx] += c["gut"] * (line * s.hero_light)[:, None]
        # Rosin, off the bow and down the string
        if a > 0.05 and not plucked and rest_of > 0.5:
            touch = height + tilt * float(v["u"][idx].mean())
            py = y[post]
            under = np.clip((touch - py) / 0.05, 0, 1) * np.exp(-np.maximum(touch - py, 0) / 0.9)
            mote = (py * 0.9 + v["fall"] * 0.55 + v["grain"][post] * 7) % 1.0 < 0.10
            rgb[post] += c["rosin"] * (under * mote * a * 0.9 * s.hero_light)[:, None]
