"""A cube finding out that it is a cube. One cautious mint dot walks along an edge, stops, backs up, dares to go on, and leaves a
faint line for what it now knows. The next corner calls to it in violet on the kicks. When the twelfth edge is learnt, all the
lines pull in to one white dot. The drop is the thought itself: the frame moves by its own will, one lit face hinging over on
its posts like a die that rolls itself, and the growl of the bass tears the light into slices. Then a second will turns up that
wants the other way, and where they agree it is white. After every storm it has forgotten, and starts again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sentient (Joe Ford Remix)", "artist": "Droptek", "bpm": 172, "seconds": 286}
SWATCHES = {"mint": "#3dffb0", "deep": "#006a5c", "call": "#7a2cff", "white": "#ffffff", "will": "#ff3a4e"}
KNOBS = {"growl": Knob(1.0, 0, 1.3), "trace": Knob(1.0, 0, 2)}
PADS = {"roll": Pad("fire", "mint")}
HALF = 1.17


def explore(start):
    """A walk that takes every edge at least once. Each step: from, to, and whether it's new."""
    seen, at, steps = set(), start, []
    while len(seen) < 12:
        new = [at ^ b for b in (4, 2, 1) if frozenset((at, at ^ b)) not in seen]
        if new:
            to = new[len(steps) % len(new)]
            steps.append((at, to, True))
            seen.add(frozenset((at, to)))
            at = to
            continue
        paths = [[at]]  # nothing new here: back along what it knows to the nearest corner with a way on
        while True:
            path = paths.pop(0)
            if any(frozenset((path[-1], path[-1] ^ b)) not in seen for b in (4, 2, 1)):
                break
            paths += [path + [path[-1] ^ b] for b in (4, 2, 1) if path[-1] ^ b not in path]
        for to in path[1:]:
            steps.append((at, to, False))
            at = to
    return steps


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    far = np.sort(np.abs(xyz), axis=1)
    walk = explore(5)  # from the foot of the front post
    took = np.array([1.0 if new else 0.45 for _, _, new in walk])
    return {"hero": Hero("bass", 60, 320), "score": Score(), "at": Place(cube), "xyz": xyz, "sum": xyz.sum(axis=1),
            "line": (far[:, 1] > 1.2).astype(np.float32), "walk": walk, "ends": np.cumsum(took), "took": took,
            "corner": np.sign(np.asarray(cube.corner_xyz)).astype(np.float32) * HALF, "tip": np.asarray(cube.corners),
            "know": np.zeros(cube.n, np.float32), "after": np.zeros(cube.n, np.float32), "clock": 0.0, "q": 0.0,
            "dot": np.array([HALF, -HALF, HALF]), "size": 0.0, "raged": False, "tick": -1, "seed": 1.0, "start": 5,
            "face": [[np.array([0.0, 0, 1]), np.array([1.0, 0, 0])], [np.array([0.0, 0, -1]), np.array([0.0, 1, 0])]],
            "moved": [0.0, 0.0], "jolt": 0.0, "run": 0.0, "shock": 9.0}


def verse(f, s):
    """Which drop this is. The deck knows even if we were mixed in late."""
    song, n, was = f.track, 0, False
    if song and song.phrases and song.elapsed is not None:
        for p in song.phrases:
            if p.time > song.elapsed + 0.1:
                break
            now = p.kind == "chorus"
            n += now and not was
            was = now
    return max(n, s.drops)


def step_at(st, q):
    i = min(int(np.searchsorted(st["ends"], q, side="right")), len(st["walk"]) - 1)
    return i, float(np.clip((q - st["ends"][i] + st["took"][i]) / st["took"][i], 0, 1))


def daring(t):
    """Out a little way, a stop, back, and then all the way."""
    return float(np.interp(t, (0, 0.10, 0.34, 0.42, 0.56, 0.64, 1.0), (0, 0.02, 0.42, 0.42, 0.20, 0.20, 1.0)))


def block(xyz, at, size):
    """A hard-sided cube of light on the frame."""
    return np.clip((size - np.abs(xyz - at.astype(np.float32)).max(axis=1)) / 0.03 + 0.5, 0, 1)


def hinge(st, one, e):
    """The lit face on its way from one side of the cube to the next. It never lets go of the post between them."""
    n0, n1 = st["face"][one]
    ang = e * np.pi / 2
    n = n0 * np.cos(ang) + n1 * np.sin(ang)
    off = np.abs(st["xyz"] @ n.astype(np.float32) - HALF * np.abs(n).sum())
    return np.clip((0.215 - off) / 0.03 + 0.5, 0, 1)


def render(f, rgb):
    st, c, k, a, dt = f.state, f.colour, f.knob, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, alive, beats, xyz, know = s.ear, min(1.0, 3 * f.energy), dt / s.span, st["xyz"], st["know"]
    if f.discontinuity:
        know[:] = 0
        st["after"][:] = 0
        st["q"], st["raged"], st["shock"] = 0.0, False, 9.0
    st["clock"] += beats
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * 0.12
    if s.drop:
        st["clock"], st["shock"], st["tick"] = a.beat if a.beat < 0.5 else a.beat - 1, 0.0, -1
        st["face"][0] = [np.array([0.0, 0, 1]), np.array([1.0, 0, 0])]
        st["face"][1] = [np.array([0.0, 0, -1]), np.array([0.0, 1, 0])]
    clock = max(0.0, st["clock"])
    storm, act = s.storm > 0.6 and s.drops > 0, verse(f, s)
    if st["raged"] and not storm:  # forgotten again
        st["q"], st["raged"] = 0.0, False
        know[:] = 0
    st["jolt"] = 1.0 if h.note else st["jolt"] * np.exp(-beats / 0.35)
    st["shock"] += beats

    if not storm:
        # --- finding the way ---
        total = st["ends"][-1]
        rate = total / 92
        if s.togo < 90:
            rate = np.clip((total - st["q"]) / max(0.5, s.togo - 4.5), 0, 4 * rate)
        before = st["q"]
        st["q"] = min(total, before + beats * rate * (1 if alive > 0.2 else 0))
        i, t = step_at(st, st["q"])
        was, _ = step_at(st, before)
        for j in range(was, i):  # an edge learnt to its end
            know[f.cube.route(*st["walk"][j][:2])[0]] = 1.0
        here, there, new = st["walk"][i]
        e = daring(t) if new else t
        idx, along = f.cube.route(here, there)
        if new:
            know[idx[along < (0.42 if 0.34 < t < 0.8 and e < 0.42 else e)]] = 1.0
        st["dot"] = st["corner"][here] * (1 - e) + st["corner"][there] * e
        left = np.clip((s.togo - 1) / 3.5, 0, 1) if s.togo < 90 else 1.0  # everything it knows, pulled in to the dot
        reach = 9.0 if left >= 1 else 5.0 * left**1.3
        away = np.abs(xyz - st["dot"].astype(np.float32)).sum(axis=1)
        seen = know * (away < reach)
        glint = 0.16 + 0.10 * ear.air * (np.sin(st["sum"] * 9 + clock * np.pi) > 0) + 0.8 * (left < 1) * np.exp(-np.square((away - reach) / 0.35))
        wave = 0.22 * np.clip(1 - np.abs(away - (clock % 8) * 0.9) / 0.45, 0, 1)
        rgb += c["mint"] * (seen * st["line"] * (glint + wave) * alive * k["trace"])[:, None]
        if left >= 1 and st["q"] < total:  # the next corner calls
            called = f.cube.corner[there]
            rgb[called] += c["call"] * (0.85 * ear.thump * alive * (0.4 + 0.6 * s.drive))
        # The dot, bigger as the bass speaks to it, and white when it has understood
        size = 0.20 + 0.14 * st["jolt"] * h.level + 0.16 * (1 - left)
        tone = c["mint"] + (c["white"] - c["mint"]) * max(0.45 * st["jolt"], 1 - left)
        lit = block(xyz, st["dot"], size * f.size)
        halo = np.clip(1 - np.abs(xyz - st["dot"].astype(np.float32)).max(axis=1) / 0.75, 0, 1) ** 2
        rgb *= (1 - lit)[:, None]
        rgb += tone * (lit * max(alive, 0.7))[:, None] + c["deep"] * (halo * (1 - lit) * 0.6 * alive)[:, None]
        st["after"] *= 0
        return

    # --- the thought ---
    st["raged"] = True
    scene = (s.scene + act - 1) % 4
    mine, other = (c["mint"], c["call"]) if act < 3 else (c["will"], c["mint"])
    period = 1.0 if scene == 2 else 2.0
    tick = int(clock // period)
    if tick != st["tick"]:
        if st["tick"] >= 0:
            for one in (0, 1):
                n0, n1 = st["face"][one]
                turns = [d * v for v in np.eye(3) for d in (1.0, -1.0) if abs(v @ n1) < 0.5 and (d * v) @ n0 > -0.5]
                st["face"][one] = [n1, turns[int(f.cube.rng.integers(len(turns)))]]  # on, never straight back
        st["tick"] = tick
    ph = clock % period
    # A push, a little too far, and it settles. The bass can jog it while it rests
    p = np.clip(ph / (0.75 * period), 0, 1)
    e = p * p * (3 - 2 * p) + 0.10 * np.sin(p * np.pi) * p
    e = float(e if p < 1 else 1 - 0.07 * st["jolt"] * h.level)
    growl = 0.62 + 0.38 * h.level
    cut = np.sin(st["sum"] * (5 + 26 * h.pitch) + clock * np.pi * 2) > -0.75 + 1.05 * k["growl"] * h.level * (0.5 + 0.5 * h.pitch)
    slices = 0.12 + 0.88 * cut
    st["after"] *= np.exp(-beats / 0.45)
    if scene == 3:  # it knows the way now: two runners, no doubt in them at all
        st["run"] += beats * (1.0 + 0.6 * h.level)
        steps = st["walk"]
        shape = np.zeros(f.cube.n, np.float32)
        for lead in (0, len(steps) // 2):
            for back in (0, 1, 2):
                q = st["run"] + lead
                here, there, _ = steps[int(q - back) % len(steps)]
                idx, along = f.cube.route(here, there)
                behind = q % 1 + back - along
                shape[idx] = np.maximum(shape[idx], np.clip(behind * 14, 0, 1) * np.clip((1.9 - behind) * 1.2, 0, 1))
        rgb += mine * (shape * slices * growl)[:, None]
        rgb += c["white"] * (np.clip((shape - 0.93) * 14, 0, 1) * 0.5 * st["jolt"])[:, None]
    else:
        one = hinge(st, 0, e)
        np.maximum(st["after"], one, out=st["after"])
        rgb += c["deep"] * ((st["after"] - one) * 0.55)[:, None]
        two = hinge(st, 1, e) if scene == 1 or act >= 3 and scene == 2 else None
        rgb += mine * (one * slices * growl)[:, None]
        if two is not None:
            rgb += other * (two * (1.12 - slices) * growl)[:, None] + other * (two * 0.30)[:, None]
            rgb += c["white"] * (one * two * (0.35 + 0.65 * ear.thump))[:, None]
        rgb += c["white"] * (one * (0.55 * st["jolt"] * h.level))[:, None]
    if scene == 2:  # the corners twitch with the snare
        rgb[st["tip"]] += c["white"] * (0.6 * ear.crack)
    if f.pad["roll"].pressed:
        st["shock"] = 0.0
    if st["shock"] < 2.2:  # the dot bursts, and runs along every edge at once
        away = np.abs(xyz - st["dot"].astype(np.float32)).sum(axis=1)
        front = st["shock"] * 4.2
        ring = np.clip(1.4 - np.abs(away - front) / 0.45, 0, 1)
        rgb += c["white"] * (ring * np.clip(2.2 - st["shock"], 0, 1))[:, None]
    rgb *= alive * max(s.light, 0.25)
    f.light("roll", mine, 0.3 + 0.7 * ear.thump)
