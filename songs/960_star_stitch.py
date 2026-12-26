"""A needle embroidering the night sky. A silver point dives in at one edge of the cube and comes up at another, one
stitch to every synth note, and leaves a running seam of pale gold through a navy dusk; high notes take long stitches
and low ones short. In the breakdown only the seam is left, twinkling, and the needle waits. At the drop somebody tugs
the thread: the whole sky puckers into one top corner, then every stitch flies loose, and falling stars with long gold
tails pour out of that corner over the edges. The second time the sky puckers low down and the stars fall upwards."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "9126293_Shooting_Stars_Original_Mix", "artist": "", "bpm": 125.0, "seconds": 235}
SWATCHES = {"navy": "#0a1a8c", "gold": "#ffd27a", "ember": "#e07018", "needle": "#eef5ff", "knot": "#ff6fae"}
# The seam: along an edge, then under the cloth to one that doesn't touch it, until all twelve are sewn
SEAM = ((2, 3), (7, 5), (4, 0), (1, 3), (6, 7), (5, 1), (0, 2), (6, 4), (3, 7), (4, 5), (0, 1), (2, 6))
STARS = 26


def _falls(cube, corner):
    """Every way down (or up) out of a corner, three edges long: lights, and how far along they are."""
    ways = []
    for a, b, d in ((4, 2, 1), (1, 2, 4), (2, 1, 4), (2, 4, 1), (4, 1, 2), (1, 4, 2)):
        at, idx, far = corner, [], []
        for k, turn in enumerate((a, b, d)):
            i, p = cube.route(at, at ^ turn)
            idx.append(i), far.append(p + k)
            at ^= turn
        ways.append((np.concatenate(idx), np.concatenate(far).astype(np.float32)))
    return ways


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    rng = cube.rng
    place = np.full(cube.n, -9.0, np.float32)  # how far along the whole seam each light is, in edges
    for k, (a, b) in enumerate(SEAM):
        i, p = cube.route(a, b)
        keep = np.isin(i, np.flatnonzero(cube.edges))
        place[i[keep]] = k + (p[keep] - 0.13) / 0.74
    tuck = {c: (np.linalg.norm(xyz - cube.corner_xyz[c], axis=1) / 2.7).astype(np.float32) for c in (7, 1)}
    return {"hero": Hero("lead", 330, 1500), "score": Score(), "y": xyz[:, 1], "place": place, "tuck": tuck,
            "falls": {c: _falls(cube, c) for c in (7, 1)}, "grain": rng.random(cube.n).astype(np.float32),
            "head": 0.0, "goal": 0.0, "flash": 0.0, "beat": 0.0, "sky": 0.0, "tug": 9.0, "turn": 0,
            "way": rng.integers(0, 6, STARS), "gone": np.full(STARS, 9.0), "pace": np.ones(STARS), "pink": np.zeros(STARS, bool),
            "rng": rng, "even": True, "yank": 0.0}


def _launch(st, many, pace, late=0.0):
    """Send off the stars that have been gone the longest."""
    for i in np.argsort(-st["gone"])[:many]:
        st["way"][i] = st["turn"] % 6
        st["turn"] += 1
        st["gone"][i] = -late * st["rng"].random()
        st["pace"][i] = pace * (0.8 + 0.4 * st["rng"].random())
        st["pink"][i] = st["turn"] % 5 == 0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["gone"][:] = 9.0
        st["tug"] = 9.0
    st["beat"] += beats
    if ear.beat:
        st["beat"] += (round(st["beat"]) - st["beat"]) * 0.6
    if s.drop:
        st["beat"], st["tug"] = 0.0, 0.0
        st["gone"][:] = 9.0
    before, st["tug"] = st["tug"], min(99.0, st["tug"] + beats)
    corner = 1 if s.drops > 0 and s.drops % 2 == 0 else 7
    loose = s.storm > 0.45 and s.since < 900
    scene = s.scene % 3

    # --- the needle takes a stitch for every note -----------------------------------------------------
    if h.note:
        st["goal"] = max(st["goal"], st["head"]) + 0.25 + 0.35 * float(np.clip(h.pitch, 0, 1))
        st["flash"] = 1.0
    st["flash"] *= np.exp(-beats / 0.5)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 0.10))
    st["goal"] += beats * 0.04  # and creeps on by itself
    if st["head"] > 1200:
        st["head"] -= 1200
        st["goal"] -= 1200
    head = st["head"]

    # --- dusk: a dim navy hem that rises and sinks, never the whole sky ----------------------------------
    st["sky"] += beats / 32
    level = 0.55 + 0.35 * np.sin(6.283 * st["sky"])
    band = np.abs(y - level) < 0.16 + 0.10 * ear.rumble
    rgb += c["navy"] * (band * (0.45 + 0.35 * ear.thump * s.drive) * alive * (0.35 if loose else 1.0))[:, None]

    # --- the seam behind it, as dashes ----------------------------------------------------------------------
    behind = (head - st["place"]) % 12
    seam = st["place"] > -5
    pucker = st["tug"] < 2.0
    if pucker:  # tugged: each dash runs into the corner, and what's further off comes later
        gap = st["tuck"][corner]
        pull = np.clip(st["tug"], 0, 1) ** 0.7
        edge = 1.75 * (1 - pull) + 0.16
        creases = (gap / max(0.12, 1 - 0.75 * pull) * 5 + 2 * st["tug"]) % 1 < 0.45
        fold = np.clip(1 - st["tug"] / 1.6, 0, 1)
        rgb += c["gold"] * (creases * (gap < edge) * 1.1 * (0.4 + 0.6 * fold))[:, None]
        rgb += c["needle"] * ((np.abs(gap - edge) < 0.05) * fold * 1.2)[:, None]
        rgb += c["knot"] * ((gap < 0.17) * 1.0)[:, None]
    else:
        long_ = 9.0 if not loose else 2.5
        dash = (st["place"] * 4) % 1 < 0.56
        old = np.clip(1 - behind / long_, 0, 1)
        twinkle = 0.75 + 0.25 * np.sin(6.283 * (st["beat"] / 4 + st["grain"]))
        thread = seam * dash * (old > 0) * (0.24 + 0.55 * old * old) * twinkle
        rgb += c["gold"] * (thread * alive * (0.45 if loose else 0.8 + 0.4 * (s.drive < 0.5)))[:, None]

    # --- the stars: all the stitches flying loose ----------------------------------------------------------------
    if before < 1.0 <= st["tug"]:
        _launch(st, 14, 1.0, late=1.5)
    if loose and st["tug"] > 2:
        if ear.beat:
            _launch(st, (2, 1, 3)[scene], (0.62, 1.0, 0.8)[scene])
        if h.note and scene != 0:
            _launch(st, 1, 1.1)
    elif not loose and s.drive > 0.5 and s.opened >= 32 and ear.beat and s.opened % 8 == 0:
        _launch(st, 1, 0.45)  # the odd one gets away early
    st["gone"] += beats * st["pace"]
    flying = np.flatnonzero(st["gone"] < 5.0)
    for w in np.unique(st["way"][flying]) if len(flying) else ():
        idx, far = st["falls"][corner][w]
        tail, tip, rose = (np.zeros(len(idx), np.float32) for _ in range(3))
        for i in flying[st["way"][flying] == w]:
            gap = st["gone"][i] - far
            out = (gap > 0) & (gap < 1.15)
            np.maximum(tail, out * np.clip(1 - gap / 1.15, 0, 1) ** 1.6, out=tail)
            np.maximum(rose if st["pink"][i] else tip, out & (gap < 0.13), out=rose if st["pink"][i] else tip)
        hot = tail[:, None]
        rgb[idx] = np.maximum(rgb[idx], (c["ember"] * (1 - hot) + c["gold"] * hot) * hot * 0.95 * alive)
        rgb[idx] = np.maximum(rgb[idx], c["needle"] * tip[:, None] + c["knot"] * (1.2 * rose)[:, None])

    rgb *= s.light * (1 - 0.35 * h.shine * (not loose))

    # --- the needle itself, on top ------------------------------------------------------------------------------------
    if not pucker:
        ahead = (st["place"] - head + 6) % 12 - 6
        point = seam & (np.abs(ahead) < 0.11)
        eye = seam & (np.abs(ahead + 0.2) < 0.035)
        glint = 0.55 + 0.65 * max(st["flash"], h.shine * h.level)
        rgb[point | eye] = 0
        rgb += c["needle"] * ((point + 0.6 * eye) * glint * alive * s.hero_light)[:, None]
        # where it dives in, the other side of the cloth dimples: the start of the next edge glows
        dive = seam & (np.abs((st["place"] - np.floor(head) - 1.07 + 6) % 12 - 6) < 0.07)
        rgb += c["knot"] * (dive * st["flash"] * 0.8 * alive * s.hero_light)[:, None]
