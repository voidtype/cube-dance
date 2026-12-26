"""Blocks nobody signed. Pale green dots scramble over one corner of the cube, guessing, until they hit a match:
the corner stamps shut as a solid amber block and one thin bar links it to the last. The intro is that and
nothing else, corner by corner. The drop forks the chain. Two rival lines stamp their way up opposite posts, a
block a beat; the first to the top wins, and the shorter one turns red and goes dark block by block. Then the
fork moves: round the rails, down the other posts, or back to whole corners slamming shut at double speed."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "02 Satoshi Nakamoto", "artist": "", "bpm": 180, "seconds": 266}
SWATCHES = {"hash": "#8cffb0", "block": "#ff8c10", "seal": "#fff2dc", "orphan": "#ff1010"}
KNOBS = {"blocks": Knob(1.0, 0, 1.4), "hashing": Knob(1.0, 0, 1.6)}
PADS = {"stamp": Pad("fire", "seal")}
CHAIN = (0, 4, 6, 2, 3, 7, 5, 1)  # every corner once, each a neighbour of the last
# The forks: two rival roads each, corner to corner, how many blocks long they are, and the trunk they left
FORKS = (
    ((0, 2), (5, 7), 7, (0, 4, 5)),              # up opposite posts
    ((4, 6), (1, 3), 7, (4, 0, 1)),              # the other two
    ((2, 6, 7), (2, 3, 7), 12, (0, 2)),       # both ways round the roof to the far corner
    ((3, 1), (6, 4), 7, (3, 2, 6)),              # down opposite posts
    ((0, 1, 3), (0, 4, 6), 12, (1, 0)),       # along the ground then up
)
ORDER = (0, 1, 9, 2, 3, 9, 4, 0, 9, 2, 1, 9)  # one a scene, 9 is whole corners


def _road(cube, stops, count):
    """The lights along a road, which block each is in, and whether it's block or link."""
    lights, blocks, solid, link = [], [], [], []
    legs = len(stops) - 1
    for i in range(legs):
        where, along = cube.route(stops[i], stops[i + 1])
        far = (along + i) / legs * count
        number = np.clip(far.astype(int), 0, count - 1)
        inner = far - number
        axis = int(np.flatnonzero(cube.corner_xyz[stops[i]] != cube.corner_xyz[stops[i + 1]])[0])
        others = [k for k in range(3) if k != axis]
        off = np.linalg.norm(cube.xyz[where][:, others] - cube.corner_xyz[stops[i]][others], axis=1)
        full = (inner > 0.15) & (inner < 0.85)
        lights.append(where), blocks.append(number), solid.append(full)
        link.append(~full & (off < off.min() + 0.05))
    where, number = np.concatenate(lights), np.concatenate(blocks)
    solid, link = np.concatenate(solid), np.concatenate(link)
    where, first = np.unique(where, return_index=True)  # a corner shared by two legs counts once
    return where, number[first], solid[first], link[first]


def setup(cube):
    rng = cube.rng
    links = []
    for i in range(8):
        a, b = CHAIN[i], CHAIN[(i + 1) % 8]
        where, along = cube.route(a, b)
        axis = int(np.flatnonzero(cube.corner_xyz[a] != cube.corner_xyz[b])[0])
        others = [k for k in range(3) if k != axis]
        off = np.linalg.norm(cube.xyz[where][:, others] - cube.corner_xyz[a][others], axis=1)
        keep = (off < off.min() + 0.05) & ~np.asarray(cube.corners)[where]
        links.append((where[keep], along[keep].astype(np.float32)))
    return {"hero": Hero("lead", 300, 900), "score": Score(), "links": links,
            "roads": [(_road(cube, a, n), _road(cube, b, n), n) for a, b, n, _ in FORKS],
            "trunks": [_road(cube, stops, 5 * (len(stops) - 1)) for *_, stops in FORKS],
            # dots are eight lights long, so they still read from the back of the crowd
            "dot": (np.arange(cube.n) // 6).astype(int), "luck": rng.random(cube.n // 6 + 1).astype(np.float32),
            "guess": 0.0, "chain": [], "at": 0, "work": 0.0, "fork": None, "scene": -1, "flare": 0.0, "check": 0.0}


def _new_fork(st, kind, rng):
    st["fork"] = {"kind": kind, "tall": [0, 0], "best": int(rng.integers(2)), "beats": 0, "won": False,
                  "age": [[], []], "cut": 0.0, "after": 0.0}


def _dots(st, where, share):
    """The scramble: which of these lights are lit by this guess."""
    return st["luck"][st["dot"][where]] < share


def render(f, rgb):
    st, c, k, rng = f.state, f.colour, f.knob, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["chain"].clear()
        st.update(fork=None, scene=-1, work=0.0)
    alive = min(1.0, 3 * f.energy + 0.1)
    st["guess"] += beats
    if st["guess"] > 0.25:  # a fresh guess four times a beat
        st["guess"] %= 0.25
        st["luck"] = rng.random(len(st["luck"])).astype(np.float32)
    storm = s.storm > 0.5 and s.drops > 0
    st["flare"] = 1.0 if h.note or ear.snap else st["flare"] * np.exp(-beats / 0.5)
    hashing = k["hashing"] * alive * (0.55 + 0.45 * max(st["flare"], h.level))
    solid = k["blocks"] * alive * ((1.0 if storm else 0.75) + 0.20 * ear.thump) * s.hero_light
    if s.drop:
        st["chain"].clear()
        st["scene"] = -1
    if storm and s.scene != st["scene"]:
        st["scene"] = s.scene
        kind = ORDER[s.scene % len(ORDER)]
        st["chain"] = []
        st["fork"] = None
        if kind != 9:
            _new_fork(st, kind, rng)
    fork = st["fork"] if storm else None

    if fork is None:
        # --- one chain, a whole corner at a time ---
        need = 1.0 if storm else 4.0  # beats of guessing to each block
        st["work"] += beats * (1.0 if storm or f.energy > 0.05 else 0.0)
        ready = st["work"] > need - 0.3 and (ear.beat or h.note and not storm) or st["work"] > 2 * need
        if ready or f.pad["stamp"].pressed:
            st["work"] = 0.0
            st["chain"] = st["chain"][-(5 if storm else 4):] + [[0.0, st["at"]]]
            st["at"] = (st["at"] + (-1 if f.reverse else 1)) % 8
        fade = 2.6 if storm else 9.0
        for one in st["chain"]:
            one[0] += beats
            old = one[0]
            where = f.cube.corner[CHAIN[one[1]]]
            seal = np.exp(-old / 0.35)
            glow = np.exp(-old / fade) * solid * s.light
            rgb[where] += c["block"] * (glow * (1 - seal)) + c["seal"] * (seal * solid)
            to, along = st["links"][(one[1] - 1) % 8]
            if len(st["chain"]) > 1:
                rgb[to] += c["block"] * ((along > 1 - 2.5 * old) * glow * 0.85)[:, None]
        where = f.cube.corner[CHAIN[st["at"]]]
        near = min(1.0, st["work"] / need)
        rgb[where] += c["hash"] * (_dots(st, where, 0.10 + 0.32 * near) * hashing * s.hero_light)[:, None]
        if storm:  # everybody else is guessing too, on the edges, a few at a time
            busy = _dots(st, slice(None), 0.045) * ~f.cube.corners
            rgb += c["hash"] * (busy * hashing * 0.8)[:, None]
        elif s.togo < 9:  # the last bars before the drop: every corner is guessing
            busy = _dots(st, slice(None), 0.20 * (1 - s.togo / 9)) * f.cube.corners
            rgb += c["hash"] * (busy * hashing * s.hero_light)[:, None]
    else:
        # --- two chains that both say they're the real one ---
        a, b, count = st["roads"][fork["kind"]]
        if ear.beat:
            fork["beats"] += 1
            if not fork["won"]:
                for i in (0, 1):
                    if i == fork["best"] or fork["beats"] % 3:
                        fork["tall"][i] = min(count, fork["tall"][i] + 1)
                        fork["age"][i] = fork["age"][i][:count - 1] + [0.0]
                if fork["tall"][fork["best"]] >= count:
                    fork["won"], fork["tall"][1 - fork["best"]] = True, min(count - 1, fork["tall"][1 - fork["best"]])
        if fork["won"]:
            fork["after"] += beats
            if fork["after"] > 1:
                fork["cut"] += 1.6 * beats
        for i, (where, number, full, link) in enumerate((a, b)):
            tall, best = fork["tall"][i], i == fork["best"]
            age = np.full(count + 1, 99.0, np.float32)
            for j in range(len(fork["age"][i])):
                fork["age"][i][j] += beats
                age[j] = fork["age"][i][j]
            old = age[number]
            seal = np.exp(-old / 0.4)
            stood = number < tall
            colour, lose = c["block"], 1.0
            if fork["won"] and not best:
                colour, stood = c["orphan"], number < tall - int(fork["cut"])
                lose = 0.75
            crown = 0.0
            if fork["won"] and best:  # a light runs up the chain that won
                crown = np.clip(1.5 - np.abs(number - fork["after"] * 5 + 1) / 1.0, 0, 1)
            shape = stood * (full + 0.8 * link)
            rgb[where] += colour * (shape * lose * solid * (1 - seal) * (0.62 + 0.38 * st["flare"]))[:, None]
            rgb[where] += c["seal"] * (shape * np.maximum(seal * (0.5 + 0.5 * best), crown) * solid)[:, None]
            if not fork["won"]:  # and the next one up is still being guessed
                rgb[where] += c["hash"] * ((number == tall) * _dots(st, where, 0.45) * hashing)[:, None]
        if fork["won"] and fork["cut"] > fork["tall"][1 - fork["best"]] + 1 and ear.beat:
            _new_fork(st, fork["kind"], rng)
        busy = _dots(st, slice(None), 0.05)
        rgb += c["hash"] * (busy * hashing * 0.8)[:, None]
        # The history they agree on: old blocks, solid, checked again one by one as the kick goes down them
        where, number, full, link = st["trunks"][fork["kind"]]
        check = np.clip(1.5 - np.abs(number - (st["check"] % 1.0) * (number.max() + 2)), 0, 1)
        st["check"] += beats / 2
        rgb[where] += c["block"] * ((full + 0.8 * link) * solid * (0.38 + 0.25 * ear.thump + 0.5 * check))[:, None]
        # The hit itself: every corner slams shut once, then the race is on
        slam = np.exp(-s.since / 1.3)
        if slam > 0.02:
            rgb[f.cube.corners] += c["block"] * (slam * solid) + c["seal"] * (slam**3 * 0.6)
        rgb *= s.light
    f.light("stamp", c["seal"], 0.2 + 0.8 * st["flare"])
