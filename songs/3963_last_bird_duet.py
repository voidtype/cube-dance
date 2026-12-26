"""The last bird of its kind, singing half a duet. One lemon spark sits on a high back corner. For two
bars it sends the melody along the top rail, a dot for each note, and then leaves a gap exactly as
long where the answer used to be. The gap stays black, and after each one another tree of the thin
teal forest is gone.

At the drop the answer comes, violet, from the furthest corner of the floor. The two lines of notes
fly at each other, meet in the middle and plait themselves round every post. Then they push each
other back and forth over the frame, trade phrases between ceiling and floor, and pass through one
another. Whenever the drums play the forest is awake: the trees leap up every post on the kick, two feathered
wings beat open from the middle of the front rail on the snare, and the bass is a violet shadow swelling along the
floor, where the other bird isn't yet. In a breakdown the answers come fainter and fainter until the bird is alone again.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Better Off Alone (Vocal Clubmix)", "artist": "Alice Deejay", "bpm": 136.98, "seconds": 413}
SWATCHES = {"lemon": "#ffe21a", "violet": "#7a1cff", "both": "#fff4e6", "forest": "#0b7a68"}
KNOBS = {"notes": Knob(1.0, 0.4, 1.5), "forest": Knob(1.0, 0.0, 2.0)}
PADS = {"answer": Pad("fire", "violet"), "alone": Pad("hold", "lemon")}
PERCH, FAR = 6, 1  # opposite corners: high at the back, low at the front
WAYS = ((6, 7, 3, 1), (6, 2, 3, 1), (6, 7, 5, 1), (6, 4, 5, 1))
TREES = 12


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    far = (np.abs(xyz - corner[PERCH]).sum(axis=1) / np.abs(corner[FAR] - corner[PERCH]).sum() * 3).astype(np.float32)
    phi = np.zeros(cube.n, np.float32)  # which way round its own post each light is
    for q in range(4):
        here = g.post & (g.quarter == q)
        if here.any():
            mid = xyz[here].mean(axis=0)
            phi[here] = np.arctan2(xyz[here, 2] - mid[2], xyz[here, 0] - mid[0])
    rail = {}  # the lights near each stretch of each way, so a note only looks at its own
    for way in WAYS:
        for a, b in zip(way, way[1:]):
            step = (corner[b] - corner[a]) / np.square(corner[b] - corner[a]).sum()
            t = np.clip((xyz - corner[a]) @ step, 0, 1)
            near = corner[a] + t[:, None] * (corner[b] - corner[a])
            rail[a, b] = np.flatnonzero(np.square(xyz - near).sum(axis=1) < 0.36**2)
    posts = np.unique(g.run[g.post])
    tree = np.full(cube.n, -1)
    for i, r in enumerate(cube.rng.permutation(posts)[:TREES]):
        tall = 0.35 + 0.55 * cube.rng.random()
        tree[(g.run == r) & g.post & (g.up < tall)] = i
    wood = np.flatnonzero(tree >= 0)
    post = np.flatnonzero(g.post)
    at_perch, at_end = (np.flatnonzero(np.linalg.norm(xyz - corner[k], axis=1) < 0.5) for k in (PERCH, FAR))
    # Wings: feathers out along the front rail, then down the front posts and back along the sides
    high, front = g.up > 0.86, g.z > 0.8
    wing = np.where(high & front, np.abs(g.x), np.where(high & (np.abs(g.x) > 0.8), 1.9 - g.z, 9.0))
    wing = np.where(g.post & front, 1.0 + 1.6 * (1 - g.up), wing)
    wings = np.flatnonzero((wing < 3) & (wing * 5 % 1 < 0.55))
    floor = np.flatnonzero((g.up < 0.14) & ~g.post)
    mid = np.where(np.abs(g.x) > np.abs(g.z), np.abs(g.z), np.abs(g.x))[floor]
    return {"wings": wings, "wing": wing[wings].astype(np.float32), "flap": 9.0, "floor": floor, "mid": mid.astype(np.float32),
            "near": np.where(g.z > 0, 1.0, 0.65).astype(np.float32), "leap": 0.0, "hum": 0.0, "flaps": 0,
            "tall": (0.45 + 0.55 * cube.rng.random(len(cube.runs)))[g.run[post]].astype(np.float32), "pup": g.up[post].astype(np.float32),
            "soon": (cube.rng.random(len(cube.runs)) * 0.9)[g.run[post]].astype(np.float32),
            "hero": Hero("lead", 340, 1100), "score": Score(), "at": g, "xyz": xyz, "corner": corner, "rail": rail,
            "far": far, "odd": g.run % 2 == 0, "post": post, "phi": phi[post], "py": g.y[post],
            "wood": wood, "tree": tree[wood], "alive": np.ones(TREES), "left": TREES,
            "perch": np.linalg.norm(xyz[at_perch] - corner[PERCH], axis=1), "end": np.linalg.norm(xyz[at_end] - corner[FAR], axis=1),
            "at_perch": at_perch, "at_end": at_end,
            "song": 0.0, "fly": [], "turn": 0, "run": 0.0, "reply": 0.0, "duet": 0.0, "step": 0, "spark": [], "wait": 9.0}


def on_way(st, way, d):
    """The place d edges along a way, in metres, and the lights round there."""
    d = min(max(d, 0.0), 2.999)
    k = int(d)
    a, b = st["corner"][WAYS[way][k]], st["corner"][WAYS[way][k + 1]]
    return a + (b - a) * (d - k), st["rail"][WAYS[way][k], WAYS[way][k + 1]]


def dot(xyz, mid, size):
    gap = np.square(xyz - np.asarray(mid, np.float32)).sum(axis=1)
    return np.clip((size - np.sqrt(gap)) / 0.04, 0, 1)


def notes(d, phase, count, fill):
    """A line of hard-ended dashes moving along the frame."""
    return ((d * count - phase) % 1.0 < fill).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(fly=[], spark=[], song=0.0, duet=0.0, left=TREES, wait=9.0)
        st["alive"][:] = 1.0
    if s.drop or f.pad["answer"].pressed:
        st["fly"], st["reply"] = [], 6.0
        st["left"] = TREES
    st["reply"] = max(0.0, st["reply"] - beats)
    st["wait"] += beats
    st["run"] += beats
    st["step"] += int(ear.beat)
    together = (s.storm > 0.62 or st["reply"] > 0) and not f.pad["alone"].active
    st["duet"] += (float(together) - st["duet"]) * (1 - np.exp(-beats / 0.15))
    far, d_two = st["far"], 3.0 - st["far"]

    if not together:
        # Two bars of song, two bars of nothing
        before = st["song"]
        st["song"] = (st["song"] + beats) % 16
        singing = st["song"] < 8
        if st["song"] < before and st["left"] > 0:
            st["left"] -= 1
        want = np.arange(TREES) < st["left"]
        st["alive"] += (want - st["alive"]) * (1 - np.exp(-beats / 2))
        sway = 0.75 + 0.25 * np.sin(TAU * (st["run"] / 8 + st["tree"] / 5))
        wood = st["alive"][st["tree"]] * sway * (0.28 + 0.30 * ear.thump * s.drive) * (1.0 if singing else 0.45)
        rgb[st["wood"]] += (wood * f.knob["forest"])[:, None] * c["forest"]
        memory = max(0.0, 1 - s.calm / 56) if s.drops and s.drive < 0.5 else 0.0
        heard = h.note or ear.beat and h.since > 0.7
        if heard and st["wait"] > 0.2 and (singing or memory > 0.05):
            st["turn"] += 1
            st["fly"].append([0.12, 0 if singing else 1, 0 if singing else st["turn"] % 4, 1.0 if singing else memory])
            st["wait"] = 0.0
    else:
        act = 0 if s.since < 4 else (s.scene + max(0, s.drops - 1)) % 4
        a = b = None
        power = 0.62 + 0.16 * ear.thump
        run = st["run"]
        if s.since < 4 or st["reply"] > 4:  # they see each other
            since = min(s.since, 6 - st["reply"])
            reach = 0.75 + 0.75 * min(1.0, since / 2)
            thick = 0.62 if since < 2 else 0.45
            power = 1.0
            a = notes(far, run * 1.5, 5, thick) * (far < reach)
            b = notes(d_two, run * 1.5, 5, thick) * (d_two < reach)
            meet = np.abs(far - 1.5) < 0.10
            add(rgb, c["both"], meet * float(since >= 2) * max(0.0, 1 - (since - 2) / 1.5))
        elif act == 0:  # the plait: one winds down each post, the other winds up it
            q = st["post"]
            turn, y = st["phi"], st["py"] * 4.2
            one = np.cos(turn + y + run * TAU / 4) > 0.45
            two = np.cos(turn - y + run * TAU / 4) > 0.45
            add(rgb, c["lemon"], (one & ~two) * power, q)
            add(rgb, c["violet"], (two & ~one) * power, q)
            add(rgb, c["both"], (one & two) * (0.55 + 0.4 * ear.crack), q)
        elif act == 1:  # each pushes the other back across the frame
            line = 1.5 + 0.95 * np.sin(TAU * run / 16)
            a = notes(far, run, 4, 0.34) * (far < line)
            b = notes(d_two, run, 4, 0.34) * (far > line)
            add(rgb, c["both"], (np.abs(far - line) < 0.05) * 0.9)
        elif act == 2:  # phrase and answer, ceiling and floor
            mine = (st["step"] // 4) % 2 == 0
            walk = st["step"] / 3
            a = notes(g.around, walk / 16, 16, 0.42) * (g.y > 0.8) * (1.0 if mine else 0.16)
            b = notes(g.around, -walk / 16, 16, 0.42) * (g.y < -0.8) * (0.16 if mine else 1.0)
            climb = np.abs(g.y - (1 if mine else -1) * (1 - 2 * ((run / 4) % 1.0))) < 0.09
            add(rgb, c["lemon" if mine else "violet"], (climb & g.post) * 0.8)
        else:  # they pass straight through each other
            a = notes(far, run * 1.4, 2.5, 0.30) * st["odd"]
            b = notes(d_two, run * 1.4, 2.5, 0.30) * ~st["odd"]
        if a is not None:
            add(rgb, c["lemon"], a * power)
            add(rgb, c["violet"], b * power * 1.15)
        if h.note and st["wait"] > 0.2 and s.since > 3:
            st["turn"] += 1
            for who in (0, 1):  # both sing the melody now, from either end of the same way
                st["fly"].append([0.1, who, st["turn"] % 4, 1.0])
            st["wait"] = 0.0
    # The forest awake: as loud as the drums. It only grows where nothing else is lit.
    go = s.drive * min(1.0, 3 * f.energy)
    st["leap"] = 1.0 if ear.kick else st["leap"] * np.exp(-beats / 0.75)
    st["hum"] += (ear.rumble - st["hum"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["hum"] else 0.12)))
    st["flap"] = 0.0 if ear.snap else st["flap"] + beats
    st["flaps"] += int(ear.snap)
    if go > 0.3 and not f.pad["alone"].active:
        go *= 1.0 if together else 0.85
        dark = np.maximum(np.maximum(rgb[:, 0], rgb[:, 1]), rgb[:, 2]) < 0.10
        q, grown = st["post"], 0.45 + s.opened / 48  # more of the forest comes up as the song goes on
        tree = (st["pup"] < st["tall"] * (0.08 + 0.78 * st["leap"])) & (st["soon"] < grown) & dark[q]
        much = tree * (0.30 + 0.50 * st["leap"]) * go * st["near"][q] * f.knob["forest"]
        add(rgb, c["forest"] * 1.3, much, q)
        q = st["floor"]
        ghost = (st["mid"] < 0.62 * st["hum"]) & dark[q]
        if s.since > 2:  # but at the drop nothing gets in the way until those two have met
            add(rgb, c["violet"], ghost * (0.20 + 0.60 * st["hum"]) * go * st["near"][q], q)
        if st["flap"] < 1.2 and s.since > 2:
            q = st["wings"]
            beat = np.sin(np.pi * min(1.0, st["flap"] / 1.2) ** 0.6)  # open fast, fold slowly
            open_ = (st["wing"] < 1.9 * beat) & dark[q]
            tone = c["violet"] if together and st["flaps"] % 2 else c["lemon"]
            add(rgb, tone, open_ * (0.40 + 0.45 * beat) * go, q)
            add(rgb, c["both"], open_ * (st["wing"] > 1.9 * beat - 0.22) * 0.7 * go, q)
    rgb *= s.light

    # The melody in flight
    pace = 0.75 if together else 0.34
    xyz, keep = st["xyz"], []
    for one in st["fly"][-10:]:
        one[0] += pace * beats
        d, who, way, glow = one
        if not together and (who == 0) != (st["song"] < 8):
            one[3] = glow = glow * np.exp(-beats / 0.25)  # its turn is over
        done = d > (1.5 if together else 2.9)
        if done and together and who == 0:
            st["spark"].append([0.0, *on_way(st, way, 1.5)])
        if done or glow < 0.03:
            continue
        keep.append(one)
        mid, q = on_way(st, way, d if who == 0 else 3.0 - d)
        lit = dot(xyz[q], mid, 0.19) * s.hero_light * f.knob["notes"]
        rgb[q] *= (1 - 0.9 * np.minimum(lit, 1))[:, None]
        rgb[q] += (lit * glow)[:, None] * (c["lemon"] if who == 0 else 0.8 * c["violet"] + 0.2 * c["both"])
    st["fly"] = keep
    for one in st["spark"][-4:]:
        one[0] += beats
        q = one[2]
        rgb[q] += (dot(xyz[q], one[1], 0.16 + 0.22 * one[0]) * max(0.0, 1 - one[0]))[:, None] * c["both"]
    st["spark"] = [one for one in st["spark"][-4:] if one[0] < 1]

    # The bird on its perch, and the other one once it has come
    alone = 0.85 if together or st["song"] < 8 else 0.30
    size = 0.20 + 0.10 * h.level * (together or st["song"] < 8)
    bird = np.clip((size - st["perch"]) / 0.05, 0, 1)
    add(rgb, c["lemon"], bird * alone * max(s.hero_light, 0.25), st["at_perch"])
    if st["duet"] > 0.02:
        add(rgb, c["violet"], np.clip((size + 0.06 - st["end"]) / 0.05, 0, 1) * st["duet"], st["at_end"])
    f.light("answer", c["violet"], 0.25 + 0.75 * st["duet"])
