"""An orange grove at sunset, for a tune named after a bright little bird.

Oranges hang on the bare frame, each a round lamp with a red rim. Every lead note ripens one, higher
notes higher in the tree, and its glow finds the dark leaves beside it. Swallows with swept wings cut
through: a turquoise blade on the frame with a black shadow behind it, turning on the snare.
Breakdown: a crimson sun sinks behind one corner while a single bird circles.
First drop, the shaken tree: eight oranges let go together, hit the ground on the beat, splash and
bounce up the posts, then roll round the rails, then swap branches.
Second drop, the cut orange: the whole cube is one fruit sliced open, a few juicy segments
with pale pith between them, turning a notch on each beat, then the fruit falls through the slices.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
SONG = {"title": "Etherwood, Hugh Hardie - TANGARA (Original Mix)", "artist": "", "bpm": 174, "seconds": 223}
SWATCHES = {"orange": "#ff6a00", "rind": "#e02000", "zest": "#ffc060", "leaf": "#0c7a1c",
            "bird": "#00d8d0", "sun": "#d00a2c", "dusk": "#3a12a0"}
HUNG = 14
RING = ((0, 1), (1, 1), (1, 0), (0, 0))  # corners of a square, in order


def setup(cube):
    rng = cube.rng
    xyz = np.array(cube.xyz, np.float32)
    # Fruit hang at uneven places along the edges, one or two to an edge, sorted by height
    ends = [(a, a ^ b) for a in range(8) for b in (1, 2, 4) if a < a ^ b]
    spots = [cube.corner_xyz[a] + (cube.corner_xyz[b] - cube.corner_xyz[a]) * w
             for (a, b), w in zip(ends + ends[1:12:6], np.tile([0.3, 0.62, 0.48, 0.74], 4))]
    hung = np.array(spots, np.float32)[:HUNG]
    hung = hung[np.argsort(hung[:, 1] + 0.05 * rng.random(HUNG))]
    # Leaves: short hard dashes along each strip
    leaf = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        i = part.start + int(rng.integers(0, 8))
        while i < part.stop:
            size = int(rng.integers(4, 10))
            leaf[i:min(i + size, part.stop)] = rng.uniform(0.45, 1)
            i += size + int(rng.integers(6, 15))
    slices = []  # the cut fruit seen along either diagonal: which tenth, and how far out
    for yaw in (TAU / 8, 3 * TAU / 8):
        p = turned(xyz, yaw=yaw, pitch=0.45)
        slices.append((np.arctan2(p[:, 1], p[:, 0]) / TAU * 10, np.hypot(p[:, 0], p[:, 1])))
    gap = np.linalg.norm(xyz[:, None] - hung[None], axis=2)
    return {"hero": Hero("lead", 290, 950), "score": Score(), "at": Place(cube), "xyz": xyz,
            "hung": hung, "gap": gap.astype(np.float32), "leaf": leaf, "ripe": np.zeros(HUNG), "last": 0,
            "birds": [], "beats": 0.0, "wait": 4.0, "turn": 0, "splash": np.zeros(8), "low": np.zeros(8, bool),
            "side": 0, "cut": 0.0, "goal": 0.0, "sliced": False, "slices": slices, "ground": np.flatnonzero(xyz[:, 1] < -0.6)}


def fruit(rgb, c, xyz, gap, r, power, there):
    """One round lamp: red rind, orange flesh, a pale shine on its upper side."""
    near = np.flatnonzero(gap < r)
    if not len(near):
        return
    d = gap[near] / r
    shine = np.linalg.norm(xyz[near] - (there + np.array([0, 0.35 * r, 0], np.float32)), axis=1) < 0.4 * r
    skin = np.where((d > 0.72)[:, None], c["rind"] * 0.75, c["orange"])
    rgb[near] = np.maximum(rgb[near] * (1 - min(1, power)), np.where(shine[:, None], c["zest"], skin) * power)


def loose(mode, b):
    """Where the eight loose oranges are, for this scene, b beats since the drop."""
    i = np.arange(8)
    ring = np.array([(2 * a - 1, 2 * z - 1) for a, z in RING], np.float32) * 1.27
    if mode == 0:  # falling and bouncing on the posts. All together first, then in turn
        late = np.where(i < 4, 0, 1.0) + (0 if b < 8 else (i % 4) * 0.5)
        p = ((b + 1 - late) / 2) % 1.0
        y = -1.2 + 2.45 * 4 * p * (1 - p)
        xz = ring[i % 4]
    elif mode == 1:  # rolling round, the ground one way and the top the other
        w = (b / 2 + (i % 4 // 2) * 2 + (i % 2) * 0.45) % 4
        w = np.where(i < 4, w, (-w) % 4)
        k, u = w.astype(int), (w % 1)[:, None]
        u = u * u * (3 - 2 * u)
        xz = ring[k % 4] * (1 - u) + ring[(k + 1) % 4] * u
        y = np.where(i < 4, -1.25, 1.25)
    else:  # swapping branches: pairs pass each other on the rails, then on the posts
        step, u = int(b // 2), np.clip((b % 2) / 1.4, 0, 1)
        u = u * u * (3 - 2 * u)
        side = np.where(i % 2, 1.0, -1.0) * (1 - 2 * u) * 1.27
        other = np.where(i % 4 < 2, 1.27, -1.27)
        top = np.where(i < 4, 1.27, -1.27)
        sets = [(side, top, other), (other, side, top), (top, other, side)][step % 3]
        return np.stack(sets, 1).astype(np.float32)
    return np.column_stack((xz[:, 0], y, xz[:, 1])).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz, rng = st["hero"], st["at"], st["xyz"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["birds"], st["wait"] = [], 4.0
        st["ripe"][:] = st["splash"][:] = 0
    st["beats"] += step
    heard = float(np.clip(f.energy * 5, 0, 1))
    late = ((f.track.progress if f.track else None) or 0) > 0.55  # joined halfway through
    rest = float(np.clip((s.calm - 2) / 6, 0, 1)) * (s.drops > 0 or s.opened > 16 or late)
    # Dropped into the middle of a chorus there has been no drop, but the deck knows
    storm = s.storm if s.drops else float(np.clip((s.storm - 0.4) / 0.6, 0, 1)) if f.track else 0.0
    if s.drop or not s.drops:
        st["sliced"] = late or s.drops > 0 and s.drops % 2 == 0
    slices = st["sliced"] and s.scene % 2 == 0
    if s.drop:
        st["beats"], st["wait"], st["cut"], st["goal"] = 0.0, 1.0, 0.0, 0.0

    # The sun goes down behind one corner
    if rest > 0:
        sink = 1.15 - 2.5 * min(1, s.calm / 56)
        d = np.linalg.norm(xyz - np.array([-1.3, sink, 1.3], np.float32), axis=1)
        disc = (d < 1.05) * np.where(d > 0.93, 1.0, 0.38)
        rgb += (disc * rest * heard * (0.75 + 0.25 * h.level))[:, None] * c["sun"]
        rgb += ((g.x > 0.9) & (g.z < -0.9) & g.post)[:, None] * c["dusk"] * 0.35 * rest * heard

    # The cut orange: hard segments round an axis through two faces
    if slices and storm > 0.05:
        if ear.beat:
            st["goal"] += 0.5
        st["cut"] += (st["goal"] - st["cut"]) * (1 - np.exp(-step / 0.12))
        tenth, out = st["slices"][s.scene // 2 % 2]
        turn = (tenth + st["cut"]) % 10
        which, w = turn.astype(int), turn % 1
        lit = np.isin(which, (0, 3, 5, 8))
        flesh = lit & (w > 0.16) & (w < 0.84)
        pith = lit & ~flesh & (w > 0.06) & (w < 0.94)
        rind = lit & (out > 1.62)
        juice = 0.45 + 0.55 * np.where(which % 2, ear.thump, ear.crack)
        rgb += (flesh * juice * storm)[:, None] * np.where(rind[:, None], c["rind"], c["orange"])
        rgb += (pith * 0.7 * storm)[:, None] * c["zest"]

    # Eight loose oranges, and the splash where they land
    elif storm > 0.05:
        b = st["beats"]
        mode = 0 if s.since < 32 else s.scene % 3
        where = loose(mode, b)
        low = where[:, 1] < -1.0
        hit = low & ~st["low"] if mode == 0 else np.zeros(8, bool)
        st["low"] = low
        st["splash"][hit] = 1.0
        r = 0.32 + 0.12 * ear.thump
        for k in range(8):
            off = xyz - where[k]
            gap = np.sqrt(np.einsum("ij,ij->i", off, off))
            fruit(rgb, c, xyz, gap, r, storm * 0.95, where[k])
            wet = st["splash"][k]
            if wet > 0.05 and mode == 0:
                far = 0.25 + 1.05 * (1 - wet)
                spray = st["ground"][np.abs(gap[st["ground"]] - far) < 0.10]
                rgb[spray] += wet * storm * c["zest"]
    st["splash"] *= np.exp(-step / 0.7)

    # Hanging fruit: a note ripens one, and its light finds the leaves
    if h.note:
        k = int(np.clip(round(h.pitch * (HUNG - 1)) + rng.integers(-2, 3), 0, HUNG - 1))
        if k == st["last"]:
            k = (k + 5) % HUNG
        st["ripe"][k], st["last"] = 1.0, k
    st["ripe"] *= np.exp(-step / 1.6)
    st["ripe"][st["last"]] = max(st["ripe"][st["last"]], h.level * h.shine)
    # A new fruit joins the kick every sixteen beats of the intro
    pulse = np.zeros(HUNG)
    if not s.drops and rest < 0.5:
        for j in range(1 + min(3, s.opened // 16)):
            pulse[(j * 5 + s.opened // 4) % HUNG] = 0.25 + 0.5 * ear.thump
    glow = np.maximum(st["ripe"], pulse * heard)
    leaves = np.zeros(g.n, np.float32)
    lamps = []
    for k in np.flatnonzero(glow > 0.04):
        gap = st["gap"][:, k]
        near = np.flatnonzero(gap < 0.95)
        leaves[near] = np.maximum(leaves[near], np.minimum(1.25 - gap[near] / 0.75, 1) * glow[k])
        lamps.append(k)
    rgb += (st["leaf"] * leaves * (1 - 0.6 * storm))[:, None] * c["leaf"]
    rgb *= s.light
    for k in lamps:
        fruit(rgb, c, xyz, st["gap"][:, k], 0.20 + 0.13 * min(1, glow[k] * 1.5), glow[k] * s.hero_light, st["hung"][k])

    # Swallows: a swept blade, dark behind it
    st["wait"] -= step
    if (st["wait"] <= 0 or ear.snap and storm > 0.5 and st["wait"] < 2) and heard > 0.3 and len(st["birds"]) < 3:
        st["turn"] += 1
        st["birds"].append([0.0, st["turn"] * TAU * 0.382, rng.uniform(-0.5, 0.5), 5.0 if storm < 0.5 else 2.6])
        st["wait"] = 8.0 if storm < 0.5 else 4.0
    for bird in st["birds"]:
        bird[0] += step / bird[3]
        u, yaw, lift, _ = bird
        a = yaw + 1.1 * (u - 0.5)  # banks as it goes
        ahead = np.array([np.sin(a), 0, np.cos(a)], np.float32)
        side = np.array([ahead[2], 0, -ahead[0]], np.float32)
        y = lift + 2.2 * (2 * u - 1) ** 2 - 0.9  # swoops down and up
        fwd, wide = xyz @ ahead - (u * 5.4 - 2.7), np.abs(xyz @ side)
        back = fwd + 0.65 * wide
        tall = np.abs(xyz[:, 1] - y) < 0.85
        blade = tall & (np.abs(back) < 0.10)
        rgb[tall & (back < 0) & (back > -0.55)] *= 0.08
        rgb[blade] = c["bird"] * s.hero_light * heard
    st["birds"] = [b for b in st["birds"] if b[0] < 1]
    np.clip(rgb, 0, 1, out=rgb)
