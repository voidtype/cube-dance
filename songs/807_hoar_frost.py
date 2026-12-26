"""Hoar frost. Every hit makes a few more white needles shoot out along the wood, always pointing down the wind:
blue-grey at the root, glass at the tip. The bass is the wind, and each growl runs a glint down the whole crust.
When a branch has all it can hold it's flicked: the crust jumps off along the wood in splinters behind a hard white
crack and leaves raw black. At a drop everything lets go at once from the middle of the front. After it
the bare wood is split, and the snare shows amber sap wherever there's no frost. From the second drop the crack itself
is amber."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tommy's Theme (Noisia's 'Outer Edges' Remix)", "artist": "Noisia", "bpm": 150.0, "seconds": 267}
SWATCHES = {"root": "#4c6c9c", "glass": "#e4f8ff", "blue": "#2456c8", "sap": "#ff8a10"}

FRONT = (2, 10, 0, 1)  # left post, top, right post, bottom of the front face
BACK = (6, 5, 4, 8)
# Facets on each edge, then which front sides take the frost before and after each flick
SHAPES = ((3, (2, 10), (0, 1)),          # one half of the front, then the other
          (1, (2, 0), (10, 1)),          # one giant needle for a whole post, then for a whole rail
          (6, (2, 10, 0, 1), (2, 10, 0, 1)),  # a fine fur all round
          (2, (10, 0), (1, 2)))
FUR = 2


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = (np.clip(p[np.arange(cube.n), axis], -0.999, 0.999) * 0.5 + 0.5).astype(np.float32)
    front = np.isin(g.edge, FRONT)
    rng = cube.rng
    return {"hero": Hero("bass"), "score": Score(), "at": g, "u": u, "front": front,
            "edge": g.edge, "depth": np.where(front, 1.0, 0.6).astype(np.float32),
            "thin": g.lane < 0.5, "split": ((u * 7).astype(int) % 2 == 1) & (g.lane < 0.6) & front,
            "rank": rng.permuted(np.tile(np.arange(6) / 6, (12, 1)), axis=1),
            "rag": (0.62 + 0.38 * g.lane).astype(np.float32), "pace": (0.35 + 0.75 * rng.permutation(g.lane)).astype(np.float32),
            "slant": ((g.x + g.y) / 4 + 0.5).astype(np.float32),
            "hit": np.sqrt(g.x**2 + g.y**2 + (g.z - 1) ** 2).astype(np.float32),
            "len": np.zeros((12, 6)), "fly": np.zeros((12, 6)), "grown": 0.0, "shape": FUR, "flown": FUR,
            "half": 0, "flick": 99.0, "burst": False, "dir": 1, "glints": [], "sap": 0.0, "count": 0, "jolt": 0.0}


def goals(st, busy):
    """How long each needle wants to be, by edge and facet."""
    many, *halves = SHAPES[st["shape"]]
    sides = halves[st["half"] % 2]
    if st["shape"] == FUR:
        fill = np.clip((st["grown"] * 1.17 - st["rank"]) * 6, 0, 1)
    else:  # one facet after another, down the wind
        fill = np.clip(st["grown"] * many - np.arange(6), 0, 1)[None].repeat(12, axis=0)
    fill = fill * (np.arange(6) < many)
    want = np.zeros((12, 6))
    want[list(sides)] = fill[list(sides)]
    if busy:
        behind = [BACK[3 - FRONT.index(e)] for e in sides]
        want[behind] = fill[behind]
    return want


def let_go(st, burst, shape):
    st["fly"], st["flown"] = st["len"].copy(), st["shape"]
    if burst:
        st["fly"][:], st["flown"] = 0, FUR
        st["fly"][list(FRONT)] = 1.0
    st["len"] = np.zeros((12, 6))
    st["flick"], st["burst"], st["count"], st["grown"] = 0.0, burst, 0, 0.0
    st["half"] += 1
    st["shape"] = shape  # bare wood: the next crust may take another shape


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["glints"].clear()
        st["len"][:] = 0
        st.update(flick=99.0, count=0, grown=0.0, sap=0.0)
    st["flick"] = min(99.0, st["flick"] + beats)
    busy = s.drive > 0.45
    hard = s.storm > 0.6 or s.drops > 0 and s.drive > 0.75
    scene = (s.scene + s.drops) % 4 if s.drops else (s.opened // 32) % 4

    # --- what the hits do to the crust
    if s.drop:
        let_go(st, True, scene)
        st["dir"] = 1 if s.drops % 2 else -1
    elif ear.beat:
        st["count"] += 1
        hold = 4 if hard else 8
        if busy and st["count"] >= hold and s.since > 3:
            let_go(st, False, scene)
            if s.scene % 2:
                st["dir"] = -st["dir"]
        st["grown"] += (0.17 if hard else 0.09) if busy else 0.03
    if ear.kick and busy and not ear.beat:
        st["grown"] += 0.05
    if ear.snap:
        st["grown"] += 0.10 if busy else 0.03
        st["sap"] = 1.0
        st["jolt"] = 1.0
    if h.note:
        st["glints"] = st["glints"][-2:] + [0.0]
        if not busy:
            st["grown"] += 0.03
    if not busy and st["grown"] > 1.6:  # nothing shook it for a long while, so it lets go by itself
        let_go(st, False, FUR)
    st["sap"] *= np.exp(-beats / 0.5)
    st["jolt"] *= np.exp(-beats / 0.35)
    st["len"] += (goals(st, busy) - st["len"]) * (1 - np.exp(-beats / 0.12))

    # --- the crust: each run of lights is a needle with its own ragged tip
    way = -st["dir"] if f.reverse else st["dir"]
    u = st["u"] if way > 0 else 1 - st["u"]
    many, edge = SHAPES[st["shape"]][0], st["edge"]
    cell = u * many
    facet = np.minimum(cell.astype(np.int64), many - 1)
    within = cell - facet
    gust = 0.72 + 0.36 * h.level
    long = (st["len"][edge, facet] * gust).astype(np.float32) * st["rag"]
    along = within / np.maximum(long, 1e-3)
    on = (along < 1) & (long > 0.03)
    if st["shape"] == FUR:
        on &= st["thin"]
    tip = np.where(on, along, 0) ** 4
    amount = on * st["depth"] * alive

    # Glints: a hard bright patch blown along every edge, one for each growl
    shine = np.zeros_like(u)
    for i in range(len(st["glints"])):
        st["glints"][i] += beats / 1.1
        d = st["glints"][i] * 1.3 - u
        shine = np.maximum(shine, (d > 0) * (d < 0.26) * np.float32(1.0))
    st["glints"] = [v for v in st["glints"] if v < 1.1]

    bared = np.ones_like(u)
    if st["flick"] < 5:
        # The crack runs across and the crust leaves behind it. At a drop it runs out from the middle of the front.
        late = 0.35 * st["hit"] if st["burst"] else 0.8 * (st["slant"] if way > 0 else 1 - st["slant"])
        age = st["flick"] - late
        gone = np.maximum(age, 0)
        w = u - gone * st["pace"] * (0.75 if st["burst"] else 0.55)
        n = SHAPES[st["flown"]][0]
        at = np.clip((w * n).astype(np.int64), 0, n - 1)
        bit = w * n - at
        size = st["fly"][edge, at].astype(np.float32) * st["rag"] * np.maximum(0.15, 1 - 0.28 * gone)
        chip = (w > 0) * (bit < size) * np.exp(-gone / 0.9) * st["depth"] * alive
        rgb += (chip * (0.35 + 0.35 * st["burst"] + 0.5 * (gone > 0)))[:, None] * c["glass"]
        bared = (age > 0).astype(np.float32)
        crack = np.abs(age - 0.05) < 0.08
        rgb += (crack * alive)[:, None] * c["sap" if s.drops >= 2 else "glass"]
    amount = amount * bared

    # Sap in the split wood, only where there's no frost
    if s.drops and st["sap"] > 0.03:
        gap = st["split"] & (st["len"].max(axis=1) < 0.05)[edge]
        rgb += (gap * st["sap"] * bared * s.drive * 0.9)[:, None] * c["sap"]

    rgb *= s.light
    show = max(s.hero_light, s.light)
    body = amount * (0.24 + 0.20 * h.level + 0.10 * ear.thump)
    rgb += (body * (1 - tip) * show)[:, None] * (c["root"] + (c["blue"] - c["root"]) * (0.35 + 0.5 * h.level))
    rgb += (amount * (tip * (0.75 + 0.5 * st["jolt"]) + shine * 0.75) * show)[:, None] * c["glass"]
