"""Hoar frost. Every hit makes a few more white needles shoot out along the wood, always pointing down the wind:
blue-grey at the root, glass at the tip. The bass is the wind, and each growl runs a glint down the whole crust.
When a branch has all it can hold it's flicked: the crust jumps off along the wood in splinters behind a hard white
crack and leaves raw black. At a drop everything lets go at once from the middle of the front. After it
the bare wood is split and amber sap shows through in the loud parts. Every other drop is the wood's turn: over the last
four beats the frost shrinks to a few blue needles, then the crust bursts off one post at a time, one a beat, and
the wood under it floods with strong amber sap that runs, throbs with the kick, and slowly freezes over again."""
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
            "thin": g.lane < 0.5, "split": ((u * 6).astype(int) % 3 == 1) & (g.lane < np.where(front, 0.62, 0.3)),
            "turnof": np.select([g.edge == 2, g.edge == 0, g.edge == 10, g.edge == 1], [0, 1, 2, 3], 1).astype(np.float32),
            "flood": 99.0,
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
    st["flood"] = min(99.0, st["flood"] + beats)
    few = float(np.clip(s.togo / 4, 0, 1)) if s.togo < 4 and s.since > 8 else 1.0  # shrinking before a drop
    scene = (s.scene + s.drops) % 4 if s.drops else (s.opened // 32) % 4

    # --- what the hits do to the crust
    if s.drop:
        let_go(st, True, scene)
        song = f.track  # joined part way through, the count of drops is wrong, so go by the place in the song
        far = (song.elapsed or 0) / song.duration if song and song.duration else 0.0
        if (0.35 < far < 0.48 or far > 0.65) if far else s.drops % 2 == 0:
            st["flood"] = 0.0
        st["dir"] = 1 if s.drops % 2 else -1
    elif ear.beat:
        st["count"] += 1
        hold = 4 if hard else 8
        if busy and st["count"] >= hold and s.since > 3 and few == 1:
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
    if few < 1:
        on &= g.lane < 0.12 + 0.75 * few
    tip = np.where(on, along, 0) ** 4 * few
    amount = on * st["depth"] * alive * (0.45 + 0.55 * few)

    # Glints: a hard bright patch blown along every edge, one for each growl
    shine = np.zeros_like(u)
    for i in range(len(st["glints"])):
        st["glints"][i] += beats / 1.1
        d = st["glints"][i] * 1.3 - u
        shine = np.maximum(shine, (d > 0) * (d < 0.26) * np.float32(few))
    st["glints"] = [v for v in st["glints"] if v < 1.1]

    bared = np.ones_like(u)
    flooded = st["flood"] < 14  # nothing but sap to see
    if st["flick"] < 5 and not flooded:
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

    # Sap in the split wood, all through the loud parts, and no frost sticks to it
    if s.drops and s.calm < 16 and few == 1 and not flooded:
        rgb[st["split"]] = 0.0
        amount = amount * ~st["split"]
        rgb += (st["split"] * bared * st["depth"] * (alive * (0.62 + 0.35 * st["sap"])))[:, None] * c["sap"]

    rgb *= s.light
    show = max(s.hero_light, s.light)
    if not flooded:
        body = amount * (0.24 + 0.20 * h.level + 0.10 * ear.thump)
        rgb += (body * (1 - tip) * show)[:, None] * (c["root"] + (c["blue"] - c["root"]) * (0.35 + 0.5 * h.level))
        rgb += (amount * (tip * (0.75 + 0.5 * st["jolt"]) + shine * 0.75) * show)[:, None] * c["glass"]

    # The wood's own drop: one side a beat lets its crust go and floods, then slowly freezes over
    if st["flood"] < 24:
        t, turn = st["flood"] - st["turnof"], st["turnof"]
        runs = (3 * u + 0.6 * g.lane - 0.8 * st["flood"]) % 1.0 < 0.66  # it runs down the wood in long slugs
        frozen = np.clip((st["flood"] - 14) / 10, 0, 1)
        sap = np.where(t < 1, 1.0, np.where(runs, 1.0, 0.06)) * (0.80 + 0.20 * ear.thump) * (t >= 0)
        sap = sap * (g.lane >= frozen * 1.01) * st["depth"] * (st["front"] | (g.lane > 0.6))
        ice = (t < 0) * (within < 0.8) * 0.30 * st["front"]  # still waiting for its turn
        burst = np.clip(1 - np.abs(t - 0.06) / 0.10, 0, 1) * st["front"]
        hide = np.where(t < 0, 0.0, 1 - np.minimum(1, 2 * sap))
        rgb *= hide[:, None]
        rgb += (sap * alive * (1 - burst))[:, None] * c["sap"]
        rgb += ((ice + burst) * alive)[:, None] * c["glass"]
