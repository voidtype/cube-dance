"""Counting sides. A hard, ice-white triangle turns in the front of the frame, lit only near its corners, where
its sides really cut the truss, so three sides are three sharp arrowheads with dark between them. Every phrase one
more corner is hammered in: square, pentagon, hexagon, until it's almost a circle. The lead makes each corner spit
violet, and a corner of the shape that passes a corner of the cube lights the bar behind it, the edge of a long
glass prism. The drop smashes it back to three sides: the broken ones race apart as spears, and the count starts
again, faster. Later rounds cross two triangles into a star, or leave only the corners, flying."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Polygon (Dirtyphonics Remix)", "artist": "Shock One", "bpm": 131.31, "seconds": 344}
SWATCHES = {"ice": "#e4f4ff", "violet": "#7a14ff", "deep": "#1a2cff"}
MOST = 8  # sides, before it has to break


def ring(x, y):
    """How far round the square each light is, 0 to 1 clockwise from the top left, and how far out."""
    out = np.maximum(np.abs(x), np.abs(y))
    a, b = x / out, y / out
    u = np.select([b >= 0.9999, a >= 0.9999, b <= -0.9999], [(a + 1) / 8, 0.25 + (1 - b) / 8, 0.5 + (1 - a) / 8],
                  0.75 + (b + 1) / 8)
    return u.astype(np.float32), out.astype(np.float32)


def setup(cube):
    x, y, z = np.asarray(cube.xyz).T
    front, back = np.flatnonzero(z > 0.95), np.flatnonzero(z < -0.95)
    rails = np.flatnonzero(np.abs(z) <= 0.95)
    u, out = ring(x, y)
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "at": Place(cube), "u": u, "out": out,
            "front": front, "back": back, "rails": rails, "depth": ((0.95 - z[rails]) / 1.9).astype(np.float32),
            "which": np.round(u[rails] * 4).astype(int) % 4,
            "marks": np.arange(3) / 3, "turn": 0.0, "goal": 0.0, "count": -1, "hammer": [0.0, 9.0], "spits": [],
            "smash": 99.0, "shards": cube.rng.random(7), "pace": 0.10 + 0.12 * cube.rng.random(7), "calm": 0.0}


def gap_to(u, marks):
    """Distance round the ring to the nearest corner of the shape, and the length of the side it's on."""
    m = np.sort(marks % 1.0).astype(np.float32)
    i = np.searchsorted(m, u)
    low, high = np.append(m[-1] - 1, m)[i], np.append(m, m[0] + 1)[i]
    return np.minimum(u - low, high - u), high - low


def shape(u, out, marks, reach):
    """The arms of every corner. The sides cut inwards, so they run further on the inner tubes, then leave the
    truss. All corners together always light the same share, so each new one makes them shorter, and they count."""
    gap, _ = gap_to(u, marks)
    arm = reach * 0.5 / len(marks) * (1.36 - 0.9 * (out - 0.97))
    return np.clip((arm - gap) / 0.004 + 0.5, 0, 1), gap


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["spits"].clear()
        st.update(smash=99.0, count=-1, marks=np.arange(3) / 3)
    st["calm"] += ((s.drive < 0.5) - st["calm"]) * (1 - np.exp(-beats / 2))
    calm, storm = st["calm"], s.storm
    act = s.scene % 4 if s.drops else 0

    # --- counting ---
    pace = 8 if s.drops and s.drive > 0.5 else 16
    step = max(0, ear.beats - st["score"]._began) // pace
    smashed = s.drop
    if step != st["count"] or s.drop:
        n = len(st["marks"])
        if s.drop or n >= MOST or s.drops and act != 3 and step % 4 == 0 and st["count"] >= 0:
            smashed = smashed or n > 3
            st["marks"] = np.arange(3) / 3
        elif st["count"] >= 0:
            m = st["marks"]
            fresh = (m[-1] + 1) / 2  # halfway along the last side
            st["marks"] = np.append(m, fresh)
            st["hammer"] = [n, 0.0]
        st["count"] = step
    if smashed:
        st["smash"] = 0.0
    n = len(st["marks"])
    st["marks"] += (np.arange(n) / n - st["marks"]) * (1 - np.exp(-beats / 0.35))
    st["hammer"][1] += beats
    st["smash"] += beats

    # --- turning: a ratchet on the beat, a slow drift when there's none ---
    way = 0 if f.freeze else -1 if f.reverse else 1
    if ear.beat and s.drive > 0.4:
        st["goal"] += way * (1 / 12 if storm > 0.5 else 1 / 24)
    st["goal"] += way * beats * (0.012 + 0.012 * s.drive)
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    marks = st["marks"] + st["turn"]
    if h.note:
        st["spits"].append(0.0)
        del st["spits"][:-4]
    st["spits"] = [a + beats for a in st["spits"] if a < 1.1]
    fling = min(0.085, 0.30 / n)  # never as far as the next corner

    # --- the shape, on the front ---
    F = st["front"]
    u, out = st["u"][F], st["out"][F]
    white, purple = np.zeros(len(F), np.float32), np.zeros(len(F), np.float32)
    reach = 0.25 - 0.10 * calm + 0.04 * storm + (0.05 + 0.13 * storm) * ear.thump * s.drive
    body, gap = shape(u, out, marks, reach)
    if act == 1 and s.drive > 0.5:  # a second triangle against the first: lit where only one of them is
        other, gap2 = shape(u, out, np.arange(3) / 3 - st["turn"] + 1 / 6, reach * 0.8)
        both = body * other
        white += body - both
        purple += (other - both) * 0.9
        gap = np.minimum(gap, gap2)
    elif act == 2 and s.drive > 0.5:  # only the corners, with a tail
        m = np.sort(marks % 1.0)
        behind = (np.append(m, m[0] + 1)[np.searchsorted(m, u)] - u) if way >= 0 else gap
        white += (behind < 0.045) * 1.0
        purple += np.clip(1 - behind / 0.12, 0, 1) * 0.8
    else:
        white += body * (0.80 - 0.45 * calm)
    tip = np.clip(1.6 - gap / 0.013, 0, 1)
    white *= 1 - tip
    # the violet it spits runs out from every corner along the sides
    spit = np.zeros(len(F), np.float32)
    for age in st["spits"]:
        spit += np.clip(1.5 - np.abs(gap - fling * (1 - np.exp(-2.8 * age))) / 0.008, 0, 1) * (1 - age / 1.2)
    # the hammer
    k, age = st["hammer"]
    if age < 2 and k < n:
        away = np.abs((u - marks[k] + 0.5) % 1 - 0.5)
        white += np.clip(1.5 - np.abs(away - 0.05 * age) / 0.02, 0, 1) * (1 - age / 2)
    # broken sides
    if st["smash"] < 5:
        age = st["smash"]
        away = np.full(len(F), 9, np.float32)
        for i, (at, v) in enumerate(zip(st["shards"], st["pace"])):
            here = at + (v if i % 2 else -v) * 1.6 * (1 - np.exp(-age / 1.6))
            away = np.minimum(away, np.abs((u - here + 0.5) % 1 - 0.5))
        white = np.maximum(white, (away < 0.026 * (1 - age / 5)) * (1 - age / 6))
    white *= 1 - np.clip(spit, 0, 0.9)
    world = np.outer(white, c["ice"]) + np.outer(purple, c["violet"])
    hero = np.outer(np.clip(spit, 0, 1) * 1.1, c["violet"] * 0.85 + 0.12)
    hero += np.outer(tip * (0.55 + 0.45 * h.shine), c["violet"] * (0.9 - 0.2 * h.shine) + 0.3 * h.shine)
    rgb[F] += (world * s.light + hero * s.hero_light) * (0.35 + 0.65 * alive)

    # --- the prism behind it: the bars, and the far end a little late ---
    R, d = st["rails"], st["depth"]
    # corners of the cube sit at 0, 1/4, 1/2 and 3/4 round the ring
    near = np.array([np.abs((marks - q + 0.5) % 1 - 0.5).min() for q in (0.0, 0.25, 0.5, 0.75)])
    lit = np.clip(1.6 - near / 0.022, 0, 1)
    bar = lit[st["which"]] * (0.55 - 0.3 * calm) * (1 - 0.6 * d)
    if st["smash"] < 4:  # spears, straight back and out
        head = st["smash"] * 0.55
        bar = np.maximum(bar, ((d < head) & (d > head - 0.45)) * (1.0 - st["smash"] / 5))
    rgb[R] += np.outer(bar, c["ice"]) * (s.light * alive)
    B = st["back"]
    far, gap = shape(st["u"][B], st["out"][B], marks - 0.03, reach * 0.4)
    rgb[B] += np.outer(far * (0.22 + 0.14 * storm) + np.clip(1.5 - gap / 0.012, 0, 1) * 0.3, c["deep"]) * (s.light * alive)
