"""A creature sewn together badly. Mismatched slabs of bruise purple and sick yellow lie along the edges, their
ends bitten by thick black stitches, and the growl tears a raw red wound open in the middle of them. In the intro
a needle sews them on one at a time; in the breakdown it creeps back and puts each where it belongs while the thing
breathes. The drop pops the seams one by one and the slabs are hauled round the corners, in three jerks, to the
wrong places. Later there are only three, swollen huge, and then they all heave the same way at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hideous (LeStR Remix)", "artist": "Black Sun Empire, Noisia, LeStR", "bpm": 174.0, "seconds": 293}
SWATCHES = {"bruise": "#6a18ea", "sick": "#c6cc00", "raw": "#ff1a1a", "needle": "#fff2d8", "liver": "#a01070"}

# Where each slab belongs: from corner, to corner, how far along, half its length, colour
BODY = ((4, 6, 0.52, 0.20, "bruise"), (1, 5, 0.42, 0.17, "sick"), (6, 7, 0.55, 0.22, "liver"),
        (5, 7, 0.40, 0.21, "bruise"), (0, 2, 0.60, 0.16, "sick"), (2, 6, 0.40, 0.18, "bruise"),
        (1, 3, 0.36, 0.23, "sick"), (0, 4, 0.62, 0.15, "bruise"), (3, 7, 0.50, 0.17, "sick"))
N = len(BODY)


def setup(cube):
    at = Place(cube)
    slabs = [{"home": True} for _ in BODY]
    for i, one in enumerate(slabs):
        put_home(one, i, 9.0)
    return {"hero": Hero("bass", 50, 280), "score": Score(), "slabs": slabs, "rag": (at.lane - 0.5) * 0.09,
            "wait": 9.0, "sew": 0.0, "breath": 0.0, "turn": 0, "many": 1.0, "size": 1.0, "popped": N}


def put_home(one, i, age=0.0):
    """Sew a slab on where it should be. ``age`` is beats since the needle went in."""
    a, b, u, _, _ = BODY[i]
    one.update(way=(a, b, None), start=u, end=u, gone=9.0, age=age, home=True, burst=9.0)


def haul(one, rng, axis=None):
    """Drag a slab round the nearest corner on to another edge, usually past where it should stop."""
    a, b, d = one["way"]
    u = one["end"]
    if d is not None:
        a, b, u = b, d, u - 1
    if u < 0.5:
        a, b, u = b, a, 1 - u
    turns = [t for t in (4, 2, 1) if t != a ^ b]
    turn = axis if axis in turns else turns[int(rng.integers(2))]
    one.update(way=(a, b, b ^ turn), start=u, end=1 + float(rng.uniform(0.34, 0.68)), gone=0.0, home=False, burst=0.0)


def jerks(t):
    """Three tugs on the thread, each one sticking."""
    if t >= 1:
        return 1.0
    k = int(3 * t)
    return (k + min(1.0, (3 * t - k) * 2.6) ** 0.6) / 3


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, slabs = st["hero"], st["slabs"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    loose = s.storm > 0.6 and s.drops > 0
    rest = 0.0 if loose else 1 - s.drive
    st["wait"] += beats
    st["breath"] = (st["breath"] + beats / 8) % 1.0
    if f.discontinuity:
        for i, one in enumerate(slabs):
            put_home(one, i, 9.0)
        st["popped"] = N

    # --- who is on, and how big ----------------------------------------------------------
    scene = -1
    if loose:
        scene = ((0, 1, 2, 0) if s.drops % 2 else (1, 2, 0, 1))[s.scene % 4]
        many, size = ((N, 1.0), (3, 1.6), (6, 1.1))[scene]
    else:
        many, size = (N if s.drops else min(N, 2 + s.opened // 8)), 1.0
        if rest > 0.5:
            many = max(many, 4)
    st["size"] += (size - st["size"]) * (1 - np.exp(-beats / 1.2))

    # --- what it does ----------------------------------------------------------------------
    if s.drop:
        st["popped"], st["wait"] = 0, 0.0
    if loose:
        while st["popped"] < N and s.since >= 0.5 * st["popped"]:  # one seam after another
            haul(slabs[st["popped"]], rng)
            st["popped"] += 1
        if s.since > 5 and st["wait"] > (0.95, 1.9, 1.9)[scene] and (h.note or ear.beat and st["wait"] > 2.9):
            st["wait"] = 0.0
            if scene == 2:  # all of them, the same way
                axis = (4, 2, 1)[st["turn"] % 3]
                for one in slabs[:many]:
                    haul(one, rng, axis)
            else:
                haul(slabs[st["turn"] * (1 if scene == 1 else 4) % many], rng)
            st["turn"] += 1
    else:
        st["popped"] = N
        st["sew"] += beats
        if st["sew"] > 3:  # the needle comes back for whatever is out of place
            wrong = [i for i, one in enumerate(slabs[:many]) if not one["home"]]
            if wrong:
                put_home(slabs[wrong[0]], wrong[0])
            st["sew"] = 0.0

    growl = h.level * (1.0 if loose else 0.75)
    kick = np.exp(-(f.audio.beat % 1.0) / 0.3) * s.drive
    for i, one in enumerate(slabs):
        if i >= many:
            one["age"] = 0.0  # it is sewn on when its turn comes
            continue
        one["age"] += beats
        one["gone"] += beats
        one["burst"] += beats
        _, _, _, half, tone = BODY[i]
        half = 1.45 * half * st["size"] * (1 + 0.16 * rest * np.sin(2 * np.pi * (st["breath"] + i / 23)))
        half = min(half, 0.46)
        at = one["start"] + (one["end"] - one["start"]) * jerks(one["gone"] / 1.5)
        hot = np.exp(-one["burst"] / 0.45)
        mouth = i % 3 == st["turn"] % 3 or scene == 1
        wound = half * (0.46 * growl if mouth else 0.0) + 0.25 * half * hot
        sewn = min(1.0, one["age"] / 2.0)  # how much of it the needle has done
        power = (0.62 + 0.22 * kick + 0.30 * hot + 0.14 * loose) * alive * (1 - 0.35 * rest)
        a, b, d = one["way"]
        for leg, (p, q) in enumerate(((a, b), (b, d))):
            if q is None or not leg - half - 0.1 < at < leg + 1 + half + 0.1:
                continue
            idx, along = f.cube.route(p, q)
            off = along + leg - at
            rag = st["rag"][idx]
            far = np.abs(off) + rag  # the sides don't line up from one strip to the next
            flesh = far < half
            # thick black thread: two bites into each end, slanted from strip to strip
            bite = (far > half - 0.135) & ((far - half + 0.135) % 0.0675 < 0.034)
            flesh &= ~bite & (np.abs(off) > wound + 0.03 * (wound > 0.012))
            if sewn < 1:
                flesh &= off < -half + 2 * half * sewn
            rgb[idx] = np.maximum(rgb[idx], c[tone] * (flesh * power)[:, None])
            if wound > 0.012:
                gape = np.abs(off) + 0.6 * rag < wound
                rgb[idx] = np.maximum(rgb[idx], c["raw"] * (gape * (0.45 + 0.75 * max(growl, hot)) * alive * s.hero_light)[:, None])
            if sewn < 1:
                point = np.abs(off - (-half + 2 * half * sewn)) < 0.028
                rgb[idx] = np.maximum(rgb[idx], c["needle"] * (point * 1.1 * alive)[:, None])
    rgb *= s.light
