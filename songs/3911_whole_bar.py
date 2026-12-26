"""A whole bar of chocolate and no intention of sharing. Fat dark squares are scored round the frame, still in a
purple wrapper with torn silver edges when the drums are away. Kicks shine every other square; the snare snaps the
bar, never where the line is, halves first and then quarters, with caramel pulling across the gap, and a crumb
bolts round the front with something purple after it. Each chord unwraps one silver square. The drop is the big break
over one knee: it goes bang from the bottom of the front, and the loose squares shuffle in mid-air, each hit
jumping a few into the gaps next door and stretching caramel behind them."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gimme The Breaks", "artist": "A-Skillz + Krafty Kuts", "bpm": 114.0, "seconds": 288}
SWATCHES = {"cocoa": "#a03a08", "caramel": "#ffa000", "foil": "#dce8ff", "wrapper": "#6a10d8"}
FINE, SLOTS = 40, 16  # steps in a square, squares round a ring
BINS = FINE * SLOTS
SPOT = (np.arange(BINS) + 0.5) / FINE


def apart(a, b=0.0):
    """How far a is past b round the ring, -8 to 8 squares."""
    return (a - b + 8) % 16 - 8


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    m = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / m, y / m
    # Round the front clockwise from the top left: 0-4 top, 4-8 right, 8-12 bottom, 12-16 left
    side = np.abs(x) >= np.abs(y)
    p = np.where(~side & (y > 0), 2 + 2 * u, np.where(side & (x > 0), 6 - 2 * v, np.where(~side, 10 - 2 * u, 14 + 2 * v)))
    ring = np.where(z > 0.95, 0, np.where(z < -0.95, 1, 2))
    rail = np.where(x < 0, 0, 1) + np.where(y < 0, 2, 0)
    p = np.where(ring == 2, rail * 4 + np.clip((1.0 - z) / 2, 0, 0.9999) * 4, p)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    rng = cube.rng
    start = [np.sort(rng.permutation(SLOTS)[:k]).astype(float) for k in (10, 7, 6)]
    return {"hero": Hero("stab"), "score": Score(), "where": ring * BINS + (p * FINE).astype(int) % BINS,
            "strand": rng.random(len(cube.runs))[run] < 0.40, "at": start, "to": [q.copy() for q in start],
            "heat": [np.zeros(len(q)) for q in start], "pulls": [], "cuts": np.zeros(4), "open": np.zeros(4), "snaps": 0,
            "crumb": 0.0, "gloss": 0.0, "foil": np.zeros(SLOTS), "next": 0, "loose": 0.0, "bang": 9.0}


def shuffle(st, rng, ring, count, step):
    """Jump a few squares into the gap beside them."""
    to = st["to"][ring]
    full = {int(v) for v in to}
    for i in rng.permutation(len(to)):
        if count <= 0:
            break
        here = int(to[i])
        there = (here + step) % SLOTS
        if there in full:
            continue
        full.discard(here)
        full.add(there)
        st["pulls"].append([0.0, ring, here + 0.5, i])
        to[i], st["heat"][ring][i] = there, 1.0
        count -= 1


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pulls"], st["bang"], st["loose"] = [], 9.0, 0.0
        st["open"][:] = 0
    alive, drive = min(1.0, 3 * f.energy), s.drive
    hold = float(np.clip(s.togo / 6, 0, 1))
    if s.drop:
        st["bang"], st["loose"] = 0.0, 1.0
    elif st["loose"] > 0.9 and ear.beat and s.since > 8 and st["bang"] > 15.5:
        st["bang"] = 0.0  # over the other knee
    st["bang"] += beats
    loose_to = 1.0 if s.drops and s.storm > 0.7 else 0.0
    st["loose"] += (loose_to - st["loose"]) * (1 - np.exp(-beats / 1.0)) if s.since > 4 else 0.0
    loose, whole = st["loose"], 1 - st["loose"]
    st["gloss"] += beats * 1.0
    st["crumb"] += beats * (1.0 + 1.0 * drive)

    cocoa, caramel, foil, wrapper = (np.zeros((3, BINS)) for _ in range(4))
    # --- the bar in one piece, and the snaps ---------------------------------------
    st["open"] *= np.exp(-beats / 1.3)
    if ear.snap:
        st["snaps"] += 1
        base = rng.integers(0, 8) + 0.25 + 0.5 * rng.random()
        st["cuts"][:] = (base + np.array([0, 8, 4, 12]) + 0.3 * rng.integers(-1, 2, 4)) % 16
        st["open"][:2 if st["snaps"] % 4 < 2 else 4] = 1.0
    if whole > 0.02:
        spot, gap, lips = SPOT.copy(), np.zeros(BINS), np.zeros(BINS)
        for cut, g in zip(st["cuts"], st["open"]):
            if g > 0.05:
                d = apart(SPOT, cut)
                half = 0.75 * g
                gap = np.maximum(gap, np.abs(d) < half)
                lips = np.maximum(lips, np.clip(1 - np.abs(np.abs(d) - half - 0.12) / 0.14, 0, 1) * g)
                spot -= np.sign(d) * half * np.exp(-np.abs(d) / 1.5)
        part = spot % 1.0
        square = (np.abs(part - 0.5) < 0.40).astype(float)
        bevel = square * np.clip((np.abs(part - 0.5) - 0.24) * 9, 0, 1)
        odd = (np.floor(spot) % 2).astype(int)
        shine = np.clip(1 - np.abs(apart(SPOT, st["gloss"] % 16)) / 1.3, 0, 1) + np.clip(1 - np.abs(apart(SPOT, st["gloss"] % 16 + 8)) / 1.3, 0, 1)
        hit = np.where(odd == ear.beats % 2, ear.thump, 0.0)
        bar = square * (0.12 + 0.80 * hit * (0.4 + 0.6 * drive) + 0.40 * shine) + bevel * (0.03 + 0.35 * shine)
        for ring, much in enumerate((1.0, 0.18, 0.40)):
            cocoa[ring] += bar * (1 - gap) * whole * much * (0.35 + 0.65 * drive)
            caramel[ring] += (gap * 0.9 + lips * 0.5) * whole * much
        # The wrapper goes back on when the drums stop: purple, with torn foil edges
        on = (1 - drive) * whole
        tear = np.sin(SPOT * np.pi / 2 + 0.4 * st["gloss"]) + 0.35 * np.sin(SPOT * 5 * np.pi / 4)
        wrapper += np.array([[1.0], [0.3], [0.7]]) * (tear > 0.3) * on * (0.35 + 0.35 * h.level + 0.6 * hit)
        foil += np.clip(1 - np.abs(tear - 0.3) / 0.16, 0, 1) * on * (0.5 + 0.5 * ear.air)

    # --- the crumb, and what's after it --------------------------------------------
    run = drive * whole * hold
    foil[0] += np.clip(1.5 - np.abs(apart(SPOT, st["crumb"] % 16)) / 0.16, 0, 1) * run
    wrapper[0] += np.clip(1.5 - np.abs(apart(SPOT, (st["crumb"] - 1.6 - 0.7 * ear.thump) % 16)) / 0.35, 0, 1) * run * 1.3

    # --- broken for good: loose squares shuffle ------------------------------------------
    if loose > 0.02:
        step = 1 if int(s.scene) % 2 == 0 else -1
        if ear.kick or ear.beat:
            shuffle(st, rng, 0, 4, step), shuffle(st, rng, 1, 2, -step), shuffle(st, rng, 2, 2, step)
        elif ear.snap:
            shuffle(st, rng, 0, 4, -step), shuffle(st, rng, 1, 2, step), shuffle(st, rng, 2, 2, -step)
        for ring in range(3):
            at, to, heat = st["at"][ring], st["to"][ring], st["heat"][ring]
            at += apart(to, at) * (1 - np.exp(-beats / 0.13))
            at %= 16
            heat *= np.exp(-beats / 0.5)
            d = np.abs(apart(SPOT[:, None], at[None] + 0.5))
            on = d < 0.40
            face = on * (0.36 + 1.10 * heat + 0.35 * ear.thump) + on * np.clip((d - 0.24) * 9, 0, 1) * 0.25
            cocoa[ring] += face.max(axis=1) * loose * (1.15 if ring == 0 else 0.36)
            if s.drops % 2 == 0:  # the second bar has a soft centre
                caramel[ring] += ((d < 0.15) * (0.25 + heat)).max(axis=1) * loose * 0.8
    keep = []
    for pull in st["pulls"][-24:]:
        pull[0] += beats
        age, ring, here, i = pull
        if age < 1.4:
            keep.append(pull)
            now = float(st["at"][ring][i]) + 0.5
            mid, half = here + apart(now, here) / 2, abs(apart(now, here)) / 2
            caramel[ring] += (np.abs(apart(SPOT, mid)) < half + 0.1) * (1 - age / 1.4) * loose * 1.1
    st["pulls"] = keep

    # --- the big break: bang, both ways round from the knee --------------------------------
    if st["bang"] < 2:
        d = np.abs(apart(SPOT, 10.0))
        front = 9.0 * st["bang"]
        caramel += np.clip(1.5 - np.abs(d - front) / 0.9, 0, 1) * 1.3
        foil += np.clip(1.5 - np.abs(d - front - 0.6) / 0.3, 0, 1)
        cocoa += (d < front) * np.clip(1 - st["bang"] / 2, 0, 1) * 0.5

    # --- a chord unwraps one square in silver -----------------------------------------------
    st["foil"] *= np.exp(-beats / 0.55)
    if h.note:
        st["next"] = (st["next"] + 5) % SLOTS
        st["foil"][st["next"]] = 1.0
    silver = np.repeat(st["foil"], FINE) * (np.abs(SPOT % 1 - 0.5) < 0.40)
    where, dim = st["where"], alive * (0.35 + 0.65 * hold)
    glints = (0.75 + 0.25 * np.sin(SPOT * 37 + 5 * st["gloss"]))
    foil = foil * glints
    look = (cocoa[..., None] * c["cocoa"] + foil[..., None] * c["foil"] + wrapper[..., None] * c["wrapper"]) * dim * s.light
    look[0] *= (1 - 0.8 * np.clip(silver, 0, 1))[:, None]
    look[0] += c["foil"] * (silver * glints * 0.95 * dim * s.hero_light)[:, None]
    rgb += look.reshape(-1, 3)[where].astype(np.float32)
    # Caramel only sticks to some of the strips, so it hangs in strings
    rgb += (c["caramel"] * (caramel * dim * s.light)[..., None]).reshape(-1, 3)[where] * st["strand"][:, None]
