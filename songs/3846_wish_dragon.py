"""Seven amber balls lie as grey stones round the frame and wake one by one, each with its own count of red
stars, while an ink-dark thundercloud sinks from the roof. At the drop a jade dragon far too long for the cube
pours out of the sky, post after post, until its head comes back past its tail; every bass note runs down its
scales. Then the balls shoot off seven ways and turn back to stone. The second wish calls up a gold one too.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Shenlong", "artist": "Saka", "bpm": 139.95, "seconds": 226}
SWATCHES = {"amber": "#ff8a00", "star": "#ff0010", "jade": "#00d060", "gold": "#ffd060", "ink": "#1428a0", "stone": "#4c5058"}
# Where the seven lie, in half sides of the cube: some on edges, some in corners
LIE = np.array([(1, -1, 1), (-0.1, 1, 1), (1, 0.15, -1), (-1, -0.3, 1), (0.1, -1, -1), (1, 1, -0.2), (-1, 0.55, -1)], np.float32)
WAYS = ((1, 2, 1, 0), (0, 2, 0, 1), (2, 1, 0))  # which axis next: down and up the posts, round the squares, a spiral
BIT = (4, 2, 1)


def setup(cube):
    at, rng, big = Place(cube), cube.rng, np.abs(cube.xyz).max()
    roads = {}
    for a in range(3):
        for k in range(8):
            way, u = cube.route(k, k ^ BIT[a])
            q = np.delete(cube.xyz[way], a, axis=1)
            q = q - (q.max(axis=0) + q.min(axis=0)) / 2
            out = np.delete(np.array([1.0 if k & b else -1.0 for b in BIT]), a)
            roads[a, k] = way, u, np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi), (q @ out) > 0.8 * np.abs(q @ out).max()
    balls = []
    for n in range(7):
        gap = np.linalg.norm(cube.xyz - LIE[n] * 0.96 * big, axis=1)
        mine = np.flatnonzero(gap < 0.36)
        stars, free = np.zeros(len(mine), bool), np.ones(len(mine), bool)
        for _ in range(n + 1):  # one star in the first, seven in the last
            left = np.flatnonzero(free)
            if not len(left):
                break
            d = np.linalg.norm(cube.xyz[mine] - cube.xyz[mine[rng.choice(left)]], axis=1)
            stars |= d < 0.035
            free &= d > 0.12
        balls.append((mine, gap[mine], stars))
    lump = 0.10 * np.sin(3.1 * at.x + 1.7 * at.z) + 0.08 * np.sin(5.3 * at.z - 2.2 * at.x + 1.0)
    return {"hero": Hero("bass", 45, 280), "bell": Hero("lead", 300, 900), "score": Score(), "at": at, "roads": roads,
            "balls": balls, "lump": lump, "awake": 0.0, "woken": 0, "ping": np.zeros(7), "turn": 0, "cloud": 0.0,
            "bolt": 0.0, "bolt_at": 0, "bolt_wait": 0.0, "roof": np.array([i for i, r in enumerate(cube.runs) if cube.xyz[r][:, 1].mean() > 0.6 * big]),
            "fly": Walkers(cube, 7), "flying": 0.0, "stone": 0.0, "kick": 0.0, "drops": 0, "waves": [], "rng": rng,
            "worms": [worm(7), worm(1)], "fed": False}


def worm(corner):
    return {"past": [(1, corner)], "go": 0.0, "step": 0, "long": 0.0}


def crawl(w, far, ways, room):
    """The head goes on along the frame and the body remembers where it has been."""
    w["go"] += far
    while w["go"] >= 1:
        w["go"] -= 1
        a, k = w["past"][0]
        k ^= BIT[a]
        w["step"] += 1
        b = ways[w["step"] % len(ways)]
        if b == a:
            b = (a + 1) % 3
        w["past"] = [(b, k)] + w["past"][:room]


def draw(rgb, st, w, skin, mane, waves, kick, power):
    for j, (a, k) in enumerate(w["past"]):
        way, u, angle, back = st["roads"][a, k]
        s = w["go"] - u + j  # edges behind the head
        body = (s >= 0) & (s < w["long"])
        if not body.any():
            continue
        thin = 0.62 - 0.38 * s / max(w["long"], 0.1) + 0.12 * kick
        scale = (s * 6 + angle) % 1.0 < thin
        lit = np.full(len(s), 0.62)
        for wave in waves:
            lit += 0.6 * (np.abs(s - wave) < 0.30)
        col = skin * np.minimum(lit, 1.05)[:, None]
        spine = back & ((s * 6) % 1.0 < 0.30)
        col[spine] = mane * 0.9
        face = s < 0.20
        col[face] = mane * 0.45 + 0.55
        eye = face & (s > 0.10) & (s < 0.14)
        on = body & (scale | spine | face) & ~eye
        rgb[way[on]] = np.maximum(rgb[way[on]], col[on] * power)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, bell = st["hero"], st["bell"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bell.hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["waves"].clear()
        st["awake"], st["woken"], st["cloud"], st["fed"], st["flying"] = 0.0, 0, 0.0, False, 0.0
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    if s.drop:
        st["drops"] += 1
        st["fed"], st["woken"], st["awake"], st["flying"] = True, 7, 7.0, 0.0
        st["worms"], st["ping"][:] = [worm(7), worm(2)], 1.0
        st["worms"][1]["past"] = [(1, 1)]
        st["waves"].clear()
    elif st["fed"] and s.since > 24 and s.storm < 0.2:
        st["fed"], st["woken"], st["awake"] = False, 0, 0.0
    storm = st["fed"]
    part = s.scene % 4 if storm else -1
    two = st["drops"] % 2 == 0

    # --- the thundercloud: ink that sinks lower the nearer the wish is
    deep = 0.26 if storm else 0.12 + 0.06 * st["woken"] + 0.35 * ear.lift
    st["cloud"] += (deep - st["cloud"]) * (1 - np.exp(-beats / 6))
    churn = st["lump"] * (1 + 0.5 * np.sin(0.4 * f.t)) + 0.05 * np.sin(4 * at.x - 0.9 * f.t)
    inside = 1 - at.up < st["cloud"] + churn
    drift = (at.around * 9 + at.up * 2.3 + 0.13 * at.run - 0.05 * f.t) % 1.0
    wisps = inside & (drift < (0.22 if storm else 0.40))
    rgb += c["ink"] * (wisps * (0.24 + 0.18 * ear.rumble) * alive)[:, None]
    if s.since < 0.9:  # the sky splits and the dragon comes out of it
        rgb[at.up > 0.9] = np.array([0.72, 0.82, 1.0]) * (1 - s.since) * alive
    # Lightning stays inside the cloud: one strip, now and then
    st["bolt_wait"] -= beats
    if ear.snap and st["bolt_wait"] < 0 and alive > 0.3:
        st["bolt"], st["bolt_at"], st["bolt_wait"] = 1.0, int(st["rng"].choice(st["roof"])), 3.0
    st["bolt"] *= np.exp(-beats / 0.5)
    if st["bolt"] > 0.05:
        run = f.cube.runs[st["bolt_at"]]
        rgb[run] += np.array([0.75, 0.8, 1.0]) * st["bolt"] * inside[run, None] * alive

    # --- the seven balls. A note wakes the next one, and then the tune goes round those awake
    note = bell.note or h.note
    if not storm:
        rate = 7 / 100 if s.togo > 60 else max(7 / 100, (7.5 - st["awake"]) / max(2.0, s.togo - 8))
        st["awake"] = min(7.0, st["awake"] + beats * rate)
        if note and st["woken"] < min(7, int(st["awake"] + 0.95)):
            st["ping"][st["woken"]] = 1.6
            st["woken"] += 1
    if note and st["woken"]:
        st["turn"] = (st["turn"] + 3) % 7
        st["ping"][st["turn"] % st["woken"]] = 1.0
    st["ping"] *= np.exp(-beats / 0.9)
    st["flying"] = st["flying"] + beats if part == 3 else 0.0
    if part != 3:
        dim = 0.55 if storm else 1.0
        for n, (mine, gap, stars) in enumerate(st["balls"]):
            if n < st["woken"]:
                size = 0.27 + 0.07 * min(1.0, st["ping"][n])
                bright = (0.38 + 0.62 * min(1.0, st["ping"][n])) * dim * s.hero_light
                col = c["amber"] * bright
            else:
                size, bright, col = 0.25, 0.5, c["stone"] * 0.40 * s.light
            on = gap < size
            rgb[mine[on]] = col * alive
            if n < st["woken"]:
                rgb[mine[on & stars]] = c["star"] * min(1.0, 1.5 * bright) * alive
    rgb *= s.light if not storm else 1.0

    # --- the dragon
    if storm:
        rush = 5.0 * np.exp(-s.since / 1.6) + 0.42 + 0.75 * h.level
        full = (8.6, 9.6, 5.0, 3.0)[part] * (0.55 if two else 1.0)
        if h.note or ear.beat and h.since > 2 * s.span:
            st["waves"] = [0.0] + st["waves"][:2]
        st["waves"] = [v + beats * 4.5 for v in st["waves"] if v < 10]
        for n, w in enumerate(st["worms"][: 2 if two else 1]):
            far = beats * rush * (1.6 if part == 2 else 1.0)
            crawl(w, far, WAYS[(part + n + st["drops"]) % 3], 11)
            w["long"] = min(w["long"] + far, full) if w["long"] < full else max(full, w["long"] - 1.2 * beats)
            draw(rgb, st, w, c["gold"] * np.array([1, 0.62, 0.25]) if n else c["jade"], c["gold"], st["waves"], st["kick"], alive * max(s.light, float(s.since < 3)))
    # --- the wish is spent: seven comets, and then seven stones
    if part == 3:
        if st["flying"] <= beats:
            for n in range(7):  # each leaves from the corner nearest to where it lay
                st["fly"].start[n] = sum(b for b, v in zip(BIT, LIE[n]) if v > 0)
                st["fly"].axis[n], st["fly"].along[n] = n % 3, 0.0
        cold = float(np.clip((st["flying"] - 10) / 10, 0, 1))
        st["fly"].move(beats * (0.06 + (0.75 + 0.5 * h.level) * (1 - cold)))
        gap = st["fly"].light(0.30)
        near = gap.max(axis=1)
        hot = c["amber"] + (c["stone"] - c["amber"]) * cold
        rgb[near > 0.25] = hot * (0.75 + 0.25 * st["kick"]) * alive
        if cold < 0.5:
            rgb[near > 0.97] = c["star"] * alive
