"""How asteroids are found: two photographs of the same night, flicked back and forth. Hard white stars sit still on the
front, tick, tock, one plate a beat, and only a single tan speck jumps. Thin red brackets snap round it on each snare.
Every eight bars the plates change, and the speck has jumped further and grown fatter. On the drop the flicking stops, the brackets
burst apart along the frame and a black boulder with a burning copper rim comes tumbling out of the picture, wiping out the
stars it covers. Kicks throw it over, the bass heats its rim. It hangs and turns, swings from side to side, splits in two, then falls at you again and again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
SONG = {"title": "03. Noisia;Tsuruda - Asteroids (Tsuruda Remix)", "artist": "", "bpm": 140.01, "seconds": 260}
SWATCHES = {"star": "#e6eeff", "plate": "#5f8cff", "speck": "#ffb070", "bracket": "#ff0a18", "copper": "#ff4a0a"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.7
    p = np.stack([x, y, z], 1)
    fields = []
    for _ in range(4):                                      # four fields of stars, most of them on the front
        there = np.concatenate([p[rng.choice(np.flatnonzero(front), 22, replace=False)],
                                p[rng.choice(np.flatnonzero(~front), 16, replace=False)]])
        gap = np.sqrt(((p[:, None] - there[None]) ** 2).sum(2))
        which = gap.argmin(1)
        size, a, b = 0.07 + 0.09 * rng.random(38) ** 2, 0.35 + 0.65 * rng.random(38), 0.35 + 0.65 * rng.random(38)
        fields.append([v.astype(np.float32) for v in (gap.min(1), size[which], a[which], b[which])])
    # how far round the front window each light is, 0 to 8, a side is 2
    flat = np.abs(y) >= np.abs(x)
    lap = np.where(flat, np.where(y < 0, x + 1, 5 - x), np.where(x > 0, y + 3, 7 - y)).astype(np.float32)
    # the rock: a dozen flat faces, none the same
    n = rng.standard_normal((11, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return {"hero": Hero("bass"), "score": Score(), "front": front.astype(np.float32), "depth": (0.25 + 0.75 * (z + 1) / 2).astype(np.float32),
            "fields": fields, "lap": lap, "xyz": np.asarray(cube.xyz, np.float32), "faces": n.astype(np.float32).T,
            "cut": (0.78 + 0.24 * rng.random(11)).astype(np.float32), "tone": rng.random(11).astype(np.float32),
            "grain": at.grain, "plate": 0, "ticks": 0, "speck": 1.0, "snap": 9.0, "surge": 0.0, "roll": 0.0, "bass": 0.0,
            "trip": 0.0, "burst": 9.0, "from": 1.0}


def rock(st, where, r, turn):
    """Metres to the skin of the rock, which face each light is nearest, and how near an edge between two faces."""
    q = turned(st["xyz"], 0.7 * turn, turn, 0.3 * turn, where)
    far = (q @ st["faces"] - st["cut"] * np.float32(r)).T
    first, second, tone = np.full(len(q), -9, np.float32), np.full(len(q), -9, np.float32), np.zeros(len(q), np.float32)
    for one, shade in zip(far, st["tone"]):
        over = one > first
        second = np.where(over, first, np.maximum(second, one))
        tone[over] = shade
        first = np.maximum(first, one)
    return first, tone, first - second


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, front, lap = s.ear, st["front"], st["lap"]
    beats = 0.0 if f.freeze else float(f.dt / s.span)
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * float(f.energy))
    if f.discontinuity:
        st.update(snap=9.0, burst=9.0, surge=0.0)
    full = float(max(s.storm, 0.85 * s.drive))
    st["bass"] += (h.level - st["bass"]) * float(1 - np.exp(-beats / 0.12))
    bass = float(st["bass"])
    st["surge"] = 1.0 if ear.kick else st["surge"] * float(np.exp(-beats / 0.45))
    surge = st["surge"]
    rocky = float(np.clip((s.storm - 0.3) * 3, 0, 1)) if s.drops else 0.0

    # --- tick, tock: a plate a beat, and new plates every eight bars
    if ear.beat:
        st["ticks"] += 1
        if rocky < 0.5:
            st["plate"] ^= 1
        if st["ticks"] % 32 == 0:
            st["speck"] = (st["speck"] + 2.7) % 8
    chapter = st["ticks"] // 32
    gap, size, one, two = st["fields"][chapter % 4]
    big = 1 + 0.9 * full * (1 - rocky) * (0.6 + 0.6 * bass + 0.5 * surge)
    lit = np.clip((size * big - gap) * 28, 0, 1)
    shown = two if st["plate"] else one
    stars = lit * shown * st["depth"] * (alive * (0.62 + 0.33 * surge * full) * (1 - 0.15 * rocky))
    tint = 0.75 if st["plate"] else 0.1                     # the second photograph is bluer

    # --- the speck that jumps, and the brackets that catch it
    grown = min(1.0, chapter / 4)
    jump = 0.35 + 0.9 * grown
    here = st["speck"] + (jump if st["plate"] else 0.0)
    off = np.abs((lap - here + 4) % 8 - 4)
    fat = 0.13 + 0.16 * grown + 0.05 * surge
    calm = 1 - rocky
    speck = np.clip((fat - off) * 20, 0, 1) * front * (calm * alive)
    if ear.snap and st["snap"] > 0.7 or ear.beat and s.drive < 0.5 and st["ticks"] % 4 == 0:
        st["snap"], st["from"] = 0.0, here
    st["snap"] += beats
    age = st["snap"]
    hold = float(np.exp(-max(0.0, age - 0.6) / 0.5))
    wide = fat + 0.16 + 0.9 * float(np.exp(-age / 0.10))    # they fly in and lock
    caught = np.abs((lap - st["from"] + 4) % 8 - 4)
    red = np.clip(1.6 - np.abs(caught - wide) / (0.05 + 0.03 * full), 0, 1) * front * (hold * calm * alive)
    if full > 0.4:                                          # with the beat on, the opposite side is searched as well
        other = np.abs((lap - st["from"]) % 8 - 4)
        red += np.clip(1.6 - np.abs(other - wide - 0.25) / 0.09, 0, 1) * front * (hold * calm * full)
    clear = np.clip(1 - 1.0 * (off < fat + 0.10) * front * calm, 0, 1)   # nothing else near the speck
    stars *= clear

    # --- the drop: brackets burst, and out comes the rock
    if s.drop:
        st["burst"], st["trip"] = 0.0, 0.0
    st["burst"] += beats
    copper = np.zeros_like(gap)
    white = np.zeros_like(gap)
    if rocky > 0.02:
        st["roll"] += way * beats * (0.22 + 0.75 * surge)
        st["trip"] += beats
        trip, scene = st["trip"], (s.scene + 2 * (s.drops > 1)) % 4
        swell = 1 + 0.08 * bass + 0.07 * surge
        near = 1 - (1 - min(1.0, s.since / 0.9)) ** 2       # it falls out of the picture first
        if scene == 0:
            rocks = [((0.95 * near * np.sin(trip * TAU / 16), 0.95 * near * np.cos(trip * TAU / 16), -1.3 + 2.4 * near), 0.5 + 0.95 * near)]
        elif scene == 1:
            rocks = [((1.25 * np.sin(trip * TAU / 8), 0.5 * np.cos(trip * TAU / 4), 1.1), 1.35)]
        elif scene == 2:
            a = trip * TAU / 16 + 0.8
            rocks = [((1.35 * np.cos(a) * k, 1.35 * np.sin(a) * k, 1.0), 1.05) for k in (1, -1)]
        else:
            u = (trip % 4) / 4                              # again and again, from a new side each bar
            side = (trip // 4) * 2.4
            rocks = [((1.1 * np.cos(side) * (1 - u), 1.1 * np.sin(side) * (1 - u), -1.4 + 2.7 * u), 0.4 + 1.2 * u)]
        for k, (where, r) in enumerate(rocks):
            r = r * (1 if s.since < 1.5 else swell)
            d, tone, ridge = rock(st, where, r, st["roll"] * (1 - 2 * k) + 1.9 * k)
            body = np.clip(-d * 14, 0, 1)
            hide = 1 - body * rocky
            stars *= hide
            copper *= hide
            white *= hide
            rim = np.clip(1.5 - np.abs(d) / (0.10 + 0.08 * bass), 0, 1)
            flame = np.exp(-np.maximum(d, 0) / (0.15 + 0.22 * surge + 0.10 * bass)) * (d > 0)
            crack = np.clip(1.4 - ridge / 0.035, 0, 1) * body
            pits = body * (tone > 0.6) * (st["grain"] < 0.12) * (0.25 + 0.5 * surge)
            pits += body * (tone > 0.72) * (0.22 + 0.5 * surge)       # a face or two turns to the fire
            copper += (rim * (0.75 + 0.45 * bass) + 0.95 * flame + 0.55 * crack + pits) * rocky
            white += np.clip(rim * 1.6 - 1, 0, 1) * ((0.08 + 0.35 * surge) * rocky)
        # snares knock red-hot chips off, away round the frame both ways
        if age < 1.6:
            for start in (0.0, 4.0):
                run = np.abs((lap - st["from"] - start + 4) % 8 - 4)
                red += np.clip(1.5 - np.abs(run - 2.2 * age ** 0.7) / 0.13, 0, 1) * front * (rocky * float(np.exp(-age / 0.7)))
    if s.since < 3:                                         # the first blow throws light over everything outside the rock
        copper *= 1 + 0.6 * float(np.exp(-s.since / 0.8))
    if st["burst"] < 3:
        run = np.abs((lap - here + 4) % 8 - 4)
        b = st["burst"]
        red += np.clip(1.5 - np.abs(run - 1.6 * b) / 0.36, 0, 1) * front * (1.2 * float(np.exp(-b / 1.2)))

    colours = np.stack([c["star"], c["plate"], c["speck"], c["bracket"], c["copper"]]).astype(np.float32)
    rgb += np.stack([stars * (1 - tint) + white, stars * tint * 1.3, speck, np.minimum(red, 1.2), np.minimum(copper, 1.2)], 1) @ colours
    dark = s.light if s.since < 2 or rocky > 0.5 else 0.0
    keep = np.clip((fat + 0.3 - off) * 10, 0, 1) * front    # last to go before a drop: the speck in its brackets
    rgb *= (s.light + (max(s.hero_light, dark) - s.light) * keep)[:, None]
