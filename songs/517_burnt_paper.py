"""A hole burnt in paper. A cream sheet hangs on part of the frame; one orange-rimmed dot appears in it and creeps
wider, ragged and glowing, with charcoal and a few crawling embers behind. Every shout of the preacher starts another
hole and every kick makes them all jump a little wider, until nothing is left and a new sheet unrolls somewhere else.
At the drop all the holes join in one burst of fire and the last scrap curls away upwards round the cube.
In the breakdown there's just the front beam and one post of paper left, burning along like a fuse. After the second drop the
fire has got hotter: the rims burn gas-blue and white, and two scraps fly.
The front always has paper on it. All the while the beat runs, each kick throws ragged flames up the posts, each snare
strikes a match along the top or the bottom of the front, and the bass is what makes the charcoal glow."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "When A Fire Starts To Burn", "artist": "Disclosure", "bpm": 124.0, "seconds": 283}
SWATCHES = {"paper": "#ffdca0", "scorch": "#8a3200", "ember": "#ff3a00", "flame": "#ff8a10", "hot": "#fff0b8",
            "gas": "#1430ff", "bluehot": "#9ad4ff"}
KNOBS = {"paper": Knob(1.0, 0, 1.6)}
PADS = {"match": Pad("fire", "flame")}
HOLES = 9
FAR = 9.0


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    g = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    # Torn, not round: a fixed crinkle in the paper that the fire follows
    rough = np.zeros(cube.n, np.float32)
    for size, much in ((3.1, 0.10), (7.3, 0.07), (17.0, 0.045)):
        way = cube.rng.normal(size=(3, 3))
        way = way / np.linalg.norm(way, axis=1)[:, None] * size
        rough += much * np.sin(p @ way.T + cube.rng.random(3) * TAU).sum(axis=1).astype(np.float32) / 1.5
    slant = (x + y * 1.1 + z * 0.4) / np.sqrt(1 + 1.21 + 0.16)
    # Each sheet: which lights it covers, and the way it unrolls (0 to 1)
    face = z > 1.08  # the crowd's side
    sheets = [(face, (1.3 - y) / 2.6), ((y > 1.08) | face & (y > 0), (2.6 - y - z * 0.6) / 3.0),
              ((np.abs(slant) < 0.36) | face & (x > 0), (z + y + 2.6) / 5.2), (face | (z < -1.08), (x + 1.3) / 2.6), (g.post & (g.quarter == 0) | face & (y < -1.08), (1.3 - y) / 2.6)]
    sheets = [(m, w.astype(np.float32), np.flatnonzero(m)) for m, w in sheets]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "p": p, "up": g.up.astype(np.float32), "rough": rough,
            "post": g.post, "grain": g.grain, "lane": g.lane.astype(np.float32), "sheets": sheets, "rng": cube.rng,
            "front": np.flatnonzero(face & (np.abs(y) > 1.08)), "bass": 0.0, "strike": 9.0, "swipe": 0,
            "gap": np.full((HOLES, cube.n), FAR, np.float32), "r": np.zeros(HOLES, np.float32), "count": 0, "sheet": 0,
            "age": 0.0, "key": None, "clock": 0.0, "shout": 0.0, "quiet": 0.0, "burst": 9.0, "from": np.full(cube.n, FAR, np.float32)}


def new_sheet(st, which):
    st["gap"][:] = FAR
    st["r"][:] = 0
    st.update(sheet=which, count=0, age=0.0, quiet=0.0)


def ignite(st, where=None):
    """A new hole, as far as it can be from the ones already burning."""
    if st["count"] >= HOLES:
        return
    lights = st["sheets"][st["sheet"]][2]
    if where is None:
        some = lights[st["rng"].integers(0, len(lights), 12)]
        left = (st["gap"][:, some] - st["r"][:, None]).min(axis=0)
        if left.max() < 0.25:
            return  # nothing left to burn
        where = some[left.argmax()]
    i = st["count"]
    st["gap"][i] = np.linalg.norm(st["p"] - st["p"][where], axis=1)
    st["r"][i] = 0.06
    st["count"] += 1
    st["quiet"] = 0.0


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, up, p = st["hero"], st["up"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    raging, calm = s.storm > 0.5, s.calm > 4
    alive = min(1.0, 3 * f.energy)
    late = s.drops > 1
    if f.discontinuity:
        st.update(key=None, burst=9.0, shout=0.0)
    st["clock"] += beats
    st["age"] += beats
    st["quiet"] += beats
    st["burst"] += beats

    # --- which sheet hangs, and where it burns ---------------------------------------------------
    key = ("fuse",) if calm else ("rage", s.drops, s.scene) if raging else ("act", s.opened // 32)
    if s.drop:  # everything that was burning joins up
        d = (st["gap"] - st["r"][:, None]).min(axis=0)
        if d.min() > 3:
            d = np.linalg.norm(p - p[st["sheets"][0][2][0]], axis=1)
        st["from"], st["burst"] = np.maximum(d, 0) + st["rough"], 0.0
    if key != st["key"]:
        st["key"] = key
        new_sheet(st, 4 if calm else (key[-1] + (1 if raging else 0) + 2 * late) % 4)
    if h.note or f.pad["match"].pressed:
        st["shout"] = 1.0
    st["shout"] *= np.exp(-beats / 0.5)
    ready = st["age"] > (3 if raging else 0.5)
    if calm:
        if st["count"] == 0:
            low = st["sheets"][4][2]
            ignite(st, low[(p[low, 0] + p[low, 1]).argmin()])  # the left end: it runs along, then up
    elif ready and (st["count"] == 0 or f.pad["match"].pressed or h.note and st["quiet"] > (1.4 if raging else 3)):
        ignite(st)
    n = st["count"]
    if n:
        end = 0.10 * np.clip((st["age"] - 24) / 4, 0, 1)  # the last bars take what's left
        creep = 0.034 if calm else (0.026 + end) if raging else 0.020 + 0.3 * end
        st["r"][:n] += beats * creep + (0 if calm else (0.055 if raging else 0.03) * ear.kick)
        st["r"][:n] += beats * 0.03 * h.level

    # --- paper, scorch, rim, embers -----------------------------------------------------------------
    rim_a, rim_b = (c["gas"], c["bluehot"]) if late else (c["ember"], c["flame"])
    on, way, _ = st["sheets"][st["sheet"]]
    d = (st["gap"][:n] - st["r"][:n, None]).min(axis=0) + st["rough"] * min(1.0, st["r"][:n].max() * 2.5) if n else np.full(len(up), FAR, np.float32)
    d = np.minimum(d, FAR)
    roll = 0.35 + st["age"] / 1.5 if raging else st["age"] / 3 * 1.15 if calm else 0.25 + st["age"] / 3
    down = on & (way < roll)
    white = np.clip((d - 0.07) * 30, 0, 1) * down
    brown = np.clip(1 - (d - 0.07) / 0.22, 0, 1)
    k = f.knob["paper"] * alive
    sheet = c["paper"] * (1 - brown[:, None]) + c["scorch"] * brown[:, None]
    there = np.flatnonzero(white)
    rgb[there] += sheet[there] * (white[there] * (0.36 + 0.12 * ear.thump * s.drive) * k)[:, None]
    curl = np.clip(1 - np.abs(way - roll) * 14, 0, 1) * on     # the roll as it opens
    add(rgb, c["paper"], curl * (0.9 * k))
    # Behind the fire it's black but for specks that crawl
    go = s.drive * alive * (0.75 + 0.25 * s.storm)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    glow = st["bass"] * go
    speck = np.sin(st["grain"] * 300 + st["clock"] * (0.4 + st["grain"])) > 0.955 - 0.75 * glow
    add(rgb, c["ember"], speck * down * (d < -0.05) * np.exp(np.clip(d, -3, 0) * (1.4 * (1 - 0.8 * glow))) * (0.8 * k))

    # --- the burst, flames and scraps after a drop ------------------------------------------------------
    t = st["burst"]
    if t < 5:
        front = st["from"] - 0.15 - t * 1.25
        ring = np.clip(1 - np.abs(front) / 0.24, 0, 1)
        trail = np.clip(-front * 8, 0, 1) * np.exp(np.minimum(front, 0) * 1.7)
        flick = 0.5 + 0.5 * (np.sin(st["rough"] * 60 - st["clock"] * 7) > 0)
        add(rgb, rim_b * 1.1 + c["hot"] * 0.3, ring * np.clip(5 - t, 0, 1))
        add(rgb, rim_a, trail * flick * np.clip(5 - t, 0, 1))
    if go > 0.05:
        # Flames up the posts, each strip its own height, highest on the kick
        tall = (0.18 + 0.12 * st["bass"] + 0.42 * ear.thump + 0.30 * np.exp(-s.since / 3)) * (0.35 + 1.0 * st["lane"])
        body = tall * (1 + 0.25 * np.sin(st["clock"] * 5 + st["lane"] * 40)) - up
        tongue = np.clip(body * 22, 0, 1) * st["post"]
        add(rgb, rim_a, tongue * np.clip(1 - body * 2.5, 0.35, 1) * 0.8 * go)
        add(rgb, rim_b, tongue * np.clip(body * 5, 0, 1) * 0.7 * go)
        # A match struck along the front on the snare: a hard white head and a long orange scratch behind it
        st["strike"] += beats
        if ear.snap:
            st["strike"], st["swipe"] = 0.0, st["swipe"] + 1
        if st["strike"] < 1.5:
            line = st["front"]
            way = p[line, 0] * (1 if st["swipe"] % 2 else -1) / 2.6 + 0.5
            behind = 1.9 * st["strike"] - way
            here = (p[line, 1] > 0) == (st["swipe"] // 2 % 2 == 0)
            fade = np.clip(1.5 - st["strike"], 0, 1) * go * here
            add(rgb, rim_b, np.clip(behind * 20, 0, 1) * np.clip(1 - behind / 0.8, 0, 1) * fade, line)
            add(rgb, c["hot"], (np.abs(behind - 0.05) < 0.07) * fade, line)
    rgb *= s.light
    for i in range(2 if late else 1):
        turn = s.since if raging else 99
        if turn < 16:
            a = TAU * (turn / 9 + i / 2 + 0.125)
            at = np.array([1.5 * np.cos(a), -1.1 + 2.7 * (turn / 16), 1.5 * np.sin(a)], np.float32)
            gap = np.linalg.norm((p - at) * np.array([1, 1.5, 1], np.float32), axis=1) + st["rough"] * 0.6 - 0.62 * (1 - turn / 24)
            add(rgb, c["paper"], np.clip(-gap * 14, 0, 1) * 0.85)
            add(rgb, rim_b, np.clip(1 - np.abs(gap - 0.04) * 16, 0, 1) * 1.1)

    # --- the glowing rim is the hero, last ---------------------------------------------------------------
    if n:
        heat = (0.55 + 0.30 * h.level + 0.45 * st["shout"]) * max(alive, 0.3) * s.hero_light
        wide = 0.075 + 0.06 * st["shout"]
        rim = np.clip((wide - np.abs(d - 0.02)) * 40, 0, 1) * down
        core = np.clip((0.022 + 0.02 * st["shout"] - np.abs(d - 0.03)) * 60, 0, 1) * down
        add(rgb, rim_a * 0.55 + rim_b * 0.6, rim * heat)
        add(rgb, c["hot"], core * (heat * 0.8))
    f.light("match", c["flame"], 0.3 + 0.7 * st["shout"])
