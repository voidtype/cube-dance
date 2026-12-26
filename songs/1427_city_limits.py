"""A town-building game played on the floor of the cube. Every note builds one plot: a rust, mustard or grey
block springs up square by square, storey by storey, and old ones are pulled down to make room. One thin
white line runs round the outside: the city limit, and nothing is allowed over it.
At the drop the line snaps on one side and its ends whip up the posts. A street unrolls through the gap, one
yellow lamp a beat, climbing the posts sideways and over the roof, and the buildings pop up along it at its
moving end. Every eight bars that street is torn up and the next side gives way. Later drops break the line
on two sides at once, with cars on the streets and a crane swinging round overhead.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "City Limits", "artist": "Apex", "bpm": 172.0, "seconds": 376}
SWATCHES = {"rust": "#e23a08", "mustard": "#e0a000", "grey": "#8f9db0", "line": "#ffffff", "lamp": "#ffd21a",
            "tail": "#ff0a18", "road": "#2c3650"}
PLOTS = 6  # to an edge, plus one for each corner
E = 1.15
STREET = 3.3  # metres of it there at once: the tail is torn up as the front moves on


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    plot = np.zeros(cube.n, int)
    off = np.zeros(cube.n, np.float32)  # where in its plot, -0.5 to 0.5
    floor = np.zeros(cube.n, int)  # which storey, 0 to 3
    for e, lights in enumerate(cube.paths):
        axis = int(np.ptp(xyz[lights], axis=0).argmax())
        u = (xyz[lights, axis] + 0.96) / 1.92 * PLOTS
        k = np.clip(u.astype(int), 0, PLOTS - 1)
        plot[lights], off[lights] = e * PLOTS + k, u - k - 0.5
        others = [j for j in range(3) if j != axis]
        height = xyz[lights, 1] if axis != 1 else np.abs(xyz[lights][:, others]).sum(axis=1)
        key = np.round(height * 3 + 0.3 * np.abs(xyz[lights, others[0]]), 1)
        floor[lights] = np.clip(np.searchsorted(np.unique(key), key), 0, 3)
    for j, lights in enumerate(cube.corner):
        plot[lights] = 12 * PLOTS + j
        floor[lights] = (np.abs(xyz[lights]).max(axis=1) < 1.34) * 1
    count = 12 * PLOTS + 8
    middle = np.stack([xyz[plot == q].mean(axis=0) for q in range(count)])

    def road(p, side):
        """Metres along a street that starts on one side's floor and goes up, over and down."""
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][side]
        x, y = c * p[:, 0] + s * p[:, 2], p[:, 1]
        r = np.where(x > 0.96, y + E, np.where(y > 0.96, 2 * E + E - x, np.where(x < -0.96, 4 * E + E - y, 99)))
        return np.where((y < -0.96) & (x <= 0.96), 99, np.maximum(r, 0)).astype(np.float32), x

    streets = [road(xyz, k) for k in range(4)]
    low = middle[:, 1] < -0.96
    rim = (xyz[:, 1] < -1.25) & (np.maximum(np.abs(xyz[:, 0]), np.abs(xyz[:, 2])) > 1.30)
    outer = (np.abs(xyz[:, 0]) > 1.26) & (np.abs(xyz[:, 2]) > 1.26)
    order = cube.rng.permutation(np.flatnonzero(low))
    order = np.concatenate((order, np.flatnonzero((middle[:, 1] > -0.95) & (middle[:, 1] < -0.6))))
    return {"hero": Hero("lead", 300, 1050), "score": Score(), "at": Place(cube), "xyz": xyz, "plot": plot,
            "off": np.abs(off), "floor": floor, "road": [r for r, _ in streets], "side": [x for _, x in streets],
            "far": [road(middle, k)[0] for k in range(4)], "rim": rim, "outer": outer, "order": order, "low": low,
            "angle": np.arctan2(xyz[:, 2], xyz[:, 0]), "tint": cube.rng.integers(0, 3, count),
            "want": np.zeros(count), "size": np.zeros(count), "speed": np.zeros(count), "tall": np.ones(count),
            "heat": np.zeros(count), "age": np.full(count, 999.0), "next": 0, "fast": 0.0, "slow": 0.0, "peak": 1e-3,
            "out": False, "times": 0, "since": 99.0, "front": 0.0, "turn": 0, "crane": 0.0, "quiet": 0.0, "clock": 0.0}


def build(st, q):
    if st["want"][q] > 0:
        st["tall"][q] = st["tall"][q] % 4 + 1
    else:
        st["tall"][q] = 2 + (q * 7) % 3
    st["want"][q], st["heat"][q], st["age"][q] = 1.0, 1.0, 0.0
    st["speed"][q] += 5.0


def render(f, rgb):
    st, c = f.state, f.colour
    h, plot = st["hero"], st["plot"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["want"][:] = 0
        st.update(out=False, times=0, since=99.0, front=0.0, fast=0.0, slow=0.0, peak=1e-3, quiet=0.0)
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["age"] += beats
    st["since"] += beats

    # --- the town only breaks out when the full weight lands, whatever the deck calls that part
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) > 32 else f.energy * 0.3
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.18))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 5.0))
    st["peak"] = max(st["slow"], st["peak"] * np.exp(-dt / 200))
    leap = st["fast"] > 1.7 * st["slow"] and st["clock"] > 24 and (ear.thump > 0.5 or ear.beat)
    st["quiet"] = st["quiet"] + beats if st["fast"] < 0.5 * st["peak"] else 0.0
    broke = s.drop or leap and not st["out"] and st["since"] > 24
    if not st["out"] and st["fast"] > 0.75 * st["peak"] and s.storm > 0.9 and st["clock"] > 24:
        broke = True
    if st["quiet"] > 6 and st["out"]:
        st["out"], st["front"] = False, 0.0
        st["want"][~st["low"]] = 0
    fresh = broke
    if st["out"] and ear.beat and st["since"] > 31.5:
        fresh = True
    if fresh:
        st["times"] += broke
        st["turn"] = 0 if broke else st["turn"] + 1
        st["out"], st["since"], st["front"] = True, 0.0, 1.7 if broke else 0.6
        st["want"][:] = 0
        st["speed"][:] -= 3
    out = st["out"]
    sides = [(st["turn"] * 3) % 4]
    if out and st["times"] > 1:
        sides.append((sides[0] + 2) % 4)
    if out and ear.beat:
        st["front"] = min(8.0, st["front"] + 0.40)
        st["want"][np.min([st["far"][k] for k in sides], axis=0) < st["front"] - STREET] = 0

    # --- one note, one building
    if h.note or out and ear.snap:
        if out:
            far = np.min([st["far"][k] for k in sides], axis=0)
            room = np.flatnonzero((far < st["front"]) & (far > st["front"] - STREET + 0.4) & (st["want"] == 0))
            if len(room):
                room = room[np.argsort(-far[room], kind="stable")][:2]
                for q in room:
                    build(st, q)
            else:
                build(st, int(st["age"].argmax()))
        else:
            build(st, st["order"][st["next"] % len(st["order"])])
            st["next"] += 1
        standing = np.flatnonzero(st["want"] > 0)
        most = 22 if out else 15
        if len(standing) > most:
            st["want"][standing[np.argsort(-st["age"][standing])[:len(standing) - most]]] = 0
    step = min(dt, 0.04)
    st["speed"] += (170 * (st["want"] - st["size"]) - 15 * st["speed"]) * step
    st["size"] = np.clip(st["size"] + st["speed"] * step, 0, 1.25)
    st["heat"] *= np.exp(-beats / 1.2)

    size, heat = st["size"][plot], st["heat"][plot]
    up = np.minimum(st["tall"], 1 + st["age"] * 2)[plot] * (size > 0.05)
    block = (st["off"] < 0.36 * size) & (st["floor"] < up)
    for j, name in enumerate(("rust", "mustard", "grey")):
        on = np.flatnonzero(block & (st["tint"][plot] == j))
        rgb[on] += c[name] * ((0.50 + 0.12 * ear.thump) * alive)

    # --- the streets
    if out:
        front = st["front"]
        for k in sides:
            r = st["road"][k]
            open_ = (r < front) & (r > front - STREET)
            rgb += c["road"] * (open_ & (st["floor"] == 3) & ~block & (st["off"] < 0.2))[:, None] * 0.7
            newest = np.clip(1 - (front - r) / 0.5, 0, 1)
            lamp = open_ & (st["off"] > 0.385)
            on = np.flatnonzero(lamp)
            rgb[on] = c["lamp"] * (0.62 + 0.25 * ear.thump + 0.4 * newest[on])[:, None]
            if st["turn"] % 2 or st["times"] > 1:  # traffic, out in white and home in red
                for way, name in ((1, "line"), (-1, "tail")):
                    cars = open_ & ((r - way * st["clock"] * 0.4) % 1.55 < 0.13) & (st["floor"] % 2 == (way > 0))
                    rgb[cars] = c[name] * 0.95
    if out and st["times"] > 1:  # the crane swings round an eighth at a time
        goal = (ear.beats // 4) * np.pi / 4
        st["crane"] += (goal - st["crane"]) * (1 - np.exp(-beats / 0.35))
        turn = np.abs((st["angle"] - st["crane"] + np.pi) % (2 * np.pi) - np.pi)
        arm = (st["xyz"][:, 1] > 0.96) & (turn < 0.13)
        cable = (np.abs(st["xyz"][:, 1]) < 0.96) & (turn < 0.13) & st["outer"]
        rgb[arm] = c["mustard"] * 1.1
        rgb[cable] = c["line"] * 0.6

    # --- the city limit: whole, or snapped with its ends whipping up the posts
    line = st["rim"].copy()
    if out:
        t = st["since"]
        reach = 2.2 * (1 - np.exp(-t * 2.5)) * np.clip((8 - t) / 6, 0, 1) * (1 + 0.2 * np.cos(t * np.pi))
        for k in sides:
            line &= st["side"][k] < 0.96
            if t < 8:
                whip = st["outer"] & (st["side"][k] > 1.26) & (np.abs(st["xyz"][:, 1]) < 0.96)
                whip &= st["road"][k] < reach
                rgb[whip] = c["line"] * min(1.0, (8 - t) / 4)
    glow = 0.75 + 0.25 * ear.crack if not out else 0.6
    rgb[line] = c["line"] * (glow * alive)
    rgb *= s.light

    # --- the note itself: the new building white hot for a moment
    hot = np.flatnonzero(block & (heat > 0.05))
    paint = np.stack((c["rust"], c["mustard"], c["grey"]))[st["tint"][plot[hot]]]
    k = np.clip(heat[hot] * 1.3, 0, 1)[:, None] * max(s.hero_light, 0.0) * alive
    rgb[hot] = rgb[hot] * (1 - k) + (paint * 0.45 + 0.75) * k
