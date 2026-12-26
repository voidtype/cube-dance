"""A homing pigeon. One white dot leaves the same roof corner every four bars, flies further out each
time over slate-blue streets that only show beneath it, dithers, lost, and finds its way back. The
notes beat its wings, and in a breakdown they are the loft calling: amber rings going out along the
frame. At the drop that one corner lights amber and a whole flock pours home into it from every edge.
While the drums
play the city wakes: each kick is a great wingbeat, down the front from the middle of the roof and along the
floor; each snare throws open two lofts and their amber spills along the beams; the bass is the skyline, blue
towers jumping up the posts; and the lost bird gathers company. Later the flock wheels as one tilted sheet, three birds race, and by the last drop every corner is a loft.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, slab, turned

API = 1
SONG = {"title": "Coming Back to You", "artist": "Reso", "bpm": 171.98, "seconds": 406}
SWATCHES = {"bird": "#ffffff", "street": "#3c5f9e", "loft": "#ff9412", "ember": "#a83a00", "wing": "#93a9cf"}
HOME = 7
ORDER = {1: (0, 1, 2, 3), 2: (0, 2, 1, 3), 3: (0, 3, 2, 1)}


def setup(cube):
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    far = (np.abs(1 - p).sum(axis=1) / 2).astype(np.float32)  # edges to walk to the home corner, 0-3
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = cube.rng.random(len(cube.runs)).astype(np.float32)
    corner = np.asarray(cube.corner_xyz, np.float32)
    lofts = []
    for c in range(8):
        d = np.abs(p - np.sign(corner[c])).sum(axis=1) / 2
        lofts.append((np.flatnonzero(d < 0.27), run[d < 0.27]))
    nearest = (np.abs(np.abs(p) - 1).sum(axis=1) / 2).astype(np.float32)
    along = p[:, 0] + p[:, 1] * 1.7 + p[:, 2]
    blocks = (np.sin(along * 14 + 40 * lane[run]) > -0.35) & (lane[run] > 0.35)
    # A wingbeat's way over every side at once: out along the roof beams 0-1, down the posts to 3, in along the floor
    ax, ay, az = np.abs(p[:, 0]), p[:, 1], np.abs(p[:, 2])
    level = np.minimum(ax, az)
    beat = np.where((ay > 0.72) & (level < 0.75), level, np.where((ay < -0.72) & (level < 0.75), 4 - level, 2 - ay))
    tops = [(np.abs(p - np.sign(corner[k])).sum(axis=1) / 2).astype(np.float32) for k in (7, 2, 3, 6)]
    tall = (0.30 + 0.70 * (lane[run] * 13 % 1)).astype(np.float32)  # each strip is a tower of its own height
    return {"beat": (beat + 0.35 * (lane[run] * 7 % 1)).astype(np.float32), "tops": tops, "floor": (1 + ay).astype(np.float32) / 2,
            "tall": tall, "gate": lane[run] * 11 % 1 < 0.72, "wings": [], "open": [], "side": 0, "bass": 0.0, "grown": 0.0,
            "hero": Hero("lead", 400, 1100), "score": Score(), "xyz": cube.xyz.astype(np.float32),
            "axes": tuple(cube.xyz.T.astype(np.float32).copy()), "corner": corner, "far": far, "near": nearest,
            "lane": lane[run], "grain": cube.rng.random(cube.n).astype(np.float32), "lofts": lofts,
            "blocks": blocks.astype(np.float32), "trail": np.zeros(cube.n, np.float32), "clock": 0.0, "trips": 0,
            "path": [7, 5, 4], "flap": 0.0, "calls": [], "flow": 0.0, "yaw": 0.0, "bank": 0.4, "hole": 0,
            "race": [], "town": [9.0] * 8, "land": 9.0, "at": 7, "wheel": 0.0}


def walk(rng, start, steps):
    """A way along the frame that never goes straight back or through home."""
    path, last = [start], 0
    for _ in range(steps):
        turns = [d for d in (1, 2, 4) if d != last and path[-1] ^ d != HOME]
        last = int(turns[int(rng.integers(len(turns)))])
        path.append(path[-1] ^ last)
    return path


def way_home(rng, start):
    path = [start]
    while path[-1] != HOME:
        turns = [d for d in (1, 2, 4) if (path[-1] ^ HOME) & d]
        path.append(path[-1] ^ int(turns[int(rng.integers(len(turns)))]))
    return path


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    if f.discontinuity:
        st["trail"][:] = 0
        st["calls"].clear(), st["race"].clear()
        st["wings"], st["open"] = [], []
        st.update(clock=0.0, trips=0, path=[7, 5, 4])
    alive = min(1.0, 3 * f.energy)
    thump = float(ear.thump)
    ax, ay, az = st["axes"]
    song = f.track if f.track and f.track.phrase else None
    storm = s.storm > 0.6 or s.since < 24 or bool(song and song.phrase.kind == "chorus" and s.drops and f.energy > 0.3)
    scene = ORDER[min(3, max(1, s.drops))][s.scene % 4] if storm else -1
    st["flap"] = float(st["flap"] + ((1.0 if h.on else 0.0) - st["flap"]) * (1 - np.exp(-beats / (0.08 if h.on else 0.5))))
    st["land"] += beats

    def add(tone, amount):
        lit = np.flatnonzero(amount > 0.004)
        rgb[lit] += tone * amount[lit][:, None].astype(np.float32)

    def place(path, gone):
        gone = min(max(float(gone), 0.0), len(path) - 1.001)
        k = int(gone)
        a, b = st["corner"][path[k]], st["corner"][path[k + 1]]
        return a + (b - a) * (gone - k)

    def gap(at):
        dx, dy, dz = ax - float(at[0]), ay - float(at[1]), az - float(at[2])
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    def loft(which, strength, white=0.0):
        """A corner lit amber, with some of its pigeonholes white."""
        idx, runs = st["lofts"][which]
        hole = (runs * 7 + st["hole"]) % 4 == 0
        rgb[idx] = np.where(hole[:, None], c["loft"] * (strength * (1 - white)) + c["bird"] * white, c["loft"] * strength)

    st["trail"] *= float(np.exp(-beats / 0.55))
    if h.note or ear.beat and ear.beats % 2 == 0:
        st["hole"] += 1

    # --- the city, as strong as the drums ------------------------------------------------
    goal = float(s.drive) * (1.0 if storm else 0.45 + 0.25 * min(1.0, s.opened / 48))
    st["grown"] += (goal - st["grown"]) * (1 - float(np.exp(-beats / (0.1 if s.drop else 1.0))))
    go = st["grown"] * alive
    st["bass"] += (float(ear.rumble) - st["bass"]) * (1 - float(np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14))))
    st["wings"] = [v + beats for v in st["wings"] if v < 2.0]
    st["open"] = [[k, v + beats] for k, v in st["open"] if v < 1.3]
    if go > 0.08:
        if ear.kick and (not st["wings"] or st["wings"][-1] > 0.7):
            st["wings"].append(0.0)
        if ear.snap and (not st["open"] or st["open"][-1][1] > 0.7):
            st["side"] ^= 1
            st["open"] += [[2 * st["side"], 0.0], [2 * st["side"] + 1, 0.0]]
        # the skyline: blue towers up the posts, as high as the bass is loud
        high = (0.10 + 0.68 * st["bass"] * min(1.0, 0.4 + go)) * st["tall"]
        add(c["street"], st["blocks"] * (st["floor"] < high) * (0.50 + 0.45 * st["bass"]) * min(1.0, 1.4 * go))
        for v in st["wings"]:  # the wingbeat: a white edge with feathers behind it
            behind = 4.6 * (1 - float(np.exp(-v / 0.75))) - st["beat"]
            feather = np.clip(behind * 16, 0, 1) * np.clip(1 - behind / (0.32 + 0.40 * go), 0, 1) * min(1.0, 2.0 - v) * st["gate"]
            add(c["wing"], feather * (0.8 * go))
            add(c["bird"], feather * (behind < 0.30) * (0.7 * go))
        for k, v in st["open"]:  # the lofts thrown open, and their light along the beams
            behind = 0.30 + 1.1 * (1 - float(np.exp(-v / 0.5))) - st["tops"][k]
            spill = np.clip(behind * 16, 0, 1) * ((behind < 0.36) | (st["tops"][k] < 0.27)) * st["gate"]
            add(c["loft"], spill * (float(np.clip(1.3 - v, 0, 1)) * min(1.0, 1.2 * go)))

    # --- the notes of a breakdown are the loft calling --------------------------------
    if h.note and scene < 0 and (not st["calls"] or st["calls"][-1] > 0.35):
        st["calls"] = st["calls"][-4:] + [0.0]
    st["calls"] = [v + beats * 0.65 for v in st["calls"] if v < 3.1 and scene < 0]
    for v in st["calls"]:
        ring = np.abs(st["far"] - 0.25 - v) < 0.022
        add(c["loft"], ring * (alive * float(np.clip(1.25 - v / 2.8, 0, 1))))

    # --- one bird -------------------------------------------------------------------------
    if scene < 0:
        st["clock"] += beats
        if st["clock"] >= 16:
            st["clock"] -= 16
            st["trips"] += 1
            st["path"] = walk(rng, HOME, min(5, 2 + st["trips"] // 2))
            st["land"] = 0.0
        t, legs = st["clock"], len(st["path"]) - 1
        reach = legs - 0.45
        if t < 6:
            out = reach * (t / 6) ** 0.8
        elif t < 10:  # lost
            out = reach + 0.30 * float(np.sin((t - 6) * np.pi)) * float(np.sin((t - 6) * np.pi / 4))
        else:
            out = reach * (1 - min(1.0, (t - 10) / 5.2) ** 1.6)
        bird = place(st["path"], out)
        d = gap(bird)
        size = 0.13 + 0.17 * st["flap"]
        # The streets show under it and nowhere else
        # Once it has been out and back, a second bird flies the same way on the other side
        pair = st["trips"] >= 2 or s.opened >= 16
        mate = place([k ^ 4 for k in st["path"]], out) if pair else bird
        beside = gap(mate) if pair else d
        lamp = np.clip(1.35 - np.minimum(d, beside) / 1.15, 0, 1) * st["blocks"]
        add(c["street"], lamp * (alive * (0.55 + 0.35 * thump * float(s.drive))))
        body = (d < size) | (beside < size * 0.8)
        with_it = min(3, int(s.opened) // 16) if go > 0.12 else 0  # company, once the drums are on
        for turn in (1, 5)[:max(0, with_it - 1)]:
            mate = place([k ^ turn for k in st["path"]], out)
            body = body | (gap(mate) < size * 0.8)
        np.maximum(st["trail"], body * 0.55, out=st["trail"])
        add(c["wing"], st["trail"] * alive)
        # Its own corner glows low while it's away, and warms as it comes in
        warm = 0.16 + 0.75 * float(np.clip(1 - out / 1.2, 0, 1)) * (t > 10) + 0.6 * float(np.exp(-st["land"] / 1.2))
        idx, runs = st["lofts"][HOME]
        rgb[idx] = c["loft"] * (((runs % 3 == 0) | (warm > 0.5)) * warm * alive)[:, None]
        rgb *= (1 - 0.35 * h.shine) * s.light
        lit = np.flatnonzero(body)
        rgb[lit] = c["bird"] * (alive * float(s.hero_light) * (0.85 + 0.25 * st["flap"]))
        return

    # --- the flock comes home ----------------------------------------------------------------
    if s.drop:
        st["calls"].clear()
        st.update(clock=15.0, flow=0.0, at=HOME)
    many = s.drops >= 3 and scene in (0, 3)      # every corner is somebody's home by now
    st["flow"] += beats * (0.42 if s.since > 4 else 0.75)
    if scene == 0:
        far = st["near"] * 2.2 if many else st["far"]
        phase = far * 1.15 + st["flow"] + st["lane"] * 5
        phase = phase - np.floor(phase)
        wing = 0.115 + 0.05 * float(np.sin(f.t * 17)) + 0.05 * st["flap"]
        birds = (phase < wing) & (st["lane"] * 9 % 1 < 0.80)
        ghost = (phase >= wing) & (phase < wing + 0.10) & (st["lane"] * 9 % 1 < 0.80)
        close = np.clip(1.15 - 0.17 * far, 0.55, 1)
        add(c["bird"], birds * close)
        add(c["street"], ghost * 0.7)
    elif scene == 1:                               # wheeling: one tilted sheet that banks on the bar
        if ear.beat and ear.beats % 8 == 0:
            st["bank"] = -st["bank"]
        st["wheel"] = float(st["wheel"] + (st["bank"] - st["wheel"]) * (1 - np.exp(-beats / 0.7)))
        st["yaw"] += beats * 0.30
        p = turned(st["xyz"], float(st["yaw"]), 1.1 * st["wheel"] / 0.4 * 0.62, 0.35, (0, 0.25 * float(np.sin(st["yaw"] * 0.7)), 0))
        sheet = slab(p, 0.26 + 0.05 * thump)
        speck = (st["grain"] * 5 + st["flow"] * 0.9) % 1.0
        turning = float(np.clip(1 - abs(st["wheel"]) / 0.4, 0, 1))  # white undersides as they turn
        add(c["wing"], (sheet < 0) * (speck < 0.45) * 0.75)
        add(c["bird"], (sheet < 0) * (speck < 0.10 + 0.45 * turning + 0.2 * st["flap"]) * 0.8)
    elif scene == 2:                               # three race, and each one home rings the loft
        if ear.beat and ear.beats % 4 == 0 and len(st["race"]) < 6:
            for start in rng.permutation([0, 1, 2, 4])[:3]:
                st["race"].append([way_home(rng, int(start)), 0.0, float(rng.uniform(0.62, 0.95))])
    else:                                          # the town: a loft lights and the birds hop to it
        if ear.beat and ear.beats % 2 == 0:
            was, turns = st["at"], [1, 2, 4]
            to = was ^ int(turns[int(rng.integers(3))])
            if ear.beats % 16 == 0:
                to = HOME if was != HOME and bin(was ^ HOME).count("1") == 1 else to
            st["race"] = st["race"][-5:] + [[[was, to], -0.08 * k, 0.8] for k in range(3)]
            st["at"] = to
            st["town"][to] = 0.0
    for one in st["race"]:
        one[1] += beats * one[2]
        if one[1] < 0:
            continue
        body = gap(place(one[0], one[1])) < 0.15 + 0.10 * st["flap"]
        np.maximum(st["trail"], body, out=st["trail"])
        if one[1] >= len(one[0]) - 1 and one[0][-1] == HOME:
            st["land"] = 0.0
    st["race"] = [one for one in st["race"] if one[1] < len(one[0]) - 1]
    if scene in (2, 3) or st["race"]:
        add(c["street"], st["blocks"] * np.clip(st["trail"] * 3, 0, 0.9))
        add(c["bird"], st["trail"] * st["trail"])
        lamps = st["blocks"] * (np.abs((st["far"] + 0.125 * (ear.beats % 8)) % 1.0 - 0.5) < 0.07)
        add(c["street"], lamps * 0.8)
    rgb *= (1 - 0.30 * h.shine) * s.light

    # --- the loft, over everything ----------------------------------------------------------
    st["town"] = [v + beats for v in st["town"]]
    glow = 0.70 + 0.35 * thump + 0.3 * float(np.exp(-st["land"]))
    white = 0.35 + 0.65 * st["flap"]
    if many:
        for k in range(8):
            if k != HOME and bin(k).count("1") % 2 == ear.beats // 4 % 2:
                continue  # half the lofts at a time, taking turns by the bar
            loft(k, glow * (1.0 if k == HOME else 0.7), white if k == HOME else 0.0)
    if scene == 3:
        for k in range(8):
            if st["town"][k] < 5:
                loft(k, float(np.exp(-st["town"][k] / 1.8)), white * (st["town"][k] < 0.6))
    if scene != 3 and not many:
        loft(HOME, glow if scene != 1 else 0.6 * glow, white)
        if s.since < 6:  # the light spills out of the door as they come
            spill = np.abs(st["far"] - 0.27 - s.since * 0.22) < 0.05
            add(c["loft"], spill * (1 - s.since / 6))
