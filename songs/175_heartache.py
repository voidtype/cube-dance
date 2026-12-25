"""A broken neon heart that keeps restarting. Seen corner-on, six edges of a cube ARE a heart: its point is
a bottom corner, its notch the top corner above it, and the dark post between them is the crack.

Ideas, and how they look:
1. The tube. Intro: only one half works, buzzing, one more length of glass each act; the other half tries
   to strike on the kick and dies by its electrode. Every eight bars half of it fails, then strikes again.
2. Lub-dub. In the choruses one half beats on the kick, the other on the snare, never together.
3. The voice is plasma: each syllable is a white-hot arc in the glass, high notes near the notch.
4. Heartache. In the breakdown the glass is dead, and one violet pulse limps round it like a monitor.
The drop: gas strikes at the point, races up both sides, meets at the notch and cracks down the post in ice
white. Later scenes swell a solid heart through the frame, or tear the halves to opposite sides of the
cube. From the second drop the broken half has been refilled with the wrong gas: violet against red."""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, skin

API = 1
SONG = {"title": "BCee Feat. Ad-Apt - Heartache", "artist": "", "bpm": 172, "seconds": 347}
SWATCHES = {"heart": "#ff0c38", "pink": "#ff3c96", "violet": "#7432ff", "ice": "#d2ecff", "electrode": "#ff5a10"}
FRONTS = ((1, 1), (0, 1), (0, 0), (1, 0))  # which post is the crack, as x and z


def solid(p):
    """How big a heart has to be for its skin to reach each light."""
    d = p / np.linalg.norm(p, axis=1, keepdims=True)
    r = np.linspace(0.3, 1.8, 160)[:, None]
    a, v, b = (d[:, i][None] * r for i in range(3))
    body = (a**2 + v**2 + 2.25 * b**2 - 1) ** 3 - (a**2 + 0.1125 * b**2) * v**3
    last = len(r) - 1 - (body < 0)[::-1].argmax(axis=0)
    return (np.linalg.norm(p, axis=1) / r[last, 0]).astype(np.float32)


def setup(cube):
    hearts = []
    for x, z in FRONTS:
        low, high = 4 * x + z, 4 * x + z + 2
        u = np.full(cube.n, 9.0, np.float32)
        side = np.zeros(cube.n, int)
        for half, flip in enumerate((4, 1)):
            stops = (low, low ^ flip, high ^ flip, high)
            for step, (a, b) in enumerate(zip(stops, stops[1:])):
                idx, far = cube.route(a, b)
                pa, pb = cube.corner_xyz[a], cube.corner_xyz[b]
                along = (pb - pa) / np.linalg.norm(pb - pa)
                off = cube.xyz[idx] - pa
                near = np.linalg.norm(off - np.outer(off @ along, along), axis=1) < 0.17
                u[idx[near]], side[idx[near]] = (step + far[near]) / 3, half
        idx, far = cube.route(high, low)
        crack = np.full(cube.n, 9.0, np.float32)
        near = np.linalg.norm(cube.xyz[idx][:, [0, 2]] - cube.corner_xyz[low][[0, 2]], axis=1) < 0.2
        crack[idx[near]] = far[near]
        front = np.array([2 * x - 1, 0, 2 * z - 1]) / np.sqrt(2)
        right = np.array([front[2], 0, -front[0]])
        across = cube.xyz @ right
        # which half of the solid goes with which half of the tube
        if across[(side == 1) & (u < 2)].mean() < 0:
            across = -across
        size = solid(np.stack((across, cube.xyz[:, 1], cube.xyz @ front), 1) + 1e-4)
        jag = np.abs((crack * 7) % 1 - 0.5) * 2 - 0.5
        lean = (cube.xyz @ right) - cube.corner_xyz[low] @ right
        jag = np.abs(lean - 0.12 * jag) < 0.07
        hearts.append((u, side, crack, jag, size, across > 0))
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "hearts": hearts, "beat": np.zeros(2),
            "shell": [], "notes": [], "clock": 0.0, "half": 0, "seen": 0, "strike": 9.0, "dead": False,
            "shards": Walkers(cube, 7)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, go = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear(), st["shell"].clear()
        st["beat"][:] = 0
    alive = min(1.0, 4 * f.energy)
    st["clock"] += go
    clock = st["clock"]
    st["beat"] *= np.exp(-go / 0.75)
    for half, hit in enumerate((ear.kick, ear.snap)):
        if hit:
            st["beat"][half] = 1.0
            st["shell"].append([half, 0.0])
    st["shell"] = [[k, age + go] for k, age in st["shell"] if age < 2.2][-6:]
    storm, scene = s.storm, s.scene
    count = ear.beats - s._began
    fail = storm > 0.4 and s.since > 24 and count % 32 >= 28   # half of it dies for a bar
    if st["dead"] and not fail or s.drop:
        st["strike"] = 0.0
    st["dead"] = fail
    st["strike"] += go
    st["half"] = (scene + s.drops) % 2
    turn = (0, 3, 0, 1, 0, 2)[scene % 6]                       # home, then a look round the cube
    look = scene % 3 if storm > 0.4 and s.since > 8 else 0
    torn = look == 2 or storm < 0.4 and s.drops and s.drive < 0.5
    pair = (st["hearts"][turn], st["hearts"][(turn + 2) % 4 if torn else turn])
    paint = np.stack((c["heart"], c["violet"] if s.drops > 1 else c["pink"]))
    dim = 1 - 0.45 * h.shine
    bad = st["half"]
    rest = 0.26 + 0.44 * np.exp(-max(0.0, st["strike"] - 2) / 2)  # freshly struck gas burns hot
    buzz = 0.72 + 0.28 * np.sin(clock * 2.1) * np.sin(clock * 5.3)

    for half in (0, 1):
        u, side, crack, jag, size, right = pair[half]
        mine = np.flatnonzero((side == half) & (u < 2))
        v = u[mine]
        if storm > 0.4:
            front = st["strike"] * 0.8                          # gas races up from the point
            lit = (v < front) * (rest + (1 - rest) * st["beat"][half] ** 1.3)
            if look == 1:
                lit *= 0.45                                     # the solid has the stage
            if fail and half == bad:
                lit = (np.abs(v - 0.5) > 0.46) * 0.5 * buzz    # just the electrodes
            rgb[mine] += (lit * storm * dim)[:, None] * paint[half]
            if front < 1.3:
                head = np.clip(1 - np.abs(v - front) / 0.09, 0, 1)
                rgb[mine] += head[:, None] * c["ice"]
        elif s.drive > 0.4:                                      # one half works, a length more each act
            if half != bad:
                reach = min(3, 1 + s.opened // 24) / 3
                sick = np.where(v > reach - 1 / 3, buzz, 0.85)
                lit = (v < reach) * sick * (0.22 + 0.6 * st["beat"][0])
                rgb[mine] += (lit * dim)[:, None] * paint[half]
            else:
                reach = 0.05 + 0.24 * st["beat"][0]              # it tries, and falls back
                lit = np.clip((reach - v) / 0.03, 0, 1) * st["beat"][0]
                rgb[mine] += lit[:, None] * c["electrode"]
            rgb[mine] += ((np.abs(v - 0.5) > 0.47) * 0.35)[:, None] * c["electrode"]
        else:                                                    # dead glass, one limping pulse
            rgb[mine] += 0.09 * c["violet"]
            lap = (clock / 8) % 1
            lap = lap + 0.035 * np.sin(2 * np.pi * lap * 8)      # lub-dub, rest
            here = v / 2 if half == 0 else 1 - v / 2
            behind = (lap - here) % 1
            rgb[mine] += (np.clip(1 - behind / 0.36, 0, 1) ** 1.3)[:, None] * c["violet"]
            rgb[mine] += (behind < 0.035)[:, None] * c["pink"]

        # A solid heart swells through the frame, each half on its own drum
        if storm > 0.4 and (look == 1 or s.since < 8 and s.since > 1):
            for k, age in st["shell"]:
                if k == half and not (fail and half == bad):
                    big = 1.1 + 1.9 * (1 - np.exp(-1.3 * age))
                    lit = skin(size - big, 0.17) * (right == half)
                    rgb += (lit * storm * dim * max(0.0, 1 - age / 2.2) ** 0.7)[:, None] * paint[half]

    # The crack: drawn down the post by a strike, then it only glints on the snare
    u, side, crack, jag, size, right = pair[0]
    fresh = st["strike"] - 1.2
    if storm > 0.4 and fresh > 0:
        post = np.flatnonzero(crack < 2)
        lit = (crack[post] < fresh / 0.8) * jag[post] * (np.exp(-max(0, fresh - 2) / 2) + 0.35 * ear.crack)
        rgb[post] += np.clip(lit * storm, 0, 1)[:, None] * c["ice"]
    if storm > 0.4 and look == 2:                                # splinters wander between the halves
        st["shards"].move(go * 0.22)
        glint = st["shards"].light(0.13).max(axis=1)
        rgb += (glint * storm * 0.8)[:, None] * c["ice"]
    rgb *= s.light * alive

    # The voice: a white-hot arc in the glass for every syllable
    if h.note:
        st["seen"] += 1
        st["notes"].append([st["seen"] % 2, 0.1 + 0.8 * float(np.clip(h.pitch, 0, 1)), 0.0])
    st["notes"] = [[k, at, age + go] for k, at, age in st["notes"] if age < 2.5][-5:]
    for i, (half, at, age) in enumerate(st["notes"]):
        u, side = pair[half][:2]
        mine = np.flatnonzero((side == half) & (u < 2))
        wide = 0.05 + 0.13 * (1 - np.exp(-2 * age))
        gap = np.abs(u[mine] - at)
        hold = h.level if i == len(st["notes"]) - 1 and h.on else 0.0
        lit = np.clip((wide - gap) / 0.02, 0, 1) * max(hold, np.exp(-age / 0.7)) * s.hero_light * alive
        rgb[mine] *= (1 - lit)[:, None]
        rgb[mine] += lit[:, None] * (c["ice"] * 0.75 + c["pink"] * 0.25)
