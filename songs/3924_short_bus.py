"""The short yellow school bus and far too many speed bumps. A stubby marigold block with three pale windows
drives round the floor in fits and starts along a dashed blue road. Every wobble of bass is a bump: it
squashes the bus long and flat, then the springs ping it up too tall and its yellow roof shoots up the nearest
posts. At every stop a red sign flaps out on the post beside it. In a breakdown it's parked, hazards ticking.
The drop is a bump as high as the roof: the bus hauls up a post, stretches like toffee across the top with its
windows arriving one after another, and falls down the far side into a heap that bounces. At the second drop
there are two of them, on opposite sides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shortbus (G-Space Remix)", "artist": "G-Space", "bpm": 160.0, "seconds": 286}
SWATCHES = {"bus": "#ff9a00", "window": "#d8f4ff", "stop": "#ff0a18", "road": "#2a4dff"}
KNOBS = {"springs": Knob(1.0, 0.2, 1.8), "speed": Knob(1.0, 0.2, 2.0)}
PADS = {"bump": Pad("fire", "bus"), "stop": Pad("hold", "stop")}
FLAT = ((4, 0, 1, 5), (1, 5, 4, 0))                    # round the floor
OVER = ((4, 0, 1, 5, 7, 6), (1, 5, 4, 0, 2, 3))        # three floor edges, up a post, across the roof, down
HASTE = (0.5, 0.5, 0.45, 0.42, 0.62, 1.25)             # edges a beat: it strains up, hangs, and drops


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    m = float(np.abs(cube.corner_xyz).max())
    ways = {}
    for which in range(2):
        for name, loop in (("flat", FLAT[which]), ("over", OVER[which])):
            ways[name, which] = [(k, *cube.route(a, loop[(k + 1) % len(loop)])) for k, a in enumerate(loop)]
    corner = np.asarray(cube.corner_xyz)
    post = (np.abs(x) > m - 0.33) & (np.abs(z) > m - 0.33)
    return {"hero": Hero("bass"), "score": Score(), "m": m, "x": x, "y": y, "z": z, "ways": ways, "corner": corner,
            "post": post, "floor": y < 0.33 - m, "roof": y > m - 0.33,
            "quarter": (x > 0) * 2 + (z > 0),
            "p": 0.5, "over": False, "gap": 0.3, "hold": 0.0, "trip": 0.0, "squash": 0.0, "spring": 0.0,
            "sign": 0.0, "tick": 0.0, "dust": 9.0, "two": 0.0, "roll": 0.0}


def place(st, name, which, p):
    """Where a point of the road is, in metres."""
    loop = (FLAT if name == "flat" else OVER)[which]
    p %= len(loop)
    k = int(p)
    a, b = st["corner"][loop[k]], st["corner"][loop[(k + 1) % len(loop)]]
    return a + (b - a) * (p - k)


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, m, beats = s.ear, st["m"], f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    awake = min(1.0, 0.35 + 2.5 * f.energy)
    if f.discontinuity:
        st.update(squash=0.0, spring=0.0, dust=9.0, hold=0.0)
    n = len(x)
    bus, window, stop, road = np.zeros((4, n), np.float32)
    wild = bool(s.drops and (s.storm > 0.6 or s.since < 20))
    parked = s.calm > 5

    # --- the drive: six beats on, two at the stop. In the drop it doesn't stop, it goes over the top
    st["trip"] = (st["trip"] + beats) % 8
    waiting = f.pad["stop"].active or parked or not wild and st["trip"] > 5.6
    if s.drop:
        st.update(p=2.55, over=True, hold=0.0)
    name = "over" if st["over"] else "flat"
    size = 6 if st["over"] else 4
    leg = int(st["p"]) % size
    pace = HASTE[leg] if st["over"] else 0.34
    go = 0.0 if waiting and leg < 3 or st["hold"] > 0 or f.freeze else pace * f.knob["speed"]
    st["roll"] += (go - st["roll"]) * (1 - np.exp(-beats / 0.22))
    st["hold"] = max(0.0, st["hold"] - beats)
    st["p"] += beats * st["roll"]
    if st["p"] >= size:
        st["p"] -= size
        if st["over"]:  # down in a heap
            st.update(hold=1.6, roll=0.0, dust=0.0, spring=-9.0)
            st["p"] = 0.12
        st["over"] = wild
        name, size = ("over", 6) if wild else ("flat", 4)
        leg = 0
    st["dust"] += beats

    # --- the springs
    if (h.note or f.pad["bump"].pressed) and h.since < 0.02 + f.dt:
        st["spring"] -= (4.0 + 3.5 * h.level) * f.knob["springs"]
    if beats:
        step = min(beats, 0.1)
        st["spring"] += (-34 * st["squash"] - 4.2 * st["spring"]) * step
        st["squash"] = float(np.clip(st["squash"] + st["spring"] * step, -0.9, 0.9))
    flat, tall = max(0.0, -st["squash"]), max(0.0, st["squash"])
    aloft = st["over"] and 2.9 < st["p"] < 6
    want = (0.62 if st["p"] < 4 else 0.85) if aloft else 0.13 if st["hold"] > 0.3 else 0.3
    st["gap"] += (want - st["gap"]) * (1 - np.exp(-beats / (0.35 if st["hold"] > 0 else 0.9)))
    gap = st["gap"] * (1 + 0.55 * flat - 0.35 * tall)

    # --- the road: blue dashes with a pale bump every half edge, and the big bump when it's there
    st["two"] += (float(wild and s.drops > 1) - st["two"]) * (1 - np.exp(-beats / 0.5))
    lit = 0.34 + 0.2 * ear.thump
    for k, where, along in st["ways"][name, 0]:
        dash = (along * 6) % 1.0 < 0.3
        bump = np.abs(along - 0.5) < 0.035
        high = 1.5 if k > 2 and name == "over" else 1.0
        road[where] = np.maximum(road[where], dash * lit * high * awake)
        window[where] = np.maximum(window[where], bump * (0.2 + 0.4 * h.level) * awake)
    if name == "over" and st["two"] > 0.05:
        for k, where, along in st["ways"][name, 1][3:]:
            road[where] = np.maximum(road[where], ((along * 6) % 1.0 < 0.3) * lit * 1.5 * st["two"])

    # --- the bus, or two
    st["tick"] = (st["tick"] + beats / 2) % 1.0
    for which in range(2 if st["two"] > 0.05 else 1):
        much = awake if which == 0 else st["two"]
        nose, tail = 0.16 + 0.06 * flat, 2 * gap + 0.16 + 0.06 * flat
        for k, where, along in st["ways"][name, which]:
            d = (k - st["p"] + size / 2) % size - size / 2 + along  # edges ahead of the first window
            d = np.where(d > size / 2, d - size, d)
            if d.min() > nose or d.max() < -tail:
                continue
            body = (d < nose) & (d > -tail)
            seen = np.zeros(len(d), bool)
            near = np.zeros(len(d), bool)
            for j in range(3):
                e = np.abs(d + j * gap)
                seen |= e < 0.046
                near |= e < 0.066
            # stretched thin, the toffee between the windows glows less
            thin = np.clip(1.35 - 0.75 * gap, 0.55, 1.0)
            bus[where] = np.maximum(bus[where], (body & ~near) * thin * much)
            window[where] = np.where(body, seen * 1.0 * much, window[where])
            road[where] = np.where(body, 0, road[where])
            ends = (d > nose - 0.035) & body, (d < 0.035 - tail) & body
            hazard = st["tick"] < 0.5 if parked else True
            window[where] = np.maximum(window[where], ends[0] * 0.9 * hazard * much)
            stop[where] = np.maximum(stop[where], ends[1] * 1.0 * hazard * much)
            bus[where] = np.where(ends[1], 0, bus[where])
        # pinged up too tall: its sides run up the nearest posts, and the roof with them
        middle = place(st, name, which, st["p"] - gap)
        low = middle[1] < 0.3 - m
        if low:
            off = np.hypot(x - middle[0], z - middle[2])
            height = 0.45 + 2.6 * tall - 0.4 * flat
            up = y + m
            side = st["post"] & (off < 1.45) & (up < height)
            lid = side & (up > height - 0.12)
            bus = np.maximum(bus, side * 0.8 * much)
            window = np.maximum(window, lid * 0.7 * (tall > 0.1) * much)
            if height > 1.7:
                top = st["roof"] & (off < 0.75)
                bus = np.maximum(bus, top * min(1.0, (height - 1.7) * 3) * much)
        # the stop sign flaps out on the post beside it
        if which == 0:
            st["sign"] += (float(waiting and low) - st["sign"]) * (1 - np.exp(-beats / 0.14))
            if st["sign"] > 0.04:
                q = int(middle[0] > 0) * 2 + int(middle[2] > 0)
                beside = st["post"] & (st["quarter"] == q)
                flap = st["sign"] * (0.85 + 0.15 * np.cos(st["trip"] * 4 * np.pi))
                gone = np.abs(y - 0.25)
                sign = beside & (gone < 0.38 * flap)
                rim = beside & (gone > 0.38 * flap) & (gone < 0.38 * flap + 0.06)
                bus = np.where(sign | rim, 0, bus)
                stop = np.maximum(stop, sign * 1.0)
                window = np.where(sign, 0, np.maximum(window, rim * 0.8))
        # the heap: dust thrown out from where it lands
        if st["dust"] < 2.5:
            spot = st["corner"][OVER[which][0]]
            away = np.abs(x - spot[0]) + np.abs(z - spot[2])
            puff = st["floor"] & (np.abs(away - 0.3 - 1.3 * st["dust"]) < 0.1 + 0.1 * st["dust"])
            window = np.maximum(window, puff * 0.9 * (1 - st["dust"] / 2.5) * much)

    rgb += np.stack((road * s.light, bus * s.hero_light, window * s.hero_light, stop * s.hero_light), 1).astype(
        np.float32) @ np.stack([c[k] for k in ("road", "bus", "window", "stop")])
