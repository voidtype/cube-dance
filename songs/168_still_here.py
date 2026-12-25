"""The late ferry, a disco on the car deck, and a storm. Twelve amber deck lamps are bolted to the
frame, one on each edge. The room never stops rolling, but the lamps hold: that's the "still here".

The voice is the star. Each syllable lights the next lamp, white at first, and the last five
stay burning amber for bars, so a phrase leaves a constellation behind that keeps changing shape. When a lamp catches, it slides a hand's width
towards the low side and swings back to its bolt.
The floor is one thin sheet cut through the cube, and kicks heel it over to port, then starboard. In
the intro it's just a cold waterline. With the beat in full it's a chequered pink and red disco
floor, and its tiles slide downhill as it tips.
Drop: the ship goes over. The floor rolls right round in eight beats, trailing green water, and the
lamps stay exactly where they were. Then the scenes change: the floor, the hull tumbling, the sea
crossing the floor, and a pair of decks pitching bow to stern.
Second drop: the sea has come aboard. Two sheets scissor round against each other, white where they cut.
Breakdown: the engine stops. Lamps on black water, with their reflections broken up below.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Stanton Warriors - Still Here (Club Mix)", "artist": "", "bpm": 131.94, "seconds": 394}
SWATCHES = {"lamp": "#ff9a1f", "hot": "#fff1cf", "pink": "#ff1478", "red": "#ff2a08",
            "sea": "#00c98a", "cold": "#1c6cff"}


def setup(cube):
    at = Place(cube)
    # A lamp in the middle of each edge, in an order that jumps across the ship
    order = [0, 6, 3, 9, 1, 7, 10, 4, 11, 5, 2, 8]
    lamp, way = [], []
    for e in order:
        mine = cube.xyz[(at.edge == e) & cube.edges]
        lo, hi = mine.min(axis=0), mine.max(axis=0)
        axis = int((hi - lo).argmax())
        middle = (lo + hi) / 2
        middle[axis] = 0
        lamp.append(middle), way.append(axis)
    gap = np.full((cube.n, 12), 9.0, np.float32)  # metres along its edge from each lamp's bolt
    low = gap.copy()  # the same for its reflection, upside down
    for k, e in enumerate(order):
        on = (at.edge == e) & cube.edges
        gap[on, k] = cube.xyz[on, way[k]]
    for k, m in enumerate(lamp):
        flip = m * [1, -1, 1]
        twin = int(np.argmin([np.linalg.norm(flip - o) for o in lamp]))
        low[:, k] = gap[:, twin]
    return {"hero": Hero("voice"), "score": Score(), "xyz": np.array(cube.xyz, np.float32), "gap": gap, "low": low,
            "way": np.array(way), "high": np.array([m[1] > 0.5 for m in lamp]), "glow": np.zeros(12),
            "swing": np.zeros(12), "white": np.zeros(12), "next": 0, "roll": 0.0, "speed": 0.0,
            "side": 1.0, "beats": 0, "slide": 0.0, "clock": 0.0, "foam": np.zeros(cube.n, np.float32)}


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["foam"][:] = 0
        st["glow"][:] = st["white"][:] = 0
        st["roll"] = st["speed"] = 0.0
    st["clock"] += step
    t = st["clock"]

    # --- The roll: a heavy ship on a spring. Every other kick shoves it over to the other side
    going = s.drive > 0.4
    if ear.beat and going:
        st["beats"] += 1
        if st["beats"] % 2 == 0:
            st["side"] = -st["side"]
    lean = (0.26 + 0.36 * s.storm) * st["side"] if going else 0.2 * np.sin(t * np.pi / 8)
    for _ in range(2):
        st["speed"] += ((lean - st["roll"]) * 4.5 - st["speed"] * 2.1) * min(step, 0.5) / 2
        st["roll"] += st["speed"] * min(step, 0.5) / 2
    roll = st["roll"]
    st["slide"] = (st["slide"] + 1.3 * np.sin(roll) * step) % 1.3
    over = s.since < 8
    turn = 2 * np.pi * (1 - (1 - min(s.since / 8, 1)) ** 2.2)  # right round, hardest at the start
    second = s.drops >= 2
    scene = (s.scene + (2 if second else 0)) % 4
    show = s.storm if s.drops else 0.0
    kick = ear.thump * going

    def floor(p, half, bright):
        """The disco floor: big square tiles, pink ones and red ones taking turns with the kick."""
        tile = (np.floor((p[:, 0] + st["slide"]) / 0.65) + np.floor(p[:, 2] / 0.65)).astype(int) + st["beats"]
        odd = tile % 2 == 0
        body = inside(slab(p, half)) * bright
        rgb[:] += (body * odd)[:, None] * c["pink"] * (0.75 + 0.25 * kick)
        rgb[:] += (body * ~odd)[:, None] * c["red"] * (0.5 - 0.2 * kick)
        return body

    if over and s.drops:
        # Capsized
        p = turned(xyz, yaw=0.35, roll=roll * (0.3 + 0.125 * s.since) + turn)
        body = floor(p, 0.42, 1.0)
        st["foam"] = np.maximum(st["foam"] * np.exp(-step / 0.55), body)
        rgb += (np.clip(st["foam"] - body, 0, 1) ** 1.6)[:, None] * c["sea"] * 0.7
        if second:
            q = slab(turned(xyz, yaw=0.35, roll=-turn + 0.5), 0.3)
            water = inside(q)
            rgb += water[:, None] * c["sea"] * 0.9
            rgb += (water * body)[:, None] * c["hot"]
    elif show > 0.25:
        st["foam"] *= np.exp(-step / 0.5)
        if scene == 0:
            floor(turned(xyz, yaw=0.35, roll=roll * 1.3), 0.38, show)
        elif scene == 1:
            # The hull, tumbling: only its plating shows, where the frame cuts it
            p = turned(xyz, yaw=t * np.pi / 16, pitch=0.5, roll=roll * 1.4)
            hull = skin(box(p, 1.75, 0.62, 0.95), 0.22) * show
            rgb += hull[:, None] * (c["pink"] * (0.55 + 0.45 * kick))
            rgb += (inside(slab(p, 0.09)) * show)[:, None] * c["sea"]
        elif scene == 2:
            # The sea comes through the floor the other way
            body = floor(turned(xyz, yaw=0.35, roll=roll * 1.2), 0.27, show)
            q = turned(xyz, yaw=0.35, roll=-roll * 1.5 + 0.12, at=(0, 0.35 * np.sin(t * np.pi / 8), 0))
            water = inside(slab(q, 0.2)) * show
            rgb += water[:, None] * c["sea"] * 0.8 + (water * body)[:, None] * c["hot"]
        else:
            # Pitching bow to stern instead, with a second deck overhead
            p = turned(xyz, pitch=roll * 1.2, at=(0, -0.75, 0))
            floor(p, 0.24, show)
            floor(turned(xyz, pitch=roll * 1.2, at=(0, 0.75, 0)), 0.24, show)
    else:
        # A cold waterline. The kick makes it jump, and later in the intro a second one appears.
        st["foam"] *= np.exp(-step / 0.5)
        level = 0.0 if going else -0.45 + 0.12 * np.sin(t * np.pi / 6)
        p = turned(xyz, yaw=0.35, roll=roll, at=(0, level, 0))
        line = inside(slab(p, 0.06 + 0.12 * kick))
        rgb += line[:, None] * c["cold"] * (0.5 + 0.5 * kick) * alive
        if going and s.opened > 32:
            under = inside(slab(p + np.array([0, 0.62, 0], np.float32), 0.04))
            rgb += under[:, None] * c["sea"] * 0.6 * alive
    rgb *= s.light * (1 - 0.25 * h.shine)

    # --- The lamps. They light with the voice and hold on.
    keep = 14.0 if s.drive > 0.5 else 9.0
    age = (st["next"] - 1 - np.arange(12)) % 12  # 0 is the lamp lit last
    st["glow"] *= np.exp(-step / np.where((age < 5) | (s.since < 8), keep, 0.4))  # only five hold at once
    st["white"] *= np.exp(-step / 0.5)
    st["swing"] *= np.exp(-step / 1.6)
    if h.note:
        k = st["next"]
        st["glow"][k] = st["white"][k] = st["swing"][k] = 1.0
        st["next"] = (k + 1) % 12
    if s.drop:
        st["glow"][:] = st["white"][:] = 1.0
    calm = s.calm > 4
    off = 0.28 * np.sign(roll or 1) * st["swing"] * np.cos(t * np.pi)
    size = 0.13 + 0.13 * st["white"] + 0.05 * h.level * (st["glow"] > 0.4)
    amber = st["glow"] * (0.55 + 0.45 * h.level)
    for k in np.flatnonzero(st["glow"] > 0.06):
        d = np.abs(st["gap"][:, k] - off[k])
        on = np.flatnonzero(d < size[k])
        tone = c["lamp"] * amber[k] + c["hot"] * st["white"][k]
        rgb[on] = np.maximum(rgb[on] * 0.1, tone * s.hero_light * alive)
        # A gap of dark round it, so it stands off the floor
        rgb[(d >= size[k]) & (d < size[k] + 0.12)] *= 0.05
        if calm and st["high"][k]:
            g = st["low"][:, k]
            broken = (np.abs(g + 0.1 * np.sin(t * 1.3 + k)) < 0.5) & (np.sin(g * 26 + t * 2.2 + k) > 0.25)
            rgb[broken] += c["lamp"] * 0.35 * amber[k] * s.hero_light * alive
    np.clip(rgb, 0, 1, out=rgb)
