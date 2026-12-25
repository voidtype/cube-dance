"""The late ferry, a disco on the car deck, and a storm. Twelve amber deck lamps are bolted to the
frame, one on each edge. The room never stops rolling, but the lamps hold: that's the "still here".

The voice is the star. Each syllable lights the next lamp, white at first, and the last five
stay burning amber for bars, so a phrase leaves a constellation behind that keeps changing shape. When a lamp catches, it slides a hand's width
towards the low side and swings back to its bolt, and throws a white spark each way along its edge.
The floor is one thin sheet cut through the cube, and kicks heel it over to port, then starboard. In
the intro it's just a cold waterline. With the beat in full it's a chequered pink and red disco
floor, and its tiles slide downhill as it tips.
First drop: the ship goes over. Half the floor's tiles strike white hot, then it rolls right round in
eight beats, trailing green water, and the lamps stay exactly where they were.
Second drop: the sea has come aboard. Two sheets scissor round against each other, white where they cut.
Third drop: she comes back up. The sea pours off the frame with a white rim, and the hull turns in it.
Each chorus has its own scenes. First the floor, the hull and the pitching decks. Then the sea crossing
the floor and a whirlpool round the hull. Last a lighthouse beam, and the deck stood on end with lifeboats loose around it.
Breakdown: the engine stops. Lamps on black water with broken reflections, and a far cold blade of light swinging from post to post,
shining both ways, or just one way before the second drop.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Stanton Warriors - Still Here (Club Mix)", "artist": "", "bpm": 131.94, "seconds": 394}
SWATCHES = {"lamp": "#ff9a1f", "hot": "#fff1cf", "pink": "#ff1478", "red": "#ff2a08",
            "sea": "#00c98a", "cold": "#1c6cff"}
FLOOR, HULL, SEA, DECKS, BOATS, WHIRL, BEAM = range(7)
ACTS = ((FLOOR, HULL, DECKS, FLOOR, SEA, HULL),
        (SEA, WHIRL, HULL, WHIRL),
        (BEAM, WHIRL, BOATS, DECKS, BEAM, SEA, BOATS, WHIRL, BEAM))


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
            "way": np.array(way), "bearing": np.array([np.arctan2(m[2], m[0]) for m in lamp]), "high": np.array([m[1] > 0.5 for m in lamp]), "glow": np.zeros(12),
            "swing": np.zeros(12), "spark": np.full(12, 9.0), "boats": Walkers(cube, 7), "angle": np.array(at.around * 2 * np.pi, np.float32), "white": np.zeros(12), "next": 0, "roll": 0.0, "speed": 0.0,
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
        st["spark"][:] = 9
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
    act = (max(s.drops, 1) - 1) % 3
    scene = ACTS[act][s.scene % len(ACTS[act])]
    show = min(1.0, 1.4 * s.storm) if s.drops else 0.0  # crisp, not hazy, between choruses
    kick = ear.thump * going

    def beam(spread, turns):
        """A lighthouse in the middle of the cube, its beam widening until it meets the frame."""
        a = turns * 2 * np.pi
        way = np.array([np.cos(a), 0.55 * np.sin(a * 0.5 + 0.6), np.sin(a)], np.float32)
        far = xyz @ (way / np.linalg.norm(way))
        off = np.sqrt(np.maximum(np.square(xyz).sum(axis=1) - far * far, 0))
        return inside(np.where(far > 0, off - spread * far, 9.0))

    def floor(p, half, bright):
        """The disco floor: big square tiles, pink ones and red ones taking turns with the kick."""
        tile = (np.floor((p[:, 0] + st["slide"]) / 0.65) + np.floor(p[:, 2] / 0.65)).astype(int) + st["beats"]
        odd = tile % 2 == 0
        body = inside(slab(p, half)) * bright
        rgb[:] += (body * odd)[:, None] * c["pink"] * (0.75 + 0.25 * kick)
        rgb[:] += (body * ~odd)[:, None] * c["red"] * (0.5 - 0.2 * kick)
        return body

    if over and s.drops and act == 2:
        # She comes back up: the sea drains off the frame and the hull is left turning
        q = turned(xyz, yaw=0.35, roll=0.5 * (1 - s.since / 8) + roll * s.since / 8)
        level = 0.1 - 1.5 * (s.since / 8) ** 1.3
        water = inside(q[:, 1] - level)
        rim = inside(np.abs(q[:, 1] - level) - 0.13 - 0.22 * np.exp(-s.since / 0.8))
        p = turned(xyz, yaw=0.6 + s.since * np.pi / 8, pitch=0.5, roll=roll * 1.4)
        hull = skin(box(p, 1.75, 0.62, 0.95), 0.3)
        rgb += (water * (1 - rim) * (1 - hull))[:, None] * c["sea"] * (0.45 + 0.55 * np.exp(-s.since / 1.5))
        rgb += (hull * (1 - rim))[:, None] * c["pink"] + rim[:, None] * c["hot"]
        st["foam"][:] = 0
    elif over and s.drops:
        # Capsized
        p = turned(xyz, yaw=0.35, roll=0.45 * (1 - s.since / 8) + roll * s.since / 8 + turn)
        strike = max(0.0, 1 - s.since / 1.5) ** 0.5
        body = floor(p, 0.42 + 0.14 * strike, 1.0)
        if act == 0:  # the tiles that aren't red strike white
            rgb += (body * (rgb[:, 2] > 0.1))[:, None] * c["hot"] * strike
        st["foam"] = np.maximum(st["foam"] * np.exp(-step / 0.55), body)
        rgb += (np.clip(st["foam"] - body, 0, 1) ** 1.6)[:, None] * c["sea"] * 0.7
        if act == 1:
            q = slab(turned(xyz, yaw=0.35, roll=-turn + 0.5), 0.3 + 0.12 * strike)
            water = inside(q)
            rgb += water[:, None] * c["sea"] * 0.9
            rgb += (water * body)[:, None] * c["hot"]
    elif show > 0.25:
        st["foam"] *= np.exp(-step / 0.5)
        if scene == FLOOR:
            floor(turned(xyz, yaw=0.35, roll=roll * 1.3), 0.38, show)
        elif scene == HULL:
            # The hull, tumbling: only its plating shows, where the frame cuts it
            p = turned(xyz, yaw=t * np.pi / 16, pitch=0.5, roll=roll * 1.4)
            hull = skin(box(p, 1.75, 0.62, 0.95), 0.22) * show
            rgb += hull[:, None] * (c["pink"] * (0.55 + 0.45 * kick))
            rgb += (inside(slab(p, 0.09)) * show)[:, None] * c["sea"]
        elif scene == SEA:
            # The sea comes through the floor the other way
            body = floor(turned(xyz, yaw=0.35, roll=roll * 1.2), 0.27, show)
            q = turned(xyz, yaw=0.35, roll=-roll * 1.5 + 0.12, at=(0, 0.35 * np.sin(t * np.pi / 8), 0))
            water = inside(slab(q, 0.2)) * show
            rgb += water[:, None] * c["sea"] * 0.8 + (water * body)[:, None] * c["hot"]
        elif scene == BOATS:
            # She stands on end: the chequered deck upright through two opposite posts, changing over to the
            # other pair every eight beats. Seven lifeboats are loose on the frame, pulling harder on each kick
            stand = np.pi / 4 + (st["beats"] // 8 % 2) * np.pi / 2
            floor(turned(turned(xyz, yaw=stand), roll=np.pi / 2 + roll * 0.25), 0.3, show)
            st["boats"].move(step * (0.25 + 0.9 * kick))
            near = st["boats"].light(0.3)
            dots = np.minimum(near * 4, 1) * show
            st["foam"] = np.maximum(st["foam"], dots.max(axis=1) * 0.9)
            rgb += (st["foam"] ** 2)[:, None] * c["sea"] * 0.6
            for k in range(7):
                on = near[:, k] > 0.1
                rgb[on] = dots[on, k, None] * c[("pink", "red", "hot")[k % 3]]
        elif scene == WHIRL:
            # Two arms of water winding round the frame, and the hull going round the other way in them
            wind = np.sin(2 * st["angle"] + 1.9 * xyz[:, 1] - t * np.pi / 2)
            water = (wind > 0.62 - 0.3 * kick) * show
            p = turned(xyz, yaw=t * np.pi / 12, pitch=0.6, roll=roll * 1.4)
            hull = skin(box(p, 1.75, 0.5, 0.9), 0.2) * show
            both = np.minimum(water, hull)
            rgb += (water - both)[:, None] * c["sea"] * 0.85
            rgb += (hull - both)[:, None] * c["red"] + both[:, None] * c["hot"]
        elif scene == BEAM:
            # The lighthouse: white where the beam finds the floor, cold everywhere else
            body = floor(turned(xyz, yaw=0.35, roll=roll * 1.3), 0.3, show)
            light = beam(0.5 + 0.12 * kick, t / 8) * show
            rgb *= (1 - light)[:, None]
            rgb += (light * (1 - body))[:, None] * c["cold"] + (light * body)[:, None] * c["hot"]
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
        if s.calm > 4 and s.drops:
            # A far lighthouse: an upright blade of cold light, once round in sixteen beats
            # It shines both ways, rests on a pair of whole posts, then swings across to the next pair
            leg = t / 4
            aim = np.pi / 4 + (np.floor(leg) + np.clip((leg % 1 - 0.7) / 0.3, 0, 1)) * np.pi / 2
            # Before the sea comes aboard it shines one way only: a single post in the dark
            lone = act == 0 and (s.togo < 28 or not f.track)
            ring = 2 * np.pi if lone else np.pi
            blade = np.abs((st["angle"] - aim + ring / 2) % ring - ring / 2) < 0.2
            rgb[blade] = c["cold"] * alive
            # Every lamp it passes answers for a moment, even the dark ones
            past = np.abs((st["bearing"] - aim + ring / 2) % ring - ring / 2) < 0.2
            st["glow"][past] = np.maximum(st["glow"][past], 0.8)
    rgb *= s.light * (1 - 0.25 * h.shine)

    # --- The lamps. They light with the voice and hold on.
    keep = 14.0 if s.drive > 0.5 else 9.0
    age = (st["next"] - 1 - np.arange(12)) % 12  # 0 is the lamp lit last
    st["glow"] *= np.exp(-step / np.where((age < 5) | (s.since < 8), keep, 0.4))  # only five hold at once
    st["white"] *= np.exp(-step / 0.5)
    st["swing"] *= np.exp(-step / 1.6)
    st["spark"] += step
    if h.note:
        k = st["next"]
        st["spark"][k] = 0.0
        st["glow"][k] = st["white"][k] = st["swing"][k] = 1.0
        st["next"] = (k + 1) % 12
    if s.drop:
        lit = st["high"] if act == 1 else np.ones(12, bool)  # the sea has the lower ones in the second
        st["glow"][:] = lit
        st["white"][:] = lit * (act == 1)  # amber where the drop itself is white
        st["spark"][:] = np.where(lit, -1.0, 9.0)  # a beat later every burning lamp throws its sparks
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
            rgb[broken] += c["lamp"] * 0.6 * amber[k] * s.hero_light * alive
    for k in np.flatnonzero((st["spark"] >= 0) & (st["spark"] < 1)):
        run = 0.2 + 1.15 * st["spark"][k]
        d = np.abs(st["gap"][:, k])
        rgb[(d > run - 0.3) & (d < run + 0.12)] *= 0.1
        rgb[np.abs(d - run) < 0.075] = c["hot"] * s.hero_light * alive
    np.clip(rgb, 0, 1, out=rgb)
