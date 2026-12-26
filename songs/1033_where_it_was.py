"""You never see it, only where it was. Something black hurries round the frame and the lights it has left are
still hot: bone white right behind it, then sepia, then umber, going out from the oldest end. The kick makes it
bolt. The snare catches it mid-leap, a slanted cut across the frame that is already cooling. The wobbling bass
is its breath: four marks on the front square that split and slide out to the corners as the sound opens.
At the drop the trail catches up with its owner: the whole front outline is there for an instant, and then it
goes out in order, round from where it began. After that there are more of them, and the marks lean further
with every kick, like many exposures on one old plate. The second drop is printed again in cyanotype blue."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "It Was (Original Mix)", "artist": "Opiuo", "bpm": 175.0, "seconds": 164}
SWATCHES = {"bone": "#fff2da", "sepia": "#d9731c", "umber": "#5a1206", "cyan": "#0b63c9"}

# Corners by number: +4 is right, +2 is top, +1 is front
WAYS = ((1, 3, 7, 5), (5, 7, 3, 1), (7, 6, 4, 5, 1, 3))
LEAN = (0.6, -0.6, 1.0, -1.0, 0.25, -0.25)


def setup(cube):
    g = Place(cube)
    clock = (np.arctan2(g.x, g.y) / (2 * np.pi) % 1.0).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "g": g, "front": g.z > 0.8, "clock": clock,
            "heat": np.zeros(cube.n, np.float32), "blue": np.zeros(cube.n, np.float32),
            "from_mid": np.hypot(cube.xyz[:, 0], cube.xyz[:, 1]).astype(np.float32),
            "runs": [[0, 0.0], [0, 0.0], [0, 0.0]], "bolt": 0.0, "marks": 0, "pitch": 0.0, "last": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, heat, blue = st["hero"], st["g"], st["heat"], st["blue"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    front = st["front"]
    if f.discontinuity:
        heat[:] = 0
        blue[:] = 0
    busy = max(s.drive, s.storm)

    # Everything cools. In a quiet part the traces last much longer.
    cool = np.exp(-beats / (3.0 - 2.05 * busy))
    heat *= cool
    blue *= cool
    heat[heat < 0.2] = 0  # a trail has a hard end
    blue[blue < 0.2] = 0

    # The runners. A kick makes them bolt, and one is always on the front.
    st["bolt"] = 1.0 if ear.kick else st["bolt"] * np.exp(-beats / 0.55)
    count = 3 if s.storm > 0.6 else 2 if busy > 0.5 else 1
    step = beats * (0.32 + 0.25 * busy + (0.5 + 0.9 * busy) * st["bolt"]) * (alive > 0.1)
    shade = np.ones(len(heat), np.float32)
    for k in range(count):
        way, run = WAYS[k], st["runs"][k]
        a, b = way[run[0] % len(way)], way[(run[0] + 1) % len(way)]
        idx, along = f.cube.route(a, b)
        was, run[1] = run[1], run[1] + step
        passed = idx[(along >= was - 0.02) & (along < run[1])]
        keep = blue if k % 2 and s.drops >= 2 else heat
        keep[passed] = 1.0
        shade[idx[np.abs(along - run[1] - 0.05) < 0.07]] = 0.0
        if run[1] >= 1:
            run[0], run[1] = run[0] + 1, 0.0

    # The snare catches it mid-leap: a slanted cut through the frame, thick enough to read from far away
    st["last"] += beats
    if (ear.snap or ear.kick and s.storm > 0.6) and st["last"] > 0.7 and busy > 0.3:
        st["last"] = 0.0
        st["marks"] += 1
        n = st["marks"]
        roll = 0.42 * n if s.storm > 0.6 else LEAN[n % len(LEAN)]
        at = (0.45 * np.sin(1.9 * n), 0.45 * np.cos(1.3 * n), 0.0)
        cut = slab(turned(f.cube.xyz, 0.0, 0.0, roll, at), 0.24) < 0
        into = blue if s.drops >= 2 and n % 2 else heat
        np.maximum(into, cut * np.where(front, 0.95, 0.5), out=into)

    # The drop: the trail closes on its owner, then goes out in the order it was drawn
    if s.drop:
        heat[:] = np.where(front, 0.75 + 1.6 * st["clock"], 0.0)

    hot = np.clip(heat, 0, 1)
    # umber, then sepia, then bone
    glow = hot[:, None]
    ramp = np.clip((glow - 0.62) / 0.33, 0, 1)
    rgb += c["umber"] * np.clip(glow * 3, 0, 1) * (1 - np.clip(glow * 1.8, 0, 1)) * 0.8
    rgb += c["sepia"] * (glow ** 1.3) * (1 - 0.6 * ramp) + c["bone"] * ramp * 0.85
    if s.drops >= 2:
        rgb += c["cyan"] * (np.clip(blue, 0, 1) ** 1.2)[:, None]
        rgb += c["bone"] * (np.clip((blue - 0.75) / 0.25, 0, 1) * 0.6)[:, None]
    rgb *= (shade * alive * (0.72 + 0.28 * max(ear.thump, ear.rumble)) * s.light)[:, None]

    # Its breath: the bass, on the front square, from the middles of the sides out to the corners
    st["pitch"] += (h.pitch - st["pitch"]) * (1 - np.exp(-beats / 0.12))
    if h.level > 0.05:
        reach = 1.30 + 0.50 * np.clip(0.60 * st["pitch"] + 0.35 * h.level, 0, 1)
        thick = 0.05 + 0.10 * h.level
        gap = np.abs(st["from_mid"] - reach)
        mark = front & (gap < thick)
        rgb[front & (gap < thick + 0.07)] *= 0.15
        level = np.clip(1.3 * h.level, 0, 1) * alive * s.hero_light
        rgb += c["bone"] * (mark * level)[:, None]
        heat[mark] = np.maximum(heat[mark], 0.6 * h.level)
