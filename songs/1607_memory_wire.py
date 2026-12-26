"""A crumpled wire that remembers. One bent wire makes the cube, and it's memory metal: cold and crushed it is a
dull nickel tangle lying low in the frame, and warm it springs straight again.
Every snare a hand crushes it a new way, and the heat snaps it back with a twang, white where it moves fastest.
Every kick sends a pulse of heat along the wire, and the low notes light it from within. In the breakdown it lies
cold in a heap at one front corner; a warm orange breath creeps out of there and straightens it corner by corner.
At the drop the heat stays on: two wires at once, bent and back faster than anyone can ruin them.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01 - Sikdope, Interupt - Bring It Back (Spencer Ramsay Remix)", "artist": "", "bpm": 175.0, "seconds": 125}
SWATCHES = {"nickel": "#8a8f9c", "ember": "#ff2a00", "orange": "#ff7a10", "hot": "#fff0c8"}
H = 1.3
# Ways for one wire to visit all eight corners and come home. Each has three sides of the front face in it.
# Corner number = 4 if right, 2 if up, 1 if front.
LOOPS = [(1, 3, 7, 5, 4, 6, 2, 0), (3, 7, 5, 1, 0, 4, 6, 2), (7, 5, 1, 3, 2, 0, 4, 6), (5, 1, 3, 7, 6, 2, 0, 4)]


def fresh(st):
    st.update(bend=0.0, speed=0.0, kind=0, loop=0, hits=0, pulses=[], breath=0.0, warm=0.4, cold=0.0, home=0, back=9.0)


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    rng = cube.rng
    # Each crush is a smooth push: which way every light looks for the wire
    crush = []
    for _ in range(6):
        push = np.zeros_like(p)
        for _ in range(3):
            k, way, shift = rng.normal(0, 1.5, 3), rng.normal(0, 1, 3), rng.uniform(0, 6.28)
            push += np.sin(p @ k.astype(np.float32) + shift)[:, None] * way.astype(np.float32)
        crush.append((push * 0.36 / np.sqrt(np.square(push).mean())).astype(np.float32))
    # Along each loop: how far round every light is (0-8) and whether it's on the wire
    place = np.full((len(LOOPS), cube.n), -1.0, np.float32)
    for j, loop in enumerate(LOOPS):
        for i in range(8):
            idx, t = cube.route(loop[i], loop[(i + 1) % 8])
            place[j, idx] = i + t
    corners = np.asarray(cube.corner_xyz)
    st = {"hero": Hero("stab", 300, 2000), "score": Score(), "p": p, "crush": crush, "place": place,
          "near": [np.linalg.norm(p - corners[i], axis=1).astype(np.float32) for i in (1, 5)],
          "front": np.where(p[:, 2] > 0, 1.0, 0.7).astype(np.float32),
          "knot": (np.sin(7 * p[:, 0] + 4 * p[:, 1]) + np.sin(6 * p[:, 1] - 5 * p[:, 2] + 2)
                   + np.sin(5 * p[:, 2] + 6 * p[:, 0] + 4)).astype(np.float32)}
    fresh(st)
    return st


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        fresh(st)
    p = st["p"]
    db = min(f.dt / s.span, 0.2)
    ease = lambda b: 1 - np.exp(-db / b)
    storm = s.storm if s.drops else 0.0

    # The hand: each snare crushes it a new way, and it twangs back
    if s.ear.snap and s.drive > 0.3 or s.drop:
        st["kind"] = (st["kind"] + 1) % len(st["crush"])
        st["hits"] += 1
        st["bend"], st["speed"] = 1.0 + 0.35 * storm, 0.0
        if st["hits"] % 4 == 0 or s.drop:
            st["loop"] = (st["loop"] + 1) % len(LOOPS)
    left = db
    while left > 1e-6:                              # a stiff spring, in small steps
        d = min(left, 0.04)
        st["speed"] += (-22.0 * st["bend"] - 3.2 * st["speed"]) * d
        st["bend"] += st["speed"] * d
        left -= d
    bend = float(np.clip(st["bend"], -1.4, 1.4))

    # Cold in the breakdown, with a warm breath creeping out of one front corner
    asleep = s.calm > 5 and s.since > 8
    if asleep and st["cold"] < 0.05:
        st["breath"], st["home"] = 0.0, 1 - st["home"]
    st["cold"] += (asleep - st["cold"]) * ease(1.5 if asleep else 0.1)
    cold = st["cold"]
    if cold > 0.5:
        st["breath"] = (st["breath"] + db * (0.055 + 0.05 * h.level)) % 5.6
    if s.ear.kick and s.drive > 0.3:
        st["pulses"] = (st["pulses"] + [0.0])[-3:]
    st["pulses"] = [v + 2.6 * db for v in st["pulses"] if v < 8]
    st["warm"] += (0.3 + 0.7 * h.level - st["warm"]) * ease(0.15)

    if cold < 0.98:
        # Look for the wire where the crush has moved it to
        look = p + st["crush"][st["kind"]] * bend
        size = np.sort(np.abs(look), axis=1)        # an edge is where two of the three are at the side
        off = np.maximum(np.abs(size[:, 1] - 1.22), np.abs(size[:, 2] - 1.22))
        wire = np.clip(2.0 - off / (0.10 + 0.03 * storm), 0, 1)
        where = st["place"][st["loop"]]
        on = where >= 0
        heat = np.zeros(len(p), np.float32)
        for v in st["pulses"]:
            for start in (0.0, 4.0):                # two pulses, half a loop apart
                behind = (v + start - where) % 8
                heat = np.maximum(heat, np.clip(1 - behind / 1.7, 0, 1))
        moving = min(1.0, abs(st["speed"]) / 4.5)
        base = 0.17 + 0.16 * st["warm"]
        glow = wire * on * (base + 0.75 * heat)
        paint = c["orange"] * glow[:, None]
        paint += (c["hot"] - c["orange"]) * (wire * on * np.clip(heat - 0.72, 0, 1) * 3)[:, None]
        # Where the crush has thrown it, loose wire shows too, white hot while it's moving
        strain = np.linalg.norm(st["crush"][st["kind"]], axis=1) * abs(bend)
        thrown = np.clip(1.5 - np.abs(strain - 0.32) / 0.09, 0, 1) * moving
        paint += c["hot"] * (0.9 * thrown)[:, None]
        # The second wire of the drop: the sides the first one leaves out
        if storm > 0.05:
            other = st["place"][(st["loop"] + 2) % len(LOOPS)] >= 0
            paint += c["ember"] * (storm * wire * (other & ~on) * (0.25 + 0.75 * s.ear.thump))[:, None]
        else:
            paint += c["nickel"] * (wire * ~on * 0.10)[:, None]
        rgb += paint * (st["front"] * (1 - cold))[:, None]
    if cold > 0.02:
        far = st["near"][st["home"]]
        reach = st["breath"]
        heap = (np.abs(st["knot"]) < 0.75) & (far < 2.3) & (far > reach)
        lie = c["nickel"] * (heap * (0.34 - 0.08 * far))[:, None]
        straight = np.sort(np.abs(p), axis=1)[:, 1] > 1.02
        warm = (far <= reach) & straight
        edge = np.clip(1 - (reach - far) / 0.9, 0, 1) * warm
        lie += c["ember"] * (warm * (0.14 + 0.18 * h.level))[:, None] + c["orange"] * (0.8 * edge)[:, None]
        lie += c["hot"] * (0.8 * np.clip(1 - np.abs(far - reach) / 0.12, 0, 1))[:, None]
        rgb += lie * (cold * st["front"])[:, None]
    rgb *= max(s.light, 0.25 * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
