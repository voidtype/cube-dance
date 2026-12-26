"""A block of soap and a very sharp knife. A dense pistachio slab, scored into neat cubes, sits against the
front of the cube. Each note of the riff brings the steel blade down on the next rank: four cubes go one after
another, tick tick tick tick, tip off and drop, and show raspberry underneath. When the slab is all cut, a
fresh one slides up from below.

The drop shaves the lot. One long blade goes from top to bottom in a bar, small cubes pour off its edge in
step, and the face behind it is flawless, with no lines in it at all. Then the blade comes back every two bars:
down, across, or two at once closing on the middle. After the second drop the soap is raspberry outside and
pistachio inside.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Satisfaction (fkd grid)", "artist": "Benny Benassi, The Biz", "bpm": 130, "seconds": 191}
SWATCHES = {"pistachio": "#8fe03a", "raspberry": "#f0104e", "steel": "#dcecff"}
IN, SIDE = 0.88, 8         # the middle of the truss, and cubes along an edge between its corners
WHOLE = 99.0


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > 0.72)
    x, y = g.x[front].astype(np.float32), g.y[front].astype(np.float32)
    post, beam = np.abs(x) > 0.74, np.abs(y) > 0.74
    mx = np.where(post, np.sign(x) * IN, x).astype(np.float32)
    my = np.where(beam, np.sign(y) * IN, y).astype(np.float32)
    # Cut the frame into cubes: a corner is one, an edge between corners is eight
    fx, fy = (np.clip((v + 0.74) / 1.48 * SIDE, 0, SIDE - 0.001) for v in (x, y))
    col = np.where(post, np.where(x < 0, 0, SIDE + 1), fx.astype(int) + 1)
    row = np.where(beam, np.where(y < 0, 0, SIDE + 1), fy.astype(int) + 1)
    names, cell = np.unique(row * 100 + col, return_inverse=True)
    n = len(names)
    cx = np.array([mx[cell == i].mean() for i in range(n)])
    cy = np.array([my[cell == i].mean() for i in range(n)])
    # The dark lines scored between them
    along = np.where(post & beam, 0.5, np.where(post, fy % 1, fx % 1))
    block = (np.abs(along - 0.5) < 0.36).astype(np.float32)
    down = np.lexsort((cx, -np.round(cy, 1)))
    over = np.lexsort((-cy, np.round(cx, 1)))
    lane = np.floor((mx + 1) * 9).astype(int) % 18
    deep = np.flatnonzero((np.abs(g.z) <= 0.72) & (np.abs(g.x) > 0.7) & (np.abs(g.y) > 0.7))
    dz = (g.z[deep] + 0.72) / 1.44 * SIDE
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": g, "front": front, "x": x, "y": y,
            "mx": mx, "my": my, "cell": cell.reshape(-1), "n": n, "cx": cx, "cy": cy, "along": along.astype(np.float32),
            "block": block, "down": down, "over": over, "off": cube.rng.random(18)[lane].astype(np.float32),
            "deep": deep, "row": np.floor(dz).astype(int), "gap": np.abs(dz % 1 - 0.5) < 0.36, "dtop": g.y[deep] > 0,
            "age": np.full(n, WHOLE), "wait": np.full(n, WHOLE), "smooth": np.zeros(n), "next": 0, "done": 0.0,
            "fresh": WHOLE, "falls": [], "shave": WHOLE, "shaves": 0, "beat": 0, "pour": 0.0, "idle": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    age, wait, n = st["age"], st["wait"], st["n"]
    if f.discontinuity:
        age[:], wait[:], st["smooth"][:] = WHOLE, WHOLE, 0
        st["falls"].clear()
        st.update(next=0, done=0.0, fresh=WHOLE, shave=WHOLE)
    way = 0 if f.freeze else 1
    alive = min(1.0, 4 * f.energy)
    storm = s.drops > 0 and s.storm > 0.45
    swap = s.drops >= 2
    skin, core = (c["raspberry"], c["pistachio"]) if swap else (c["pistachio"], c["raspberry"])
    cell, cx, cy = st["cell"], st["cx"], st["cy"]
    scene = s.scene % 3 if storm else 0

    # --- the long pass: at the drop, then every two bars ------------------------------------
    st["shave"] = min(WHOLE, st["shave"] + way * beats)
    if ear.beat:
        st["beat"] += 1
    if s.drop:
        st["beat"] = 0
    if s.drop or storm and ear.beat and st["beat"] % 8 == 0 and st["shave"] > 6:
        st["shave"] = 0.0
        st["falls"].clear()
        wait[:] = WHOLE
    shaving = st["shave"] < 4.4
    if scene == 1:
        reach, creach = (st["mx"] + 1) / 2, (cx + 1) / 2        # across
    elif scene == 2:
        reach, creach = 1 - np.abs(st["my"]), 1 - np.abs(cy)    # two, closing on the middle
    else:
        reach, creach = (1 - st["my"]) / 2, (1 - cy) / 2        # down
    edge = st["shave"] / 4 * 1.08
    if shaving:
        cut = creach < edge
        st["smooth"][cut] = 1.0
        age[cut] = WHOLE
        st["next"], st["done"], st["fresh"] = 0, 0.0, WHOLE

    # --- the riff: each note cuts the next rank, one cube after another -------------------------
    if h.note and st["fresh"] >= 3 and not (shaving and storm):
        order = st["over"] if scene == 1 else st["down"]
        rank = order[st["next"]:st["next"] + 4]
        wait[rank] = np.arange(len(rank)) * 0.25
        st["next"] += 4
        st["idle"] = 0.0
    # "Just touch it": when the riff rests, one cube at a time goes, unhurried
    st["idle"] += way * beats
    if st["idle"] > 3 and f.energy > 0.05 and st["fresh"] >= 3 and not storm and st["next"] < n:
        wait[st["down"][st["next"]]] = 0.0
        st["next"] += 1
        st["idle"] = 1.0
    wait[wait < WHOLE] -= way * beats
    for i in np.flatnonzero(wait <= 0):
        wait[i], age[i], st["smooth"][i] = WHOLE, 0.0, 0.0
        st["falls"] = st["falls"][-7:] + [[0.0, cx[i], cy[i]]]
    cutting = age < WHOLE
    age[cutting] = np.minimum(age[cutting] + way * beats, WHOLE - 1)
    if st["next"] >= n:
        st["done"] += way * beats
        if st["done"] > 2 and st["fresh"] >= 3:
            st["next"], st["done"], st["fresh"] = 0, 0.0, 0.0
    if st["fresh"] < 3:       # a new slab slides up from below
        st["fresh"] += way * beats
        back = (cy + 1) / 2 < st["fresh"] / 2
        age[back], st["smooth"][back] = WHOLE, 0.0

    # --- the slab ----------------------------------------------------------------------------
    whole = age >= WHOLE
    press = 0.5 + 0.5 * ear.thump * s.drive
    solid = np.where(st["smooth"] > 0, 1.0, st["block"].dtype.type(0))[cell]
    shape = np.maximum(st["block"], solid)
    base = (0.34 if storm else 0.24 + 0.10 * s.drive) + 0.22 * press
    glow = np.where(whole, base, 0.0)
    under = np.where(whole, 0.0, 0.22 + 1.0 * np.exp(-np.minimum(age, 50) / 1.1))
    if storm:     # just shaved is brightest, and it dulls until the blade is back
        behind = np.clip(1 - (st["shave"] / 4 - creach) / 1.0, 0, 1) * (creach < edge)
        glow = glow * np.where(st["smooth"] > 0, 0.45 + 1.5 * behind, 0.55)
    part = skin * (glow[cell] * shape * s.light)[:, None]
    part += core * (under[cell] * st["block"] * s.hero_light)[:, None]

    # cubes that have been cut off fall in front of what's below them
    for one in st["falls"]:
        one[0] += way * beats
        t = one[0]
        y = max(-IN, one[2] - 0.16 * t - 0.75 * t * t)
        if t < 0.12:
            continue
        k = np.flatnonzero((np.abs(st["mx"] - one[1]) < 0.085) & (np.abs(st["my"] - y) < 0.085))
        part[k] = skin * (1.1 * s.light) + c["steel"] * 0.12
    st["falls"] = [q for q in st["falls"] if q[0] < 2.0]

    # the blade goes through each cube as it's cut
    fresh = age[cell]
    k = np.flatnonzero(fresh < 0.4)
    if len(k):
        gone = fresh[k] / 0.25
        blade = np.abs(st["along"][k] - gone) < 0.22
        blade |= (np.abs(st["along"][k] - 0.5) < 0.01) & (gone < 0.6)     # a corner is one flash
        part[k] = np.where(blade[:, None], c["steel"] * (1.25 * s.hero_light), part[k])

    if shaving:
        gap = reach - edge
        st["pour"] += way * beats * 0.95
        fall = (st["my"] * 1.1 + st["pour"] * 1.6 + np.floor(st["off"] * 4) / 4) % 0.5
        crumbs = (fall < 0.17) & (gap > 0) & (gap < 0.55)
        ahead = np.where(gap > 0, 0.30, 1.0)
        part *= ahead[:, None]
        tone = np.where((st["off"] < 0.45)[:, None], core, skin)
        part += tone * (crumbs * np.clip(1.3 - 1.6 * gap, 0, 1) * 1.1)[:, None]
        steel = np.clip((0.055 - np.abs(gap)) * 50, 0, 1)[:, None]
        part = part * (1 - steel) + c["steel"] * (1.35 * steel)
    rgb[st["front"]] += part * alive

    # --- the four long edges: cubes on a belt, coming to the front a step a beat -----------------
    if storm:
        belt = ((st["row"] - st["beat"]) % 4 == 0) & st["gap"]
        tone = np.where(st["dtop"][:, None], skin, core)
        rgb[st["deep"]] += tone * (belt * (0.35 + 0.65 * ear.thump) * s.light * alive)[:, None]
