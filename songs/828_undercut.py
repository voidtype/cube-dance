"""A sandstone cliff losing to the sea. The frame starts as hard ochre blocks of rock. Every kick bites blocks out
from below, and each bass gust blows the loose grains sideways through the gaps. The tide climbs into the hole, and
after eight bars only stumps hang on at the top. On the snare a slab shears off an upper corner at the front, drops
down its post and bursts into teal spray at the bottom. The drop takes both front corners at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Erosion - The Upbeats VIP", "artist": "The Upbeats/Culture Shock", "bpm": 174.0, "seconds": 226}
SWATCHES = {"ochre": "#e87818", "rust": "#a82c08", "pale": "#ffd890", "teal": "#00c8b4", "foam": "#d0fff4", "deep": "#003c78"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    rng = cube.rng
    # Blocks of rock, each with its own hardness and shade
    cell = ((x + 1.001) * 2.8).astype(int) * 144 + ((y + 1.001) * 2.8).astype(int) * 12 + ((z + 1.001) * 2.8).astype(int)
    hard = rng.random(12 * 144 + 200).astype(np.float32)[cell]
    shade = rng.random(12 * 144 + 200).astype(np.float32)[cell]
    height = (y + 1) / 2
    # The order they go in: low ones first, soft ones first. 0 to 1, evenly spread.
    order = 0.62 * height + 0.38 * hard
    order = (np.argsort(np.argsort(order, kind="stable"), kind="stable") / cube.n).astype(np.float32)
    posts = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        posts.append(((np.abs(x - sx) < 0.28) & (np.abs(z - sz) < 0.28),
                      np.sqrt((x - sx) ** 2 + (y + 1) ** 2 + (z - sz) ** 2).astype(np.float32),
                      np.sqrt((x - sx) ** 2 + (y - 1) ** 2 + (z - sz) ** 2).astype(np.float32)))
    along = np.where(np.abs(x) < np.abs(z), x * np.sign(z), -z * np.sign(x)).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "x": x, "y": y, "z": z, "order": order, "shade": shade,
            "posts": posts, "clump": rng.random(5000).astype(np.float32)[((x + 1) * 9).astype(int) + 19 * ((y + 1) * 9).astype(int) + 361 * (((z + 1) * 6).astype(int))], "along": along, "front": z > 0.7, "worn": 0.12, "bite": 0.0, "wind": 0.0, "way": 1.0,
            "clock": 0.0, "vote": 0.0, "slabs": [], "spray": [], "which": 0, "gone": np.zeros(4), "scene": 0,
            "tide": 0.0, "swell": 0.0, "loud": False, "quiet": 1.0, "cut": -1}


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount > 0.004)
    if len(lit):
        rgb[lit] += amount[lit].astype(np.float32)[:, None] * tone


def block(gap, half):
    return np.clip((half - np.abs(gap)) / 0.03 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, order = st["x"], st["y"], st["z"], st["order"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["slabs"].clear(), st["spray"].clear()
        st["gone"][:] = 0
        st.update(worn=0.12, clock=0.0, vote=0.0, quiet=1.0, cut=-1)
    st["loud"] = s.drive > (0.45 if st["loud"] else 0.65)
    loud = st["loud"] and (s.opened >= 32 or s.drops > 0)

    # --- time. A slab has to land on the snare
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if ear.snap and abs(st["clock"] - round(st["clock"])) < 0.2:
        st["vote"] = 0.9 * st["vote"] + (1 if round(st["clock"]) % 2 else -1)
        if st["vote"] < -3:
            st["clock"], st["vote"] = st["clock"] + 1, 0.0
    hush = 0.22 if s.togo < 12 else 1.0
    st["quiet"] += (hush - st["quiet"]) * (1 - np.exp(-beats / (0.1 if s.since < 2 else 1.0)))
    world = st["quiet"] * s.light * alive

    # --- wear. Kicks bite; a new face of rock stands there every eight bars
    if s.scene != st["scene"] or s.drop:
        st["scene"] = s.scene
        if loud:
            st["worn"] = 0.22
            st["gone"][:] = 0
    if ear.kick:
        st["bite"] = 1.0
    st["bite"] *= np.exp(-beats / 0.45)
    goal = 0.74 if loud else 0.62 if s.drops == 0 else 0.80
    st["worn"] += beats * (goal - st["worn"]) / (18.0 if loud else 40.0)
    worn = st["worn"] + 0.05 * st["bite"]
    st["gone"] *= np.exp(-beats / 2.5)

    # --- the rock
    stands = order > worn
    here = np.ones_like(y)
    for i, (_, _, top) in enumerate(st["posts"]):  # a hole where a slab has come away
        if st["gone"][i] > 0.15:
            here *= top > 0.75 * min(1.0, st["gone"][i])
    strong = (0.45 + 0.40 * st["shade"]) * (0.75 + 0.5 * st["bite"] * loud)
    away = np.where(st["front"], 1.0, np.where(z < -0.7, 0.1, 0.8 if loud else 0.2))
    rock = stands * here * strong * away * world
    add(rgb, rock * (st["shade"] > 0.5), c["ochre"])
    add(rgb, rock * (st["shade"] <= 0.5), c["rust"])
    rim = stands & (order < worn + 0.05 + 0.07 * st["bite"])  # the blocks about to go
    add(rgb, rim * here * (0.35 + 0.75 * st["bite"]) * away * world, c["pale"])

    # --- the gust: grains stream sideways through what's been eaten
    if h.note:
        st["way"] = -st["way"]
    st["wind"] += beats * st["way"] * (0.25 + 1.6 * h.level)
    lane = np.floor((y + 1) * 9)
    grain = (st["along"] * 1.3 - st["wind"] * (0.8 + 0.4 * (lane % 3)) + lane * 0.37) % 1.0
    long = 0.06 + 0.22 * h.level
    blown = (grain < long) & ~stands
    add(rgb, blown * h.level * (1.0 if loud else 0.55) * away * world, c["ochre"])

    # --- the tide
    st["swell"] += beats
    st["tide"] += ((0.42 * worn if loud else 0.18) - st["tide"]) * (1 - np.exp(-beats / 4))
    level = -1 + 1.15 * st["tide"] + 0.10 * np.sin(2.6 * x + 0.8 * st["swell"]) + 0.08 * np.sin(3.4 * z - 0.55 * st["swell"])
    level = level + 0.25 * ear.thump * loud
    depth = level - y
    sea = np.clip(depth / 0.04, 0, 1)
    add(rgb, sea * (0.25 + 0.35 * ear.rumble) * away * world, c["deep"])
    add(rgb, block(depth - 0.05, 0.07) * (0.45 + 0.55 * ear.thump) * away * world, c["teal"])

    # --- slabs. One lets go a beat and a half before each snare it lands on
    clock = st["clock"]
    land = 2 * int(np.floor((clock + 0.5) / 2)) + 1  # the next odd beat
    due = land - clock
    if s.drop:
        st["slabs"].clear()
        st["spray"] = [[0.0, 0, 1.5], [0.0, 1, 1.5]]
        st["gone"][:2] = 1.3
        st["clock"], st["cut"] = 0.0, 1
    elif 0 < due <= 1.4 and st["cut"] != land:
        st["cut"] = land
        often = 1 if loud else 4
        if (land // 2) % often == 0 and (loud or s.calm > 4 or s.opened):
            st["which"] += 1
            i = st["which"] % 2  # the two front posts take turns
            st["slabs"].append([0.0, due, i, 1.0])
            if loud:
                st["slabs"].append([0.0, due, 3 - i, 0.6])  # and the far post across from it
            st["gone"][i] = 1.0
    light = s.hero_light * alive * max(st["quiet"], 0.4)
    still = []
    for slab in st["slabs"]:
        slab[0] += beats
        fall = slab[0] / slab[1]
        if fall >= 1:
            st["spray"].append([0.0, slab[2], slab[3] * (1.0 if loud else 0.6)])
            continue
        still.append(slab)
        middle = 0.72 - 1.5 * fall ** 2.2
        near = st["posts"][slab[2]][0]
        add(rgb, near * block(y - middle, 0.34) * slab[3] * light, c["pale"])
        add(rgb, near * np.clip((y - middle) / 1.0, 0, 1) * (y - middle < 0.9) * 0.35 * slab[3] * light, c["rust"])
    st["slabs"] = still
    # Where one lands, spray is thrown up and out along all three edges, then falls back
    wet = []
    for one in st["spray"][-6:]:
        one[0] += beats
        k = one[0] / (0.6 + 0.7 * one[2])
        if k > 1.6:
            continue
        wet.append(one)
        gap = st["posts"][one[1]][1]
        reach = (0.35 + 0.85 * one[2]) * np.sin(np.pi * min(k, 1.6) / 1.6) ** 0.6
        drops = (st["clump"] > 0.35 + 0.6 * gap / max(reach, 0.1)) | (gap > reach - 0.16)
        body = (gap < reach) * drops * np.clip(1.5 - k, 0, 1) * min(1.2, 0.4 + one[2])
        add(rgb, body * light, c["teal"])
        add(rgb, block(gap - reach, 0.10) * np.clip(1.3 - k, 0, 1) * light, c["foam"])
    st["spray"] = wet
