"""An astronaut lets go of things to find out which way is down.

1. Letting go: each note of the lead releases one tumbling block. It drifts away from the planet
   along one of four parallel edges, white at first, then in its own colour.
2. The ceiling: blocks that arrive stack up and hang there, hopping a little on every kick.
3. The planet: the blue limb of a huge ball cuts the frame on the side that pulls. When gravity
   changes its mind the planet swings round to another side and "up" becomes sideways.
4. All at once: on the last beat of each test everything falls together and lands on the beat, and
   the side it hits lights from its corners inwards.
The intro is one test every four bars. The first drop throws and drops the whole load every bar,
always downwards. In the second one gravity turns a quarter every bar, so the load falls round the cube.
A breakdown has no weight: the blocks only hover, and the planet sinks away.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, inside, skin

API = 1
SONG = {"title": "Defying Gravity", "artist": "Gramatik", "bpm": 100, "seconds": 275}
SWATCHES = {"suit": "#fff4e0", "visor": "#ff9a12", "earth": "#1746ff", "air": "#25d5ff",
            "flag": "#ff2a3c", "mint": "#35f0a0"}
KNOBS = {"planet": Knob(1.0, 0, 1.5), "tumble": Knob(1.0, 0, 2.5)}
PADS = {"let go": Pad("fire", "suit"), "fall": Pad("fire", "visor")}
SLOTS = 4
VERSE = ((1, 1), (0, 1), (1, 1), (2, -1), (0, -1), (1, -1), (2, 1))  # axis and which way things float
TURNS = ((1, 1), (0, 1), (1, -1), (0, -1), (1, 1), (2, 1), (1, -1), (2, -1))


def setup(cube):
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    lanes, faces = [], []
    for axis in range(3):
        b, c = [k for k in range(3) if k != axis]
        near = (np.abs(p[:, b]) > 0.86) & (np.abs(p[:, c]) > 0.86)
        lane = (p[:, b] > 0) * 1 + (p[:, c] > 0) * 2
        lanes.append([np.flatnonzero(near & (lane == k)) for k in range(4)])
        faces.append(np.minimum(1 - np.abs(p[:, b]), 1 - np.abs(p[:, c]))
                     + np.maximum(1 - np.abs(p[:, b]), 1 - np.abs(p[:, c])))
    return {"hero": Hero("lead", 380, 1100), "score": Score(), "p": p, "lanes": lanes, "faces": faces,
            "blocks": [], "clock": 0.0, "length": 16, "test": 0, "way": (1, 1), "down": np.array([0.0, -1.0, 0.0]),
            "hit": 9.0, "hit_way": (1, 1), "hit_size": 0.0, "count": 0, "wait": 0.0, "weight": 1.0, "beacon": 0}


def let_go(st, white=1.0, lane=None, start=0.06):
    lane = st["count"] * 3 % 4 if lane is None else lane  # hops across, never just round the ring
    slot = sum(b["lane"] == lane for b in st["blocks"])
    if slot >= SLOTS:
        lane = next((k for k in range(4) if sum(b["lane"] == k for b in st["blocks"]) < SLOTS), None)
        if lane is None:  # full: the note lights one that's already hanging
            st["blocks"][st["count"] % len(st["blocks"])]["white"] = white
            st["count"] += 1
            return
        slot = sum(b["lane"] == lane for b in st["blocks"])
    st["blocks"].append({"lane": lane, "slot": slot, "u": start, "from": None, "white": white,
                         "spin": st["count"] * 1.7, "tint": (st["count"] + st["count"] // 4) % 4})
    st["count"] += 1


def new_test(st, s):
    """Everything has landed: note what it hit, then choose which way things float next."""
    st["hit"], st["hit_way"] = 0.0, st["way"]
    st["hit_size"] = min(1.0, len(st["blocks"]) / 7)
    st["blocks"], st["clock"] = [], 0.0
    st["test"] += 1
    raging = s.since < 72 or s.storm > 0.75
    st["length"] = 4 if raging else 8 if s.opened > 72 and s.drive > 0.5 else 16
    if raging:
        st["way"] = (1, 1) if s.drops < 2 else TURNS[st["test"] % len(TURNS)]
        for k in range(12):  # the whole load goes up in one throw
            let_go(st, 0.5, k % 4, 0.03 + 0.19 * (2 - k // 4))
    else:
        st["way"] = VERSE[st["test"] % len(VERSE)]


def render(f, rgb):
    st, c, a, p = f.state, f.colour, f.audio, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(blocks=[], clock=0.0, hit=9.0, length=16, wait=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)

    # The clock of this test, held to the beat that's heard
    st["clock"] += beats
    if a.bpm and f.energy > 0.05:
        st["clock"] += (((a.beat - st["clock"]) + 0.5) % 1 - 0.5) * min(1.0, 4 * f.dt)
    st["hit"] += beats
    floating = s.calm > 6
    st["weight"] += ((0.0 if floating else 1.0) - st["weight"]) * (1 - np.exp(-beats / 3))
    if s.drop:
        while len(st["blocks"]) < 8:
            let_go(st)
        st["way"], st["down"] = (1, 1), np.array([0.0, -1.0, 0.0])
        new_test(st, s)
        st["way"] = (1, 1)
        st["hit_size"] = 1.5
    elif f.pad["fall"].pressed:
        st["clock"] = st["length"] - 1.0
    elif st["clock"] >= st["length"]:
        if floating:
            st["clock"] = 0.0  # nothing falls without weight
        else:
            new_test(st, s)
    left = st["length"] - st["clock"]
    falling = left < 1 and not floating
    st["wait"] += beats
    if not falling and (h.note and st["wait"] > 0.2 or f.pad["let go"].pressed or st["wait"] > 4):
        let_go(st, 1.0 if h.note else 0.3)
        st["wait"] = 0.0

    axis, sign = st["way"]
    # The planet sits where the pull comes from
    goal = np.zeros(3)
    goal[axis] = -sign
    st["down"] += (goal - st["down"]) * (1 - np.exp(-beats / 0.7))
    d = st["down"] / max(np.linalg.norm(st["down"]), 0.2)
    rise = 0.30 + 0.06 * np.sin(st["clock"] * np.pi / 8) - 0.45 * (1 - st["weight"]) + 0.05 * ear.thump
    # Its centre leans a little so the limb crosses each post at another height
    lean = np.array([0.35, 0.2, -0.45]) * (1 - np.abs(d))
    gap = ball(p - (d * (3.7 - rise) + lean).astype(np.float32), 3.0)
    # Only a thin line at first. The planet gets its body as the beat builds up, and burns in the drop
    near = min(1.0, s.opened / 64) * (0.5 + 0.5 * s.drive)
    big = min(1.0, max(0.0, 1.5 - s.since / 72)) if s.drops else 0.0
    rgb += (skin(gap, 0.05 + 0.04 * big) * (0.35 + 0.35 * near + 0.3 * big) * (0.5 + 0.5 * ear.thump) * f.knob["planet"])[:, None] * c["air"]
    rgb += (inside(gap) * (gap > -0.42) * (0.04 + 0.08 * near + 0.3 * big) * f.knob["planet"])[:, None] * c["earth"]

    # A red beacon in one corner answers the snare
    if ear.snap:
        st["beacon"] = (st["beacon"] + 3) % 8
    rgb[f.cube.corner[st["beacon"]]] += 0.5 * ear.crack * c["flag"]

    # Landing: the side they hit lights from its corners inwards, and the glow goes out behind it
    if st["hit"] < 2.5:
        ax, sg = st["hit_way"]
        floor = p[:, ax] * -sg > 0.88
        reach = 1.2 * min(1.0, st["hit"] / 0.6)
        front = st["faces"][ax]
        light = floor * np.clip((reach - front) * 12, 0, 1) * np.exp(-st["hit"] / 1.0) * min(1.0, st["hit_size"])
        rgb += light[:, None] * c["visor"]
        if st["hit_size"] > 1:  # the drop: four long tails come down after the load
            tail = 1 - min(1.0, st["hit"] / 1.6) ** 2
            for idx in st["lanes"][ax]:
                u = 0.5 + 0.5 * sg * p[idx, ax]
                rgb[idx] += (np.clip((tail - u) * 15, 0, 1) * (0.25 + 0.75 * u / max(tail, 0.05)))[:, None] * c["visor"]
    rgb *= s.light

    # The blocks: the hero, on top of everything
    tints = (c["visor"], c["mint"], c["flag"], c["air"])
    speed = 1.1 if st["length"] == 4 else 0.42
    for b in st["blocks"]:
        rest = 0.93 - 0.19 * b["slot"]
        b["white"] *= np.exp(-beats / 0.9)
        b["spin"] += beats * 1.3 * f.knob["tumble"]
        tail = 0.0
        if falling:
            if b["from"] is None:
                b["from"] = b["u"]
            q = np.clip(1 - left, 0, 1) ** 2
            u = b["from"] + (0.05 - b["from"]) * q
            tail = 0.45 * q
        else:
            b["from"] = None
            if floating:
                rest = 0.5 + 0.38 * np.sin(b["spin"] * 0.13 + 2.1 * b["slot"] + b["lane"])
            b["u"] += (rest - b["u"]) * (1 - np.exp(-beats * speed * (0.5 if floating else 1.4)))
            u = b["u"] - 0.035 * ear.thump * (b["u"] > rest - 0.08) * st["weight"]
        half = 0.05 + 0.015 * near + 0.015 * big + 0.028 * abs(np.cos(b["spin"]))  # end over end
        idx = st["lanes"][axis][b["lane"]]
        v = 0.5 + 0.5 * sign * p[idx, axis]
        body = np.clip((half - np.abs(v - u)) * 70, 0, 1)
        if tail > 0.02:
            body = np.maximum(body, (v > u) * np.clip(1 - (v - u) / tail, 0, 1) * 0.6)
        w = b["white"]
        colour = tints[b["tint"]] * (1 - w) + c["suit"] * w
        lit = (body * alive * s.hero_light)[:, None]
        rgb[idx] = rgb[idx] * (1 - body[:, None]) + lit * colour
    np.clip(rgb, 0, 1, out=rgb)
