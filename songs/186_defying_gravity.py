"""An astronaut lets go of things to find out which way is down.

1. Letting go: each note of the lead shoots one tumbling block off the planet on a white streak,
   along one of four parallel edges. Then it takes the colour of its pitch,
   and the newest ones stand on a solid column of that colour.
2. The ceiling: blocks that arrive stack up and hang there, hopping a little on every kick.
3. The planet: the blue limb of a huge ball cuts the frame on the side that pulls. When gravity
   changes its mind the planet swings round to another side and "up" becomes sideways.
   It has a day and a night side, and the hard line between them creeps round.
4. All at once: on the last beat of each test everything falls together and lands on the beat, and
   the side it hits lights from its corners inwards. A shock wave leaves the crater, a growing
   ball that's only seen where it cuts the frame.
5. The moon: a small pale ball that comes after the first drop. Where it passes in front of the
   planet the overlap is red, and the rest of the planet dims behind it.
The intro is one test every four bars on two edges only. The first drop lands on the ground, and the
load goes up and down every bar, later up and down by turns. In the second drop everything falls up:
the ceiling is hit, then gravity turns a quarter every bar, so the load falls round the cube.
A breakdown has no weight: the blocks only hover, the planet sinks away and the moon is alone.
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
            "hit": 9.0, "hit_way": (1, 1), "hit_size": 0.0, "crater": np.zeros(3, np.float32), "landings": 0,
            "orbit": 0.0, "moon": 0.0, "few": True, "count": 0, "wait": 0.0, "weight": 1.0, "beacon": 0}


def paint(rgb, amount, colour, cover=False):
    """Add light only where there is some. With cover it hides what's behind it."""
    k = np.flatnonzero(amount > 0.004)
    if len(k):
        v = amount[k, None].astype(np.float32)
        rgb[k] = (rgb[k] * (1 - v) if cover else rgb[k]) + v * colour


def let_go(st, white=1.0, lane=None, start=0.06, tint=None):
    if lane is None:  # hops across, never just round the ring. The first tests only use two edges
        lane = (0, 3)[st["count"] % 2] if st["few"] else st["count"] * 3 % 4
    tint = (st["count"] + st["count"] // 4) % 4 if tint is None else tint
    slot = sum(b["lane"] == lane for b in st["blocks"])
    if slot >= SLOTS:
        lane = next((k for k in ((0, 3) if st["few"] else range(4)) if sum(b["lane"] == k for b in st["blocks"]) < SLOTS), None)
        if lane is None:  # full: the note knocks one that's already hanging
            b = st["blocks"][st["count"] * 3 % len(st["blocks"])]
            b["white"], b["u"], b["tint"] = white, b["u"] - 0.12 * white, tint
            st["count"] += 1
            return
        slot = sum(b["lane"] == lane for b in st["blocks"])
    st["blocks"].append({"lane": lane, "slot": slot, "u": start, "from": None, "white": white,
                         "spin": st["count"] * 1.7, "tint": tint, "trail": 0.0})
    st["count"] += 1


def new_test(st, s):
    """Everything has landed: note what it hit, then choose which way things float next."""
    st["hit"], st["hit_way"] = 0.0, st["way"]
    st["hit_size"] = min(1.0, len(st["blocks"]) / 7)
    st["blocks"], st["clock"] = [], 0.0
    st["test"] += 1
    st["landings"] += 1
    axis, sign = st["way"]
    crater = np.roll(np.array([0.0, 0.75, -0.6]) * (1 if st["landings"] % 2 else -1), axis)  # off centre, a new place each time
    crater[axis] = -sign
    st["crater"] = crater.astype(np.float32)
    raging = s.since < 72 or s.storm > 0.75
    st["length"] = 4 if raging else 8 if s.opened > 72 and s.drive > 0.5 else 16
    if raging:
        if s.drops > 1:
            st["way"] = TURNS[st["test"] % len(TURNS)]
        else:  # down for four bars, then down and up by turns
            st["way"] = (1, 1 if s.since < 15 or st["test"] % 2 else -1)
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
    st["few"] = not s.drops and s.opened < 40
    if s.drop:
        up = -1 if s.drops % 2 == 0 else 1  # the second time everything falls up
        while len(st["blocks"]) < 8:
            let_go(st)
        st["way"], st["down"] = (1, up), np.array([0.0, -up, 0.0])
        new_test(st, s)
        st["way"] = (1, up)
        st["hit_size"] = 1.5
    elif f.pad["fall"].pressed and floating:  # no weight to wait for: it lands at once
        new_test(st, s)
        st["hit_size"] = max(0.6, st["hit_size"])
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
        let_go(st, 1.0 if h.note else 0.3, tint=min(3, int(4 * h.pitch)) if h.note else None)
        st["wait"] = 0.0
    elif falling and f.pad["let go"].pressed:  # too late to let go: the whole load flares white as it falls
        for b in st["blocks"]:
            b["white"] = 1.0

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
    st["orbit"] += beats * np.pi / 16
    o = st["orbit"]
    ground = inside(gap) * (gap > -0.42)
    # Day and night: a flat cut through the planet that creeps round
    b1, b2 = [k for k in range(3) if k != int(np.abs(d).argmax())]
    day = np.clip((p[:, b1] * np.cos(o / 2) + p[:, b2] * np.sin(o / 2)) * 25 + 0.5, 0, 1)
    ground *= (0.06 + 0.12 * near + 0.36 * big) + day * (0.02 + 0.24 * near + 0.35 * big)
    limb = skin(gap, 0.05 + 0.04 * big) * (0.35 + 0.35 * near + 0.3 * big) * (0.5 + 0.5 * ear.thump)
    # The moon, once something has fallen, and alone when there's no weight
    st["moon"] += ((1.0 if floating or s.drops and s.since > 32 else 0.0) - st["moon"]) * (1 - np.exp(-beats / 2))
    if s.drop:
        st["moon"] = 0.0
    if st["moon"] > 0.02:
        m = ball(p - np.array([1.05 * np.cos(o), 0.95 * np.sin(o * 0.75 + 0.6), 1.05 * np.sin(o)], np.float32), 0.72)
        disc = inside(m) * st["moon"]
        both = disc * (gap < 0) * (gap > -0.42) * st["weight"]
        ground *= 1 - disc
        limb *= 1 - disc
        paint(rgb, both * (0.55 + 0.35 * ear.thump), c["flag"])
        paint(rgb, skin(m, 0.10) * st["moon"] * 0.8, c["suit"])
        paint(rgb, disc * 0.45 * (1 - st["weight"]), c["suit"])  # a full, solid moon when it's alone
    paint(rgb, limb * f.knob["planet"], c["air"])
    paint(rgb, ground * f.knob["planet"], c["earth"])

    # A red beacon in one corner answers the snare
    if ear.snap:
        st["beacon"] = (st["beacon"] + 3) % 8
    rgb[f.cube.corner[st["beacon"]]] += 0.5 * ear.crack * c["flag"]

    # Landing: the side they hit lights from its corners inwards, then draws back into them
    if st["hit"] < 3.5:
        ax, sg = st["hit_way"]
        drop, t = st["hit_size"] > 1, st["hit"]
        size = min(1.0, st["hit_size"])
        turn = s.drops > 1 and st["landings"] % 2  # the second time round every other one is red
        burn = c["flag"] if turn and not drop else c["visor"]
        floor = p[:, ax] * -sg > (0.70 if drop else 0.88)  # a drop burns the whole depth of the truss
        if drop:  # all at once, white hot for a moment
            light = floor * np.clip((1.25 - max(0.0, t - 0.8) / 1.6 - st["faces"][ax]) * 12, 0, 1)
            burn = burn + (c["suit"] - burn) * np.exp(-t / 0.35)
        else:
            reach = 1.2 * min(1.0, t / 0.45, max(0.0, 2.4 - t) / 1.6)
            light = floor * np.clip((reach - st["faces"][ax]) * 12, 0, 1) * (0.9 - 0.15 * t) * size
        paint(rgb, light, burn, cover=True)
        if drop:  # four long tails of different lengths come down after the load
            for k, idx in enumerate(st["lanes"][ax]):
                tail = (1.0, 0.7, 0.55, 0.85)[k] * (1 - min(1.0, t / 2.2) ** 2)
                u = 0.5 + 0.5 * sg * p[idx, ax]
                rgb[idx] += (np.clip((tail - u) * 40, 0, 1) * (0.35 + 0.65 * u / max(tail, 0.05)))[:, None] * burn
        # The shock wave: a growing ball, seen only where it cuts the frame
        wave = skin(ball(p - st["crater"], 0.2 + 1.15 * t), 0.17 if drop else 0.10)
        wave *= size * (1.0 if drop else 0.75) * min(1.0, 3.5 - t)
        paint(rgb, wave, c["flag"] if drop and sg < 0 else c["air"], cover=True)
    rgb *= s.light

    # The blocks: the hero, on top of everything
    tints = (c["visor"], c["mint"], c["flag"], c["air"])
    speed = 1.1 if st["length"] == 4 else 0.42
    # The newest blocks stand on a solid column of their colour, all the way down to the planet
    tall = 0 if falling or floating or st["length"] == 4 else 1 if st["few"] else 2
    for i, b in enumerate(st["blocks"]):
        new = i >= len(st["blocks"]) - tall
        b["trail"] += (new - b["trail"]) * (1 - np.exp(-beats / (0.25 if new else 0.9)))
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
        streak = 0.5 * b["white"] if b["white"] > 0.12 and not falling and not floating else 0.0  # a note leaves on a white streak
        half = 0.05 + 0.015 * near + 0.015 * big + 0.028 * abs(np.cos(b["spin"]))  # end over end
        idx = st["lanes"][axis][b["lane"]]
        v = 0.5 + 0.5 * sign * p[idx, axis]
        body = np.clip((half - np.abs(v - u)) * 70, 0, 1)
        if tail > 0.02:
            body = np.maximum(body, (v > u) * np.clip(1 - (v - u) / tail, 0, 1) * 0.6)
        if streak:
            body = np.maximum(body, (v < u) * np.clip((v - u + streak) * 40, 0, 1) * 0.55 * b["white"])
        if b["trail"] > 0.02:
            body = np.maximum(body, np.clip((u - v) * 40, 0, 1) * 0.8 * b["trail"])
        w = b["white"]
        colour = tints[b["tint"]] * (1 - w) + c["suit"] * w
        lit = (body * alive * s.hero_light)[:, None]
        rgb[idx] = rgb[idx] * (1 - body[:, None]) + lit * colour
    np.clip(rgb, 0, 1, out=rgb)
