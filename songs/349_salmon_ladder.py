"""Salmon going home, for a song about what you'd do for love.

White water pours over the top rail and down the posts into a pool along the bottom. Rose-silver fish
leap up against it: one side on the kick, the other on the snare, from ledge to ledge, and some are
washed back down with a splash. The singer is the big golden-rose fish. Each phrase throws it up a front
post and it hangs in the air for as long as the note is held. Before a chorus the falls run dry and it
hangs there alone; on the drop it clears the lip, flies right across the top of the front and dives
down the far side. Then the shoal changes how it travels every eight bars: leaping, stepping up a
ladder together, or streaming round the front in one long run. With no drums, eggs glow in the gravel.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "What You Won't Do for Love", "artist": "L-Side/Makoto/Frank H. Carter III.", "bpm": 172.0, "seconds": 233}
SWATCHES = {"river": "#0a5f8c", "foam": "#dff4ff", "rose": "#ff3f6c", "gold": "#ffb060", "egg": "#ff4a30"}
KNOBS = {"flow": Knob(1.0, 0.2, 2.0), "shoal": Knob(1.0, 0.2, 1.4)}
PADS = {"leap": Pad("fire", "gold"), "splash": Pad("fire", "foam")}
FISH = 12  # three to each corner post, the front ones brightest


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # The way home: 0 the middle of the pool, 1 the foot of a post, 3 the lip, 4 the middle of the top
    side = np.abs(x)
    wide = at.corner | (np.minimum(side, np.abs(y)) < np.abs(z))  # not the rails that run back
    way = np.where(at.post, 2 + y, np.where(y < 0, side, 4 - side))
    way = np.where(at.corner, np.where(y < 0, 1 + side + y, 3 + y - side), way)
    way = np.where(wide, way, np.where(y > 0, 3.0 + 0.3 * (1 - np.abs(z)), 0.7 + 0.3 * np.abs(z))).astype(np.float32)
    lanes = [np.flatnonzero(wide & ((x >= 0) == right) & ((z >= 0) == front))
             for front in (True, False) for right in (False, True)]
    return {
        "hero": Hero("voice", 300, 1200), "score": Score(fade=False), "x": x, "y": y, "z": z,
        "mine": [way[k] for k in lanes], "bank": (0.31 * (x >= 0) + 0.17 * (z >= 0)).astype(np.float32),
        "way": way, "wide": wide, "lanes": lanes, "strand": at.lane.astype(np.float32),
        "front": (0.40 + 0.60 * np.clip(z * 4 + 0.5, 0, 1)).astype(np.float32),
        "lane": np.arange(FISH) % 4, "q": rng.random(FISH) * 2.6, "v": np.zeros(FISH), "rest": np.ones(FISH, bool),
        "ledge": np.zeros(FISH), "size": 0.24 + 0.08 * rng.random(FISH), "luck": rng.random(FISH), "washed": np.zeros(FISH, bool),
        "splash": np.zeros(4), "flow": 0.0, "big": [0, 0.6, 0.0], "arc": 99.0, "from": -1.0, "flood": 0.0,
        "pool": 0.0, "dry": 0.0, "side": 0, "eggs": 0.0, "count": 0,
    }


def leap(s, who, high, rng):
    """Throw these fish at a point this far up the falls. A few won't make it."""
    who = np.flatnonzero(who & s["rest"])
    s["v"][who] = np.sqrt(2 * 1.1 * high * (0.85 + 0.35 * rng.random(len(who))))
    s["rest"][who] = False
    s["washed"][who] = rng.random(len(who)) < 0.16


def swim(s, beats, mode, rng, drive):
    q, v, rest = s["q"], s["v"], s["rest"]
    step = min(beats, 0.5)
    pool = q < 1
    if mode == 2:  # one long run, a surge on each hit
        rest[:] = True
        s["washed"][:] = False
        v += (0.22 - v) * (1 - np.exp(-step / 0.8))
        q += v * step
    else:
        up = ~rest
        v[up] -= 1.1 * step
        q[up] += v[up] * step
        drop = up & (v < 0)
        ledge = np.floor(q * 2 + 0.5) / 2  # a ledge every half a cube
        land = drop & ~s["washed"] & (np.abs(q - ledge) < 0.09) & (q > 0.9)
        land |= drop & (q < 0.45 + 0.4 * s["luck"])
        if land.any():
            np.maximum.at(s["splash"], s["lane"][land & (q < 1.1)], 1.0)
            rest[land], v[land], s["washed"][land] = True, 0.0, False
        q[rest] -= 0.035 * step * (1 + drive) * (q[rest] > 1)  # the current never stops
        q[rest & pool] += 0.10 * step * np.sign(0.75 - q[rest & pool])
        q[rest & (q > 3)] += 0.45 * step
    home = q > 4.05
    q[home] = 0.1 + 0.4 * rng.random(int(home.sum()))
    v[home], rest[home] = 0.0, True
    np.clip(q, 0, 4.1, out=q)


def render(f, rgb):
    s, c, h, rng = f.state, f.colour, f.state["hero"], f.cube.rng
    m = s["score"].follow(f, h)
    ear, beats, way = m.ear, f.dt / m.span, s["way"]
    alive = min(1.0, 4 * f.energy)
    drive = m.drive
    if f.discontinuity:
        s.update(arc=99.0, flood=0.0, dry=0.0)
        s["splash"][:] = 0
    shoal = f.knob["shoal"]
    wide_open = 0.55 * drive + 0.45 * m.storm
    mode = m.scene % 3 if m.drops and drive > 0.4 else 0

    # --- the falls run dry before a chorus, and burst on it ------------------------------
    dry = float(np.clip((7 - m.togo) / 4, 0, 1)) if m.togo < 7 and m.since > 16 else 0.0
    s["dry"] += (dry - s["dry"]) * (1 - np.exp(-beats / (0.7 if dry > s["dry"] else 0.1)))
    wet = 1 - 0.93 * s["dry"]
    big = s["big"]  # which post, how far up, how fast
    if m.drop or f.pad["leap"].pressed:
        s["arc"], s["from"], s["flood"] = 0.0, -1.0 if big[0] == 0 else 1.0, 1.0
        leap(s, np.ones(FISH, bool), 1.3, rng)
    elif s["arc"] > 24 and m.storm > 0.6 and drive > 0.6 and ear.beat and ear.beats % 32 == 0:
        s["arc"], s["from"], s["flood"] = 0.0, -1.0 if big[0] == 0 else 1.0, 0.45
    s["arc"] += beats
    s["flood"] *= np.exp(-beats / 5)

    # --- the shoal ----------------------------------------------------------------------
    left = s["lane"] % 2 == 0
    if drive > 0.35:
        high = 0.62 + 0.25 * wide_open
        if mode == 2:
            if ear.kick or ear.snap:
                s["v"] += 0.75
        elif mode == 1:  # the ladder: everyone up one rung together
            if ear.beat:
                leap(s, np.ones(FISH, bool) if ear.beats % 2 else left == bool(ear.beats // 2 % 2), 0.60, rng)
        else:
            if ear.kick:
                leap(s, left, high, rng)
            if ear.snap:
                leap(s, ~left, high, rng)
    elif h.note:
        leap(s, s["luck"] < 0.4, 0.6, rng)
    swim(s, beats, mode, rng, drive)
    if f.pad["splash"].pressed:
        s["splash"][:] = 1.0
    s["splash"] *= np.exp(-beats / 0.8)

    # --- water: strands falling at their own pace, broken into drops ------------------------
    s["flow"] += beats * f.knob["flow"] * (0.16 + 0.34 * drive + 0.35 * s["flood"]) * (-1 if f.reverse else 1)
    strand, front = s["strand"], s["front"]
    if mode == 1:  # down the ladder a step at a time
        t = np.floor(s["flow"] * 2) / 2 + 0.5 * np.clip((s["flow"] * 2 % 1) * 3, 0, 1)
        fall = (way * 1.0 + t) % 1.0
    else:
        fall = (way * 0.62 + s["flow"] + s["bank"] + 0.13 * strand) % 1.0
    much = (0.12 + 0.15 * wide_open + 0.22 * s["flood"]) * alive
    body = np.clip((much - fall) * 9, 0, 1)
    head = np.clip(1.3 - fall / 0.055, 0, 1) * (body > 0)
    posts = np.where((way > 0.95) & (way < 3.6), 1.0, 0.18)
    bright = posts * front * wet * alive
    rgb += c["river"] * (body * bright * (0.42 + 0.34 * drive + 0.3 * ear.rumble * drive))[:, None]
    rgb += c["foam"] * (head * bright * (0.28 + 0.40 * drive + 0.35 * ear.air * drive))[:, None]
    # The pool: it heaves with the bass, and the snare throws foam in from the corners
    pool = np.clip((1.02 - way) * 20, 0, 1)
    s["pool"] = (s["pool"] + beats * 0.25) % 64
    swell = 0.5 + 0.5 * np.sin(TAU * (way * 1.5 + s["pool"]) + 2 * s["z"])
    rgb += c["river"] * (pool * front * (swell > 0.6) * (0.14 + 0.5 * ear.rumble * drive) * alive * (0.35 + 0.65 * wet))[:, None]
    foam = np.zeros_like(way)
    for k, lane in enumerate(s["lanes"]):
        if s["splash"][k] > 0.04:
            there = np.abs(way[lane] - 1.0)
            ring = 0.75 * (1 - s["splash"][k])
            foam[lane] = np.clip(1.4 - np.abs(there - ring) / 0.09, 0, 1) * s["splash"][k]
    foam = np.maximum(foam, np.clip((0.55 * ear.crack - np.abs(way - 1.0)) * 6, 0, 1) * 0.8 * drive * ear.crack)
    rgb += c["foam"] * (foam * front * alive * 0.85)[:, None]
    # With the drums gone, eggs glow in the gravel and breathe with the singer
    calm = np.clip(1.6 * (1 - drive) - 0.4, 0, 1)
    s["eggs"] += beats * 0.06
    if calm > 0.02:
        beds = np.clip((1.45 - way) * 5, 0, 1) * (np.sin(TAU * (way * 5.5 + 3 * strand)) > 0.25)
        glow = 0.5 + 0.5 * np.sin(TAU * (s["eggs"] + strand * 2 + 0.4 * s["x"]))
        rgb += (c["egg"] * 0.8 + c["gold"] * 0.2) * (beds * calm * alive * front * (0.16 + 0.34 * glow + 0.45 * h.level))[:, None]

    # --- fish: they part the water and leave a dark wake ------------------------------------
    # Longer when they're moving, with the tail behind.
    lit = np.zeros_like(way)
    glint = np.zeros_like(way)
    for k in range(FISH):
        lane = s["lanes"][s["lane"][k]]
        ahead = (s["mine"][s["lane"][k]] - s["q"][k]) * (1.0 if s["v"][k] >= -0.05 or s["washed"][k] else -1.0)
        long = s["size"][k] * (1 + 0.5 * min(1.0, abs(s["v"][k])))
        shape = np.clip((ahead + long) * 14, 0, 1) * np.clip((0.55 * long - ahead) * 22, 0, 1)
        lit[lane] = np.maximum(lit[lane], shape * (0.65 if s["rest"][k] and mode != 2 else 1.0))
        glint[lane] = np.maximum(glint[lane], shape * (ahead > 0.33 * long))
    seen = lit * front * shoal * alive * (1 - 0.8 * s["dry"])
    rgb *= (1 - 0.92 * np.minimum(1, lit * (1 - s["dry"])))[:, None]
    rgb += c["rose"] * (seen * (0.60 + 0.30 * drive + 0.2 * ear.thump))[:, None]
    rgb += c["foam"] * (glint * seen * (0.20 + 0.30 * drive))[:, None]

    # --- the singer: one big fish that hangs on the note -------------------------------------
    if h.note and s["arc"] > 5:
        if big[1] < 1.15:
            big[0] = 1 - big[0]
        big[2] = max(big[2], 0.85 + 0.35 * h.pitch)
    hang = 0.10 + 0.5 * h.held if h.on or s["dry"] > 0.5 else 0.8
    if s["dry"] > 0.3:  # held just under the lip, longer than it should be
        big[1] += (2.72 + 0.05 * np.sin(TAU * s["eggs"] * 6) - big[1]) * (1 - np.exp(-beats / 1.2))
        big[2] = 0.0
    else:
        big[2] = max(-1.6, big[2] - hang * min(beats, 0.5))
        big[1] = float(np.clip(big[1] + big[2] * min(beats, 0.5), 0.72, 2.72))
        if big[1] <= 0.73 and big[2] < -0.4:
            s["splash"][big[0]] = 1.0
        if big[1] <= 0.73 or big[1] >= 2.72:
            big[2] = max(0.0, big[2]) if big[1] < 1 else min(0.0, big[2])
    show = min(1.0, 0.35 + 0.9 * h.level + 0.9 * s["dry"])
    if s["arc"] < 7:  # over the top and down the far side, on the front
        trip = -1.0 + s["arc"] * 1.15
        route = np.where(s["x"] * s["from"] > 0, way - 4, 4 - way)
        behind = trip - route
        fish = np.clip((behind + 0.10) * 16, 0, 1) * np.clip((0.75 - behind) * 5, 0, 1) * (s["z"] > 0.72)
        spray = np.clip((behind - 0.6) * 5, 0, 1) * np.exp(-np.maximum(behind - 0.6, 0) / 0.9) * (s["z"] > 0.2)
        rgb += c["foam"] * (spray * 0.6 * alive)[:, None]
        big[0], big[1], big[2] = int(s["from"] < 0), 0.8, 0.0
        show = 1.0
    else:
        fish = np.zeros_like(way)
        lane = s["lanes"][big[0]]
        ahead = (s["mine"][big[0]] - big[1]) * (1.0 if big[2] > -0.25 else -1.0)
        fish[lane] = np.clip((ahead + 0.42) * 10, 0, 1) * np.clip((0.20 - ahead) * 20, 0, 1)
    rgb *= (1 - fish * show)[:, None]
    rgb += (c["gold"] + (c["foam"] - c["gold"]) * 0.15 * h.level) * (fish * show * min(1.0, alive + 0.2) * 1.15)[:, None]
    f.light("leap", c["gold"], 0.2 + 0.8 * h.level)
