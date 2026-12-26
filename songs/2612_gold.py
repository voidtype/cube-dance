"""Stitching a chip with gold. A small slate square sits low in the middle of the frame, dead. A white-hot
needle dips to its rim, pulls out a hair of gold, runs it along the rail, over the corner and up the post, and
tacks it down with a spark: one stitch to each snare, left then right, every hair longer than the last, until the frame
is strung like a harp. The bass makes the strings shiver and the singer sends beads of light down them. The drop is
first power: current pours down every hair at once and the slate square lights from inside. Later the hairs fire in
turn like a data bus, then the lit chip is hoisted up the posts by its own threads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gold", "artist": "Ownglow", "bpm": 174.0, "seconds": 292}
SWATCHES = {"gold": "#ff9a12", "slate": "#34507c", "arc": "#a8dcff", "needle": "#fff0c8"}
RIM = 0.40  # where the chip ends and the hairs begin
PINS = np.array([1.75, 2.3, 2.95, 3.6], np.float32)  # how far from the chip each hair is tacked


def setup(cube):
    g = Place(cube)
    along = np.minimum(np.abs(g.x), np.abs(g.z))
    low, high = g.y < -0.75, g.y > 0.75
    # One distance for a whole hair: out along the bottom rail, up the post, back in along the top rail
    d = np.where(low, along, np.where(high, 2.6 + (1 - along), 1 + (g.y + 0.75) / 1.5 * 1.6)).astype(np.float32)
    lane = g.run % 4
    for path in cube.paths:  # the strips of an edge, front ones first, are its four hairs
        strips = np.unique(g.run[path])
        mid = [cube.xyz[path[g.run[path] == r]].mean(axis=0) for r in strips]
        order = sorted(range(len(strips)), key=lambda i: (-round(float(mid[i][2]), 1), float(mid[i][0]), float(mid[i][1])))
        for rank, i in enumerate(order):
            lane[path[g.run[path] == strips[i]]] = rank % 4
    pair = ((g.x > 0) == (g.z > 0)).astype(int)  # front left goes with back right
    stitch = lane * 2 + pair
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": g, "d": d, "pair": pair, "lane": lane,
            "stitch": stitch, "end": PINS[lane], "near": np.where(g.z > 0, 1.0, np.where(lane % 2, 0.12, 0.7)).astype(np.float32),
            "chip": (low & (along < RIM)).astype(np.float32), "flat": np.maximum(np.abs(g.x), np.abs(g.z)).astype(np.float32),
            "legs": (low & (along > RIM) & (along < RIM + 0.2) & ((along * 20) % 1.0 < 0.5)).astype(np.float32),
            "ext": np.zeros(8, np.float32), "n": -1, "go": 9.0, "flow": 0.0, "sparks": [], "beads": [], "power": 0.0, "wait": 0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, g, d = m["hero"], m["at"], m["d"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["sparks"].clear(), m["beads"].clear()
        m.update(n=-1, go=9.0, power=0.0)
        m["ext"][:] = 0
    alive, hot = 0.3 + 0.7 * min(1.0, 3 * f.energy), float(s.drive)
    live = s.drops > 0 and hot > 0.5
    m["power"] += (live - m["power"]) * (1 - float(np.exp(-beats / (0.15 if live else 2.0))))
    power = m["power"]
    if s.drop:
        m["ext"][:] = 9
        m["n"], m["sparks"], m["beads"] = 7, [], []

    # --- the needle: a snare starts a stitch, a slow beat does when there are no drums
    m["go"] += beats * (0.62 if hot > 0.5 else 0.3)
    m["wait"] += ear.beat
    if m["go"] > 1 and (ear.snap and hot > 0.5 or m["wait"] >= (3 if hot > 0.5 else 5) or m["n"] < 0) and s.since > 8:
        m["n"], m["go"], m["wait"] = m["n"] + 1, 0.0, 0
        if m["n"] >= 8:  # full: cut them back, right to the rim in a quiet part, and string it again
            m["n"] = 0
            m["ext"][:] = np.minimum(m["ext"], 1.8 if hot > 0.5 else 0.0)
    n = m["n"]
    pin = float(PINS[n // 2]) if n >= 0 else 0.0
    tip = None
    if m["go"] < 1 and n >= 0:
        e = m["go"]
        tip = pin + (RIM - pin) * min(1.0, e / 0.3) if e < 0.3 else RIM + (pin - RIM) * float(np.clip((e - 0.3) / 0.6, 0, 1)) ** 0.8
        was = m["ext"][n]
        m["ext"][n] = max(was, tip if e >= 0.3 else 0.0)
        if was < pin - 0.01 <= m["ext"][n]:
            m["sparks"] = m["sparks"][-2:] + [[0.0, n % 2, pin]]
    elif n >= 0:
        m["ext"][n] = max(m["ext"][n], pin)

    # --- the hairs, shivering with the bass
    m["flow"] += beats * (0.75 + 0.25 * (s.scene % 4 == 3))
    strung = (d > RIM) & (d < np.minimum(m["ext"][m["stitch"]], m["end"]))
    shiver = 0.5 + 0.5 * np.sin(d * 9 + m["lane"] * 1.7) * (1 if ear.beats % 2 else -1)
    hair = strung * (0.30 + 0.45 * ear.rumble * hot * shiver + 0.2 * ear.crack * hot)
    scene = s.scene % 4 if s.storm > 0.5 else (ear.beats // 32) % 2
    chip, teeth = m["chip"], m["legs"]
    if power > 0.02:
        current = ((d * 1.35 + m["flow"] + 0.13 * m["lane"]) % 1.0 < 0.45) * (d < m["end"] + 0.3) * (d > RIM)
        if scene == 1:  # a data bus: hairs fire in turn, the two sides answering each other
            slot = (int(m["flow"] / 0.75 * 2)) % 8
            turn = np.array([0, 5, 2, 7, 4, 1, 6, 3])[slot]
            fire = (m["stitch"] == turn) | (m["stitch"] == (turn + 3) % 8)
            current = current * 0.55 + fire * (d > RIM)
        elif scene == 2:  # the threads hoist the chip up the frame and lower it again
            lift = 0.5 - 0.5 * float(np.cos(np.pi * m["flow"] / 0.75 / 8))
            level = -0.88 + 1.75 * lift
            ring = (np.abs(g.y - level) < 0.14).astype(np.float32)
            chip = np.maximum(ring, chip * 0.4)
            current = current * (g.y > level)
        hair = hair * (1 - power) + power * current * (0.55 + 0.3 * ear.rumble + 0.25 * ear.thump)
    gold = hair

    # --- the chip: dead slate, thudding with each kick, until there is power
    body = chip + 0.7 * teeth
    blue = body * (1 - power) * (0.5 + 0.8 * ear.thump * max(hot, 0.3))
    ice = body * power * (0.65 + 0.35 * ear.thump)
    # Each kick jolts out of it along the floor and up the posts, in whatever it's lit with
    reach = RIM + 1.5 * (1 - ear.thump)
    jolt = ear.thump * hot * ((d < reach) & (d > reach - 0.4))
    ice, blue = ice + 0.7 * power * jolt, blue + 1.6 * (1 - power) * jolt

    # --- first power: everything comes down the wires at once and the chip bursts on
    if s.since < 8:
        fade = float(np.exp(-s.since / 2.0))
        top = 3.8 - 3.6 * min(1.0, s.since / 2)
        gold = np.maximum(gold, fade * ((d > top) | (m["lane"] % 2 == 0)) * ((d * 4) % 1.0 < 0.8))
        ice = ice + 1.2 * fade * (d < 0.75) + 1.3 * np.clip(1.6 - np.abs(d - top) / 0.14, 0, 1) * (s.since < 2)
    near = m["near"]
    held = float(np.clip(s.togo / 12, 0.25, 1.0)) if s.togo < 12 else 1.0
    dim = float((1 - 0.35 * h.shine) * s.light * held * alive)
    gold, blue, ice, white = gold * near * dim, blue * dim, ice * near * dim, 0.0

    # --- the needle, its spark, and the singer's beads
    m["sparks"] = [[a + beats, p, w] for a, p, w in m["sparks"] if a < 1.5]
    if tip is not None:
        white = white + np.clip(1.6 - np.abs(d - tip) / 0.13, 0, 1) * (m["pair"] == n % 2) * (0.9 - 0.4 * power)
    for a, p, w in m["sparks"]:
        burst = np.clip(1.6 - np.abs(np.abs(d - w) - 0.35 * a) / 0.09, 0, 1)
        white = white + burst * (m["pair"] == p) * float(np.exp(-a / 0.4))
    if h.note:
        m["beads"] = m["beads"][-4:] + [[0.0, 1.7 + 1.9 * float(np.clip(h.pitch, 0, 1))]]
    m["beads"] = [[a + beats, w] for a, w in m["beads"] if a < 2]
    sung = 0.0
    for a, w in m["beads"]:  # both front posts together, high notes start higher
        at = w - 1.6 * a
        sung = sung + np.clip(1.6 - np.abs(d - at) / 0.17, 0, 1) * float(np.exp(-a / 1.2)) * (at > RIM)
    white = (white * alive * float(s.light) + sung * float(s.hero_light) * (0.75 + 0.25 * h.level)) * near
    for k in range(3):
        rgb[:, k] += gold * float(c["gold"][k]) + blue * float(c["slate"][k]) + ice * float(c["arc"][k]) + white * float(c["needle"][k])
