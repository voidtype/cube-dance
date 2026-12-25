"""A motorway at night, seen from a helicopter. White headlights go one way and red tail lights
the other, side by side on every edge the road takes. The road is a recording: each kick sends a
white car out of one end, each snare a red one out of the other, and they drive the frame until
they leave. The voice is the interchanges. Every syllable lights the next junction and its
slip road loops round the corner in sodium orange for as long as it's sung.

1. Intro: one edge, a lone pair of headlights, one red pair coming back. The road grows a bend at a time.
2. Breakdown: the shutter stays open. The voice itself becomes two slow, unbroken trails of light.
3. Drop: the road opens at one corner in white and the opposite corner in red, and rush hour crosses.
   Then a six-edge ring road, two wheels turning against each other, and stop-start traffic.
4. Second drop: a flyover. Two tilted decks, one white, one red, wheel through each other
   over the ring road, broad as they land, and only show where they cut the frame. A third drop crosses again first,
   and the flyover comes after it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, skin, turned

API = 1
SONG = {"title": "City Lights", "artist": "Culture Shock/Bryn Christopher", "bpm": 174, "seconds": 205}
SWATCHES = {"head": "#e4efff", "tail": "#ff0814", "sodium": "#ff8a12", "night": "#1424a0"}
KNOBS = {"traffic": Knob(1.0, 0, 1.5), "voice": Knob(1.0, 0, 1.5), "speed": Knob(1.0, 0.3, 2.0)}
PADS = {"convoy": Pad("fire", "head"), "brake": Pad("hold", "tail")}
FINE, LONG = 64, 1024  # steps of road to an edge, and on the whole tape


def _road(cube, stops):
    """Edges driven from the start of the road to each light, or -1 off the road."""
    best, along = np.full(cube.n, 9.0), np.full(cube.n, -1.0)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        start, way = cube.corner_xyz[a], cube.corner_xyz[b] - cube.corner_xyz[a]
        far = np.clip((cube.xyz - start) @ way / (way @ way), 0, 1)
        gap = np.linalg.norm(cube.xyz - start - far[:, None] * way, axis=1)
        near = (gap < best) & (gap < 0.36)
        best[near], along[near] = gap[near], i + far[near]
    return along.astype(np.float32), len(stops) - 1, stops


def setup(cube):
    at = Place(cube)
    # The two carriageways: which side of its own edge each strip is on
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    size = np.abs(p)
    one, two = size[np.arange(cube.n), (axis + 1) % 3], size[np.arange(cube.n), (axis + 2) % 3]
    side = one > two
    for run in cube.runs:  # a strip never changes side
        side[run] = (one[run] - two[run]).mean() > 0
    # Where each light is round its own corner, for the slip roads
    out = cube.corner_xyz[at.near]
    away = cube.xyz - out * 0.9
    n = np.sign(out) / np.sqrt(3)
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(n, u)
    curl = np.arctan2((away * v).sum(1), (away * u).sum(1)) / (2 * np.pi) % 1
    roads = {
        "lane": _road(cube, (1, 5)), "bend": _road(cube, (1, 5, 7)), "far": _road(cube, (1, 5, 7, 6)),
        "ring": _road(cube, (0, 4, 6, 7, 3, 1, 0)),
        "left": _road(cube, (0, 1, 3, 2, 0)), "right": _road(cube, (4, 5, 7, 6, 4)),
    }
    # Every way from one corner to the opposite one
    spread = np.abs(cube.xyz - cube.corner_xyz[0]).sum(axis=1) / 2.6
    roads["cross"] = (np.clip(spread, 0, 3).astype(np.float32), 3, (0, 4, 6, 7, 3, 1, 5, 2))
    return {"hero": Hero("voice", 300, 1250), "score": Score(), "at": at, "side": side, "curl": curl.astype(np.float32),
            "roads": roads, "white": np.zeros(LONG, np.float32), "red": np.zeros(LONG, np.float32),
            "gone": 0.0, "pace": 1.0, "car": 0.0, "tail": 0.0, "jam": 0.0, "junctions": [], "next": 0, "turn": 0.0,
            "float": 0.0}


def _which(s, act):
    """The road for this part of the song."""
    if s.storm > 0.4:
        order = ("cross", "ring", "wheels", "ring") if s.drops != 2 else ("ring", "cross", "wheels", "ring")
        return order[s.scene % 4]
    if s.drive < 0.5:
        return "far"
    if s.drops:
        return ("wheels", "far", "ring")[act % 3]
    return ("lane", "bend", "far", "wheels")[min(3, act)]


def render(f, rgb):
    m, c, h, at, k = f.state, f.colour, f.state["hero"], f.state["at"], f.knob
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["white"][:], m["red"][:] = 0, 0
        m["junctions"].clear()
    alive = min(1.0, 3 * f.energy)
    m["float"] += ((s.drive < 0.5) - m["float"]) * (1 - np.exp(-beats / 2))
    floating = m["float"]
    second = s.drops >= 2

    # --- the tape: what's heard now leaves the end of the road, and the past drives away along it ---
    if s.drop:
        m["white"][:], m["red"][:] = 0, 0
        # the ring is twice as long a road, so it needs a longer convoy to land as hard
        convoy = 2.4 if _which(s, 0) == "ring" else 0.7
        slip = np.arange(int(m["gone"] * FINE) - int(convoy * FINE), int(m["gone"] * FINE) + 1) % LONG
        m["white"][slip] = m["red"][slip] = 1  # already on the road as the beat lands
        m["car"] = m["tail"] = 0.9  # a convoy
        m["junctions"].clear()
    if f.pad["convoy"].pressed:
        m["car"] = 2.0
    if (ear.kick or ear.beat) and m["car"] < -0.3:  # never nose to tail
        m["car"] = max(m["car"], 0.5 if s.storm > 0.4 else 0.3)
    if (ear.snap or ear.beat and ear.beats % 4 == 2) and m["tail"] < -0.4:
        m["tail"] = max(m["tail"], 0.62 if s.storm > 0.4 else 0.36)
    stop = s.storm > 0.4 and s.scene % 4 == 3 or f.pad["brake"].held
    m["jam"] += (float(stop) - m["jam"]) * (1 - np.exp(-beats / 0.5))
    pace = 0.32 if s.drive < 0.5 else 0.62 + 0.5 * s.storm
    pace *= 1 + m["jam"] * (2.2 * ear.thump - 0.9)  # stop and start
    if s.since < 3:
        pace = 1.9
    m["pace"] += (pace - m["pace"]) * (1 - np.exp(-beats / 0.12))
    go = 0.0 if f.freeze else beats * m["pace"] * k["speed"]
    old = int(m["gone"] * FINE)
    m["gone"] += go
    step = np.arange(old + 1, int(m["gone"] * FINE) + 1)[-LONG:]
    if len(step):
        sung = np.clip(4 * h.level - 1.4, 0, 1) * floating * alive
        m["white"][step % LONG] = max((m["car"] > 0) * (1 - floating), sung)
        m["red"][step % LONG] = max((m["tail"] > 0) * (1 - floating), sung)
    m["car"], m["tail"] = max(-1.0, m["car"] - go), max(-1.0, m["tail"] - go)
    if m["gone"] > 4096:
        m["gone"] -= 4096  # a whole number of tapes

    # --- the traffic ---
    name = _which(s, s.opened // 32)
    now = m["gone"] * FINE
    lit = k["traffic"] * alive * (0.75 + 0.35 * ear.thump)
    for road in (("left", "right") if name == "wheels" else (name,)):
        along, length, _ = m["roads"][road]
        on = along >= 0
        # From above, a carriageway each. On the wheels, a whole wheel each.
        white = on & ~m["side"] if name != "wheels" else on & (road == "left")
        red = on & m["side"] if name != "wheels" else on & (road == "right")
        out, back = along[white], length - along[red]
        rgb[white] += c["head"] * (m["white"][(now - out * FINE).astype(int) % LONG] * lit)[:, None]
        rgb[red] += c["tail"] * (m["red"][(now - back * FINE).astype(int) % LONG]
                                 * lit * (1 + 0.5 * m["jam"] * (1 - ear.thump)))[:, None]

    # --- the flyover: two decks wheeling through each other, only in the second drop ---
    m["turn"] += (0 if f.freeze else beats) * (0.10 + 0.08 * ear.thump)
    if second and s.storm > 0.3 and s.scene % 2 == s.drops % 2:
        for way, tone in ((1, "head"), (-1, "tail")):
            p = turned(f.cube.xyz, yaw=way * m["turn"], pitch=way * 0.62)
            deck = skin(slab(p, 0.0), 0.16 + 0.34 * np.exp(-s.since / 1.5))
            rgb += c[tone] * (deck * s.storm * alive * (0.45 + 0.55 * ear.thump))[:, None]

    # --- the city beyond, only when the traffic thins out ---
    if floating > 0.02:
        window = (at.grain > 0.97) * (0.5 + 0.5 * np.sin(f.t * (0.5 + at.lane) + 80 * at.grain))
        rgb += c["night"] * (window * floating * alive * 1.8)[:, None]

    # Everything makes way for the voice
    rgb *= (1 - 0.5 * h.shine) * s.light

    # --- the voice: junction after junction, each slip road looping while it's sung ---
    if h.note:
        stops = m["roads"]["ring" if name == "wheels" else name][2]
        m["next"] += 1
        m["junctions"] = m["junctions"][-2:] + [[0.0, 0.0, stops[m["next"] % len(stops)]]]
    for j, one in enumerate(m["junctions"]):
        newest = j == len(m["junctions"]) - 1
        one[0] += beats
        one[1] += 0.0 if newest and h.on else beats
        glow = np.exp(-one[1] / 0.8)
        if glow < 0.03:
            continue
        there = at.near == one[2]
        reach = at.gaps[there, one[2]]
        drawn = np.clip((0.25 + one[0] * 0.9 - m["curl"][there]) * 12, 0, 1)
        size = 0.17 + 0.17 * h.level * newest
        ramp = np.clip((size - reach) * 25, 0, 1) * drawn
        tone = c["sodium"] + (c["head"] - c["sodium"]) * 0.55 * np.exp(-one[0] / 0.35)
        rgb[there] += tone * (ramp * glow * k["voice"] * s.hero_light * alive * 1.35)[:, None]
    f.light("convoy", c["head"], 0.2 + 0.8 * ear.thump)
    f.light("brake", c["tail"], 0.2 + 0.8 * m["jam"])
