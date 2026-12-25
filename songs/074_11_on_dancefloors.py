"""Eleven dancefloors in one night. Every eight bars a door on one corner post swings right across
the cube, and behind it is a different room with its own rig: a dodgy strip light, a mirrorball, a
laser cellar, a tiled floor, a sound system, moving heads, a UV corridor, a neon sign, a pool, a hall
of mirrors and the roof at dawn.

Four ideas:
  the lamps  Three dancers wear round push-on lamps, always the same warm white. Each note of the lead
             clicks on the next dancer's lamp in another corner, and its beam shoots off down one edge.
             They're the one thing in every room.
  the door   A hard sheet hinged on a post. The new room exists only on the side it has passed.
  corridor   In a breakdown every room goes dark. All that's left is a blade of coloured light from a
             door ajar, feeling its way round the walls, and the dancers wandering the frame.
  the drop   The door is kicked in: one whole side of the cube, solid, in the dark. It flies round its
             post and slams on the next side, and then it's a new room every beat, all eleven in a row.
The choruses: first a door between two rooms slams to and fro on the bar. After the second drop, which
kicks in two doors from opposite posts, a wall splits the cube and two rooms play side by side. Eight
bars at a time, twice over, then it's a trapdoor from the ceiling and a revolving door with a room in
each of two quarters, then the slamming doors in a pair. Each new one starts with one dark beat.
Every room after the first keeps its door posts lit, two opposite ones: solid, one in its own colour and
one in that of the room across the building.
The second time round the building every room is upside down and in the next room's colours.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers, ball, box, cone, inside, skin, tube, turned

API = 1
SONG = {"title": "11 On Dancefloors", "artist": "", "bpm": 139.98, "seconds": 285}
SWATCHES = {"lamp": "#ffe2a8", "door": "#fff6e6", "exit": "#ff1030", "both": "#00ffd0"}
KNOBS = {"lamps": Knob(1.0, 0, 1.4), "rooms": Knob(1.0, 0.1, 1.3)}
PADS = {"next room": Pad("fire", "door"), "corridor": Pad("hold", "lamp")}
# Two lights for each room
RIGS = np.array([[[.35, 1, .75], [.05, .35, .3]], [[.75, .7, 1], [1, .25, .6]], [[.05, 1, .1], [.6, 1, 0]],
                 [[1, .05, .55], [1, .75, 0]], [[1, .03, .02], [1, .3, 0]], [[1, .5, .04], [.1, .25, 1]],
                 [[.4, .05, 1], [.95, .1, 1]], [[1, .1, .35], [0, .65, 1]], [[0, .8, .9], [0, .15, 1]],
                 [[1, .3, .03], [0, .9, .6]], [[1, .6, .08], [.15, .2, .9]]], np.float32)

# The paint on each room's door and door posts: its strongest colour
PAINT = np.array([[.15, 1, .65], [1, .25, .6], [.05, 1, .1], [1, .05, .55], [1, .08, .03], [1, .5, .04],
                  [.5, .1, 1], [0, .65, 1], [0, .85, .9], [0, .95, .55], [1, .6, .08]], np.float32)


def paint(i):
    return PAINT[(i + i // 11) % 11]


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# Every room takes the lights' places, its clock in beats, the beat number, the kick (0-1) and the
# sub (0-1), and gives how bright its two colours are.
def strip_light(g, p, u, n, k, r):
    """Four fluorescent tubes on the ceiling. One works, buzzing, and one opposite only on the kick."""
    x, y, z = p.T
    which = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    tube_on = (y > 1.12) & (np.minimum(np.abs(x), np.abs(z)) < 0.95)
    if g["wild"]:  # in a chorus the tubes hang down the posts too
        tube_on = tube_on | (np.abs(y) < 0.95) & (np.minimum(np.abs(x), np.abs(z)) > 1.0)
    warm = 0.55 + 0.45 * (np.sin(u * 5.1) * np.sin(u * 3.3) > -0.55)
    return tube_on * (which == n // 4 % 4) * warm, tube_on * (which == (n // 4 + 2) % 4) * (0.35 + 0.65 * k) * 1.6


def mirrorball(g, p, u, n, k, r):
    """Square flecks from a ball in the middle, wheeling round. The rows go opposite ways."""
    row = np.floor(p[:, 1] / 0.44)
    a = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) + np.where(row % 2, 1, -1) * u / 32 + row * 0.13
    spot = (np.abs(a * 12 % 1 - 0.5) < 0.24) & (np.abs(p[:, 1] / 0.44 % 1 - 0.5) < 0.38)
    pink = np.floor(a * 12) % 3 == 0
    return spot * ~pink * (0.75 + 0.25 * k), spot * pink * (0.4 + 0.6 * k)


def lasers(g, p, u, n, k, r):
    """A fan of sheets from one point on the floor. It opens and shuts, jumping on the beat."""
    q = p - np.array([-1.3, -1.3, 0], np.float32)
    a = np.arctan2(q[:, 1], q[:, 0] + 1e-3)
    wide = (0.12, 0.2, 0.3, 0.2)[n % 4]
    near = np.hypot(q[:, 0], q[:, 1])
    out = [np.abs(a - 0.78 - (i - 2) * wide) * near < 0.085 for i in range(5)]
    return (out[0] | out[2] | out[4]) * 1.0, (out[1] | out[3]) * (0.35 + 0.65 * k)


def tiles(g, p, u, n, k, r):
    """The lit floor: big tiles that swap colour on the beat. The odd one jumps up a post."""
    x, y, z = p.T
    tile = np.floor((x + 1.4) / 0.56) + 2 * np.floor((z + 1.4) / 0.56)
    floor = (y < -1.0) & (np.abs((x + 1.4) / 0.56 % 1 - .5) < .43) & (np.abs((z + 1.4) / 0.56 % 1 - .5) < .43)
    up = (np.abs(np.floor((y + 1.4) / 0.4) - n % 6) < 2) & (np.where(x > 0, 1, 0) + np.where(z > 0, 2, 0) == n // 6 % 4)
    one = (tile + n) % 3
    return floor * (one == 0) * (0.6 + 0.4 * k), (floor * (one == 1) + up * 1.0) * (0.6 + 0.4 * k)


def speaker(g, p, u, n, k, r):
    """One huge speaker on a side wall. Each kick shoves a square of air away from it."""
    ring = np.hypot(p[:, 1], p[:, 2])
    front = p[:, 0] > 1.0
    push = np.abs(p[:, 0] - 1.0 + 1.7 * (1 - k)) < 0.14  # the air it moves, running off down the rails
    return front * (np.abs(ring - 1.42 - 0.14 * r) < 0.2) * (0.55 + 0.45 * k), push * (k > 0.05) * (0.4 + 0.6 * k)


def heads(g, p, u, n, k, r):
    """Four beams from the ceiling corners. They snap to a new aim every two beats."""
    step = n // 2 + ease((u % 2) * 2.5)
    a, b = np.zeros(len(p)), np.zeros(len(p))
    for i in range(4):
        sx, sz = (-1, 1)[i & 1], (-1, 1)[i >> 1]
        lean = 0.75 + 0.45 * np.sin(step * 1.9 + i * 1.57)
        beam = inside(cone(turned(p, step * 0.8 + i * 1.57, np.pi - lean, 0, (sx * 0.65, 1.5, sz * 0.65)), 0.36 if g["wild"] else 0.24))
        if i % 3:
            b = np.maximum(b, beam)
        else:
            a = np.maximum(a, beam)
    return a, b * (0.5 + 0.5 * k)


def uv_corridor(g, p, u, n, k, r):
    """Square hoops coming at you down a passage, one a beat."""
    at = (p[:, 2] + 1.4) / 2.8
    hoop = (at * 2 - u / 2) % 1
    return (hoop < 0.17) * 1.0, (np.abs(hoop - 0.5) < 0.07) * (0.4 + 0.7 * k)


def neon(g, p, u, n, k, r):
    """A bent glass sign: arrows of broken tube on the front, buzzing left then right."""
    x, y, z = p.T
    chev = (np.abs(y) * 0.8 + x * (1 if n // 2 % 2 else -1)) / 0.7 - n % 2 * 0.5
    front, back = z > 1.05, z < -1.05
    return front * (chev % 1 < 0.42) * 0.95, (back | (np.abs(x) > 1.05) & ~front) * (chev % 1 > 0.7) * (0.5 + 0.5 * k) + g["lace"] * front * k * 0.6


def pool(g, p, u, n, k, r):
    """The water's surface, rocking. Bubbles go up from the bottom."""
    d = turned(p, u * 0.12, 0.28 * np.sin(u * np.pi / 8), 0.2 * np.sin(u * np.pi / 6), (0, 0.15 * r - 0.1, 0))[:, 1]
    bubble = (np.abs(((p[:, 1] / 0.9 - u / 6 + g["lane"] * 7) % 1) - 0.5) < 0.05) & (d < -0.1)
    return skin(d, 0.24), bubble * 0.8 + ((d < 0) & (d > -0.35)) * (0.15 + 0.35 * k)


def mirrors(g, p, u, n, k, r):
    """A turning box and a pipe. Bright only where they cut each other, a faint rim elsewhere."""
    b = box(turned(p, u / 9, u / 14, 0), 1.0, 1.35, 0.55)
    t = tube(turned(p, 0, u / 11, u / 8), 1.05 + 0.2 * k)
    both = inside(np.maximum(b, t))
    return both, skin(t, 0.12) * (1 - both) * 0.8


def roof(g, p, u, n, k, r):
    """The sun's rim over the parapet, coming up through one corner."""
    rise = 0.35 + 0.65 * ease(u / 26)
    d = ball(p - np.array([1.3, -2.1 + 2.0 * rise, 1.3], np.float32), 1.2 + 0.12 * k)
    sky = (np.abs(p[:, 1] - 1.25) < 0.16) & (p[:, 0] + p[:, 2] < 0.4)
    return inside(d) * (0.4 + 0.6 * np.clip(1 + d * 2.5, 0, 1)), sky * 0.8


ROOMS = (strip_light, mirrorball, lasers, tiles, speaker, heads, uv_corridor, neon, pool, mirrors, roof)


def setup(cube):
    lane = np.zeros(cube.n)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    p = np.array(cube.xyz, np.float32)
    lamps = np.linalg.norm(p[:, None] - cube.corner_xyz[None], axis=2)
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "lane": lane, "lace": np.array(cube.diagonals),
            "p": (p, p * np.array([1, -1, -1], np.float32)), "gaps": lamps, "walk": Walkers(cube, 3),
            "room": 0, "was": 0, "beats": 0, "n": 0, "knock": 9.0, "u": 0.0, "door": 9.0, "swing": 2.0, "hinge": 0, "run": 0,
            "wild": False, "party": 0.0, "burst": 9.0, "act": 0, "count": 0, "slit": 0.0, "post": 0,
            "beam": [[tuple(np.array(v) for v in cube.route(c, c ^ b)) for b in (4, 2, 1)] for c in range(8)],
            "way": np.zeros(3, int), "age": np.full(3, 9.0),
            "on": np.zeros(3), "spot": np.array([7, 2, 4]), "who": 0, "away": 0.0, "rest": 999.0, "kicked": 0}


def show(g, i, k, r):
    """One room, lit."""
    lap = i // 11
    a, b = ROOMS[i % 11](g, g["p"][lap % 2], g["u"], g["n"], k, r)
    c = RIGS[(i + lap) % 11]
    return a[:, None] * c[0] + b[:, None] * c[1]


def hinged(p, post):
    """How far each light is round a door on this post (0 on one side of the cube, 1 on the next), and its reach."""
    sx, sz = ((-1, -1), (1, -1), (1, 1), (-1, 1))[post % 4]
    qx, qz = 1.42 - sx * p[:, 0], 1.42 - sz * p[:, 2]  # from the hinge, both grow into the cube
    return np.arctan2(qz, qx) / (np.pi / 2), np.hypot(qx, qz)


def leaf(angle, reach, at, half):
    """A solid door standing at this angle."""
    return np.abs(angle - at) * reach * (np.pi / 2) < half


def kick_in(g):
    """The door flies: solid for most of a beat, round its post, slam. The rooms wait behind it."""
    g["burst"], g["run"] = 0.0, 11
    g["post"] = (3 if g["kicked"] > 1 else 2, 1, 2)[g["act"] % 3]  # each door has its own way to go
    enter(g, 0.45)


def enter(g, swing):
    g["was"], g["room"] = g["room"], g["room"] + 1
    g["door"], g["swing"], g["hinge"], g["beats"] = 0.0, swing, (g["hinge"] + 1) % 4, 0
    if swing > 1:
        g["u"] = 0.0


def door_posts(g, now, far):
    """Two solid posts, opposite each other, drawing themselves up as the door swings."""
    p = g["p"][0]
    for turn, colour, y in ((0, paint(g["room"]), p[:, 1]), (2, paint(g["room"] + 5), -p[:, 1])):
        sx, sz = ((-1, -1), (1, -1), (1, 1), (-1, 1))[(g["hinge"] + turn) % 4]
        now[(sx * p[:, 0] > 1.0) & (sz * p[:, 2] > 1.0) & (np.abs(y) < 1.02) & (y < 2.1 * far - 1.05)] = colour


def render(f, rgb):
    g, h = f.state, f.state["hero"]
    s = g["score"].follow(f, h)
    step = f.dt / s.span
    if f.discontinuity:
        g["on"][:] = 0
        g["door"], g["run"], g["beats"] = 9.0, 0, 0
        g["rest"], g["kicked"], g["burst"], g["act"], g["count"] = 999.0, 0, 9.0, 0, 0
        g["party"] = 0.0
        g["age"][:] = 9.0
    g["u"] += step
    g["door"] += step
    g["burst"] += step
    g["knock"] += step
    song = f.track.phrase if f.track else None
    full = s.ear.drive > (0.35 if g["wild"] else 0.6) and (song.kind == "chorus" if song else True)
    full = g["kicked"] > 0 and (full or g["rest"] < 16) or not g["kicked"] and s.storm > 0.6
    g["party"] += (full - g["party"]) * (1 - np.exp(-step / (0.3 if full else 3)))
    g["wild"] = g["party"] > 0.5  # a chorus is on
    if s.ear.beat:
        g["n"] += 1
        g["count"] += 1
        g["beats"] += 1
    # Which room
    g["rest"] += step
    if s.drop and g["rest"] > 64:  # a drop inside a chorus isn't a new one
        g["kicked"] += 1
        g["rest"], g["act"], g["count"] = 0.0, 0, 0
        kick_in(g)
    elif g["kicked"] >= 2 and g["wild"] and s.ear.beat and g["count"] >= 64:  # a long chorus moves on
        g["act"] += 1
        g["count"] = 0
        kick_in(g)
    elif g["run"] and s.ear.beat:
        g["run"] -= 1
        enter(g, 0.45 if g["run"] else 2.0)
    elif g["beats"] >= 32:
        enter(g, 2.0)
    if f.pad["next room"].pressed:  # always a new door at once, even over one that's flying
        enter(g, 2.0)
        g["knock"], g["burst"], g["run"] = 0.0, 9.0, 0
    held = f.pad["corridor"].held

    # The room, and the one before it until the door has gone past
    k, r = float(s.ear.thump), float(min(1, s.ear.rumble))
    p = g["p"][0]
    angle, reach = hinged(p, g["hinge"])
    swung = min(1, g["door"] / g["swing"]) ** (0.6 if g["swing"] < 1 else 1.3)
    now = show(g, g["room"], k, r)
    door = f.colour["door"]
    if g["kicked"] and g["wild"] and not g["run"]:  # two rooms at once
        other = show(g, g["room"] + 5, k, r)
        style = 2 if g["kicked"] == 1 else g["act"] % 3
        if style == 2:  # a door between them, thrown to and fro on the bar
            stops = (1.0, 0.5, 0.12, 0.5)
            bar = int(g["u"] // 4)
            at = stops[bar % 4] + (stops[(bar + 1) % 4] - stops[bar % 4]) * ease((g["u"] % 4 - 3.3) / 0.7)
            now = np.where((angle < at)[:, None], now, other * (1.0 if g["kicked"] > 1 else 0.5))
            shut = leaf(angle, reach, at, 0.2)
            if g["kicked"] > 1:  # and its twin from the opposite post
                twin = leaf(*hinged(p, g["hinge"] + 2), at, 0.2)
                now[twin] = f.colour["exit"]
                now[shut & twin] = f.colour["both"]
                shut = shut & ~twin
            now[shut] = paint(g["room"] + 5)
        else:
            turn = np.pi / 32 * g["u"]
            if style == 1:  # shoved round a bit over a quarter turn every bar
                turn = 1.96 * (g["u"] // 4 + ease(g["u"] % 4 / 1.5)) + 0.4
            lean = p[:, 0] * np.cos(turn) + p[:, 2] * np.sin(turn)
            if style == 1:
                cross = p[:, 2] * np.cos(turn) - p[:, 0] * np.sin(turn)
                now = np.where((lean > 0)[:, None], now, other) * (lean * cross > 0)[:, None]
                now[np.minimum(np.abs(lean), np.abs(cross)) < 0.18] = paint(g["room"] + 5)
            else:
                now = np.where((lean > 0)[:, None], now, other) * (np.abs(lean) > 0.2)[:, None]
                now[np.abs(lean) < 0.18] = paint(g["room"] + 5)
    if swung < 1:
        now = np.where((angle < swung)[:, None], now, show(g, g["was"], k, r) * (1.0 if g["run"] else 0.6))
    if g["room"]:
        door_posts(g, now, swung)
    away = float(s.calm > 4 and not g["wild"] or held)
    g["away"] += (away - g["away"]) * (1 - np.exp(-step / (0.12 if held else 1.5)))
    now *= (0.6 + 0.4 * max(min(1, s.drive), g["party"])) * (1 - g["away"])
    if swung < 1 and g["burst"] > 2:
        now[leaf(angle, reach, swung, 0.14)] = (paint(g["room"]) if g["run"] else door * 0.9) * (1 - g["away"])
    if g["away"] > 0.02:  # a door ajar somewhere: one blade of light, sliding round the walls
        g["slit"] += step
        at = 0.5 - 0.42 * np.cos(g["slit"] * np.pi / 16)
        a, _ = RIGS[(g["room"] + g["room"] // 11) % 11]
        now[leaf(angle, reach, at, 0.10 + 0.10 * r) & (reach > 0.5)] = a * g["away"]
        if held:  # the pad opens a second door opposite, so it shows in a breakdown too
            now[leaf(*hinged(p, g["hinge"] + 2), at, 0.2)] = paint(g["room"] + 5)
    else:
        g["slit"] = 0.0
    if g["kicked"] >= 2 and g["wild"] and g["count"] == 63:
        now *= 0.08  # one dark beat before the next door goes
    now *= f.knob["rooms"] * (1 - 0.35 * h.shine * (g["burst"] > 2))
    if g["burst"] < 2 and not held:  # the kick itself: bright, then in the new room's colour, with nothing lit beyond it
        fly = ease((g["burst"] - 0.6) / 0.6)
        if g["act"] % 3 == 1:  # a trapdoor: from the ceiling, down on to a wall
            q = np.stack((p[:, 0], p[:, 2], -p[:, 1]), 1)
        else:
            q = p
        angle, reach = hinged(q, g["post"])
        first = leaf(angle, reach, fly, 0.42)
        coat = door if g["burst"] < 0.6 else paint(g["room"] + g["run"])
        now *= (angle < fly)[:, None] * (0.5 if g["burst"] > 1.2 else 0.0)
        if g["kicked"] >= 2 and g["act"] % 3 != 1:  # two doors, the far one only its top half
            second = leaf(*hinged(q, g["post"] + 2), fly, 0.42) & (p[:, 1] > 0)
            now[second] = f.colour["exit"]
            now[first] = coat
            now[first & second] = f.colour["both"]
        else:
            now[first] = coat
    rgb += now
    rgb *= max(s.light, g["away"] if held else 0)
    if g["knock"] < 2:  # the door the pad threw shows whatever else is going on
        rgb[leaf(angle, reach, swung, 0.2)] = paint(g["room"])

    # The dancers' lamps, last
    if h.note:
        g["who"] = i = (g["who"] + 1) % 3
        g["on"][i] = 1.0
        # up for a high note, down for a low one, never where a lamp already is
        free = [c for c in range(8) if c not in g["spot"] and (c >> 1 & 1) == (h.pitch > 0.45)]
        free = free or [c for c in range(8) if c not in g["spot"]]
        g["spot"][i] = free[(g["n"] + g["who"] * 3) % len(free)]
        g["way"][i], g["age"][i] = (g["n"] + i) % 3, 0.0
    g["age"] += step
    keep = np.exp(-step / 0.8)
    for i in range(3):
        g["on"][i] = max(g["on"][i] * keep, 0.8 * h.level if h.on and i == g["who"] else 0)
    g["walk"].move(step / 7 * np.array([1, 0.8, 1.25]))
    discs, beams = np.zeros(len(p)), np.zeros(len(p), bool)
    for i in range(3):
        if g["on"][i] > 0.03:
            discs = np.maximum(discs, (g["gaps"][:, g["spot"][i]] < 0.42) * g["on"][i] * (1 - 0.7 * g["away"]))
        if g["age"][i] < 1.1:  # its beam, a hard bar running off to the next corner
            on, far = g["beam"][g["spot"][i]][g["way"][i]]
            head = 0.3 + 0.9 * g["age"][i]
            lit = on[(far < head) & (far > head - 0.3)]
            beams[lit] = g["wild"]
            discs[lit] = np.maximum(discs[lit], 0.9 * (1 - 0.6 * g["away"]))
    if g["away"] > 0.02:
        discs = np.maximum(discs, g["walk"].light(0.26).max(axis=1) * g["away"] * (0.45 + 0.55 * h.level))
    if g["burst"] < 1.2 and not held:
        discs *= 0.0  # nobody's in front of the door when it goes
    discs = (discs * s.hero_light * min(1, f.knob["lamps"]))[:, None]
    rgb *= 1 - discs
    glow = np.where(beams[:, None], paint(g["room"]), f.colour["lamp"])  # in a chorus the beams take the room's colour
    rgb += discs * glow * max(1, f.knob["lamps"])
    np.clip(rgb, 0, 1, out=rgb)
