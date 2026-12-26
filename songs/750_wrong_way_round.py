"""A head and its body looking for each other. The body is a red stick figure without a head, blundering round the
floor: two legs striding up the bottom of the posts and a pair of arms groping along the floor. The head is a ball of
hot yellow, rolling about the ceiling with a black grin cut in it, and it is always one corner ahead. Each stab of the
song makes the head chomp and jump. In the breakdown the two stand still and call to each other across the dark.
The drop drops the head: it falls down every post at once and lands on the body back to front, grin behind, and
from then on the lot of them sprint up one wall and down the next, legs scissoring at double time, swapping
heads, and splitting into three or four who all have the wrong one.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where\u2019s Your Head At - 1991 Remix", "artist": "Basement Jaxx, 1991", "bpm": 174.0, "seconds": 216}
SWATCHES = {"yellow": "#ffd800", "hot": "#ff8a00", "red": "#ff1408", "monkey": "#a01cff", "tooth": "#fff6d8"}
KNOBS = {"panic": Knob(1.0, 0.4, 2.0), "head": Knob(1.0, 0.6, 1.5)}
PADS = {"head": Pad("fire", "yellow"), "lost": Pad("hold", "red")}
# Corners are numbered x*4 + y*2 + z. Once round the floor, and a lap that runs over the walls.
FLOOR = (0, 4, 5, 1)
WALLS = (0, 2, 6, 4, 5, 7, 3, 1)


def setup(cube):
    g = Place(cube)
    for name, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            setattr(g, name, v.astype(np.float32))
    return {"hero": Hero("stab"), "score": Score(), "at": g, "xyz": np.stack((g.x, g.y, g.z), 1).astype(np.float32),
            "head": 0.0, "body": -1.0, "bite": 0.0, "hop": 0.0, "stride": 0.0, "run": 0.0, "gap": 0.0, "fall": 9.0,
            "nod": 0.0, "corner": (np.asarray(cube.corner_xyz) / np.abs(cube.corner_xyz).max()).astype(np.float32)}


def spot(corners, loop, u):
    """Where something is after walking u edges round a loop of corners, and which way it faces."""
    i = int(np.floor(u))
    a, b = corners[loop[i % len(loop)]], corners[loop[(i + 1) % len(loop)]]
    t = u - i
    t = t * t * (3 - 2 * t)  # round the corners slowly, along the edges fast
    return a + (b - a) * t, (b - a) / 2


def reach_to(g, at):
    """How far every light is from a point: straight, and as a box. Columns, because it's asked often."""
    dx, dy, dz = g.x - np.float32(at[0]), g.y - np.float32(at[1]), g.z - np.float32(at[2])
    return dx, dy, dz


def boxed(g, at):
    dx, dy, dz = reach_to(g, at)
    return np.maximum(np.maximum(np.abs(dx), np.abs(dy)), np.abs(dz))


def gob(g, at, way, r, bite, flip):
    """The head: a ball with a grin and two eyes cut out of it. Returns the lit part and the teeth."""
    dx, dy, dz = reach_to(g, at)
    far = np.sqrt(dx * dx + dy * dy + dz * dz)
    along = dx * np.float32(way[0]) + dy * np.float32(way[1]) + dz * np.float32(way[2])
    ball = far < r
    # The grin is a wedge of dark, opening where it is going, or behind when it is on back to front
    lean = along * (-1 if flip else 1)
    side = np.abs(far * far - along * along) ** 0.5
    mouth = (lean > 0.02) & (side < lean * (0.15 + 1.3 * bite) + 0.03)
    eyes = np.abs(lean + 0.45 * r) < 0.07 * r + 0.02
    rim = np.clip(1.5 - np.abs(far - r) / 0.05, 0, 1)
    lit = ball & ~mouth & ~eyes
    return lit * (0.62 + 0.38 * (far > 0.6 * r)) + rim * 0.7 * ~mouth, ball & mouth & (side > lean * (0.15 + 1.3 * bite) - 0.06)


def body(g, at, way, stride, size, reach):
    """Two legs, two arms and no head: blocks on the frame either side of where it stands."""
    dx, dy, dz = reach_to(g, at)
    along = dx * np.float32(way[0]) + dy * np.float32(way[1]) + dz * np.float32(way[2])
    off = np.sqrt(np.maximum(dx * dx + dy * dy + dz * dz - along * along, 0))
    near = off < 0.34
    a = 0.42 * size * np.sin(stride)
    foot = np.zeros(g.n, np.float32)
    for x in (a, -a):  # the feet, passing each other
        foot += np.clip(1.5 - np.abs(along - x) / (0.075 * size), 0, 1)
    spine = np.abs(along) < 0.05 * size
    hands = np.abs(np.abs(along) - reach) < 0.035
    return near * np.clip(foot + 0.6 * spine + 0.8 * hands, 0, 1.1)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, p, corners = st["hero"], st["at"], st["xyz"], st["corner"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(bite=0.0, hop=0.0, fall=9.0, gap=0.0)
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    raging = s.storm > 0.5 and s.since < 900 and not f.pad["lost"].held
    calm = float(np.clip(1.6 - 2.4 * s.drive, 0, 1)) * (s.calm > 3)
    scene = s.scene % 3 if raging else 0
    if h.note or f.pad["head"].pressed:
        st["bite"], st["hop"] = 1.0, 1.0
    st["bite"] = max(0.55 * h.level * h.on, st["bite"] * np.exp(-beats / 0.45))
    st["hop"] *= np.exp(-beats / 0.6)
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.4)
    r = 0.52 * k["head"] * (1 + 0.16 * st["hop"])
    if s.drop:
        st["fall"], st["run"] = 0.0, 0.0
    st["fall"] += beats

    if not raging:
        # --- looking for each other: the head up on the ceiling, the body down on the floor a corner behind
        pace = k["panic"] * way * beats * (0.25 * s.drive + 0.045)
        st["head"] += pace
        # The body lurches: it goes on the kick, stops, and goes again
        want = st["head"] - 1.0 - 0.35 * np.sin(st["head"] * 1.7)
        st["body"] += (want - st["body"]) * (1 - np.exp(-beats / 0.8)) * (0.25 + 0.75 * st["nod"])
        if abs(want - st["body"]) > 4:
            st["body"] = want
        st["stride"] += way * beats * np.pi * (0.5 * s.drive + 0.08)
        at, going = spot(corners, FLOOR, st["body"])
        reach = 0.62 + 0.22 * np.sin(st["stride"] * 0.5) + 0.12 * ear.crack
        rgb += c["red"] * (body(g, at, going, st["stride"], 1.0, reach) * (0.45 + 0.55 * st["nod"] * s.drive + 0.2 * calm) * alive)[:, None]
        # The legs come up the nearest post, knees and all, so it stands a metre tall
        post = np.clip(1.4 - np.abs(np.hypot(g.x - at[0], g.z - at[2])) / 0.75, 0, 1) * g.post
        tall = g.y < -0.10 + 0.10 * np.sin(st["stride"])
        joints = np.abs((g.y + 1) * 3.2 % 1.0 - 0.5) < 0.36
        rgb += c["red"] * (post * tall * joints * (0.55 + 0.45 * st["nod"]) * alive)[:, None]
        # A purple neck stump, blinking for its head
        neck = post * (np.abs(g.y - 0.0) < 0.06)
        rgb += c["monkey"] * (neck * (0.5 + 0.8 * st["nod"]) * alive)[:, None]
        if calm > 0.05:
            # They call: rings go out from the empty neck, up the posts, and fade before the ceiling
            call = np.sqrt(np.square(p - at).sum(1)) - (s.calm % 8) * 0.42
            rgb += c["monkey"] * (np.clip(1.5 - np.abs(call) / 0.06, 0, 1) * np.clip(1 - (s.calm % 8) / 8, 0, 1) * calm * 0.75 * alive)[:, None]
        rgb *= s.light
        rgb *= 1 - 0.45 * h.shine
        high = corners[[2, 6, 7, 3]]
        at, going = spot(high, (0, 1, 2, 3), st["head"])
        lit, teeth = gob(g, at, going, r, st["bite"], False)
        glow = (0.50 + 0.65 * max(st["bite"], h.level * h.on)) * alive * s.hero_light
        rgb += (c["hot"] + (c["yellow"] - c["hot"]) * min(1.0, 0.4 + st["bite"])) * (lit * glow)[:, None]
        rgb += c["tooth"] * (teeth * 0.9 * glow * st["bite"])[:, None]
        f.light("head", c["yellow"], 0.2 + 0.8 * st["bite"])
        return

    # --- reunited, wrongly: runners on a lap over the walls
    crew = (2, 3, 1)[scene] if s.drops < 2 else (4, 1, 3)[scene]
    landed = st["fall"] > 0.6
    if landed:
        st["run"] += k["panic"] * way * beats * (0.5 if crew < 3 else 0.375) * (0.55 + 0.45 * s.drive)
        if scene == 1 and s.since % 16 > 14:  # double back
            st["run"] -= 2 * k["panic"] * way * beats * 0.5
    st["stride"] += way * beats * np.pi * 2
    for i in range(crew):
        u = st["run"] + i * 8 / crew
        at, going = spot(corners, WALLS, u)
        size = 1.5 if crew == 1 else 1.2
        tone = (c["red"], c["monkey"], c["hot"])[i % 3]
        # The trail: dashes of sweat on the edge just run
        for back in (0.42, 0.60, 0.78):
            was, _ = spot(corners, WALLS, u - back * way * landed)
            gap = boxed(g, was)
            rgb[gap < 0.17 - 0.10 * back] += tone * float((1.1 - back) * 1.1 * alive)
        torso = boxed(g, at) < 0.26 * size
        rgb[torso] += tone * float((0.55 + 0.35 * st["nod"]) * alive)
        legs = body(g, at, going, st["stride"] + i, size, 0.80 * size)
        on = np.flatnonzero(legs)
        rgb[on] += tone * (legs[on] * float((0.65 + 0.45 * st["nod"]) * alive))[:, None]
    # The walls it runs on wobble: the posts opposite light up as two bent red ladders
    if crew == 1:
        at, _ = spot(corners, WALLS, st["run"] + 4)
        rung = (np.abs((g.y * 4 + st["run"] * 3) % 1.0 - 0.5) < 0.14) * g.post
        rgb += c["monkey"] * (rung * (boxed(g, at) < 1.6) * (0.25 + 0.6 * st["nod"]) * alive)[:, None]
    rgb *= 1 - 0.30 * h.shine
    # Heads last. Each is on the next one's shoulders, back to front.
    for i in range(crew):
        u = st["run"] + i * 8 / crew
        at, going = spot(corners, WALLS, u + 0.30 * landed)
        if not landed:
            break
        rr = r * (1.25 if crew == 1 else 0.85 if crew == 2 else 0.72)
        lit, teeth = gob(g, at, going, rr, st["bite"], True)
        dx, dy, dz = reach_to(g, at)
        rgb[dx * dx + dy * dy + dz * dz < rr * rr] *= 0.12
        swap = (i + int(s.since // 8)) % crew if crew > 1 else 0
        tone = c["yellow"] if swap == 0 else c["tooth"] * 0.8 if swap == 1 else c["hot"]
        on = np.flatnonzero(lit)
        rgb[on] += tone * (lit[on] * float((0.75 + 0.45 * st["bite"]) * alive))[:, None]
        rgb[teeth] += c["tooth"] * float(st["bite"])
    # The landing: a yellow box bursts out from the neck, corner by corner
    if not landed:  # it comes down all the posts, faster and faster, as big as a door
        y = 0.75 - 1.5 * (st["fall"] / 0.6) ** 2
        up = np.abs(g.y - y)
        grin = np.abs(up - 0.16 - 0.10 * np.cos(9 * (g.x - g.z))) < 0.07
        big = (up < 0.52) & ~grin & (g.post | f.cube.corners)
        rgb *= 0.15
        rgb += c["yellow"] * (big * 1.1)[:, None]
        streak = (g.y > y + 0.52) & g.post & (g.lane < 0.5)
        rgb += c["hot"] * (streak * 0.6)[:, None]
    elif st["fall"] < 3.1:
        t = st["fall"] - 0.6
        gap = np.abs(g.x) + np.abs(g.y + 1) - 2.9 * t
        rgb += c["yellow"] * (np.clip(1.5 - np.abs(gap) / 0.16, 0, 1) * np.exp(-t / 1.1))[:, None]
    rgb *= s.light
    f.light("head", c["yellow"], 0.4 + 0.6 * st["bite"])
    f.light("lost", c["red"], 0.3 + 0.7 * st["nod"])
