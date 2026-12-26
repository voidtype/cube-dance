"""A head and its body looking for each other. The body is a red stick figure without a head, blundering round the
floor: two legs striding up the bottom of the posts and a pair of arms groping along the floor. The head is a ball of
hot yellow, rolling about the ceiling with a black grin cut in it, and it is always one corner ahead. Each stab of the
song makes the head chomp and jump. While the drums play a second lost pair blunders about on the far side of the ring,
so somebody is always crossing the front. In the breakdown the two stand still and call to each other across the dark.
The drop drops the head: it falls down every post at once and lands on the body back to front, grin behind, and
from then on two giants, each as tall as a post, sprint up one wall and down the next, always opposite each other,
legs scissoring at double time and grins on the wrong side. Every eight bars the heads come off and fall down all
four posts again, and in between they split into four who all have the wrong one.
"""
from types import SimpleNamespace

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where\u2019s Your Head At - 1991 Remix", "artist": "Basement Jaxx, 1991", "bpm": 174.0, "seconds": 216}
SWATCHES = {"yellow": "#ffd800", "hot": "#ff8a00", "red": "#ff1408", "monkey": "#a01cff", "tooth": "#fff6d8"}
KNOBS = {"panic": Knob(1.0, 0.4, 2.0), "head": Knob(1.0, 0.6, 1.5)}
PADS = {"head": Pad("fire", "yellow"), "lost": Pad("hold", "red")}
# Corners are numbered x*4 + y*2 + z. Once round the floor.
FLOOR = (0, 4, 5, 1)


def setup(cube):
    g = Place(cube)
    for name, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            setattr(g, name, v.astype(np.float32))
    # Everything a figure standing on a post can be drawn on: the post, its corners and a stride of rail either way
    stands = []
    for k in FLOOR:
        x, _, z = np.sign(cube.corner_xyz[k])
        dx, dz = np.abs(g.x - x), np.abs(g.z - z)
        away = np.maximum(dx, dz).astype(np.float32)
        idx = np.flatnonzero((np.minimum(dx, dz) < 0.32) & (away < 0.75) & ((away < 0.32) | (np.abs(g.y) > 0.7)))
        stands.append((idx, g.y[idx], away[idx], g.lane[idx] < 0.5))
    return {"stands": stands, "act": 0, "leap": 9.0, "place": 0, "hero": Hero("stab"), "score": Score(), "at": g, "xyz": np.stack((g.x, g.y, g.z), 1).astype(np.float32),
            "head": 0.0, "body": -1.0, "bite": 0.0, "hop": 0.0, "stride": 0.0, "run": 0.0, "gap": 0.0, "fall": 9.0,
            "nod": 0.0, "twin": 0.0, "corner": (np.asarray(cube.corner_xyz) / np.abs(cube.corner_xyz).max()).astype(np.float32)}


def spot(corners, loop, u):
    """Where something is after walking u edges round a loop of corners, and which way it faces."""
    i = int(np.floor(u))
    a, b = corners[loop[i % len(loop)]], corners[loop[(i + 1) % len(loop)]]
    t = u - i
    t = t * t * (3 - 2 * t)  # round the corners slowly, along the edges fast
    return a + (b - a) * t, (b - a) / 2


def both(g, at, twin):
    """The cube folded in half about its middle, so one drawing makes two: there, and straight across, `twin` as bright."""
    side = g.x * np.float32(at[0]) + g.z * np.float32(at[2]) >= 0
    way = np.where(side, np.float32(1), np.float32(-1))
    return SimpleNamespace(n=g.n, x=g.x * way, y=g.y, z=g.z * way), np.where(side, np.float32(1), np.float32(twin))


def reach_to(g, at):
    """How far every light is from a point: straight, and as a box. Columns, because it's asked often."""
    dx, dy, dz = g.x - np.float32(at[0]), g.y - np.float32(at[1]), g.z - np.float32(at[2])
    return dx, dy, dz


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
    raging = (s.storm > 0.5 or s.since < 40) and s.since < 900 and not f.pad["lost"].held
    calm = float(np.clip(1.6 - 2.4 * s.drive, 0, 1)) * (s.calm > 3)
    scene = s.scene % 3 if raging else 0
    if h.note or f.pad["head"].pressed:
        st["bite"], st["hop"] = 1.0, 1.0
    st["bite"] = max(0.55 * h.level * h.on, st["bite"] * np.exp(-beats / 0.45))
    st["hop"] *= np.exp(-beats / 0.6)
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.4)
    r = 0.52 * k["head"] * (1 + 0.16 * st["hop"])
    if s.drop:
        st["fall"], st["run"], st["place"], st["leap"] = 0.0, 0.0, 0, 9.0
    elif raging and s.scene != st["act"]:  # eight bars on, the heads come off again
        st["fall"] = 0.0
    st["act"] = s.scene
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
        # The other lost pair wanders in with the drums, fades in a breakdown, and is gone for the last bars before the drop
        want = 0.0 if s.togo < 8 else 1.0 if s.drive > 0.4 else 0.4
        st["twin"] += (want - st["twin"]) * (1 - np.exp(-beats / 1.0))
        at, going = spot(corners, FLOOR, st["body"])
        pair, share = both(g, at, st["twin"])
        reach = 0.62 + 0.22 * np.sin(st["stride"] * 0.5) + 0.12 * ear.crack
        rgb += c["red"] * (body(pair, at, going, st["stride"], 1.0, reach) * share * (0.85 + 0.35 * st["nod"] * s.drive + 0.15 * calm) * alive)[:, None]
        # The legs come up the nearest post, knees and all, so it stands a metre tall
        post = np.clip(1.4 - np.hypot(pair.x - np.float32(at[0]), pair.z - np.float32(at[2])) / 0.75, 0, 1) * g.post * share
        tall = g.y < -0.10 + 0.10 * np.sin(st["stride"])
        joints = np.abs((g.y + 1) * 3.2 % 1.0 - 0.5) < 0.36
        rgb += c["red"] * (post * tall * joints * (0.95 + 0.25 * st["nod"]) * alive)[:, None]
        # A purple neck stump, blinking for its head
        neck = post * (np.abs(g.y - 0.0) < 0.06)
        rgb += c["monkey"] * (neck * (1.0 + 0.6 * st["nod"]) * alive)[:, None]
        if calm > 0.05:
            # They call: rings go out from the empty neck, up the posts, and fade before the ceiling
            call = np.sqrt(np.square(p - at).sum(1)) - (s.calm % 8) * 0.42
            rgb += c["monkey"] * (np.clip(1.5 - np.abs(call) / 0.06, 0, 1) * np.clip(1 - (s.calm % 8) / 8, 0, 1) * calm * 1.4 * alive)[:, None]
        rgb *= s.light
        rgb *= 1 - 0.45 * h.shine
        high = corners[[2, 6, 7, 3]]
        at, going = spot(high, (0, 1, 2, 3), st["head"])
        pair, share = both(g, at, st["twin"])
        lit, teeth = gob(pair, at, going, r, st["bite"], False)
        lit, teeth = lit * share, teeth * share
        glow = (0.65 + 0.60 * max(st["bite"], h.level * h.on)) * alive * s.hero_light
        rgb += (c["hot"] + (c["yellow"] - c["hot"]) * min(1.0, 0.4 + st["bite"])) * (lit * glow)[:, None]
        rgb += c["tooth"] * (teeth * 0.9 * glow * st["bite"])[:, None]
        f.light("head", c["yellow"], 0.2 + 0.8 * st["bite"])
        return

    # --- reunited, wrongly: giants, one to a post, running up one wall and down the next
    crew = (2, 4, 2)[scene] if s.drops < 2 else (4, 2, 2)[scene]
    landed = st["fall"] > 0.6
    if landed:
        st["run"] += k["panic"] * way * beats
    step = int(np.floor(st["run"] / 4))  # a bar on each post, then a leap to the next
    if step != st["place"]:
        st["place"], st["leap"] = step, 0.0
    st["leap"] += beats
    st["stride"] += way * beats * np.pi
    land = min(1.0, 0.35 + st["leap"] / 0.4)
    wide = 0.05 + 0.10 * st["bite"]
    for i in range(crew):
        gap = 4 // crew
        idx, y, away, left = st["stands"][(step + i * gap) % 4]
        v = -y if (step + i) % 2 else y  # up this wall, down the next: every other one is on its head
        swing = np.sin(st["stride"] + i * 0.5)
        # Two legs, scissoring: each has half the strips, a knee, and a foot out along the rail
        lift = np.where(left, max(0.0, swing), max(0.0, -swing)).astype(np.float32)
        leg = (v < -0.12) & (v > -1.05 + 0.60 * lift) & (np.abs(v + 0.52 - 0.12 * lift) > 0.035) & (away < 0.32)
        foot = (v < -0.7) & (away >= 0.32) & (away < 0.32 + 0.40 * abs(swing))
        torso = (v > -0.06) & (v < 0.26) & (away < 0.32)
        arms = torso & (np.abs(v - 0.10 - np.where(left, 0.1, -0.1) * swing) < 0.05)
        rgb[idx] += c["red"] * ((leg * 1.15 + foot * 1.0) * alive * land)[:, None]
        rgb[idx] += (c["monkey"] if i % 2 else c["red"]) * ((torso & ~arms) * (0.85 + 0.35 * st["nod"]) * alive * land)[:, None]
        rgb[idx] += c["hot"] * (arms * 1.1 * alive)[:, None]
        # The head, back to front: the grin faces away from the way it runs. Every stab chomps
        ball = (np.abs(v - 0.67) < 0.34 + 0.03 * st["hop"]) & (away < 0.34 * k["head"])
        grin = np.abs(v - 0.52) < wide
        eyes = np.abs(v - 0.83) < 0.035
        swap = (i + int(s.since // 8)) % crew
        tone = c["yellow"] if swap < 2 else c["hot"]
        face = ball & ~grin & ~eyes
        rgb[idx] += tone * (face * (0.85 + 0.35 * st["bite"]) * alive * s.hero_light)[:, None]
        teeth = ball & grin & (np.abs(v - 0.52) > wide - 0.045)
        rgb[idx] += c["tooth"] * (teeth * st["bite"] * alive)[:, None]
    if st["leap"] < 1.2 and landed:  # a leap: sweat streaks along the rails it crossed
        streak = (np.abs(g.y) > 0.9) & (g.lane < 0.4) & ((g.arm * 4 + 3 * st["leap"]) % 1.0 < 0.45)
        rgb += c["hot"] * (streak * (1 - st["leap"] / 1.2) * 0.8 * alive)[:, None]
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
