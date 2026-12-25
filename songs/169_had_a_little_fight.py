"""A lovers' tiff. Lime lives in the bottom corner and Pink in the corner furthest from it.

The hero is the singing: whoever has the floor shouts, and hard bars of light shoot out of
their corner's three arms as far as the voice is loud. Each new line is the other one's answer.
Every syllable spits a bead of light that runs off towards the other corner.
Intro: one upright each, drumming fingers on kick and snare. Then they take turns to stand their ground,
a lopsided wedge with a slanted edge that elbows out along its other level arm each bar. The arms join in one by one, act by act.
Thrown things tumble corner to corner along the frame and smash into shards where they land.
Breakdown: both sulk as a small glow in their own corner, with a cold wall between them: a thin tilting
sheet that shows only as six pale points creeping along the frame. Lime lets off steam, Pink drops a tear,
and when the voice holds, one light creeps out to say sorry, then loses its nerve and goes back.
Drop: a DOOR SLAMS. One whole side of the cube is the door frame, and the door rebounds on its
hinge post. Then crockery, a chase round the furniture and a tug of war across the diagonal.
Every later drop goes one worse: 2 Pink slams, and Lime slams back a beat later. 3 another door comes off its
hinges and tumbles across the cube into Pink's side, and the empty doorway stays standing. 4 Pink flips the table: the roof swings down and hits
the wall. 5 door and table at once, gold where they cut through each other. From the third on there's a
shouting match too: two hollow balls of noise swell from the corners, gold where they collide.
In the last quiet they make up: each creeps half way, and where lime and pink light meet they make gold.
They dance off round the cube together.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "03 - Had A Little Fight", "artist": "", "bpm": 173.1, "seconds": 360}
SWATCHES = {"lime": "#96ff00", "pink": "#ff0564", "gold": "#ffb03c", "china": "#fff2dc"}
WAYS = ((4, 2, 1), (1, 2, 4), (2, 1, 4), (4, 1, 2), (1, 4, 2), (2, 4, 1))  # 2k and 2k+1 share no edge

LIME, PINK = 1, 6  # the corners they live in
THROWS, CHASE, TUG, SHOUT = range(4)
ACTS = ((THROWS, CHASE, TUG), (TUG, THROWS, CHASE), (SHOUT, CHASE, TUG, THROWS), (CHASE, SHOUT, THROWS),
        (SHOUT, TUG, CHASE))  # the scenes after each drop
SLAMS = (4.5, 4.5, 6.0, 5.0, 6.0)  # beats each drop's big event lasts
SWINGS = ((0.0, 2.0, 0.95), (2.0, 1.0, 0.45), (3.0, 0.5, 0.16))
ELBOWS = ((3.1, 1.6, 1.1), (1.1, 1.6, 3.1))  # metres it reaches across, up and back, before the tilt trims it
HOT = np.array([1.0, 0.95, 0.86], np.float32)


def setup(cube):
    xyz = cube.xyz * np.array([1, 1, -1], np.float32)  # Lime's corner is all minus here, Pink's all plus
    far = np.clip((xyz + 1.3) / 2.6, 0, 1).sum(axis=1).astype(np.float32)  # edges walked from Lime, 0 to 3
    ways = []
    for way in WAYS:
        at, idx = LIME, []
        for turn in way:
            idx.append(cube.route(at, at ^ turn)[0])
            at ^= turn
        ways.append(np.unique(np.concatenate(idx)))
    place = Place(cube)
    shard = cube.rng.random((12, 64))[place.edge, (far * 20).astype(int) % 64].astype(np.float32)
    arms = np.zeros((2, 4, cube.n), bool)  # who, how many arms are out
    for many in (1, 2, 3):
        for turn in (2, 4, 1)[:many]:
            arms[0, many][cube.route(LIME, LIME ^ turn)[0]] = True
            arms[1, many][cube.route(PINK, PINK ^ turn)[0]] = True
    noise = [np.linalg.norm(xyz - np.float32(end), axis=1).astype(np.float32) for end in (-1.3, 1.3)]
    posts = [cube.route(LIME, LIME ^ 2)[0], cube.route(PINK, PINK ^ 2)[0]]
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": place, "far": far, "ways": ways,
            "shard": shard, "arms": arms, "posts": posts, "noise": noise, "words": [], "xyz": xyz.astype(np.float32),
            "taps": [0.0, 0.0], "stand": [0.0, 0.0],
            "from": [(xyz + 1.3).astype(np.float32), (1.3 - xyz).astype(np.float32)],
            "elbow": [list(ELBOWS[0]), list(ELBOWS[0])], "things": [], "smash": [], "turn": 0, "throws": 0, "who": 0, "hush": 9.0,
            "shout": 0.0, "reach": 0.0, "way": 0, "run": 0.0, "gap": 1.5, "pull": 0.0, "love": 0.0,
            "beats": 0.0, "met": 0.0, "sulked": 0, "spoke": -9, "lines": 0}


def bang(beats, times, sizes):
    """How hard it's hitting right now."""
    return max(size * np.exp(-(beats - t) / 0.5) if beats >= t else 0.0 for t, size in zip(times, sizes))


def door(rgb, tint, x, z, swing, hit, strength, hold=0.04):
    """A door in its frame. The hinge is at 0, 0 and the doorway along z = 0. Gives back the leaf."""
    away = np.cos(swing) * x + np.sin(swing) * z
    leaf = inside(np.abs(np.cos(swing) * z - np.sin(swing) * x) - 0.17, 0.02) * (away > -0.12)
    frame = inside(z - 0.36, 0.02)
    rgb += tint * (strength * np.maximum((hold + (1 - hold) * hit) * frame, leaf))[:, None]
    rgb += HOT * (0.5 * strength * hit * frame)[:, None]
    return leaf


def rebound(beats):
    """It slams shut at 0, then swings open again, a bit less each time."""
    return sum(wide * np.sin(np.pi * (beats - start) / long) for start, long, wide in SWINGS if start <= beats < start + long)


def slam(s, c, rgb, kind, beats, fade):
    """The five drops, each one worse than the last."""
    x, y, z = s["xyz"].T + 1.3
    lime, pink = c["lime"], c["pink"]
    if kind == 0:  # Lime slams the door
        door(rgb, lime, x, z, rebound(beats), bang(beats, (0, 2, 3), (1, 0.5, 0.25)), fade)
    elif kind == 1:  # Pink slams hers, and Lime slams back
        door(rgb, pink, 2.6 - x, 2.6 - z, rebound(beats), bang(beats, (0, 2), (1, 0.4)), fade)
        if beats >= 1:
            door(rgb, lime, x, z, rebound(beats - 1), bang(beats - 1, (0, 2), (0.7, 0.3)), fade)
    elif kind == 2:  # another door, off its hinges, over and over across the cube, flat against Pink's side
        ring = bang(beats, (0, 4), (1, 0.6))  # the doorway it was torn out of stays standing, big and lime
        doorway = inside(z - 0.36, 0.02) * fade
        rgb += lime * ((0.45 + 0.55 * ring) * doorway)[:, None] + HOT * (0.45 * ring * doorway)[:, None]
        if beats < 1:
            door(rgb, lime, z, x, 0.0, bang(beats, (0,), (1,)), fade)
        else:
            t = min(1.0, (beats - 1) / 3)
            p = turned(s["xyz"], roll=np.pi / 2 + 2 * np.pi * t, at=(2.3 * t - 1.15, 0, 0))
            hit = bang(beats, (4,), (1,))
            wall = inside(2.6 - x - 0.36, 0.02) * (beats >= 4)
            for tint, face in ((lime, p[:, 1]), (pink, -p[:, 1])):  # a coat of paint on each side
                coat = inside(np.abs(face - 0.2) - 0.18, 0.02)
                rgb *= (1 - coat)[:, None]
                rgb += tint * (fade * coat)[:, None]
            rgb *= (1 - wall)[:, None]
            rgb += (pink * (0.5 + 0.5 * hit) + 0.5 * HOT * hit) * (fade * wall)[:, None]
    elif kind == 3:  # Pink flips the table: the roof goes over and hits the wall
        over = np.pi / 2 * min(1.0, max(0.0, beats - 0.75) / 1.25) ** 2
        if beats < 2:  # it stands on four legs until it goes over
            legs = inside(np.minimum(x, 2.6 - x) - 0.36, 0.02) * inside(np.minimum(z, 2.6 - z) - 0.36, 0.02)
            legs = legs * (y > 0.8 + 1.8 * min(1.0, max(0.0, beats - 0.75) / 1.25))
            rgb += pink * ((0.5 + 0.5 * bang(beats, (0,), (1,))) * fade * legs)[:, None]
            door(rgb, pink, 2.6 - x, 2.6 - y, over, bang(beats, (0,), (1,)), fade, 0.35)
        else:
            door(rgb, pink, 2.6 - y, 2.6 - x, 0.6 * rebound(beats - 2), bang(beats, (2, 4), (0.9, 0.4)), fade, 0.35)
    else:  # the door and the table at once, gold where they cut each other
        a = door(rgb, lime, x, z, rebound(beats % 4), bang(beats, (0, 2, 4), (1, 0.3, 0.6)), fade, 0.35)
        if beats >= 1:
            b = door(rgb, pink, 2.6 - x, 2.6 - y, 1.5 * rebound((beats - 1) % 4), bang(beats - 1, (0, 2), (0.6, 0.3)), fade)
            both = a * b
            rgb *= (1 - both)[:, None]
            rgb += (1.1 * c["gold"]) * (both * fade)[:, None]


def pair(s, rgb, tints, way, spots, tail, strength):
    """Two lights on a loop of six edges that goes through both corners. Spots are 0 to 6."""
    for half in (0, 1):
        idx = s["ways"][way * 2 + half]
        along = s["far"][idx] if half == 0 else 6 - s["far"][idx]
        for tint, spot, long in zip(tints, spots, tail):
            behind = (spot - along) * np.sign(long)
            behind = (behind + 0.12) % 6 - 0.12
            glow = (behind < 0.12) * 1.0 + (behind >= 0.12) * (behind < abs(long)) * 0.6 * (1 - behind / abs(long))
            rgb[idx] += tint * (glow * strength)[:, None]


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h, far = s["hero"], s["far"]
    o = s["score"].follow(f, h)
    ear, b = o.ear, dt / o.span
    tints = (c["lime"], c["pink"])
    if f.discontinuity:
        s["things"].clear(), s["smash"].clear(), s["words"].clear()
        s.update(sulked=0, love=0.0, reach=0.0, met=0.0, shout=0.0, taps=[0.0, 0.0])
    alive = min(1.0, 4 * f.energy)
    s["beats"] += b
    fighting = o.drive * alive
    # The first long quiet after a fight is a sulk. They only make up after they've had it out again.
    if o.calm > 20 and o.drops and not s["sulked"]:
        s["sulked"] = o.drops
    sorry = 0 < s["sulked"] < o.drops and o.calm > 6
    s["love"] = float(np.clip(s["love"] + (b / 24 if sorry else -b / 8 if o.storm > 0.5 else 0), 0, 1))
    love = s["love"]
    stormy = o.storm > 0.5
    row = max(0, o.drops - 1) % 5
    scene = ACTS[row][o.scene % len(ACTS[row])] if stormy else -1
    slamming = o.since < SLAMS[row]
    out = 3 if o.drops else min(3, 1 + o.opened // 64)  # arms each of them has out

    # --- whose turn it is, and what gets thrown
    s["taps"] = [t * np.exp(-b / 0.45) for t in s["taps"]]
    if ear.beat and o.drive > 0.4:
        s["turn"] += 1
        s["taps"][s["turn"] % 2] = 1.0
        act = o.opened // 32
        every = (1 if o.drops > 1 else 2) if stormy else 8 if act == 0 else 4 if act == 1 and not o.drops else 2
        busy = not stormy or scene == THROWS
        if busy and not slamming and s["turn"] % every == 0 and love < 0.3:
            s["throws"] += 1
            by = s["throws"] % 2
            s["things"] = s["things"][-4:] + [[0.0, by, int(f.cube.rng.integers(6)), s["throws"] % 3]]
    if not slamming or o.since > 3:
        for who in (0, 1):  # drumming their fingers: a stub of one arm each
            gone = far if who == 0 else 3 - far
            idx = s["posts"][who]
            # they take turns to stand their ground for two bars: a lopsided wedge cut off their corner by a
            # tilted plane, all elbows. It throws its weight onto its other level arm every bar and shoves on each beat.
            up = (o.drops or o.opened >= 32) and (not stormy or scene == THROWS) and s["turn"] // 8 % 2 == who
            s["stand"][who] += (up - s["stand"][who]) * (1 - np.exp(-b / 0.5))
            for axis in range(3):
                goal = ELBOWS[s["turn"] // 4 % 2][axis]
                s["elbow"][who][axis] += (goal - s["elbow"][who][axis]) * (1 - np.exp(-b / 0.3))
            if s["stand"][who] > 0.05:
                size = s["stand"][who] * (1 + 0.15 * s["taps"][who])
                wedge = s["from"][who] @ (1 / (size * np.float32(s["elbow"][who]))) < 1
                rgb[wedge] += tints[who] * (0.6 * fighting * (1 - love))
            stub = 0.24 + 0.45 * s["taps"][who]
            rgb[idx] += tints[who] * ((gone[idx] < stub) * (0.2 + 0.9 * s["taps"][who]) * fighting * (1 - love))[:, None]

    for one in s["things"]:
        one[0] += b / 2  # two beats in the air
        age, by, way, kind = one
        idx = s["ways"][way]
        gone = far[idx] if by == 0 else 3 - far[idx]
        off = np.abs(gone - 3 * min(age, 1.0))
        spin = abs(np.cos(age * 9 + way))
        if kind == 0:  # a plate, two rims that close up as it turns
            lit = np.abs(off - 0.06 - 0.16 * spin) < 0.055
        elif kind == 1:  # a book
            lit = off < 0.12 + 0.12 * spin
        else:  # a string of pearls
            lit = (off < 0.36) & ((gone * 9 - 27 * age) % 1.0 < 0.5)
        rgb[idx] += (0.75 * tints[by] + 0.25 * c["china"]) * (lit * 1.0 * alive)[:, None]
        if age >= 1:
            s["smash"] = s["smash"][-3:] + [[0.0, by]]
    s["things"] = [one for one in s["things"] if one[0] < 1]
    for one in s["smash"]:
        one[0] += b
        age, by = one
        gone = 3 - far if by == 0 else far
        spread = 1.15 * (1 - np.exp(-age / 0.5))
        lit = (s["shard"] > 0.45 + 0.13 * age) & (gone < spread) & (gone > spread - 0.75)
        rgb += (tints[by] * 0.8 + c["china"] * 0.5 * np.exp(-age / 0.3)) * (lit * np.exp(-age / 0.9) * alive)[:, None]
    s["smash"] = [one for one in s["smash"] if one[0] < 3]

    # --- the drop: slammed doors
    if slamming:
        rgb *= 0.15
        slam(s, c, rgb, row, o.since, min(1.0, (SLAMS[row] - o.since) * 2))
    elif scene == CHASE:
        # Round and round the furniture. They swap who's chasing every two bars.
        turn = -1 if int(s["beats"] // 8) % 2 else 1
        s["run"] = (s["run"] + turn * b * (0.55 + 0.35 * ear.thump)) % 6
        gap = 1.7 + 0.9 * np.sin(s["beats"] * np.pi / 8)
        pair(s, rgb, tints, o.scene // 3 % 3, (s["run"], (s["run"] + gap) % 6), (turn * 1.3, turn * 1.3), 0.95 * o.storm)
    elif scene == TUG:
        # Tug of war. A dark gap between two bands leans to whoever pulled last.
        goal = 0.42 if s["turn"] % 2 else -0.42
        s["pull"] += (goal - s["pull"]) * (1 - np.exp(-b / 0.22))
        off = far - 1.5 - s["pull"]
        for who, side in ((0, -off), (1, off)):
            taut = (side > 0.07) & (side < 0.40)
            rope = (side >= 0.40) & ((side * 7 - s["beats"] * 0.5) % 1.0 < 0.22)
            rgb += tints[who] * ((taut * (0.65 + 0.45 * s["taps"][who]) + 0.4 * rope) * o.storm)[:, None]
    elif scene == SHOUT:
        # A shouting match. Two hollow balls of noise swell in turn, gold where they collide.
        balls = []
        for who in (0, 1):
            off = s["noise"][who] - (2.65 + 0.7 * s["taps"][who])
            balls.append((off < 0) & (off > -0.75))
            rgb += tints[who] * (balls[who] * (0.55 + 0.45 * s["taps"][who]) * o.storm)[:, None]
        clash = balls[0] & balls[1]
        rgb[clash] = c["gold"] * o.storm

    # --- sulking, and nearly saying sorry
    sulk = (1 - o.drive) * alive * min(1.0, o.calm / 4)
    if ear.beat and sulk < 0.05 and s["reach"] < 0.05:
        s["way"] = (s["way"] + 1) % 6
    limit = 1.42 if love > 0.35 else 1.05
    keen = sulk > 0.2 and (h.held > 0.35 or love > 0.2)
    s["reach"] = float(np.clip(s["reach"] + b * (0.10 if keen else -0.35), 0, limit))
    s["met"] = float(np.clip(s["met"] + (b / 8 if s["reach"] > 1.4 else -b / 4), 0, 1))
    if sulk > 0.01:
        cold = sulk * min(1.0, max(0.0, o.calm - 6) / 6) * (1 - love) * (1 - s["met"])
        if cold > 0.02:  # the wall between them
            t = s["beats"] * np.pi / 24
            lean = np.array([1 + 0.4 * np.cos(t), 1 + 0.4 * np.cos(t + 2.1), 1 + 0.4 * np.cos(t + 4.2)], np.float32)
            wall = np.abs(s["xyz"] @ (lean / np.linalg.norm(lean))) < 0.075
            rgb[wall] += c["china"] * (0.75 * cold)
        for who in (0, 1):
            gone = far if who == 0 else 3 - far
            breath = 0.17 + 0.05 * np.sin(s["beats"] * np.pi / 8 + 2 * who)
            rgb += tints[who] * ((gone < breath) * 0.8 * sulk * (1 - s["met"]))[:, None]
            idx = s["posts"][who]  # steam goes up from Lime, and a tear runs down from Pink
            run = (s["beats"] / 8 + 0.5 * who) % 1.0
            run = run**2 if who else 1 - (1 - run) ** 2
            rgb[idx] += tints[who] * ((np.abs(gone[idx] - run) < 0.13) * (1 - 0.5 * run) * sulk * (1 - s["met"]))[:, None]
        if s["met"] < 1:
            idx = s["ways"][s["way"]]
            for who in (0, 1):
                if love < 0.2 and who != s["who"]:
                    continue
                gone = far[idx] if who == 0 else 3 - far[idx]
                head, thread = np.abs(gone - s["reach"]) < 0.09, (gone < s["reach"]) * 0.13
                rgb[idx] += tints[who] * ((head + thread) * min(1.0, 4 * s["reach"]) * sulk * (1 - s["met"]))[:, None]
        if s["met"] > 0:  # arm in arm round the cube, gold where they touch
            s["run"] = (s["run"] + b * 0.16) % 6
            sway = 0.20 + 0.16 * np.sin(s["beats"] * np.pi / 4)
            at = (s["run"] + 1.5) % 6
            pair(s, rgb, tints, s["way"] // 2, ((at + sway) % 6, (at - sway) % 6), (0.5, -0.5), 0.8 * s["met"] * sulk)
            pair(s, rgb, (c["gold"],), s["way"] // 2, (at,), (2.2,), 0.9 * s["met"] * sulk)

    # --- the voice: whoever has the floor
    s["hush"] += b
    if h.note:
        if s["turn"] - s["spoke"] >= 4 or s["hush"] > 0.9 or s["lines"] >= 8:
            if s["reach"] < 0.1:
                s["who"], s["lines"] = 1 - s["who"], 0
            s["spoke"] = s["turn"]
        s["lines"] = s["lines"] + 1
        s["shout"] = 1.0
        if out > 1 and not slamming and o.drive > 0.5:
            s["words"] = s["words"][-4:] + [[0.0, s["who"], (s["way"] + s["lines"]) % 6]]
    if h.on:
        s["hush"] = 0.0
    s["shout"] *= np.exp(-b / 0.7)
    if not stormy:
        rgb *= 0.8  # the row is still brewing
    rgb *= (1 - (0.05 if slamming else 0.3) * h.shine) * o.light
    loud = h.shine * h.level * alive * o.hero_light * (1 - s["met"]) * (0.25 if slamming else 1)
    if o.calm < 10:
        loud *= o.light  # the last beat before a drop is dark, voice and all
    for one in s["words"]:  # each syllable runs off to the other corner
        one[0] += b
        age, by, way = one
        idx = s["ways"][way]
        gone = far[idx] if by == 0 else 3 - far[idx]
        rgb[idx] += tints[by] * ((np.abs(gone - 0.3 - 0.9 * age) < 0.06) * alive * o.light)[:, None]
    s["words"] = [one for one in s["words"] if one[0] < 2.6 and not slamming]
    if loud > 0.02:
        who = s["who"]
        gone = far if who == 0 else 3 - far
        long = (0.18 + 0.45 * h.level + 0.35 * s["shout"]) * (1 if o.drive > 0.5 else 0.7)
        lit = s["arms"][who, 1 if o.drive < 0.5 else out] & (gone < long)
        tip = lit & (gone > long - 0.12)
        rgb += (tints[who] * (lit * (0.55 + 0.45 * s["shout"]))[:, None]
                + c["china"] * (tip * (0.3 + 0.6 * s["shout"]))[:, None]) * loud
