"""A penalty shoot-out under floodlights: one ball, one chance. The voice kicks a white-hot ball from
corner to corner, and wherever it lands the net takes the weight: a thick hard ring stretches out from
that corner, overshoots, snaps back like string and goes slack.

Ideas: the BALL (each sung note spins it or kicks it along an edge), the NET (sprung rings, not a ripple),
the KEEPER (a magenta sheet who hops on the beat and dives on snares) and four FLOODLIGHTS.
Intro: a black ground where the rolling ball chalks the lines of the pitch behind it and lamps clunk on.
Play: the goal is chalked up and the keeper dances, then beams rake the pitch, then the turf is mown
while the keeper dives: a leaning magenta sheet that comes off its line a step a beat, then flips over.
Breakdown: the walk up, one blue follow spot, a leaning blade of light, on a slow ball. Before the drop the lamps go out one by one
and the ball waits on the spot. Drop: top corner. A solid white burst, the net bulging green behind it,
the goal frame ringing. Then the keeper grows into a wall through the whole cube, and a giant football
tumbles past him. The second drop is sudden death at the other end: a red ball takes the opposite corner
the two nets turn gold where they cross, and each ball lights a hard-cut wedge of the corner it lands in, longest on the side it came from.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "This Chance", "artist": "Pola & Bryson/Cimone/Break", "bpm": 172, "seconds": 207}
SWATCHES = {"ball": "#fff3b0", "turf": "#00d940", "lamp": "#8fbcff", "keeper": "#ff1f8f", "away": "#ff2a08",
            "dusk": "#1c3cff", "chalk": "#d8ffe4", "gold": "#ffc400"}


def setup(cube):
    at = Place(cube)
    corners = np.asarray(cube.corner_xyz, np.float32)
    lamps = [i for i in range(8) if corners[i][1] > 0]
    lamps.sort(key=lambda i: np.arctan2(corners[i][2], corners[i][0]))
    ways = []
    for i in lamps:
        v = cube.xyz - corners[i] * 1.04
        ways.append((v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)).astype(np.float32))
    mouth = (np.abs(at.x) > 0.86) | (at.y > 0.86)
    ends = {1: at.z > 0.86, -1: at.z < -0.86}
    # How far round the goal: up one post, along the bar, down the other
    path = np.where(at.y > 0.86, 1.5 + at.x / 2, np.where(at.x < 0, (at.y + 1) / 2, 2.5 - at.y / 2)) / 3
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "mow": ((at.x + at.z) / 2).astype(np.float32),
            "corners": corners, "lamps": lamps, "ways": ways, "banks": [at.gaps[:, i] < 0.13 for i in lamps],
            "posts": [(np.abs(at.x - np.sign(k[0])) < 0.32) & (np.abs(at.z - np.sign(k[2])) < 0.32) for k in corners],
            "ends": ends, "goals": {k: v & mouth for k, v in ends.items()}, "path": path,
            "dash": np.sin(path * 90) > -0.2, "dist": (at.gaps.T * 2.6).astype(np.float32).copy(), "turf": at.y < -0.86,
            "routes": {(a, a ^ b): cube.route(a, a ^ b) for a in range(8) for b in (4, 2, 1)},
            "rng": np.random.default_rng(271), "line": np.zeros(cube.n, np.float32),
            "from": 1, "to": 1, "last": 1, "go": 1.0, "idle": 0.0, "power": 0.0, "nets": [], "roll": 0.0,
            "keeper": 0.0, "lean": 1.0, "goalie": 0.0, "dive": 0.0, "side": 1, "clock": 0.0, "lit": np.zeros(4), "frame": 9.0,
            "flash": np.zeros(4), "end": 1, "hit": 1, "games": 0, "mark": 0, "full": 0.0, "rest": 0.0, "thin": 0.0, "loud": False, "spot": 0}


def kick(q, low, power, to=None):
    """Send the ball down one edge to a corner next door, not straight back, or towards a corner."""
    here = q["to"]
    if to is not None:
        ways = [here ^ a for a in (4, 2, 1) if (here ^ to) & a]
    else:
        ways = [here ^ a for a in ((4, 1) if low and q["corners"][here][1] < 0 else (4, 2, 1)) if here ^ a != q["last"]]
    if ways:
        q["last"], q["from"] = here, here
        q["to"], q["go"], q["power"], q["idle"] = int(q["rng"].choice(ways)), 0.0, power, 0.0


def place(q, mirror=0):
    c = q["corners"]
    a, b = c[q["from"] ^ mirror], c[q["to"] ^ mirror]
    u = 1 - (1 - q["go"]) ** 2
    return a, b, u, a + (b - a) * u


def ball(q, mirror, size):
    """A round light with a dark panel rolling over it, and a short tail while it flies."""
    a, b, u, p = place(q, mirror)
    v = q["xyz"] - p
    d = np.sqrt(np.einsum("ij,ij->i", v, v))
    body = np.clip((size - d) / 0.05, 0, 1)
    on = np.flatnonzero(body)
    seam = np.abs(np.sin(5 * v[on] @ np.array([0.6, 0.55, 0.58], np.float32) + q["roll"])) > 0.3
    body[on] *= np.where(seam, 1.0, 0.12)
    if q["go"] < 1:
        way = (b - a) / 2.6
        back = -(v @ way)
        off = np.sqrt(np.maximum(d * d - back * back, 0))
        body = np.maximum(body, (off < 0.24) * np.clip(1 - back / (1.1 * (1 - u) + 0.15), 0, 1) * (back > 0) * 0.6)
    return body


def net(q, mirror, spread):
    """String about each landing, thick at the front. It overshoots, springs back and goes slack."""
    out = np.zeros(len(q["xyz"]), np.float32)
    for where, age, power in q["nets"]:
        d = q["dist"][where ^ mirror]
        reach = (0.7 + spread * power) * (1 - np.exp(-1.1 * age) * np.cos(3.6 * age))
        rings = 1 + round(power)
        gap = float(max(reach / rings, 0.02))
        level = min(1.0, max(0.0, 1.25 - age / (2 + 2 * power))) * (0.35 + 0.65 * power)
        if level < 0.22 * power:
            continue
        for k in range(1, rings + 1):
            wide = 0.07 + 0.17 * power if k == rings else 0.07
            out[np.abs(d - k * gap) < wide] = level
    return out


def burst(q, mirror, core, deep):
    """The moment of the goal. Solid about the corner, then it hollows out and leaves."""
    d, age = q["dist"][q["hit"] ^ mirror], q["frame"]
    gone = max(0.0, age - 1) * 1.6
    return (d < core + gone * 0.75) & (d >= gone * 1.25), (d > core + 0.35) & (d < deep) & (age < 1.5)


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["nets"].clear()
        q.update(go=1.0, clock=0.0, frame=9.0, games=0, full=0.0, rest=0.0, thin=0.0, loud=False)
        q["lit"][:] = 0
        q["line"][:] = 0
    q["clock"] += beats
    q["idle"] += beats
    q["frame"] += beats
    alive = min(1.0, 4 * f.energy)

    # --- where the match is ------------------------------------------------------
    q["full"] = q["full"] + beats if ear.drive > 0.85 else 0.0
    q["thin"] = q["thin"] + beats if ear.drive < 0.5 else 0.0
    q["rest"] += beats if not q["loud"] else 0.0
    start = False
    if q["loud"] and q["thin"] > 6 and s.since > 8:
        q["loud"], q["rest"] = False, 0.0
    elif not q["loud"] and ear.beat and q["full"] > 2 and q["rest"] > 10 and not s.drop:
        start = q["loud"] = True  # the weight is back but it isn't a drop: kick off
        q["games"] += 1
        q["mark"], q["end"] = ear.beats, 1 if s.drops % 2 == 0 else -1
    if s.drop:
        q["loud"], q["mark"], q["end"] = True, ear.beats, 1 if s.drops % 2 else -1
        q["games"] = max(1, q["games"])
    early = q["games"] == 0
    floating = not early and not q["loud"]
    wild = q["loud"] and s.drops > 0 and s.storm > 0.6
    play = q["loud"] and not wild
    sudden = wild and s.drops % 2 == 0
    act = (ear.beats - q["mark"]) // 32
    scene = (act + 2 * (q["games"] - 1)) % 3 if play else -1
    waiting = s.togo < 17 and not wild  # the run up
    end = q["end"]

    # --- the ball: sung notes and, in the chorus, snares kick it --------------------
    power = 0.2 if floating or early else 1.0 if wild else 0.45
    if s.drop:
        top = [i for i in q["lamps"] if q["corners"][i][2] * end > 0]
        q["to"] = q["from"] = q["hit"] = top[s.drops // 2 % 2]
        q["go"], q["frame"], q["idle"] = 1.0, 0.0, 0.0
        q["nets"] = []
    elif start:
        q["nets"] = [[q["to"], 0.0, 0.7]]
    elif q["go"] >= 1 and s.since > 3 and alive > 0.2:
        spot = next(i for i in range(8) if q["corners"][i][1] < 0 and q["corners"][i][2] * end < 0)
        if waiting:
            if ear.beat and q["to"] != spot and q["idle"] > 1.5:
                kick(q, False, 0.2, spot)
        elif (h.note and q["idle"] > (2.5 if floating else 1.4) or wild and ear.snap and q["idle"] > 1.6
              or ear.beat and q["idle"] > 3.5):
            kick(q, early, power)
    if q["go"] < 1:
        q["go"] = min(1.0, q["go"] + beats / (2.2 if floating or early else 0.7 if wild else 0.9))
        q["roll"] += beats * 5
        if early:  # it marks out the pitch as it rolls
            pixels, along = q["routes"][q["from"], q["to"]]
            q["line"][pixels[along <= place(q)[2]]] = 1.0
        if q["go"] >= 1:
            q["nets"] = ([] if sudden else q["nets"][-1:]) + [[q["to"], 0.0, q["power"]]]
    q["roll"] += beats * (0.5 + (0.35 * (17 - s.togo) if waiting else 0)) + 0.7 * h.note
    for n in q["nets"]:
        n[1] += beats
    q["nets"] = [n for n in q["nets"] if n[1] < 2.5 + 2.5 * n[2]]

    # --- chalk lines ------------------------------------------------------------------
    q["line"] *= np.exp(-beats / (9 if early else 2))
    if q["line"].max() > 0.05:
        line = q["line"] > 0.12
        rgb[line] += (q["line"][line] * 0.6 * alive)[:, None] * c["chalk"]

    # --- floodlights ------------------------------------------------------------------
    q["flash"] *= np.exp(-beats / 0.45)
    if ear.snap:
        q["side"] = -q["side"]
        if q["loud"]:
            q["flash"][[0, 2] if q["side"] > 0 else [1, 3]] = 1.0
    p = place(q)[3]
    follow = int(np.argmax([np.abs(q["corners"][i] - p).sum() for i in q["lamps"]]))
    raking = scene == 1 or early and q["clock"] > 64
    for i, corner in enumerate(q["lamps"]):
        if early:
            up = 0.5 * (q["clock"] > 8 + 14 * i)
        elif floating:
            up = 0.6 * (i == follow)
        elif waiting:
            up = 0.6 * (s.togo > 4 * i + 1)  # they go out one at a time
        else:
            up = 0.5 * (scene == 1)
        q["lit"][i] += (up * alive - q["lit"][i]) * (1 - np.exp(-beats / 0.15))
        bank = q["lit"][i] + 0.45 * q["flash"][i] * (not waiting)
        if bank > 0.03:
            rgb[q["banks"][i]] += bank * (c["dusk"] if floating else c["lamp"])
        if floating and i == follow:  # a leaning blade from the lamp through the ball, and a pool that opens with the voice
            aim = p - q["corners"][corner]
            tilt = np.cross(aim, (np.sign(aim[0]) or 1.0, 0.45, -0.6 * (np.sign(aim[2]) or 1.0)))
            blade = np.abs((q["xyz"] - q["corners"][corner]) @ (tilt / np.linalg.norm(tilt)).astype(np.float32))
            rgb[blade < 0.4 + 0.1 * h.level] = (0.6 + 0.25 * h.level) * alive * c["dusk"]
            pool = q["ways"][i] @ (aim / np.linalg.norm(aim)) > 0.955 - 0.03 * h.level
            rgb[pool] = 0.75 * alive * c["dusk"]
        elif raking and not waiting and (i - ear.beats // 8) % (4 if early else 2) == 0:
            turn = q["clock"] * np.pi / 8 + i * np.pi / 2
            aim = np.array([1.1 * np.sin(turn), -1.3, 1.1 * np.cos(turn * 0.5)], np.float32) - q["corners"][corner]
            beam = q["ways"][i] @ (aim / np.linalg.norm(aim)) > 0.955
            rgb[beam] += (0.35 + 0.35 * q["flash"][i]) * alive * c["lamp"]

    # --- mown turf: a mower goes up and down, the stripes swap on the beat ---------------
    if scene == 2 and not waiting:
        row = q["clock"] / 8 % 2
        cut = q["mow"] < 2.2 * row - 1.1 if row < 1 else q["mow"] > 2.2 * (row - 1) - 1.1
        stripe = np.floor((q["mow"] + 1) * 2.5 + ear.beats // 2 % 2) % 2 > 0
        rgb[q["turf"] & ~cut] += 0.2 * alive * c["turf"]  # still long
        rgb[q["turf"] & stripe & cut] += (0.55 + 0.45 * ear.thump) * alive * c["turf"]
        at = 2.2 * row - 1.1 if row < 1 else 2.2 * (row - 1) - 1.1
        rgb[(np.abs(q["mow"] - at) < 0.09) & (q["y"] < 0.2)] = alive * c["chalk"]  # the mower

    # --- the net, and the other side's ------------------------------------------------
    home = net(q, 0, 2.3)
    tint = c["dusk"] if floating else c["chalk"] if early else c["turf"]
    if sudden:
        away = net(q, 7, 2.3)
        both = np.minimum(home, away)
        home, away = np.where(both > 0, 0, home), np.where(both > 0, 0, away)
        rgb += (away * 0.95)[:, None] * c["away"] + both[:, None] * c["gold"]
    rgb += (home * (0.5 if early else 0.95))[:, None] * tint

    # --- the goal ---------------------------------------------------------------------
    if (scene == 0 or waiting) and not floating:
        drawn = q["path"] < min(1.0, (ear.beats - q["mark"]) % 96 / 10 + 0.05) if not waiting else True
        if waiting:
            rgb[q["goals"][end] & q["dash"]] += 0.3 * alive * c["chalk"]
        else:  # both goals in solid paint, the one under attack in white
            rgb[q["goals"][end] & drawn] = 0.7 * alive * c["chalk"]
            rgb[q["goals"][-end] & drawn] = 0.5 * alive * c["turf"]
    if wild and ear.beat and s.since > 12 and round(s.since) % 16 == 0:
        q["frame"] = 1.0  # another one goes in
    if q["frame"] < 9 and s.drops:
        ring = 0.95 * np.exp(-max(0.0, q["frame"] - 1) / 2.5)
        now = q["frame"] < 1
        rgb[q["goals"][end] & (now | q["dash"])] = ring * c["chalk"]
        if sudden and not now and f.audio.beat > 0.5:  # the other end rings in the gaps between beats
            rgb[q["goals"][-end] & q["dash"]] = ring * c["away"]

    # --- a giant football tumbling through, in the second half of the chorus -------------
    giant = None
    if wild and act % 2 == 1:
        turn = q["clock"] * np.pi / 8
        v = q["xyz"] - np.array([1.05 * np.cos(turn), 0.75 * np.sin(turn * 0.5), 1.05 * np.sin(turn)], np.float32)
        d = np.sqrt(np.einsum("ij,ij->i", v, v))
        giant = d < 1.32 + 0.12 * ear.thump
        a, b = np.cos(turn), np.sin(turn)
        panel = np.abs(np.sin(2.1 * (v[:, 0] * a + v[:, 2] * b)) * np.sin(2.1 * (v[:, 1] * a + v[:, 2] * a - v[:, 0] * b))) > 0.1  # white, with thin dark seams
        rgb[giant] = 0.0  # it hides whatever is behind it
        rgb[giant & panel] = 0.85 * (c["gold"] if sudden else c["chalk"])

    # --- the keeper: on his line, and in the chorus a wall through the whole cube ---------
    q["dive"] *= np.exp(-beats / 0.5)
    if ear.snap:
        q["dive"] = 1.0
    if ear.beat:
        q["goalie"] = (0.62 if wild else 0.42) * (1, -1, 0.2, -0.6)[ear.beats % 4]
    stand = q["goalie"] + 0.45 * q["dive"] * q["side"]
    q["keeper"] += (stand - q["keeper"]) * (1 - np.exp(-beats / 0.16))
    if (scene == 0 or waiting or wild and (not sudden or giant is not None)) and not floating and q["frame"] > 5:
        wall = np.abs(q["x"] - q["keeper"] - 0.25 * q["y"] * q["dive"] * q["side"]) < 0.17
        if not wild:
            wall &= q["ends"][end]
        rgb[wall] = (0.6 + 0.4 * ear.thump) * alive * c["keeper"]
        if giant is not None:  # where he gets a hand to it
            rgb[wall & giant] = c["ball"]

    # --- in open play he dives: a sheet leaning corner to corner, a step further off his line each beat ---
    if scene in (1, 2) and not waiting:
        q["lean"] += ((1 if ear.beats // 4 % 2 else -1) - q["lean"]) * (1 - np.exp(-beats / 0.22))
        a = 0.785 * q["lean"]
        body = np.abs(q["x"] * np.cos(a) + q["y"] * np.sin(a) - 0.12 * q["dive"] * q["side"]) < 0.24 + 0.08 * ear.thump
        rgb[body & (g.z * end > -0.05 - 0.33 * (ear.beats % 4))] = (0.65 + 0.3 * ear.thump) * alive * c["keeper"]
    # --- sudden death: each ball cuts a wedge out of its corner, longest back the way it came -------
    if sudden and giant is None:
        for mirror, tone in ((0, c["gold"]), (7, c["away"])):
            a, b, u, _ = place(q, mirror)
            reach = np.where(np.abs(b - a) > 1, 2.0, 1.15) * (0.55 + 0.45 * u)
            rgb[np.abs(q["xyz"] - b) @ (1 / reach).astype(np.float32) < 1] = 0.95 * alive * tone

    # --- top corner -----------------------------------------------------------------------
    if s.since < 4 and s.drops:
        q["frame"] = s.since
        core, deep = burst(q, 0, 1.3 if sudden else 1.7, 2.85)
        if sudden:
            red, _ = burst(q, 7, 2.1, 0)
            rgb[red] = c["away"]
            rgb[core] = c["chalk"]
            rgb[core & red] = c["gold"]
        else:
            rgb[deep & ~q["goals"][end]] = 0.95 * c["turf"]
            rgb[core] = c["chalk"]
    rgb *= s.light

    # --- the ball, always on top ------------------------------------------------
    size = 0.40 + 0.14 * h.level * h.shine + 0.05 * ear.thump * (not floating)
    glow = (0.65 + 0.35 * max(h.shine, q["go"] < 1)) * s.hero_light * min(1.0, 0.25 + alive)
    b = ball(q, 0, size)[:, None]
    rgb *= 1 - (b > 0.05) * 0.95
    rgb += b * glow * c["ball"]
    if sudden:
        b = ball(q, 7, size)[:, None]
        rgb *= 1 - (b > 0.05) * 0.95
        rgb += b * glow * c["away"]
    np.clip(rgb, 0, 1, out=rgb)
