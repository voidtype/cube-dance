"""A penalty shoot-out under floodlights: one ball, one chance. The voice kicks a white-hot ball from
corner to corner, and wherever it lands the net takes the weight: hard rings stretch out from that
corner, overshoot, snap back like string and go slack.

Ideas: the BALL (each sung note is a kick, it curls along one edge and spins), the NET (sprung rings,
not a ripple), the KEEPER (a magenta slab guarding the goal, he hops on the beat and dives on snares)
and four FLOODLIGHTS that clunk on one by one. Intro: a dark ground, a ball on the spot, lamps coming on.
Verse: the goal is chalked up and the keeper dances, then beams rake the pitch, then mown turf.
Breakdown: the walk up, only a slow ball and blue lamps. Drop: the shot hits the top corner and the whole
net bulges with the goal frame ringing. Second drop is sudden death: a red ball takes the opposite corner
and where the two nets cross they cut each other out.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "This Chance", "artist": "Pola & Bryson/Cimone/Break", "bpm": 172, "seconds": 207}
SWATCHES = {"ball": "#fff3b0", "turf": "#00d940", "lamp": "#8fbcff", "keeper": "#ff1f8f", "away": "#ff2a08",
            "dusk": "#1c3cff", "chalk": "#d8ffe4"}


def setup(cube):
    at = Place(cube)
    corners = np.asarray(cube.corner_xyz, np.float32)
    lamps = [i for i in range(8) if corners[i][1] > 0]
    lamps.sort(key=lambda i: np.arctan2(corners[i][2], corners[i][0]))
    ways = []
    for i in lamps:
        v = cube.xyz - corners[i] * 1.04
        ways.append((v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)).astype(np.float32))
    front = at.z > 0.86
    mouth = (np.abs(at.x) > 0.86) | (at.y > 0.86)
    goal, far = front & mouth, (at.z < -0.86) & mouth
    # How far round the goal: up one post, along the bar, down the other
    path = np.where(at.y > 0.86, 1.5 + at.x / 2, np.where(at.x < 0, (at.y + 1) / 2, 2.5 - at.y / 2)) / 3
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "corners": corners, "lamps": lamps, "ways": ways, "goal": goal, "far": far, "path": path, "dash": np.sin(path * 90) > -0.2,
            "front": front, "dist": (at.gaps.T * 2.6).astype(np.float32).copy(), "turf": at.y < -0.86, "rng": np.random.default_rng(271),
            "from": 1, "to": 1, "last": 1, "go": 1.0, "idle": 0.0, "power": 0.0, "nets": [], "roll": 0.0,
            "keeper": 0.0, "goalie": 0.0, "dive": 0.0, "side": 1, "clock": 0.0, "lit": np.zeros(4), "frame": 9.0,
            "flash": np.zeros(4)}


def kick(q, low, power):
    """Send the ball down one edge to a corner next door, not straight back."""
    here = q["to"]
    ways = [here ^ a for a in ((4, 1) if low and q["corners"][here][1] < 0 else (4, 2, 1)) if here ^ a != q["last"]]
    q["last"], q["from"] = here, here
    q["to"], q["go"], q["power"], q["idle"] = int(q["rng"].choice(ways)), 0.0, power, 0.0


def ball(q, mirror, size):
    """A round light with a dark panel rolling over it, and a short tail while it flies."""
    c = q["corners"]
    a, b = c[q["from"] ^ mirror], c[q["to"] ^ mirror]
    u = 1 - (1 - q["go"]) ** 2
    p = a + (b - a) * u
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
    """Rings of string about each landing. They overshoot, spring back and go slack."""
    out = np.zeros(len(q["xyz"]), np.float32)
    for where, age, power in q["nets"]:
        d = q["dist"][where ^ mirror]
        reach = (0.7 + spread * power) * (1 - np.exp(-1.1 * age) * np.cos(3.6 * age))
        rings = 2 + round(power)
        gap = float(max(reach / rings, 0.02))
        k = d / gap
        ring = np.abs(k - np.round(k)) * gap < 0.085
        out = np.maximum(out, ring * (k > 0.5) * (k < rings + 0.5) * np.clip(1.25 - age / (2 + 2.5 * power), 0, 1)
                         * (0.35 + 0.65 * power))
    return out


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["nets"].clear()
        q.update(go=1.0, clock=0.0, frame=9.0)
        q["lit"][:] = 0
    q["clock"] += beats
    q["idle"] += beats
    q["frame"] += beats
    alive = min(1.0, 4 * f.energy)
    floating = s.calm > 6
    early = s.opened < 24 and s.drops == 0
    sudden = s.drops >= 2 and s.storm > 0.4

    # --- the ball: every sung note is a kick -----------------------------------
    power = 0.25 if floating or early else 0.5 + 0.5 * s.storm
    if s.drop:
        top = [i for i in q["lamps"] if q["corners"][i][2] < 0]
        q["to"] = q["from"] = top[s.drops % 2]
        q["go"], q["frame"], q["idle"] = 1.0, 0.0, 0.0
        q["nets"] = [[q["to"], 0.0, 1.0]]
    elif q["go"] >= 1 and s.since > 3 and alive > 0.2:
        if h.note and q["idle"] > (1.4 if not floating else 2.5) or ear.beat and q["idle"] > 3.5:
            kick(q, early, power)
    if q["go"] < 1:
        q["go"] = min(1.0, q["go"] + beats / (2.2 if floating or early else 0.9))
        q["roll"] += beats * 5
        if q["go"] >= 1:
            q["nets"] = q["nets"][-2:] + [[q["to"], 0.0, q["power"]]]
    q["roll"] += beats * 0.5
    for n in q["nets"]:
        n[1] += beats
    q["nets"] = [n for n in q["nets"] if n[1] < 2.5 + 3.2 * n[2]]

    # --- floodlights: they clunk on one at a time ------------------------------
    scene = s.scene % 3
    for i in range(4):
        up = s.opened > 4 * i or q["clock"] > 6 + 6 * i
        goal = (0.3 if floating else 0.55) * up * alive
        q["lit"][i] += (goal - q["lit"][i]) * (1 - np.exp(-beats / 0.15))
    q["flash"] *= np.exp(-beats / 0.45)
    if ear.snap:
        q["side"] = -q["side"]
        if not floating:
            q["flash"][[0, 2] if q["side"] > 0 else [1, 3]] = 1.0
    raking = (scene == 1 or early) and not floating
    tint = c["dusk"] if floating else c["lamp"]
    for i, corner in enumerate(q["lamps"]):
        bank = (g.gaps[:, corner] < 0.13) * (q["lit"][i] + 0.45 * q["flash"][i])
        if raking and q["lit"][i] > 0.05 and (i + ear.beats // 8) % 2 == 0:
            turn = q["clock"] * np.pi / 8 + i * np.pi / 2
            aim = np.array([1.1 * np.sin(turn), -1.3, 1.1 * np.cos(turn * 0.5)], np.float32) - q["corners"][corner]
            beam = (q["ways"][i] @ (aim / np.linalg.norm(aim))) > 0.955
            bank = np.maximum(bank, beam * (0.3 + 0.4 * q["flash"][i]) * alive)
        rgb += bank[:, None] * tint

    # --- the goal and its keeper ------------------------------------------------
    ring = np.exp(-q["frame"] / 3)  # the frame rings when a big one goes in
    drawn = np.clip(s.since % 32 / 12 if s.since < 900 else q["clock"] % 96 / 12, 0, 1)
    chalk = (scene == 0) * (not floating) * (not early) * (1 - 0.8 * s.storm) * alive
    dash = q["dash"]
    rgb += (q["goal"] * ((q["path"] < drawn) * dash * 0.28 * chalk + ring * (dash if q["frame"] > 1 else 1) * 0.9))[:, None] * c["chalk"]
    if sudden:  # the other end has a goal too, and it rings in the gaps between beats
        rgb += (q["far"] * (dash if q["frame"] > 1 else 1) * ring * (0.9 if f.audio.beat > 0.5 or q["frame"] < 1 else 0.3))[:, None] * c["away"]
    q["dive"] *= np.exp(-beats / 0.5)
    if ear.snap:
        q["dive"] = 1.0
    if ear.beat:
        q["goalie"] = 0.42 * (1, -1, 0.2, -0.6)[ear.beats % 4]
    stand = q["goalie"] + 0.45 * q["dive"] * q["side"]
    q["keeper"] += (stand - q["keeper"]) * (1 - np.exp(-beats / 0.16))
    guard = (scene != 1) * (not floating) * (not early) * alive * (q["frame"] > 6)
    slab = q["front"] & (np.abs(g.x - q["keeper"] - 0.25 * g.y * q["dive"] * q["side"]) < 0.17)
    rgb += (slab * guard * (0.5 + 0.35 * ear.thump))[:, None] * c["keeper"]

    # --- mown turf: stripes that swap on the beat -------------------------------
    if (scene == 2 or early) and not floating:
        stripe = np.floor((g.x + g.z + 2) * 2.5 + ear.beats % 2) % 2 > 0
        rgb += (q["turf"] * stripe * alive * (0.10 + 0.32 * ear.thump * s.drive))[:, None] * c["turf"]

    # --- the net ----------------------------------------------------------------
    home = net(q, 0, 2.6)
    if sudden:
        away = net(q, 7, 2.6)
        both = (home > 0) & (away > 0)
        home, away = np.where(both, 0, home), np.where(both, 0, away)
        rgb += (away * 0.95)[:, None] * c["away"]
    rgb += (home * 0.95)[:, None] * (c["dusk"] if floating else c["turf"])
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
