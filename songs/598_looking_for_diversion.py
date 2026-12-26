"""A bored projectionist makes hand shadows. The front of the cube is a sheet of pale apricot light, and a dark
animal is cut out of it: a bird whose wings slide up and down the posts, a dog whose jaws open on the right-hand one,
a swan whose neck bends along the top. The singer's breath moves them, and each new breath folds one into the next.
The drums knock the lamp, so the shadow jumps. Before the drop the lamp closes to a small pool and goes out.
Then the shapes escape as outlines of moonlit green and chase each other round the frame, one on every face, wings and
jaws beating with the kick and leaping on the snare. Eight bars on, apricot twins run the other way,
and from the second drop they stay.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Looking for Diversion - VIP Mix", "artist": "Technimatic/Lucy Kitchen", "bpm": 174, "seconds": 308}
SWATCHES = {"apricot": "#ffb070", "ember": "#ff6a1c", "moon": "#b8ffd0", "green": "#00d060", "pond": "#00502c"}
BIRD, DOG, SWAN = 0, 1, 2


def animal(kind, o):
    """Five fingers of shadow, each a rounded bar: x, y, x, y, thickness. ``o`` 0-1 opens it."""
    if kind == BIRD:
        w = -0.75 + 1.45 * o
        return np.array([[0, -0.1, -0.6, 0.25 + 0.3 * w, 0.20], [-0.6, 0.25 + 0.3 * w, -1.1, w, 0.27],
                         [0, -0.1, 0.6, 0.25 + 0.3 * w, 0.20], [0.6, 0.25 + 0.3 * w, 1.1, w, 0.27],
                         [-0.12, -1.1, 0.15, 1.1, 0.20]])
    if kind == DOG:
        j = 0.12 + 0.62 * o
        return np.array([[-1.1, -0.75, -0.2, 0, 0.36], [-0.2, 0, 1.1, 0.05 + j, 0.20], [-0.2, 0, 1.1, 0.05 - j, 0.17],
                         [-0.4, 0.2, -0.65 + 0.2 * o, 1.1, 0.15], [-0.2, 0.2, 0.0 + 0.3 * o, 1.1, 0.15]])
    n = 0.9 - 1.1 * o
    return np.array([[-0.75, -1, 0.45, -1, 0.30], [0.45, -1, 1.05, -0.35 + 0.3 * o, 0.18],
                     [1.05, -0.35 + 0.3 * o, n + 0.1, 1.0, 0.17], [n + 0.1, 1.0, n - 0.5, 1.0, 0.15],
                     [-0.75, -1, -1.1, -0.45 + 0.7 * o, 0.24]])


def reach(x, y, bars):
    """How far each light is from the animal, negative inside."""
    d = np.full(len(x), 9.0, np.float32)
    for ax, ay, bx, by, r in bars.tolist():
        vx, vy = bx - ax, by - ay
        px, py = x - ax, y - ay
        t = np.clip((px * vx + py * vy) / (vx * vx + vy * vy + 1e-6), 0, 1)
        np.minimum(d, np.sqrt(np.square(px - t * vx) + np.square(py - t * vy)) - r, out=d)
    return d


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z)).astype(np.float32)
    along = np.abs(p).argmin(axis=0)
    for a in range(3):  # all the strips of an edge count as one line
        on = np.asarray(cube.edges) & (along != a)
        p[a, on] = np.sign(p[a, on])
    x, y, z = p
    # Once round the cube is 4: the middle of the front is 0, its right post 0.5
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    lap = (side + 0.5 * np.choose(side, (x, -z, -x, z))) % 4
    front = np.flatnonzero(z > 0.80)
    # Strips of one edge see the same thing, so the chase is worked out once for each spot, an inch apart
    _, first, spot = np.unique(np.round(lap * 100) * 1000 + np.round(y * 50) + 100 * (z > 0.80) * 4, return_index=True,
                               return_inverse=True)
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(), "lap": lap.astype(np.float32), "y": y,
        "front": front, "fx": x[front], "fy": y[front],
        "first": first, "spot": spot.ravel(),
        "depth": np.where(z > 0.80, 1.0, 0.42 + 0.2 * (z > -0.7)).astype(np.float32),
        "kind": BIRD, "shape": animal(BIRD, 0.4), "open": 0.4, "hush": 0.0, "held": 0.0,
        "lamp": 0.0, "free": 0.0, "kick": 0.0, "snare": 0.0, "run": 0.0, "leap": 0.0, "burst": 0.0, "flap": 0.0, "flow": 0.0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3.5 * f.energy)

    def ease(name, to, length):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / length))

    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beats / 0.45)
    m["snare"] = 1.0 if ear.snap else m["snare"] * np.exp(-beats / 0.40)
    m["flow"] += beats * (0.4 + 0.8 * ear.rumble)
    out = s.storm > 0.5 or s.since < 20
    if s.drop:
        m["free"], m["burst"], m["lamp"] = 1.0, 1.0, 0.0
    ease("free", float(out), 0.3 if out else 2.0)
    ease("burst", 0.0, 1.6)

    # --- the hands fold a new animal on a new breath ---------------------------------------
    m["held"] += beats
    m["hush"] = 0.0 if h.on else m["hush"] + beats
    if h.note and m["held"] > 12 or m["held"] > 32:
        m["kind"], m["held"] = (m["kind"] + 1) % 3, 0.0
    breath = 0.15 + 0.75 * h.level if h.shine > 0.1 else 0.35 + 0.2 * np.sin(0.35 * m["flow"])
    ease("open", np.clip(breath + 0.45 * m["kick"] * s.drive, 0, 1), 0.35)
    m["shape"] = m["shape"] + (animal(m["kind"], m["open"]) - m["shape"]) * (1 - np.exp(-beats / 0.7))

    # --- the sheet and the shadow on it -----------------------------------------------------
    closing = float(np.clip((s.togo - 1) / 9, 0, 1)) if s.togo < 10 else 1.0
    ease("lamp", (0.0 if out else 0.45 + 0.55 * closing) * min(1.0, 2 * alive), 0.15 if out else 1.6)
    paper = (1 - m["free"]) * alive
    if paper > 0.02:
        x, y = m["fx"], m["fy"]
        knock = 1 + 0.16 * m["kick"] * s.drive  # the lamp jumps, the shadow swells
        tilt = 0.14 * m["snare"] * s.drive * (1 if ear.beats % 4 < 2 else -1)
        d = reach((x + tilt) / knock, y / knock, m["shape"])
        pool = np.hypot(x, y) < 1.55 * m["lamp"]
        weave = 0.75 + 0.25 * np.sin(5 * (x + y) - 3 * m["flow"]) * (0.3 + 0.7 * ear.rumble)
        dim = (0.35 + 0.65 * closing) * (0.55 + 0.45 * s.drive)
        sheet = (d > 0) * pool * weave * (0.42 + 0.25 * m["snare"] * s.drive) * dim
        rim = (d > 0) * (d < 0.10) * pool * (0.45 + 0.75 * h.level) * dim
        here = m["front"]
        rgb[here] += (sheet * paper).astype(np.float32)[:, None] * c["apricot"]
        rgb[here] += (rim * paper * s.hero_light).astype(np.float32)[:, None] * (0.4 * c["ember"] + 0.6 * c["apricot"])
        if s.drive > 0.5:  # with the drums in, light leaks past the sheet along both sides
            lap, side = m["lap"], m["depth"] < 1
            leak = side & (np.abs((lap + 2) % 4 - 2) < 0.5 + 0.75 * m["kick"])
            rgb += (leak * 0.42 * m["kick"] * paper * dim).astype(np.float32)[:, None] * c["ember"]

    # --- escaped --------------------------------------------------------------------------------
    if m["free"] > 0.02:
        scene = s.scene % 4
        second = s.drops >= 2 or scene % 2 == 1  # the twins visit in the first chorus and stay in the second
        if ear.snap:
            m["leap"] += 0.30
        step = m["leap"] * (1 - np.exp(-beats / 0.25))
        m["leap"] -= step
        m["run"] += (0.13 * beats + step) * (-1 if scene % 2 else 1)
        m["flap"] += (float(ear.beats % 2) - m["flap"]) * (1 - np.exp(-beats / 0.18))
        thick = 0.10 + 0.05 * m["kick"] + 0.10 * m["burst"]
        first = m["first"]
        place, high, power = m["lap"][first], m["y"][first], m["depth"][first]
        here = power == 1
        power = power * (m["free"] * alive)
        paint = np.zeros((len(first), 3), np.float32)
        for twin in range(1 + second):
            lap = (place + (m["run"] if twin else -m["run"])) % 4
            which = lap.astype(int)
            x = (2 * (lap - which) - 1) * (-1 if twin else 1)
            d = np.empty(len(x), np.float32)
            for kind in range(3):
                # bird, dog, swan, bird again. One scene in four is all birds.
                some = np.flatnonzero(which % 3 == kind)
                wings = m["flap"] if kind != 1 else 1 - m["flap"]
                d[some] = reach(x[some], high[some], animal(BIRD if scene == 2 else kind, wings))
            line = np.abs(d) < thick * (0.8 if twin else 1)
            if twin:  # the apricot ones pass in front
                paint *= (1 - 0.9 * line)[:, None]
                paint += (line * power * (0.85 + 0.35 * m["snare"]))[:, None] * c["ember"]
                continue
            shine = min(0.75, 0.10 + 0.55 * m["snare"] + 0.3 * m["burst"])
            paint += (line * power * (0.85 + 0.4 * m["kick"]))[:, None] * (c["green"] + (c["moon"] - c["green"]) * shine)
            water = (d < 0) * (0.35 + 0.65 * ((d * 6 + m["flow"]) % 1.0 < 0.5)) * (0.35 + 0.9 * ear.rumble)
            paint += (water * power * (1 - 0.4 * second))[:, None] * c["pond"]
            # her voice fills whichever animal is on the front with moonlight
            paint += ((d < -thick) * here * power * (0.45 * h.level * h.shine))[:, None] * c["moon"]
        rgb += paint.astype(np.float32)[m["spot"]]
    rgb *= s.light
