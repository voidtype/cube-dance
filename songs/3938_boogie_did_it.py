"""Four accused and one pointing finger. The sun is a fat apricot disc on the front right post, the moon a
cream sliver and the good times a champagne bubble at the back, and a round burgundy fellow whose feet
won't keep still is on the front left. A white finger slides round the roof from one to the next as they
sing, and each ducks down its pole, innocent, except burgundy, who only bounces higher. On the chorus the
finger lands on him. He's down and boogying round the floor, the other three slide down to join him, and
the floor and roof light up in tiles that swap on every beat.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blame It on the Boogie", "artist": "The Jacksons", "bpm": 113.28, "seconds": 214}
SWATCHES = {"boogie": "#e00848", "sun": "#ff8a1c", "bubble": "#ffd878", "moon": "#fff0d0", "finger": "#ffffff"}
CAST = ("boogie", "sun", "bubble", "moon")  # posts clockwise from the front left
ORDER = (1, 3, 2, 0)  # sunshine, moonlight, good times, boogie


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    a, b = x / 2.7 + 0.5, z / 2.7 + 0.5
    # Round the floor from the front left: front 0-1, right 1-2, back 2-3, left 3-4
    lap = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, a, 3 - a), np.where(x > 0, 2 - b, 3 + b)) % 4
    corner = np.where(z > 0, np.where(x > 0, 1, 0), np.where(x > 0, 2, 3))
    tile = np.floor(lap * 3).astype(int) % 12
    pole = (np.abs(x) > 0.96) & (np.abs(z) > 0.96)
    return {"hero": Hero("voice"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "y": y, "lap": lap.astype(np.float32), "poles": [np.flatnonzero(pole & (corner == i)) for i in range(4)],
            "floor": [np.flatnonzero((y < -0.96) & (tile == k)) for k in range(12)],
            "roof": [np.flatnonzero((y > 0.96) & (tile == k)) for k in range(12)],
            "down": np.zeros(4), "duck": np.zeros(4), "walk": 0.0, "point": 1.0, "beats": 0.0, "bounce": 0.0}


def place(t):
    """A spot on the ring, in metres."""
    t = t % 4
    k, r = int(t) % 4, -1.16 + 2.32 * (t % 1)
    return ((r, 1.16), (1.16, -r), (-r, -1.16), (-1.16, r))[k]


def render(f, rgb):
    m, c = f.state, f.colour
    h, y, xyz = m["hero"], m["y"], m["xyz"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    build = float(np.clip(s.togo / 8, 0, 1))
    fresh = float(np.exp(-s.since / 10))
    m["beats"] += step
    tick = ear.beats
    party = s.storm > 0.5
    hop = abs(np.sin(np.pi * m["beats"]))

    # Who's being blamed? Two beats each, or burgundy for good once the chorus lands
    target = 0 if party else ORDER[tick // 2 % 4]
    goal = m["walk"] % 4 if party else float(target)
    m["point"] += ((goal - m["point"] + 2) % 4 - 2) * (1 - np.exp(-step / (0.05 if s.drop else 0.22)))
    m["walk"] = m["walk"] + step * 0.25 if party else m["walk"] * np.exp(-step / 2)
    for i in range(4):
        late = i * 1.0  # the others own up one beat after another
        to = float(party and s.since > late)
        m["down"][i] += (to - m["down"][i]) * (1 - np.exp(-step / (0.25 if i == 0 else 0.5)))
        near = max(0.0, 1 - abs((m["point"] - i + 2) % 4 - 2) / 0.4) * (0.4 + 0.6 * h.shine)
        m["duck"][i] += (near - m["duck"][i]) * (1 - np.exp(-step / 0.18))

    # Dance floor: tiles in the four colours, swapping on the beat
    full = s.storm if party else 0.0
    for k in range(12):
        i, on = (k + tick) % 8 // 2, (k + tick) % 2 == 0
        if on and (party or k in (0, 1, 2)):  # in a verse only the crowd's side, and only on the kick
            rgb[m["floor"][k]] += c[CAST[i]] * (full * (0.6 + 0.4 * ear.thump) + (1 - full) * 0.5 * ear.thump) * build
        if on and party:
            rgb[m["roof"][k]] += c[CAST[i]] * 0.75 * full * (0.5 + 0.5 * ear.crack) * build

    for i, name in enumerate(CAST):
        d = m["down"][i]
        up = 1.0 - (0.0 if i == 0 else 1.1 * m["duck"][i]) + 0.12 * hop * (1 + 1.5 * m["duck"][0] * (i == 0))
        shuffle = 0.12 * np.sin(np.pi * m["beats"]) if i == 0 else 0.0
        x, z = place(i + (m["walk"] + shuffle) * d)
        cy = float(up * (1 - d) + (-0.95 + 0.5 * hop * s.drive) * d)

        # Its pole: striped below while it's up there, bright all the way once it has slid down
        p = m["poles"][i]
        py = y[p]
        bars = (py * 1.6 + 0.5 * tick + 0.25 * i) % 1 < 0.3 + 0.1 * d
        reach = np.where(py < cy, 1 - d, 0) + d * (py < -1.35 + 2.7 * (0.35 + 0.65 * ear.thump))
        rgb[p] += (bars * reach * (0.34 + 0.3 * ear.thump * s.drive + 0.4 * d) * (0.35 + 0.65 * build))[:, None] * c[name]

        # The character
        away = xyz - np.array([x, cy, z], np.float32)
        gap = np.sqrt(np.einsum("ij,ij->i", away, away))
        r = 0.47 + 0.08 * ear.thump + 0.1 * fresh
        if name == "bubble":
            body = np.clip(1.6 - np.abs(gap - r) / 0.08, 0, 1)
        elif name == "moon":
            bite = np.sqrt(np.square(away - np.array([0.28, 0.12, 0.1], np.float32)).sum(axis=1))
            body = np.clip((r - gap) / 0.04, 0, 1) * np.clip((bite - 0.45) / 0.04, 0, 1)
        else:
            body = np.clip((r - gap) / 0.04, 0, 1)
        if i == 0:  # round shoulders and restless feet
            for k in (0, 1):
                fx = x + (0.28 if k else -0.28)
                fy = max(-1.25, cy - 0.65) + 0.25 * (tick % 2 == k) * hop
                foot = np.abs(away - np.array([fx - x, fy - cy, 0], np.float32)).max(axis=1)
                body = np.maximum(body, np.clip((0.2 - foot) / 0.03, 0, 1))
        level = (0.75 + 0.25 * ear.thump) * (0.55 + 0.45 * build)
        on = np.flatnonzero(body > 0)
        body = body[on, None]
        rgb[on] = rgb[on] * (1 - 0.9 * body) + body * level * c[name]
    rgb *= s.light

    # The hero: the finger, as long as the voice is loud, with its tip hanging down
    gap = np.abs((m["lap"] - m["point"] + 2) % 4 - 2)
    length = 0.07 + 0.22 * h.level
    finger = np.clip((length - gap) / 0.02, 0, 1) * (y > 1.1)
    finger = np.maximum(finger, np.clip((0.07 - gap) / 0.02, 0, 1) * (y > 0.9 - 0.7 * h.level))
    rgb *= (1 - finger)[:, None]
    rgb += (finger * (0.45 + 0.55 * h.level) * s.hero_light)[:, None] * c["finger"]
