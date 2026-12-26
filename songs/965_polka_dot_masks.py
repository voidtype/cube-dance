"""Two masked men in polka dots, one each side of the front, with noses far too long. The left
one is black with white spots, the right one white with black spots, and they march in steps that
don't share a count. Each stab of the riff swivels a long red nose out of a top corner: its root
glows in the corner and its tip lands across the face, on the beam, the far post or the floor.
In a breakdown the spots shrink and drift and the noses feel around in the dark. At the drop two
grids of dots slide over each other, blue one way and white the other, and where they disagree a
wobbling yellow triangle with black spots rolls round the front. The second drop has two of them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fabienk (J.Fur Remix)_PN", "artist": "Angine de Poitrine", "bpm": 128, "seconds": 315}
SWATCHES = {"chalk": "#fff4e2", "nose": "#ff1c0a", "yolk": "#ffc400", "ink": "#1230ff", "blush": "#ff4f9a"}
STEPS_LEFT = (1, 1, 1, 0)           # three and a rest
STEPS_RIGHT = (1, 0, 1, 1, 0)       # five to the round, so they only meet every twenty beats
PITCH = 0.65                        # metres between spots, four to an edge


def setup(cube):
    at = Place(cube)
    p = np.asarray(cube.xyz, np.float32)
    axis = np.abs(p).argmin(axis=1)
    side, top = np.where(p[:, 0] >= 0, 1, -1), np.where(p[:, 1] >= 0, 1, -1)
    # Metres clockwise round the face, so a row of spots walks round the corner
    walk = np.select([axis == 0, axis == 1], [p[:, 0] * top, -p[:, 1] * side], p[:, 2]).astype(np.float32)
    front = p[:, 2] > 0.8
    f, b = np.flatnonzero(front), np.flatnonzero(~front)  # the crowd's side gets everything
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "at": at, "x": p[f, 0], "y": p[f, 1],
            "walk": walk[f], "front": f, "back": b, "far": walk[b], "left": p[f, 0] < 0, "go": np.zeros(2), "goal": np.zeros(2), "beats": 0.0, "count": 0,
            "slide": np.zeros(2), "roll": 0.0, "aim": np.array([0.05, 0.9]), "to": np.array([0.05, 0.9]),
            "long": np.zeros(2), "hot": np.zeros(2), "who": 0}


def spots(walk, shift, pitch, r):
    gap = np.abs((walk - shift + pitch / 2) % pitch - pitch / 2)
    return np.clip((r - gap) / 0.03 + 0.5, 0, 1)


def nose(m, who, aim, long):
    """A long cone from a top front corner, turned down by ``aim`` (0 is along the beam)."""
    out = m["x"] + 1.3 if who == 0 else 1.3 - m["x"]
    down = 1.3 - m["y"]
    along = out * np.cos(aim) + down * np.sin(aim)
    off = np.abs(down * np.cos(aim) - out * np.sin(aim))
    wide = 0.36 - 0.17 * along / 3.6
    return np.clip((wide - off) / 0.04, 0, 1) * np.clip((long - along) / 0.06, 0, 1) * (along > -0.3)


def triangle(m, roll, r):
    d = np.max([m["x"] * np.cos(roll + k) + m["y"] * np.sin(roll + k) for k in (0, 2.0944, 4.1888)], axis=0) - r
    return np.clip(0.5 - d / 0.04, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["hot"][:] = 0
        m["go"][:] = m["goal"]
    # --- the march
    if ear.beat:
        m["count"] += 1
        m["goal"][0] += STEPS_LEFT[m["count"] % 4] * PITCH / 2
        m["goal"][1] += STEPS_RIGHT[m["count"] % 5] * PITCH / 2
    m["goal"] += (1 - s.drive) * step * np.array([0.05, 0.08])
    m["go"] += (m["goal"] - m["go"]) * (1 - np.exp(-step / 0.12))
    m["slide"] += step * np.array([0.16, -0.11])
    m["roll"] += step * 0.17
    whole, rgb = rgb, np.zeros((len(m["front"]), 3), np.float32)
    whole[m["back"]] = (spots(m["far"], m["go"][0], 2 * PITCH, 0.15) * 0.11 * alive * s.light)[:, None] * c["chalk"]
    storm = s.storm > 0.5 and s.drops > 0
    fat = 0.03 * ear.thump
    scene = s.scene % 4 if storm else 0
    if storm and scene != 2:
        # Two grids over each other. They agree in places, and those places wander.
        white = spots(m["walk"], m["slide"][0], 0.52, 0.10 + fat)
        blue = spots(m["walk"], m["slide"][1], 0.433, 0.10)
        burst = np.exp(-s.since / 1.2)
        wobble = 0.07 * np.sin(m["roll"] * 5.3)
        tri = triangle(m, m["roll"], 1.0 + wobble + 0.7 * burst)
        if s.drops > 1 or scene == 3:
            tri = np.abs(tri - triangle(m, -m["roll"] * 1.31 + 1.0, 0.98 - wobble))
        holes = 1 - spots(m["walk"], -m["slide"][0], 0.325, 0.075)
        rgb += ((1 - tri) * white * 0.62)[:, None] * c["chalk"]
        rgb += ((1 - tri) * blue * (1 - white) * 0.7)[:, None] * c["ink"]
        skin = c["yolk"] if scene != 1 else c["blush"]
        rgb += (tri * holes * (0.72 + 0.28 * ear.thump))[:, None] * skin
    else:
        quiet = 1 - s.drive
        r = 0.155 - 0.075 * quiet + fat
        black = spots(m["walk"], m["go"][0], PITCH, r)
        white = 1 - spots(m["walk"], -m["go"][1], PITCH, 0.115 + 0.10 * quiet - fat)
        flip = storm and ear.beats // 8 % 2  # the two men change coats
        mine = m["left"] != bool(flip)
        coat = np.where(mine, black, white * (0.62 - 0.3 * quiet))
        # The second man only walks on after the first has had the stage to himself
        if s.drops == 0 and s.opened < 16 and s.drive > 0.5:
            coat = coat * mine
        rgb += (coat * 0.75 * max(alive, 0.25))[:, None] * c["chalk"]
    # --- the noses
    if h.note:
        m["who"] = 1 - m["who"]
        w = m["who"]
        m["to"][w] = 0.02 + 1.5 * ((h.pitch * 1.7 + 0.31 * (m["count"] % 5)) % 1.0)
        m["hot"][w] = 1.0
    calm = 1 - s.drive
    feel = 0.75 + 0.7 * np.sin(m["roll"] * np.array([2.1, 1.7]) + np.array([0, 2.0]))
    want = m["to"] * (1 - calm) + feel * calm
    m["aim"] += (want - m["aim"]) * (1 - np.exp(-step / (0.10 + 0.4 * calm)))
    m["hot"] *= np.exp(-step / 1.1)
    m["long"] += ((0.45 + 3.35 * np.clip(2.2 * m["hot"] + 0.9 * calm * alive, 0, 1)) - m["long"]) * (1 - np.exp(-step / 0.14))
    out = [nose(m, w, m["aim"][w], m["long"][w]) for w in (0, 1)]
    both = np.maximum(*out)
    rgb *= (s.light * (1 - both))[:, None]  # a nose is in front of everything
    for w in (0, 1):
        rgb += (out[w] * (0.42 + 0.58 * m["hot"][w]) * max(alive, 0.2) * s.hero_light)[:, None] * c["nose"]
    whole[m["front"]] = rgb
