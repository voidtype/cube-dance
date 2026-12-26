"""The inner ear at sea. Three thin canals stand at right angles in the cube: the front square, the
left square and the roof. Each holds a slug of bile-green fluid with hard bright ends, and four cream
dashes on the posts are the ship's horizon, leaning like a deck. The fluid follows the lean late, and
every phrase it lags worse and swings wider. One canal is open at first, then two, then all three.
At the drop the horizon snaps dead level and stops. The fluid doesn't: it whips round all three
canals, peach at the front of each slug. Later it turns back on itself every bar, then breaks into
droplets. The second drop starts in droplets and runs hot peach, two canals against the third. Each note of the lead spits
a white-peach bubble out of a slug and away round its canal.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Emotion Sickness (Original Mix)", "artist": "Mat Zo", "bpm": 172.0, "seconds": 443}
SWATCHES = {"bile": "#7dff00", "deep": "#0b7a2a", "peach": "#ff5a26", "hot": "#ffc49a", "cream": "#fff2c8"}


def lap(u, v):
    """How far round a square loop, 0-1, at an even pace. 0 is the middle of the low side."""
    m = np.maximum(np.maximum(np.abs(u), np.abs(v)), 1e-6)
    u, v = u / m, v / m
    side = np.where(np.abs(v) >= np.abs(u), np.where(v < 0, u / 8, 0.5 - u / 8),
                    np.where(u > 0, 0.25 + v / 8, 0.75 - v / 8))
    return (side % 1.0).astype(np.float32)


def setup(cube):
    g = Place(cube)
    rings = []
    for wall, u, v in ((g.z, g.x, g.y), (-g.x, g.z, g.y), (g.y, g.x, -g.z)):
        i = np.flatnonzero(wall > 0.72)
        rings.append((i, lap(u[i], v[i])))
    return {"hero": Hero("lead", 420, 1300), "score": Score(), "at": g, "rings": rings,
            "stone": np.flatnonzero(g.gaps[:, 4] < 0.25), "posts": np.flatnonzero(cube.posts), "place": np.zeros(3), "speed": np.zeros(3),
            "beats": 0.0, "sick": 0.0, "lean": 0.0, "roll": np.zeros(2), "bubbles": [], "next": 0,
            "open": np.array([1.0, 0.0, 0.0]), "flash": np.zeros(3), "way": np.ones(3), "split": 0.0}


def render(f, rgb):
    s, c, g = f.state, f.colour, f.state["at"]
    h, score = s["hero"], s["score"]
    if f.discontinuity:
        s["bubbles"].clear()
        s["sick"], s["speed"][:] = 0.0, 0.0
    q = score.follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    step = min(beats, 0.25)
    s["beats"] += beats
    alive = min(1.0, 3 * f.energy)
    storm = q.storm if q.drops else 0.0
    spun = storm > 0.5
    second = q.drops > 0 and q.drops % 2 == 0
    scene = (q.scene + 2 * second) % 4 if spun else 0  # the second drop starts in droplets

    # The ship. Its roll gets wider each phrase and stops dead at the drop.
    if q.drop:
        s["sick"] = 0.0
        s["roll"][:] = 0.0
        s["way"][:] = (1, 1, -1) if q.drops % 2 == 0 else (1, 1, 1)
        s["speed"][:] = s["way"] * 0.75
        s["flash"][:] = 1.0
    if not spun:
        s["sick"] = min(1.0, s["sick"] + beats / 128)
    swell = 0.07 + 0.09 * s["sick"]
    if spun:
        s["roll"] *= np.exp(-beats / 0.15)
    else:
        aim = swell * np.array([np.sin(np.pi * s["beats"] / 4), np.sin(np.pi * s["beats"] / 5 + 1.1)])
        s["roll"] += (aim - s["roll"]) * (1 - np.exp(-beats / 0.6))
    lean = np.array([s["roll"][0], s["roll"][1], s["roll"][0] - s["roll"][1]])

    # The fluid: a late spring in calm water, a flywheel in the drop
    if spun:
        pace = 0.36 * s["way"]
        if scene == 1:  # turned back on itself every bar, one canal after another
            turn = np.array([(ear.beats + k) // 4 % 2 for k in range(3)])
            pace = pace * (1 - 2 * turn)
        elif scene == 2:
            pace = pace * 0.5
        elif scene == 3:
            pace = pace * np.array([1.0, -1.0, 0.5])
        s["speed"] += (pace - s["speed"]) * (1 - np.exp(-step / 0.9))
    else:
        gap = (lean - s["place"] + 0.5) % 1.0 - 0.5
        drag = 0.95 - 0.6 * s["sick"]
        s["speed"] += (np.array([0.62, 0.50, 0.42]) * gap - drag * s["speed"]) * step
        s["speed"] = np.clip(s["speed"], -0.3, 0.3)
    s["place"] = (s["place"] + s["speed"] * step * (-1 if f.reverse else 1)) % 1.0

    # Canals open as the song does: one, two, three. A breakdown goes back to one, then two.
    if spun:
        want = np.ones(3)
    elif q.drive < 0.5:
        want = np.array([1.0, float(q.calm > 32), float(q.calm > 64)])
    else:
        want = np.array([1.0, float(q.opened >= 32), float(q.opened >= 64 or q.drops > 0)])
    s["open"] += (want - s["open"]) * (1 - np.exp(-beats / (0.1 if spun else 1.5)))
    s["split"] += ((scene == 2) - s["split"]) * (1 - np.exp(-beats / 0.5))

    # A note flings a bubble off the leading end
    if h.note:
        k = s["next"] % 3
        while s["open"][k] < 0.4:
            k = (k + 1) % 3
        s["next"] = k + 1
        way = 1.0 if s["speed"][k] >= 0 else -1.0
        s["bubbles"] = s["bubbles"][-6:] + [[k, s["place"][k] + 0.12 * way, way, 0.0]]
        s["flash"][k] = 1.0
    s["flash"] *= np.exp(-beats / 0.5)
    for b in s["bubbles"]:
        b[3] += beats
    s["bubbles"] = [b for b in s["bubbles"] if b[3] < 2.0]

    half = 0.115 + 0.02 * ear.thump * q.drive + 0.02 * s["sick"] + 0.02 * storm
    body = c["peach"] if second and spun else c["bile"]
    end = c["bile"] if second and spun else c["peach"]
    quiet = c["deep"] * 0.35 + c["bile"] * 0.10
    for k, (i, around) in enumerate(s["rings"]):
        show = s["open"][k] * alive
        if show < 0.02:
            continue
        parts = 2 if s["split"] > 0.5 else 1
        off = ((around - s["place"][k]) * parts + 0.5) % 1.0 / parts - 0.5 / parts
        size = half * (0.62 if parts == 2 else 1.0)
        wet = np.flatnonzero(np.abs(off) < size + 0.006)  # only the lights the fluid touches
        off = off[wet]
        fluid = np.clip((size - np.abs(off)) * 90 + 0.5, 0, 1) * show
        front = off * (1 if s["speed"][k] >= 0 else -1) / size  # 1 at the leading end
        lip = np.clip((np.abs(off) - size + 0.022) * 120, 0, 1) * fluid
        tint = quiet * (1 - storm) + body * (0.55 * storm)
        # in the drop the first third of each slug is the other colour, with a hard white-hot lip
        nose = fluid * (front > 0.35) * (0.9 * storm)
        glow = np.stack((fluid - nose, nose, lip * ((1 - 0.75 * storm) * (0.75 + 0.25 * s["flash"][k])),
                         lip * (front > 0) * (storm * (0.5 + 0.5 * s["flash"][k]))), 1)
        rgb[i[wet]] += (glow @ np.stack((tint, end, c["bile"], c["hot"]))).astype(np.float32)

    # The horizon: a cream dash on each post, level with the deck
    p = s["posts"]
    level = 2.6 * (s["roll"][0] * g.x[p] + s["roll"][1] * g.z[p])
    dash = np.abs(g.y[p] - level) < 0.035 + 0.02 * ear.thump
    rgb[p] = np.where(dash[:, None], c["cream"] * (alive * (0.85 - 0.25 * storm)), rgb[p])

    # The kick knocks the little stone in the one corner no canal touches
    rgb[s["stone"]] += c["peach"] * (0.7 * ear.thump * q.drive * alive)

    rgb *= (1 - 0.35 * h.shine) * q.light
    for k, start, way, age in s["bubbles"]:
        i, around = s["rings"][k]
        where = start + way * 0.34 * (1 - np.exp(-1.6 * age))
        off = 0.026 * f.size - np.abs((around - where + 0.5) % 1.0 - 0.5)
        near = np.flatnonzero(off > 0)
        spot = np.clip(off[near] * 150, 0, 1) * np.exp(-age / 0.9)
        rgb[i[near]] += c["hot"] * (spot * 1.3 * alive * q.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
