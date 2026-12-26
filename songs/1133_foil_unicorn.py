"""A silver gum wrapper lies folded in the front left corner of a wet teal night, and black towers
slide past above it. Every synth note bends one crease. While the drums play it unfolds, facet by
facet, over the front of the cube, its hooves striking the posts on the kick and its creases cracking
white on the snare. Before the drop it folds itself back to a scrap. The drop throws it open to the
size of the cube: hard silver triangles with orange flame light rolling over them, a twisted horn up
the front right post, and once in a while it stops, turns its head, and two orange eyes look at you.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bladerunner", "artist": "Fred V & Grafix", "bpm": 174, "seconds": 363}
SWATCHES = {"foil": "#cfe0ff", "flame": "#ff5a08", "neon": "#00b8a4", "horn": "#fff4dc"}
FACETS = 64


def setup(cube):
    at, rng = Place(cube), cube.rng
    # Seeds: a few packed into the scrap's own corner, the rest spread over the frame
    home = np.flatnonzero(at.gaps[:, 1] < 0.36)
    seeds = np.concatenate((rng.choice(home, 9, replace=False), rng.choice(cube.n, FACETS - 9, replace=False)))
    spot = cube.xyz[seeds].astype(np.float32)
    gap = np.linalg.norm(cube.xyz[:, None] - spot[None], axis=2)
    facet = gap.argmin(axis=1)
    two = np.partition(gap, 1, axis=1)[:, :2]
    normal = spot / np.linalg.norm(spot, axis=1, keepdims=True) + 0.75 * rng.standard_normal((FACETS, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    front = at.z > 0.75
    hoof = [np.flatnonzero(at.post & (at.y < -0.38) & (at.x * a > 0) & (at.z * b > 0))
            for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    street = (at.x + 0.35 * at.z + 1.35) * 2.2          # towers at the back slide a little behind
    return {"hero": Hero("lead", 300, 1150), "score": Score(), "at": at, "facet": facet,
            "crease": ((two[:, 1] - two[:, 0]) < 0.055).astype(np.float32),
            "normal": normal, "far": np.linalg.norm(spot - cube.corner_xyz[1], axis=1) / 2.6,
            "order": np.argsort(np.linalg.norm(spot - cube.corner_xyz[1], axis=1)),
            "tops": rng.uniform(0.0, 2.6, 97).astype(np.float32), "street": street,
            "wet": np.flatnonzero((at.y < -0.7) & ~at.post), "post": np.flatnonzero(at.post & front & (at.x > 0)),
            "eyes": [np.flatnonzero(at.corner & front & (at.y > 0.6) & (at.x * a > 0)) for a in (-1, 1)],
            "hoof": hoof, "step": 0, "stamp": np.zeros(4), "open": np.zeros(FACETS), "glint": np.zeros(FACETS),
            "bend": 0, "reach": 0.3, "slide": 0.0, "roll": 0.0, "turn": 0.0, "horn": 0.0, "twist": 0.0, "crack": 0.0}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    fold = float(np.clip((14 - s.togo) / 9, 0, 1))      # folding back up before a drop
    look = s.storm > 0.6 and 28 <= s.since % 64 < 32    # it turns its head
    if f.discontinuity:
        m["glint"][:], m["stamp"][:], m["reach"] = 0, 0, 0.3

    # How far from its corner the foil has unfolded, in cube edges
    if s.storm > 0.6:
        goal = 2.0
    elif s.drive > 0.5:
        goal = 0.5 + 0.2 * min(4, s.opened // 32)
    else:
        goal = 0.36 + 0.22 * h.held * min(1, s.opened / 64)
    goal += (0.27 - goal) * fold
    m["reach"] += (goal - m["reach"]) * (1 - np.exp(-beats / (0.12 if s.since < 4 else 2.5)))
    m["open"] += ((m["far"] < m["reach"]) - m["open"]) * (1 - np.exp(-beats / (0.1 if s.since < 4 else 0.25)))

    # A note bends one crease, a snare cracks a handful
    m["glint"] *= np.exp(-beats / 0.8)
    room = max(3, int((m["far"] < m["reach"]).sum()))
    if h.note:
        m["bend"] += 1
        m["glint"][m["order"][[m["bend"] * 5 % room, (m["bend"] * 5 + 2) % room]]] = 1.0
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.35)
    if ear.snap and s.drive > 0.4:
        m["bend"] += 1
        m["glint"][m["order"][(m["bend"] * 7 + np.arange(5) * 5) % room]] = 0.9
    m["stamp"] *= np.exp(-beats / 0.55)
    if ear.kick and s.drive > 0.4:
        m["step"] += 1
        m["stamp"][[m["step"] % 2, 2 + m["step"] % 2]] = 1.0

    # --- the wet city: neon sky, black towers sliding by
    m["slide"] += beats * (0.10 + 0.22 * s.drive)
    way = m["street"] + m["slide"]
    sky = g.y > m["tops"][way.astype(int) % 97]
    city = 0.42 * alive * (1 - 0.75 * s.storm) * (1 - 0.8 * fold)
    rgb += (sky * city)[:, None] * c["neon"]
    wet = m["wet"]
    ripple = np.sin(9 * g.across[wet] + 1.7 * m["slide"]) * np.sin(23 * g.x[wet] - 4 * m["slide"]) > 0.35
    rgb[wet] += (ripple * city * 0.8)[:, None] * c["neon"]

    # --- the foil: each facet catches the light or it doesn't
    m["roll"] += beats * (0.05 + 0.12 * s.drive + 0.08 * s.storm) * (0.15 if look else 1)
    m["turn"] += ((1.5 if look else 0.0) - m["turn"]) * (1 - np.exp(-beats / 0.6))
    a, b = m["roll"] * 2.1 + m["turn"], m["roll"] * 1.3
    cool = m["normal"] @ np.array([np.sin(a) * 0.8, 0.45 * np.cos(b), np.cos(a) * 0.8])
    warm = m["normal"] @ np.array([-np.sin(a * 0.7 + 1), np.sin(b * 1.7), 0.6 * np.cos(a * 0.7 + 1)])
    silver = np.clip((cool - 0.60) / 0.06, 0, 1) * (0.35 + 0.35 * s.drive + 0.2 * ear.thump * s.drive)
    flame = np.clip((warm - 0.60) / 0.06, 0, 1) * (0.25 + 0.75 * ear.rumble) * max(s.storm, 0.7 * s.drive)
    silver = np.maximum(silver * (1 - flame), m["glint"]) * (0.35 if look else 1)
    flame = flame * (0.25 if look else 1)
    scrap = m["open"][:, None] * alive
    face = scrap * (silver[:, None] * c["foil"] + flame[:, None] * c["flame"])
    ridge = scrap * (0.09 + 0.91 * m["crack"] * s.drive) * c["foil"]
    here = m["facet"]
    skin = face[here]
    rgb *= 1 - 0.85 * scrap[here]                       # the foil hides the city behind it
    rgb += np.maximum(skin, ridge[here] * m["crease"][:, None])

    # --- hooves
    for k, lamp in enumerate(m["stamp"]):
        if lamp > 0.03:
            part = m["hoof"][k]
            rgb[part] = np.maximum(rgb[part], lamp * s.drive * (0.95 if k < 2 else 0.6) * c["foil"])
    rgb *= s.light

    # --- the horn, only ever earned by a drop
    m["horn"] += ((1.0 if s.storm > 0.6 else 0.0) - m["horn"]) * (1 - np.exp(-beats / 0.7))
    m["twist"] += beats * (0.35 + 1.2 * h.level)
    if m["horn"] > 0.02:
        part = m["post"]
        y = (g.y[part] + 0.75) / 1.5
        turn = (y * 4 + 0.5 * (g.x[part] - g.z[part]) * 3 - m["twist"]) % 1 < 0.55
        rgb[part] = ((y < m["horn"]) * np.where(turn, 0.6 + 0.4 * h.level, 0.04))[:, None] * c["horn"] * s.hero_light
    if m["turn"] > 0.05:
        for part in m["eyes"]:
            rgb[part] = min(1.0, m["turn"]) * c["flame"] * s.hero_light
    # The scrap itself glows with each note, even in the dark before the drop
    small = m["open"] * (m["far"] < 0.36) * (0.25 * alive + 0.75 * h.shine * h.level) * s.hero_light * (1 - s.storm)
    rgb += small[here][:, None] * c["foil"] * 0.6
    np.clip(rgb, 0, 1, out=rgb)
