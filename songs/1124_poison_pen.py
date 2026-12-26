"""A poison pen. A silver nib starts in a well of acid lime at one bottom front corner and writes along the frame in
slick curls: every shriek of the string riff is a scratch that throws it forward, and the ink stays wet behind it.
The page is plum, and wherever ink sits it smokes and goes lacy. Kicks tear a ring through the paper, snares shake
drips down the posts. At each chorus the page is eaten through and falls past in hot strips, one jolt a beat, and
only the writing is left standing, bright and dripping. Every eight bars there is a fresh sheet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Toxic", "artist": "Britney Spears", "bpm": 143.0, "seconds": 198}
SWATCHES = {"acid": "#a8ff00", "plum": "#7a0a78", "blush": "#ff1d6e", "nib": "#eaf4ff"}
# corner to corner, mostly round the front face, back to the well at the end
WAY = [1, 5, 7, 3, 1, 3, 2, 6, 7, 5, 4, 5, 7, 3, 1]


def setup(cube):
    g = Place(cube)
    strip = np.floor((g.x + 0.5 * g.z + 1.5) * 3.2).astype(int)
    pace = cube.rng.random(strip.max() + 1)
    return {"hero": Hero("lead", 600, 1900), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "way": np.asarray(cube.corner_xyz)[WAY].astype(np.float32),
            "strip": strip, "pace": pace, "slip": np.zeros(len(pace)), "goal": np.zeros(len(pace)),
            "lace": cube.rng.random(cube.n // 6 + 1)[np.arange(cube.n) // 6].astype(np.float32),
            "ink": np.zeros(cube.n, np.float32), "paper": np.ones(cube.n, np.float32),
            "front": np.where(g.z > 0.7, 1.0, 0.6).astype(np.float32),
            "along": 0.0, "to": 0.0, "curl": 0.0, "tears": [], "drips": [], "sheet": 0, "fresh": 9.0,
            "rng": np.random.default_rng(7)}


def nib(m, along, curl, size):
    """Where the point of the pen is: on its way along an edge, curling round it."""
    k = int(along) % (len(WAY) - 1)
    a, b = m["way"][k], m["way"][k + 1]
    axis = int(np.abs(b - a).argmax())
    p = a + (b - a) * (along % 1.0)
    p = p.copy()
    p[(axis + 1) % 3] += size * np.cos(curl)
    p[(axis + 2) % 3] += size * np.sin(curl)
    return p


def render(f, rgb):
    m, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["tears"].clear(), m["drips"].clear()
        m["ink"][:], m["paper"][:] = 0, 1
        m.update(along=0.0, to=0.0, fresh=9.0)
    alive = min(1.0, 3 * f.energy)
    fall = float(np.clip(s.storm * 1.6 - 0.5, 0, 1)) if s.drops else 0.0

    # --- the pen: it creeps, and each scratch of the strings throws it on
    m["to"] += beats * (0.10 + 0.08 * s.drive) * (alive > 0.2)
    if h.note:
        m["to"] += 0.16
    was = m["along"]
    m["along"] += (m["to"] - was) * (1 - np.exp(-beats / 0.15))
    ink = m["ink"]
    ink *= np.exp(-beats / (5.0 + 3.0 * fall))
    steps = 1 if m["along"] - was < 0.05 else 2
    for j in range(steps):
        at = was + (m["along"] - was) * (j + 1) / steps
        tip = nib(m, at, at * 2 * np.pi * 3, 0.05 + 0.05 * h.level)
        gap = np.sqrt(np.square(m["xyz"] - tip).sum(axis=1))
        if at * 3 % 1.0 < 0.42:  # the pen lifts between the curls, so it's handwriting and not an outline
            np.maximum(ink, np.clip((0.17 + 0.05 * ear.rumble - gap) * 16, 0, 1) * alive, out=ink)

    # --- the page: ink eats it. A new sheet comes down from the top every eight bars
    if s.scene != m["sheet"] or s.drop:
        m["sheet"], m["fresh"] = s.scene, 0.0
    m["fresh"] += beats
    paper = m["paper"]
    if m["fresh"] < 3:
        paper[g.up > 1 - m["fresh"] / 2] = 1
    smoke = np.clip(1.5 - gap / 0.7, 0, 1) + 0.5 * ink
    paper -= beats * smoke * (0.15 + 0.6 * m["lace"])
    paper += beats * 0.012
    np.clip(paper, 0, 1, out=paper)
    whole = paper > 0.35 + 0.6 * m["lace"]  # it goes in holes, not evenly
    page = whole * ((m["strip"] + (g.y > 0)) % 2 == 0) * m["front"]  # ruled in columns, so there is dark between

    # kicks tear a ring out from the nib
    if ear.kick:
        m["tears"].append(0.0)
    m["tears"] = [r + 2.6 * beats for r in m["tears"] if r < 2.8][-3:]
    tear = np.zeros(len(gap), np.float32)
    for r in m["tears"]:
        np.maximum(tear, (np.abs(gap - r) < 0.22) * (1 - r / 3.6), out=tear)
    rgb += (page * (0.30 + 0.12 * ear.voice) * alive * (1 - fall))[:, None] * c["plum"]
    rgb += (tear * m["front"] * (0.25 + 0.65 * s.drive) * alive * (1 - 0.7 * fall))[:, None] * c["blush"]

    # --- the chorus: the page comes away in strips, one jolt a beat, each at its own pace
    if ear.beat or ear.kick and s.drive > 0.5:
        m["goal"] += 0.16 + 0.30 * m["pace"]
    m["slip"] += (m["goal"] - m["slip"]) * (1 - np.exp(-beats / 0.16))
    if fall > 0.01:
        drop = (g.y * 0.5 + m["slip"][m["strip"]] + m["pace"][m["strip"]]) % 1.0
        strips = (drop < 0.40) * m["front"]
        torn = (drop < 0.07) * m["front"]  # the burning lower edge
        rgb += (strips * fall * alive * (0.42 + 0.4 * ear.thump))[:, None] * c["plum"]
        rgb += (torn * fall * alive)[:, None] * c["blush"]

    # --- drips shaken off by the snare, down whichever posts have ink above them
    if ear.snap and alive > 0.3:
        side = (1, 1) if m["rng"].random() < 0.4 else (-1, 1) if m["rng"].random() < 0.7 else (1, -1)
        m["drips"].append([side, 1.0, 0.0])
        if s.drive > 0.5:
            m["drips"].append([(-side[0], 1), 0.85, 0.0])
    keep = []
    drip = np.zeros(len(gap), np.float32)
    for d in m["drips"]:
        d[2] += 0.9 * beats
        d[1] -= d[2] * beats
        if d[1] > -1.3:
            keep.append(d)
            here = (g.x * d[0][0] > 0.72) & (g.z * d[0][1] > 0.72)
            np.maximum(drip, here * (g.y > d[1]) * np.clip(1 - (g.y - d[1]) / (0.25 + 0.5 * d[2]), 0, 1), out=drip)
    m["drips"] = keep[-6:]
    rgb *= s.light

    # --- the writing and the nib, on top of everything
    wet = np.maximum(np.clip(ink * 1.3 - 0.12, 0, 1) * (0.62 + 0.38 * max(h.level, fall)), drip * 0.95) * s.hero_light
    rgb *= (1 - 0.95 * np.clip(wet * 1.6, 0, 1))[:, None]
    rgb += wet[:, None] * c["acid"]
    well = np.clip((0.42 + 0.12 * ear.thump - np.sqrt(np.square(m["xyz"] - m["way"][0]).sum(axis=1))) * 12, 0, 1)
    rgb += (well * 0.6 * alive * s.hero_light)[:, None] * c["acid"]
    point = np.clip((0.24 + 0.14 * h.level - gap) * 14, 0, 1) * alive * s.hero_light * (0.55 + 0.45 * h.shine)
    rgb *= (1 - point)[:, None]
    rgb += point[:, None] * c["nib"]
