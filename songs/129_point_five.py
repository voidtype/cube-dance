"""Five fireflies in a black field. Never more than five, but each gets braver, and they write figures.

Point five is also a half: a shy firefly only ever dares half an edge at a time. In the intro one of
them blinks alone, jumping half an edge on each sound it hears and leaving a short hard line that
dies behind it. Every sixteen beats another one wakes. When the beat leaves they stop jumping and
glide, cold blue, with their lamps breathing together and long trails, like a night photo.
Before a drop all five meet in one corner and look like a single point.

The drop bursts out of that corner. From then on the five write together: each sound sends the next
firefly down one whole edge, so every figure has exactly five strokes (a five, a lasso, a chair, a
gate, a ring that is one stroke short) and only stands whole when all five have been brave. In the
next scene the sub cuts the ink in dashes, half on and half off. In the second drop they stop writing
and puff up into lanterns, five hollow balls that light the frame only where it cuts their skin, and
burn white where two of them overlap.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Ivy Lab - Point Five", "artist": "", "bpm": 136, "seconds": 205}
SWATCHES = {"lime": "#b4ff00", "amber": "#ff9a00", "jade": "#00e070", "rust": "#ff4a08", "straw": "#ffd83a",
            "ghost": "#1a62ff", "lamp": "#fbffd0"}
KNOBS = {"trail": Knob(1.0, 0.3, 2.5), "lamp": Knob(1.0, 0.5, 1.6)}
PADS = {"burst": Pad("fire", "lamp"), "lanterns": Pad("hold", "amber")}
FLIES = ("lime", "amber", "jade", "rust", "straw")

# Corners are numbered by sides: 4 is right, 2 is up, 1 is front. Five strokes each, in writing order.
BURST = ((7, 3), (7, 5), (7, 6), (3, 1), (6, 4))
FIGURES = (
    ((7, 3), (3, 1), (1, 5), (5, 4), (4, 0)),  # a five, folded round the cube
    ((5, 7), (7, 6), (6, 2), (2, 3), (3, 7)),  # a lasso on a post
    ((0, 1), (1, 3), (3, 7), (7, 6), (6, 4)),  # a ring round the waist, one stroke short
    ((2, 0), (0, 4), (4, 5), (5, 1), (1, 0)),  # a chair
    ((0, 2), (5, 7), (1, 3), (4, 6), (3, 2)),  # a gate: four posts and one lintel
    ((6, 4), (4, 0), (0, 1), (1, 3), (3, 2)),  # a hook
)


def setup(cube):
    return {
        "hero": Hero("lead", 330, 1000), "score": Score(), "at": Place(cube),
        "corner": np.asarray(cube.corner_xyz, np.float32), "xyz": np.asarray(cube.xyz, np.float32),
        "route": {(a, a ^ b): cube.route(a, a ^ b) for a in range(8) for b in (1, 2, 4)}, "rng": cube.rng,
        "far": np.square(cube.xyz).sum(axis=1, keepdims=True).astype(np.float32),
        "ink": np.zeros(cube.n, np.float32), "tint": np.zeros((cube.n, 3), np.float32),
        "a": [1, 7, 4, 2, 5], "b": [5, 3, 0, 3, 4], "u": np.zeros(5), "goal": np.zeros(5), "speed": np.ones(5),
        "lamp": np.zeros(5), "turn": 0, "figure": 0, "stroke": 5, "later": [], "wait": 9.0, "puff": np.zeros(5),
        "beats": 0.0, "crawl": 0.0, "calm": 0.0, "slam": 0.0, "bold": 0.0,
    }


def _next_edge(m, i):
    """At a corner a firefly picks a new way, never straight back."""
    was, m["a"][i] = m["a"][i], m["b"][i]
    ways = [w for w in (1, 2, 4) if m["a"][i] ^ w != was]
    m["b"][i] = m["a"][i] ^ ways[int(m["rng"].integers(2))]


def _write(m, i, stroke, beats):
    """Send firefly i down one whole edge."""
    m["a"][i], m["b"][i] = stroke
    m["u"][i], m["goal"][i], m["speed"][i], m["lamp"][i], m["puff"][i] = 0.0, 1.0, 1 / beats, 1.0, 1.0


def render(f, rgb):
    m, g, c = f.state, f.state["at"], f.colour
    h, s = m["hero"], m["score"].follow(f, m["hero"])
    ear, step = s.ear, f.dt / s.span
    m["beats"] += step
    m["wait"] += step
    if f.discontinuity:
        m["ink"][:] = 0
        m["later"].clear()
        m.update(stroke=5, slam=0.0)
        m["goal"] = m["u"].copy()
    alive = min(1.0, 3 * f.energy)
    floating = s.drive < 0.45 and s.since > 8
    m["calm"] += (floating - m["calm"]) * (1 - np.exp(-step / 2))
    writing = s.drops > 0 and s.storm > 0.3 and not floating
    act = (s.scene + 2 * s.drops - 2) % 4  # figures, dashes, lanterns, dashes. A second drop opens on lanterns
    lanterns = f.pad["lanterns"].held or writing and s.since > 4 and act == 2
    m["bold"] += ((s.storm if s.drops else 0) - m["bold"]) * (1 - np.exp(-step / 2))
    awake = 5 if s.drops or floating else min(5, 1 + s.opened // 16)
    gather = s.togo < 6 and s.calm > 10

    # --- what each sound makes them do -----------------------------------------
    heard = (h.note or ear.kick or ear.snap) and m["wait"] > 0.22 and alive > 0.2
    m["slam"] *= np.exp(-step / 1.2)
    if s.drop or f.pad["burst"].pressed:
        m["ink"][:] = 0
        m["slam"], m["stroke"], m["wait"], m["calm"] = 1.0, 5, -2.0, 0.0  # hold the burst for two beats
        flip = 0 if s.drops % 2 else 2  # out of the top corner, next time up from the bottom one
        burst = [(p ^ flip, q ^ flip) for p, q in BURST]
        m["later"] = [(3, burst[3], 0.5), (4, burst[4], 0.5)]
        for i in range(3):
            _write(m, i, burst[i], 0.5)
    elif heard and writing:
        m["wait"] = 0.0
        if m["stroke"] >= 5:
            m["stroke"], m["figure"] = 0, (m["figure"] + 1) % len(FIGURES)
            m["ink"] *= 0.35  # the last figure goes as the first stroke of the next one lands
        i = m["stroke"]
        _write(m, i, FIGURES[m["figure"]][i], 0.45)
        m["stroke"] += 1
    elif heard and not floating and not gather:
        m["wait"] = 0.0
        i = m["turn"] = (m["turn"] + 1) % awake
        if m["u"][i] > 0.99:
            _next_edge(m, i)
            m["u"][i] = 0.0
        m["goal"][i] = 0.5 if m["u"][i] < 0.49 else 1.0  # half an edge, no more
        m["speed"][i], m["lamp"][i], m["puff"][i] = 1.6, 1.0, 1.0
    elif h.note and floating:
        i = m["turn"] = (m["turn"] + 1) % 5
        m["lamp"][i] = 1.0
    left = []
    for i, stroke, wait in m["later"]:
        if wait <= step:
            _write(m, i, stroke, 0.5)
        else:
            left.append((i, stroke, wait - step))
    m["later"] = left

    # --- fly, and leave ink behind ---------------------------------------------
    keep = (0.7 + 1.3 * min(1, awake / 5) + 2.5 * m["bold"] + 1.4 * m["calm"]) * f.knob["trail"]
    m["ink"] *= np.exp(-step / keep)
    for i in range(awake):
        if floating and not gather:
            m["speed"][i], m["goal"][i] = 0.19 + 0.025 * i, 1.0
            if m["u"][i] >= 0.999:
                _next_edge(m, i)
                m["u"][i] = 0.0
        was = m["u"][i]
        now = m["u"][i] = min(max(was, m["goal"][i]), was + m["speed"][i] * step)
        if now > was:
            pixels, along = m["route"][m["a"][i], m["b"][i]]
            lo, hi = np.searchsorted(along, (was if was > 0 else -1, now if now < 1 else 2))
            part = pixels[lo:hi]
            m["ink"][part] = 0.55 if floating else 1.0
            m["tint"][part] = c[FLIES[i]] * (1 - 0.85 * m["calm"]) + c["ghost"] * 0.85 * m["calm"]
    m["lamp"] *= np.exp(-step / 1.1)
    m["puff"] *= np.exp(-step / 1.6)
    u = m["u"][:, None]
    where = m["corner"][m["a"]] * (1 - u) + m["corner"][m["b"]] * u
    if gather:
        pull = float(np.clip((6 - s.togo) / 4, 0, 1)) ** 2
        where = where + (m["corner"][7 if s.drops % 2 == 0 else 5] - where) * pull

    ink = m["ink"] * (0.8 if writing else 0.65)
    ink[m["ink"] < 0.2] = 0  # a line ends, it doesn't smear
    # The sub cuts the lines in half: dashes, half on and half off, crawling with the bass
    m["crawl"] += step * (0.15 + 0.5 * ear.rumble)
    if writing and act % 2 == 1:
        saw = (g.x + g.y + g.z) * 1.5 + m["crawl"]
        ink = ink * np.where(saw % 1 < 0.5, 1.0, 0.06)
    if lanterns:
        ink = ink * 0
    rgb += m["tint"] * (ink * alive)[:, None]

    where = where.astype(np.float32)
    gap = np.sqrt(np.maximum(0, m["far"] + np.square(where).sum(axis=1) - 2 * m["xyz"] @ where.T))
    if lanterns:
        size = 0.5 + 0.9 * m["puff"]
        full = gap < size
        shell = full & (gap > size - 0.3)
        for i, name in enumerate(FLIES):
            rgb[shell[:, i]] = c[name] * (0.45 + 0.45 * m["puff"][i]) * alive
        rgb[full.sum(axis=1) >= 2] = c["lamp"] * (0.35 + 0.55 * ear.thump) * alive
    rgb *= s.light

    # --- the lamps themselves, last and brightest --------------------------------
    breath = 0.5 - 0.5 * np.cos(m["beats"] * np.pi / 4)  # they breathe in time with each other
    for i in range(awake):
        # A shy lamp goes out between blinks. A brave one stays on.
        rest = 0.12 + 0.05 * awake + 0.2 * m["bold"] + 0.45 * m["calm"] * breath
        glow = max(rest, m["lamp"][i], 0.8 * h.level if i == m["turn"] else 0)
        size = (0.13 + 0.02 * awake + 0.10 * m["lamp"][i] + 0.10 * m["calm"] * breath + 0.22 * m["slam"]) * f.knob["lamp"]
        d = gap[:, i]
        halo, core = d < size, d < size * 0.55
        tint = c[FLIES[i]] * (1 - 0.5 * m["calm"]) + c["ghost"] * 0.5 * m["calm"]
        rgb[halo] = np.maximum(rgb[halo], tint * glow * alive * s.hero_light)
        rgb[core] = np.maximum(rgb[core], c["lamp"] * glow * alive * s.hero_light)
