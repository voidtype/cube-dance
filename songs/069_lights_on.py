"""A tower block at dusk. The frame is cut into 72 flats, each one a window with hard sides and dark brick between.

The switch: every sung syllable flicks one window on, white-hot, at the height of the note. It cools to
the lamp that flat owns (tungsten, a blue telly, a pink bulb) and stays on, so the voice fills the building.
The lift: a small white car rides one stairwell, a floor a beat, and somebody gets out and turns a lamp on each bar.
The hush: in a breakdown neighbours go to bed one at a time, tellies flicker, and a car's headlights
slide past across the glass. Then the fuse blows and it's black.
The party: on the drop every second flat throws its switch and next door answers on the beat. Then the parties
start, one per bar, each in its own colour: curtains yanked open by the bass, neighbours joining in.
The second drop pulls the building off its foundations: whole rows of windows slide round the
frame in opposite directions, floor against floor, with two searchlights on the roof picking windows out.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, turned

API = 1
SONG = {"title": "Lights On", "artist": "MPH/AC Slater/Eloise Keeble", "bpm": 135, "seconds": 192}
SWATCHES = {"lamp": "#ff8a1c", "telly": "#2468ff", "bulb": "#ff1f78", "acid": "#a8ff1a", "switch": "#fff1d6"}
KNOBS = {"neighbours": Knob(1.0, 0.3, 1.8), "curtains": Knob(1.0, 0.4, 1.3)}
PADS = {"switch": Pad("fire", "switch"), "everyone": Pad("hold", "lamp")}
ROOMS = 6  # flats along each edge


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = np.clip((p[np.arange(cube.n), axis] + 1) / 2, 0, 0.9999)
    room = np.minimum((u * ROOMS).astype(int), ROOMS - 1)
    flat = g.edge * ROOMS + room
    n = 12 * ROOMS
    size = np.maximum(np.bincount(flat, minlength=n), 1)
    middle = np.stack([np.bincount(flat, cube.xyz[:, j], n) / size for j in range(3)], 1)
    lamps = cube.rng.choice(4, n, p=[0.62, 0.2, 0.14, 0.04])
    return {
        "hero": Hero("voice", 330, 1000), "bass": Hero("bass"), "score": Score(), "at": g, "u": u,
        "flat": flat, "pane": np.abs(u * ROOMS % 1 - 0.5) * 2, "odd": (np.arange(n) + np.arange(n) // ROOMS) % 2,
        "mid": middle, "apart": np.linalg.norm(middle[:, None] - middle[None], axis=2), "lamps": lamps,
        "row": np.where(axis == 1, 0, np.where(g.y > 0, 1, -1)), "wall": g.edge % 2,
        "posts": [np.flatnonzero(g.post | g.corner)[
            (np.hypot(g.x - a, g.z - b) < 0.25)[np.flatnonzero(g.post | g.corner)]]
            for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))],
        "rng": np.random.default_rng(69), "on": np.zeros(n), "glow": np.zeros(n), "hot": np.zeros(n),
        "age": np.zeros(n), "parties": [], "lift": 0.0, "to": 3, "shaft": 0, "beats": 0, "last": 0, "slide": 0.0,
        "car": 0.0, "clock": 0.0, "bed": 0.0, "home": 4.0, "quiet": False,
    }


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g, rng = m["hero"], m["at"], m["rng"]
    s = m["score"].follow(f, h)
    bass = m["bass"].hear(f.audio, s.ear, dt, s.span)
    step = dt / s.span
    if f.discontinuity:
        m["on"][:] = m["glow"][:] = m["hot"][:] = 0
        m["parties"].clear()
    alive = min(1.0, 4 * f.energy)
    flat, on, hot, age = m["flat"], m["on"], m["hot"], m["age"]
    bank = np.stack([c["lamp"], c["telly"], c["bulb"], c["acid"]])
    storm, second = s.storm > 0.6 and s.since < 900, s.drops >= 2 and s.drops % 2 == 0
    age += step
    m["clock"] += step

    def flick(i):
        on[i], hot[i], age[i] = 1, 1.0, 0

    # --- who's home ---------------------------------------------------------
    beat = s.ear.beat
    m["beats"] += beat
    bar = beat and m["beats"] % 4 == 0
    if s.drop:
        on[:] = 0
        m["parties"].clear()
        m["beats"] = 0
    if bar and not storm:
        # Somebody gets out of the lift and turns a lamp on
        away = np.abs(m["mid"][:, 1] - (m["to"] / 5 * 2.4 - 1.2)) + 0.5 * rng.random(72) + 9 * on
        flick(int(away.argmin()))
        m["to"] = int((m["to"] + rng.integers(1, 5)) % 6)
        if m["beats"] % 32 == 0:
            m["shaft"] = (m["shaft"] + 1) % 4
    if h.note and s.light > 0.02:
        # The voice throws a switch at its own height, never the same window twice running
        away = np.abs(m["mid"][:, 1] - (h.pitch * 2.4 - 1.2)) + 0.9 * rng.random(72) + 2 * hot
        flick(int(away.argmin()))
    if "switch" in f.pad and f.pad["switch"].pressed:
        for i in rng.choice(72, 6, replace=False):
            flick(i)
    # One more flat stays up each bar until the whole block is awake. A breakdown starts it over.
    quiet = s.calm > 4
    m["home"] = 4.0 if storm or f.discontinuity or quiet and not m["quiet"] else min(38.0, m["home"] + step / 3)
    m["quiet"] = quiet
    most = 7 if storm else m["home"]
    if on.sum() > most * f.knob["neighbours"]:
        m["bed"] += step
        if m["bed"] > 0.5:
            on[int((age * on).argmax())] = 0  # whoever's been up longest goes to bed
            m["bed"] = 0
    m["glow"] += (on - m["glow"]) * (1 - np.exp(-dt / 0.05))
    hot *= np.exp(-step / 0.9)

    # --- the lamps ------------------------------------------------------------
    pane = m["pane"]
    glass = np.clip((0.74 - pane) / 0.05, 0, 1)
    tint = bank[m["lamps"]]
    flicker = np.where(m["lamps"] == 1, 0.7 + 0.3 * np.sin(m["clock"] * 2.1 + 5 * np.sin(m["clock"] * 0.9 + np.arange(72))), 1)
    lamp = m["glow"] * flicker * (0.72 - 0.34 * h.shine * s.hero_light) * alive
    if storm:
        lamp *= 0.35
    rgb += (glass * lamp[flat])[:, None] * tint[flat]

    # The lift car, a floor a beat, and its shaft barely there
    m["lift"] += (m["to"] / 5 - m["lift"]) * (1 - np.exp(-step / 0.7))
    if not storm and s.calm < 4:
        shaft = m["posts"][m["shaft"]]
        car = np.clip((0.055 - np.abs(g.up[shaft] - 0.04 - 0.92 * m["lift"])) / 0.012, 0, 1)
        rgb[shaft] += (car * alive * 0.9)[:, None] * c["switch"]
        rgb[shaft] += 0.05 * alive * (np.abs(g.up[shaft] * 24 % 1 - 0.5) < 0.2)[:, None] * c["telly"]

    # Headlights going past a quiet building: a leaning sheet, seen only in the glass
    if s.calm > 4:
        m["car"] = (m["car"] + step / 8) % 2
        way = 1 if m["car"] < 1 else -1
        gone = way * ((m["car"] % 1) * 3.6 - 1.8)
        beam = inside(np.abs(g.x * 0.8 + g.z * 0.6 + 0.35 * g.y - gone) - 0.13, 0.03) * glass
        rgb += (beam * 0.6 * min(1, (s.calm - 4) / 4) * alive)[:, None] * (c["switch"] if way > 0 else c["bulb"])

    # --- the block party ------------------------------------------------------
    odd = m["beats"] % 2
    pull = np.clip(0.3 + 0.65 * max(bass.level, s.ear.thump), 0, 0.84) * f.knob["curtains"]
    if storm and second and (s.since < 32 or s.scene % 2 == 0):
        # The building comes off its foundations: rows slide, posts go the other way
        m["slide"] += step * (0.35 + 1.3 * s.ear.thump)
        way = np.where(m["row"] == 0, np.where(m["wall"] == 1, 1, -1), m["row"])
        q = m["u"] * 4 + way * m["slide"]
        k = np.floor(q).astype(int)
        gap = np.abs(q % 1 - 0.5) * 2
        shown = (k % 2 == 0) * np.clip((min(pull, 0.8) - gap) / 0.06, 0, 1)
        colour = np.where((k // 2 % 2 == 0)[:, None], c["bulb"], c["acid" if s.scene % 4 else "lamp"])
        rgb += (shown * 0.85 * s.storm)[:, None] * colour
        for i in (0, 1):  # searchlights on the roof
            turn = m["clock"] * np.pi / 8 * (1 - 2 * i) + np.pi * i
            p = turned(f.cube.xyz, turn, 0.0, 0.0, (0, 1.3, 0))
            p = np.stack((p[:, 0], 0.55 * p[:, 2] - 0.83 * p[:, 1], 0.83 * p[:, 2] + 0.55 * p[:, 1]), 1)
            rgb += (inside(cone(p, 0.16), 0.03) * 0.9)[:, None] * c["telly"]
    elif storm and s.since < 16:
        # Every second flat, then next door answers
        mine = m["odd"][flat] == odd
        shown = mine * np.clip((max(pull, 0.45) - pane) / 0.06, 0, 1)
        rgb += (shown * 0.95)[:, None] * (c["lamp"] if odd == 0 else c["bulb"])
    elif storm:
        if bar or not m["parties"]:
            far = np.full(72, 3.0)
            for i, _ in m["parties"]:
                far = np.minimum(far, m["apart"][i])
            m["parties"].append((int((far + 0.8 * rng.random(72)).argmax()), len(m["parties"]) and
                                 (m["parties"][-1][1] + 1) % 4))
            del m["parties"][:-5]
        for j, (i, k) in enumerate(m["parties"]):
            newest = j == len(m["parties"]) - 1
            # It starts in one flat, and next door joins while the bass is up
            guests = m["apart"][i] < (0.5 + 0.55 * (m["beats"] % 4) / 3 if newest else 0.95)
            up = guests & ((m["odd"] == (odd + j) % 2) | (np.arange(72) == i))
            shown = up[flat] * np.clip((pull - pane) / 0.06, 0, 1)
            rgb += (shown * (1.0 if newest else 0.65))[:, None] * bank[k]
    if f.pad["everyone"].active:
        rgb += (glass * 0.8)[:, None] * c["lamp"]
    rgb *= s.light * (1 - 0.3 * h.shine * s.hero_light)

    # --- the voice ------------------------------------------------------------
    # A bare bulb: white across the whole window, sharp, then only the lamp is left
    wide = np.clip((0.86 - pane) / 0.04, 0, 1)
    rgb += (wide * (np.clip(hot * 1.3, 0, 1) * (hot > 0.12))[flat] * s.hero_light)[:, None] * c["switch"]
    np.clip(rgb, 0, 1, out=rgb)
