"""A combine harvester at midnight. Maize stands up every post in feverish yellow-green while two white
headlamps push in from the back rails and a barn-red reel turns between them. The chopped synth is the
reel: every stab kicks it round and its bats flare, whole crossbars at a time. Each phrase, one more row
falls to stubble. In a breakdown the machine idles, dust drifts in the lamps and the field goes dark. The
drop swings the spout out over a corner and a torrent of gold grain runs along the roof, over the side and
down into a growing heap. Each drop starts at another corner: the second and third empty the tank from two
sides at once, and after that it comes from all four.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "10. Illmerica (Extended Mix)", "artist": "", "bpm": 129.0, "seconds": 445}
SWATCHES = {"maize": "#a8e000", "leaf": "#3f8a00", "straw": "#c89a30", "lamp": "#fff4dc", "barn": "#d01408",
            "hot": "#ff5a1e", "grain": "#ff7600", "husk": "#ffd070"}
KNOBS = {"reel": Knob(1.0, 0, 1.5), "grain": Knob(1.0, 0.2, 1.5)}
PADS = {"pour": Pad("hold", "grain"), "cut a row": Pad("fire", "maize")}
SPOUTS = ((3, 7), (6, 2), (7, 6), (2, 3))  # along the roof from one corner, down at the next


class Weight:
    """Hears the bass come back after a rest, on the first kick. ``back`` is True on that frame."""

    def __init__(self):
        self.now = self.full = self.rest = self.sure = 0.0
        self.back = False

    def hear(self, f, loudest, beats):
        self.back = False
        wave = f.audio.wave
        if f.discontinuity:
            self.now = self.full = self.rest = self.sure = 0.0
        if wave is None or len(wave) < 64 or f.dt <= 0:
            return
        total = np.cumsum(np.asarray(wave, np.float64).mean(axis=1))
        n = max(1, len(total) // 10)
        low = np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n)))
        self.now += (low - self.now) * (1 - np.exp(-f.dt / (0.03 if low > self.now else 0.25)))
        self.full = max(self.now, self.full * np.exp(-beats / 700), 0.45 * loudest)
        part = self.now / max(self.full, 1e-3)
        self.sure = self.sure + f.dt if part > 0.62 else 0.0
        if self.sure > 0.06:
            self.back = self.rest > 8
            self.rest = 0.0
        elif part < 0.5:
            self.rest += beats


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    rows = [i for i, r in enumerate(cube.runs) if cube.posts[r.start]]
    row = np.full(cube.n, -1)
    for k, i in enumerate(cube.rng.permutation(rows)):
        row[cube.runs[i]] = k
    ways = []
    for a, b in SPOUTS:
        there, along = cube.route(a, b)
        keep = there[y[there] > 0.9]
        down, fall = cube.route(b, b ^ 2)
        way = np.full(cube.n, -1.0, np.float32)
        way[keep] = along[y[there] > 0.9]
        way[down] = np.where(fall > 0.12, 1 + fall + 0.35 * fall**2, 0.95)
        foot = cube.corner_xyz[b ^ 2]
        flat = np.abs(x - foot[0]) + np.abs(z - foot[2])
        rise = (y + 1.35) + 0.55 * flat
        run, heap = np.flatnonzero(way >= 0), np.flatnonzero((rise < 1.45) & (g.grain < 0.5))
        ways.append((run, way[run], g.lane[run].astype(np.float32), g.grain[run], heap, rise[heap].astype(np.float32)))
    return {"hero": Hero("stab", 300, 2000), "weight": Weight(), "age": 999.0, "drops": 0, "gap": 0.0, "score": Score(), "at": g, "row": row, "rows": len(rows),
            "x": x, "y": y, "z": z, "ways": ways, "tall": np.ones(len(rows)), "cut": 0, "count": 0, "sway": 0.0,
            "turn": 0.0, "goal": 0.0, "heat": 0.0, "lamp": -1.3, "flow": 0.0, "heap": 0.0, "pour": 0.0,
            "was": -1, "swing": 9.0, "dust": 0.0, "slug": 0.0}


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, x, y, z = s.ear, m["x"], m["y"], m["z"]
    if f.discontinuity:
        m.update(count=0, cut=0, heap=0.0, was=-1, pour=0.0, age=999.0, drops=0, gap=0.0)
        m["tall"][:] = 1
    way = 0 if f.freeze else -1 if f.reverse else 1
    b = f.dt / s.span
    alive = min(1.0, 4 * f.energy)

    # --- what's going on -------------------------------------------------------------
    w = m["weight"]
    w.hear(f, h.loudest, b)
    m["age"] += b
    landed = (w.back or s.drop) and m["age"] > 24
    if landed:
        m["drops"] += 1
        m["age"] = w.rest = 0.0
    # a flood for sixteen bars, then the tank is empty until next time
    age, resting = m["age"], w.rest > 6
    pouring = 0.0 if resting and age > 4 else np.clip((72 - age) / 8, 0, 1)
    pouring = pouring if pouring > m["pour"] else m["pour"] + (pouring - m["pour"]) * (1 - np.exp(-b / 0.6))
    m["pour"] = pour = max(pouring if pouring > 0.05 else 0.0, 1.0 * f.pad["pour"].held)
    calm = 1 - s.drive if age > 4 else 0.0
    # the longer the bass is away the darker the field, so the pour comes out of the night
    dark = np.clip((w.rest - 8) / 14, 0, 1)
    m["gap"] = 0.0 if age < 1 else m["gap"] + (dark - m["gap"]) * (1 - np.exp(-b / 2))
    night = 1 - 0.9 * m["gap"]
    if ear.beat and s.drive > 0.5:
        m["count"] += 1
        if m["count"] % 16 == 0:
            m["cut"] += 1
    if f.pad["cut a row"].pressed:
        m["cut"] += 1
    if s.calm > 24 and m["cut"] > 20:
        m["cut"] = 6  # another field
    if m["cut"] >= m["rows"] - 3:
        m["cut"] = 6
    want = np.where(np.arange(m["rows"]) < m["cut"], 0.0, 1.0)
    m["tall"] += np.clip(want - m["tall"], -1.5 * b, 0.06 * b)

    # --- the maize: every strip of a post is a stalk with leaves ------------------------
    m["sway"] += way * b * 0.25
    row = m["row"]
    tall = np.where(row >= 0, m["tall"][row], 0.0) * 1.9 - 0.95
    leaf = (3.6 * y + 0.35 * np.sin(TAU * (m["sway"] + g.lane)) + 9 * g.lane) % 1.0 < 0.36
    stalk = (row >= 0) * (y < tall)
    tip = stalk * (y > tall - 0.16) * (tall < 0.9)
    field = (0.55 + 0.25 * ear.thump * s.drive - 0.2 * calm - 0.2 * min(1.0, s.calm / 32)) * (1 - 0.86 * pour) * alive * night
    rgb += c["maize"] * (stalk * leaf * field)[:, None] + c["leaf"] * (stalk * ~leaf * 0.10 * field)[:, None]
    rgb += c["husk"] * (tip * 0.8 * field)[:, None]  # where the knife is
    stub = (row >= 0) * (tall < -0.6) * (y < -0.72) + (row < 0) * (y < -1.2) * ((9 * (x + z) + g.lane) % 1.0 < 0.16)
    rgb += c["straw"] * (stub * 0.45 * alive * night * (1 - 0.5 * pour))[:, None]

    # --- the headlamps come up the side rails, one crossing every eight bars ----------------
    to = 1.05 if calm > 0.6 else -1.2 + 2.4 * (m["count"] % 32) / 32
    gap = to - m["lamp"]
    m["lamp"] = lamp = -1.3 if gap < -1.5 else m["lamp"] + gap * (1 - np.exp(-b / 0.7))
    low = y < -0.9
    side = np.abs(x) > 0.9
    ahead = z - lamp
    bulb = low * side * (np.abs(ahead) < 0.15)
    throw = side * (ahead > 0.15) * (np.abs(y + 1.1) < 0.12 + 0.22 * ahead)
    on = alive * (1 - 0.7 * pour) * (0.4 + 0.6 * night)
    rgb += c["lamp"] * ((1.0 * bulb + 0.20 * throw * (g.grain > 0.45)) * on)[:, None]
    m["dust"] += way * b * 0.06
    mote = (g.grain * 40 + m["dust"] * (1 + g.lane)) % 1.0
    rgb += c["lamp"] * ((mote < 0.035) * (y < 0.4 + 0.5 * g.lane) * calm * 0.7 * alive * (ahead < 0.4))[:, None]

    # --- the spout and the grain ------------------------------------------------------------
    m["slug"] = max(m["slug"] * np.exp(-b / 0.35), h.level)
    m["flow"] += way * b * (0.55 + 0.75 * m["slug"])
    if landed or f.pad["pour"].pressed:
        m.update(heap=0.0, swing=0.0, was=-1)
    if pour > 0.05:
        n = 1 if m["drops"] < 2 else 2 if m["drops"] < 4 else 4
        first = max(0, m["drops"] - 1) % 4  # every drop from a new corner
        if first != m["was"]:
            m.update(was=first, swing=0.0, heap=0.0)
        m["swing"] += b
        m["heap"] = min(1.0, m["heap"] + b / 30)
        open_ = np.clip(m["swing"] / 0.4, 0, 1)
        for j in range(n):
            run, path, lane, grain, heap, rise = m["ways"][(first + j * (2 if n == 2 else 1)) % 4]
            n01 = (2.6 * path - 2.0 * m["flow"] + 0.55 * lane) % 1.0
            lump = (path < 6 * m["swing"]) * (n01 > (0.60 - 0.30 * m["slug"]) * min(1.0, m["swing"] / 6))
            spray = (path > 1) * (path < 6 * m["swing"]) * ((grain * 9 - 2 * m["flow"]) % 1.0 < 0.10)
            much = pour * k["grain"] * (0.7 if n == 4 else 1.0)
            rgb[run] += c["grain"] * ((lump * (0.80 + 0.40 * m["slug"]) + 0.6 * spray) * much)[:, None]
            rgb[run] += c["husk"] * (lump * (n01 > 0.90) * 0.75 * much)[:, None]
            hill = 0.35 + 1.0 * m["heap"]
            pile = 0.60 * (rise < hill) + 0.6 * (np.abs(rise - hill) < 0.05)
            rgb[heap] += c["grain"] * (pile * much)[:, None]
        # the arm itself, swung across the roof before anything comes out
        if open_ < 1:
            arm = -2.4 + 3.2 * open_
            line = (y > 0.9) * (np.abs(np.arctan2(z, x) - arm) < 0.13)
            rgb += c["lamp"] * (line * pour)[:, None]
    rgb *= s.light

    # --- the reel, kicked round by every stab ----------------------------------------------------
    if h.note:
        m["goal"] += 0.5
        m["heat"] = 1.0
    m["heat"] *= np.exp(-b / 0.45)
    m["goal"] += b * (0.10 + 0.10 * s.drive)
    m["turn"] += (m["goal"] - m["turn"]) * (1 - np.exp(-b / 0.12))
    hub = 0.35 * lamp
    dy, dz = y + 0.1, z - hub
    reach = np.hypot(dy, dz)
    off = np.abs((np.arctan2(dy, dz) / TAU * 5 + way * m["turn"] + 0.5) % 1.0 - 0.5) * TAU / 5 * reach
    heat = m["heat"]
    bat = off < 0.085 + 0.06 * heat
    glow = (0.45 + 0.75 * heat) * alive * s.hero_light * k["reel"] * (1 - 0.35 * pour)
    rgb *= (1 - bat * min(1.0, 1.0 * s.hero_light))[:, None]
    rgb += (c["barn"] + (c["hot"] - c["barn"]) * heat) * (bat * glow)[:, None]
    f.light("pour", c["grain"], 0.3 + 0.7 * pour)
