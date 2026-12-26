"""A comet catcher. A block of blue smoke-like gel hangs in the frame, so thin it's hardly there, and
grains of comet streak into it from one corner of the sky.

Every grain comes from the same radiant corner, brakes hard and stops dead, and leaves the track real
stardust leaves: a carrot, four strips wide where it went in and one strip at the tip, with the gold
grain sitting on the end. The singer fires the bright ones, and how high the note is picks how high it
flies. In a breakdown there's only the gel, turning, and a grain now and then. The drop is the comet's
own tail, a volley from every depth at once, and those tracks stay lit like roots. When the bass comes
in the comet itself flies past with its tail open behind it, kicks throw pairs of grains at the crowd's
side and the snare knocks a shock through every track. Each time the weight comes back the radiant has
moved to the opposite front corner, so the whole frame grows the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Stardust", "artist": "S.P.Y, BCee", "bpm": 175.0, "seconds": 286}
SWATCHES = {"gel": "#1a3cff", "glow": "#57b6ff", "gold": "#ffae1c", "root": "#c23a06", "grain": "#fff3cf"}
MOST = 28


class Weight:
    """Whether the bass is really there, for the deck's phrases don't say. ``came`` as it returns."""

    def __init__(self):
        self.low = self.all = 0.0
        self.long, self.on, self.off_for, self.came, self.full = 1e-3, False, 99.0, False, 0.0

    def hear(self, f, beats):
        w = f.audio.wave
        self.came = False
        if w is None or len(w) < 64 or f.dt <= 0:
            return self
        mono = np.asarray(w).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        low = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        self.low += (low - self.low) * (1 - np.exp(-beats))
        self.all += (float(np.sqrt(np.square(mono).mean())) - self.all) * (1 - np.exp(-beats / 2))
        self.long = max(self.all, self.long * np.exp(-f.dt / 300), 0.02)
        share = self.low / self.long
        was, self.on = self.on, share > (0.24 if self.on else 0.32)
        self.off_for = 0.0 if was else self.off_for + beats
        self.came = self.on and not was and self.off_for > 12
        self.full += (self.on - self.full) * (1 - np.exp(-beats / (1 if self.on else 3)))
        return self


def setup(cube):
    # Every edge as a way in, pointing away from the radiant corner, once for each radiant
    ways = []
    for home in (3, 5):  # top left and bottom right of the crowd's side
        found = []
        for a in range(8):
            for bit in (4, 2, 1):
                if (a ^ home) & bit:
                    continue  # this one points back at the radiant
                idx, along = cube.route(a, a ^ bit)
                off = [k for k in range(3) if k != (4, 2, 1).index(bit)]
                outer = np.abs(cube.xyz[idx][:, off]) > 1.15
                order = cube.rng.permutation(4)
                strip = order[outer[:, 0] * 2 + outer[:, 1]]  # four strips to an edge
                middle = cube.corner_xyz[a].copy()
                middle[(4, 2, 1).index(bit)] = 0
                found.append((idx, along.astype(np.float32), strip.astype(np.float32), middle, a, bit))
        # The crowd's four edges first, then the rest, each from low to high
        found.sort(key=lambda w: (w[3][2] < 1, w[3][1]))
        ways.append(found)
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": Place(cube), "weight": Weight(),
            "ways": ways, "side": 0, "grains": [], "wait": [], "turn": 0.0, "comet": 99.0, "rings": [],
            "next": 0, "breath": 9.0, "rng": cube.rng, "volley": 0.0, "shock": 9.0}


def fire(s, way, stop, size, life, wait=0.0, sung=False):
    s["wait"].append([wait, dict(way=int(way), side=s["side"], stop=float(stop), size=size, life=life, age=0.0,
                                 sung=sung, rung=False)])


def volley(s, life):
    """All twelve edges and every depth, one after another inside a beat and a half."""
    for way in range(12):
        fire(s, way, 0.55 + 0.38 * s["rng"].random(), 1.4, life if way < 4 else life / 2, wait=0.10 * way if way > 3 else 0.0)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    w = st["weight"].hear(f, beats)
    alive = min(1.0, 3 * f.energy)
    rng = st["rng"]
    if f.discontinuity:
        st["grains"].clear(), st["wait"].clear(), st["rings"].clear()
        st["comet"], st["weight"], st["volley"] = 99.0, Weight(), 0.0

    # --- what gets fired -----------------------------------------------------------------
    heavy, calm = w.full, 1 - max(s.storm, w.full)
    hush = float(np.clip((8 - s.togo) / 6, 0, 1))  # the sky empties just before a chorus
    if w.came:
        st["side"] ^= 1
        st["comet"] = 0.0
    if s.drop or w.came:
        st["volley"] = 1.0
        volley(st, 12.0)
    st["volley"] *= np.exp(-beats / 3)
    st["comet"] += beats
    if w.on and st["comet"] > 32 and ear.beat:
        st["comet"] = 0.0  # it comes round every eight bars
    st["breath"] += beats
    if h.note and alive > 0.15 and st["breath"] > 0.9 + 1.0 * calm:
        st["breath"] = 0.0
        fire(st, np.clip(int(h.pitch * 4), 0, 3), 0.62 + 0.33 * rng.random(), 1.3, 6.0, sung=True)
    if ear.beat and alive > 0.15 and hush < 0.5 and (s.drive > 0.4 or s.storm > 0.4 or heavy > 0.3):
        st["next"] += 1
        n = st["next"]
        if heavy > 0.3:  # two on the crowd's side and one behind them, every beat
            for way in (n % 4, (n + 2) % 4, 4 + n * 3 % 8):
                fire(st, way, 0.6 + 0.38 * rng.random(), 1.15, 3.6)
        elif s.storm > 0.4 or n % 2 == 0:
            fire(st, n % 4, 0.5 + 0.45 * rng.random(), 1.0, 4.5)
            fire(st, 4 + n * 3 % 8, 0.5 + 0.45 * rng.random(), 0.9, 4.5)
    if ear.snap and (heavy > 0.3 or s.storm > 0.4):
        st["shock"] = 0.0
    st["shock"] += beats
    for one in st["wait"]:
        one[0] -= beats
    st["grains"] = (st["grains"] + [x for t, x in st["wait"] if t <= 0])[-MOST:]
    st["wait"] = [one for one in st["wait"] if one[0] > 0][-MOST:]

    # --- the gel: a block hung in the frame, barely there ----------------------------------
    st["turn"] += beats * (0.035 + 0.03 * s.storm)
    block = turned(f.cube.xyz, st["turn"], 0.35 + 0.15 * np.sin(st["turn"] * 0.7), 0.25)
    d = box(block, 1.45, 0.62, 1.05)
    blue = inside(d, 0.05) * (0.08 + 0.12 * heavy * ear.rumble) + skin(d, 0.15) * (0.45 + 0.4 * h.level)
    blue *= 1 - 0.75 * hush
    ice = white = np.zeros(g.n, np.float32)

    # --- the comet and its tail ------------------------------------------------------------
    if st["comet"] < 9:
        home = f.cube.corner_xyz[(3, 5)[st["side"]]]
        way = -home / np.linalg.norm(home)
        off = np.array([0.45, 0.35, 0.45]) * np.sin(st["comet"] * 0.5)
        head = home * 1.15 + way * 5.2 * (st["comet"] / 9) + off
        rel = (f.cube.xyz - head).astype(np.float32)
        back = -(rel @ way.astype(np.float32))  # metres behind the head
        far = np.einsum("ij,ij->i", rel, rel)
        wide = np.sqrt(np.maximum(far - back * back, 0))
        tail = (back > 0) * skin(wide - 0.12 - 0.42 * back, 0.17) * np.exp(-np.maximum(back, 0) / 2.4)
        fill = (back > 0) * inside(wide - 0.12 - 0.42 * back, 0.03) * 0.10
        ice = (tail + fill) * (0.55 + 0.45 * ear.rumble)
        white = inside(np.sqrt(far) - 0.36, 0.03)

    # --- a blue ring opens in the gel where a sung grain stopped ----------------------------
    for ring in st["rings"]:
        ring[0] += beats
        ice = ice + skin(ball(f.cube.xyz - ring[1], 0.15 + 0.55 * ring[0]), 0.10) * (0.75 * (1 - ring[0] / 2.5))
    st["rings"] = [r for r in st["rings"] if r[0] < 2.4][-2:]
    paint = np.stack((c["gel"], c["glow"], c["grain"])).T * (alive * s.light * (1 - 0.35 * h.shine))
    rgb += (paint @ np.stack((blue, ice, white)).astype(np.float32)).T

    # --- the tracks and the grains on their ends ----------------------------------------------
    keep, seen, sheets = [], {}, {}
    for x in reversed(st["grains"]):
        x["age"] += beats
        age, life, key = x["age"], x["life"], (x["side"], x["way"])
        seen[key] = seen.get(key, 0) + 1
        if age > life or seen[key] > (2 if x["way"] < 4 else 1):
            continue  # the newest two on the crowd's edges, one on the others
        keep.append(x)
        idx, along, strip, _, a, bit = st["ways"][x["side"]][x["way"]]
        if key not in sheets:
            sheets[key] = np.zeros((3, len(idx)), np.float32)
        root, gold, white = sheets[key]
        tip = x["stop"] * (1 - np.exp(-3.2 * age))  # fast in, then it brakes
        wide = 0.022 * x["size"] * f.size
        end = int(np.searchsorted(along, tip + 2 * wide))
        start = int(np.searchsorted(along, tip - 2 * wide))
        u = along[:end]
        fade = (1 - 0.7 * hush) * min(1.0, (life - age) / (0.35 * life)) * x["size"] * (s.hero_light if x["sung"] else s.light) * alive
        # one strip reaches the tip, the others stop short: a carrot
        near = u / max(tip, 0.05)
        hot = np.exp(-age / 0.8)
        glow = np.clip((tip * (1 - 0.3 * strip[:end]) - u) * 40, 0, 1) * (0.24 + 0.7 * near**2 + 0.45 * hot)
        # the snare's shock runs from the radiant to the far end inside a beat
        glow *= 1 + 1.3 * np.clip(1 - np.abs(u - 1.3 * st["shock"]) / 0.16, 0, 1)
        glow *= fade * (0.75 + 0.7 * hot + 0.3 * st["volley"])
        mix = np.clip(near * (0.35 + 0.65 * hot) + 0.5 * hot, 0, 1)
        root[:end] += glow * (1 - mix)
        gold[:end] += glow * mix
        white[start:end] += np.clip(1.6 - np.abs(along[start:end] - tip) / wide, 0, 1) * ((0.5 + 0.75 * hot) * fade)
        if x["sung"] and not x["rung"] and age > 0.7:
            x["rung"] = True
            spot = f.cube.corner_xyz[a].astype(np.float64).copy()
            spot[(4, 2, 1).index(bit)] *= 1 - 2 * x["stop"]
            st["rings"].append([0.0, spot])
    st["grains"] = keep[::-1]
    paint = np.stack((c["root"], c["gold"], c["grain"])).T
    for (side, way), sheet in sheets.items():
        rgb[st["ways"][side][way][0]] += (paint @ sheet).T
