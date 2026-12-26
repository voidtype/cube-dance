"""Two teleprinters hold a conversation across the front of the cube. Amber hammers punched-tape
letters along the top rail from the left; when its line is full the carriage flies back, the paper jumps
down the posts and mint answers along the bottom rail from the right.

At the drop they talk at once: both type on every rail from opposite corners, white where their words land on
each other, while the two papers are fed down and up the posts by kick and snare and shove against each other
at a white seam. Every eight bars the type size changes, and from the second drop they swap floors.
The MC's syllables, the kick and the snare are what press the keys.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Conversations - Breakage Remix", "artist": "Break/MC Fats/Cleveland Watkiss/Breakage", "bpm": 174.0,
        "seconds": 231}
SWATCHES = {"amber": "#ff8a00", "mint": "#2dffa0", "paper_a": "#5a1c00", "paper_m": "#003f38", "ink": "#fff4dc"}
COLS, HOLES, SLOTS = 16, 5, 11


class Printer:
    """One line being typed, and the lines already on its paper."""

    def __init__(self, side):
        self.side = side
        self.clear()

    def clear(self):
        self.line = np.zeros((COLS, HOLES), np.float32)
        self.sheet = np.zeros((SLOTS, HOLES), np.float32)
        self.at, self.back, self.slide, self.strike = 0, 9.0, 0.0, 0.0

    def feed(self, rng):
        self.sheet[1:] = self.sheet[:-1].copy()
        self.sheet[0] = letter(rng)
        self.slide = 1.0

    def type(self, rng, many=1):
        """True when the line is full and the carriage has to go back."""
        done = False
        for _ in range(many):
            if self.at >= COLS:
                self.at, self.back, done = 0, 0.0, True
                self.line *= 0.45
                self.feed(rng)
            self.line[self.place(self.at)] = letter(rng)
            self.at += 1
        self.strike = 1.0
        return done

    def place(self, k):
        return k if self.side == 0 else COLS - 1 - k


def letter(rng):
    holes = (rng.random(HOLES) < 0.62).astype(np.float32)
    holes[rng.integers(HOLES)] = 1.0
    return holes


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    rail = np.abs(at.y) > 0.78
    # Across the front and back from left to right, and along the sides from the front corner backwards
    along = np.where(axis == 2, (1 - at.z) / 2, (at.x + 1) / 2)
    side = axis == 2
    along = np.where(side & (at.x > 0), 1 - along, along)  # mint starts from the right front corner there too
    along = np.clip(along, 0, 0.9999)
    hole = at.run % HOLES
    ri = np.flatnonzero(rail)
    pi = np.flatnonzero(at.post & ~rail)
    kinds = []
    for count in (COLS, COLS // 2):  # small type and big type
        place = along[ri] * count
        col = place.astype(int)
        solid = (np.abs(place - col - 0.45) < 0.40).astype(np.float32)
        kinds.append((col * (COLS // count) * HOLES + hole[ri], solid))

    def inks(c):
        return np.stack([c[k] for k in ("amber", "mint", "paper_a", "paper_m", "ink")]).astype(np.float32)

    return {"hero": Hero("voice", 250, 1400), "score": Score(), "ri": ri, "pi": pi, "type": kinds, "inks": inks,
            "ink": np.zeros((cube.n, 5), np.float32), "r_along": along[ri].astype(np.float32),
            "r_front": np.where(at.z[ri] > 0.7, 1.0, 0.75).astype(np.float32), "r_up": np.where(at.y[ri] > 0, 1, -1),
            "p_y": at.y[pi].astype(np.float32), "p_hole": hole[pi],
            "a": Printer(0), "m": Printer(1), "who": 0, "seam": 0.0, "burst": 0.0, "duel": 0.0,
            "rng": cube.rng, "clash": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, rng, a, m = s.ear, st["rng"], st["a"], st["m"]
    beats = f.dt / s.span
    if f.discontinuity:
        a.clear(), m.clear()
        st.update(who=0, seam=0.0, burst=0.0, duel=0.0, clash=0.0)
    alive = min(1.0, 3 * f.energy)
    both = s.drops > 0 and ear.drive > (0.35 if st["duel"] > 0.5 else 0.55) or s.since < 16
    both = both and s.togo > 4
    st["duel"] += (both - st["duel"]) * (1 - np.exp(-beats / 0.4))
    duel = st["duel"]
    for p in (a, m):
        p.back += beats
        p.slide *= np.exp(-beats / 0.16)
        p.strike *= np.exp(-beats / 0.45)
        p.line *= np.exp(-beats / 40)
    st["clash"] *= np.exp(-beats / 0.5)

    # --- keys -----------------------------------------------------------------
    if s.drop:
        a.clear(), m.clear()
        st["burst"], st["clash"] = COLS * 1.0, 1.0
        for p in (a, m):
            for _ in range(SLOTS):
                p.feed(rng)
    if st["burst"] > 0:  # both slam out a whole line in the first beat
        before = int(st["burst"])
        st["burst"] = max(0.0, st["burst"] - beats * COLS)
        n = before - int(st["burst"])
        if n:
            a.type(rng, n), m.type(rng, n)
    elif both:
        if ear.kick or ear.beat:
            a.type(rng, 2), a.feed(rng)
            st["seam"] = max(-0.5, st["seam"] - 0.22)
        if ear.snap:
            m.type(rng, 3), m.feed(rng)
            st["seam"] = min(0.5, st["seam"] + 0.30)
            st["clash"] = 1.0
        if h.note:
            (a if h.pitch < 0.5 else m).type(rng, 2)
    else:
        n = (2 if ear.kick or ear.beat else 0) + (1 if ear.snap else 0) + (2 if h.note else 0)
        if n and alive > 0.1 and (a, m)[st["who"]].type(rng, min(n, 3)):
            st["who"] ^= 1  # the other one answers
    st["seam"] *= np.exp(-beats / 3)

    # Everything below is a list of how much of each ink every light gets, on rails and posts apart
    ri, pi = st["ri"], st["pi"]
    turn = -1 if s.drops >= 2 and s.drops % 2 == 0 else 1  # they swap floors for the second drop
    hold = float(np.clip(s.togo / 12, 0.2, 1))
    lamp = alive * s.light * (1 if both else (1 - 0.35 * (1 - duel) * (s.drops > 0)) * (0.4 + 0.6 * hold))
    ink = st["ink"]
    ink.fill(0)

    # --- the rails: what is being typed ---------------------------------------------
    big = s.drops > 0 and s.scene % 2 == 1
    col, solid = st["type"][big]
    run, shade, above = st["r_along"], st["r_front"], st["r_up"] == turn
    floor_a = np.where(above, 1.0, duel * (run < 0.5)).astype(np.float32)  # own floor, then a word in the other's
    floor_m = np.where(above, duel * (run >= 0.5), 1.0).astype(np.float32)
    words = []
    for p, floor in ((a, floor_a), (m, floor_m)):
        line = np.repeat(np.maximum(p.line[::2], p.line[1::2]), 2, axis=0) if big else p.line
        words.append(line.ravel()[col] * solid * floor * shade * ((0.55 + 0.45 * p.strike) * lamp))
    over = np.minimum(words[0], words[1])
    rail = np.stack((words[0] - 0.6 * over, words[1] - 0.6 * over, 0 * over, 0 * over, 0.9 * over), 1)

    # The hammers stand where the next letter goes, and a carriage flies back with a tail behind it
    for k, (p, floor) in enumerate(((a, floor_a), (m, floor_m))):
        light = None
        way = run if p.side == 0 else 1 - run
        if duel > 0.5 or k == st["who"]:
            head = (min(p.at, COLS - 1) + 0.5) / COLS
            light = (np.abs(way - head) < 0.045) * np.float32(0.45 + 0.65 * p.strike)
        if p.back < 1.2:
            gone = way - (1 - p.back / 0.8)
            tail = (gone > 0) * np.clip(1 - gone / 0.45, 0, 1) * min(1.0, (1.2 - p.back) * 3)
            light = tail if light is None else np.maximum(light, tail)
        if light is not None:
            light = light * floor * shade * np.float32(alive * s.hero_light)
            rail[:, k] += 0.45 * light
            rail[:, 4] += 0.55 * light
    ink[ri] = rail

    # --- the posts: the paper, fed a line at a time ---------------------------------
    reach = (0.70 + 0.30 * s.drive) * hold
    reach += (1 - reach) * duel
    seam = st["seam"] * duel
    y, hole = st["p_y"] * turn, st["p_hole"]
    post = np.zeros((len(pi), 5), np.float32)
    for k, (p, down, limit) in enumerate(((a, 1 - y, 1 - seam), (m, 1 + y, 1 + seam))):
        talking = duel + (1 - duel) * (1.0 if k == st["who"] else 0.45)
        slot = down * 5 + np.float32(p.slide)
        n = np.minimum(slot.astype(np.int32), SLOTS - 1)
        on = (down < limit * reach) * np.float32(talking * lamp)
        dots = p.sheet.ravel()[n * HOLES + hole] * (np.abs(slot - n - 0.45) < 0.34)
        post[:, k] = dots * on * (0.45 + 0.5 * p.strike) * (1 - 0.35 * np.minimum(down, 1))
        post[:, 2 + k] = on * (0.45 - 0.30 * duel + 0.25 * p.strike * (1 - duel))
    post[:, 4] = (np.abs(y - seam) < 0.07) * np.float32(duel * lamp * (0.35 + 0.65 * st["clash"]))
    ink[pi] = post
    rgb += ink @ st["inks"](c)
