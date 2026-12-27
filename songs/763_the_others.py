"""Musical chairs with strangers, on the one loop of six edges that zigzags round the whole cube.

Seven ash-grey figures walk that loop in step with the drums, past small pale seats. The guitar is
the music: while it plays they walk, and when it cuts out they run for a seat. Whoever is left standing
goes dark for good, and a seat goes with them. When a game is down to its last chair, and
in the big chorus, there's only one, electric blue. Its
light floods out both ways along the loop, and everybody who was put out comes back at once as black gaps
in the blue, shoving towards it from both sides, thrown back by every kick. Later there are two chairs at opposite
ends, and the loop itself changes places with the one that crosses it.

It starts with one thin queue. When the drums and bass arrive everybody leaps to their feet, twice as big, and
across the way there's a second ring of strangers playing the same game upside down. In the chorus the blue spills
over onto that ring with every kick.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Others", "artist": "Dukes of Windsor", "bpm": 124.97, "seconds": 208}
SWATCHES = {"ash": "#a9a49c", "blue": "#0a4dff", "seat": "#bfe2ff"}
KNOBS = {"crowd": Knob(1.0, 0.2, 1.4), "chair": Knob(1.0, 0.2, 1.4)}
PADS = {"music stops": Pad("fire", "ash"), "one chair": Pad("hold", "blue")}
FINE = 300  # the loop is worked out this finely, for each edge
LOOP = (1, 3, 2, 6, 4, 5)  # round the cube without touching two opposite corners


def _loop(cube, flip):
    """Every light on six touching edges, and how far round the loop it is, 0 to 6."""
    idx, at = [], []
    for i in range(6):
        a, b = LOOP[i] ^ flip, LOOP[(i + 1) % 6] ^ flip
        led, along = cube.route(a, b)
        keep = (along > 0.02) & (along <= 0.98) | cube.edges[led]
        idx.append(led[keep]), at.append(i + along[keep])
    idx, at = np.concatenate(idx), np.concatenate(at)
    one, first = np.unique(idx, return_index=True)
    return one, (at[first] * FINE).astype(int) % (6 * FINE)


class Arrival:
    """True on the moment the drums and bass come in after a stretch without any low end."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.now = self.low = self.mid = self.top = self.thin = 0.0

    def hear(self, wave, dt, beats):
        if wave is None or len(wave) < 64 or dt <= 0:
            return False
        mono = np.asarray(wave).mean(axis=1)
        spec = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono))
        low, mid = float(np.sqrt(spec[1:6].sum())), float(np.sqrt(spec[8:80].sum()))
        self.now += (low - self.now) * (1 - np.exp(-dt / 0.05))
        self.low += (low - self.low) * (1 - np.exp(-dt / 0.6))
        self.mid += (mid - self.mid) * (1 - np.exp(-dt / 0.6))
        landed = self.thin > 12 and self.now > 0.45 * self.mid and self.now > 0.55 * self.top and self.now > 0.004
        self.top = max(self.top * np.exp(-dt / 200), self.low)
        thin = self.low < 0.35 * self.top or self.low < 0.25 * self.mid
        self.thin = 0.0 if landed else self.thin + beats if thin else max(0.0, self.thin - 2 * beats)
        return landed


def setup(cube):
    return {"hero": Hero("stab", 220, 1600), "score": Score(fade=False), "loops": [_loop(cube, k) for k in (0, 2, 6, 4)],
            "line": (np.arange(6 * FINE, dtype=np.float32) + 0.5) / FINE,
            "arrival": Arrival(), "up": 99.0, "other": 0.0, "met": False,
            "walk": np.arange(7) * 6 / 7, "from": np.arange(7) * 6 / 7, "to": np.arange(7) * 6 / 7, "in": np.ones(7),
            "seats": np.ones(6), "sat": np.zeros(6), "stop": 99.0, "played": 0.0, "quiet": 0.0, "pace": 0.0, "out": -1,
            "shove": 0.0, "press": 0.0, "clock": 0.0, "rings": [], "chair": 5, "last": 0.0, "gone": np.zeros(7)}


def _lay(rgb, loop, line):
    """Put the drawn loop on its lights. Where two loops share an edge the brighter one wins."""
    idx, place = loop
    rgb[idx] = np.maximum(rgb[idx], line[place])


def _apart(a, b):
    """The short way round from b to a, signed, -3 to 3."""
    return (a - b + 3) % 6 - 3


def _blocks(at, places, half, soft=40):
    """Hard-sided blocks on the loop, one column for each place."""
    gap = np.abs(np.subtract.outer(at, np.asarray(places, np.float32) % 6))
    np.minimum(gap, 6 - gap, out=gap)
    return np.clip((np.asarray(half, np.float32) - gap) * np.float32(soft), 0, 1)


def _stop(st):
    """The music stopped: nearest first, each takes a seat. One is left."""
    st["stop"], st["played"] = 0.0, 0.0
    seats = [i for i in range(6) if st["seats"][i] > 0.5]
    people = [i for i in range(7) if st["in"][i] > 0.5]
    st["from"] = st["walk"].copy()
    st["to"] = st["walk"].copy()
    pairs = sorted((abs(_apart(i + 0.5, st["walk"][p])), i, p) for i in seats for p in people)
    st["sat"][:] = 0
    done = set()
    for _, i, p in pairs:
        if p not in done and not st["sat"][i]:
            st["to"][p] = st["walk"][p] + _apart(i + 0.5, st["walk"][p])
            st["sat"][i] = 1
            done.add(p)
    left = [p for p in people if p not in done]
    st["out"] = left[0] if left else -1


def render(f, rgb):
    st, h, c, k = f.state, f.state["hero"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["arrival"].clear()
        st.update(stop=99.0, played=0.0, quiet=0.0, up=99.0, met=False)
    alive = min(1.0, 3 * f.energy)
    drop = s.storm > 0.6 and s.since < 900 and s.since < 96
    st["last"] = max(0.0, st["last"] - beats) if s.calm < 5 else 0.0  # the last round of a game, eight bars of it
    fight = drop or st["last"] > 0 or f.pad["one chair"].held
    st["clock"] += beats
    st["shove"] = 1.0 if ear.beat else st["shove"] * np.exp(-beats / 0.30)
    second = s.drops >= 2 and drop
    turn = int(s.scene) % 2 if second and fight else 0
    at = st["line"]  # one loop is drawn here, then laid on the cube twice
    line = np.zeros((len(at), 3), np.float32)

    st["up"] += beats
    if st["arrival"].hear(f.audio.wave, dt, beats):  # here come the drums: a new game, and everybody's on their feet
        st.update(up=0.0, stop=99.0, out=-1, played=0.0, met=True)
        st["seats"][:], st["in"][:], st["gone"][:], st["sat"][:] = 1, 1, 0, 0
        st["walk"] = np.arange(7) * 6 / 7 + st["walk"][0]
    leap = float(np.exp(-max(0.0, st["up"] - 4) / 2.0))
    st["met"] = st["met"] or s.opened > 64
    full = st["met"] and (s.drive > 0.5 or leap > 0.3)
    st["other"] += (full - st["other"]) * (1 - np.exp(-beats / (0.15 if full else 2.0)))

    if not fight:
        # --- walking, and the music stopping ------------------------------------------------
        st["quiet"] = st["quiet"] + beats if h.level < 0.30 else 0.0
        st["played"] += beats * (h.level > 0.3 and f.energy > 0.1)
        st["stop"] += beats
        cut = st["quiet"] > 0.3 and st["played"] > 6 or st["played"] > 9 and ear.beat
        if f.pad["music stops"].pressed or cut and st["stop"] > 7:
            _stop(st)
        w = st["stop"]
        if w < 4:
            run = np.clip(w / 0.7, 0, 1)
            st["walk"] = st["from"] + (st["to"] - st["from"]) * run * run * (3 - 2 * run)
            if st["out"] >= 0:
                st["gone"][st["out"]] = np.clip((w - 1.2) / 0.6, 0, 1)
        elif st["out"] >= 0:
            # out they go, and a seat with them
            st["in"][st["out"]] = 0
            seats = np.flatnonzero(st["seats"] > 0.5)
            if len(seats) > 1:
                st["seats"][seats[(st["out"] * 5) % len(seats)]] = 0
            else:  # one chair left, and everyone who was put out wants it
                st["last"], st["press"] = 32.0 * (s.calm < 5), 0.0
                st["seats"][:], st["in"][:], st["gone"][:] = 1, 1, 0
                st["walk"] = np.arange(7) * 6 / 7 + st["walk"][0]
            st["out"] = -1
            st["sat"][:] = 0
        else:
            # a step a beat: they move, then stand
            step = 0.10 + 1.0 * st["shove"] if ear.drive > 0.3 else 0.35
            st["walk"] = st["walk"] + beats * 0.42 * step * (0.35 + 0.65 * min(1, 1.4 * h.level)) * (-1 if f.reverse else 1)
        tense = np.clip((6 - s.togo) / 6, 0, 1) if s.togo < 6 else np.clip((s.calm - 14) / 10, 0, 0.8) if s.togo > 90 else 0.0
        tense = tense * (1 - leap)
        here = np.flatnonzero(st["in"] > 0.5)
        feet = 0.115 + 0.035 * np.sin(np.pi * st["clock"] + here * np.pi)  # legs apart, legs together
        feet = feet * (1 + 0.15 * (7 - len(here)))  # the fewer there are, the bigger they look
        feet = feet * (1 + 1.2 * leap) * (1.0 if st["met"] else 0.7)
        body = _blocks(at, st["walk"][here], feet)
        lone = (here == st["out"]) & (w < 4)
        bright = np.where(lone, 1.15 * (1 - st["gone"][here]), 0.5 + 0.42 * h.level if w >= 4 else 0.45) + 0.35 * leap
        line += c["ash"] * ((body * bright).max(axis=1) * alive * k["crowd"] * (1 - 0.6 * tense))[:, None]
        # the seats: two small legs each, blue while someone's on it
        keep = np.flatnonzero(st["seats"] > 0.5)
        frame = _blocks(at, keep + 0.5, 0.21) - _blocks(at, keep + 0.5, 0.155)
        full = st["sat"][keep] * (0.7 < w < 4)
        line += c["seat"] * ((frame * (1 - full)).max(axis=1) * (0.42 + 0.25 * ear.thump) * alive * (1 - tense))[:, None]
        line += c["blue"] * ((frame * full).max(axis=1) * 1.2 * alive)[:, None]
        if tense:  # before the chorus only the last chair is left on
            last = _blocks(at, [st["chair"] + 0.5], (0.15 + 0.09 * h.level) * (1.0 if st["met"] else 0.6))[:, 0]
            line += c["blue"] * (last * min(1.0, 2 * tense) * 1.3 * (0.6 + 0.4 * np.cos(np.pi * st["clock"]) ** 2))[:, None]
        st["press"] = 0.0
        _lay(rgb, st["loops"][turn], line)
        _lay(rgb, st["loops"][turn + 2], line * (0.85 * st["other"]))
        return

    # --- one chair -----------------------------------------------------------------------------
    st["seats"][:], st["in"][:], st["gone"][:], st["sat"][:] = 1, 1, 0, 0  # a new game after this
    st["stop"], st["out"], st["played"] = 99.0, -1, 0.0
    since = s.since if drop else 32 - st["last"] if st["last"] > 0 else st["press"]
    chair = (st["chair"] + 0.5 + 2 * int(s.scene)) % 6
    chairs = (chair, chair + 3) if second else (chair,)
    span = 1.5 if second else 3.0  # as far as you can get from a chair
    gap = np.min([np.abs(_apart(at, x)) for x in chairs], axis=0)
    side = np.sign(_apart(at, chair))
    flood = min(1.0, since / 0.8) * span
    st["press"] += beats
    if h.note:
        st["rings"] = st["rings"][-3:] + [0.0]
    st["rings"] = [x + beats for x in st["rings"] if x < 1.6]
    # blue, stepped so it thins out away from the chair
    lit = (gap < flood) * (0.42 + 0.50 * np.clip(1 - gap / span, 0, 1) + 0.18 * h.level)
    front = (np.abs(gap - flood) < 0.10) * (since < 0.9)
    for x in st["rings"]:
        lit = lit + 0.55 * (np.abs(gap - 1.9 * x) < 0.13) * np.exp(-1.2 * x)
    # the others: black gaps closing in for four bars, thrown back by the kick
    many = 2 if second else 4
    crowd = np.clip((st["press"] % 16) / 15, 0, 1)
    closest = 0.30 + 0.30 * st["shove"] * (0.4 + 0.6 * crowd)
    reach = span - closest
    queue = closest + reach * (np.arange(many) + 0.5 * (1 - crowd)) / many * (1.0 - 0.38 * crowd)
    queue = queue + 0.05 * np.sin(2.1 * st["clock"] + 1.7 * np.arange(many))
    off = np.abs(np.subtract.outer(gap, queue.astype(np.float32)) + 0.09 * side[:, None])  # the two sides aren't twins
    dark = np.clip(((0.13 if second else 0.17) + 0.03 * crowd - off) * 40, 0, 1).max(axis=1)
    line += c["blue"] * (lit * (1 - dark) * k["chair"] * 1.25)[:, None]
    line += c["seat"] * (front * 1.0)[:, None]
    # you can just make out their edges when they shove
    rim = np.clip(1 - np.abs(off - (0.17 if second else 0.21) - 0.03 * crowd) * 40, 0, 1).max(axis=1) * (1 - dark)
    line += c["ash"] * (rim * st["shove"] * (gap < flood) * 0.55 * k["crowd"])[:, None]
    seat = (gap < 0.20).astype(np.float32)
    line *= (1 - seat)[:, None]
    line += (c["seat"] * 0.55 + c["blue"] * 0.6) * (seat * (0.9 + 0.5 * h.level) * k["chair"])[:, None]
    _lay(rgb, st["loops"][turn], line)
    # it spills over onto the ring across the way, further with every kick
    spill = np.clip((flood * (0.45 + 0.40 * st["shove"]) - gap) * 12, 0, 1)
    _lay(rgb, st["loops"][turn + 2], line * (0.85 * spill)[:, None])
