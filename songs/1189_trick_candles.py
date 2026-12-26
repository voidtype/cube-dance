"""The trick birthday candle that won't go out. One skinny pink and white stick stands on one post with a flame at
its wick that leaps on every sung syllable. A puff of cold air slides in along the rails and snuffs it; a red pinprick
sulks in the wick, magnesium crackles, and it's alight again, so the next puff comes from the other side.
The drop puts a candle on all eight corners and for six beats every wick throws golden showers over the frame: gusts take them in twos and threes and they relight behind the
blower's back. The second drop is a cheat: a fizzing fuse runs round the rails and lights them again in turn.
As long as the beat plays there's a cake under them: candy stripes that turn along the floor and spread from the middle of
each side on the kick. The snare makes the flames spit magnesium, one half of the cake and then the other, and the bass
is their glow, reaching along the roof and down the posts."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Trick Me", "artist": "Kelis", "bpm": 107.13, "seconds": 206}
SWATCHES = {"pink": "#ff2f86", "icing": "#ffe9df", "flame": "#ff7a08", "core": "#ffdf8a", "wick": "#ff1200",
            "magnesium": "#eaf4ff", "breath": "#4fb4ff", "smoke": "#5a5078"}
TALL = 0.86          # metres of stick
RING = (7, 6, 2, 3)  # the top corners in order round the cube, and the fuse's path
# Who gets blown out by each puff, by corner number, and which way the breath travels (axis, sign)
PAIRS = [((7, 5), (0, 1)), ((2, 0), (0, -1)), ((3, 1, 6), (2, 1)), ((4, 6), (2, -1))]
CROSS = [((7, 3, 5), (2, 1)), ((2, 6), (2, -1)), ((6, 4, 7), (0, 1)), ((1, 0, 3), (0, -1))]
SMALL = [((7, 1, 2, 4), (0, 1)), ((7, 1, 2, 4), (0, -1))]


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        rgb[lit if where is None else where[lit]] += np.outer(much[lit], tone).astype(np.float32)


class Candle:
    def __init__(self, cube, k):
        sx, sy, sz = np.sign(cube.corner_xyz[k])
        x, y, z = cube.xyz.T
        foot = -1.34 if sy < 0 else 0.0
        self.top = top = foot + TALL
        off = np.hypot(x * sx - 1.30, z * sz - 1.30)
        post = (x * sx > 0.94) & (z * sz > 0.94)
        self.stick = np.flatnonzero(post & (off < 0.13) & (y > foot) & (y < top))
        turn = np.arctan2(z[self.stick] * sz - 1.28, x[self.stick] * sx - 1.28) / (2 * np.pi)
        self.twist = (y[self.stick] - foot) * 4.6 + turn
        self.fire = np.flatnonzero(post & (y > top + 0.03) & (y < top + 0.62))
        self.high = (y[self.fire] - top - 0.03).astype(np.float32)
        self.wide = np.hypot(x[self.fire] * sx - 1.17, z[self.fire] * sz - 1.17).astype(np.float32)
        self.wick = np.flatnonzero(post & (y > top - 0.03) & (y < top + 0.10))
        self.fumes = np.flatnonzero(post & (y > top + 0.12) & (y < top + 1.2))
        self.rise = (y[self.fumes] - top).astype(np.float32)
        self.side = (x[self.fumes] * sx - z[self.fumes] * sz).astype(np.float32)
        far = np.sqrt((x - sx * 1.2)**2 + (y - top - 0.25)**2 + (z - sz * 1.2)**2)
        self.near = np.flatnonzero((far < 1.15) & (far > 0.3) & cube.edges & ~post)
        self.warm = (0.22 * (1 - far[self.near] / 1.15)**1.5).astype(np.float32)[:, None]
        self.far = far[self.near].astype(np.float32)
        self.at = np.array([sx * 1.2, top, sz * 1.2])
        self.lit, self.out, self.size, self.here = True, 99.0, 1.0, 0.0


def setup(cube):
    x, y, z = cube.xyz.T
    cake = np.flatnonzero(y < -0.98)
    mid = np.where(np.abs(x) < np.abs(z), x, z)[cake]
    front = np.where(z > 0, 1.0, 0.7).astype(np.float32)
    roof = np.flatnonzero(y > 0.98)
    ends = 1.3 - np.minimum(np.abs(x), np.abs(z))
    post = np.flatnonzero((np.abs(x) > 0.94) & (np.abs(z) > 0.94) & (np.abs(y) < 1.0))
    side = np.where(x * np.sign(z) > 0, 0, 1)
    # How far along the frame each light is from the nearest wick, for the shower at a drop
    wick = np.where((np.abs(x) > 0.94) & (np.abs(z) > 0.94), np.minimum(np.abs(y - 0.86), np.abs(y + 0.48)), ends + 0.45).astype(np.float32)
    show = np.flatnonzero(z > 0)
    return {"show": show, "wick": wick[show], "cake": cake, "stripe": (mid * 2.3 + (y[cake] + 1.3) * 1.6).astype(np.float32), "mid": np.abs(mid).astype(np.float32),
            "front": front, "roof": roof, "ends": ends[roof].astype(np.float32), "bake": 0.0, "bass": 0.0, "spits": [], "side": 0,
            "post": post, "fall": (1.0 - y[post]).astype(np.float32), "half": side,
            "hero": Hero("voice", 260, 1400), "score": Score(), "candles": [Candle(cube, k) for k in range(8)],
            "grain": cube.rng.random(cube.n).astype(np.float32), "rail": np.flatnonzero(cube.rails),
            "gust": None, "puffs": 0, "leap": 0.0, "clock": 0.0, "fuse": -1.0,
            "ring": [cube.route(a, b) for a, b in zip(RING, RING[1:] + RING[:1])],
            "foot": [cube.route(a - 2, b - 2) for a, b in zip(RING, RING[1:] + RING[:1])]}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    m["clock"] += beats
    if f.discontinuity:
        m["gust"], m["fuse"] = None, -1.0
        for w in m["candles"]:
            w.lit, w.out, w.size = True, 99.0, 1.0
    big = s.storm > 0.72 or s.since < 20
    cheat = big and s.drops % 2 == 0 and s.drops > 0

    # Which candles are on the cake: one to begin with, all eight in a chorus, four after that
    party = range(8) if big or s.drops and s.drive > 0.5 else (7, 3, 1, 4) if s.drops or s.opened > 32 else (7, 3) if s.opened > 8 else (7,)
    if s.drop:
        m["gust"], m["fuse"] = None, -1.0
        for w in m["candles"]:
            w.lit, w.out, w.size, w.here = True, 99.0, 2.0, 1.0

    # A new puff, always from the other side
    if s.ear.beat and s.since > 6 and s.ear.beats % (8 if cheat else 4) == 0 and m["gust"] is None:
        m["puffs"] += 1
        plan = (PAIRS, CROSS)[s.scene % 2] if big else SMALL
        who, way = plan[m["puffs"] % len(plan)]
        m["gust"] = [-1.9, tuple(range(8)) if cheat else who, way]
    if m["gust"] is not None:
        gust = m["gust"]
        gust[0] += beats * 3.0
        front, who, (axis, sign) = gust
        for k in who:
            w = m["candles"][k]
            if w.lit and front > w.at[axis] * sign:
                w.lit, w.out = False, 0.0
        i = m["rail"]
        behind = front - f.cube.xyz[i, axis] * sign
        level = f.cube.xyz[i, 1]
        rows = (level > 0) if not big and s.drops == 0 else np.ones(len(i), bool)
        air = np.clip(1 - behind / 1.0, 0, 1) * (behind > 0) * ((behind * 5 + m["grain"][i] * 0.25) % 1 < 0.6) * rows
        rgb[i] += (0.75 * air)[:, None] * c["breath"]
        if front > 2.6:
            m["gust"] = None
            if cheat:
                m["fuse"] = 0.0

    # The cheat: a fuse goes round the rails and lights them one after another
    if m["fuse"] >= 0:
        was, m["fuse"] = m["fuse"], m["fuse"] + beats * 1.0
        leg, along = int(m["fuse"]), m["fuse"] % 1
        if int(was) != leg or was == 0:
            k = RING[leg % 4]
            for j in (k, RING[(leg + 2) % 4] - 2):
                m["candles"][j].out = max(m["candles"][j].out, 50.0)
        if leg >= 4:
            m["fuse"] = -1.0
        else:
            for road, n in ((m["ring"], leg), (m["foot"], (leg + 2) % 4)):
                i, p = road[n]
                gap = along - p
                fizz = np.clip(1 - np.abs(gap) / 0.05, 0, 1)
                trail = np.clip(1 - gap / 0.45, 0, 1) * (gap > 0) * (m["grain"][i] > 0.55)
                rgb[i] += (1.3 * fizz)[:, None] * c["magnesium"] + (0.7 * trail)[:, None] * c["flame"]

    # The cake: as big as the beat
    ear, go = s.ear, s.drive * min(1.0, 3 * f.energy) * min(1.0, 0.4 + s.opened / 32) * (1.0 if big else 0.85) * (0.35 if s.since < 5.5 else 1.0)
    m["bake"] = 1.0 if ear.kick else m["bake"] * np.exp(-beats / 0.6)
    m["bass"] += (ear.rumble - m["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > m["bass"] else 0.12)))
    burning = sum(w.lit for w in m["candles"]) / 8
    if s.drive < 0.5 and s.since > 6:  # without the beat the cake stands there, turning slowly
        i = m["cake"]
        turn = (m["stripe"] + m["clock"] * 0.25) % 1
        some = 0.34 * min(1.0, 3 * f.energy) * m["front"][i]
        add(rgb, c["pink"], some * (turn < 0.40), i)
        add(rgb, c["icing"], some * 0.75 * ((turn > 0.52) & (turn < 0.84)), i)
    if go > 0.10:
        i = m["cake"]
        slice_ = (m["mid"] < 0.20 + 1.10 * m["bake"]) * (0.34 + 0.50 * m["bake"]) * go * m["front"][i]
        turn = (m["stripe"] + m["clock"] * 0.5) % 1
        add(rgb, c["pink"], slice_ * (turn < 0.40), i)
        add(rgb, c["icing"], slice_ * 0.75 * ((turn > 0.52) & (turn < 0.84)), i)
        i, reach = m["roof"], 0.06 + 0.85 * m["bass"] * (0.4 + 0.6 * burning)
        glow = np.clip((reach - m["ends"]) * 8, 0, 1) * (0.55 + 0.45 * m["grain"][i]) * (0.30 + 0.45 * m["bass"])
        add(rgb, c["flame"], glow * go * m["front"][i], i)
        if ear.snap:
            m["side"] ^= 1
            m["spits"] = m["spits"][-1:] + [[0.0, m["side"]]]
        for age, which in m["spits"]:
            i = m["post"]
            behind = 2.6 * age - m["fall"]  # sparks pour down two opposite posts
            hot = np.clip(behind * 8, 0, 1) * np.clip(1 - behind / 1.1, 0, 1) * (m["half"][i] == which)
            hot = hot * ((m["grain"][i] * 5.3 + int(m["clock"] * 6) * 0.377) % 1 > 0.45) * go * m["front"][i] * min(1.0, 1.4 - age)
            add(rgb, c["magnesium"], 0.95 * hot, i)
    m["spits"] = [[age + beats, which] for age, which in m["spits"] if age + beats < 1.3]

    # The singer makes every flame leap
    if h.note:
        m["leap"] = 1.0
    m["leap"] *= np.exp(-beats / 0.45)
    tick = int(m["clock"] * 5)
    hero = np.zeros_like(rgb)
    for k, w in enumerate(m["candles"]):
        w.here += ((k in party) - w.here) * (1 - np.exp(-beats / 0.5))
        if w.here < 0.02:
            continue
        w.out += beats
        rest = (3.0 if cheat else 1.7 + 0.35 * (k % 3)) if big else 2.2
        if not w.lit and w.out > rest + (3.4 if cheat and w.out < 50 else 0):
            w.lit, w.out, w.size = True, 99.0, 1.7
        w.size += ((1.0 if w.lit else 0.0) - w.size) * (1 - np.exp(-beats / (0.35 if w.lit else 0.07)))
        stripe = (w.twist - (m["clock"] * 0.25 if big else 0)) % 1 < 0.5
        body = np.where(stripe[:, None], c["pink"], 0.75 * c["icing"])
        rgb[w.stick] += (0.10 + 0.62 * min(w.size, 1)) * w.here * body
        if w.size > 0.03:
            sway = 0.04 * np.sin(m["clock"] * 2.1 + k * 1.7)
            tall = (0.34 + 0.30 * m["leap"] + 0.05 * h.level) * min(w.size, 1.25)
            u = w.high / tall
            shape = np.clip(1.15 - u, 0, 1) * (w.wide < 0.24 * (1.1 - 0.75 * np.clip(u, 0, 1)) + sway + 0.04)
            hot = np.clip(1.25 - u * 1.5, 0, 1)[:, None]
            glow = min(1.0, w.size) * (0.7 + 0.5 * m["leap"]) * w.here
            hero[w.fire] += np.sqrt(shape)[:, None] * glow * (c["flame"] * (1 - hot) + c["core"] * hot)
            rgb[w.near] += w.warm * glow * c["flame"]
        if not w.lit:
            hero[w.wick] += c["wick"] * (0.85 + 0.15 * np.sin(m["clock"] * 6))
            curl = np.abs(w.side - 0.16 * np.sin(w.rise * 9 - m["clock"] * 3)) < 0.09
            reach = np.clip(w.out * 0.8 - w.rise, 0, 1) * np.exp(-w.out * 0.45)
            rgb[w.fumes] += (0.8 * curl * reach)[:, None] * c["smoke"]
            if w.out > rest - 0.7 and not cheat:
                m_ = (m["grain"][w.fire] * 7.13 + tick * 0.377) % 1 > 0.78
                hero[w.fire] += (m_ * np.exp(-((w.high - 0.1) / 0.2)**2))[:, None] * c["magnesium"]
        if s.since < 6:  # the drop: all eight are sparklers for six beats, a new shower on each one
            throw = 0.25 + 0.95 * (s.since % 1) ** 0.6
            spit = np.clip(1.3 - np.abs(w.far - throw) / 0.22, 0, 1) * (m["grain"][w.near] > 0.35)
            hero[w.near] += (1.2 * spit * (1 - 0.6 * (s.since % 1)))[:, None] * c["magnesium"]
    if s.since < 6:  # and every wick throws a golden shower down the posts and along the rails, one a beat
        now = s.since % 1
        behind = 0.35 + 1.7 * now ** 0.6 - m["wick"]
        gold = np.clip(behind * 9, 0, 1) * np.clip(1.15 - behind / 1.3, 0, 1) * ((m["grain"][m["show"]] * 7.7 + int(s.since * 4) * 0.377) % 1 > 0.35)
        gold = gold * (1.15 - 0.45 * now) * min(1.0, (6 - s.since) / 2)
        add(hero, c["flame"], gold, m["show"])
        add(hero, c["magnesium"], gold * np.clip(1 - behind / 0.35, 0, 1), m["show"])
    rgb *= s.light
    rgb += hero * s.hero_light
