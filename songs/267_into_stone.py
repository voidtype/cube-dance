"""Medusa. Green snakes slither along the frame, S-bending from strip to strip, and a thin amber
glance jerks round the cube on each growl of the bass. Whatever snake it touches stops dead, and grey
stone creeps along its body from the point of contact until it cracks and crumbles.

Intro: one snake, one glance, black. Breakdown: the stone garden, where statues stand and don't crumble
and the eye barely opens. First drop: the glance whips right round and leaves the frame as broken marble
blocks, which burst into snakes. After that a nest, one giant python, hatchlings and a pair of vipers
take eight bars each. Second drop: Perseus lifts his shield. A bronze mirror faces the glance, whips the
other way, and brings the stone back to life as red vipers.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Into Stone", "artist": "Shades/Alix Perez/Eprom", "bpm": 140.0, "seconds": 296}
SWATCHES = {"venom": "#22ff30", "moss": "#008a2c", "glance": "#ffc21a", "stone": "#8f98a8",
            "bronze": "#ff6a18", "viper": "#ff1238"}
KNOBS = {"snakes": Knob(1.0, 0.3, 1.5), "glance": Knob(1.0, 0, 1.5)}
PADS = {"look": Pad("fire", "glance"), "petrify": Pad("hold", "stone")}
# How many snakes and how long (in edges) in each eight bars of a drop
BROODS = ((6, 1.3), (1, 6.5), (11, 0.45), (3, 2.6))


class Snake:
    def __init__(self, rng, length, corner=None):
        self.rng, self.length = rng, length
        at = int(rng.integers(8)) if corner is None else corner
        self.legs = [(at, at ^ int(rng.choice([4, 2, 1])))]
        self.first, self.head = 0, 0.02       # number of the oldest leg, and how far the head has got
        self.wait = 0.0
        self.touch, self.stone = None, 0.0    # where on the body it was seen, and beats since
        self.red = False

    def crawl(self, edges):
        self.head += edges
        while self.head >= self.first + len(self.legs):
            was, at = self.legs[-1]
            ways = [at ^ d for d in (4, 2, 1) if at ^ d != was]
            self.legs.append((at, ways[int(self.rng.integers(2))]))
        while len(self.legs) > 1 and self.head - self.first - 1 > self.length:
            self.legs.pop(0)
            self.first += 1


def setup(cube):
    at = Place(cube)
    # Which side of its edge each light is on: a snake's bends go from one side to the other
    a = np.sort(np.abs(cube.xyz), axis=1)
    p = np.abs(cube.xyz)
    axis = p.argmin(axis=1)
    one, two = p[np.arange(cube.n), (axis + 1) % 3], p[np.arange(cube.n), (axis + 2) % 3]
    side = np.where(one >= two, 1.0, -1.0).astype(np.float32)
    # Marble: blocks 26 cm across with black joints, each with its own shade
    q = (cube.xyz + 1.43) / 0.26
    cell = np.floor(q).astype(int)
    shade = cube.rng.random((12, 12, 12))[tuple(np.clip(cell, 0, 11).T)].astype(np.float32)
    along = q[np.arange(cube.n), axis] % 1.0
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "side": side, "shade": shade,
            "joint": (np.abs(along - 0.5) < 0.40).astype(np.float32),
            "bearing": (at.around + 0.045 * at.y) % 1.0, "snakes": [], "look": 0.1, "aim": 0.1,
            "since": 9.0, "marble": np.zeros(cube.n, np.float32), "flash": 0.0, "whip": 9.0, "scene": -1}


def arc(a, b):
    return (a - b + 0.5) % 1.0 - 0.5


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["snakes"].clear()
        st["marble"][:] = 0
        st.update(whip=9.0, scene=-1)
    alive = min(1.0, 3 * f.energy)
    storm, calm = s.storm, s.calm > 6
    second = s.drops >= 2 and storm > 0.3
    way = -1 if f.reverse else 1

    # --- how many snakes, and how long ---
    raging = s.drops > 0 and storm > 0.3
    if raging:
        many, length = BROODS[(s.scene + 2 * (s.drops > 1) * (s.scene > 0)) % 4]
        if second:
            many = many + 1
    elif calm:
        many, length = 5, 1.0
    else:
        many, length = min(4, 1 + s.opened // 32), 1.1
    many = max(1, round(many * f.knob["snakes"]))
    if raging and st["scene"] != s.scene:
        for w in st["snakes"]:                 # a new brood: the old one is turned where it lies
            if w.touch is None:
                w.touch = 0.0
        st["scene"] = s.scene

    # --- the glance: it jumps on each growl, and sits still between ---
    st["since"] += beats
    st["whip"] += beats
    if s.drop or f.pad["look"].pressed:
        st["whip"] = 0.0
        st["snakes"].clear()
        st["marble"][:] = 0
    whip = st["whip"]
    before = st["look"]
    if whip < 2.5:
        st["look"] += way * beats * 0.5        # right round in two beats
        st["aim"] = st["look"]
    else:
        gap = 0.9 if raging else 1.9 if not calm else 7.5
        if (h.note or ear.kick) and st["since"] > gap and alive > 0.3:
            st["since"], st["flash"] = 0.0, 1.0
            st["aim"] += way * (0.125 if raging else 0.0833)
        st["look"] += (st["aim"] - st["look"]) * (1 - np.exp(-beats / 0.13))
    st["flash"] *= np.exp(-beats / 0.5)
    look, bearing = st["look"], st["bearing"]
    swept = abs(st["look"] - before)
    off = arc(bearing, look)
    wide = 0.022 + 0.014 * storm
    eye = np.clip((wide - np.abs(off)) / 0.004, 0, 1)
    trail = -off * way
    eye_or_past = np.abs(off) < wide if swept < 0.01 else (trail > -wide) & (trail < swept + wide)
    mirror = np.clip((wide - np.abs(arc(bearing, 0.5 - look))) / 0.004, 0, 1) if second else None

    # --- the drop: marble in the wake of the whip, then it bursts ---
    marble = st["marble"]
    if whip < 2.5:
        marble[eye_or_past] = 1.0
        if mirror is not None:
            marble[mirror > 0] = 1.0
    elif whip < 40:
        marble *= np.exp(-beats / 0.45)
    if marble.max() > 0.02:
        block = (st["shade"] > 0.42) * st["joint"] * (0.25 + 0.75 * st["shade"])
        gone = g.grain < marble * 1.1
        rgb += (c["bronze"] * 0.7 if second else c["stone"]) * (block * gone * marble * 0.85)[:, None]

    # --- the snakes ---
    snakes = st["snakes"]
    if whip > 2.0 and len(snakes) < many and alive > 0.2 and (ear.beat or not snakes or calm):
        fresh = many - len(snakes) if raging and whip < 4 else 1
        for i in range(fresh):
            snakes.append(Snake(rng, length, (2, 7, 3, 6, 0, 5, 1, 4)[(i + s.drops) % 8] if fresh > 1 else None))
            snakes[-1].red = second and len(snakes) % 2 == 0
    pace = beats * ((0.22 + 0.75 * h.level + 0.5 * ear.thump) if s.drive > 0.4 else 0.16)
    quiet = 1.0 if not raging else 0.9
    scales, stone = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    red, heads = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    for w in snakes:
        w.wait += beats
        if w.touch is None:
            w.crawl(pace * (1.6 if w.length > 4 else 1.0))
        else:
            w.stone += beats
        crumble = 0.0 if calm else np.clip((w.stone - (3 if raging else 7)) / 1.5, 0, 1)
        if w.touch is not None and crumble >= 1:
            w.length = 0.0
            continue
        hit = None
        for i, (a, b) in enumerate(w.legs):
            idx, along = f.cube.route(a, b)
            behind = w.head - (w.first + i) - along
            body = (behind > 0) & (behind < min(w.length, w.head))
            if not body.any():
                continue
            idx, behind = idx[body], behind[body]
            # The bend is tied to the frame, so the body slides through it
            bend = np.sin((along[body] + i + w.first) * 2 * np.pi * 3) * st["side"][idx] > -0.25
            face = behind < 0.10
            lit = (bend | face) * (0.55 + 0.45 * (behind * 14 % 1 > 0.4))
            taper = np.clip((w.length - behind) / (0.35 * w.length), 0, 1) ** 0.7
            lit = lit * (0.25 + 0.75 * taper)
            if w.touch is None:
                if hit is None and w.wait > 1.0 and whip > 3:
                    seen = eye_or_past[idx]
                    if seen.any():
                        hit = float(behind[seen].min())
                turned = np.zeros(len(idx), bool)
            else:
                turned = np.abs(behind - w.touch) < 0.05 + w.stone * max(0.7, 0.6 * w.length)
            if turned.any():
                keep = g.grain[idx] >= crumble
                grey = turned * keep * (bend | face) * st["joint"][idx] * (0.45 + 0.55 * st["shade"][idx])
                stone[idx] = np.maximum(stone[idx], grey * (1.0 + 0.8 * np.exp(-w.stone / 0.5)))
            live = lit * ~turned
            (red if w.red else scales)[idx] = np.maximum((red if w.red else scales)[idx], live)
            heads[idx] = np.maximum(heads[idx], face * ~turned)
        if hit is not None or (f.pad["petrify"].held and w.touch is None):
            w.touch = hit or 0.0
        # The mirror wakes them again, red
        elif mirror is not None and w.touch is not None and w.stone > 1.2:
            idx, along = f.cube.route(*w.legs[-1])
            near = np.abs(along - (w.head - w.first - len(w.legs) + 1)) < 0.12
            if mirror[idx[near]].any():
                w.touch, w.stone, w.wait, w.red = None, 0.0, -2.0, True
    st["snakes"] = [w for w in snakes if w.length > 0]
    growl = (0.40 + 0.75 * h.level) * quiet
    for light, dark, tone in ((scales, c["moss"], c["venom"]), (red, c["viper"] * 0.6, c["viper"])):
        rgb += (dark + (tone - dark) * h.level) * (light * growl * alive)[:, None]
    rgb += c["stone"] * (stone * (0.55 if not calm else 0.45) * alive)[:, None]
    rgb *= s.light

    # --- the glance itself, on top: a hard amber blade with a black slit of a pupil ---
    slit = np.abs(off) > 0.006 if whip > 2.5 else 1.0
    force = (0.30 + 0.75 * max(st["flash"], 0.6 * h.level)) * (0.35 if calm else 1.0)
    force = 1.25 if whip < 2.5 else force
    beam = eye * slit * force * alive * f.knob["glance"] * s.hero_light
    rgb *= (1 - 0.8 * eye)[:, None]
    rgb += c["glance"] * beam[:, None]
    if mirror is not None:
        rgb += c["bronze"] * (mirror * force * alive * s.hero_light)[:, None]
    rgb += (c["glance"] * 0.6 + 0.4) * (heads * (0.35 + 0.65 * ear.thump) * alive * s.hero_light)[:, None]
