"""Medusa. Green snakes slither along the frame, S-bending from strip to strip, and a thin amber
glance jerks round the cube on each growl of the bass. Whatever snake it touches stops dead, and grey
stone creeps along its body from the point of contact until it cracks and crumbles.

Intro: one snake, one glance, black. Every growl is a gulp that runs down each body, head to tail.
Breakdown: the stone garden by moonlight, black except where a thin tilted sheet of moon passes.
Each drop is four beats of its own, then the marble it left bursts into snakes:
1 the eye opens, a third of the cube wide with a black slit, and stares a quarter further on each beat
2 Perseus' bronze shield swells out of a corner against the stare, white hot where they meet. From here
  the shield is a ball that circles the other way, and what it touches comes back to life as red vipers
3 the sisters: two crossed sheets of glance, amber and red, tip further on each beat
4 the beheading: a slanted sword cut falls through the cube, amber above it, and red runs behind it
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Into Stone", "artist": "Shades/Alix Perez/Eprom", "bpm": 140.0, "seconds": 296}
SWATCHES = {"venom": "#22ff30", "moss": "#008a2c", "glance": "#ffc21a", "stone": "#8f98a8",
            "bronze": "#ff6a18", "viper": "#ff1238"}
KNOBS = {"snakes": Knob(1.0, 0.3, 1.5), "glance": Knob(1.0, 0, 1.5)}
PADS = {"look": Pad("fire", "glance"), "petrify": Pad("hold", "stone")}
# How many snakes and how long (in edges): the verses by turns, then every eight bars after each drop
VERSES = ((1, 1.1), (2, 0.8), (1, 3.0), (4, 0.4), (2, 1.8))
BROODS = (((6, 1.3), (1, 6.5), (11, 0.45), (3, 2.6)), ((9, 0.5), (3, 2.6), (6, 1.3), (1, 6.5)),
          ((2, 3.4), (8, 0.7), (3, 2.0), (11, 0.45)), ((12, 0.7), (1, 7.5), (5, 2.0), (10, 0.5)))
LEAN = (0.045, 0.045, -0.17, 0.20)            # how far the glance slants, after each drop
MOON = np.array([0.42, 0.80, 0.43], np.float32)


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
    at.around, at.y = at.around.astype(np.float32), at.y.astype(np.float32)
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
    bends = {}
    for i in range(8):
        for d in (4, 2, 1):
            idx, way = cube.route(i, i ^ d)
            bends[i, i ^ d] = np.sin(way * 2 * np.pi * 3) * side[idx] > -0.25
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "bends": bends, "shade": shade,
            "joint": (np.abs(along - 0.5) < 0.40).astype(np.float32),
            "xyz": cube.xyz.astype(np.float32), "moon": cube.xyz @ MOON, "tide": 0.0, "gulps": [], "from": 0.1, "snakes": [], "look": 0.1, "aim": 0.1,
            "since": 9.0, "marble": np.zeros(cube.n, np.float32), "flash": 0.0, "last": 9.0, "whip": 9.0, "scene": -1}


def arc(a, b):
    return (a - b + 0.5) % 1.0 - 0.5


def paint(rgb, tone, mask):
    """Add this colour where the mask is lit. Most lights are off, so leave those alone."""
    on = np.flatnonzero(mask)
    rgb[on] += np.asarray(tone, np.float32) * mask[on].astype(np.float32)[:, None]


def stare(st, g, kind, whip, way):
    """The four beats of a drop: one hard shape in amber, and a second one that cuts it."""
    k, p = min(3, int(whip)), st["xyz"]
    none = np.zeros(g.n, np.float32)
    if kind == 0:                              # the eye opens, and jumps a quarter at a time
        off = np.abs(arc(g.around, st["from"] + way * 0.25 * k))
        return ((off < 0.19) & (off > 0.018)).astype(np.float32), none
    if kind == 1:                              # the shield swells out of a corner
        off = np.abs(arc(g.around, 0.125 - way * 0.125 * k))
        shield = np.maximum(ball(p - np.float32((-1.3, 1.3, 1.3)), 1.75 + 0.5 * k),
                            -ball(p - np.float32((-1.3, 1.3, 1.3)), 0.75 * k + 0.5 * (k > 0)))
        return ((off < 0.13) & (off > 0.014)).astype(np.float32), inside(shield, 0.01)
    if kind == 2:                              # crossed glances
        tip = 0.70 + 0.45 * k
        return (inside(slab(turned(p, 0.5, 0.0, tip), 0.36), 0.01),
                inside(slab(turned(p, 0.5, 0.35, -tip), 0.30), 0.01))
    cut = p @ np.float32((0.36, 0.86, -0.36)) - (0.35 - 0.62 * k)     # the sword
    return ((cut > 0) & (cut < (9 if k == 0 else 0.62))).astype(np.float32), inside(np.abs(cut + 0.09) - 0.09, 0.01)


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["snakes"].clear()
        st["marble"][:] = 0
        st["gulps"].clear()
        st.update(whip=9.0, scene=-1)
    alive = min(1.0, 3 * f.energy)
    storm, calm = s.storm, s.calm > 6
    second = s.drops >= 2 and storm > 0.3
    way = -1 if f.reverse else 1

    # --- how many snakes, and how long ---
    raging = s.drops > 0 and storm > 0.3
    if raging:
        many, length = BROODS[(s.drops - 1) % 4][s.scene % 4]
    elif calm:
        many, length = 5, 1.0
    else:
        many, length = VERSES[s.opened // 32 % 5]
    many = max(1, round(many * f.knob["snakes"]))
    if raging and st["scene"] != s.scene:
        for w in st["snakes"]:                 # a new brood: the old one is turned where it lies
            if w.touch is None:
                w.touch = 0.0
        st["scene"] = s.scene

    # --- each growl is swallowed: a bulge that runs from every head to its tail ---
    st["last"] += beats
    if h.note and st["last"] > 0.22:
        st["last"] = 0.0
        st["gulps"].append(0.0)
    st["gulps"] = [v + 2.4 * beats for v in st["gulps"] if v < 7][-8:]

    # --- the glance: it jumps on each growl, and sits still between ---
    st["since"] += beats
    st["whip"] += beats
    if s.drop or f.pad["look"].pressed:
        st["whip"] = 0.0
        st["snakes"].clear()
        st["marble"][:] = 0
        st["from"] = st["look"]
    whip = st["whip"]
    before = st["look"]
    kind = max(0, s.drops - 1) % 4
    staring = whip < 4
    if staring:
        st["look"] = st["aim"] = st["from"] + way * 0.25 * int(whip)
    else:
        gap = 0.9 if raging else 1.9 if not calm else 7.5
        if (h.note or ear.kick) and st["since"] > gap and alive > 0.3:
            st["since"], st["flash"] = 0.0, 1.0
            st["aim"] += way * (0.125 if raging else 0.0833)
        st["look"] += (st["aim"] - st["look"]) * (1 - np.exp(-beats / 0.13))
    st["flash"] *= np.exp(-beats / 0.5)
    look, bearing = st["look"], (g.around + (LEAN[kind] if s.drops else 0.045) * g.y) % 1.0
    swept = 0.0 if whip < 4.5 else abs(st["look"] - before)
    off = arc(bearing, look)
    wide = 0.022 + 0.014 * storm
    eye = np.clip((wide - np.abs(off)) / 0.004, 0, 1)
    trail = -off * way
    eye_or_past = np.abs(off) < wide if swept < 0.01 else (trail > -wide) & (trail < swept + wide)
    mirror = None
    if second and not staring:                 # the shield: a ball that circles the other way, bobbing
        turn = (0.5 - look) * 2 * np.pi
        at = np.float32((1.25 * np.cos(turn), 0.75 * np.sin(turn * 1.5 + s.scene), 1.25 * np.sin(turn)))
        mirror = ball(st["xyz"] - at, 0.85)

    # --- the drop: a shape on each beat, marble where it was, and then that bursts ---
    marble = st["marble"]
    if staring:
        amber, other = stare(st, g, kind, whip, way)
        np.maximum(marble * np.exp(-beats / 3), np.maximum(amber, other), out=marble)
    elif whip < 40:
        marble *= np.exp(-beats / 0.45)
    if marble.max() > 0.02:
        block = (st["shade"] > 0.42) * st["joint"] * (0.25 + 0.75 * st["shade"])
        gone = g.grain < marble * 1.1
        tone = (c["stone"], c["bronze"] * 0.7, c["stone"], c["viper"] * 0.8)[kind]
        paint(rgb, tone, block * gone * marble * 0.85)

    # --- the snakes ---
    snakes = st["snakes"]
    alone = len(snakes)
    if raging:                                 # up to three statues don't count, so the brood keeps coming
        alone -= min(3, sum(w.touch is not None for w in snakes))
    if whip > 3.5 and alone < many and alive > 0.2 and (ear.beat or not snakes or calm):
        fresh = many - alone if raging and whip < 6 else 1
        for i in range(fresh):
            snakes.append(Snake(rng, length, (2, 7, 3, 6, 0, 5, 1, 4)[(i + s.drops) % 8] if fresh > 1 else None))
            snakes[-1].red = second and (len(snakes) % 2 == 0 or kind == 3)
    pace = beats * ((0.22 + 0.75 * h.level + 0.5 * ear.thump) if s.drive > 0.4 else 0.16)
    quiet = 1.0 if not raging else 0.9
    scales, stone = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    red, heads = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    bulge = np.zeros(g.n, np.float32)
    for w in snakes:
        w.wait += beats
        if w.touch is None:
            w.crawl(pace * (1.6 if w.length > 4 else 1.0))
        else:
            w.stone += beats
        crumble = 0.0 if calm else np.clip((w.stone - (1.2 if raging and kind == 3 else 2.2 if raging else 7)) / 1.5, 0, 1)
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
            bend = st["bends"][a, b][body]     # tied to the frame, so the body slides through it
            face = behind < 0.10
            lit = (bend | face) * (0.55 + 0.45 * (behind * 14 % 1 > 0.4))
            taper = np.clip((w.length - behind) / (0.35 * w.length), 0, 1) ** 0.7
            lit = lit * (0.25 + 0.75 * taper)
            if w.touch is None:
                if hit is None and w.wait > (2.0 if raging else 1.0) and whip > 6:
                    seen = eye_or_past[idx]
                    if seen.any():
                        hit = float(behind[seen].min())
                turned = np.zeros(len(idx), bool)
            else:
                turned = np.abs(behind - w.touch) < 0.05 + w.stone * max(0.7, 0.6 * w.length)
            if turned.any():
                keep = g.grain[idx] >= crumble
                grey = turned * keep * (bend | face) * st["joint"][idx] * (0.45 + 0.55 * st["shade"][idx])
                stone[idx] = np.maximum(stone[idx], grey * (0.5 + 1.3 * np.exp(-w.stone / 1.2)))
            live = lit * ~turned
            (red if w.red else scales)[idx] = np.maximum((red if w.red else scales)[idx], live)
            if st["gulps"] and not calm:
                gulp = np.abs(np.subtract.outer(behind, st["gulps"])).min(axis=1) < 0.075
                bulge[idx] = np.maximum(bulge[idx], gulp * ~turned)
            heads[idx] = np.maximum(heads[idx], face * ~turned)
        if hit is not None or (f.pad["petrify"].held and w.touch is None):
            w.touch = hit or 0.0
        # The mirror wakes them again, red
        elif mirror is not None and w.touch is not None and w.stone > 1.2:
            idx, along = f.cube.route(*w.legs[-1])
            near = np.abs(along - (w.head - w.first - len(w.legs) + 1)) < 0.12
            if (mirror[idx[near]] < 0).any():
                w.touch, w.stone, w.wait, w.red = None, 0.0, -2.0, True
    st["snakes"] = [w for w in snakes if w.length > 0]
    growl = (0.42 + 0.75 * h.level) * quiet * (0.5 if calm else 1.0)
    for light, dark, tone in ((scales, c["moss"], c["venom"]), (red, c["viper"] * 0.6, c["viper"])):
        if mirror is None:
            paint(rgb, (dark + (tone - dark) * h.level), light * growl * alive)
        else:                                  # seen in the shield they're bronze
            seen = light * (mirror < 0)
            paint(rgb, (dark + (tone - dark) * h.level), (light - seen) * growl * alive)
            paint(rgb, c["bronze"], seen * growl * alive)
    paint(rgb, c["venom"] + 0.25, bulge * (red == 0) * 0.8 * alive)
    paint(rgb, c["glance"] + 0.25, bulge * (red > 0) * 0.8 * alive)
    if calm:                                   # the garden: stone shows only where the moon cuts it
        st["tide"] += beats / 16
        moon = np.abs(st["moon"] - 1.45 * np.sin(st["tide"] * np.pi)) < 0.14
        stone = np.maximum(stone * (0.12 + 1.2 * moon), moon * st["joint"] * (0.35 + 0.85 * st["shade"]))
        paint(rgb, c["stone"], stone * min(1.0, (s.calm - 6) / 2) * alive)
    else:
        paint(rgb, c["stone"], stone * 0.55 * alive)
    rgb *= s.light

    # --- the glance itself, on top: a hard amber blade with a black slit of a pupil ---
    lid = alive * s.hero_light ** 2            # it shuts for the last beat before a drop
    if staring:
        hit = 1.25 - 0.45 * (whip % 1)
        both = amber * other
        rgb *= (1 - np.maximum(amber, other))[:, None]
        paint(rgb, c["glance"], (amber - both) * hit)
        paint(rgb, (c["bronze"], c["bronze"], c["viper"], c["glance"] * 0.4 + 0.6)[kind], (other - both) * hit)
        paint(rgb, (c["glance"] * 0.3 + 0.7), both * hit)
        return
    slit = np.abs(off) > 0.006
    force = (0.30 + 0.75 * max(st["flash"], 0.6 * h.level)) * (0.35 if calm else 1.0)
    beam = eye * slit * force * lid * f.knob["glance"]
    rgb *= (1 - 0.8 * eye)[:, None]
    paint(rgb, c["glance"], beam)
    if mirror is not None:
        rim = skin(mirror, 0.13) * (0.45 + 0.55 * h.level) * lid
        rgb *= (1 - rim)[:, None]
        paint(rgb, c["bronze"], rim)
        paint(rgb, (0.9, 0.9, 0.9), beam * (mirror < 0))     # the glance in the shield is white hot
    paint(rgb, (c["glance"] * 0.6 + 0.4), heads * (0.35 + 0.65 * max(ear.thump, ear.crack)) * lid)
