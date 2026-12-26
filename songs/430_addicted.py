"""A hummingbird hooked on one flower. The flower is a single red corner of the cube; the bird is a tiny emerald
blur with a white beak that hangs beside it, jabs when the bass speaks and backs off. Every sip drains the red a
little, so it has to come closer for less. The drop refills the flower so hard that red bursts out along every
edge and the bird is flung round the whole frame with a green and violet tail. Then it wants more: four corners
flower in turn and it darts between them, one huge bloom turns through the cube, and it sees double."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "blkout. - addicted to bass", "artist": "", "bpm": 174.0, "seconds": 138}
SWATCHES = {"emerald": "#00ff5a", "ruby": "#ff0028", "violet": "#7a1cff", "beak": "#eafff0", "stem": "#0c8a24"}
KNOBS = {"nectar": Knob(1.0, 0.3, 1.5)}
PADS = {"refill": Pad("fire", "ruby"), "sip": Pad("fire", "emerald")}
HOME = 7
LAPS = ((7, 5, 4, 6, 2, 0, 1, 3), (7, 6, 4, 0, 2, 3, 1, 5))  # two ways to visit all eight corners
FLOWERS = (7, 2, 4, 1)


def setup(cube):
    at = Place(cube)
    hops = np.array([[bin(a ^ b).count("1") for b in range(8)] for a in range(8)], np.float32)
    ends = [(a, a ^ d) for a in range(8) for d in (4, 2, 1) if a < a ^ d]
    edge, u = np.zeros(cube.n, int), np.zeros(cube.n, np.float32)
    for i, (a, b) in enumerate(ends):
        idx, along = cube.route(a, b)
        k = ~at.corner[idx]
        edge[idx[k]], u[idx[k]] = i, along[k]
    ea, eb = np.array(ends).T
    far = np.minimum(hops[:, ea[edge]] + u, hops[:, eb[edge]] + 1 - u)
    gaps = np.linalg.norm(cube.xyz[None] - cube.corner_xyz[:, None], axis=2) / 2.6
    far[:, at.corner] = (hops[:, at.near] + np.where(hops[:, at.near] == 0, 1, 0) * gaps)[:, at.corner]
    # Where each light is on a lap: 0-8, or far away if that edge isn't flown
    laps = []
    for tour in LAPS:
        pos = np.full(cube.n, -99.0, np.float32)
        for i, a in enumerate(tour):
            idx, along = cube.route(a, tour[(i + 1) % 8])
            k = ~at.corner[idx]
            pos[idx[k]] = i + along[k]
            pos[cube.corner[a]] = i
        laps.append(pos)
    # A bloom faces along the diagonal through home
    n = np.ones(3) / np.sqrt(3)
    a = np.array([1, -1, 0]) / np.sqrt(2)
    b = np.cross(n, a)
    p = cube.xyz / 1.3
    square = np.sort(np.abs(cube.xyz), axis=1)[:, 1] + np.sort(np.abs(cube.xyz), axis=1)[:, 2]
    stem = np.zeros(cube.n, bool)  # two roots across the floor, then up the post under the flower
    for start, end in ((0, 1), (1, 5), (0, 4), (4, 5), (5, 7)):
        stem[cube.route(start, end)[0]] = True
    return {"hero": Hero("bass"), "score": Score(), "at": at, "far": far.astype(np.float32), "laps": laps,
            "turn": (np.arctan2(p @ b, p @ a) / TAU).astype(np.float32), "wide": np.hypot(p @ a, p @ b).astype(np.float32),
            "outer": square > np.where(at.corner, 0, 2.55), "stem": stem,
            "fill": 1.0, "jab": 9.0, "arm": 0, "sips": 0, "flit": 9.0, "burst": 99.0, "head": 0.0, "speed": 0.0, "flap": 0.0,
            "flower": 0, "open": np.zeros(4), "hop": 9.0, "spin": 0.0, "storm": 0.0, "on": False}


def _bird(f, q, rgb, spot, heading, light, big=1.0, tint="emerald"):
    """A small hard body with two blurred wings that beat against each other."""
    c = f.colour
    off = f.cube.xyz - spot
    far = np.sqrt(np.square(off).sum(axis=1))
    k = np.flatnonzero(far < 0.75 * big)
    gap, side = far[k] / big, off[k] @ heading
    beat = np.sin(TAU * q["flap"])
    span = 0.30 + 0.16 * np.where(side > 0, beat, -beat)
    wing = (gap < span) * (gap > 0.13) * (0.28 + 0.30 * (gap > span - 0.07))
    body = np.clip((0.15 - gap) * 16, 0, 1)
    rgb[k] *= (1 - 0.92 * np.clip((0.55 - gap) * 8, 0, 1))[:, None]
    rgb[k] += (c[tint] * (1.25 * body + wing)[:, None] + c["violet"] * (0.35 * wing * (gap > span - 0.07))[:, None]) * light


def render(f, rgb):
    q, c = f.state, f.colour
    h, at = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(burst=99.0, storm=0.0, on=False, fill=1.0, jab=9.0)
    alive = min(1.0, 0.3 + 2.5 * f.energy)
    heard = ear.drive if s.drops else 0.0
    q["storm"] = 1.0 if s.drop else q["storm"] + (heard - q["storm"]) * (1 - np.exp(-beats / (2 if heard > q["storm"] else 6)))
    q["on"] = s.drop or bool(s.drops) and (q["storm"] > 0.25 if q["on"] else q["storm"] > 0.8 and s.drive > 0.8 and s.togo > 32)
    wild = q["on"]
    scene = s.scene % 4 if wild else -1
    corner = f.cube.corner_xyz

    # --- a sip: in, out, and a little less red
    q["jab"] += beats
    q["flit"] += beats
    q["hop"] += beats
    q["flap"] += beats * 1.5
    sip = (h.note or q["jab"] > 2 and ear.snap) and q["jab"] > 0.6 or f.pad["sip"].pressed
    if sip:
        q["jab"], q["sips"] = 0.0, q["sips"] + 1
        q["fill"] = max(0.0, q["fill"] - 0.035)
        if not wild and q["sips"] % 9 == 0:
            q["arm"], q["flit"] = (q["arm"] + 1) % 3, 0.0
        if scene == 1:
            q["flower"], q["hop"] = (q["flower"] + 1) % 4, 0.0
            q["open"][q["flower"]] = 1.0
    if q["fill"] <= 0 and not wild:
        q["fill"] -= beats / 40  # it waits, and slowly the flower fills again
        if q["fill"] < -0.2:
            q["fill"] = 1.0
    if s.drop or f.pad["refill"].pressed:
        q["burst"], q["fill"], q["speed"], q["head"] = 0.0, 1.0, 3.2, 0.0
        q["open"][:] = 0
    q["burst"] += beats
    burst = q["burst"]
    red = np.clip(q["fill"], 0, 1)
    near = q["far"][HOME]
    push = np.exp(-q["jab"] * 2.2)  # the flower shivers when it's touched

    # --- the flower at home: one corner, three hard arms that get shorter
    reach = 0.10 + 0.40 * red + 0.05 * push
    if scene in (-1, 0, 3):
        petal = near < reach
        rim = petal & (near > reach - 0.05)
        glow = (0.50 + 0.45 * push + 0.15 * ear.thump) * (0.35 + 0.65 * red)
        rgb += c["ruby"] * ((petal * glow + rim * 0.5) * alive * f.knob["nectar"])[:, None]
    # Its stem grows up from the roots as the intro goes on, and each beat pushes sap up it
    if scene in (-1, 3):
        root = q["far"][0]
        grown = 3.0 * min(1.0, 0.25 + s.opened / 110) if not wild and not s.drops else 3.0
        stem = q["stem"] & (root < grown) & (near > reach + 0.02)
        since = (f.audio.beat + ear.beats % 4) / 4
        sap = (((root - since * 1.0) % 1.0) < 0.17) & stem
        rgb += c["stem"] * (stem * 0.38 * alive + stem * (root > grown - 0.06) * 0.6)[:, None]
        rgb += c["emerald"] * (sap * (0.25 + 0.35 * ear.thump) * alive)[:, None]
    if not wild and s.opened > 64 and red > 0.05:  # later in the intro, drops of it run down the frame
        run = (near * 1.0 - s.opened / 8 - (q["flap"] / 12)) % 1.0
        rgb += c["ruby"] * ((run < 0.05) * (near > reach) * q["outer"] * 0.8 * alive)[:, None]

    # --- the drop: it refills so hard that red goes down every edge
    if burst < 12:
        front = burst * 1.55
        shell = np.clip(1.4 - np.abs(near - front) * 5, 0, 1)
        behind = (near < front) * np.clip(1.15 - (front - near) * 0.42, 0, 1)
        if scene != 1:
            rgb += c["ruby"] * ((1.2 * shell + 0.9 * behind) * f.knob["nectar"])[:, None]
    if scene == 0 and burst > 4:  # and goes on pumping, a ring for each two beats
        ring = (near - s.since * 0.75) % 1.5
        rgb += c["ruby"] * ((ring < 0.16) * q["outer"] * 0.55 * np.clip((burst - 4) / 4, 0, 1))[:, None]

    # --- four flowers, each opens as the bird gets there
    q["open"] *= np.exp(-beats / 3.2)
    if scene == 1:
        for i, place in enumerate(FLOWERS):
            wide = 0.12 + 0.62 * q["open"][i]
            on = q["far"][place] < wide
            tip = on & (q["far"][place] > wide - 0.06)
            rgb += c["ruby"] * ((on * (0.10 + 0.65 * q["open"][i]) + tip * 0.6) * f.knob["nectar"])[:, None]

    # --- one bloom as big as the cube, its petals opening with the bass
    if scene == 2:
        q["spin"] += beats / 32
        leaf = np.abs(np.cos(np.pi * 5 * (q["turn"] + q["spin"])))
        size = 0.55 + 1.05 * leaf * (0.72 + 0.4 * h.level)
        on = q["wide"] < size
        rim = on & (q["wide"] > size - 0.13)
        rgb += c["ruby"] * ((on * (leaf > 0.55) * 0.30 + rim * 0.85) * f.knob["nectar"])[:, None]
        rgb += c["violet"] * ((leaf < 0.10) * 0.7)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the bird
    light = s.hero_light
    if scene in (0, 3):  # flung round the frame. Each bass note throws it again.
        if sip:
            q["speed"] = min(3.2, q["speed"] + 0.9)
        q["speed"] += (0.45 - q["speed"]) * (1 - np.exp(-beats / 2.5))
        q["head"] = (q["head"] + q["speed"] * beats) % 8
        for twin in range(2 if scene == 3 else 1):
            tour = LAPS[(s.scene // 4 + scene // 3) % 2]
            pos = q["laps"][(s.scene // 4 + scene // 3) % 2]
            head = (q["head"] + 4 * twin) % 8
            behind = (head - pos) % 8
            long = 0.35 + 0.75 * q["speed"]
            tail = (pos > -9) & (behind < long)
            fade = np.where(tail, 1 - behind / long, 0)
            feather = 0.45 + 0.55 * ((behind * 9 - q["flap"]) % 1.0 < 0.5)
            mix = np.clip(behind / long * 1.5 - 0.2, 0, 1)[:, None]
            rgb *= (1 - 0.85 * tail)[:, None]
            one, two = ("violet", "emerald") if twin else ("emerald", "violet")
            tone = c[one] * (1 - mix) + c[two] * mix
            rgb += tone * (fade * feather * 1.15 * light)[:, None]
            i = int(head)
            a, b = corner[tour[i]], corner[tour[(i + 1) % 8]]
            _bird(f, q, rgb, a + (b - a) * (head - i), (b - a) / 2.6, light, 1.15, "violet" if twin else "emerald")
    elif scene == 1:  # corner to corner, two edges in half a beat
        old, new = FLOWERS[(q["flower"] - 1) % 4], FLOWERS[q["flower"]]
        diff = old ^ new
        mid = old ^ (diff & -diff)
        t = 2 * (1 - (1 - min(1.0, q["hop"] / 0.8)) ** 2) * 0.90
        a, b, p = (old, mid, t) if t < 1 else (mid, new, t - 1)
        spot = corner[a] + (corner[b] - corner[a]) * p
        for i, (x, y) in enumerate(((old, mid), (mid, new))):
            idx, along = f.cube.route(x, y)
            gone = t - i - along
            rgb[idx] += c["emerald"] * ((gone > 0) * np.clip(1.1 - gone * 0.8 - q["hop"] * 0.55, 0, 1) * light)[:, None]
        _bird(f, q, rgb, spot, (corner[b] - corner[a]) / 2.6, light, 1.2)
    else:  # hanging by its flower
        away = HOME ^ (4, 1, 2)[q["arm"]]
        jab = np.exp(-q["jab"] * 1.7) * min(1.0, q["jab"] * 8)
        edge = 0.10 + 0.40 * max(0, red) if scene != 2 else 0.25
        r = edge + 0.34 + 0.03 * np.sin(TAU * q["flap"] / 6) - 0.27 * jab
        if q["flit"] < 1:  # flies round to another arm
            r = r * abs(2 * q["flit"] - 1) if q["flit"] > 0.5 else r * (1 - 2 * q["flit"])
            away = away if q["flit"] > 0.5 else HOME ^ (4, 1, 2)[(q["arm"] - 1) % 3]
        way = (corner[away] - corner[HOME]) / 2.6
        idx, along = f.cube.route(HOME, away)
        _bird(f, q, rgb, corner[HOME] + way * 2.6 * r, way, light * alive)
        beak = (along < r - 0.05) & (along > r - 0.05 - 0.13) & q["outer"][idx]
        rgb[idx] += c["beak"] * (beak * (0.7 + 0.6 * jab) * light * alive)[:, None]
