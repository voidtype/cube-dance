"""An office after hours, gone feral, for a wobbling half-time bass tune. The bass runs the building.

LIFT: two pairs of amber lift cars are thrown up and down the posts, one floor for each bass note, and the
doors on the rails crack open when a car hits the top or bottom. COPIER: every note sends a hard scan bar of
cyan, magenta or yellow toner through the cube on its own axis, and where two bars cross the paper burns white.
TUBES: strip lights strike with a stutter, two edges at a time. CHAIR: a post-it yellow box spins on its
wheels, kicked round by each note, lit only where the frame cuts it. A red telephone corner answers the snare.
The intro is one faulty tube and a green exit sign. A quiet part is the empty office: the exit sign and one
slow scan. On the drop the lift doors burst open across the whole cube. Four scenes later, or on a
second drop, they jam and slam, and the machines return in pairs, interrupting each other in turns.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, skin, turned

API = 1
SONG = {"title": "Business Tripping", "artist": "Esseks/Of The Trees", "bpm": 150, "seconds": 132}
SWATCHES = {"tube": "#c9ffe2", "amber": "#ff7a00", "exit": "#00ff48", "phone": "#ff0a1e",
            "cyan": "#00b4ff", "magenta": "#ff0090", "yellow": "#ffd000"}
KNOBS = {"misbehave": Knob(1.0, 0.3, 1.8)}
PADS = {"doors": Pad("fire", "amber"), "copy": Pad("fire", "cyan")}
FLOORS = np.array([-1.12, -0.56, 0.0, 0.56, 1.12])
VISITS = (0, 3, 1, 4, 2, 4, 0, 2, 3, 0, 4, 1)          # the lift never stops where you asked
PAIRS = ((0, 6), (3, 2), (1, 4), (10, 6), (0, 8), (2, 4))  # always a post, so every side sees a tube
STUTTER = np.array([0.8, 0.8, 0.25, 0.25, 0.25, 1, 1, 1])  # a starter catching, over a beat
TONER = ("cyan", "magenta", "yellow")
SHIFTS = ("lift", "copier", "tubes", "chair")


def setup(cube):
    at = Place(cube)
    strip = np.zeros(cube.n, bool)
    strip[np.flatnonzero(cube.edges)] = True
    tubes = np.stack([(strip & (at.edge == e)) for e in range(12)]).astype(np.float32)
    corners = np.stack([at.corner & (at.near == i) for i in range(8)]).astype(np.float32)
    rail = (np.abs(cube.xyz[:, 1]) > 1.0).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "tubes": tubes, "corners": corners,
            "rail": rail, "xyz": cube.xyz.astype(np.float32), "shaft": (cube.xyz[:, 0] * cube.xyz[:, 2] > 0),
            "post": at.post | at.corner & (np.abs(np.abs(cube.xyz[:, 0]) - np.abs(cube.xyz[:, 2])) < 0.25),
            "count": 0, "shift": 0, "jam": False, "car": np.array([-1.12, 1.12]), "ding": np.zeros(2), "bars": [],
            "spin": 0.0, "push": 0.0, "ring": 0.0, "phone": 1, "doors": 99.0, "beats": 0.0, "lamp": 0, "sheet": 0, "glare": 0.0, "lit": 9.0, "swell": 0.0, "scan": 0.0,
            "turn": 0, "since": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, step, wild = s.ear, f.dt / s.span, f.knob["misbehave"]
    if f.discontinuity:
        st["bars"].clear()
        st["doors"], st["shift"] = 99.0, 0
    alive = min(1.0, 3 * f.energy)
    st["beats"] += step
    st["doors"] += step
    st["lit"] += step
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-step / 0.35))
    if h.note:
        st["count"] += 1
        st["push"] = 1.0
        if st["lit"] > 1.4:                                 # a tube needs a moment before the next one
            st["lamp"], st["lit"] = st["lamp"] + 1, 0.0
    if s.drop or f.pad["doors"].pressed:
        st["doors"], st["jam"] = 0.0, s.drops > 1
    elif s.drops and s.scene == 4 and st["shift"] == 3 and f.energy > 0.3:
        st["doors"], st["jam"] = 0.0, True                    # four scenes on, the doors go wrong
    st["shift"] = s.scene

    quiet = s.calm > 6 and h.held < 0.45 and (f.energy < 0.4 or h.since > 2)  # a busy bass keeps the office open
    intro = s.opened < 8 and s.drops == 0
    act = (s.scene + (1 if s.drops == 0 else 0)) % 4
    second = s.drops > 1 or s.scene >= 4                    # the machines start working in pairs
    st["since"] += step
    if h.note and st["since"] > 3.5:                        # the other machine cuts in, on a bass note
        st["turn"], st["since"] = 1 - st["turn"], 0.0
    on = set() if quiet or intro else {SHIFTS[(act + 2 * (second and st["turn"])) % 4]}
    n, lamp, lit, swell = st["count"], st["lamp"], st["lit"], st["swell"]
    doors = st["doors"]
    opening = doors < 8
    dim = 0.25 if doors < 4 else 1.0

    def add(mask, name, bright):
        if bright > 0.004:
            rgb[:] += mask[:, None] * (c[name] * bright)

    # The telephone: one corner, red, answers the snare and rings twice
    if ear.snap:
        st["phone"], st["ring"] = (st["phone"] + 3) % 8, 1.0
    st["ring"] *= np.exp(-step / 0.45)
    if not quiet:
        add(st["corners"][st["phone"]], "phone", 0.8 * st["ring"] * alive * dim)

    # After hours: the exit sign, a faulty tube, one slow scan
    if quiet or intro:
        add(st["corners"][3], "exit", 0.55 * alive)
        faulty = lamp % 4 == 0 and lit < 1
        catch = STUTTER[int(lit * 8)] if faulty else 0.45 + 0.55 * np.exp(-lit / 3)
        add(st["tubes"][PAIRS[(lamp // 4) % 6][0]], "tube", (0.15 + 0.75 * catch) * alive)
        if quiet:
            st["scan"] += step / 16
            y = 1.35 * np.sin(2 * np.pi * st["scan"])
            add(np.clip(1.5 - np.abs(xyz[:, 0] - y) / 0.06, 0, 1), "cyan", 0.55 * alive)
    rgb *= s.light

    show = s.hero_light * alive * dim
    # LIFT
    aim = np.array([FLOORS[VISITS[n % 12]], FLOORS[4 - VISITS[(n + (n // 12) * 5) % 12]]])
    before = st["car"].copy()
    st["car"] += (aim - st["car"]) * (1 - np.exp(-step / 0.09))
    landed = (np.abs(st["car"]) > 0.95) & (np.abs(before) <= 0.95)
    st["ding"] = np.where(landed, 1.0, st["ding"] * np.exp(-step / 1.2))
    if "lift" in on:
        for i, shaft in enumerate((st["shaft"], ~st["shaft"])):
            tall = 0.2 + 0.2 * swell * wild
            car = np.clip((tall - np.abs(xyz[:, 1] - st["car"][i])) / 0.03, 0, 1) * (st["post"] & shaft)
            add(car, "amber", (0.6 + 0.55 * swell) * show)
            if st["ding"][i] > 0.03:                        # its doors: a gap that opens along the rails
                gap = 0.9 * st["ding"][i]
                side = xyz[:, 1] * st["car"][i] > 0
                along = np.abs(xyz[:, 0] if i == 0 else xyz[:, 2])
                wall = np.abs(xyz[:, 2] if i == 0 else xyz[:, 0]) > 1.0
                add(np.clip((gap - along) / 0.03, 0, 1) * (st["rail"] * side * wall), "tube", 0.7 * st["ding"][i] * show)

    # COPIER
    fed = not st["bars"] or st["bars"][-1][0] > 0.4       # one sheet at a time, please
    if (h.note and "copier" in on and fed) or f.pad["copy"].pressed:
        st["sheet"] += 1
        st["bars"].append([0.0, st["sheet"] % 3, 1 if (st["sheet"] // 3) % 2 else -1])
        del st["bars"][:-4]
    for bar in st["bars"]:
        bar[0] += step / 3
    st["bars"] = [b for b in st["bars"] if b[0] < 1]
    if st["bars"]:
        hit = np.zeros(len(xyz), np.float32)
        for go, axis, way in st["bars"]:
            p = xyz[:, axis] * way - (2.9 * go - 1.45)
            # thin across a face, a long hard dash on the four edges it runs along
            wide = 0.11 + 0.24 * min(1, max(0, (1.1 - abs(2.9 * go - 1.45)) / 0.25))
            head = np.clip((wide - np.abs(p)) / 0.03, 0, 1)
            soft = min(1, 6 * go, 6 * (1 - go)) * min(1, 1800 / (head.sum() + 1)) ** 0.6   # a whole face is a lot of light
            add(head * soft, TONER[axis], 1.05 * show)
            hit += head
        add((hit >= 1.5).astype(np.float32), "tube", 1.0 * show)

    # TUBES
    if "tubes" in on:
        a, b = PAIRS[lamp % 6]
        catch = STUTTER[int(lit * 8)] if lamp % 8 == 0 and lit < 1 else min(1, 0.15 + lit * 2.2)
        ends = 0.4 * min(1, max(0, lit - 1.2) / 0.3)    # after the hit they snap shorter, with hard ends
        add((st["tubes"][a] + st["tubes"][b]) * (g.arm >= ends), "tube", catch * (0.45 + 0.6 * swell) * show)
        old = PAIRS[(lamp - 1) % 6]                               # the last pair cools from the ends
        add((st["tubes"][old[0]] + st["tubes"][old[1]]) * (g.arm > lit) * (lit < 1), "magenta", 0.7 * show)

    # CHAIR
    st["push"] *= np.exp(-step / 0.8)
    st["spin"] += step * (0.1 + 1.2 * st["push"] * wild) * (1 if (n // 8) % 2 else -1)
    if "chair" in on:
        d = box(turned(xyz, st["spin"], 0.5 * np.sin(st["beats"] / 5), 0.35), 0.62, 1.05, 1.75)
        edge = np.clip((skin(d, 0.2) - 0.3) * 5, 0, 1)             # hard sides, no glow
        most = min(1, 2400 / (edge.sum() + 1)) ** 0.7
        st["glare"] += (most - st["glare"]) * (1 - np.exp(-step / 0.3))
        add(edge, "yellow", (0.6 + 0.5 * swell) * min(most, st["glare"] + 0.15) * show)

    # The drop: the doors of the whole cube burst open. The second time they jam.
    if opening:
        if st["jam"]:
            wide = 1.4 * abs(np.sin(np.pi * min(doors, 7.5) / 2)) ** 0.5
            across = np.abs(xyz[:, 2])
        else:
            wide = 1.4 * min(1, doors / 0.8) if doors < 5 else 1.4 * max(0, 1 - (doors - 5) / 3)
            across = np.abs(xyz[:, 0])
        leaf = np.clip((0.12 - np.abs(across - wide)) / 0.02, 0, 1)
        inside = (across < wide) * 0.5 * np.exp(-doors / 2.5)
        power = s.hero_light * max(alive, 0.6)
        add(leaf, "tube", power)
        add(inside.astype(np.float32), "amber", power)
    np.clip(rgb, 0, 1, out=rgb)
