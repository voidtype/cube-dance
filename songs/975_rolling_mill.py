"""Night shift at a steel rolling mill. The verses pass one fat orange slab back and forth through a dark frame:
every pass the cold blue roll drops a notch and the slab comes back thinner and longer. In a breakdown it goes back in
the furnace, one square mouth of slow fire behind a lifting door. The drop shoots it out as a white-hot wire that whips
round the edges, cooling to dull red along its tail, and each growl of the bass sends a white swelling down its length.
Later the wire is laid down in loops that stack up from the floor, chopped by the snare into flying billets, or split
into two that run at each other. The second drop starts with the pair, the third with the shear."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All Night (Emperor Remix)", "artist": "Camo & Krooked & Emperor", "bpm": 175, "seconds": 230}
SWATCHES = {"steel": "#2b62a8", "slab": "#ff5a08", "white": "#fff0b8"}
HEAT = np.array([0, 0.25, 0.55, 0.8, 1.0])
RED, GREEN, BLUE = np.array([[0, 0.34, 1, 1, 1], [0, 0.015, 0.24, 0.58, 0.93], [0, 0, 0.01, 0.07, 0.68]])
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)  # once through every corner
ORDER = ((0, 1, 2, 3), (2, 3, 0, 1), (3, 0, 2, 1))  # run, loops, pair, shear


def glow(rgb, heat):
    """Iron at this temperature, 0 cold to 1 white."""
    on = np.flatnonzero(heat > 0.01)
    h = heat[on]
    rgb[on] += np.stack((np.interp(h, HEAT, RED), np.interp(h, HEAT, GREEN), np.interp(h, HEAT, BLUE)), 1).astype(np.float32)


def setup(cube):
    p = cube.xyz / 1.3
    legs = [cube.route(a, LOOP[(i + 1) % 8]) for i, a in enumerate(LOOP)]
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": p[:, 0], "y": p[:, 1], "z": p[:, 2],
            "legs": legs, "swing": 0.0, "passes": 0, "thick": 1.5, "head": 0.0, "born": 0.0, "lumps": [],
            "cut": 0.0, "rings": 0, "fall": 1.0, "fire": 0.0, "door": 0.0, "spark": 0.0, "sparked": 0}


def wire(s, n, head, long, back=False, cut=0.0):
    """Heat of a wire that ends at ``head``, in edges along the loop."""
    heat = np.zeros(n, np.float32)
    for i, (idx, along) in enumerate(s["legs"]):
        behind = ((i + along - head) if back else (head - i - along)) % 8.0
        h = np.where(behind < long, 1.0 - 0.62 * behind / max(long, 0.1), 0.0)
        for lump, power in s["lumps"]:  # the growl runs down it from the hot end
            h = np.where((np.abs(behind - lump) < 0.17) & (behind < long), np.maximum(h, 0.55 + 0.45 * power), h)
        if cut > 0.01:
            h = h * ((behind * 2) % 1.0 > 0.5 * cut)
        heat[idx] = np.maximum(heat[idx], h)
    return heat


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats, x, y, z = s.ear, f.dt / s.span, m["x"], m["y"], m["z"]
    if f.discontinuity:
        m.update(swing=0.0, passes=0, thick=1.5, lumps=[], rings=0, fall=1.0, fire=0.0, door=0.0, born=0.0, cut=0.0)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 4 * f.energy)
    if s.drop:
        m.update(head=2.0, born=0.0, lumps=[], spark=1.0, sparked=3, rings=0, fall=1.0, passes=0, thick=1.5, swing=0.0)
    if h.note:
        m["lumps"] = m["lumps"][-1:] + [[0.0, 1.0]]
    for lump in m["lumps"]:
        lump[0] += 1.6 * beats
        lump[1] *= np.exp(-beats / 2.5)
    m["lumps"] = [v for v in m["lumps"] if v[0] < 4]
    m["spark"] *= np.exp(-beats / 0.35)
    resting = s.calm > 4 and s.since > 8
    m["fire"] = ease(m["fire"], float(resting), 1.5)
    storm = 1.0 if s.since < 20 else float(np.clip(2.5 * s.storm - 0.9, 0, 1))
    mill = (1 - storm) * (1 - m["fire"])

    if mill > 0.02:
        pace = 0.5 if s.togo < 32 else 0.25  # passes in a beat
        was = int(m["swing"])
        m["swing"] += pace * beats
        if int(m["swing"]) != was:
            m["passes"] = (m["passes"] + 1) % 8
        goal = 1.5 * 0.7 ** m["passes"]
        m["thick"] = ease(m["thick"], goal, 0.3)
        thick, half = m["thick"], min(1.0, 0.42 / m["thick"] ** 0.5)
        turn = m["swing"] % 2.0
        centre = 1.15 * (1 - 2 * abs(turn - 1)) * (1.0 if half < 0.9 else 0.8)
        top = -1.12 + thick
        body = (np.abs(x - centre) < half) & (y < top)
        hot = 0.42 + 0.20 * h.level + 0.10 * ear.thump
        bite = np.clip(1 - np.abs(x) / 0.3, 0, 1) * 0.3
        glow(rgb, body * np.minimum(1.0, hot + bite) * mill * alive)
        roll = (np.abs(y - top - 0.10) < 0.05) & ~body  # the roll, always just above it
        stand = (np.abs(x) < 0.09) & ~body
        rgb += c["steel"] * ((roll * 0.75 + stand * (0.25 + 0.5 * ear.thump)) * mill * alive)[:, None]

    if m["fire"] > 0.02:
        # One square mouth. The door is a hard line, and lifts as the drop gets nearer.
        m["door"] = ease(m["door"], 1.0 if s.togo < 33 else 0.45 + 0.25 * h.level, 6.0)
        edge = -1.1 + 2.3 * m["door"]
        lick = 0.40 + 0.13 * np.sin(4 * x + 2.2 * y + 0.9 * f.t) + 0.11 * np.sin(3.1 * x - 5 * y + 1.7 * f.t)
        mouth = (z > 0.80) & (y < edge)
        glow(rgb, mouth * (lick + 0.22 * h.level) * m["fire"] * alive)
        door = (z > 0.80) & (np.abs(y - edge - 0.05) < 0.05)
        rgb += c["steel"] * (door * m["fire"] * alive)[:, None]
    else:
        m["door"] = 0.0

    if storm > 0.02:
        kind = ORDER[(max(s.drops, 1) - 1) % 3][s.scene % 4]
        m["born"] += beats
        m["head"] += beats * (1.5 if s.since < 3 else 0.65 + 0.6 * h.level)
        long = (min(4.6, 2.0 + 2.0 * m["born"]) if s.since < 4 else max(3.3, 4.6 - 0.5 * (s.since - 4)))
        if kind == 0:
            heat = wire(m, f.cube.n, m["head"], long)
        elif kind == 1:  # loops fall one a beat and lie on each other
            if ear.beat:
                m["rings"], m["fall"] = (m["rings"] + 1) % 9, 0.0
            m["fall"] = min(1.0, m["fall"] + 1.4 * beats)
            step = 2.0 / 9
            level = (y + 1.08) / step
            pile = (level < m["rings"]) & (level % 1.0 < 0.62)
            age = np.clip(m["rings"] - level, 0, 9)
            heat = pile * (0.74 - 0.05 * age + 0.2 * h.level * (age < 2))
            now = -1.0 + step * m["rings"]
            falling = 1.0 + (now - 1.0) * m["fall"] ** 2
            heat = np.maximum(heat, (np.abs(y - falling) < 0.09) * 1.0)
        elif kind == 2:
            heat = np.maximum(wire(m, f.cube.n, m["head"], min(long, 2.1)),
                              wire(m, f.cube.n, -m["head"], min(long, 2.1), back=True))
        else:
            m["cut"] = 1.0 if ear.snap else ease(m["cut"], 0.45, 1.2)
            heat = wire(m, f.cube.n, m["head"], min(long * 1.6, 5.2), cut=m["cut"])
        if kind != 1 and ear.snap:  # the shear spits where the hot end is
            m["spark"], m["sparked"] = 1.0, LOOP[int(round(m["head"])) % 8]
        if s.since < 4:  # just out of the rolls, white nearly to the tail
            heat = np.where(heat > 0, np.minimum(1.0, heat + 0.45 * (1 - s.since / 4)), 0.0)
        glow(rgb, heat * storm * alive * (0.86 + 0.14 * ear.thump))
        if m["spark"] > 0.05 and kind != 1:
            rgb[f.cube.corner[m["sparked"]]] += c["white"] * (0.9 * m["spark"] * storm)
    rgb *= max(s.light, 0.0 if m["fire"] < 0.02 else 0.6 * s.hero_light)
