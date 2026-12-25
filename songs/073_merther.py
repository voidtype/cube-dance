"""A mad hatter's tea party. The base ring is the table: four lacquered chairs sit at its corners
and two of them slide past each other to swap places on a clap. The hero pours tea: every note tips the pot
at a top corner, and an amber stream falls down that post and throws two drops along the table's edge.
China plates wobble through the frame like dropped coins and go cherry where they cross. Later the plates
thin out and sugar lumps hop from place to place along the far ring.

Intro: one chair, then another guest every eight bars. Breakdown: the chairs leave and one plate settles
lower and lower, wobbling faster and faster, only its lowest side catching the light. Drop: a cherry and white
chequered cloth lands on half the frame, its squares trading places on the beat, and is whipped off sideways
while all four guests change places. Second drop: the party is upside down, chairs on the ceiling and tea
pouring up, and it opens with one huge leaning plate that smashes into six flying shards.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "MERTHER", "artist": "Mau P", "bpm": 128, "seconds": 189}
SWATCHES = {"tea": "#ff8a0a", "china": "#cfe6ff", "cobalt": "#1430ff", "mint": "#00e08a",
            "cherry": "#ff0f3c", "lilac": "#a23cff"}
KNOBS = {"tea": Knob(1.0, 0, 1.4), "plates": Knob(1.0, 0, 1.4), "chairs": Knob(1.0, 0, 1.4)}
PADS = {"change places": Pad("fire", "mint"), "tablecloth": Pad("fire", "cherry"),
        "upside down": Pad("hold", "lilac")}
GUESTS = ("mint", "cherry", "mint", "lilac")
PASS = (0, 2, 1, 3)  # the pot is handed across the table, not round it


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Distance round the table, 0-4, whole numbers at the corners. Posts sit on whole numbers.
    seat = np.select([(np.abs(z) >= np.abs(x)) & (z < 0), (x > 0) & (np.abs(x) >= np.abs(z)), z > 0],
                     [(x + 1) / 2, 1 + (z + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - z) / 2) % 4
    sixth = at.around * 6
    m = {"shard": sixth.astype(int) % 6, "crack": np.abs(sixth % 1 - 0.5).astype(np.float32),
         "fling": np.array([0.9, -0.7, 0.45, -1.0, 0.7, -0.4], np.float32), "hop": 0.0}
    return m | {"hero": Hero("lead", 330, 1300), "bass": Hero("bass"), "score": Score(), "at": at, "seat": seat.astype(np.float32),
            "start": np.arange(4.0), "goal": np.arange(4.0), "go": 9.0, "turn": 0,
            "pours": [], "pot": 0, "since": 9.0, "wobble": 0.0, "cloth": 99.0, "party": 999.0, "parties": 0}


def _apart(a, b):
    return np.abs((a - b + 2) % 4 - 2)


def _hard(d, edge=0.02):
    """1 where d is under 0, with a crisp side."""
    return np.clip(0.5 - d / edge, 0, 1)


def _swap(m, everyone, way=1):
    m["start"], m["go"] = m["goal"].copy(), 0.0
    goal = m["goal"].copy()
    if everyone:
        goal += way
    else:
        here = m["turn"] % 4
        goal[np.round(m["goal"]) % 4 == here] += 1
        goal[np.round(m["goal"]) % 4 == (here + 1) % 4] -= 1
        m["turn"] += 3
    m["goal"] = goal


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g, seat = m["hero"], m["at"], m["seat"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        m["pours"].clear()
        m["cloth"], m["party"], m["parties"] = 99.0, 999.0, 0
        m["start"], m["goal"], m["go"] = np.arange(4.0), np.arange(4.0), 9.0
    # A real drop, long after the last one, turns the party over. A short dip and return doesn't.
    m["party"] += beats
    if s.drop:
        if m["party"] > 120:
            m["parties"] += 1
        m["party"] = 0.0
    over = (m["parties"] > 0 and m["parties"] % 2 == 0) != bool(f.pad["upside down"].held)
    up = 1 - g.up if over else g.up  # the whole party turns over
    way = -1 if f.reverse else 1
    calm = float(np.clip(s.calm / 4, 0, 1))
    raging = s.storm > 0.5
    smash = m["parties"] > 0 and m["parties"] % 2 == 0  # this party's drop breaks the china
    scene = s.scene % 4 if raging else 0

    # --- the chairs ------------------------------------------------------------
    m["go"] += beats
    m["cloth"] += beats
    if s.drop or f.pad["tablecloth"].pressed:
        m["cloth"] = 0.0
    if s.drop or f.pad["change places"].pressed:
        _swap(m, True, way)
    elif ear.snap and m["go"] > 1.6 and calm < 0.5:
        _swap(m, scene == 3, way)
    a = min(1.0, m["go"] / 0.7)
    a = a * a * (3 - 2 * a)
    where = m["start"] + (m["goal"] - m["start"]) * a
    guests = 4 if raging else 2 if s.drops else min(4, 1 + s.opened // 32)
    for i in range(guests):
        p = where[i]
        sat = max(0.0, 1 - 5 * abs(p - round(p)))  # the back only stands up when seated
        tall = 0.09 + (0.27 + 0.10 * ear.thump) * sat
        chair = _hard(_apart(seat, p) - 0.16, 0.03) * _hard(up - tall)
        rgb += (chair * (0.55 + 0.4 * ear.thump) * (1 - calm) * k["chairs"] * (0.65 + 0.35 * (1 - h.shine))
                )[:, None] * c[GUESTS[i]]

    # --- the plates ------------------------------------------------------------
    # A spinning coin: the lower it gets, the faster it rattles round
    fall = min(1.0, s.calm / 40) if calm > 0 else 0.0
    m["wobble"] = (m["wobble"] + way * beats * (0.25 + 0.75 * fall**2)) % 1
    plates = 0 if not raging and calm == 0 and s.opened < 64 else 1
    if raging:
        plates = (2, 1, 2, 1)[scene] if smash else (1, 2, 1, 2)[scene]
        if m["cloth"] < 8:
            plates = 0  # the drop has the room to itself
    y = 2 * up - 1
    crossed = None
    for i in range(plates):
        phase = TAU * (m["wobble"] * (1 if i % 2 == 0 else -1) + i / 3)
        lean = (0.55 - 0.40 * fall) if calm > 0 else 0.42
        level = (0.45 - 1.15 * fall) if calm > 0 else (0.25, 0.62, -0.1)[i]
        plane = y - level - lean * (g.x * np.cos(phase) + g.z * np.sin(phase))
        rim = _hard(np.abs(plane) - 0.07)
        glaze = _hard(np.abs(np.abs(plane) - 0.115) - 0.03)  # a cobalt line either side of the white
        if calm > 0:  # as it settles only the side nearest the table shines, racing round
            facing = (g.x * np.cos(phase) + g.z * np.sin(phase)) / np.maximum(np.hypot(g.x, g.z), 0.1)
            near = _hard(facing - 1.1 + 1.2 * calm, 0.04)
            rim, glaze = rim * near, glaze * near
        rgb *= (1 - np.maximum(rim, glaze))[:, None]  # china is solid: it hides the chair behind it
        rgb += (rim * (0.62 + 0.3 * ear.thump) * k["plates"])[:, None] * c["china"]
        rgb += (glaze * 0.75 * k["plates"])[:, None] * c["cobalt"]
        body = _hard(np.abs(plane) - 0.145)
        if crossed is not None:
            both = crossed * body
            rgb *= (1 - both)[:, None]
            rgb += (both * k["plates"])[:, None] * c["cherry"]
        crossed = body

    # --- sugar, hopping round the ring across from the table ---------------------
    m["hop"] = (m["hop"] + way * beats) % 64
    if raging and scene >= (1 if smash else 2) and m["cloth"] >= 8:
        step = np.floor(m["hop"]) + np.clip((m["hop"] % 1) / 0.4, 0, 1) ** 2
        lumps = _hard(np.abs((seat - step / 4 + 0.5) % 1 - 0.5) - 0.055)  # one on each side
        far = _hard(0.9 - up)
        meet = 0.0
        if smash:  # a second set comes the other way and they flare where they meet
            back = _hard(np.abs((seat + step / 4 + 0.5) % 1 - 0.5) - 0.055)
            meet, lumps = lumps * back * far, np.maximum(lumps, back)
        lumps = lumps * far
        rgb *= (1 - lumps)[:, None]
        rgb += ((lumps - meet) * k["plates"])[:, None] * c["china"]
        if smash:
            rgb += (meet * k["plates"])[:, None] * c["cherry"]

    # --- the tablecloth, whipped away on the drop --------------------------------
    if m["cloth"] < 8 and smash:
        # One huge leaning plate, dead still for a beat. Then it's in six pieces.
        t = m["cloth"]
        fly = np.clip((t - 1) / 7, 0, 1) ** 0.7
        turn = TAU * (0.09 + 0.12 * fly)
        lean = g.x * np.cos(turn) + g.z * np.sin(turn)
        plane = np.abs(y - 0.6 * lean - (1.5 * fly * m["fling"])[m["shard"]])
        half = 0.58 - 0.46 * fly
        whole = _hard(m["crack"] - (0.5 - 0.16 * fly if t > 1 else 9), 0.01)
        body = _hard(plane - half) * whole
        face = _hard(plane - half + 0.09) * whole
        rgb *= (1 - body)[:, None]
        rgb += ((body - face) * k["plates"])[:, None] * c["cobalt"]
        odd = (m["shard"] % 2 == 1) & (t > 1)
        rgb += (face * ~odd * k["plates"])[:, None] * c["china"]
        rgb += (face * odd * k["plates"])[:, None] * c["lilac"]
    elif m["cloth"] < 8:
        t = m["cloth"]
        gone = -1.1 + 2.3 * np.clip((t - 1) / 7, 0, 1) ** 2 if t > 1 else -1.2
        # hangs over the top half of the posts and slides off towards one side
        left = _hard(0.56 - up + 0.18 * np.clip(t - 1, 0, 1)) * _hard(gone - g.x, 0.04)
        check = (np.floor(seat * 5 + 0.5) + np.floor(up * 9) + (int(t) if t < 4 else 0)).astype(int) % 2 == 0
        rgb *= (1 - left)[:, None]
        rgb += (left * check)[:, None] * c["cherry"]
        rgb += (left * ~check * (0.9 if t < 4 else 0.0))[:, None] * c["china"]

    rgb *= s.light

    # --- the tea ---------------------------------------------------------------
    # The lead tips the pot. While it rests in a drop, the bass line does. Quick notes share one pour.
    low = m["bass"].hear(f.audio, ear, f.dt, s.span)
    m["since"] += beats
    lead = h.note and m["since"] > 0.4
    if (lead or raging and low.note and m["since"] > 1.4) and f.energy > 0.05:
        m["since"] = 0.0
        m["pot"] += 1
        m["pours"] = m["pours"][-5:] + [[0.0, PASS[m["pot"] % 4], 0.25]]
    if m["pours"] and h.on:
        m["pours"][-1][2] = min(2.0, max(m["pours"][-1][2], m["pours"][-1][0]))  # a long note keeps pouring
    tea = np.zeros(g.n, np.float32)
    for pour in m["pours"]:
        pour[0] += beats
        age, q, long = pour
        gap = _apart(seat, q)
        front = 0.78 - 0.8 * age - 2.2 * age**2
        since = max(0.0, age - long)
        tail = 1.0 - 0.8 * since - 2.2 * since**2
        stream = _hard(gap - 0.13, 0.02) * _hard(front - up) * _hard(up - tail)
        tea = np.maximum(tea, stream)
        spout = _hard(gap - 0.24, 0.02) * _hard(0.9 - up) * max(0.0, 1 - since / 0.5)
        tea = np.maximum(tea, spout)
        wet = age - 0.45
        if wet > 0:
            pool = _hard(gap - min(0.32, 0.15 + 0.5 * wet), 0.02) * _hard(up - 0.05)
            tea = np.maximum(tea, pool * max(0.0, 1 - max(0.0, age - long) / 1.6))
            run = 0.25 + 0.95 * wet  # one drop each way along the edge, gone at the next chairs
            if run < 1:
                tea = np.maximum(tea, _hard(np.abs(gap - run) - 0.05, 0.02) * _hard(up - 0.09))
    m["pours"] = [p for p in m["pours"] if p[0] - p[2] < 2]
    tea *= s.hero_light * k["tea"]
    rgb *= (1 - 0.9 * np.minimum(tea, 1))[:, None]
    rgb += tea[:, None] * c["tea"]
