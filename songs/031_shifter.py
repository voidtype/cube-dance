"""A manual gearbox, for a voice that drives it. The frame is sawn into collars that clunk round a quarter
turn at a time, one per beat, until on the shift they all slot into line and one whole post is in gear.

The gear stick is MC Chickaboo: every phrase throws a chalk-white knob through an H gate, down a post,
across, up the next, drawing its line and seating in a corner. The revs are the bass: a red tacho arc winds
round the frame to its redline and falls back at each shift. Alone at first, there's just the stick and an
idling needle. The drop is the clutch: two red plates start at opposite faces, slam together in the middle,
and the turning gears open out from where they hit. Eight bars at a time the box changes: a stack of
collars, two slanted gears meshing in opposite directions, the tacho, and a driveshaft on the cube's long
diagonal, where the later drops begin. A breakdown is neutral: one loose cog tumbles in the dark.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "Shifter (feat. MC Chickaboo)", "artist": "Timo Maas/MC Chickaboo", "bpm": 130, "seconds": 335}
SWATCHES = {"steel": "#008f9e", "redline": "#ff0a24", "chalk": "#f4ffe2", "oil": "#d06a00"}
KNOBS = {"stick": Knob(1.0, 0, 1.4), "revs": Knob(1.0, 0, 1.4)}
PADS = {"shift": Pad("fire", "chalk"), "clutch": Pad("hold", "steel")}
TAU = 2 * np.pi
GATE = (2, 4, 2, 1)  # corner bits to flip: along a post, across, along a post, round the side
BANDS = 5


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    long = np.array([1, 1, 1]) / np.sqrt(3)
    u = np.array([1, -1, 0]) / np.sqrt(2)
    v = np.cross(long, u)
    depth = p @ long / np.sqrt(3)  # -1 to 1 along the diagonal

    def cut(t):
        """Which collar, and the hard dark groove between collars."""
        q = np.clip((t + 1) / 2, 0, 0.9999) * BANDS
        return q.astype(int), (np.abs(q % 1 - 0.5) < 0.43).astype(np.float32)

    dial = (0.625 - np.arctan2(at.y, at.x) / TAU) % 1.0  # clockwise from bottom left
    return {"voice": Hero("voice", 300, 1400), "bass": Hero("bass", 45, 200), "score": Score(), "at": at,
            "stack": cut(at.y), "shaft": cut(depth), "depth": depth,
            "about": np.arctan2(p @ v, p @ u) / TAU % 1.0, "roll": np.arctan2(at.y, at.z) / TAU % 1.0,
            "dial": dial * 4 / 3, "tick": (dial * 32 % 1 < 0.62).astype(np.float32),
            "seat": at.gaps.argmin(axis=1), "arm": at.arm,
            "goal": np.zeros(BANDS), "pos": np.zeros(BANDS), "vel": np.zeros(BANDS),
            "mesh": np.zeros(3), "n": 0, "gear": 0, "revs": 0.2, "locked": 9.0, "clutch": 0.0,
            "knob": 0, "gate": 0, "moves": [], "waited": 9.0, "spin": 0.0, "lull": 0.0, "bite": 9.0, "first": True}


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    voice, bass, at = m["voice"], m["bass"], m["at"]
    s = m["score"].follow(f, voice)
    ear, span = s.ear, s.span
    bass.hear(f.audio, ear, dt, span)
    beats = dt / span
    if f.discontinuity:
        m["moves"].clear()
        m.update(n=0, revs=0.2, locked=9.0, bite=9.0, lull=0.0, first=True)
    alive = min(1.0, 4 * f.energy)
    way = -1 if f.reverse else 1

    # --- the gearbox: beats turn collars, the eighth one is the shift -----------------------
    m["locked"] += beats
    m["bite"] += beats
    # The engine is let in by a drop, or on the first shift once the beat has settled
    land = s.drop or m["first"] and s.opened >= 24 and ear.beat and m["n"] == 7 and s.storm > 0.25
    if land:
        m["n"], m["bite"], m["first"] = -1, 0.0, False
    shift = f.pad["shift"].pressed
    if ear.beat and s.drive > 0.4 or land:
        m["n"] = n = (m["n"] + 1) % 8
        shift = shift or n == 0
        if 1 <= n <= BANDS:
            m["goal"][n - 1] += way * (1 if n % 2 else -1)
        elif n == 6:
            m["goal"][::2] += way
    if shift:
        m["gear"] = (m["gear"] + 1) % 6
        m["revs"], m["locked"] = 0.25 + 0.05 * m["gear"], 0.0
        # Everything slots into one line, by the short way round
        line = m["gear"] * 3
        m["goal"] = m["goal"] + (line - m["goal"] + 2) % 4 - 2
    gear = m["gear"]
    # A stiff, slightly loose spring: quick, a little overshoot, then dead still
    h = min(beats, 0.25) / 4
    for _ in range(4):
        m["vel"] += h * (900 * (m["goal"] - m["pos"]) - 34 * m["vel"])
        m["pos"] = m["pos"] + h * m["vel"]
    disengaged = max(float(m["n"] == 7 and s.drive > 0.4), f.pad["clutch"].held)
    m["clutch"] += (disengaged - m["clutch"]) * (1 - np.exp(-beats / 0.08))
    m["revs"] = min(1.0, m["revs"] + beats * 0.75 / 8 * (s.drive > 0.4))
    m["lull"] += ((s.drive < 0.5) - m["lull"]) * (1 - np.exp(-beats / (2.0 if s.drive < 0.5 else 0.3)))
    lull, storm = m["lull"], s.storm
    lift = ear.lift * lull
    lock = np.exp(-max(0, m["locked"] - 0.35) / 0.35)
    growl = 0.55 * bass.level + 0.45 * ear.thump
    power = (0.42 + 0.58 * growl) * alive * (1 - 0.88 * m["clutch"])

    scene = ((3, 1, 0, 2) if s.drops > 1 else (0, 1, 2, 3))[s.scene % 4]
    lap = s.scene // 4  # the second time round each scene is doubled
    began = storm > 0.05 and not m["first"]
    paint = c["steel"] if lap % 2 == 0 else c["oil"]
    working = began * min(1.0, 1.5 * storm)
    out = np.zeros(f.cube.n, np.float32)
    hot = np.zeros(f.cube.n, np.float32)
    if began and scene in (0, 3):  # collars on a post, or on the long diagonal
        (band, groove), angle, sides = (m["stack"], at.around, 4) if scene == 0 else (m["shaft"], m["about"], 6)
        folds = 2
        off = (angle - 0.5 / sides - m["pos"][band] / sides) * folds % 1.0
        off = np.minimum(off, 1 - off) / folds
        cog = (off < (0.10 if scene == 0 else 0.075)) * groove
        out += cog * power
        hot += cog * lock
    elif began and scene == 1:  # two slanted gears in mesh, a tooth every half beat
        half = np.floor(2 * (max(m["n"], 0) + np.clip(f.audio.beat, 0, 0.999))) if s.drive > 0.4 else m["mesh"][2]
        m["mesh"][2] = half
        m["mesh"][0] += ((half - m["mesh"][0] + 8) % 16 - 8) * (1 - np.exp(-beats / 0.05))
        teeth = 3 + gear % 3
        side = np.where(at.x > 0, 1.0, -1.0)
        tooth = (m["roll"] * teeth + side * (0.5 * m["mesh"][0] * way + 1.1 * at.x) + 0.25 * side) % 1.0
        cog = (tooth < 0.27) * (np.abs(at.x) > 0.04)
        out += cog * power * np.where(at.x * (1 if int(half) % 2 else -1) > 0, 1.0, 0.45)
        hot += cog * lock * (np.abs(at.x) < 0.45)
    gears = (paint * 1.25 * out[:, None] * (1 - 0.7 * hot[:, None]) + c["chalk"] * (0.85 * hot * alive)[:, None])
    # As the plates hit, the gears open out from the middle
    along = np.abs(m["depth"] if s.drops > 1 else at.x)
    bite = m["bite"]
    if bite < 3.2:
        gears *= (along < (bite - 1) / 1.8)[:, None]
    rgb += gears * working

    # --- the revs: a tacho on two faces, winding up between shifts -----------------------------
    dial_on = began and scene == 2
    rev = m["revs"] * (1 - 0.7 * m["clutch"]) + 0.10 * bass.level * (s.drive > 0.4)
    rev = rev * (1 - lull) + lull * (0.10 + 0.28 * bass.level + 0.75 * lift)
    show = max(1.1 * dial_on * working, 0.8 * lull * (0.35 + lift), 0.8 * (1 - working) * (1 - lull)) * alive * f.knob["revs"]
    if show > 0.02 and bite > 1.5:
        face = np.abs(at.z) > 0.8 if dial_on else at.z > 0.8
        dial = np.where(at.z < 0, 1 - m["dial"], m["dial"])  # each side reads left to right from outside
        dial = np.where(m["dial"] <= 1, dial, 9.0)
        fill = (dial < rev) * face * m["tick"]
        red = dial > 0.72
        needle = (np.abs(dial - rev) < 0.028) * face
        body = fill * show * (0.35 + 0.65 * growl)
        rgb += c["oil"] * (body * ~red * (1.2 if dial_on else 0.3 + 0.6 * lift))[:, None]
        rgb += c["redline"] * (body * red * 1.2 + needle * show)[:, None]
        if dial_on:  # the four shafts between the faces fill with the gear number, one notch each
            deep = (at.z + 1) / 2
            shaft = (np.abs(at.x) > 0.8) & (np.abs(at.y) > 0.8) & (np.abs(at.z) < 0.8)
            notch = (deep * 7 % 1 < 0.6) & (deep * 7 < gear + 1)
            rgb += c["steel"] * (shaft * notch * power * 1.2 * working)[:, None]

    # --- neutral: a loose cog tumbling in the dark -----------------------------------------------
    if lull > 0.02:
        m["spin"] += way * beats * (0.035 + 0.10 * lift)
        p = turned(f.cube.xyz, TAU * 0.6 * m["spin"], TAU * m["spin"], 0.6)
        ring = skin(donut(p, 1.45, 0.24), 0.10)
        cogs = np.arctan2(p[:, 2], p[:, 0]) / TAU * 18 % 1 < 0.6
        rgb += c["steel"] * (ring * cogs * lull * alive * (0.45 + 0.4 * bass.level))[:, None]

    # --- the clutch: two plates race in and bite ---------------------------------------------------
    if bite < 2.2:
        rgb *= 0.15 if bite < 1 else 1.0
        spot = 1 - min(1.0, bite) ** 2.2
        plate = np.abs(along - spot * 0.95) < (0.07 + 0.10 * spot if bite < 1 else 0.13)
        rgb += c["redline"] * (plate * np.exp(-max(0, bite - 1) / 0.5))[:, None] * 1.1
        if bite > 0.9:  # sparks where they meet
            rgb += c["chalk"] * (plate * (at.grain > 0.55) * np.exp(-(bite - 0.9) / 0.35))[:, None]

    talk = voice.shine * f.knob["stick"]
    rgb *= (1 - 0.45 * min(1.0, talk)) * s.light

    # --- the stick: the voice throws it through the gate -------------------------------------------
    m["waited"] += beats
    if voice.note and m["waited"] > 0.45:
        bit = GATE[m["gate"] % 4]
        m["gate"] += 1
        m["moves"] = m["moves"][-3:] + [[m["knob"], m["knob"] ^ bit, 0.0]]
        m["knob"] ^= bit
        m["waited"] = 0.0
    loud = min(1.0, alive * 1.2) * f.knob["stick"] * s.hero_light
    for one in m["moves"]:
        one[2] += beats
        last = one is m["moves"][-1]
        gone = one[2]
        idx, way_along = f.cube.route(one[0], one[1])
        head = min(1.0, gone / 0.28) ** 0.6
        line = (way_along < head) * np.exp(-gone / (0.9 if last else 0.5)) * 0.75
        ball = (np.abs(way_along - np.clip(head, 0.05, 0.95)) < 0.06) * last
        mix = np.maximum(line, ball * (0.35 + 0.65 * max(voice.level, np.exp(-gone)))) * loud
        rgb[idx] *= (1 - np.clip(1.5 * mix, 0, 1))[:, None]
        rgb[idx] += c["chalk"] * mix[:, None]
    if m["moves"] and m["waited"] > 0.25:  # home, and the corner it sits in takes the clunk
        seat = (m["seat"] == m["knob"]) & (m["arm"] < 0.42)
        rgb += c["chalk"] * (seat * loud * (0.10 + 0.9 * np.exp(-(m["waited"] - 0.25) / 0.6)))[:, None]
    f.light("shift", c["chalk"], 0.2 + 0.8 * lock)
