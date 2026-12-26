"""The glass in a prison visiting room, with you on one side of it. The front of the cube is the pane, so clean you can
hardly see it. A peach hand is pressed to the left of it and a petrol-green hand to the right, never quite level, and
each word sung moves one of them nearer and fogs the pane a little from its corners. On the drop one thick white bar
wipes right across the front, and the hands slap the same spot. From there every kick is a slap, and each one sends two
square ripples out through the frame, a peach one and a green one with black between them: the glass was warm all along.
The hands race round the pane to meet, and then the pane swings like a door, so only one side of the cube is lit at a
time.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tell Me Why (Tv Rock Remix)", "artist": "Supermode", "bpm": 128.0, "seconds": 247}
SWATCHES = {"ice": "#c4ecff", "peach": "#ff7a48", "petrol": "#00a088", "fog": "#7f98a8"}
KNOBS = {"fog": Knob(1.0, 0, 1.5), "ripples": Knob(1.0, 0.2, 1.5)}
SPOTS = np.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], np.float32)  # floor, top, left, right


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.71
    # The way round the pane from the middle of the floor: 0 there, 1 in the middle of the top, + on the right
    ax = np.abs(x)
    trip = np.where(y < -0.71, np.minimum(ax, 1), np.where(y > 0.71, 4 - np.minimum(ax, 1), 2 + y)) / 4
    trip = np.where(front, trip, 9.0).astype(np.float32)
    depth = (1 - z) / 2
    rings = np.stack([np.maximum(np.abs(x - a), np.abs(y - b)) + 1.3 * depth for a, b in SPOTS]).astype(np.float32)
    corner = np.minimum(1, np.maximum(0, 1.0 - g.arm)).astype(np.float32)  # 1 in a corner
    return {
        "voice": Hero("voice", 350, 1300), "score": Score(), "x": x, "y": y, "z": z, "front": front, "trip": trip,
        "right": x > 0, "rings": rings, "corner": corner, "grain": g.grain,
        "near": np.where(front, 1.0, 0.0).astype(np.float32),
        "rim": (front & ((np.abs(x) > 0.93) | (np.abs(y) > 0.93))).astype(np.float32),
        # the sides the door can stand on, and how far each light is from its hinge: front, right, front, left
        "sides": [(front, (1 + x) / 2), (x > 0.71, (1 - z) / 2), (front, (1 - x) / 2), (x < -0.71, (1 - z) / 2)],
        "face": np.where(front, 1.0, 0.6).astype(np.float32),
        "hands": np.array([0.42, 0.62]), "goal": np.array([0.42, 0.62]), "press": np.zeros(2), "turn": 0,
        "fog": 0.0, "swipe": 9.0, "ripples": [], "door": 0, "swung": 9.0, "slap": 0.0, "spot": 0, "race": 0.0,
    }


def hand(gap):
    """A palm with four fingers above it, seen as blocks along the frame."""
    palm = np.abs(gap) < 0.062
    fingers = (gap > 0.075) & (gap < 0.195) & ((gap - 0.075) % 0.030 < 0.018)
    return (palm | fingers).astype(np.float32)


def paint(rgb, how, colour):
    on = np.flatnonzero(how > 0.004)  # most lights are off, so skip them
    rgb[on] += how[on, None].astype(np.float32) * (colour if colour.ndim == 1 else colour[on])


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    v = m["voice"]
    s = m["score"].follow(f, v)
    ear, step, drive = s.ear, dt / s.span, s.drive
    alive = 1.0 if s.since < 3 else min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["ripples"].clear()
        m.update(fog=0.0, swipe=9.0, slap=0.0)
    x, y, front, face = m["x"], m["y"], m["front"], m["face"]
    together = drive > 0.5 and (s.drops > 0 or s.storm > 0.5)  # slaps, not just longing
    scene = s.scene % 4 if together else -1

    # --- the drop: one swipe, then the slap ---
    if s.drop:
        m["swipe"], m["spot"] = 0.0, 0
        m["ripples"], m["fog"] = [], 0.0
        m["slap"] = 0.0
    m["swipe"] += step
    # --- fog, from the corners in, a little more with each word ---
    if v.note and not together:
        m["fog"] = min(1.0, m["fog"] + 0.035)
    m["fog"] *= np.exp(-step / (0.5 if together else 90.0))
    wiped = np.clip((x - (-1.2 + 3.0 * m["swipe"])) * 10, 0, 1) if m["swipe"] < 1 else 1.0
    if m["fog"] > 0.02:
        thick = np.clip((m["corner"] + 1.05 * m["fog"] - 1.0) * 3, 0, 1) * (0.35 + 0.65 * m["grain"])
        breath = 0.80 + 0.20 * np.sin(f.t * 0.9 + 3 * y)
        paint(rgb, thick * breath * m["near"] * alive * k["fog"] * 0.10 * wiped, c["fog"])

    # --- the pane: a line you can hardly see, shivering on the snare ---
    if not together:
        paint(rgb, m["rim"] * alive * (0.035 + 0.04 * v.level + 0.10 * ear.crack * drive), c["ice"])

    # --- the pane swings like a door: one side of the cube at a time, the rest is black ---
    m["swung"] += step
    only = 1.0
    if scene in (2, 3) and m["swipe"] > 1:
        if ear.beat and m["swung"] > (1.5 if scene == 2 else 0.6):
            m["door"], m["swung"] = (m["door"] + (1 if scene == 2 else 3)) % 4, 0.0
        side, hinge = m["sides"][m["door"]]
        only = side * (hinge < 0.15 + m["swung"] / 0.28)  # it opens from the hinge
        rim = only * np.clip((0.40 + m["swung"] - np.abs(hinge - m["swung"] / 0.28)) * 5, 0.25, 1)
        paint(rgb, rim * alive * (0.42 + 0.40 * np.exp(-m["swung"] / 0.4)), c["ice"])

    # --- two square ripples from wherever the hands met, one of each colour, black between them ---
    m["slap"] *= np.exp(-step / 0.35)
    if together and m["swipe"] > 0.95 and ear.kick:
        m["spot"] = (0, ear.beats % 2, 0, ear.beats % 4)[scene]
        m["slap"] = 1.0
        m["ripples"] = m["ripples"][-2:] + [[0.0, m["spot"], ear.beats % 2]]
    if m["ripples"]:
        square = np.zeros((2, f.cube.n), np.float32)
        for ring in m["ripples"]:
            ring[0] += step
            gap = ring[0] * 1.16 + 0.17 - m["rings"][ring[1]]
            fade = np.clip((2.6 - ring[0]) / 1.3, 0, 1)
            np.maximum(square[ring[2]], (np.abs(gap) < 0.165) * fade, out=square[ring[2]])
            np.maximum(square[1 - ring[2]], (np.abs(gap - 0.58) < 0.13) * fade, out=square[1 - ring[2]])
        square[1] *= square[0] < 0.05
        on = np.flatnonzero(square.max(axis=0) * only > 0.004)
        power = (face * only if scene in (2, 3) else face)[on] * alive * min(1.0, k["ripples"]) * (0.80 + 0.20 * ear.rumble)
        rgb[on] *= (1 - 0.9 * square[:, on].max(axis=0))[:, None]
        rgb[on] += (square[0, on] * power)[:, None] * c["peach"] + (square[1, on] * power)[:, None] * c["petrol"] * 1.25
        m["ripples"] = [one for one in m["ripples"] if one[0] < 2.6]
    rgb *= s.light

    if m["swipe"] < 1.15:  # one thick white bar, wiped right across
        at = -1.15 + 2.5 * m["swipe"] / 1.05
        bar = np.clip((0.44 - np.abs(x - at)) * 14, 0, 1) * np.where(front, 1.0, 0.35)
        rgb *= (1 - bar)[:, None]
        rgb += np.array([1.0, 1.0, 1.0], np.float32) * bar[:, None]

    # --- the two hands ---
    m["press"] *= np.exp(-step / (1.8 if v.on else 0.7))
    if v.note:
        one = m["turn"] = 1 - m["turn"]
        m["press"][one] = 1.0
        if not together:
            # Reach for where the other one is, and miss. The other slips away.
            miss = 0.07 + 0.05 * f.cube.rng.random()
            m["goal"][one] = np.clip(m["goal"][1 - one] + miss * (1 if one else -1), 0.30, 0.68)
            m["goal"][1 - one] = 0.32 + 0.34 * f.cube.rng.random()
    if together:
        beat = (ear.beats + f.audio.beat) % 4
        if scene == 1:  # round the pane from the floor to the top in a bar, and back
            lap = (ear.beats // 4) % 2
            m["goal"][:] = beat / 4 if lap == 0 else 1 - beat / 4
        elif scene == 3:  # one up while the other's down, passing each other every beat
            swing = 0.5 + 0.32 * np.cos(np.pi * (ear.beats + f.audio.beat))
            m["goal"][:] = swing, 1 - swing
        else:  # slap, spring apart, slap
            away = 0.10 + 0.24 * np.sin(np.pi * f.audio.beat) ** 0.8
            m["goal"][:] = away if m["spot"] == 0 else 1 - away
    m["hands"] += (m["goal"] - m["hands"]) * (1 - np.exp(-step / (0.07 if together else 0.30)))
    for one, tone in enumerate((c["peach"], c["petrol"])):
        side = m["right"] if one else ~m["right"]
        gap = m["trip"] - m["hands"][one]
        shape = hand(gap) * side
        power = 0.62 + 0.30 * m["press"][one] + 0.15 * ear.thump * drive + 0.35 * m["slap"] * together
        shape *= alive * s.hero_light * (m["swipe"] > 0.9)
        rgb *= (1 - 0.92 * shape)[:, None]
        paint(rgb, shape * power * 1.2, tone)
        # and the arm behind the glass
        arm = (np.abs(gap + 0.02) < 0.30) & side & (np.abs(gap) >= 0.20)
        paint(rgb, arm * alive * s.hero_light * (m["swipe"] > 0.9) * (0.16 + 0.24 * m["press"][one] + 0.14 * ear.thump * drive + 0.60 * m["slap"] * together), tone)
