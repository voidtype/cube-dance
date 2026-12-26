"""The glass in a prison visiting room, with you on one side of it. The front of the cube is the pane, a thin line of
ice. A peach hand is pressed to the left of it and a petrol-green hand to the right, never quite level, and each word
sung moves one of them nearer and fogs the pane from its corners. On the drop one swipe wipes the fog off, the hands
slap the same spot, and square ripples ring out from it through the frame: the glass was warm all along. Then every
kick is a slap. The hands race round the pane to meet, and the pane itself swings like a door.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "Tell Me Why (Tv Rock Remix)", "artist": "Supermode", "bpm": 128.0, "seconds": 247}
SWATCHES = {"ice": "#c4ecff", "peach": "#ff7a48", "petrol": "#00a088", "warm": "#ffb340", "fog": "#7f98a8"}
KNOBS = {"fog": Knob(1.0, 0, 1.5), "ripples": Knob(1.0, 0.2, 1.5)}
SPOTS = np.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], np.float32)  # floor, top, left, right


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.74
    # The way round the pane from the middle of the floor: 0 there, 1 in the middle of the top, + on the right
    ax = np.abs(x)
    trip = np.where(y < -0.74, np.minimum(ax, 1), np.where(y > 0.74, 4 - np.minimum(ax, 1), 2 + y)) / 4
    trip = np.where(front, trip, 9.0).astype(np.float32)
    depth = (1 - z) / 2
    rings = np.stack([np.maximum(np.abs(x - a), np.abs(y - b)) + 1.3 * depth for a, b in SPOTS]).astype(np.float32)
    corner = np.minimum(1, np.maximum(0, 1.0 - g.arm)).astype(np.float32)  # 1 in a corner
    return {
        "voice": Hero("voice", 350, 1300), "score": Score(), "x": x, "y": y, "z": z, "front": front, "trip": trip,
        "right": x > 0, "rings": rings, "corner": corner, "grain": g.grain, "xyz": cube.xyz.astype(np.float32),
        "rim": (front & ((np.abs(x) > 0.93) | (np.abs(y) > 0.93))).astype(np.float32),
        "face": np.where(front, 1.0, 0.6).astype(np.float32),
        "hands": np.array([0.42, 0.62]), "goal": np.array([0.42, 0.62]), "press": np.zeros(2), "turn": 0,
        "fog": 0.0, "swipe": 9.0, "ripples": [], "warm": 0.0, "yaw": 0.0, "slap": 0.0, "spot": 0, "race": 0.0,
    }


def hand(gap):
    """A palm with four fingers above it, seen as blocks along the frame."""
    palm = np.abs(gap) < 0.062
    fingers = (gap > 0.075) & (gap < 0.195) & ((gap - 0.075) % 0.030 < 0.018)
    return (palm | fingers).astype(np.float32)


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    v = m["voice"]
    s = m["score"].follow(f, v)
    ear, step, drive = s.ear, dt / s.span, s.drive
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["ripples"].clear()
        m.update(fog=0.0, swipe=9.0, warm=0.0, slap=0.0)
    x, y, front, face = m["x"], m["y"], m["front"], m["face"]
    together = drive > 0.5 and (s.drops > 0 or s.storm > 0.5)  # slaps, not just longing
    scene = s.scene % 4 if together else -1

    # --- the drop: one swipe, then the slap ---
    if s.drop:
        m["swipe"], m["spot"] = 0.0, 0
        m["ripples"] = [[0.0, 0, 1.0]]
        m["slap"] = 1.0
    m["swipe"] += step
    m["warm"] += ((1.0 if together else 0.0) - m["warm"]) * (1 - np.exp(-step / (0.7 if together else 6.0)))
    warm = m["warm"]
    glass = c["ice"] + (c["warm"] - c["ice"]) * warm

    # --- fog, from the corners in, a little more with each word ---
    if v.note and not together:
        m["fog"] = min(1.0, m["fog"] + 0.035)
    m["fog"] *= np.exp(-step / (0.5 if together else 90.0))
    wiped = np.clip((x - (-1.2 + 3.0 * m["swipe"])) * 10, 0, 1) if m["swipe"] < 1 else 1.0
    if m["fog"] > 0.02:
        thick = np.clip((m["corner"] + 1.25 * m["fog"] - 1.0) * 3, 0, 1) * (0.35 + 0.65 * m["grain"])
        breath = 0.80 + 0.20 * np.sin(f.t * 0.9 + 3 * y)
        rgb += c["fog"] * (thick * breath * face * alive * k["fog"] * 0.42 * wiped)[:, None]

    # --- the pane: a thin line of light, shivering on the snare ---
    rgb += glass * (m["rim"] * alive * (0.20 + 0.15 * v.level + 0.25 * ear.crack * drive) * (1 - 0.5 * warm))[:, None]
    if scene in (2, 3):  # it swings on its hinge like a door, a quarter turn every two beats
        m["yaw"] += step * np.pi / 4 * (1 if scene == 2 else -1)
        door = skin(turned(m["xyz"], yaw=m["yaw"])[:, 2], 0.20)
        rgb += c["ice"] * (door * face * alive * s.storm * (0.45 + 0.35 * ear.rumble))[:, None]

    # --- square ripples from wherever the hands met ---
    if ear.kick and drive > 0.3 and not s.drop:
        if together:
            m["spot"] = (0, ear.beats % 2, ear.beats % 4 // 2 * 1, ear.beats % 4)[scene]
            m["slap"] = 1.0
        m["ripples"] = m["ripples"][-3:] + [[0.0, m["spot"] if together else 0, 1.0 if together else 0.45]]
    m["slap"] *= np.exp(-step / 0.35)
    for ring in m["ripples"]:
        ring[0] += step
        far = ring[0] * 1.15
        gap = far - m["rings"][ring[1]]
        band = (np.abs(gap) < 0.12) * 1.0 + ((gap > 0.24) & (gap < 0.36)) * 0.55
        fade = np.clip(1.15 - ring[0] / 2.9, 0, 1) * ring[2]
        tint = glass if ring[2] > 0.5 else c["ice"]
        rgb += tint * (band * fade * face * alive * k["ripples"] * (0.80 + 0.20 * ear.rumble)).astype(np.float32)[:, None]
    m["ripples"] = [r for r in m["ripples"] if r[0] < 3.2]
    if m["swipe"] < 1:  # the fist
        fist = np.clip(1.6 - np.abs(x - (-1.2 + 3.0 * m["swipe"])) * 8, 0, 1)
        rgb += c["ice"] * (fist * face * (1 - 0.4 * m["swipe"]))[:, None]
    rgb *= s.light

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
        power = 0.55 + 0.35 * m["press"][one] + 0.35 * m["slap"] * together
        shape *= alive * s.hero_light
        rgb *= (1 - 0.92 * shape)[:, None]
        rgb += tone * (shape * power * 1.1)[:, None]
        # and the arm behind the glass
        arm = (np.abs(gap + 0.02) < 0.30) & side & (np.abs(gap) >= 0.20)
        rgb += tone * (arm * alive * s.hero_light * (0.10 + 0.22 * m["press"][one]))[:, None]
