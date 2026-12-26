"""Shaky: a wonky table, one leg too short. The posts are its walnut legs, the top square is the table top and the front
right leg, painted mustard, never quite reaches the floor. Every kick slams the table over onto the other front foot and it
quivers there like a real one; a row of mustard marbles rolls to whichever side is low, and each note of the riff makes
some of them hop and turn cream. In the breakdown it sways like a boat with nobody touching it. At the drop the legs
telescope: the whole table top heaves from floor to ceiling, leaning over so far that the marbles pour off its low corner,
down the leg and out across the floor. The second drop bucks on the half beat and stacks a second table under the first.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shaky", "artist": "Sacha Robotti/ZDS", "bpm": 124.0, "seconds": 327}
SWATCHES = {"mustard": "#ffae00", "walnut": "#8a3a0c", "cream": "#ffe6b4", "umber": "#401404"}
FEET = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)  # x, z of each leg; the first is the bad one
MARBLES = 12


def rim(u):
    """Where on the table's edge: 0-8 goes once round, starting at the front right corner."""
    u = u % 8
    x = np.interp(u, [0, 2, 4, 6, 8], [1, -1, -1, 1, 1])
    z = np.interp(u, [0, 2, 4, 6, 8], [1, 1, -1, -1, 1])
    return x, z


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    leg = np.argmax(np.stack([g.x * a + g.z * b for a, b in FEET]), axis=0)
    upright = g.post | g.corner
    return {"hero": Hero("stab", 320, 1600), "score": Score(), "at": g, "leg": leg, "upright": upright,
            "tilt": np.zeros(2), "speed": np.zeros(2), "side": 0, "lift": 0.92, "heave": 0.0, "slam": 9.0, "foot": 0,
            "u": np.linspace(0.2, 7.6, MARBLES), "v": np.zeros(MARBLES), "mode": np.zeros(MARBLES, int),
            "age": np.zeros(MARBLES), "hot": np.zeros(MARBLES), "half": 0.0, "side_done": True, "clap": 0.0, "sway": 0.0,
            "wood": (0.72 + 0.28 * np.sin(23 * g.y + 5 * g.lane)).astype(np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, min(f.dt, 0.05)
    beats = dt / s.span
    if f.discontinuity:
        st["mode"][:] = 0
        st["v"][:] = 0
        st["speed"][:] = 0
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(s.drive * 1.3 - 0.1, 0, 1))
    wild = s.storm if s.drops else 0.0
    wild = max(wild, 0.55 * busy * (s.drops > 0))
    second = s.drops >= 2
    build = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 9 else 1.0

    # --- the rocking: each kick throws the weight onto the other front foot ---
    st["half"] += beats
    rock = ear.beat
    if second and wild > 0.6 and s.scene % 2 == 1 and st["half"] > 0.5 and st["side_done"] is False:
        rock, st["side_done"] = True, True
    if ear.beat:
        st["half"], st["side_done"] = 0.0, False
    if rock and s.drive > 0.35:
        st["side"] ^= 1
        st["slam"], st["foot"] = 0.0, st["side"]
    st["slam"] += beats
    st["sway"] += beats
    reach = 0.17 + 0.43 * wild
    lean = np.array([-1.0, 1.0])[st["side"]]
    calm = np.array([np.sin(st["sway"] * 0.39), 0.5 * np.sin(st["sway"] * 0.27 + 1)]) * 0.22
    goal = np.array([lean * reach, -0.35 * reach * (1 if s.scene % 2 else -1)]) * busy + calm * (1 - busy)
    w = 9.5 / s.span * (0.3 + 0.7 * busy) * 0.75
    for _ in range(2):
        st["speed"] += ((goal - st["tilt"]) * w * w - st["speed"] * 0.42 * w) * dt / 2
        st["tilt"] += st["speed"] * dt / 2
    st["tilt"] = np.clip(st["tilt"], -0.9, 0.9)
    tx, tz = (float(v) for v in st["tilt"])
    st["lift"] += ((0.90 - 0.62 * wild) - st["lift"]) * (1 - np.exp(-beats / 0.5))
    st["heave"] += (ear.rumble - st["heave"]) * (1 - np.exp(-beats / 0.25))
    level = st["lift"] + 0.16 * wild * (st["heave"] - 0.5)
    top = level + tx * g.x + tz * g.z  # height of the table top above every light

    paint = np.zeros((4, g.n), np.float32)
    mustard, walnut, cream, umber = paint

    # --- the legs ---
    leg, up = st["leg"], st["upright"]
    low = np.array([a * tx + b * tz for a, b in FEET])  # positive: this corner is up
    foot = -1.0 + np.clip(low, 0, 1) * 0.75
    foot[0] += 0.26 * (1 - 0.8 * np.exp(-st["slam"] / 0.35) * (st["foot"] == 0))
    behind = 0.5 * (s.scene % 2) * wild  # the back legs only join in now and then
    stands = np.array([1.0, 0.95, behind, behind], np.float32)
    if not s.drops and s.opened < 64:
        stands = stands * np.array([1, s.opened >= 16, s.opened >= 32, s.opened >= 32])
    under = np.clip((top - 0.06 - g.y) * 22, 0, 1) * np.clip((g.y - foot[leg]) * 22, 0, 1)
    wood = up * under * stands[leg]
    bad = leg == 0
    glow = (0.36 + 0.24 * busy + 0.30 * wild) * alive * (0.35 + 0.65 * build)
    walnut += wood * ~bad * st["wood"] * glow * 1.5
    # the bad leg is a telescope: sleeves that stretch and squash with its length
    span = np.maximum(top - foot[0], 0.2)
    sleeve = (g.y - foot[0]) / span * 4
    joint = np.abs(sleeve - np.round(sleeve)) * span / 4 < 0.045
    mustard += wood * bad * (0.45 + 0.55 * (sleeve.astype(int) % 2 == 0)) * glow
    cream += wood * bad * joint * alive * (0.4 + 0.6 * ear.thump * busy)
    if wild > 0.3:  # when it goes wild the other front leg has joints too
        other = (leg == 1) | (second & (leg > 1) & (behind > 0))
        s2 = np.abs((g.y - top) / 0.34 % 1.0 - 0.5) < 0.09
        mustard += up * other * under * s2 * wild * 0.9 * alive

    # --- the table top: a hard plank ---
    thick = 0.10 + 0.07 * wild
    gap = np.abs(g.y - top)
    plank = np.clip((thick - gap) * 20, 0, 1)
    front = 0.35 + 0.65 * (g.z > 0)
    mustard += plank * front * alive * (0.30 + 0.35 * busy + 0.35 * wild) * build
    if second and wild > 0.2:  # a smaller table underneath, leaning the other way
        below = level - 0.75 - tx * g.x - tz * g.z
        cream += np.clip((0.12 - np.abs(g.y - below)) * 20, 0, 1) * front * wild * 0.6 * alive

    # --- the floor: a foot lands and the knock runs out along the boards ---
    board = (g.y < -0.70) * alive
    umber += board * np.clip(-2.2 * (tx * g.x + tz * g.z) + 0.1, 0, 1) * (1.1 * (0.4 + 0.6 * build))  # its shadow, under the low side
    a, b = FEET[st["foot"]]
    away = np.abs(g.x - a) + np.abs(g.z - b)
    knock = np.clip(1 - np.abs(away - st["slam"] * 3.0) / 0.42, 0, 1) * np.exp(-st["slam"] / 0.6)
    cream += board * knock * busy * 1.1
    # --- the clap: a fist on the table, front and centre ---
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.28)
    fist = (np.abs(g.x) < 0.15 + 0.45 * st["clap"]) & (g.z > 0.6) & (g.y > 0.6)
    cream += fist * st["clap"] * busy * 0.75
    paint *= np.float32(s.light)

    # --- the marbles ---
    u, v, mode, age, hot = st["u"], st["v"], st["mode"], st["age"], st["hot"]
    if h.note:
        pick = np.arange(MARBLES) % 3 == int(h.pitch * 2.99)
        hot[pick] = 1.0
        v[pick] += f.cube.rng.choice([-1.0, 1.0], pick.sum()) * 1.1
    hot *= np.exp(-beats / 0.5)
    x, z = rim(u)
    x2, z2 = rim(u + 0.05)
    slope = ((x2 - x) * tx + (z2 - z) * tz) / 0.05
    v -= slope * beats * (9.0 + 6 * wild)
    v += np.sin(np.arange(MARBLES) * 2.4 + st["sway"] * 5) * beats * 0.7
    v *= np.exp(-beats / 1.6)
    np.clip(v, -3.2, 3.2, out=v)
    rolling = mode != 1
    u[rolling] = (u[rolling] + v[rolling] * beats) % 8
    age += beats
    corner = np.round(u / 2).astype(int) % 4
    near = np.abs(u / 2 - np.round(u / 2)) < 0.12
    steep = low[corner] < -0.18
    drop_off = (mode == 0) & near & steep & (wild > 0.35) & (age > 0.7)
    mode[drop_off], age[drop_off] = 1, 0.0
    u[drop_off] = np.round(u[drop_off] / 2) * 2 % 8
    landed = (mode == 1) & (age > 0.9)
    mode[landed], age[landed] = 2, 0.0
    v[landed] = np.where(np.arange(MARBLES)[landed] % 2, 2.6, -2.6)
    back = (mode == 2) & (age > 1.6)
    mode[back], age[back] = 0, 0.0
    x, z = rim(u)
    deck = level + tx * x + tz * z + 0.10 + 0.22 * hot
    y = np.where(mode == 0, deck if wild > 0.35 else np.clip(deck, 0.72, 1.0),
                 np.where(mode == 1, deck + (-0.95 - deck) * np.clip(age / 0.9, 0, 1) ** 2, -0.88))
    size = 0.15 + 0.05 * wild + 0.08 * hot
    count = MARBLES if s.drops or s.opened > 48 else 3 + s.opened // 5
    ball, white = np.zeros((2, g.n), np.float32)
    for i in range(count):
        d = np.maximum(np.abs(g.x - float(x[i])), np.abs(g.z - float(z[i])))
        d = np.maximum(d, np.abs(g.y - float(y[i])) * (0.8 if mode[i] != 1 else 0.6))
        lit = np.clip((float(size[i]) - d) * 16, 0, 1)
        np.maximum(ball, lit, out=ball)
        np.maximum(white, lit * float(hot[i]), out=white)
    shine = alive * s.hero_light
    paint *= 1 - 0.85 * ball
    mustard += ball * (1 - white) * (1.1 * shine)
    cream += white * (1.3 * shine)
    rgb += paint.T @ np.stack([c["mustard"], c["walnut"], c["cream"], c["umber"]])
