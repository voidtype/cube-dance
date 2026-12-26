"""A metronome as tall as the cube. One ivory arm swings side to side and lies down on a post with every
tick, a brass weight rides on it, and a toothed escapement wheel under it moves on one tooth a tick.
The bass throws the weight up and down the arm. As things tighten the weight slides to the bottom and the arm
hurries. At the drop the weight falls off the end, bursts along the floor, and two arms whip against each
other at double speed. After the second drop one runs half a tick behind the other. Every eight bars the whole clockwork is laid over on another side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Set Pace", "artist": "René LaVice/Chords", "bpm": 172, "seconds": 253}
SWATCHES = {"ivory": "#fff0cf", "brass": "#ff9a1a", "wood": "#7a1608", "hot": "#ff4a08"}
KNOBS = {"arm": Knob(1.0, 0.3, 1.4), "weight": Knob(1.0, 0.2, 1.4)}
PADS = {"drop weight": Pad("fire", "brass"), "double time": Pad("hold", "ivory")}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    d = 0.5 ** 0.5
    # Four ways to stand the clockwork up: (across the swing, along the arm, which face)
    views = [(x, y, z), (z, y, -x), (y, x, z), ((x - z) / 2, y, (x + z) * d)]
    # The escapement: teeth round the floor square, counted by distance along each side
    round_ = np.where(np.abs(z) > np.abs(x), x * np.sign(z), -z * np.sign(x))
    side = np.where(np.abs(z) > np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    return {"hero": Hero("bass", 60, 320), "score": Score(), "at": at, "views": views,
            "teeth": ((side + (round_ + 1) / 2) * 6).astype(np.float32), "floor": (y < -0.93), "ground": np.flatnonzero(y < -0.93), "feet": 2 * at.gaps[:, [0, 1, 4, 5]].min(axis=1),
            "clock": 0.0, "swing": 0.0, "pace": 2.0, "tick": 0.0, "side": 0, "w": 0.7, "goal": 0.7,
            "wheel": 0.0, "wheel_to": 0, "fall": 99.0, "ghost": [np.zeros(cube.n, np.float32) for _ in range(2)],
            "glow": 0.0, "crack": 0.0, "view": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, a, span = s.ear, f.audio, s.span
    beats = dt / span
    if f.discontinuity:
        st["fall"], st["w"], st["goal"], st["swing"] = 99.0, 0.7, 0.7, float(round(st["swing"]))
        for one in st["ghost"]:
            one[:] = 0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.6
    calm = s.drive < 0.5

    # How many beats one swing takes. It doubles up as the drop comes.
    if storm:
        pace = 1.0
    elif calm:
        pace = 4.0 if s.togo > 32 else 2.0 if s.togo > 16 else 1.0 if s.togo > 8 else 0.5
        if s.togo > 90 and s.calm < 8:
            pace = 2.0
    else:
        pace = 2.0
    if f.pad["double time"].held:
        pace *= 0.5
    # A clock that stays on the beat it hears, and an arm that reaches the end on it
    st["clock"] += beats
    if a.bpm:
        st["clock"] += ((a.beat - st["clock"] + 0.5) % 1 - 0.5) * min(1.0, 6 * dt)
    if pace != st["pace"]:
        st["pace"] = pace
    was = st["swing"]
    st["swing"] += beats / pace
    want = st["clock"] / pace
    st["swing"] += ((want - st["swing"] + 0.5) % 1 - 0.5) * min(1.0, 5 * dt)
    st["swing"] = max(was, st["swing"])
    turn = st["swing"]
    if int(turn) != int(was):
        st["tick"], st["wheel_to"] = 1.0, st["wheel_to"] + 1
    st["tick"] *= np.exp(-dt / (0.35 * span))
    st["wheel"] += (st["wheel_to"] - st["wheel"]) * (1 - np.exp(-dt / 0.035))
    swing = np.cos(np.pi * turn)
    swing = float(np.sign(swing) * abs(swing) ** 0.55)  # it waits at each end
    # The second arm mirrors the first. After the second drop it runs half a tick late instead.
    other = -swing
    if s.drops > 1 and storm:
        other = np.cos(np.pi * (turn + 0.5))
        other = float(np.sign(other) * abs(other) ** 0.55)

    # The weight: thrown by the bass, or let down slowly as the drop comes
    st["glow"] *= np.exp(-dt / (0.5 * span))
    if h.note:
        st["glow"] = 1.0
        if not calm:
            step = 0.45 + 0.5 * h.pitch
            st["goal"] = float((st["goal"] + 0.95 + step) % 1.9 - 0.95)
    if calm:
        st["goal"] = 0.85 if s.togo > 32 else float(-0.9 + 1.75 * np.clip(s.togo / 32, 0, 1))
    st["w"] += (st["goal"] - st["w"]) * (1 - np.exp(-dt / (0.05 if not calm else 0.5)))
    if s.drop or f.pad["drop weight"].pressed:
        st["fall"] = 0.0
    st["fall"] += beats
    fall = st["fall"]

    act = min(3, s.opened // 32)
    if storm:
        view = (s.scene + (s.drops > 1)) % 4
    elif s.drops:
        view = 1 if calm else 0
    else:
        view = act // 2
    if view != st["view"]:
        st["view"] = view
        for one in st["ghost"]:
            one[:] = 0
    across, up, face = st["views"][view]

    # The escapement wheel, one tooth on for every tick
    low = st["ground"]
    along = st["teeth"][low] - float(0.5 * st["wheel"])
    rgb[low] += c["wood"] * ((along % 1.0 < 0.42) * float((0.28 + 0.55 * st["tick"] + 0.35 * storm) * alive))[:, None]
    # One long tooth of brass goes all the way round
    rgb[low] += c["brass"] * ((along % 24.0 < 0.9) * float(0.7 * alive))[:, None]

    # The arms. One on its own, a second from the drop on, always leaning the other way.
    arms = 2 if storm or (act >= 3 and not calm) else 1
    for i in range(arms):
        lean = swing if i == 0 else other
        old = st["ghost"][i]
        old *= np.exp(-dt / ((0.30 if storm else 0.16) * span * max(1.0, pace)))
        line = across - lean * (0.94 + 0.04 * up)
        half = 0.105
        body = np.clip((half - np.abs(line)) / 0.03 + 0.5, 0, 1)
        if view == 3:
            mine = 1.0 if i == 0 else (up > -0.9)
        else:
            mine = (face > 0.55) if i == 0 else (face < -0.55)
        body = body * mine
        np.maximum(old, body, out=old)
        rest = 0.62 + 0.55 * st["tick"]
        # what it has just swept past stays behind as wood, then goes out
        rgb += c["wood"] * (np.clip(old - body, 0, 1) * 0.9 * alive)[:, None]
        rgb += c["ivory"] * (body * rest * f.knob["arm"] * alive * 1.0)[:, None]

    # The snare is the click of the case: the crossed corners at the top of the swing
    if ear.snap and not calm:
        st["crack"] = 1.0
    st["crack"] *= np.exp(-dt / (0.22 * span))
    if st["crack"] > 0.03 and (storm or act >= 1):
        click = g.corner * (up > 0.7) * (across * swing > 0.3)
        rgb += c["ivory"] * (click * st["crack"] * 0.6)[:, None]

    rgb *= 1 - 0.45 * st["glow"] * (not calm)
    rgb *= s.light

    # The weight falls off the end, hits the floor and bursts outwards along it
    if fall < 5:
        if fall < 0.75:
            y = 0.95 - 1.95 * (fall / 0.75) ** 2
            drop = np.clip((0.26 - np.abs(g.y - y)) / 0.04, 0, 1) * g.post
            trail = g.post * np.clip(1 - (g.y - y) / 0.9, 0, 1) * (g.y > y)
            rgb *= 0.25
            rgb += c["brass"] * (1.3 * drop)[:, None] + c["hot"] * (0.55 * trail)[:, None]
        else:
            t = fall - 0.75
            far = st["feet"]
            ring = np.clip((0.22 - np.abs(far - 1.3 * t)) / 0.06, 0, 1) * np.exp(-t / 1.3)
            rgb += (c["brass"] * 1.2) * (ring * np.where(st["floor"], 1.0, 0.8))[:, None]

    # The brass weight itself, the brightest thing there is
    if fall > 1.2:
        for i in range(arms):
            lean = swing if i == 0 else other
            high = st["w"] if i == 0 else -st["w"]
            size = 0.17 + 0.10 * h.level * (not calm)
            on = np.clip((size - np.abs(up - high)) / 0.03 + 0.5, 0, 1) * (across * lean > 0.55)
            if view != 3:
                on = on * ((face > 0.55) if i == 0 else (face < -0.55))
            heat = c["brass"] + (c["hot"] - c["brass"]) * (0.7 * st["glow"])
            bright = (0.6 + 0.7 * st["glow"]) * min(1.0, 1.6 * abs(lean)) * f.knob["weight"] * alive
            on = (on * bright * s.hero_light).astype(np.float32)[:, None]
            rgb *= 1 - np.minimum(1, on)
            rgb += heat * on * 1.2
    f.light("double time", c["ivory"], 0.2 + 0.8 * st["tick"])
