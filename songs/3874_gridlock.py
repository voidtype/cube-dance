"""Gridlock with every horn leaning in. One long rust-red block grinds round the floor square with the
bass riff, never faster, never late. On the lanes facing the crowd, blocks of tobacco, brass and sour cream
nose in behind their headlamps, lurching a hand's width on each kick, until there's no road left. The brass
section flares a few lanes' headlamps at a time, never the same ones. In the chorus everything locks and
climbs: the blocks pile up all four posts over each other, each shaking out of time. When the beat cuts
dead only the red one is left, still going round.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The National Anthem", "artist": "Radiohead", "bpm": 182.96, "seconds": 351}
SWATCHES = {"red": "#ff2a08", "tobacco": "#9a4208", "brass": "#ff9c0c", "cream": "#e6e58c", "lamp": "#fff6d0"}
KNOBS = {"traffic": Knob(1.0, 0.3, 1.4), "horns": Knob(1.0, 0.3, 1.3)}
PADS = {"honk": Pad("fire", "lamp")}
CARS = 3  # to an edge


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = (p[np.arange(cube.n), axis] + 1) / 2
    front = (at.z > 0.7) & (axis != 2)
    post = axis == 1
    # Rails to the right on top, to the left below, so the lanes turn into each other. Every post goes up
    way = np.where(post, 1, np.where((at.y > 0) ^ (axis == 2), 1, -1))
    u = np.where(way > 0, u, 1 - u)
    # The floor square, 0 to 4, starting along the front
    x, z = at.x, at.z
    floor = np.select([z > 0.7, x > 0.7, z < -0.7, x < -0.7],
                      [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2, 3 + (z + 1) / 2], 0.0)
    floor = np.where(at.y < -0.7, floor, 99.0)
    rng = cube.rng
    return {"hero": Hero("stab", 380, 1600), "bass": Hero("bass", 45, 230), "score": Score(), "at": at,
            "lane": at.edge, "u": (u * CARS).astype(np.float32), "front": front, "post": post,
            "floor": floor.astype(np.float32),
            "is_front": np.array([front[at.edge == e].mean() > 0.5 for e in range(12)]),
            "is_post": np.array([post[at.edge == e].mean() > 0.5 for e in range(12)]),
            "turn": rng.random((12, 32)), "paint": rng.integers(0, 3, (12, 32)), "nudge": rng.random(12),
            "go": rng.random(12) * 3, "flare": np.zeros(12), "shake": np.zeros(12), "red": 0.0,
            "fill": 0.0, "rng": np.random.default_rng(9)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["flare"][:] = 0
    jam = s.storm if s.drops else 0.0
    driving = s.drive > 0.45

    # The horns: three or four lanes lose their temper, others each time
    st["flare"] *= np.exp(-beats / 1.1)
    if h.note and driving or f.pad["honk"].pressed:
        st["flare"][st["rng"].choice(12, 6 if jam > 0.5 else 4, replace=False)] = 1.0

    # How full the road is: more cars the longer the beat has gone on. They all vanish when it stops
    goal = min(1.0, 0.5 + s.opened / 1500 + 0.3 * jam) if driving else 0.0
    st["fill"] += (goal - st["fill"]) * (1 - np.exp(-beats / (4.0 if goal > st["fill"] else 0.8)))
    here = np.where(st["is_front"], st["fill"], np.where(st["is_post"], 0.05 + 0.6 * jam, 0.12 + 0.02 * jam) * (st["fill"] > 0.2))

    # They lurch with the kick, each lane its own amount. In the jam only the posts still move: up
    pace = (0.05 + 0.9 * ear.thump) * (0.35 + 0.5 * st["nudge"])
    pace = pace * np.where(st["is_post"], 1 + 1.6 * jam, 1 - 0.8 * jam)
    st["go"] += beats * pace * (0.3 + 0.7 * driving)
    st["shake"] += beats * (2.2 + 2.6 * st["nudge"])
    rattle = 0.09 * jam * np.sin(st["shake"])

    lane = st["lane"]
    q = st["u"] - (st["go"] + rattle).astype(np.float32)[lane]
    car = np.floor(q)
    part = q - car
    car = car.astype(int) % 32
    there = st["turn"][lane, car] < here[lane] * f.knob["traffic"]
    flare = st["flare"].astype(np.float32)[lane]
    body = there & (part < 0.74)
    nose = body & (part > 0.63 - 0.32 * flare)
    tail = body & (part < 0.10 + 0.16 * ear.crack)
    paint = np.stack((c["tobacco"], c["brass"], c["cream"]))[st["paint"][lane, car]]
    rgb += paint * (body * (0.32 + 0.14 * ear.thump + 0.30 * jam))[:, None]
    rgb[tail] = c["red"] * (0.25 + 0.75 * ear.crack)
    bright = (0.28 + 0.9 * flare) * f.knob["horns"]
    rgb += (nose * bright)[:, None] * c["lamp"]
    rgb *= s.light

    # The red one, over everything, always at the same pace
    st["red"] = (st["red"] + beats / 4) % 4
    gap = (st["red"] - st["floor"]) % 4
    on = (st["floor"] < 9) & (gap < 1.35)
    rgb[on] = c["red"] * (0.55 + 0.45 * bass.level)
    rgb[on & (gap < 0.12)] = c["lamp"]
    # and what it shoves shivers up the two front posts as it goes by
    push = np.exp(-((st["red"] - 0.7) % 4) / 0.5) * bass.level
    foot = st["post"] & st["front"] & (st["u"] < CARS * (0.16 + 0.5 * push))
    rgb[foot] = np.maximum(rgb[foot], c["red"] * (0.25 + 0.6 * bass.level))
