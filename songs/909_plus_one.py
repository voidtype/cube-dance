"""A binary counter with twelve edges for its twelve bits. A one is a bar of ice white, a nought is two dark
indigo stubs. The four edges facing the crowd are the lowest bits, so they turn all the time, then come the
sides, and the far ones hardly ever turn.

- Every beat adds one. A bit that turns over drains off its edge into the next, so you see the carry run.
- Hero: the "+". The tips of a big plus sign, one in the middle of each front edge, lit amber by the hook.
- The bass stretches the ones, the snare snaps them to the full edge, and at full power data runs through them.
- Drop: every bit is a one, and the last plus-one topples them all, edge after edge, back to nought. At full
  power it overflows again every four bars.
- Every second drop it counts down instead: the carry runs the other way, and what drains away is hot pink.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "+1 (Delta Heavy remix)", "artist": "Martin Solveig", "bpm": 174.0, "seconds": 257}
SWATCHES = {"one": "#dff4ff", "nought": "#2608b4", "plus": "#ff9a00", "carry": "#00a2ff", "minus": "#ff1f78"}

# Front face round, then the four edges going back, then the back face. Corners: x is 4, y is 2, z is 1.
BITS = [(1, 3), (3, 7), (7, 5), (5, 1), (3, 2), (7, 6), (5, 4), (1, 0), (0, 2), (2, 6), (6, 4), (4, 0)]


def setup(cube):
    routes = [cube.route(a, b) for a, b in BITS]
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": Place(cube),
            "idx": np.concatenate([i for i, _ in routes]),
            "along": np.concatenate([a for _, a in routes]).astype(np.float32),
            "bit": np.concatenate([np.full(len(i), n) for n, (i, _) in enumerate(routes)]),
            "count": 0b010110100101, "on": np.zeros(12, bool), "age": np.full(12, 9.0),
            "due": np.full(12, 99.0), "to": np.zeros(12, bool), "clock": 0.0, "plus": 0.0, "snap": 0.0,
            "topple": 99.0, "beats": 0}


def _write(st, count, gap, first=0.0):
    """Turn the bits that differ, one after another."""
    want = (count >> np.arange(12)) & 1 > 0
    now = np.where(st["due"] < 90, st["to"], st["on"])
    turn = np.flatnonzero(want != now)
    st["due"][turn], st["to"][turn] = first + gap * np.arange(len(turn)), want[turn]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["due"][:], st["topple"] = 99.0, 99.0
    alive = min(1.0, 3 * f.energy)
    power = s.drive * (1.0 if s.drops else 0.45)  # small sums until the first drop
    st["clock"] += step * (0.5 + 1.0 * power)
    st["age"] += step
    st["topple"] += step
    st["snap"] = 1.0 if ear.snap and s.drive > 0.3 else st["snap"] * np.exp(-step / 0.35)
    st["plus"] = 1.0 if h.note else st["plus"] * np.exp(-step / 0.55)
    down = s.drops > 0 and s.drops % 2 == 0

    # --- counting ---
    if ear.beat and alive > 0.1:
        st["beats"] += 1
        st["count"] = (st["count"] + (-1 if down else 1)) % 4096
        if st["topple"] > 3.5:
            _write(st, st["count"], 0.09)
    over = power > 0.7 and ear.beat and st["topple"] > 60 and st["beats"] % 16 == 0
    if s.drop or ear.drop and st["topple"] > 8 or over:
        # All ones, then the carry topples them one by one round the frame
        st["on"][:], st["age"][:4], st["age"][4:], st["topple"] = True, 0.0, 0.7, 0.0
        st["to"][:], st["due"][:] = False, 0.25 + 0.27 * np.arange(12)[::-1 if down else 1]
        st["count"] = 0b101101010110
    st["due"][st["due"] < 90] -= step
    ready = st["due"] <= 0
    st["on"][ready], st["age"][ready], st["due"][ready] = st["to"][ready], 0.0, 99.0

    # --- the bits ---
    bit, along = st["bit"], st["along"]
    if down:
        along = 1 - along
    on, age = st["on"][bit], st["age"][bit].astype(np.float32)
    new = np.exp(-age / 0.45)
    half = 0.11 + 0.08 * power + 0.10 * ear.rumble * power
    half = np.minimum(0.52, half + (0.5 - half) * np.maximum(new, 0.9 * st["snap"] * power * (bit < 4)))
    bar = np.clip((half - np.abs(along - 0.5)) * 40, 0, 1)
    if power > 0.4:  # data running through it
        bar *= 1 - 0.85 * power * ((along * 5 - st["clock"] * 1.5) % 1.0 < 0.40) * (1 - new)
    white = np.where(on, bar * (0.55 + 0.20 * power + 0.35 * new), 0)
    # A bit that turned to nought drains off its edge, towards the next one
    front = age * 1.8
    left = np.where(on, 0, np.clip((along - front) * 30, 0, 1) * (front < 1.05))
    head = np.where(on, 0, np.clip(1 - np.abs(along - front) / 0.07, 0, 1))
    stub = np.where(on, 0, (np.abs(along - 0.5) > 0.37) * np.clip(age - 0.5, 0, 1) * (bit < 8)) * (0.35 + 0.25 * ear.rumble)

    idx = st["idx"]
    out = np.zeros((len(idx), 3), np.float32)
    out += c["one"] * (white + 1.0 * head)[:, None]
    out += c["minus" if down else "carry"] * (left * (0.45 + 0.35 * power))[:, None]
    out += c["nought"] * stub[:, None]
    # Three edges share every corner piece: the brightest wins
    for k in range(3):
        np.maximum.at(rgb[:, k], idx, out[:, k])
    rgb *= alive * s.light * (1 - 0.6 * ear.lift**2 * (1 - s.storm))

    # --- the plus sign ---
    g = st["at"]
    if st["plus"] > 0.02:
        size = 0.07 + 0.13 * st["plus"]
        middle = np.minimum(np.abs(g.x), np.abs(g.y))
        face = g.z > 0.75 if power < 0.6 else np.abs(g.z) > 0.75
        gap = np.where(face, middle, 9.0)
        rgb *= (1 - 0.9 * st["plus"] * (gap < size + 0.10))[:, None]
        tip = np.clip((size - gap) * 30, 0, 1)
        rgb += c["plus"] * (tip * min(1.0, 1.4 * st["plus"]) * alive * s.hero_light * 1.1)[:, None]
