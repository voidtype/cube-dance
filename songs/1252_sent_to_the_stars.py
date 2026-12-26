"""Here's my number, sent to the stars. The cube is a coarse grid of square pixels, candy pink on navy, like
the picture message a radio dish once sent into space. In the verses it ticks out down the front row by row,
each finished row flying off along the side rails, and then it goes quiet and waits, one foot tapping in the
bottom corner. Nothing. So it sends again.

On the chorus somebody answers. The same grid comes back in butter yellow and every string stab flips it to
its negative. Then two square little people stand on the front posts and hop in turn, holding hands along
the top, and then their whole reply scrolls up the frame. The last chorus has both colours at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Call Me Maybe", "artist": "Carly Rae Jepsen", "bpm": 120.0, "seconds": 193}
SWATCHES = {"pink": "#ff2f92", "navy": "#1a2cff", "butter": "#ffd23c", "chalk": "#fff3e0"}
ROWS = 7  # so that a corner piece is one pixel


def setup(cube):
    at = Place(cube)
    cells, solid = [], np.ones(cube.n, bool)
    for v in (at.x, at.y, at.z):
        w = np.clip((v + 1) / 2 * ROWS, 0, ROWS - 1e-3)
        cells.append(w.astype(int))
        # A dark line between pixels, but only on strips that run across it
        for run in cube.runs:
            if np.ptp(v[run]) > 1:
                solid[run] &= np.abs(w[run] % 1.0 - 0.5) < 0.42
    ix, iy, iz = cells
    bits = cube.rng.random((64, ROWS, ROWS)) < 0.55  # page and row, across, back
    return {"hero": Hero("stab", 330, 1500), "score": Score(), "at": at, "ix": ix, "row": ROWS - 1 - iy, "iz": iz,
            "solid": solid.astype(np.float32), "bits": bits, "check": (ix + iy + iz) % 2,
            "front": (at.z > 0.72).astype(np.float32), "mid": (np.abs(at.z) <= 0.72).astype(np.float32),
            "clock": 0.0, "page": 0, "flip": 0, "wait": 0.0, "hop": 0, "age": 9.0, "clap": 0.0, "fly": [], "ping": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, front, mid, row = st["hero"], st["front"], st["mid"], st["row"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, ping=0.0, clap=0.0, fly=[])
    alive, drive = min(1.0, 3 * f.energy), s.drive
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    calm = 1 - storm
    hush = float(np.clip(s.togo / 6, 0.25, 1))
    st["wait"] += beats
    st["age"] += beats
    st["ping"] *= np.exp(-beats / 0.5)
    st["clap"] = 1.0 if ear.snap and st["clap"] < 0.3 else st["clap"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["hop"] ^= 1
        st["age"] = 0.0
        st["fly"] = st["fly"][-2:] + [0.0]
    st["fly"] = [v + beats for v in st["fly"] if v < 1.2]
    hit = float(np.exp(-st["age"] / 0.4))

    # --- sending: seven rows tick out, three times, then four beats of waiting ---
    was = int(st["clock"] * 2)
    st["clock"] += beats
    if st["clock"] >= 16 or s.drop:
        st["clock"], st["page"] = 0.0, (st["page"] + 1) % 32
    tick = int(st["clock"] * 2) if st["clock"] < 12 else 24  # one row each half beat
    if calm > 0.01:
        at_row = tick % 8 if tick < 24 else 99
        mine = st["bits"][(st["page"] * 5 + tick // 8 * 9 + row) % 64, st["ix"], st["iz"]]
        sent = (row < at_row) if tick < 24 else np.ones(len(row), bool)
        fade = 1.0 if tick < 24 else float(np.exp(-(st["clock"] - 12) / 0.7))
        body = 0.30 + 0.22 * drive + 0.25 * h.level
        rgb += c["pink"] * (sent * mine * front * body * fade * calm * hush)[:, None]
        rgb += c["navy"] * (sent * ~mine * front * (0.10 + 0.26 * drive) * fade * calm * hush)[:, None]
        rgb += c["chalk"] * ((row == at_row) * front * 0.85 * calm * hush)[:, None]
        # Each beat a pixel flies off down the rails, away to the stars
        for age in st["fly"]:
            cell = int(np.clip((1 - age) * ROWS, -1, ROWS))
            rgb += c["pink"] * ((np.abs(st["iz"] - cell) < 1) * mid * (0.25 + 0.45 * drive) * (tick < 24) * calm * hush)[:, None]
        far = (st["bits"][(st["page"] * 5 + row + st["hop"] * 7) % 64, st["ix"], st["iz"]]) * (1 - front) * (1 - mid)
        rgb += c["navy"] * (far * 0.55 * drive * calm * hush)[:, None]

    # --- the answer ---
    if h.note and st["wait"] > 0.45 or ear.beat and st["wait"] > 1.9 or s.drop:
        st["flip"], st["wait"], st["ping"] = st["flip"] ^ 1, 0.0, 1.0
    if storm > 0.01:
        both = s.drops >= 3
        scene = (s.scene + max(0, s.drops - 1)) % 3
        gain = 0.50 + 0.28 * st["ping"]
        other = c["pink"] if both else c["navy"]
        if scene == 0:  # every stab turns the grid into its negative
            on = st["check"] == st["flip"]
            rgb += c["butter"] * (on * (front + 0.55 * mid) * gain * storm)[:, None]
            rgb += other * (~on * front * 0.42 * storm)[:, None]
        elif scene == 1:  # two people, hopping in turn, hand in hand
            left = st["ix"] < 1
            up = np.where(left == bool(st["hop"]), 1, 0)
            tall = (row >= 1 - up) & (row < 7 - up) & (row != 2 - up) & ((st["ix"] < 1) | (st["ix"] > 5))
            rgb += np.where(left[:, None], c["butter"], c["pink"]) * (tall * front * (0.62 + 0.30 * hit) * storm)[:, None]
            hands = (row == 0) & (np.abs(st["ix"] - 3) >= 3 - int(min(st["age"], 0.99) * 4)) & (st["ix"] > 0) & (st["ix"] < 6)
            rgb += c["chalk"] * (hands * front * 0.75 * storm)[:, None]
            on = st["check"] == st["flip"]
            rgb += c["navy"] * (on * (row >= 5) * (front + mid) * 0.7 * storm)[:, None]
            rgb += c["butter"] * (on * mid * (row < 2) * 0.55 * st["ping"] * storm)[:, None]
        else:  # the whole reply rolls up the frame, two rows a beat
            roll = int(ear.beats * 2 + (st["age"] >= 0.5))
            on = st["bits"][(row + roll) % 64, st["ix"], st["iz"]]
            rgb += c["butter"] * (on * (front + 0.5 * mid) * gain * storm)[:, None]
            rgb += other * (~on * front * 0.42 * storm)[:, None]
        # The kick brings the next pixel of it in from the back, the clap lands on the front corners
        for age in st["fly"]:
            cell = int(age * ROWS * 1.1)
            rgb += c["chalk"] * ((st["iz"] == cell) * (1 - front) * 0.8 * drive * storm)[:, None]
        pair = ((st["ix"] < 1) == (row < 1)) == bool(st["flip"])
        block = ((st["ix"] < 1) | (st["ix"] > 5)) & ((row < 1) | (row > 5)) & pair
        rgb += c["chalk"] * (block * front * 0.7 * st["clap"] * storm)[:, None]
    rgb *= (st["solid"] * alive * s.light)[:, None]

    # --- waiting for the phone: one foot, tapping. It goes on in the dark ---
    if calm > 0.01:
        foot = (st["ix"] > 5) & (row >= (5 if hit > 0.45 else 6)) & (front > 0)
        idle = 1.0 if tick >= 24 else 0.35
        rgb += c["butter"] * (foot * st["solid"] * (0.30 + 0.70 * hit) * idle * calm * alive * s.hero_light)[:, None]
