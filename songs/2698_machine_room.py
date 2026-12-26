"""The night shift in Hut 11: forty-four brass drums built into the frame, hunting for one word.
Every drum is a block of the frame with a red tick turning in it. The top row whirs, the posts step, the
bottom row only moves when the bass leans on it, and each kick lights a different third of them: wrong, wrong,
wrong. On the drop every tick stops dead at the same angle and the answer goes chattering down the cables on
the posts in white-hot ones and noughts. Then the drums are reset, and every two bars they lock again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Machine Room", "artist": "Teddy Killerz", "bpm": 172, "seconds": 346}
SWATCHES = {"brass": "#ff9a1c", "oil": "#7a3804", "scarlet": "#ff1408", "answer": "#fff4e0"}


def setup(cube):
    at = Place(cube)
    n = cube.n
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(n), axis]
    room = max(0.3, float(np.abs(along[~at.corner]).max()))
    along = np.clip(along / room * 0.5 + 0.5, 0, 0.9999)
    # Three drums on every edge and one in every corner
    cell = np.where(at.corner, 36 + at.near, at.edge * 3 + (along * 3).astype(int))
    turn = along * 3 % 1.0
    middle = cube.xyz[at.corner] - np.array([cube.xyz[at.corner & (at.near == k)].mean(axis=0) for k in range(8)])[at.near[at.corner]]
    turn[at.corner] = np.arctan2(middle[:, 1], middle[:, 0] + 0.6 * middle[:, 2]) / (2 * np.pi) % 1.0
    count = 44
    home = np.array([p[cell == k].mean(axis=0) for k in range(count)])
    row = np.where(home[:, 1] > 0.8, 0, np.where(home[:, 1] < -0.8, 2, 1))
    order = np.empty(count, int)
    order[np.argsort(home[:, 0] * 1.0 + home[:, 1] * 0.37 + home[:, 2] * 0.11)] = np.arange(count)
    bits = cube.rng.random((4, 256)) < 0.5
    rail = np.abs(at.x) * (axis == 0) + np.abs(at.z) * (axis == 2)
    return {"hero": Hero("bass", 50, 300), "score": Score(), "cell": cell, "turn": turn.astype(np.float32),
            "rim": (np.abs(turn - 0.5) < 0.36) | at.corner, "row": row, "order": order, "home": home,
            "ph": cube.rng.random(count), "key": cube.rng.random(count), "lamp": np.zeros(count),
            "bits": bits, "post": at.post, "quarter": at.quarter, "up": at.up, "rail": rail, "axis": axis,
            "front": at.z > 0.5, "low": at.y < 0, "flow": 0.0, "lock": 0.0, "step": 0, "wires": [],
            "white": 0.0, "bass": 0.0, "swing": 0.0, "bar": 0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["wires"].clear()
        st["lamp"][:] = 0
        st.update(white=0.0, lock=0.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm > 0.6
    squeeze = float(np.clip(1 - s.togo / 8, 0, 1))
    cell, row, order, lamp, ph = st["cell"], st["row"], st["order"], st["lamp"], st["ph"]
    st["swing"] += beats / 8
    lamp *= np.exp(-beats / (0.7 if drive > 0.4 else 2.2))
    st["bass"] += (h.level - st["bass"]) * (1 - np.exp(-beats / 0.12))

    # --- the drums turn ---------------------------------------------------------
    ph += beats * np.where(row == 0, 0.55, 0.0) * (0.3 + 0.7 * drive)
    ph += beats * np.where(row == 2, 0.9 * st["bass"], 0.0) * drive
    if s.drop:
        st.update(bar=0, white=1.0, lock=1.0)
        lamp[:] = 1.0
    if ear.beat:
        st["step"] += 1
        st["bar"] += 1
        ph += np.where(row == 1, 0.25, 0.0)
        n = st["step"]
        if drive > 0.4:
            if storm and st["bar"] % 8 == 0:  # right! All of them at once
                st["lock"], st["white"] = 1.0, 1.0
                lamp[:] = 1.0
            elif st["lock"] < 0.5:
                lamp[(order + n) % 3 == 0] = 1.0
            else:
                lamp[(row + n) % 3 == 0] = 1.0
        else:  # someone testing them, one pair at a time, along the front
            face = np.flatnonzero(st["home"][:, 2] > 0.5)
            face = face[np.argsort(order[face])]
            lamp[face[[n % len(face), (n * 5 + 3) % len(face)]]] = 0.9
            ph[face] += 0.25
    if storm and st["bar"] % 8 == 3 and s.since > 7:
        if st["lock"] > 0.5:
            ph[:] = f.cube.rng.random(len(ph))  # midnight, new code
        st["lock"] = 0.0
    if not storm:
        st["lock"] = 0.0
    lock = st["lock"] > 0.5
    now = np.full(len(ph), 0.5) if lock else ph
    if squeeze > 0:  # before the drop they're switched off, a drum at a time
        lamp *= order > squeeze * len(order)
    gap = (st["turn"] - now[cell]) % 1.0
    tick = np.minimum(gap, 1 - gap) < (0.12 if not lock else 0.10)
    on = lamp[cell]
    running = (0.35 + 0.65 * drive) * np.where((order + st["step"] // 8) % 2 == 0, 1.0, 0.2 + 0.8 * storm)[cell]

    trail = np.clip(1 - (1 - gap) / (0.04 + 0.24 * st["bass"]), 0, 1) ** 1.5 * (not lock)
    rgb += c["oil"] * (trail * running * 0.9)[:, None]
    rgb += c["brass"] * (st["rim"] * np.clip(on * 1.6 - 0.6, 0, 1) * (0.85 if storm else 0.7))[:, None]
    rgb *= (1 - 0.95 * tick)[:, None]
    if lock:
        rgb += c["answer"] * (tick * (0.6 + 0.4 * ear.thump))[:, None]
    else:
        rgb += c["scarlet"] * (tick * running)[:, None]

    # --- the cables ------------------------------------------------------------------
    if ear.snap and drive > 0.4 and (not st["wires"] or st["wires"][-1][0] > 0.6):
        st["wires"] = st["wires"][-2:] + [[0.0, st["step"] % 2]]
    for one in st["wires"]:
        one[0] += beats
        head = 1.15 - 1.7 * one[0]
        pulse = st["post"] & (np.abs(st["up"] - head) < 0.16) & (st["quarter"] % 2 == one[1])
        rgb[pulse] = c["scarlet"]
        spread = st["low"] & ~st["post"] & (np.abs(1 - st["rail"] - 1.7 * (one[0] - 0.65)) < 0.13)
        rgb[spread] = c["scarlet"]
    if drive < 0.5:  # a slack one swinging along the front
        sag = np.sin(2 * np.pi * st["swing"]) * 0.5
        loose = np.clip(1 - np.abs(st["rail"] * 0.8 - 0.35 - sag * 0.6) / 0.2, 0, 1) * st["front"] * (st["axis"] == 0)
        rgb += c["scarlet"] * (loose * (1 - drive) * 0.55)[:, None]

    # --- the answer ---------------------------------------------------------------------
    st["flow"] += beats * 9
    st["white"] *= np.exp(-beats / 2.0)
    if storm and st["white"] > 0.08:
        scene = (s.scene + s.drops - 1) % 3
        if scene == 1:  # out along the top and bottom from the middle
            where, line = ~st["post"], (1 - st["rail"]) + 1
        else:           # down the posts, and in scene two up again on every other one
            where, line = st["post"], st["up"].copy()
            if scene == 2:
                line = np.where(st["quarter"] % 2 == 0, line, 1 - line)
        slot = (line * 13 + st["flow"]).astype(int) % 256
        one = where & st["bits"][st["quarter"], slot]
        dark = where & ~one
        rgb[dark] *= 1 - 0.8 * min(1.0, 2 * st["white"])
        rgb[one] += c["answer"] * min(1.0, 1.6 * st["white"])

    rgb *= alive * (1 - 0.55 * squeeze) * s.light
    np.clip(rgb, 0, 1, out=rgb)
