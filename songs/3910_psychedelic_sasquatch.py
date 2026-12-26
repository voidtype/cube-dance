"""Fifty-nine seconds of shaky home movie. The front of the cube is the film frame: a creek-bed tan
border that wobbles in the gate, with scratches running through it. Something big and furry strolls across
it, one stride a beat, arms swinging, and cuts a black gap in the film wherever it is. Every eight bars the
film jams and runs him backwards, and each time more of his fur has gone moss, tangerine and ultraviolet,
creeping up from the ankles. The drop is the look over the shoulder: two pinwheel pupils open across the
front, and the camera runs, with the forest jolting away down both sides.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Psychedelic Sasquatch", "artist": "Mono/Poly", "bpm": 113.98, "seconds": 151}
SWATCHES = {"film": "#c98a3c", "brown": "#7a3208", "moss": "#4f9a12", "tangerine": "#ff6a00",
            "violet": "#6a10ff", "burn": "#fff0c8"}
KNOBS = {"wobble": Knob(1.0, 0.0, 2.0), "trip": Knob(1.0, 0.3, 1.2)}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = np.flatnonzero(z > 0.95)
    rest = np.flatnonzero(z <= 0.95)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "front": front, "rest": rest,
            "fx": x[front], "fy": y[front], "rx": x[rest], "ry": y[rest], "rz": z[rest],
            "back": np.flatnonzero(z < -0.95), "bx": x[z < -0.95], "by": y[z < -0.95],
            "go": 1.0, "step": 1.0, "run": 0.0, "spin": 0.0, "eyes": 0.0, "look": 0.0, "side": 1.0,
            "jolt": np.zeros(2), "stomp": 9.0, "foot": 0.0, "scratch": 0.4, "burn": 0.0, "jam": 0.0}


def figure(x, y, where, stride, big):
    """Metres from each light to the walker's outline, negative inside. Legs, trunk, arms and a low head."""
    u, y = (x - where) / big, y / big
    down = np.clip(-y - 0.05, 0, 1.4)
    legs = np.minimum(np.abs(u - 0.52 * down * stride), np.abs(u + 0.52 * down * stride)) - 0.24
    trunk = np.abs(u) - 0.50
    swing = np.clip(0.9 - y, 0, 1.3)
    arms = np.abs(u + 0.62 * swing * stride) - 0.15
    head = np.abs(u - 0.16) - 0.42
    body = np.where(y < -0.1, legs, np.where(y > 0.95, head, trunk))
    return np.where((y > -0.5) & (y < 0.9), np.minimum(body, arms), body) * big


def fur(c, x, y, where, phase, creep, trip):
    """Two hard-edged colours in fat curls. Below the creeping line it has gone ultraviolet."""
    u = x - where
    curl = np.sin(6.5 * u + 2.4 * np.sin(4.2 * y + 0.9 * phase)) + 0.7 * np.sin(5.5 * y - 1.7 * phase)
    odd = (curl > 0.1)[:, None]
    gone = (y + 0.12 * np.sin(8 * x + phase) < -1.4 + 2.9 * creep)[:, None]
    plain = np.where(odd, c["tangerine"] * 0.85, c["moss"]) if creep > 0.12 else np.where(odd, c["brown"] * 1.3, c["brown"])
    wild = np.where(odd, c["violet"] * 1.15, c["tangerine"])
    return np.where(gone, wild * trip, plain)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(eyes=0.0, stomp=9.0, jam=0.0, burn=0.0)
        st["jolt"][:] = 0
    drive, storm = s.drive, s.storm
    squeeze = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    way = -1 if f.reverse else 1

    # He walks on the beat. In the last bar of eight the film jams and runs him back.
    jammed = drive > 0.5 and ear.beats % 32 >= 28 and s.since > 4
    st["jam"] += (jammed - st["jam"]) * (1 - np.exp(-beats / 0.15))
    if drive > 0.5:
        if ear.beat:
            st["go"] += way * (-1.5 if jammed else 1)
            st["stomp"], st["foot"] = 0.0, st["go"]
    else:
        st["go"] += way * 0.5 * beats * alive
    st["step"] += (st["go"] - st["step"]) * (1 - np.exp(-beats / 0.22))
    st["stomp"] += beats
    big = 1.0 + 0.35 * storm
    span = 3.4 + 0.5 * storm
    where = (st["step"] * 0.44 + 1.1) % span - span / 2
    stride = np.cos(np.pi * st["step"])
    creep = min(1.0, ear.beats / 190 + 0.34 * s.drops)

    # The hand holding the camera: every kick knocks it, and it swims in between
    if ear.kick:
        st["jolt"] += f.cube.rng.normal(0, 0.09 + 0.09 * storm, 2)
    st["jolt"] *= np.exp(-beats / 0.3)
    lean = k["wobble"] * (0.045 * np.sin(1.3 * f.t) + 0.03 * np.sin(2.9 * f.t) + 0.5 * st["jolt"][0])
    x = st["fx"] + lean * st["fy"] + k["wobble"] * (st["jolt"][0] + 0.04 * np.sin(1.9 * f.t))
    y = st["fy"] - lean * st["fx"] + k["wobble"] * (st["jolt"][1] + 0.04 * np.sin(2.3 * f.t))

    # --- the drop: who's looking at whom ---
    open_ = storm > 0.5 and (s.since < 32 or s.scene % 2 == 0)
    st["eyes"] += (open_ - st["eyes"]) * (1 - np.exp(-beats / (0.25 if open_ else 0.6)))
    if s.drop:
        st["eyes"] = 0.6
    eyes = st["eyes"] * k["trip"]
    st["spin"] += way * beats * (0.9 + 1.6 * ear.rumble)
    if ear.snap and drive > 0.4:
        st["side"] = -st["side"]
        st["burn"], st["scratch"] = 1.0, float(f.cube.rng.uniform(-1.2, 1.2))
    st["burn"] *= np.exp(-beats / 0.35)
    st["look"] += (st["side"] * 0.22 - st["look"]) * (1 - np.exp(-beats / 0.15))

    light = np.zeros((len(x), 3), np.float32)
    # The film itself, a wobbling border with a hard side
    rim = np.abs(np.maximum(np.abs(x), np.abs(y)) - 1.17)
    film = (rim < 0.085 + 0.05 * ear.voice) * (0.42 + 0.14 * ear.thump * drive)
    hole = ((x + 0.25 * st["run"]) * 3.2 % 1.0 > 0.18)  # sprocket gaps
    light += c["film"] * (film * hole * alive * (1 - 0.85 * eyes))[:, None]
    line = np.abs(x - st["scratch"] - 0.05 * np.sin(5 * f.t)) < 0.05
    light += c["burn"] * (line * (0.35 + 0.65 * st["burn"]) * alive * (1 - 0.7 * eyes))[:, None]

    # Him, in front of it
    gap = figure(x, y, where, stride, big)
    light *= np.clip((gap - 0.10) / 0.04, 0, 1)[:, None]
    coat = fur(c, x, y, where, st["step"], creep, k["trip"])
    glow = (0.65 + 0.35 * max(h.level, ear.thump)) * alive * (1 - eyes)
    light += coat * (np.clip(0.5 - gap / 0.04, 0, 1) * glow)[:, None]
    # Each footfall runs out along the ground both ways
    if st["stomp"] < 1.2 and drive > 0.3:
        off = np.abs(np.abs(x - where) - 0.35 - 1.9 * st["stomp"])
        light += c["tangerine"] * ((off < 0.13) * (st["fy"] < -0.95) * (1.2 - st["stomp"]) * drive)[:, None]

    if eyes > 0.02:
        # Two pinwheels that glance together. They're so close they run off the edge of the film.
        px = np.abs(st["fx"] - st["look"]) - 0.68
        px = np.where(st["fx"] > st["look"], px, -px)
        py = st["fy"] - 0.08 + 0.5 * st["jolt"][1]
        far = np.hypot(px, py)
        turn = np.arctan2(py, px) * np.where(st["fx"] > st["look"], 1, -1)
        arms = 4 if s.drops < 2 else 5
        blade = np.sin(arms * turn + 3.0 * far - 2 * st["spin"])
        reach = np.clip((2.6 * st["eyes"] - far) / 0.08, 0, 1) * eyes
        second = c["moss"] * 1.1 if s.scene % 4 >= 2 else c["violet"] * 1.2
        light += c["tangerine"] * ((blade > 0.4) * reach * (0.75 + 0.35 * ear.thump))[:, None]
        light += second * ((blade < -0.5) * reach * (0.75 + 0.35 * h.level))[:, None]
        # The snare blinks a white rim round both pupils
        light += c["burn"] * ((np.abs(blade) < 0.22) * reach * st["burn"] * 0.9)[:, None]
    rgb[st["front"]] += light

    # --- the forest: trunks down both sides, that run when the camera does ---
    st["run"] += way * beats * (0.10 + 0.25 * drive + 1.0 * storm) * alive
    z = st["rz"]
    trunk = (0.95 * z + 0.45 * np.sign(st["rx"]) * (st["ry"] > 0) + st["run"]) % 1.0
    wide = 0.15 + 0.14 * ear.rumble * drive + 0.10 * storm
    wood = (trunk < wide) * (z > -0.95)
    bark = c["moss"] if storm < 0.5 else np.where((trunk < wide * 0.4)[:, None], c["violet"], c["moss"])
    rgb[st["rest"]] += bark * (wood * alive * (0.22 + 0.25 * drive + 0.45 * ear.thump * drive))[:, None]
    # From behind you see him go past as well
    if eyes < 0.9:
        gap = figure(st["bx"], st["by"], where, stride, big)
        seen = np.clip(0.5 - gap / 0.04, 0, 1) * 0.7 * alive * (1 - eyes)
        rgb[st["back"]] += fur(c, st["bx"], st["by"], where, st["step"], creep, k["trip"]) * seen[:, None]

    rgb *= s.light * (1 - 0.6 * squeeze * (1 - storm))
