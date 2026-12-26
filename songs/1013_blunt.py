"""A blunt instrument. The front of the cube is brushed steel with sharp corners, and every hit grinds a
little more off them, with sparks where the wheel bites. In the breakdown only a dull lead ball is left,
hanging in the frame, while the corners slowly grow sharp again. At the drop the ball swings: a big black
hole knocking through bright steel, hitting a front post on every snare and sending the blow round the sides.
The second drop has rubbed itself hot: the frame is dark, and glows orange only where the ball has scraped it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blunt", "artist": "InsideInfo", "bpm": 172, "seconds": 278}
SWATCHES = {"steel": "#dcebff", "lead": "#4a5a78", "spark": "#ff9a1f", "ember": "#ff3200"}


class Clock:
    """Beats that never jump back. A whole number divisible by four is the first beat of a bar."""

    def __init__(self):
        self.at, self.off = 0.0, 0.0

    def step(self, f, s):
        a = f.audio
        self.at += f.dt / s.span
        if a.bpm:
            self.at += ((a.beat - self.at + 0.5) % 1 - 0.5) * min(1.0, 9 * f.dt)
        bar = f.track.beat if f.track else None
        if s.drop:
            self.at, self.off = (a.beat + 0.5) % 1 - 0.5, 0.0
        elif bar and s.since > 8:
            wrong = round(((bar - 1 + a.beat - self.at) + 2) % 4 - 2)
            self.off = self.off + f.dt if wrong else 0.0
            if self.off > 0.4:
                self.at, self.off = self.at + wrong, 0.0
        return self.at


def setup(cube):
    g = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = z > 0.95
    side = ~front
    corners = np.array([[-1.3, -1.3], [-1.3, 1.3], [1.3, 1.3], [1.3, -1.3]], np.float32)
    g.radius, g.grain = g.radius.astype(np.float32), g.grain.astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "clock": Clock(), "at": g,
            "x": x, "y": y, "z": z, "front": front.astype(np.float32), "side": side.astype(np.float32),
            "face": corners, "to": np.stack([np.hypot(x - a, y - b) for a, b in corners]).astype(np.float32),
            "stub": np.clip((0.95 - np.stack([np.hypot(x - a, y - b) for a, b in corners]).min(axis=0)) / 0.03, 0.12, 1).astype(np.float32),
            "heat": np.zeros(cube.n, np.float32), "worn": 0.0, "grind": 0.0, "bite": np.zeros(4), "n": 0,
            "blows": [], "beat": 0, "swing": 0.0}


def balls(scene, t):
    """Where the lead is on the front: centres, radius, and where it lands on this beat."""
    if scene == 1:  # round the square, a corner on every beat
        a = np.pi / 2 * t + np.pi / 4
        return [(float(1.25 * np.cos(a)), float(1.25 * np.sin(a)))], 0.85, True
    if scene == 2:  # two that clash in the middle of the rails
        w = float(1.35 * abs(np.cos(np.pi / 2 * t)))
        return [(-w, 1.05), (w, -1.05)], 0.72, int(t) % 2 == 1
    w = float(np.sin(np.pi / 2 * t))
    drop = 0.95 if scene == 3 else 0.35
    return [(1.35 * w, -drop + 1.5 * drop * w * w)], 1.0, int(t) % 2 == 1


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, x, y = st["hero"], st["at"], st["x"], st["y"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    t = st["clock"].step(f, s)
    if f.discontinuity:
        st["heat"][:] = 0
        st["blows"].clear()
        st["worn"] = 0.0
    alive = min(1.0, 3 * f.energy)
    b = dt / s.span
    drive = s.drive
    h.level = float(h.level)
    alive, drive = float(alive), float(drive)
    hard = float(np.clip(s.storm * 1.4 - 0.15, 0, 1)) * min(1.0, 1.5 * drive + (s.since < 20))
    rest = 1 - float(np.clip(1.6 * drive, 0, 1))
    work = (1 - rest) * (1 - hard)
    beat = int(np.floor(t + 1e-3))
    new = beat != st["beat"]
    st["beat"] = beat

    # The wheel: every hit takes a bit more off the corners. Calm grows them back.
    if (ear.beat or ear.snap) and drive > 0.3:
        st["worn"] = st["worn"] + (0.012 if hard < 0.5 else 0.02)
        if st["worn"] > 1:
            st["worn"] = 0.0
    if s.drop:
        st["worn"] = 0.0
    st["worn"] *= float(np.exp(-b * rest / 14))
    cut = 1.01 - 0.15 * st["worn"]
    st["grind"] += b * (0.25 + 1.6 * h.level)
    brushed = ((x * 2.1 + y * 2.9 + st["grind"]) % 1 < 0.6).astype(np.float32)
    whole = np.clip((cut - g.radius) / 0.012, 0, 1)

    # At work: brushed front steel, one corner on the wheel at each beat
    st["bite"] *= float(np.exp(-b / 0.45))
    if ear.beat and drive > 0.3:
        st["n"] += 1
        st["bite"][st["n"] % 4] = 1.0
    if ear.snap and drive > 0.3:
        st["bite"][(st["n"] + 2) % 4] = 1.0
    if work > 0.01:
        rgb += c["steel"] * (st["front"] * whole * brushed * st["stub"] * (0.34 + 0.3 * h.level) * work * alive)[:, None]
        for k in range(4):
            if st["bite"][k] > 0.03:
                hit = float(st["bite"][k])
                age = 1 - hit
                spray = np.clip(1 - np.abs(st["to"][k] - 0.25 - 1.5 * age) / 0.28, 0, 1)
                fleck = spray * (0.35 + 0.65 * (g.grain > 0.45)) * (0.4 * st["side"] + st["front"])
                near = np.clip(1.5 - st["to"][k] / 0.30, 0, 1) * st["front"]
                rgb += c["spark"] * (fleck * hit * work * 1.1)[:, None]
                rgb += c["steel"] * (near * hit * work)[:, None]

    # At rest: the lead ball hangs in the frame, and the corners sharpen as the build rises
    if rest > 0.01:
        st["swing"] += b / 16
        a = 2 * np.pi * float(st["swing"])
        away = np.sqrt(np.square(x - float(0.75 * np.sin(a))) + np.square(y - float(0.35 * np.cos(2 * a))) + np.square(st["z"] - 0.8))
        shell = np.clip(1.5 - np.abs(away - 1.25) / 0.10, 0, 1)
        body = np.clip((1.25 - away) / 0.05, 0, 1)
        rgb += c["lead"] * ((0.9 * shell + 0.45 * body) * (0.55 + 0.45 * h.level) * rest * alive)[:, None]
        up = float(np.clip(ear.lift + 0.15, 0, 1))
        point = np.clip((g.radius - (1.0 - 0.13 * up)) / 0.01, 0, 1) * (st["front"] + 0.35 * st["side"])
        rgb += c["steel"] * (point * (0.25 + 0.6 * up) * (0.6 + 0.4 * ear.crack) * rest * alive)[:, None]

    # The swing
    if hard > 0.01:
        hot = (s.drops + s.scene // 4) % 2 == 0
        scene = s.scene % 4
        where, r, lands = balls(scene, t)
        gap = np.min([np.hypot(x - u, y - v) for u, v in where], axis=0) - r
        hole = np.clip(gap / 0.03, 0, 1)
        rim = np.clip(1.5 - np.abs(gap - 0.07) / 0.06, 0, 1) * st["front"]
        if new and lands:
            for u, v in where:
                st["blows"].append([0.0, np.sqrt(np.square(x - np.clip(u, -1.3, 1.3)) + np.square(y - np.clip(v, -1.3, 1.3))
                                                 + np.square(st["z"] - 1.3)).astype(np.float32)])
            st["blows"] = st["blows"][-4:]
        punch = 0.62 + 0.38 * ear.thump
        st["heat"] *= float(np.exp(-b / 1.3))
        np.maximum(st["heat"], np.clip(1.25 - np.abs(gap) / 0.20, 0, 1) * (st["front"] + 0.45 * st["side"]), out=st["heat"])
        if hot:
            heat = st["heat"] * hole
            rgb += c["ember"] * (heat * punch * hard * 1.1)[:, None]
            rgb += c["spark"] * (heat ** 3 * (0.5 + 0.5 * h.level) * hard)[:, None]
            rgb += c["lead"] * (st["front"] * whole * brushed * hole * 0.55 * punch * hard)[:, None]
        else:
            slam = max(0.0, 1 - s.since / 2)
            steel = np.maximum(brushed, slam) * whole * st["front"]
            rgb += c["steel"] * (steel * hole * punch * (0.65 + 0.35 * h.level) * hard)[:, None]
        for blow in st["blows"]:  # the blow travels away from where it landed, round the sides to the back
            far = 0.7 + 3.2 * blow[0]
            wave = np.clip(1.4 - np.abs(blow[1] - far) / 0.42, 0, 1) * hole
            rgb += (c["spark"] if not hot else c["steel"]) * (wave * float(np.exp(-blow[0] / 1.4)) * hard)[:, None]
        rgb *= (hole * hard + 1 - hard)[:, None]
        rgb += (c["steel"] if hot else c["spark"]) * (rim * (0.55 + 0.45 * h.level) * hard)[:, None]
    for blow in st["blows"]:
        blow[0] += b
    st["blows"] = [q for q in st["blows"] if q[0] < 2.2]
    rgb *= s.light
