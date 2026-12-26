"""The river goes too quiet. You stand below the falls: flat glassy teal water lies along the top of the
cube, sliding towards you in long smooth lines, with a small scarlet canoe on the front edge that each sung
line paddles a little further. A warm lamp on the bank flickers with the voice, down in the corner, never nearer.
The chorus is the lip: the water bends over and pours down the posts in heavy white ropes, a surge on every
kick and spray off the rocks on every snare. The canoe goes with it, and only the lamp is left, still swinging.
Later choruses twist the ropes, and then hang a pale bow in the spray."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Waterfalls - Single Edit", "artist": "TLC", "bpm": 171.76, "seconds": 258}
SWATCHES = {"deep": "#00606e", "glass": "#19c9bd", "rope": "#d9f6ff", "canoe": "#ff1420", "lamp": "#ffb02e"}
BOW = np.array([[1.0, .25, .2], [1.0, .75, .2], [.3, .95, .45], [.25, .5, 1.0], [.6, .3, 1.0]], np.float32)


def grain(rng, rows, cols, down, along):
    """Smooth streaks that wrap both ways, every level equally common, 0 to 1."""
    n = np.fft.rfft2(rng.standard_normal((rows, cols)))
    a, b = np.fft.fftfreq(rows)[:, None] * rows, np.fft.rfftfreq(cols)[None] * cols
    t = np.fft.irfft2(n * np.exp(-np.square(a / down) - np.square(b / along)), s=(rows, cols))
    return (np.argsort(np.argsort(t.ravel())).reshape(t.shape) / t.size).astype(np.float32)


class Part:
    """A group of lights, with everything the shapes need to know about them."""

    def __init__(self, g, on, more):
        self.i = np.flatnonzero(on)
        for name in ("x", "y", "z", "grain"):
            setattr(self, name, getattr(g, name)[self.i].astype(np.float32))
        self.depth, self.near, self.strand, self.post = (m[self.i] for m in more)
        self.row = (self.x * 20 + 32 + 60 * self.depth).astype(int) % 64

    def add(self, rgb, colour, much):
        rgb[self.i] += colour * much[:, None].astype(np.float32)

    def dim(self, rgb, much):
        rgb[self.i] *= (1 - much)[:, None].astype(np.float32)


def setup(cube):
    g = Place(cube)
    ahead = np.clip((g.z + 1) / 2, 0, 1)
    side = np.where(np.abs(g.x) > np.abs(g.z), g.z * np.sign(g.x), -g.x * np.sign(g.z))
    depth = ((1 - g.y) / 2).astype(np.float32)
    more = (depth, (0.26 + 0.74 * ahead**2).astype(np.float32),
            (g.lane * 9 + 16 * side + 23 * g.quarter).astype(np.float32), (np.abs(g.x) > 0.7) & (g.z > 0.7))
    face, part = g.z > 0.7, lambda on: Part(g, on, more)
    return {"hero": Hero("voice"), "score": Score(),
            "flat": grain(cube.rng, 64, 256, 9, 7), "fall": grain(cube.rng, 64, 256, 13, 9),
            "top": part(depth < 0.40), "posts": part(g.post | (g.corner & (np.abs(g.x) > 0.7))),
            "legs": part(face & (np.abs(g.x) > 0.7)), "rail": part(face & (g.y > 0.72)), "low": part(depth > 0.62),
            "rock": part(face & (g.y < -0.78)), "face": part(face),
            "bank": part((g.y < 0.45) & (g.z > 0.0)),
            "slide": 0.0, "drop": 0.0, "pour": 0.0, "x": -0.5, "push": 0.0, "way": 1.0, "call": 0.0, "swing": 0.0,
            "surges": [], "spray": 0.0, "over": [], "pace": 0.0, "beats": 0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["surges"].clear(), q["over"].clear()
        q.update(pour=0.0, pace=0.0)
    alive = min(1.0, 3 * f.energy)
    want = float(np.clip((s.storm - 0.60) / 0.22, 0, 1))
    q["pour"] += (want - q["pour"]) * (1 - np.exp(-f.dt / (0.06 if want > q["pour"] else 1.0)))
    pour = q["pour"]
    scene = s.scene % 3 if s.drops < 2 else (s.scene + 1) % 3

    # --- the river overhead: long lines sliding to the front edge, faster all through the verse
    q["pace"] = min(1.0, q["pace"] + b / 128) if pour < 0.3 else 0.0
    q["slide"] += b * (2.0 + 7.0 * q["pace"] + 5.0 * pour)
    t = q["top"]
    level = 0.27 + 0.03 * np.sin(1.6 * t.x + 0.05 * q["slide"]) + 0.03 * ear.rumble * s.drive
    wet = np.clip((level - t.depth) * 30, 0, 1)
    lines = q["flat"][t.row, (t.z * 26 - q["slide"] + 512).astype(int) % 256]
    still = 0.10 + 0.55 * np.clip((lines - 0.56) * 6, 0, 1) * (0.55 + 0.45 * ear.voice)
    river = wet * still * t.near * alive * (1 - 0.35 * pour)
    # The surface itself is one hard bright line on the posts. Each kick presses it down and lets it go
    skin = np.clip(1 - np.abs(level + 0.035 * ear.thump - t.depth) / 0.022, 0, 1)
    river_rgb = (c["deep"] + (c["glass"] - c["deep"]) * lines[:, None]) * river[:, None]
    rgb[t.i] += river_rgb + c["glass"] * (skin * t.near * alive * (0.5 + 0.5 * ear.thump) * (1 - pour))[:, None]
    q["drop"] += b * (7 + 11 * pour + 3 * ear.rumble)

    def rope(t, twist=0.0):
        return q["fall"][((t.strand + twist * t.depth) * 2).astype(int) % 64,
                         (t.depth * 74 - q["drop"] + 4096).astype(int) % 256]

    if pour < 0.98:     # a wet glint runs down the front posts already, further the nearer the lip is
        t = q["legs"]
        seep = np.clip((rope(t) - 0.76) * 8, 0, 1) * (t.depth > 0.27) * (t.depth < 0.40 + 0.6 * q["pace"])
        t.add(rgb, c["glass"], seep * 0.5 * alive * (0.3 + 0.7 * s.drive) * (1 - pour))
        # and the snare rings the rocks below, one dull band along the front
        rgb[q["rock"].i] += c["deep"] * np.float32(ear.crack * s.drive * alive * 0.9 * (1 - pour))

    # --- the falls
    q["surges"] = [a + b * 1.15 for a in q["surges"] if a < 1.5]
    if ear.kick:
        q["surges"] = q["surges"][-4:] + [0.0]
    q["spray"] *= np.exp(-b / 0.7)
    if ear.snap:
        q["spray"] = 1.0
    if pour > 0.01:
        t = q["posts"]
        below = np.clip((0.35 + s.since * 1.8 - t.depth) * 14, 0, 1) if s.since < 2 else 1.0   # it arrives from the top
        twist = (14 if s.drops % 2 else -14) if scene == 1 else 0
        thick = np.clip((rope(t, twist) - np.where(t.post, 0.42, 0.60) + 0.12 * ear.rumble) * 5, 0, 1)
        lump = np.zeros(len(t.i), np.float32)
        for a in q["surges"]:
            lump = np.maximum(lump, np.clip(1 - np.abs(t.depth - a) / 0.15, 0, 1))
        gush = (thick * (0.52 + 0.18 * ear.rumble) + 0.55 * lump) * below * t.near
        cold = np.clip(thick * 0.6 + lump * 0.6 + 0.3 * (1 - t.depth), 0, 1)[:, None]
        rgb[t.i] += (c["glass"] * (1 - cold) + c["rope"] * cold) * (gush * pour * alive)[:, None]
        # Over the lip: the whole front rail turns white where the water bends
        t = q["rail"]
        bend = q["fall"][(t.x * 24 + 32).astype(int) % 64, int(q["drop"] * 0.6) % 256]
        t.add(rgb, c["rope"], (0.18 + 0.5 * (bend > 0.5)) * (0.7 + 0.5 * ear.thump) * pour * alive)
        # Spray off the rocks, thrown higher by the snare
        t = q["low"]
        dance = np.square(np.sin(6.283 * (t.grain + 0.13 * q["drop"] * (0.5 + t.grain))))
        mist = np.clip((0.10 + 0.24 * q["spray"] - 1 + t.depth) * 9, 0, 1) * (0.05 + 0.65 * dance * (0.35 + q["spray"]))
        t.add(rgb, c["rope"], mist * t.near * min(1.0, s.since) * pour * alive * 0.8)
        if scene == 2:      # a bow hung in the spray, standing on the front rail
            t = q["face"]
            band = (np.hypot(t.x, t.y + 1.0) - 1.02) / 0.62 * 5
            on = (band >= 0) & (band < 5) & (t.y < 0.6)
            idx = t.i[on]
            rgb[idx] *= 0.25
            rgb[idx] += BOW[4 - band[on].astype(int)] * np.float32(pour * alive * (0.55 + 0.35 * ear.voice))

    # --- the lamp on the bank: the voice is in it
    q["call"] += (h.level * max(h.shine, 0.4 * h.on) - q["call"]) * (1 - np.exp(-f.dt / 0.06))
    q["swing"] += b / 8
    sway = np.sin(2 * np.pi * q["swing"])
    lx = -0.86 + pour * (0.86 + 0.80 * sway)
    ly = -0.90 + pour * 0.10 * sway**2
    t = q["bank"]
    away = np.hypot(np.hypot(t.x - lx, t.y - ly), np.minimum(0, t.z - 0.75) * 1.5)
    size = 0.30 + 0.20 * q["call"] + 0.05 * pour
    glow = np.clip((size - away) * 9, 0, 1) * (0.45 + 0.75 * q["call"])
    halo = np.square(np.clip(1 - away / 1.15, 0, 1)) * 0.35 * (0.3 + 0.7 * q["call"]) * (1 - 0.6 * pour)
    t.dim(rgb, 0.8 * np.minimum(1, glow))
    rgb *= np.float32(s.light)
    t.add(rgb, c["lamp"], (glow + halo) * alive * max(s.hero_light, 0.25))

    # --- the canoe: a paddle stroke for every sung note, on the edge the whole time
    q["push"] *= np.exp(-b / 0.8)
    if h.note:
        q["push"] = 1.0
    q["x"] += q["way"] * b * (0.02 + 0.13 * q["push"])
    if abs(q["x"]) > 0.62:
        q["way"] = -np.sign(q["x"])
    if s.drop:
        q["over"] = [[0.0, 1.0 if q["x"] > 0 else -1.0]]
    if ear.beat:
        q["beats"] += 1
        if pour > 0.7 and s.since > 12 and q["beats"] % 16 == 0:    # another one, down the other side
            q["over"] = [[0.0, 1.0 if q["beats"] % 32 else -1.0]]
    t = q["rail"]
    boat = (np.abs(t.x - q["x"]) < 0.21 + 0.04 * q["push"]) * (1 - pour) * (0.85 + 0.35 * q["push"])
    behind = (q["x"] - t.x) * q["way"]
    t.dim(rgb, 0.95 * np.minimum(1, boat))
    t.add(rgb, c["rope"], ((behind > 0.2) & (behind < 0.2 + 0.45 * q["push"])) * (q["push"] * 0.5 * (1 - pour) * alive * s.light))
    t.add(rgb, c["canoe"], boat * alive * max(s.hero_light, 0.2))
    t = q["face"]
    for one in q["over"]:
        one[0] += b
        age = one[0]
        # Along the rail to the post, a breath, then down with everything else
        if age < 1:
            red = (t.y > 0.72) & (np.abs(t.x - one[1] * (0.2 + 0.7 * age)) < 0.24)
        else:
            red = (t.x * one[1] > 0.7) & (np.abs(t.y - 0.95 + 0.42 * (age - 1)**1.7) < 0.20 + 0.05 * (age - 1))
        rgb[t.i[red]] = c["canoe"] * np.float32(1.1 * alive * max(s.hero_light, 0.2))
    q["over"] = [o for o in q["over"] if o[0] < 4.2]
