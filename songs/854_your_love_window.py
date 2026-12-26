"""A night vigil by one window. The top front edge of the cube is the sill, a cool blue line, and a
single gold bead paces along it from end to end, waiting a moment at each side. Every note it hears runs
out along the sill as a ripple and down the posts, the sides of the window. Every eight bars it goes and waits
at another side of the house. In a breakdown the bead stops in the middle and just breathes, and its notes come
back a beat later, faint and silver, from the far bottom edge. When it goes really quiet the blue sill goes out
and the bead is alone in the dark.

The drop throws the window open: amber light falls through it onto two posts and the floor and moonlight onto a
third, all on the one beat. Then a second bead answers, silver. The two race round the frame on different paths,
gold round the window and silver the long way through the back, and meet on the sill every eight beats.
Where they meet the sill flares gold and silver. On other scenes the window swings round to the back.
After the second drop a third and a fourth bead run the same race upside down, for two windows at once.
"""

from math import exp

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4305660_Your_Love_Original_Club_Mix", "artist": "", "bpm": 125.0, "seconds": 400}
SWATCHES = {"sill": "#0b3cff", "gold": "#ffb010", "silver": "#c4dcff", "night": "#0a0a6a"}
KNOBS = {"trail": Knob(1.0, 0.3, 2.0), "sill": Knob(1.0, 0.2, 1.6), "ripples": Knob(1.0, 0, 1.5)}
PADS = {"answer": Pad("fire", "silver"), "call": Pad("fire", "gold")}
WINDOW = (3, 7, 5, 1)  # corners: along the sill, down, back under the window, up
LONG_WAY = (0, 4, 6, 7, 3, 2)  # from the far bottom edge, up the back, over the sill, back again


class Impact:
    """Hears the moment the weight lands, and the gap before it, from nothing but the sound.

    ``hit``   True on the frame it lands: louder than anything in the last few beats.
    ``age``   beats since then, 999 before the first.   ``count``  how many so far.
    ``heavy`` 0-1, the full weight is there.   ``hush``  0-1, it has just gone quiet.
    ``gone``  beats since the full weight left.   ``bass``  how much of the sound is low.
    ``dark``  the same as hush, but it lets go when the quiet turns out to be a long one.
    """

    def __init__(self, ratio=1.35, share=0.3, quiet=8.0, gap=12.0, low=0.5, dip=0.72, back=9.0):
        self.ratio, self.share, self.quiet, self.gap, self.low, self.dip = ratio, share, quiet, gap, low, dip
        self.back, self.full = back, 1e-3  # back: this share of full weight straight after a hush is a hit too
        self.clear()

    def clear(self):
        self.fast = self.loud = self.bass = self.dark = self.still = self.usual = self.clock = self.heavy = self.hush = self.gone = 0.0
        self.past, self.hit, self.age, self.count = [], False, 999.0, 0

    def hear(self, wave, dt, span):
        self.hit = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        beats = dt / span
        self.clock, self.age = self.clock + beats, min(999.0, self.age + beats)
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[7:35] / len(mono)
        rms = float(np.sqrt(np.square(mono).mean()))
        deep = float(np.sqrt(np.square(spec).sum()))
        self.bass += (min(1.5, deep / (rms + 1e-4)) - self.bass) * (1 - np.exp(-dt / 0.06))
        now = self.low * deep + (1 - self.low) * rms
        self.fast += (now - self.fast) * (1 - np.exp(-dt / 0.05))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.30))
        self.usual += (self.loud - self.usual) * (1 - np.exp(-beats / (4 if self.loud > self.usual else 16)))
        self.full = max(self.fast, self.full * np.exp(-dt / 900))
        self.past = [one for one in self.past if one[0] > self.clock - self.quiet]
        before = max((v for at, v in self.past if at < self.clock - 0.75), default=9.0)
        recent = max((v for at, v in self.past if at > self.clock - 2.2), default=0.0)
        self.past.append((self.clock, self.fast))
        lands = self.age > self.gap and self.fast > max(self.ratio * before, self.share * self.full)
        self.still = self.still + beats if self.hush > 0.5 else max(0.0, self.still - 2 * beats)
        if self.clock > self.quiet and (lands or self.still > 1 and self.age > 6 and self.fast > self.back * self.full):
            self.hit, self.age, self.count = True, 0.0, self.count + 1
        on = recent > 0.62 * self.full or self.age < 2
        self.gone = 0.0 if on else self.gone + beats
        self.heavy += (on - self.heavy) * (1 - np.exp(-beats / (0.15 if on else 1.0)))
        quiet = float(np.clip((self.dip - self.loud / (self.usual + 1e-4)) / 0.15, 0, 1)) if self.age > 6 else 0.0
        self.hush += (quiet - self.hush) * (1 - np.exp(-beats / (0.5 if quiet > self.hush else 0.12)))
        if self.hit:
            self.hush, self.still, self.heavy = 0.0, 0.0, 1.0
        self.dark = self.hush * float(np.clip((13 - self.still) / 4, 0, 1))
        return self


def _path(xyz, corners, stops):
    """Edges travelled round a closed path for every light, and how far it is from that path."""
    best, along = np.full(len(xyz), 9.0, np.float32), np.zeros(len(xyz), np.float32)
    for i, a in enumerate(stops):
        p, q = corners[a], corners[stops[(i + 1) % len(stops)]]
        t = np.clip((xyz - p) @ (q - p) / 6.76, 0, 1)
        off = np.abs(xyz - p - t[:, None] * (q - p)).max(axis=1)
        closer = off < best
        best, along = np.where(closer, off, best), np.where(closer, i + t, along)
    on = np.flatnonzero(best < 0.36)  # only these lights
    return along[on].astype(np.float32), on


def setup(cube):
    xyz, corners = cube.xyz.astype(np.float32), np.asarray(cube.corner_xyz)
    views = []
    x, y, z = xyz.T
    # front, back, both of them upside down, then the right and left sides
    for p in ((x, y, z), (-x, y, -z), (x, -y, -z), (-x, -y, z), (-z, y, x), (z, y, -x)):
        p = np.stack(p, axis=1)
        x, y, z = p.T
        front = z > 0.93
        side = np.where(np.abs(x) > 0.93, np.sign(x), 0)
        # along the sill, then on down the posts: -3.9 to 3.9
        frame = np.where(side != 0, side * (1.3 + np.clip(1.3 - y, 0, 2.6)), x)
        frame = np.where(y > 0.93, x, frame)
        far = (z < -0.93) & (y < -0.93)
        window = front & ((y > 0.93) | (side != 0))
        at = np.flatnonzero(window)
        views.append({"at": at, "wx": x[at], "wz": z[at], "wu": frame[at].astype(np.float32), "top": (y > 0.93)[at], "x": x, "y": y, "z": z, "sill": front & (y > 1.2), "wide": front & (y > 0.93),
                      "far": far,
                      "gold": _path(p, corners, WINDOW), "silver": _path(p, corners, LONG_WAY),
                      "jamb": front & (side != 0) & (np.abs(x) > 1.2) & (z > 1.2)})
    x, y, z = xyz.T
    post = (np.abs(x) > 0.93) & (np.abs(z) > 0.93)
    floor = (y < -0.93) & ((z > 0.93) | (x > 0.93))
    left, near, right = post & (x < 0) & (z > 0), post & (x > 0) & (z > 0), post & (x > 0) & (z < 0)
    thrown = (((near | left | floor) & ~right, right & (y > -0.93)), ((near | right | floor) & ~left, left & (y > -0.93)))
    return {"low": Impact(1.35, 0.3, 4.0, 12.0), "open": 99.0, "began": 0.0, "thrown": thrown, "face": 0,
            "hero": Hero("stab", 300, 1800), "score": Score(), "at": Place(cube), "views": views,
            "pace": 4.0, "x": 0.0, "rings": [], "echo": [], "big": 0.0, "want": 0.0, "rest": 99.0, "times": 0, "race": 0.0, "meet": 0.0,
            "swell": 0.0, "view": 0, "late": 0.0}


def _full(f, s, v, beats):
    """How much of the drop's look is due, 0 or 1, and True on the frame it lands. All from the sound."""
    low = v["low"]
    if f.discontinuity:
        low.clear()
        v["times"], v["open"] = 0, 99.0
    low.hear(f.audio.wave, f.dt, s.span)
    if low.clock < 4:
        v["began"] = low.full
    # The beat first coming in after a thin intro isn't a drop
    lands = low.hit and (low.clock > 48 or v["began"] > 0.35 * low.full)
    v["times"] += lands
    v["open"] = 0.0 if lands else v["open"] + beats
    long = s.storm > 0.55 and s.opened >= 200 and s.scene % 6 < 4  # nobody heard a drop, but it's been going for ages
    return float(v["open"] < 16 or v["times"] > 0 and low.heavy > 0.5 or long), lands


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["rings"], v["echo"] = [], []
    want, lands = _full(f, s, v, beats)
    v["big"] += (want - v["big"]) * (1 - exp(-beats / (0.1 if want > v["big"] else 2.0)))
    big, waiting = v["big"], s.calm > 6
    v["swell"] += (h.level - v["swell"]) * (1 - exp(-beats / (0.1 if h.level > v["swell"] else 0.5)))

    # --- pacing: eight beats across, with a wait at each end. In a breakdown it stops in the middle
    v["pace"] = (v["pace"] + beats) % 16
    leg = min(1.0, v["pace"] % 8 / 6)
    goal = (2 * leg * leg * (3 - 2 * leg) - 1) * (1 if v["pace"] < 8 else -1) * 1.12
    goal = 0.10 * np.sin(v["pace"] * np.pi / 4) if waiting else goal
    v["x"] += (goal - v["x"]) * (1 - exp(-beats / (2.0 if waiting else 0.12)))

    if lands or f.pad["answer"].pressed:
        v["race"], v["meet"], v["rings"], v["echo"] = 0.0, 0.0, [], []
        v["big"] = big = 1.0
    was, v["race"] = v["race"], v["race"] + beats
    # Gold is on the sill at beats 0, 4, 8... and silver at 4, 12, 20: together every eight
    if big > 0.3 and int((was + 4) // 8) != int((v["race"] + 4) // 8):
        v["meet"] = 1.0
        v["rings"] = v["rings"][-2:] + [[0.0, 0.0, 1]]
    v["meet"] *= exp(-beats / 1.1)
    # Every eight bars, just after a meeting, the window swings round to the other side
    if (v["race"] - 5) // 32 != (was - 5) // 32 and v["race"] > 32 and big > 0.5:
        v["view"] = 1 - v["view"]
    if big < 0.05:
        v["view"] = 0
    if big < 0.05 and not waiting:
        v["face"] = (ear.beats // 32) % 4
    shown = [(v["views"][v["view"] if big > 0.3 else (0, 4, 1, 5)[v["face"]]], 1.0)]
    if v["times"] >= 2 and big > 0.05:
        shown.append((v["views"][3 - v["view"]], 0.85))

    # --- ripples on the sill: one for each note, from wherever the bead is
    v["late"] += beats
    if (h.note and v["late"] > (0.9 if big < 0.5 else 1.9)) or f.pad["call"].pressed:
        v["late"] = 0.0
        v["rings"] = v["rings"][-2:] + [[0.0, v["x"] * (1 - big), 0]]
        if waiting:
            v["echo"] = v["echo"][-3:] + [-1.0]
    for ring in v["rings"]:
        ring[0] += beats * 1.15
    v["rings"] = [ring for ring in v["rings"] if ring[0] < 4.2]
    v["echo"] = [e + beats * 0.6 for e in v["echo"] if e < 1.5]

    quiet = v["low"].hush * (1 - big)  # the last beats before a drop: the sill goes out
    for w, share in shown:
        # The sill: a thin line, brighter near the bead, dark where it's about to walk
        near = np.exp(-np.abs(w["x"] - v["x"]) * 1.6) * (1 - big)
        dim = (0.16 + 0.10 * ear.thump) if waiting else 0.30 + 0.12 * ear.thump
        rgb += (w["sill"] * (dim + 0.30 * near) * k["sill"] * share * (1 - quiet))[:, None] * c["sill"]
        # The sides of the window come down as the song opens up
        opened = min(1.0, s.opened / 96) if not waiting else 1.0
        jamb = w["jamb"] * (w["y"] > 1.3 - 2.6 * opened) * (0.16 + 0.10 * ear.rumble)
        rgb += (jamb * k["sill"] * share * (1 - quiet))[:, None] * c["sill"]
    front = shown[0][0]
    # The kick is a footstep under the bead: a short blue shadow on the bottom rail
    step = (front["z"] > 1.2) & (front["y"] < -1.0) & (np.abs(front["x"] - v["x"]) < 0.30)
    rgb += (step * (0.75 * ear.thump * (1 - big) * (not waiting)))[:, None] * c["sill"]
    rgb *= s.light

    # The window thrown open: amber on two posts and the floor, moonlight on the third, all at once
    if v["open"] < 24 or v["times"] and big > 0.05:
        wide = float(np.clip((24 - v["open"]) / 10, 0, 1)) * (0.72 + 0.45 * exp(-v["open"] / 1.5) + 0.10 * ear.thump)
        wide = max(wide, big * (0.10 + 0.30 * ear.thump))  # and it stays open, flickering with the kick
        amber, moon = v["thrown"][(v["times"] + 1) % 2]
        rgb *= (1 - 0.9 * min(1.0, wide) * (amber | moon))[:, None]
        rgb += (amber * wide)[:, None] * c["gold"]
        rgb += (moon * wide)[:, None] * c["silver"]

    show = s.hero_light * (1 - 0.5 * quiet)
    for w, share in shown:
        for age, x0, both in v["rings"]:
            gap = np.abs(np.abs(w["wu"] - x0) - age)
            ring = np.clip(1.5 - gap / 0.075, 0, 1) * min(1.0, 1.25 - age / 3.6)
            ring = np.where(w["top"], ring, ring * (1.0 if both else 0.25 + 0.5 * opened))
            if big > 0.5 and not both:
                ring = ring * 0.6
            tint = c["silver"] if both else c["gold"]
            rgb[w["at"]] += (ring * k["ripples"] * show * share * 0.75)[:, None] * tint
        if v["meet"] > 0.03 and big > 0.1:  # sharing the sill
            wide = 1.3 * (1 - exp(-3 * (1 - v["meet"]))) + 0.15
            flare = w["top"] * (np.abs(w["wx"]) < wide) * v["meet"]
            rgb[w["at"]] += (flare * big * share)[:, None] * np.where((w["wx"] * (w["wz"] - 1.15) > 0)[:, None], c["gold"], c["silver"])

    # --- the answer, heard far off while it waits
    for e in v["echo"]:
        if e > 0:
            faint = front["far"] * np.clip(1.5 - np.abs(np.abs(front["x"]) - e) / 0.08, 0, 1) * (1 - e / 1.5)
            rgb += (faint * show * 0.45)[:, None] * c["silver"]

    # --- the beads
    if big < 0.95:
        gap = np.abs(front["x"] - v["x"])
        size = (0.10 + 0.09 * v["swell"] + 0.05 * waiting * np.sin(np.pi * v["pace"] / 4) ** 2) * f.size
        bead = front["wide"] * np.clip(1.6 - gap / size, 0, 1)
        rgb += (bead * (1 - big) * show * (0.6 + 0.6 * v["swell"]))[:, None] * c["gold"]
    if big > 0.03:
        laps = ((0.5 + v["race"], 4, "gold"), (0.5 + 0.75 * v["race"], 6, "silver"))
        for w, share in shown:
            for head, lap, name in laps:
                along, on = w[name]
                behind = (head - along) % lap
                tail = np.clip(1 - behind / (1.35 * k["trail"] * (0.55 + 0.45 * v["swell"])), 0, 1)
                front_ = np.minimum(behind, lap - behind)
                bead = np.clip(1.6 - front_ / (0.075 * f.size * (1 + 0.5 * ear.thump)), 0, 1)
                light = np.maximum(bead, 0.62 * tail * tail)
                rgb[on] += (light * big * show * share * (0.75 + 0.35 * v["swell"]))[:, None] * c[name]
                rgb[on] += (bead * big * show * share * 0.3)[:, None] * c["silver"]
    f.light("answer", c["silver"], 0.3 + 0.7 * big)
    f.light("call", c["gold"], 0.3 + 0.7 * v["swell"])
