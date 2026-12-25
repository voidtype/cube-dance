"""Silk in wind. A dancer nobody sees, only her scarf: one ribbon of peach satin that never stops
gliding round the frame, choosing its way at every corner. It has two sides, peach and plum, so as it
twists the folds roll from one to the other along the four sides of the truss.

The voice makes the silk catch the light: each phrase sends a pearl fold from the scarf's head to its
tail while the rest dims. The snare makes her turn, so the scarf twists over and darts forward. Her
heels land on the floor square in deep wine. The intro is one short scrap of silk in the dark.
In a breakdown she lets go, and a sheet of dusk-blue silk with a peach hem sinks through the cube and
billows up again with the voice. The drop is the cloth cracked like a whip: it bursts from
one corner, runs down every way there is and is gathered into the far corner, and the scarf flies on
from there. From the second drop it's cracked from two corners at once, and a jade scarf mirrors
the peach one from the far side of the cube. In between, the scarf becomes a skirt: a tilted hem wheeling through the frame.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "She Moves", "artist": "Zero T/KILLSWSH", "bpm": 174, "seconds": 340}
SWATCHES = {"peach": "#ff8a4c", "pearl": "#fff0d8", "plum": "#7a0838", "wine": "#b00a2c",
            "dusk": "#3a3ce0", "jade": "#14c890"}
KNOBS = {"wind": Knob(1.0, 0.3, 2.0), "length": Knob(1.0, 0.4, 1.6)}
PADS = {"crack": Pad("fire", "pearl"), "let go": Pad("hold", "dusk")}


class Scarf:
    """A ribbon threaded along the frame. ``head`` is how many edges it has travelled."""

    def __init__(self, cube, start):
        self.cube, self.rng = cube, cube.rng
        self.begin(start)

    def begin(self, corner):
        self.head, self.legs, self.next = 0.9, [], (corner, 0)
        self.grown = 0.9  # it pays out of the corner it starts in

    def move(self, step, length):
        self.head += step
        self.grown = min(self.grown + 1.6 * step, max(length, self.grown - step))
        while len(self.legs) == 0 or self.head > self.legs[-1][2] + 1:
            at, came = self.next
            used = {frozenset(leg[:2]) for leg in self.legs[-6:]}
            ways = [at ^ d for d in (4, 2, 1) if at ^ d != came or not self.legs]
            fresh = [w for w in ways if frozenset((at, w)) not in used] or ways
            to = int(fresh[int(self.rng.integers(len(fresh)))])
            self.legs.append((at, to, float(len(self.legs) and self.legs[-1][2] + 1)))
            self.next = (to, at)
        self.legs = self.legs[-7:]


def setup(cube):
    at = Place(cube)
    # Which side of its truss edge each light is on, as an angle round the edge
    xyz, half = np.asarray(cube.xyz), np.abs(cube.corner_xyz).max()
    axis = (np.abs(np.abs(xyz) - half)).argmax(axis=1)
    b, c = (axis + 1) % 3, (axis + 2) % 3
    i = np.arange(cube.n)
    mid = np.median(np.abs(xyz[cube.edges])[np.abs(np.abs(xyz[cube.edges]) - half) < 0.3])
    side = np.arctan2(np.abs(xyz[i, b]) - mid, np.abs(xyz[i, c]) - mid)
    path = np.stack([np.abs(xyz - k).sum(axis=1) for k in cube.corner_xyz], 1) / (2 * half)
    floor = [np.flatnonzero((np.linalg.norm(xyz - p, axis=1) < 0.42))
             for p in np.array([(1, -1, 1), (0, -1, 1), (-1, -1, 1), (-1, -1, 0), (-1, -1, -1), (0, -1, -1),
                                (1, -1, -1), (1, -1, 0)]) * half]
    return {"hero": Hero("voice", 300, 900), "score": Score(), "at": at, "side": side.astype(np.float32),
            "path": path.astype(np.float32), "floor": floor, "scarf one": Scarf(cube, 5),
            "wind": 0.0, "turn": 0.0, "turning": 0.0, "dart": 0.0, "pearls": [], "crack": 99.0, "from": 0,
            "both": False, "twirl": 0.0, "sheet": 0.6, "lift": 0.0, "step": 0, "heels": np.zeros(8),
            "scarf": 1.0, "pair": 0.0, "skirt": 0.0, "sail": 0.0, "scene": 0, "born": False}


def satin(s, c, along, side, face):
    """The cloth: folds roll along it, showing its face, then its lining. Gives (lights, 3)."""
    fold = 2.4 * np.sin(4.6 * along - 1.7 * s["wind"]) + 1.1 * np.sin(8.3 * along + 1.1 * s["wind"]) + s["turn"]
    toward = np.cos(side - fold)
    crease = 0.5 + 0.5 * np.square(np.sin(3.9 * along - 1.1 * s["wind"] + 0.5 * side))
    out = c[face] * (np.clip(toward * 7 + 2.6, 0, 1) * crease)[:, None]
    out += c["plum"] * (np.clip(-2.8 - toward * 7, 0, 1) * (0.4 + 0.6 * crease))[:, None]
    out += c["pearl"] * (np.clip(toward, 0, 1) ** 6 * crease**3 * 0.45)[:, None]
    return out


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["pearls"].clear()
        st["crack"], st["dart"] = 99.0, 0.0
    alive = min(1.0, 3 * f.energy)
    one = st["scarf one"]

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- where we are ------------------------------------------------------------
    adrift = f.pad["let go"].held or s.calm > 10 and s.since > 20
    raging = s.storm > 0.45 and not adrift
    scene = (s.scene + (s.drops > 1)) % 4 if raging else 0  # scarf, skirt, pair, skirt and scarf
    late = s.drops > 1
    ease("sail", float(adrift), 0.3 if f.pad["let go"].held else 5 if adrift else 1.5)
    ease("skirt", float(scene in (1, 3)), 1.5)
    ease("pair", float(raging and (scene == 2 or late and scene == 0)), 1.5)
    ease("scarf", float(not adrift and scene != 1), 1.5)
    if s.drop or f.pad["crack"].pressed:
        st["crack"], st["from"], st["both"], st["born"] = 0.0, one.next[0], late, True
        st["sail"], st["scarf"], st["skirt"], st["pair"] = 0.0, 1.0, 0.0, float(late)
        one.begin(st["from"] ^ 7)  # the far corner gathers the cloth and she goes on from there
    if raging and s.scene != st["scene"] and st["crack"] > 20 and s.since > 20:
        st["crack"], st["from"], st["both"], st["born"] = 0.0, one.next[0], late, False  # each new dance starts with one
    st["scene"] = s.scene
    st["crack"] += beats

    # --- how she moves -------------------------------------------------------------
    st["wind"] += beats * k["wind"] * (0.55 + 0.6 * s.drive)
    if ear.snap and s.drive > 0.4:
        st["turning"] += np.pi * 0.8
        st["dart"] = 1.0
    turned = st["turning"] * (1 - np.exp(-beats / 0.5))
    st["turning"] -= turned
    st["turn"] = (st["turn"] + turned) % (4 * np.pi)
    st["dart"] *= np.exp(-beats / 0.6)
    pace = (0.17 + 0.16 * s.drive + 0.10 * s.storm + 0.40 * st["dart"]) * k["wind"]
    # A long train off the drop, then she reels it in so there's dark round her until the next one
    trail = 2.2 + 1.3 * np.exp(-max(0.0, s.since - 12) / 6) - 0.4 * st["pair"] - 0.5 * st["skirt"] + 0.9 * (1 - s.storm)
    long = k["length"] * (1.3 + 0.5 * min(3, s.opened // 32) if not s.drops else trail)
    waiting = st["born"] and st["crack"] < 2.6
    if not waiting:
        one.move(beats * pace, long)

    # --- her heels on the floor, two steps on and one back ----------------------------
    st["heels"] *= np.exp(-beats / 0.8)
    if ear.beat and s.drive > 0.4 and ear.beats % 2 == 0:
        st["step"] += (3, 3, -1)[ear.beats // 2 % 3]
        st["heels"][st["step"] % 8] = 1.0
    for place, hit in zip(st["floor"], st["heels"]):
        if hit > 0.03:
            rgb[place] += c["wine"] * (hit * alive * 0.9)

    # --- let go: a sheet of silk in the air ----------------------------------------------
    if h.note:
        st["lift"] = 1.0
    if f.pad["let go"].pressed:
        st["sheet"] = 0.6  # thrown up again, even if it was already falling
    st["lift"] *= np.exp(-beats / 3)
    st["sheet"] = np.clip(st["sheet"] + beats * (0.11 * st["lift"] - 0.035), -0.6, 0.6)
    if st["sail"] > 0.01:
        w = 0.5 * st["wind"]
        billow = (st["sheet"] + 0.26 * np.sin(1.9 * g.x + 1.6 * w) * np.cos(1.3 * g.z - w)
                  + 0.16 * np.sin(2.7 * g.z + 1.3 * g.x + 2.1 * w))
        under = billow - g.y  # how far below the cloth's top
        hem = np.clip(1.6 - np.abs(under) / 0.06, 0, 1)
        cloth = (under > 0) * np.clip(1 - under / 0.8, 0, 1)
        pleat = 0.25 + 0.75 * np.square(np.sin(9 * g.around * 6.283 / 2 + 2 * under + w))
        if f.pad["let go"].held:  # held taut: no pleats, a broad hem
            pleat, hem = 1.0, np.clip(3.2 - np.abs(under) / 0.06, 0, 1)
        amount = st["sail"] * alive
        rgb += c["dusk"] * (cloth * pleat * amount * 1.1)[:, None]
        rgb += (c["peach"] + (c["pearl"] - c["peach"]) * h.shine) * (hem * amount * (0.9 + 0.4 * h.level))[:, None]

    # --- the skirt: one tilted hem, wheeling ------------------------------------------------
    st["twirl"] += beats * (0.32 + 0.5 * st["dart"]) * k["wind"] * (-1 if late else 1)
    if st["skirt"] > 0.01:
        a = st["twirl"]
        away = g.around * 2 * np.pi
        plane = 0.85 * (g.x * np.cos(a) + g.z * np.sin(a)) + 0.13 * np.sin(5 * away - 2.2 * a)
        under = plane - g.y
        band = (under > -0.02) * (under < 0.5)
        look = satin(st, c, 3 * g.around + 2 * under, st["side"], "peach")
        rgb += look * (band * st["skirt"] * alive * 1.4)[:, None]
        rgb += c["pearl"] * (np.clip(1.6 - np.abs(under - 0.48) / 0.035, 0, 1) * st["skirt"] * alive
                             * (0.45 + 0.6 * h.level))[:, None]

    # --- the scarves, and the pearl the voice runs through them --------------------------------
    if h.note and (not st["pearls"] or st["pearls"][-1] > 0.7):
        st["pearls"] = st["pearls"][-3:] + [0.0]
    st["pearls"] = [p + beats * 0.75 for p in st["pearls"] if p < 4]
    rgb *= s.light
    # Her partner, the jade one, mirrors every step from the far side of the cube
    for across, face, amount in ((0, "peach", st["scarf"]), (7, "jade", st["pair"])):
        amount = amount * alive * s.hero_light
        if amount < 0.01 or waiting:
            continue
        silk = np.zeros_like(rgb)
        for start, end, begun in one.legs:
            idx, along = f.cube.route(start ^ across, end ^ across)
            behind = one.head - begun - along
            tail = one.grown - 0.35 * g.lane[idx]  # cut on the bias
            on = (behind > 0) & (behind < tail)
            if not on.any():
                continue
            idx, behind = idx[on], behind[on]
            # The folds stay in the wind while the cloth slides through them
            look = satin(st, c, behind, st["side"][idx], face) * (0.95 - 0.35 * h.shine)
            pearl = np.clip(1.6 - behind / 0.06, 0, 1) * 0.6
            for p in st["pearls"]:
                pearl = np.maximum(pearl, np.clip(1.5 - 1.5 * np.abs(behind - p) / 0.24, 0, 1))
            look += (c["pearl"] - look) * pearl[:, None]
            silk[idx] = np.maximum(silk[idx], look)
        rgb += silk * amount

    # --- the crack: out of one corner, down every way, into the far one ----------------------------
    if st["crack"] < 4.6:
        front = 0.25 + 1.15 * st["crack"]
        for corner, face in ((st["from"], "peach"), (st["from"] ^ 7, "jade"))[: 1 + st["both"]]:
            behind = front - st["path"][:, corner]
            on = np.flatnonzero((behind > 0) & (behind < 2.0 - 0.4 * g.lane))
            look = satin(st, c, 1.4 * behind[on], st["side"][on], face) * 1.1
            lip = np.clip(1.6 - behind[on] / 0.12, 0, 1)[:, None]
            rgb[on] = np.maximum(rgb[on], look + (c["pearl"] * 1.2 - look) * lip)
    f.light("crack", c["pearl"], 0.2 + 0.8 * s.storm)
