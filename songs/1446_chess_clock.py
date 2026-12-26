"""A chess clock, two round faces side by side: the left one is white on black, the right one black on
white, and only one hand may move at a time. Every snare punches a plunger, a white bar slams across the
roof rails and the turn changes sides. The singer runs along the thin rails between the two faces, out
from whoever's turn it is. At the drop both red flags fall together and the faces trade colours in
half-beat slices, each always the other's negative. Then a blitz with a full sweep every move, then the
board itself, chequered in solid blocks, then slices grinding against each other. The second drop starts
on the board. Black, white, and one red: the flags, and the red hand that jumps on every note.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Black or White (feat. Tasha Baxter) - IMANU/Signal Remix",
        "artist": "Camo & Krooked/Tasha Baxter/IMANU/Signal", "bpm": 175, "seconds": 387}
SWATCHES = {"white": "#f4f6ff", "flag": "#ff0a18"}
KNOBS = {"slices": Knob(6, 3, 10), "red": Knob(1.0, 0, 1.4)}
PADS = {"flags": Pad("fire", "flag"), "punch": Pad("fire", "white")}


class Weight:
    """Hears the full beat come back after a lighter stretch, in songs whose big parts aren't marked."""

    def __init__(self):
        self.heavy, self.light_for, self.since, self.count, self.full = False, 0.0, 999.0, 0, 0.0

    def follow(self, f, s):
        ear, beats = s.ear, f.dt / s.span
        if f.discontinuity:
            self.__init__()
        self.since += beats
        self.light_for = self.light_for + beats if ear.drive < 0.6 else 0.0 if ear.drive > 0.72 and self.heavy else self.light_for
        back = not self.heavy and self.light_for > 8 and ear.drive > 0.72 and ear.beat and s.togo > 8
        if self.heavy and self.since > 28 and (self.light_for > 6 or f.track and f.track.phrase and f.track.phrase.kind == "down"):
            self.heavy = False
        self.full = self.full + beats if ear.drive > 0.9 and f.energy > 0.3 else 0.0
        # Without a deck, or cued into the middle of a loud part, only the weight can say so
        phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
        here = not self.heavy and self.full > 128 and ear.beat and not phrase
        fired = s.drop or back or here
        if fired:
            self.heavy, self.light_for, self.since = True, 0.0, 0.0
            self.count += 1
        return fired


def setup(cube):
    g = Place(cube)
    clock = (np.arctan2(g.z, g.y) / (2 * np.pi)) % 1.0  # 0 at twelve
    left, right = g.x < -0.72, g.x > 0.72
    rail = ~left & ~right
    cells = np.floor((cube.xyz + 1.35) / 0.68).astype(int)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "weight": Weight(), "at": g,
            "clock": (clock, 1.0 - clock),  # each face reads clockwise seen from its own outside
            "face": (left, right), "rail": rail, "roof": rail & (g.y > 0), "floor": rail & (g.y <= 0),
            "tick": np.abs((clock * 12 + 0.5) % 1.0 - 0.5) < 0.055, "check": cells.sum(axis=1) % 2 == 0,
            "layer": cells, "hand": [0.0, 0.0], "aim": [0.08, 0.08], "turn": 0, "punch": 9.0, "rock": -1.0,
            "half": 0, "last": 0.0, "fall": 99.0, "red": 0.0, "redaim": 0.0, "moves": 0, "reach": 0.0, "sweep": 1.0}


def away(a, b):
    """How far apart two places on a dial are, up to half a turn."""
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, w = s.ear, st["weight"]
    beats = f.dt / s.span
    if w.follow(f, s) or f.pad["flags"].pressed:
        st["fall"], st["half"] = 0.0, 0
    if f.discontinuity:
        st["fall"], st["hand"], st["aim"] = 99.0, [0.0, 0.0], [0.08, 0.08]
    st["fall"] += beats
    st["punch"] += beats
    lum = np.zeros(g.n, np.float32)

    # Half beats, counted from the grid when there is one
    now = float(f.audio.beat) if f.audio.bpm else 0.0
    if ear.beat or (st["last"] < 0.5 <= now and ear.drive > 0.3):
        st["half"] += 1
    st["last"] = now
    half = st["half"]

    raging = w.heavy
    part = int(min(w.since, 900) // 32)
    scene = (part + (2 if w.count % 2 == 0 else 0)) % 4 if raging else -1
    calm = not raging and s.calm > 6

    # Whose turn is it? A snare hits the plunger. In the blitz every beat does.
    hit = ear.beat if scene == 1 else ear.snap and st["punch"] > (1.5 if raging or s.opened > 64 else 3.0)
    if hit or f.pad["punch"].pressed:
        st["turn"] ^= 1
        st["punch"], st["sweep"] = 0.0, 0.0
        st["moves"] += 1
    turn = st["turn"]
    st["sweep"] = min(1.0, st["sweep"] + beats * 1.15)
    if not calm and ear.beat or calm and h.note:  # only the player to move loses time
        st["aim"][turn] += 1 / 24
    if calm:
        st["aim"][turn] += beats / 64
    for k in (0, 1):
        st["hand"][k] += (st["aim"][k] - st["hand"][k]) * (1 - np.exp(-f.dt / 0.03))
    if h.note:
        st["redaim"] += 5 / 12
    st["red"] += (st["redaim"] - st["red"]) * (1 - np.exp(-f.dt / 0.035))
    st["rock"] += ((1.0 if turn else -1.0) - st["rock"]) * (1 - np.exp(-f.dt / 0.03))
    bang = np.exp(-st["punch"] / 0.7)
    n = int(round(f.knob["slices"]))

    if scene in (0, 3):
        # Slices. What one face shows, the other hides, and they trade every half beat.
        for k in (0, 1):
            dial = st["clock"][0]
            if scene == 0:
                slot = (dial * n + 0.5 * (half + k)) % 1.0
            else:  # grinding: each face turns against the other and bites on the beat
                way = 1 if k else -1
                slot = (dial * (n - 2) + way * (half // 2 + min(1.0, now * 3)) * 0.5 + 0.5 * k) % 1.0
            cut = 0.36 + 0.08 * ear.thump
            lum[st["face"][k] & (slot < cut)] = 0.72 + 0.28 * ear.thump
    elif scene == 1:
        # Blitz: one move is one full sweep of one hand, and the wedge behind it is what it cost
        for k in (0, 1):
            dial, face = st["clock"][k], st["face"][k]
            if k == turn:
                gone = (dial < st["sweep"]) & (dial > st["sweep"] - 0.5)
                left_ = (dial > st["sweep"]) & (dial < st["sweep"] + 0.5)
                lum[face & (gone if k == 0 else left_)] = 0.62
                lum[face & (away(dial, st["sweep"]) < 0.03)] = 1.0 if k == 0 else 0.0
            else:
                lum[face & st["tick"]] = 0.5
    elif scene == 2:
        # The board, in solid blocks. Two layers of it, moving like a rook: straight, one at a time.
        axis = (part // 4 + w.count) % 3
        row = half // 4 % 4
        layer = st["layer"][:, axis]
        near = (layer == row) | (layer == (row + 2) % 4)
        lum[near & (st["check"] ^ (half // 2 % 2 == 1))] = 0.78 + 0.22 * ear.thump
    else:
        # The game: the one to move is lit, the other waits as twelve ticks
        busy = 0.45 if calm else 0.62
        for k in (0, 1):
            dial, face, hand = st["clock"][k], st["face"][k], st["hand"][k] % 1.0
            mine = k == turn
            lum[face & st["tick"]] = 0.26 if mine else 0.18
            if mine and not calm and (s.opened > 32 or k == 1 or w.count):
                gone = (dial < hand) & (dial > hand - 0.42)
                left_ = (dial > hand) & (dial < hand + 0.42)
                lum[face & (gone if k == 0 else left_)] = busy * (0.55 + 0.45 * bang)
            if k == 0:
                lum[face & (away(dial, hand) < 0.026)] = 1.0 if mine else 0.4
            elif mine and not calm:
                lum[face & (away(dial, hand) < 0.034)] = 0.0
            else:
                gap = away(dial, hand)
                lum[face & (gap > 0.018) & (gap < 0.034)] = 0.9 if mine else 0.4

    # The plunger bar on the roof, thrown over to the side whose clock now runs
    if not calm and scene != 2:
        bar = st["roof"] & (np.abs(g.x - 0.42 * st["rock"]) < 0.30)
        lum[bar] = np.maximum(lum[bar], 0.30 + 0.70 * bang)
    rgb += c["white"] * lum[:, None]
    rgb *= s.light

    # The singer: a line from the running clock out along the rails, as far as the voice carries
    st["reach"] += (h.level * h.shine - st["reach"]) * (1 - np.exp(-f.dt / 0.07))
    if not raging and st["reach"] > 0.04:
        out = (g.x + 0.72) if turn == 0 else (0.72 - g.x)
        lane = st["floor"] if not calm else st["rail"]
        line = lane & (np.abs(g.y) > 0.9) & (out < 1.44 * min(1.0, 0.25 + st["reach"])) & (out > 0)
        rgb[line] = np.maximum(rgb[line], c["flag"] * ((0.25 + 0.75 * st["reach"]) * f.knob["red"] * s.hero_light))

    # The red hand, on both faces at once, and the flags waiting at twelve
    glow = f.knob["red"] * s.hero_light
    for k in (0, 1):
        dial, face = st["clock"][k], st["face"][k]
        if raging and scene != 2:
            on = face & (away(dial, st["red"]) < 0.045)
            rgb[on] = c["flag"] * min(1.0, glow * (0.55 + 0.45 * h.shine))
        elif not raging:
            on = face & (away(dial, 0.0) < 0.020)
            rgb[on] = c["flag"] * min(1.0, glow * (0.55 + 0.4 * bang))
    if scene == 2:  # the piece being moved: one red block walking the board's posts
        at = st["layer"][:, 1] == half // 2 % 4
        post = g.post & (g.quarter == st["moves"] % 4) & at
        rgb[post] = c["flag"] * min(1.0, glow)

    # Both flags fall: a red bar drops down each face, bounces once and lies there
    q = st["fall"]
    if q < 8:
        down = min(1.0, (q / 0.8) ** 2) if q < 0.8 else 1.0 - 0.22 * abs(np.sin((q - 0.8) * 2.6)) * np.exp(-(q - 0.8) * 1.3)
        y = 0.92 - 1.84 * down
        side = st["face"][0] | st["face"][1]
        above = side & (g.y > y + 0.10)
        if q < 0.8:
            rgb[side & ~above] *= 0.05  # nothing under them yet: the slices start where they've passed
        bar = side & (np.abs(g.y - y) < 0.10)
        rgb[bar] = c["flag"] * min(1.0, (8 - q) / 3)
    np.clip(rgb, 0, 1, out=rgb)
