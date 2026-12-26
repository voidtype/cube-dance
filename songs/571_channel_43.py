"""An old television that has lost its vertical hold. Coarse magenta and cyan bars roll up the cube on a slant, with
a fat black gap going by, and each kick is a thump on the side of the set that nearly steadies them. The riff tears
the picture: a white band with one magenta and one cyan edge, tipped a new way by every note. Before the drop the
picture folds up into one white line along the front top edge, the line shrinks to a dot, and the drop bursts out of
that dot into a set that's tuned in at last, where each note of the riff changes the channel. In the second drop two
stations fight for the screen, one from each side, and the border between them is pushed about by the bass.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Channel 43 - Extended Mix", "artist": "deadmau5/Wolfgang Gartner", "bpm": 128.01, "seconds": 482}
SWATCHES = {"magenta": "#ff0a8c", "cyan": "#00c8ff", "white": "#f4f6ff", "tube": "#1a1260"}


def channels(x, y, z):
    """Eight stations as big pictures, each 0 dark, 1 magenta, 2 cyan or 3 white. More than half is always dark."""
    n = len(x)
    out = np.zeros((8, n), np.int8)

    def put(k, where, what):
        out[k][where] = what

    bars = np.floor((x + 1.0001) * 3.5).astype(int)  # upright colour bars
    put(0, (bars == 0) & (z > -0.5), 2), put(0, bars == 3, 3), put(0, (bars == 6) & (z < 0.5), 1)
    ring = np.hypot(x, y)  # the test card's circle, seen from the front
    put(1, np.abs(ring - 1.12) < 0.09, 3), put(1, (np.abs(y) < 0.16), 1), put(1, (np.abs(x) < 0.16), 2)
    steps = np.floor((x + 1) * 2.5) - np.floor((y + 1) * 2.5)  # a staircase
    put(2, steps == 0, 1), put(2, steps == 1, 2)
    put(3, np.abs(x - y) < 0.24, 3), put(3, np.abs(x + y) < 0.24, 1)  # a cross
    big = (np.floor((x + 1) * 1.49) + np.floor((y + 1) * 1.49) + np.floor((z + 1) * 1.49)).astype(int)
    put(4, (big % 2 == 0) & (z > 0.2), 2)  # big checks
    front = z > -0.5
    put(5, front & (y > 0.9) & (x < 0.1), 1), put(5, front & (y < -0.9) & (x > -0.1), 2)  # a split screen
    put(5, front & (x < -0.9) & (y > 0), 1), put(5, front & (x > 0.9) & (y < 0), 2)
    slope = np.floor((x + y + z + 3) * 1.6).astype(int)  # wide stripes
    put(6, slope % 5 == 1, 1), put(6, slope % 5 == 3, 3)
    put(7, (np.abs(x) > 0.55) & (np.abs(y) > 0.55) & (z > 0), 3)  # four brackets, and a rail behind
    put(7, (y < -0.9) & (z < -0.9), 1)
    return out


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    column = np.floor((x - 0.3 * z + 1.3) * 2.3).astype(int)
    line = np.hypot(y - 1, z - 1)  # how far from the front top edge, where the picture folds away
    return {"hero": Hero("stab", 380, 1300), "score": Score(), "at": at, "x": x, "y": y, "z": z, "column": column,
            "cards": channels(x, y, z), "line": line, "reach": np.hypot(np.abs(x), 0.9 * line), "roll": 0.0, "slant": 0.4,
            "kick": 0.0, "tear": 0.0, "tilt": 0.5, "high": 0.0, "count": 0, "card": 0, "other": 3, "turned": 9.0, "edge": 0.0,
            "snow": 0.0}


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, at = v["x"], v["y"], v["z"], v["at"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["tear"], v["turned"] = 0.0, 9.0
    v["kick"] = max(ear.thump, v["kick"] * np.exp(-beats / 0.45))
    v["turned"] += beats
    v["tear"] *= np.exp(-beats / 0.4)
    palette = np.stack((np.zeros(3, np.float32), c["magenta"], c["cyan"], c["white"]))
    second = s.drops >= 2
    if s.drop:
        v["card"], v["other"], v["turned"] = 0, 3, 0.0
    if h.note:
        v["count"] += 1
        v["tear"], v["high"] = 1.0, 1.5 * h.pitch - 0.75
        v["tilt"] = (0.55, -0.35, 0.2, -0.6, 0.4)[v["count"] % 5]
        if v["turned"] > 0.7:  # change the channel, one side at a time when there are two
            if second and v["count"] % 2:
                v["other"] = (v["other"] + 3) % 8
            else:
                v["card"] = (v["card"] + 1) % 8
            v["turned"] = 0.0
            if s.storm > 0.6 and s.drops and s.scene % 3 != 1:
                v["tear"] = 0.0  # the change of channel is the note

    tuned = s.storm > 0.6 and s.drops > 0
    scene = s.scene % 3 if tuned else -1
    grey = np.zeros(at.n, np.float32)  # white, laid over the top
    if scene in (0, 2):
        # Tuned in. In the third scene the hold starts to go again and the picture hops
        cards = v["cards"]
        shown = cards[v["card"]]
        if second:
            v["edge"] += (0.75 * np.sin(np.pi * s.since / 16) + 0.35 * (v["kick"] - 0.5) - v["edge"]) * (1 - np.exp(-beats / 0.3))
            split = x + 0.35 * y - v["edge"]
            theirs = cards[v["other"]]
            shown = np.where(split > 0, np.where(theirs == 1, 2, np.where(theirs == 2, 1, theirs)), shown)
            grey += skin(split, 0.09)
        out = palette[shown] * (0.62 + 0.38 * v["kick"])
        if scene == 2:
            gone = np.abs((y * 0.5 + 0.5 + s.since / 8) % 1.0 - 0.5) < 0.17
            out *= ~gone[:, None]
        rgb += out
        # The zap: a white line drops down the screen as the channel changes
        if v["turned"] < 0.8:
            grey += inside(np.abs(y - (1.1 - 2.8 * v["turned"])) - 0.06) * 0.9
    else:
        # No hold. The picture rolls up, slower and straighter for a moment after each kick
        fast = 0.22 if scene == 1 else 0.10 + 0.07 * s.drive
        v["roll"] = (v["roll"] + beats * fast * (1 - 0.85 * v["kick"])) % 290.0
        lean = 0.42 * (1 - 0.8 * v["kick"]) + 0.05
        v["slant"] += (lean - v["slant"]) * (1 - np.exp(-beats / 0.15))
        if scene == 1:  # now it's the other hold that's gone, and the bars go round the set
            u = (at.around * 3 + 0.25 * y * v["slant"] - v["roll"]) % 1.45
        else:
            u = ((y + v["slant"] * (x + 0.4 * z)) * 0.5 + 0.5 - v["roll"]) % 1.45
        row = np.floor(u * 7.5).astype(int)
        shown = u < 1  # after that comes the black gap
        quiet = s.calm > 4
        act = 0 if quiet else min(3, s.opened // 32) if not s.drops else 3
        if act == 0:
            shown &= row == 2
        elif act == 1:
            shown &= (row == 1) | (row == 4)
        elif act == 2:
            shown &= (row % 2 == 0) | ((v["column"] % 3 == 0) & (row == 3))
        else:
            shown &= (2 * row + 3 * v["column"]) % 7 < 2
        ink = 1 + (row + (v["column"] if act == 3 else 1)) % 2 if act != 0 else np.full(at.n, 1)
        glow = alive * (0.55 + 0.45 * v["kick"]) if not quiet else alive * 0.7
        rgb += palette[np.where(shown, ink, 0)] * glow
        if quiet:  # a ghost of another station, and a little snow
            ghost = np.abs(u - 0.72) < 0.05
            rgb += ghost[:, None] * c["cyan"] * 0.6 * alive
            v["snow"] = (v["snow"] + beats * 0.5) % 1.0
            rgb += ((at.grain + v["snow"]) % 1.0 < 0.03)[:, None] * c["white"] * 0.5 * alive
        # A thump on the side of the set
        if v["kick"] > 0.05 and not quiet:
            hand = np.hypot(y + 0.1, z - 0.9) + 2 * (1 - x)
            rgb += (inside(hand - 0.30 * v["kick"]) * v["kick"])[:, None] * c["white"]

    # The riff tears a band out of the picture
    if v["tear"] > 0.04:
        power = v["tear"] * (0.45 if scene in (0, 2) else 1.0)
        off = y - v["high"] - v["tilt"] * (0.4 + 0.6 * v["tear"]) * (x + 0.5 * z)
        half = 0.04 + 0.05 * v["tear"]
        band = inside(np.abs(off) - half) * power
        rgb *= (1 - 0.9 * inside(np.abs(off) - 0.26) * power)[:, None]
        rgb += (inside(np.abs(off - half - 0.06) - 0.05) * power)[:, None] * c["magenta"]
        rgb += (inside(np.abs(off + half + 0.06) - 0.05) * power)[:, None] * c["cyan"]
        grey += band
    rgb += np.minimum(grey, 1)[:, None] * c["white"]
    rgb *= s.light

    # The set is switched off: picture to line, line to dot. It opens again the same way, all at once
    going = max(np.clip((6 - s.togo) / 3.5, 0, 1), 1 - s.light)
    if s.since < 3:
        going = 0.0
    if going > 0.01:
        left = 3.0 * (1 - going) ** 1.5
        rgb *= inside(v["line"] - left)[:, None]
        wide = 1.15 if s.togo > 90 else np.clip(0.06 + (s.togo - 0.6) * 0.6, 0.06, 1.15)
        white = inside(v["line"] - 0.14) * inside(np.abs(x) - wide) * min(1.0, 2 * going)
        rgb *= (1 - white)[:, None]
        rgb += white[:, None] * c["white"]
    if s.since < 2.2:
        open_ = 0.55 + 2.6 * s.since ** 0.8
        rgb *= inside(v["reach"] - open_)[:, None]
        rgb += (inside(np.abs(v["reach"] - open_) - 0.10) * (1 - s.since / 2.4))[:, None] * c["white"]
        rgb += (inside(v["line"] - 0.16) * max(0.0, 1 - s.since / 1.5))[:, None] * c["white"]
    np.minimum(rgb, 1, out=rgb)
