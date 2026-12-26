"""A promise written in sand. One thin ochre line signs itself along the bottom of the cube, dipping
and rising like handwriting. The singing drives the pen, and each word leaves a pale stone on the
line. At the end of every phrase the wind comes along behind the pen, scrubs the line away grain by
grain and carries the loose sand up the posts. In a breakdown only the pen, its short line and sand
running down one post are left.

At the drop the line comes back burning white. It shoots both ways round the floor and climbs all four
posts as a ribbon winding round each one. Gusts still cross the cube, but where they pass the line only
reddens, then burns white again: it can't be rubbed out. The second drop signs it twice, with an ochre
line wound the other way, coming down from the top to meet the white one.
"""

from math import exp

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "8557186_Treaty_Filthy_Lucre_Remix_Remastered", "artist": "", "bpm": 121.16, "seconds": 411}
SWATCHES = {"ochre": "#d8660a", "earth": "#a31c04", "bone": "#fff0d8", "yellow": "#ffb22e"}
KNOBS = {"pen": Knob(1.0, 0.3, 1.6), "wind": Knob(1.0, 0.2, 1.8), "sand": Knob(1.0, 0, 1.5)}
PADS = {"gust": Pad("fire", "yellow"), "burn": Pad("hold", "bone")}
FLOOR = ((-1.3, -1.3), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3))


def _walk(x, z):
    """How far round the square each light is, 0 to 4, starting at the first floor corner."""
    side = np.stack((z + 1.3, 1.3 - x, 1.3 - z, x + 1.3)).argmin(axis=0)
    along = np.choose(side, (x + 1.3, z + 1.3, 1.3 - x, 1.3 - z)) / 2.6
    return ((side + np.clip(along, 0, 0.999)) % 4).astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    on_post = (np.abs(x) > 0.9) & (np.abs(z) > 0.9)
    walk = _walk(x, z)
    # where a light sits round its own post
    round_post = np.arctan2(np.abs(z) - 1.15, np.abs(x) - 1.15) * np.sign(x * z)
    outer = np.maximum(np.abs(x), np.abs(z)) > 1.2
    which = (np.arctan2(z, x) / (np.pi / 2) % 4).astype(int)
    # sand: five lights to a grain, so it can be seen from the back
    speck, lift, up = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32), (y + 1.33) / 2.66
    for part in cube.runs:
        for a in range(part.start, part.stop, 5):
            grain = slice(a, min(a + 5, part.stop))
            speck[grain], lift[grain] = cube.rng.random(), up[grain].mean()
    floor, posts = np.flatnonzero(y < -0.9), np.flatnonzero(on_post)
    return {"floor": floor, "posts": posts, "hero": Hero("voice", 260, 1200), "score": Score(), "at": Place(cube),
            "x": x, "y": y, "z": z, "up": (y + 1.33) / 2.66, "walk": walk, "post": on_post, "which": which,
            "turn": round_post, "outer": outer, "low": (y < -0.93) & outer, "high": (y > 0.93) & outer,
            "grain": cube.rng.random(cube.n).astype(np.float32), "speck": speck, "lift": lift,
            "ink": 0.0, "clock": 0.0, "from": 0.0, "way": 1, "stones": [], "fall": 0.0, "burn": 0.0,
            "climb": 9.0, "gust": 9.0, "gust_n": 0, "beads": [], "big": 0.0, "want": 0.0, "rest": 99.0, "times": 0, "twist": 0.0, "dust": 0.0,
            "bass": 0.0, "deep": 0.0, "full": 0.1, "hush": 0.0, "on": False, "for": 0.0, "blow": 2.0}


def _ribbon(v, wind, wide):
    """A stripe winding round every post, with hard sides."""
    gap = np.abs((v["turn"] - v["up"] * wind + np.pi) % TAU - np.pi)
    return np.clip((wide - gap) * 5 + 0.5, 0, 1) * v["post"]


def _weight(f, v, beats):
    """The bass goes missing for a bar or more, then comes back all at once: True on the kick it does."""
    wave, low = f.audio.wave, 0.0
    if wave is not None and len(wave) >= 64:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        low = float(np.sqrt(np.square((total[20:] - total[:-20]) / 20).mean()))
    v["bass"] += (low - v["bass"]) * (1 - exp(-beats / 0.15))
    v["deep"] += (low - v["deep"]) * (1 - exp(-beats / 3))
    v["full"] = max(v["deep"], v["full"] * exp(-beats / 900), 0.1)
    v["for"] += beats
    back = False
    if v["bass"] < 0.3 * v["full"]:
        v["hush"] += beats * (v["full"] > 0.15)
    elif v["bass"] > 0.6 * v["full"]:
        back, v["hush"] = v["hush"] > 2.8, 0.0
    if back:
        v["on"], v["for"] = True, 0.0
    elif v["on"] and 0.6 < v["for"] < 1.6 and v["bass"] < 0.35 * v["full"]:
        v["on"], v["blow"] = False, 0.25  # one lone hit: the line flared, and the wind had it
        v["times"] -= 1
    elif v["on"] and v["for"] > 2 and v["deep"] < 0.4 * v["full"]:
        v["on"], v["blow"] = False, 2.0
    return back


def _full(f, s, v, beats):
    """How much of the drop's look is due, 0 or 1, and True on the frame it lands."""
    back = _weight(f, v, beats)
    if f.track and f.track.phrase:
        want = float(s.storm > (0.6 if s.drops else 0.75))
    else:  # nothing but the sound to go by: four scenes of it, then two of the quieter look
        want = float(v["on"] and v["for"] // 32 % 6 < 4)
    v["rest"] += beats
    lands = back or (s.drop or want > v["want"]) and v["rest"] > 16
    want = max(want, float(back))
    v["want"] = want
    if want:
        v["rest"] = 0.0
    v["times"] += lands
    return want, lands


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["stones"], v["beads"], v["ink"], v["clock"] = [], [], 0.5, 0.0
        v.update(bass=0.0, deep=0.0, full=0.1, hush=0.0, on=False, want=0.0, rest=99.0)

    # --- how much of the burning line there is
    want, lands = _full(f, s, v, beats)
    want = max(want, float(f.pad["burn"].held))
    v["big"] += (want - v["big"]) * (1 - exp(-beats / (0.04 if want > v["big"] else v["blow"])))
    big = v["big"]
    if lands or f.pad["burn"].pressed:
        v["climb"], v["gust"], v["gust_n"], v["beads"] = 0.0, -8.0, 0, []
        v["burn"] = (v["from"] + v["way"] * v["ink"]) % 4
    v["climb"] += beats

    # --- the pen on the sand, before the drop
    calm = 1 - s.drive
    v["clock"] += beats
    if v["clock"] >= 32:  # a clean floor: sign again from the next corner, the other way round
        v["from"], v["way"] = (v["from"] + 1) % 4, -v["way"]
        v["clock"], v["ink"], v["stones"] = v["clock"] % 32, 0.5, []
    writing = v["clock"] < 24
    if writing:
        v["ink"] = min(3.7, v["ink"] + beats * k["pen"] * (0.04 + 0.22 * h.level))
    if h.note and writing and big < 0.5 and (not v["stones"] or v["ink"] - v["stones"][-1] > 0.16):
        v["stones"] = v["stones"][-15:] + [v["ink"]]
    fl, po = v["floor"], v["posts"]
    here = (v["walk"][fl] - v["from"]) * v["way"] % 4  # the floor lights only
    if big < 0.98:
        worn = (v["clock"] - 23.5) / 7.5 * (v["ink"] + 1.0) - 0.6 if v["clock"] > 23.5 else -1.0
        left = np.clip((here - worn - 0.8 * v["grain"][fl]) * 8, 0, 1)  # the wind takes it grain by grain
        hand = -1.12 + 0.15 * np.sin(here * 9.0) * np.cos(here * 3.7 + v["from"])  # loops of the writing
        drawn = v["low"][fl] * (here < v["ink"]) * left
        line = drawn * np.maximum(np.clip((0.13 - np.abs(v["y"][fl] - hand)) * 25, 0, 1), v["y"][fl] < -1.2)
        fresh = np.exp((here - v["ink"]) * 1.6)
        low = 1 - big
        behind = v["ink"] - here  # half an edge of wet ink stays behind the pen, whatever the wind does
        wet = v["low"][fl] * ((behind > 0) & (behind < 0.6)) * np.clip((0.20 - np.abs(v["y"][fl] - hand)) * 25, 0, 1)
        rgb[fl] += (wet * low * (0.45 + 0.75 * calm))[:, None] * c["ochre"]
        rgb[fl] += (line * low * (0.52 + 0.40 * fresh + 0.15 * ear.thump))[:, None] * c["ochre"]
        # sand on the move: off the line and up the posts
        if worn > -0.5:
            v["dust"] += beats * 0.35 * k["wind"]
            puff = np.abs(here - worn - 0.3) < 0.45
            grit = ((v["speck"] - v["dust"] + 0.4 * v["lift"]) % 1 < 0.13) * k["sand"]
            rgb[fl] += (puff * grit[fl] * low * 1.6)[:, None] * c["yellow"]
            lift = min(1.0, max(0.0, (v["clock"] - 24) / 8))
            cloud = np.clip(1 - np.abs(v["up"][po] - 1.2 * lift) / 0.28, 0, 1)
            rgb[po] += (cloud * grit[po] * low * 1.9)[:, None] * c["ochre"]
        # a breakdown: sand runs out of the frame down one post after another
        if calm > 0.3 and s.since > 4:
            v["fall"] += beats * 0.3
            one = v["which"][po] == int(v["clock"] // 8) % 4
            run = one & ((v["speck"][po] + v["lift"][po] * 0.9 + v["fall"]) % 1 < 0.13)
            rgb[po] += (run * low * calm * k["sand"] * 1.5)[:, None] * c["yellow"]

    # --- the line that can't be rubbed out
    if big > 0.02:
        climb, twice = v["climb"], v["times"] >= 2
        away = np.abs((v["walk"] - v["burn"] + 2) % 4 - 2)  # both ways round from where the pen was
        lit = away < 0.3 + climb * 8
        v["twist"] += beats * (0.10 if s.scene % 2 else 0.04)
        wind = TAU * float(0.62 + 0.25 * np.sin(v["twist"]))
        reach = float(np.clip(climb / 1.2, 0, 1)) ** 0.8
        v["gust"] += beats
        if v["gust"] > 8 or f.pad["gust"].pressed:
            v["gust"], v["gust_n"] = 0.0, v["gust_n"] + 1
        sweep = v["x"] if v["gust_n"] % 2 else v["z"]
        sweep = sweep if v["gust_n"] % 4 < 2 else -sweep
        edge = sweep + 0.5 * (v["grain"] - 0.5) + 0.25 * v["y"] - (-2.2 + 0.85 * v["gust"] * k["wind"])
        blown = np.clip(1 - np.abs(edge) / 0.65, 0, 1) if v["gust"] >= 0 else np.zeros_like(edge)

        ring = v["low"] * lit
        acts = s.scene % 4
        ribbon = _ribbon(v, wind, 1.25) * (v["up"] < reach) * (v["up"] > 0.06)
        if acts == 2:  # two opposite posts at a time, swapping each bar
            ribbon = ribbon * np.where((v["which"] + int(s.since // 4)) % 2, 1.0, 0.12)
        line = np.maximum(ring, ribbon)
        if acts in (1, 3) and climb > 8:  # it signs the top as well, a side at a time
            top = (v["walk"] * (1 if acts == 1 else -1) - s.since / 8) % 4
            line = np.maximum(line, v["high"] * (v["y"] > 1.2) * (top > 2.7) * np.clip((top - 2.7) * 1.5, 0.15, 1))
        heat = 0.52 + 0.20 * ear.thump + 0.6 * exp(-climb / 4)
        white = np.clip(1 - 1.5 * blown, 0, 1)
        rgb += (line * big * heat * white)[:, None] * c["bone"]
        rgb += (line * big * blown * 0.9)[:, None] * c["earth"]
        rgb += (blown * ((v["speck"] + v["gust"] * 0.4) % 1 < 0.12) * big * k["sand"] * 1.6)[:, None] * c["ochre"]
        if reach < 1:  # the four climbing tips
            tip = v["post"] * np.clip(1.4 - np.abs(v["up"] - reach) / 0.05, 0, 1)
            rgb += (tip * big)[:, None] * c["bone"]
        if twice:  # signed twice: the ochre one comes down from the top
            other = _ribbon(v, -wind, 0.8) * (v["up"] > 1 - reach) * (1 - ribbon)
            rgb += (other * big * (0.55 + 0.2 * ear.crack))[:, None] * c["ochre"]
        # every word runs up the ribbons as a hotter stretch
        if h.note:
            v["beads"] = v["beads"][-4:] + [0.0]
        v["beads"] = [b + beats * 0.42 for b in v["beads"] if b < 1.2]
        rgb *= s.light
        for b in v["beads"]:
            hot = ribbon * np.clip(1.3 - np.abs(v["up"] - b) / 0.09, 0, 1)
            rgb += (hot * big * s.hero_light * 0.8)[:, None] * c["yellow"]
    else:
        rgb *= s.light

    # --- the voice: the pen and the stones it leaves
    if big < 0.98:
        glow = (1 - big) * s.hero_light
        for one in v["stones"]:
            dot = v["low"][fl] * np.clip(1.6 - np.abs(here - one) / 0.018, 0, 1) * left
            rgb[fl] += (dot * glow * 0.55)[:, None] * c["bone"]
        if writing:
            size = (0.03 + 0.05 * h.level) * f.size
            gap = np.abs((here - v["ink"] + 2) % 4 - 2)
            pen = np.clip(1.5 - gap / size, 0, 1)
            rgb[fl] += (pen * glow * (0.45 + 0.75 * h.level))[:, None] * c["bone"]
            away = np.abs(((v["walk"][po] - v["from"]) * v["way"] - v["ink"] + 2) % 4 - 2)
            stem = v["y"][po] < -0.9 + 0.9 * h.level  # near a corner the pen's handle catches the post
            rgb[po] += (stem * np.clip(1.5 - away / 0.16, 0, 1) * glow * 0.6 * h.level)[:, None] * c["yellow"]
    f.light("gust", c["yellow"], 0.3 + 0.7 * float(0 <= v["gust"] < 5) * big)
    f.light("burn", c["bone"], 0.2 + 0.8 * big)
