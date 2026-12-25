"""Colour follows the song's key and phrase, and builds towards the next chorus.

The deck says what's coming. Only a kick we actually hear releases it. Without a deck
it's a plain bass-driven visual.
"""

import numpy as np

from cube_dance.program import Knob

API = 1
SWATCHES = {"calm": "#2450ff", "build": "#ff7a1f", "peak": "#ff2f7d"}
KNOBS = {"build bars": Knob(4, 1, 8)}


def setup(cube):
    return {"height": cube.xyz01[:, 1], "armed": None, "flash": 0.0}


def render(f, rgb):
    s, song = f.state, f.track
    phrase = song.phrase if song else None
    lift = 0.0  # 0 to 1 over the last bars before a chorus

    if s["armed"] is not None and (f.discontinuity or f.t - s["armed"] > 1.0):
        s["armed"] = None  # it never came
    if song and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None:
        build = f.knob["build bars"] * 240 / (song.bpm or 125)
        lift = max(0.0, 1.0 - song.next_phrase_in / build)
        if song.next_phrase_in < 0.25:
            s["armed"] = f.t

    if s["armed"] is not None and any(e.kind == "kick" for e in f.audio.events or ()):
        s["flash"], s["armed"] = 1.0, None
    s["flash"] *= np.exp(-f.dt / 0.8)

    base = f.colour["peak" if phrase and phrase.kind == "chorus" else "calm"]
    colour = base + (f.colour["build"] - base) * lift
    level = 0.15 + 0.85 * f.audio.bass
    # The fill climbs the cube as the chorus gets closer
    reach = max(0.35, lift) + 0.4 * f.audio.bass
    shape = np.clip((reach - s["height"]) * 4, 0, 1)
    rgb[:] = shape[:, None] * colour * level + s["flash"] * 0.6 * f.colour["peak"]
