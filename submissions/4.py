import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"beat": "#ff0a14", "hats": "#ff4fb4", "phrase": "#19ff5a", "pulse": "#1440ff", "strobe": "#ffffff"}
KNOBS = {"dots": Knob(0.3, 0.05, 0.8), "hats": Knob(0.7, 0, 1), "blue": Knob(0.4, 0.15, 0.8), "loud": Knob(0.6, 0.2, 1.0), "strobe": Knob(0.9, 0, 1)}
PADS = {"hit": Pad("hold", "strobe"), "phrase": Pad("hold", "phrase")}
PHRASE = 16  # beats

state = {"phase": 0.0, "count": 0}


def scatter(xyz, seed):
    # Same random number for neighbouring lights, so they read as dots.
    c = np.floor(xyz * 22.0)
    h = np.sin(c[:, 0] * 12.99 + c[:, 1] * 78.23 + c[:, 2] * 37.72 + seed * 4.137) * 43758.5453
    return h - np.floor(h)


def render(f, rgb):
    a = f.audio
    phase = float(a.beat) % 1.0
    if phase < state["phase"] - 0.5:
        state["count"] = (state["count"] + 1) % 1024
    state["phase"] = phase
    if f.pad["phrase"].held:
        state["count"] = 0  # restart the phrase here

    xyz = f.cube.xyz01
    amount = f.knob["dots"]

    # Blue pulse: climbs the cube from the floor, starting on the beat.
    # since > 0 where it has passed, < 0 where it has not arrived yet.
    since = phase - xyz[:, 1] * f.knob["blue"]
    pulse = np.clip(1.0 - since, 0.0, 1.0)[:, None] ** 2

    # Red dots: a new set lands on every beat, then fades.
    red = scatter(xyz, state["count"]) < amount
    rgb[:] = 0.0
    rgb[red] = f.colour["beat"] * (0.12 + 0.88 * pulse[red] * min(1.0, 0.45 + a.bass))

    # Pink dots: react to light hats, plus a tick on every off-beat.
    sens = f.knob["hats"]
    hats = (a.treble - 0.04) * (1.0 + 4.0 * sens)
    offbeat = sens * max(0.0, 1.0 - abs(phase - 0.5) / 0.22)
    hats = float(np.clip(max(hats, offbeat), 0.0, 1.0))
    pink = scatter(xyz, 500 + int(f.t * 8) % 997) < amount * 0.8
    rgb[pink] = np.maximum(rgb[pink], f.colour["hats"] * hats)

    # Green dots: arrive at the start of each phrase, fade over 4 beats.
    into = state["count"] % PHRASE + phase
    if into < 4.0:
        green = scatter(xyz, 2000 + state["count"] // PHRASE) < amount
        rgb[green] = f.colour["phrase"] * (1.0 - into / 4.0)

    # Black out everything the pulse has not passed, then draw the pulse.
    rgb *= np.clip((since - 0.06) / 0.08, 0.0, 1.0)[:, None]
    band = np.clip(1.0 - np.abs(since - 0.03) / 0.09, 0.0, 1.0)[:, None]
    rgb[:] = np.maximum(rgb, f.colour["pulse"] * band)

    # White strobe: one short hit per beat, only when loud.
    loud = max(a.bass, (a.bass + a.mid + a.treble) / 3.0) > f.knob["loud"]
    if (loud or f.pad["hit"].held) and phase < 0.16:
        white = f.colour["strobe"] * f.knob["strobe"] * (1.0 - phase / 0.16)
        rgb[:] = np.maximum(rgb, white)
    np.clip(rgb, 0.0, 1.0, out=rgb)
