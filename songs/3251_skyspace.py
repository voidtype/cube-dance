"""A room with a square hole in its ceiling and nothing else to look at. The walls are plain, and the top
ring frames a flat sheet of evening. Over whole minutes the walls blush apricot and the hole goes deep
teal; they cool to grey and it turns plum, though the sky hasn't changed at all. One dark speck crosses,
very high, and the melody is no more than a paler patch in the blue. At the drop the sheet comes loose
and sinks through the frame like a pane of solid blue, and for once you're standing above it.
From there it breathes with the bass, leans like a wing, and goes home when the beat does."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "07 The Sky", "artist": "", "bpm": 125, "seconds": 475}
SWATCHES = {"teal": "#006f8c", "plum": "#5a1478", "blue": "#0a3cff", "apricot": "#ff8a3c",
            "ash": "#8c8fa0", "pale": "#bfe4ff"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = (np.abs(x) > 1.0) & (np.abs(z) > 1.0) & (np.abs(y) < 1.02)
    front = z > 1.0
    return {"hero": Hero("lead", 350, 1800), "score": Score(), "x": x, "y": y, "z": z,
            "wall": np.flatnonzero(post), "wy": (y[post] + 1.3) / 2.6, "wfront": np.where(front[post], 1.0, 0.25),
            "slow": 0.0, "speck": 0.0, "pane": 1.18, "lean": 0.0, "turn": 0.0, "breath": 0.0, "loose": 0.0,
            "low": 0.0, "low_slow": 0.0, "low_full": 0.02, "since": 999.0, "heavy": 0.0, "patches": [], "count": 0, "drops": 0, "sag": 0.0}


def _weight(f, v):
    """How much sub there is, and how much of everything. This song's drops are the sub arriving."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        return min(1.0, f.audio.bass), f.energy
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    return float(np.sqrt(np.square(spec[3:17]).sum())), float(np.sqrt(np.square(mono).mean()))


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        v["patches"].clear()
        v.update(pane=1.18, loose=0.0, since=999.0, low=0.0, low_slow=0.0, low_full=0.02, heavy=0.0, sag=0.0)
    alive = min(1.0, 5 * f.energy)
    low, full = _weight(f, v)
    v["low"] += (low - v["low"]) * (1 - np.exp(-dt / 0.15))
    v["low_slow"] += (v["low"] - v["low_slow"]) * (1 - np.exp(-dt / min(7.0, 0.05 + 0.4 * v["heavy"] * s.span)))
    v["low_full"] = max(v["low"], v["low_full"] * np.exp(-dt / 300), 0.25 * full)
    v["since"] += beats
    # More weight than the last few bars had, and close to the most so far. The first time that's only
    # the beat arriving, and the sheet sags. After that it falls.
    came = v["low"] > 1.85 * v["low_slow"] and v["low"] > 0.6 * v["low_full"] and v["low"] > 0.45 * full
    if came and v["heavy"] > 2 and v["since"] > 16 and alive > 0.3:
        v["heavy"] = 0.0
        if v["drops"] == 0:
            v["sag"] = 1.0
        else:
            v["since"], v["loose"], v["sag"] = 0.0, 1.0, 0.0
            v["patches"].clear()
        v["drops"] += 1
    v["heavy"] = min(99.0, v["heavy"] + beats)
    gone = v["low"] < 0.62 * v["low_full"] and v["since"] > 24
    v["loose"] += ((0.0 if gone else v["loose"] > 0.5) - v["loose"]) * (1 - np.exp(-beats / 10))
    loose = float(np.clip(v["loose"] * 1.6 - 0.3, 0, 1))

    # --- the walls change, and so the sky seems to ---------------------------------------
    v["slow"] += beats / 192
    warm = 0.5 - 0.5 * np.cos(TAU * v["slow"])  # 0 grey and plum, 1 apricot and teal
    v["breath"] = 1.0 if ear.kick else v["breath"] * np.exp(-beats / 0.6)
    wall = c["ash"] * (1 - warm) + c["apricot"] * warm
    sky = c["plum"] * (1 - warm) + c["teal"] * warm
    y, x, z = v["y"], v["x"], v["z"]

    # --- the sheet: overhead, or loose and travelling ----------------------------------------
    since = v["since"]
    act = int(since // 32) % 4 if since < 900 else 0
    if loose > 0.02 and since < 900:
        if since < 6:  # it flares, comes away, slowly and then not, and settles on the floor
            to = 1.18 - 2.25 * np.clip((since - 0.5) / 3.5, 0, 1) ** 1.6
        else:
            to = (-1.05, -0.15, 1.0, -0.45)[act] + 0.10 * np.sin(TAU * since / 16)
        tilt = (0.0, 0.42, 0.0, 0.62)[act] if since > 6 else 0.12 * np.sin(since)
    else:
        to, tilt = 1.18 - 0.30 * v["sag"] * (0.8 + 0.2 * v["breath"]), 0.0
    v["pane"] += (to - v["pane"]) * (1 - np.exp(-beats / (0.15 if since < 6 else 4.0)))
    v["lean"] += (tilt - v["lean"]) * (1 - np.exp(-beats / 5.0))
    v["turn"] += beats / 32
    a = TAU * v["turn"]
    height = v["pane"] + v["lean"] * (x * np.cos(a) + 0.5 * z * np.sin(a))
    thick = 0.17 + 0.10 * loose + 0.05 * loose * v["breath"]
    off = y - height
    flare = float(np.exp(-since / 1.5))
    thick += 0.16 * flare
    pane = np.clip((thick - np.abs(off)) * 40, 0, 1)
    blue = sky * (1 - loose) + c["blue"] * loose
    even = (0.62 + 0.30 * loose + 0.10 * loose * v["breath"]) * alive
    # The speck: a hole in the light, crossing from left to right, twelve bars a time
    v["speck"] = (v["speck"] + beats / 48) % 1.0
    at = -1.7 + 3.4 * v["speck"]
    bird = np.clip(np.hypot(x - at, 0.5 * (z - 1.3)) / 0.09 - 1, 0, 1)
    depth = np.where(z < -1.0, 0.12 + 0.88 * loose, 1.0)  # at rest the far side is lost in the dusk
    rgb += blue * (pane * bird * depth * even)[:, None]
    if loose > 0.05:  # its two faces catch the light
        rim = np.clip(1.5 - np.abs(np.abs(off) - thick + 0.03) / 0.03, 0, 1) * pane
        rgb += c["pale"] * ((rim * (0.35 + 0.35 * v["breath"]) + 0.55 * flare * pane) * bird * loose * alive)[:, None]

    # --- plain walls, lit from nowhere -----------------------------------------------------------
    under = off[v["wall"]] < 0
    # Standing above it, the wall over the sheet is the bright one and what's below is in its shade
    plain = np.where(under, 1.0 - 0.75 * loose, 1.0)
    reach = np.clip((v["wy"] - 0.06) * 6, 0, 1)
    swell = 0.30 + 0.10 * ear.rumble + 0.30 * loose + 0.12 * loose * v["breath"]
    clear = 1 - pane[v["wall"]]
    rgb[v["wall"]] += wall * (plain * reach * v["wfront"] * clear * swell * alive)[:, None]
    rgb *= s.light if since > 3 else 1.0

    # --- the melody: a paler patch in the blue, near the front, that melts away -----------------
    if h.note:
        v["count"] += 1
        v["patches"] = v["patches"][-4:] + [[0.0, 1.9 * h.pitch - 0.95]]
    pale = np.zeros(f.cube.n, np.float32)
    for one in v["patches"]:
        one[0] += beats
        wide = 0.16 + 0.10 * one[0]
        pale += np.clip(1.5 - np.abs(x - one[1]) / wide, 0, 1) * np.exp(-one[0] / 1.3)
    v["patches"] = [one for one in v["patches"] if one[0] < 5]
    if v["patches"]:
        rgb += c["pale"] * (np.minimum(pale, 1.2) * pane * bird * (z > 0) * 0.8 * alive * s.hero_light)[:, None]
