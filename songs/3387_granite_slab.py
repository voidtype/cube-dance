"""Hunting a hidden box on Dartmoor, in fog.

Cold wet fog in peat brown and slate drifts over the frame in ragged banks, and each kick pushes it. One
thin amber compass needle lies across the front: it swings, settles, and a short row of paces ticks out
from its tip along that bearing and stops at nothing. The drop levers a granite slab up off the floor on its
back edge, a notch on every kick, and heather purple light escapes from the gap and fills the front. The clap
throws hard beams out of it. Every four bars the slab falls shut and the needle has picked somewhere else.
Later the slab hinges from one side, then hangs from the roof and opens downwards.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Devon - Oliver Huntemann Remix", "artist": "Oliver Schories, Oliver Huntemann", "bpm": 127.0, "seconds": 398}
SWATCHES = {"peat": "#6a2a0c", "slate": "#2c5068", "amber": "#ffa416", "heather": "#a828ff", "granite": "#b9c6cf",
            "pale": "#f0b8ff"}


def _fog(rng):
    """Smooth noise that wraps both ways, every level equally common."""
    n = np.fft.rfft2(rng.standard_normal((64, 256)))
    fy, fx = np.fft.fftfreq(64)[:, None] * 64, np.fft.rfftfreq(256)[None] * 256
    t = np.fft.irfft2(n * np.exp(-np.square(fx / 9) - np.square(fy / 6)), s=(64, 256))
    return (np.argsort(np.argsort(t.ravel())).reshape(t.shape) / t.size).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    return {"hero": Hero("lead", 250, 900), "score": Score(), "at": at, "fog": _fog(cube.rng),
            "row": ((y * 0.5 + 0.5) * 22).astype(int), "col": (at.around * 256),
            "angle": np.arctan2(y, x).astype(np.float32), "front": z > 0.8,
            # speckle for the stone: small hard flecks, fixed to it
            "fleck": np.where(at.grain > 0.72, 1.0, 0.42).astype(np.float32),
            "drift": 0.0, "needle": 0.9, "spin": 0.0, "goal": 0.9, "wait": 0, "pace": 99.0, "turn": 1,
            "thump": 0.0, "crack": 0.0, "lift": 0.0, "notch": 0, "dust": 9.0, "fan": 0, "tick": 0.0}


def bearing(v, rng):
    """Pick somewhere else: a good way round from here, never quite level or upright."""
    v["turn"] = -v["turn"] if rng.random() < 0.6 else v["turn"]
    v["goal"] = v["goal"] + v["turn"] * rng.uniform(1.0, 2.6)
    v["wait"], v["pace"] = 0, 99.0


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats, rng = s.ear, dt / s.span, f.cube.rng
    x, y, z = g.x, g.y, g.z
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    moor = storm > 0.5
    build = float(np.clip(s.togo / 8, 0, 1))
    v["thump"] = 1.0 if ear.kick or ear.beat and s.drive > 0.5 else v["thump"] * np.exp(-beats / 0.36)
    v["crack"] = 1.0 if ear.snap else v["crack"] * np.exp(-beats / 0.35)
    v["dust"] += beats

    # --- fog: ragged banks with hard sides, pushed along by the kick
    v["drift"] += beats * (2.2 + 9.0 * v["thump"] * s.drive)
    d = v["drift"]
    near = v["fog"][v["row"], (v["col"] + d).astype(int) % 256]
    far = v["fog"][(v["row"] + 31) % 64, (v["col"] - 0.6 * d + 90).astype(int) % 256]
    much = (0.13 + 0.07 * s.drive + 0.06 * ear.rumble) * (0.35 + 0.65 * build) * (1 - 0.5 * storm)
    bank, back = np.clip((near - 1 + much) / 0.05, 0, 1), np.clip((far - 1 + 0.8 * much) / 0.05, 0, 1)
    wet = (0.36 + 0.40 * v["thump"] * s.drive + 0.15 * h.level) * alive
    rgb += c["peat"] * (bank * wet * 1.15)[:, None]
    rgb += c["slate"] * (back * (1 - bank) * (0.42 + 0.45 * v["crack"]) * alive)[:, None]

    # --- the slab
    if s.drop:
        v["notch"], v["lift"] = 0, 0.0
    if moor:
        if ear.beat:
            v["notch"] += 1
            if v["notch"] % 16 == 15:  # falls shut on the last beat of every four bars
                v["dust"] = 0.0
                v["fan"] += 1
        n = v["notch"] % 16
        up = 0.0 if n == 15 else 0.60 + 0.40 * min(n, 10) / 10
        quick = 0.10 if up < v["lift"] else 0.45 if v["lift"] < 0.5 else 0.14
    else:
        up, quick = 0.0, 0.3
    v["lift"] += (up - v["lift"]) * (1 - np.exp(-beats / quick))
    lift = v["lift"] + 0.05 * v["thump"] * (v["lift"] > 0.3)
    show = max(storm, 0.0)
    if show > 0.02:
        scene = (s.scene + s.drops - 1) % 4
        if scene in (0, 2):  # hinged behind: rises towards the crowd
            reach, height = (z + 1) / 2, (y + 1) / 2
        elif scene == 1:  # hinged at one side, then the other
            way = 1 if v["notch"] % 32 < 16 else -1
            reach, height = (way * x + 1) / 2, (y + 1) / 2
        else:  # a lid in the roof, opening down
            reach, height = (z + 1) / 2, (1 - y) / 2
        top = 0.03 + reach * lift * 0.94
        under = np.clip((top - 0.05 - height) / 0.012, 0, 1) * (lift > 0.03)
        # light through the gap: beams that fan out from the hinge, others on the clap
        slope = height / np.maximum(reach, 0.05) / max(lift, 0.05)
        beam = (np.floor(slope * 5 + (x + 1) * 2.0) + v["fan"]) % 2
        hit = v["crack"]
        shaft = np.where(beam > 0, 0.80 + 0.30 * v["thump"] + 0.25 * hit, 0.06 + 0.05 * v["thump"])
        fade = 0.40 + 0.60 * reach
        rgb *= (1 - 0.95 * under * show)[:, None]
        rgb += c["heather"] * (under * shaft * fade * show)[:, None]
        # brightest right under the stone
        lip = np.clip(1.5 - np.abs(height - top + 0.12) / 0.05, 0, 1) * (lift > 0.1)
        rgb += c["pale"] * (lip * (0.35 + 0.5 * v["thump"]) * show * fade)[:, None]
        stone = np.clip((0.075 - np.abs(height - top - 0.03)) / 0.012, 0, 1)
        rgb *= (1 - 0.95 * stone * show)[:, None]
        rgb += c["granite"] * (stone * v["fleck"] * show * (0.60 + 0.35 * v["thump"]))[:, None]
        if v["dust"] < 1.5:  # falls shut: a line of dust and light squeezed out up the posts
            q = v["dust"]
            ring = np.clip(1.5 - np.abs(height - 0.1 - 0.9 * q) / 0.12, 0, 1) * np.clip(1.5 - q, 0, 1)
            rgb += c["heather"] * (ring * show * 0.9)[:, None]

    # --- the needle: a damped swing to each new bearing
    if ear.beat:
        v["wait"] += 1
        if v["wait"] == 5:
            v["pace"] = 0.0
        if v["wait"] >= (12 if s.drive > 0.5 else 16) and s.togo > 6:
            bearing(v, rng)
    if s.drop:
        bearing(v, rng)
    step = min(beats, 0.2)
    if h.note:
        v["spin"] += 0.22 * v["turn"]  # the tone nudges it
    if ear.kick:
        v["spin"] += 0.30 * (1 if rng.random() < 0.5 else -1) * s.drive
    v["spin"] += (5.0 * (v["goal"] - v["needle"]) - 1.7 * v["spin"]) * step
    v["needle"] += v["spin"] * step
    v["pace"] += beats
    a = v["needle"]
    off = np.abs(-np.sin(a) * x + np.cos(a) * y)
    ahead = np.cos(a) * x + np.sin(a) * y
    deep = np.where(v["front"], 1.0, 0.45)
    wide = (0.125 + 0.06 * v["thump"] * s.drive + 0.04 * h.level) * np.where(ahead > 0, 1.0, 0.6)
    pin = np.clip((wide - off) / 0.015, 0, 1)
    glow = alive * s.hero_light * (0.75 + 0.5 * h.level)
    rgb *= s.light
    rgb *= (1 - 0.9 * pin * deep)[:, None]
    rgb += c["amber"] * (pin * deep * glow * np.where(ahead > 0, 1.0, 0.45))[:, None]
    # paces: one a beat along the frame from the tip, both the walker's feet, then nothing there
    if v["pace"] < 9:
        gap = (v["angle"] - a + np.pi) % (2 * np.pi) - np.pi
        gap = gap * v["turn"]
        spot = gap / 0.21
        foot = np.round(spot)
        mark = (np.abs(spot - foot) < 0.27) & (foot >= 1) & (foot <= min(6, int(v["pace"]) + 1))
        fresh = np.clip(1.0 - (v["pace"] - (foot - 1)) * 0.6, 0.35, 1.0)
        fade = np.clip((9 - v["pace"]) / 2, 0, 1)
        rgb *= (1 - 0.9 * mark * v["front"])[:, None]
        rgb += c["amber"] * (mark * v["front"] * fresh * fade * glow)[:, None]
