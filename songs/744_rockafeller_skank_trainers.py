"""Fat trainers on an old gym floor. One orange top edge is a loose plank, and each note of the surf
guitar twangs it: the line kinks into bends that flip between its upper and lower strips, more of
them for a higher note, then rattles flat again. Under it two chunky turquoise feet with white soles
shuffle about, one on the kick and the other on the clap.

When the beat falls away and everything's slowed to a crawl, the feet stop dead and smear, a notch
at a time, into long grainy streaks pulling away from each other. The drop snaps them back into
two feet at double pace, tearing round the whole floor and kicking bits off every corner they hit:
chunks that fly along the frame, slow down and fall back. The whole top square twangs. The second
time round they run straight up the wall, over the plank and down the other side.

Up the posts are the gym's wall bars, fat orange rungs that jump a notch on every clap, and the
floorboards under a foot jump when it lands. All of that stops when the feet do.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "1717337_The_Rockafeller_Skank_Original_Mix", "artist": "", "bpm": 152.43, "seconds": 415}
SWATCHES = {"plank": "#ff6a00", "shoe": "#00c8b4", "sole": "#f4fff0", "scuff": "#006a80"}
KNOBS = {"feet": Knob(1.0, 0.2, 1.5), "twang": Knob(1.0, 0.2, 1.5), "bits": Knob(1.0, 0, 1.5)}
PADS = {"kick it": Pad("fire", "shoe"), "smear": Pad("hold", "scuff")}


def ring(a, b):
    """0 to 4 round a square: side 0 is where b is high, going from a high to a low."""
    m = np.maximum(np.abs(a), np.abs(b)) + 1e-6
    a, b = a / m, b / m
    return (np.where(np.abs(b) >= np.abs(a), np.where(b > 0, 1 - a, 5 + a), np.where(a > 0, 7 + b, 3 - b)) / 2 % 4).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # Two tracks to run on: the floor, and the front wall
    floor, wall = np.flatnonzero(y < -0.93), np.flatnonzero((z > 0.93) & ((np.abs(x) > 0.93) | (np.abs(y) > 0.93)))
    tracks = [(floor, ring(x[floor], z[floor]), y[floor] < -1.24), (wall, ring(x[wall], -y[wall]), z[wall] > 1.24)]
    top = np.flatnonzero(y > 0.93)
    bars = np.flatnonzero((np.abs(x) > 0.93) & (np.abs(z) > 0.93) & (np.abs(y) < 0.95))
    corners = []
    for i, c in enumerate(cube.corner_xyz):
        off = np.sort(np.abs(cube.xyz - c), axis=1)
        idx = np.flatnonzero((off[:, 1] < 0.4) & (off[:, 2] < 2.2))
        corners.append((idx, off[idx, 2].astype(np.float32), np.abs(cube.xyz[idx] - c).argmax(1)))
    by_track = ([5, 1, 0, 4], [5, 1, 3, 7])  # which corner a foot meets at 0, 1, 2 and 3
    return {"hero": Hero("lead", 280, 1300), "score": Score(), "at": at, "tracks": tracks, "top": top,
            "u": ring(x[top], z[top]), "upper": y[top] > 1.15, "front": (z[top] > 0.93), "corners": corners,
            "by": by_track, "pos": np.array([0.35, 0.7]), "to": np.array([0.35, 0.7]), "tap": np.zeros(2),
            "smear": 0.0, "notch": 0.0, "ring": 0.0, "bends": 3, "swing": 0.0, "bits": [], "big": False,
            "bars": bars, "rung": y[bars] * 2.1, "seen": np.where(z[bars] > 0, 1.0, 0.55).astype(np.float32),
            "climb": 0.0, "climbed": 0.0, "low": 0.0, "quick": 0.0, "all": 0.0, "peak": 1e-3, "lean": 99.0, "thin": 0.0,
            "lands": 0, "wide": 0.0, "clock": 0.0, "rng": cube.rng}


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["bits"], v["smear"], v["big"] = [], 0.0, False
        v["pos"][:] = v["to"][:] = (0.35, 0.7)
        v["low"] = v["quick"] = v["all"] = v["thin"] = 0.0
        v["lean"], v["lands"] = 99.0, 0
    awake = min(1.0, 0.25 + 2.5 * f.energy) if f.energy > 0.01 else 0.12
    was = v["big"]
    # The bass drops out for the slowdowns while the rest stays loud, so weigh the bass on its own
    wave = f.audio.wave
    if wave is not None and len(wave) > 48:
        mono = np.asarray(wave).mean(axis=1)
        total = np.cumsum(mono)
        deep, whole = float(np.square((total[24:] - total[:-24]) / 24).mean()), float(np.square(mono).mean())
        for name, x, slow in (("low", deep, 3), ("quick", deep, 1), ("all", whole, 1)):
            v[name] += (x - v[name]) * (1 - np.exp(-beats / slow))
        v["peak"] = max(v["low"] ** 0.5, v["peak"] * np.exp(-beats / 1500), 1e-3)
        full = v["quick"] ** 0.5 > 0.62 * v["peak"] and v["quick"] > 0.15 * v["all"]
        light = v["low"] ** 0.5 < 0.56 * v["peak"]
    else:
        full, light = s.drive > 0.8, s.drive < 0.4
    v["thin"] = v["thin"] + beats if light else 0.0
    big = was
    if was and v["thin"] > 2:
        big = False
    elif not was and full and ear.beat and v["lean"] > 4 and s.opened > 4:
        big = True
        v["lands"] += 1
    v["lean"] = 0.0 if big else v["lean"] + beats
    v["big"], landing = big, big and not was
    v["wide"] += (big - v["wide"]) * (1 - np.exp(-beats / (0.1 if big else 2.0)))
    way = -1 if f.reverse else 1

    # --- the feet
    slack = (v["lands"] > 0 and not big) or f.pad["smear"].held
    v["smear"] = min(1.0, v["smear"] + beats / 20) if slack else v["smear"] * np.exp(-beats / 0.12)
    v["notch"] = np.floor(v["smear"] * 14) / 14  # it stretches like tape, in jerks
    v["tap"] *= np.exp(-beats / 0.35)
    up_wall = big and (v["lands"] % 2 == 0) != (s.scene % 4 >= 2)
    idx, u, sole = v["tracks"][int(up_wall)]
    v["clock"] = ear.beats + f.audio.beat % 1.0
    landed = None
    if big:
        for i in range(2):  # each foot takes a whole side in a stride, half a beat apart
            step = v["clock"] + 0.5 * i
            n = np.floor(step)
            go = min(1.0, (step - n) / 0.5)
            v["pos"][i] = way * (n + 2 * i + go * go * (3 - 2 * go))
        v["to"][:] = v["pos"]
        if ear.beat or landing:
            v["tap"][0] = 1.0
            landed = way * np.floor(v["clock"])
    else:
        if was:  # settle down where they'd been standing
            v["to"][:] = (0.35, 0.7)
            v["pos"][:] = v["pos"] % 4
        side = (0.52, 0.0, -0.5, 0.0)[(s.opened // 32) % 4]  # front rail, round the corner, side rail
        for i, heard in enumerate((ear.beat, ear.snap)):
            if heard and not slack:
                v["to"][i] = side + (0.19 if i else -0.19) + v["rng"].uniform(-0.13, 0.13)
                v["tap"][i] = 1.0
        apart = (v["to"] - v["pos"] + 2) % 4 - 2
        v["pos"] = v["pos"] + apart * (1 - np.exp(-beats / 0.10))
    size = 0.17 + 0.06 * v["wide"]
    shape, white = np.zeros(len(idx), np.float32), np.zeros(len(idx), np.float32)
    for i in range(2):
        d = (u - v["pos"][i] + 2) % 4 - 2  # sides away, going round
        away = d if i else -d
        long = size + 0.95 * v["notch"]
        foot = (away < long) & (away > -size)
        fade = np.clip(1 - np.maximum(away - size, 0) / (0.95 * v["notch"] + 0.05), 0, 1)
        if v["notch"] > 0:  # stretched so far that the grain shows
            grain = 0.10 + 0.12 * v["notch"]
            fade = np.where(away > size, fade * ((away / grain) % 1 < 0.72), fade)
        lit = foot * fade * (0.72 + 0.5 * v["tap"][i])
        shape = np.maximum(shape, lit).astype(np.float32)
        white = np.maximum(white, lit * (np.abs(away) < size) * sole)
        if big:  # rubber left on the floor behind each stride
            back = -d * way
            shape = np.maximum(shape, 0.55 * ((back > size) & (back < 1.0)) * np.clip(1.05 - back, 0, 1) ** 1.5)
    power = k["feet"] * awake * s.light
    fresh = np.clip(shape * 1.4, 0, 1)[:, None]
    rgb[idx] += (c["scuff"] + (c["shoe"] - c["scuff"]) * fresh) * (shape * 1.15 * power)[:, None]
    rgb[idx] += c["sole"] * (white * 0.75 * power)[:, None]

    # --- floorboards jumping round each foot, and the wall bars
    if not slack:
        board = np.floor(u * 7)
        hop = np.zeros(len(idx), np.float32)
        for i in range(2):
            gap = ((board + 0.5) / 7 - v["pos"][i] + 2) % 4 - 2
            hop = np.maximum(hop, (np.abs(gap) < 0.65) * v["tap"][i])
        hop *= (board % 2 == ear.beats % 2) * (shape < 0.1)
        rgb[idx] += c["plank"] * (hop * 0.6 * power)[:, None]
    if ear.snap and not slack:
        v["climb"] += 0.5
    v["climbed"] += (v["climb"] - v["climbed"]) * (1 - np.exp(-beats / 0.08))
    rung = ((v["rung"] - v["climbed"]) % 1.0) < 0.42
    show = 0.0 if slack else 0.22 + 0.5 * v["wide"] + 0.3 * ear.crack
    gone = 0.25 if up_wall else 1.0  # clear of the wall while the feet are on it
    where = np.where(v["seen"] > 0.9, gone, 0.55)
    rgb[v["bars"]] += c["plank"] * (rung * where * show * power)[:, None]

    # --- bits kicked off the corners
    if landed is not None or f.pad["kick it"].pressed:
        place = v["by"][int(up_wall)][int(landed or 0) % 4]
        for _ in range(3):
            v["bits"].append([0.0, place, v["rng"].uniform(1.6, 3.6, 3), int(v["rng"].integers(2))])
        v["bits"] = v["bits"][-12:]
    for bit in v["bits"]:
        bit[0] += beats
        age, place, speed, tone = bit
        spots, dist, axis = v["corners"][place]
        fly = speed * age * (1 - age / 3.0)  # out, slower, and back
        near = np.abs(dist - fly[axis]) < 0.075
        rgb[spots[near]] += (c["plank"] if tone else c["sole"]) * ((1 - age / 3.0) * 1.05 * k["bits"] * s.light)
    v["bits"] = [bit for bit in v["bits"] if bit[0] < 2.7]

    # --- the plank, last, over everything
    if h.note:
        v["ring"] = 1.0
        v["bends"] = 2 + int(round(5 * float(np.clip(h.pitch, 0, 1))))
        v["swing"] = 0.0
    v["ring"] = max(v["ring"] * np.exp(-beats / 0.9), 0.55 * h.level * h.on)
    v["swing"] += beats * 0.9
    top, power = v["top"], k["twang"] * awake * s.hero_light
    whole = 1.0 if v["wide"] > 0.5 else 0.0
    reach = np.where(v["front"], 1.0, whole * 0.8)
    if up_wall:  # the feet are on it, so the twang jumps to the other three sides
        reach = np.where(v["front"], 0.0, 1.0)
    bend = np.sin(np.pi * v["bends"] * v["u"]) * np.cos(TAU * v["swing"] * 0.5)
    kink = np.where(v["upper"], bend, -bend)
    loud = v["ring"]
    lit = np.where(loud > 0.12, (kink > 0.12) * (0.35 + 0.95 * loud), v["upper"] * 0.3)
    rgb[top] += c["plank"] * (lit * reach * power)[:, None]
    rgb[top] += c["sole"] * ((kink > 0.8) * loud**2 * 0.45 * reach * power)[:, None]
    f.light("kick it", c["shoe"], 0.3 + 0.7 * v["wide"])
