"""Fat flesh-pink worms live in the wiring and eat it.

The frame is packed with clods of dull olive soil. One enormous worm drags itself round the front square and a
smaller one winds through each side; every bass note squeezes them, so they bunch up fat and then stretch out
thin. Whatever a head touches is chewed black, and only slowly grows back. When the track gets heavier an acid
green blade comes down through the middle of the big one: the halves crawl off in opposite directions, meet on
the far side, join up, and get chopped again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "08 Analog Worms Attack", "artist": "", "bpm": 160.04, "seconds": 292}
SWATCHES = {"flesh": "#ff5f6e", "gut": "#c0143c", "soil": "#4a4a08", "blade": "#b6ff1a", "lip": "#ffd9c4"}
KNOBS = {"soil": Knob(1.0, 0.0, 1.8), "crawl": Knob(1.0, 0.2, 2.0)}
PADS = {"chop": Pad("fire", "blade")}
LAP = 8.0   # a square loop is eight long, a side is two


def ring(a, b):
    """How far round a square each light is, 0-8, going by the nearest side."""
    a, b = a / 1.2, b / 1.2
    u = np.select([b < -np.abs(a), a >= np.abs(b), b >= np.abs(a)], [a + 1, 3 + b, 5 - a], 7 - b)
    return (u % LAP).astype(np.float32)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    lane = np.zeros(cube.n, np.float32)
    for i, part in enumerate(cube.runs):
        lane[part] = cube.rng.random()
    clod = [np.floor((v + 1.35) / 0.17).astype(int) for v in (x, y, z)]
    chance = cube.rng.random((17, 17, 17))[clod[0], clod[1], clod[2]]
    front = z > 0.95
    loops = []
    for mask, u in ((front, ring(x, y)), (~front & (x < -0.95), ring(z, y)), (~front & (x > 0.95), ring(-z, y)),
                    (~front & (y > 0.95), ring(x, z))):
        idx = np.flatnonzero(mask)
        loops.append((idx, u[idx], lane[idx]))
    return {"hero": Hero("bass"), "score": Score(fade=False), "loops": loops, "front": front, "y": y,
            "clod": np.where(front, chance < 0.42, chance < 0.22) * (0.65 + 0.7 * lane), "loose": chance < 0.10,
            "eaten": np.zeros(cube.n, np.float32), "at": 1.0, "gap": 0.0, "cut": False, "squeeze": 0.0, "sides": 0.0,
            "blade": 9.0, "blade_at": 0.0, "slow": 0.0, "wait": 0.0, "hits": 0, "heavy": 0.0, "phase": 0.0, "stage": 0.0, "grown": 0.0, "played": 0.0}


def worm(rgb, s_, loop, middle, length, way, thick, c, light):
    """One worm on one loop: rings of flesh, thin at the ends, with a pale mouth."""
    idx, u, lane = s_["loops"][loop]
    v = ((u - middle + LAP / 2) % LAP - LAP / 2) * way / length + 0.5  # 0 at the tail, 1 at the head
    on = np.flatnonzero((v > 0) & (v < 1))
    if not len(on):
        return
    v, led = v[on], idx[on]
    # A swelling runs from tail to head, and squeezing fattens the whole of it
    swell = 0.5 + 0.5 * np.cos(2 * np.pi * (1.5 * v - s_["phase"]))
    fat = np.clip(np.minimum(v * 9, (1 - v) * 14), 0, 1) * (0.45 + 0.35 * thick + 0.45 * swell)
    body = lane[on] < fat + 0.12
    rings = max(4.0, round(length * 3.2))
    fold = (v * rings) % 1.0
    crease = fold > 0.20
    head = v > 1 - 0.20 / length
    # The body lies in black, so its outline is clear
    rgb[led] *= 0.0
    tone = c["gut"] + (c["flesh"] - c["gut"]) * np.clip(0.25 + 0.9 * swell, 0, 1)[:, None]
    tone = np.where(head[:, None], c["lip"], tone)
    rgb[led] = tone * (body * np.where(head, 1.15, crease * (0.42 + 0.58 * swell)) * light)[:, None]
    s_["eaten"][led] = 1.0


def render(f, rgb):
    s_, k, c, h = f.state, f.knob, f.colour, f.state["hero"]
    s = s_["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        s_["eaten"][:] = 0
        s_.update(slow=0.0, wait=0.0, blade=9.0, cut=False, heavy=0.0, stage=0.0, grown=0.0, played=0.0)

    # --- has it just got heavier? The song has no drops, only bigger and bigger weight
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.audio.level * 0.3
    s_["slow"] += (loud - s_["slow"]) * (1 - np.exp(-beats / 14))
    s_["quick"] = s_.get("quick", loud) + (loud - s_.get("quick", loud)) * (1 - np.exp(-beats / 1.2))
    s_["wait"] += beats
    s_["blade"] += beats
    jump = s_["quick"] > 1.30 * s_["slow"] + 0.004 and s_["wait"] > 16
    s_["heavy"] += (s.drive - s_["heavy"]) * (1 - np.exp(-beats / 4))
    s_["hits"] += ear.beat
    again = not s_["cut"] and s_["wait"] > 24 and s_["hits"] % 16 == 0 and ear.beat and s.drive > 0.6
    size = 3.6 + 1.2 * s_["heavy"]
    if not s_["cut"] and (s.drop or (jump or again) and (ear.beat or ear.kick)) or f.pad["chop"].pressed:
        s_["stage"] = min(3.0, s_["stage"] + jump + s.drop)
        s_.update(cut=True, gap=size / 4 + 0.10, blade=0.0, blade_at=s_["at"], wait=0.0, eaten=s_["eaten"] * 0)
    # Each time it gets heavier there's more of everything: brighter, busier, more worms
    s_["played"] = s_["played"] + beats if s.drive > 0.6 else 0.0
    stage = max(s_["stage"], min(1.0, s_["played"] // 48))
    s_["grown"] += (stage / 3 - s_["grown"]) * (1 - np.exp(-beats / 1.5))
    grown = s_["grown"]
    fresh = np.exp(-s_["wait"] / 7) if s_["cut"] else 0.0  # raw and furious just after the chop

    # --- crawling: a shove on each bass note, then a long pull
    if h.note:
        s_["squeeze"] = 1.0
    s_["squeeze"] *= np.exp(-beats / 0.8)
    sq = s_["squeeze"]
    step = beats * k["crawl"] * (0.05 + 0.10 * s.drive + 0.22 * sq) * alive
    s_["phase"] += beats * (0.10 + 0.30 * s.drive) + 2.2 * step
    s_["sides"] += step * 1.3
    if s_["cut"]:
        s_["gap"] += step * 1.5 + 0.10 * beats * fresh
        if s_["gap"] > LAP / 2 - size / 4 - 0.05:  # they met on the far side and joined up
            s_.update(cut=False, at=(s_["at"] + LAP / 2) % LAP)
    else:
        s_["at"] = (s_["at"] + step) % LAP

    # --- the soil. It jolts on the kick and grows back slowly where it was eaten
    s_["eaten"] *= np.exp(-beats / 9)
    left = np.clip(1.15 - 2.4 * s_["eaten"], 0, 1)
    soil = s_["clod"] * left * (0.75 + 0.75 * ear.thump * s.drive)
    rgb += c["soil"] * (soil * k["soil"] * alive * (0.62 + 0.55 * grown))[:, None]
    rgb += c["blade"] * (s_["loose"] * left * ear.crack * 0.55 * s.drive * alive)[:, None]  # grit on the snare

    # --- the worms: long and thin, or short and fat
    length = 1.12 - 0.30 * sq
    light = alive * (0.72 + 0.28 * sq) * (1 + 0.25 * fresh) * (0.72 + 0.36 * grown)
    more = min(1.0, 4 * grown)  # the intro has only the one worm
    if more > 0.1:
        worm(rgb, s_, 1, s_["sides"] % LAP, 2.6 * length, 1, sq, c, 0.6 * light * more)
        worm(rgb, s_, 2, (3 - s_["sides"]) % LAP, 2.6 * length, -1, sq, c, 0.6 * light * more)
    if s_["heavy"] > 0.5 and grown > 0.4:
        worm(rgb, s_, 3, (5 + s_["sides"]) % LAP, 2.2 * length, 1, sq, c, 0.6 * light * more)
    if s_["cut"]:
        for way in (-1, 1):
            worm(rgb, s_, 0, (s_["at"] + way * s_["gap"]) % LAP, size / 2 * length * (1 + 0.35 * fresh), way, sq, c, light)
    else:
        worm(rgb, s_, 0, s_["at"], size * length, 1, sq, c, light)

    # --- the blade: an acid sheet that opens from the cut and leaves a hot stump on both sides
    if s_["blade"] < 6:
        b = s_["blade"]
        idx, u, _ = s_["loops"][0]
        off = np.abs((u - s_["blade_at"] + LAP / 2) % LAP - LAP / 2)
        open_ = np.clip((0.16 + 0.55 * b - off) * 12, 0, 1) * np.clip((off - 0.55 * b + 0.16) * 12, 0, 1)
        rgb[idx] += c["blade"] * (open_ * 1.2 * np.exp(-b / 2.2) * alive)[:, None]
    f.light("chop", c["flesh"], 0.3 + 0.7 * sq)
