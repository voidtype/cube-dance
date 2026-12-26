"""A rowing eight, seen from the bank. Four white blades a side drop into the bottom rails on the beat,
sweep to the stern, then lift and glide back thin along the top while drips run down the posts. A red
cox sits on the stern rail, and each sung note is a call that shoots up both gunwales to the bow.

Before the first big stretch they paddle, one stroke in four beats. The drop is the start of the race:
the rate doubles, the bow splits the water and blue bow waves surge past in lengths, faster while the
blades pull, breaking up the posts as they leave. Every eight bars the waves give way to the puddles
the blades leave behind, eight rings drifting astern. From the second drop a rival crew with amber
blades rows across the other two sides, half a stroke behind. In a breakdown it's "easy all": blades
held out level, drips falling, and each note rings out over still water.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Beat Goes On (DnB Flip)", "artist": "Spencer Ramsay", "bpm": 175, "seconds": 145}
SWATCHES = {"blade": "#ffffff", "water": "#0038ff", "foam": "#58d8ff", "cox": "#ff1022", "rival": "#ff9a00"}
KNOBS = {"water": Knob(1.0, 0, 1.5), "call": Knob(1.0, 0, 1.5)}
PADS = {"bow wave": Pad("fire", "foam"), "easy all": Pad("hold", "water")}

SEATS = np.array([-0.72, -0.24, 0.24, 0.72], np.float32)
PULL = 0.45  # the share of a stroke spent in the water


def _crew(along, side, y):
    """One boat's blades: the lights of its low rails and its high rails, and where they are along it."""
    low = np.flatnonzero((np.abs(side) > 0.72) & (y < -0.72))
    high = np.flatnonzero((np.abs(side) > 0.72) & (y > 0.72))
    return low, along[low].astype(np.float32), high, along[high].astype(np.float32)


def setup(cube):
    g = Place(cube)
    low = np.flatnonzero(g.y < -0.72)
    post = np.flatnonzero(g.post & (np.abs(g.y) < 0.8))
    stern = np.flatnonzero((g.z > 0.72) & (g.y > 0.72))
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": g,
            "ours": _crew(g.z, g.x, g.y), "theirs": _crew(g.x, g.z, g.y),
            "low": low, "lx": g.x[low].astype(np.float32), "lz": g.z[low].astype(np.float32),
            "post": post, "py": g.y[post].astype(np.float32), "pz": g.z[post], "pq": g.quarter[post],
            "stern": stern, "sx": g.x[stern],
            "u": 0.0, "p": 0.0, "len": 4.0, "sea": 0.0, "wave": 9.0, "calls": [], "rings": [], "drips": [],
            "nod": 0.0, "lap": 0, "seat": 0}


def _blades(rgb, crew, u, colour, bright, still):
    """Bottom rails while pulling, top rails and thinner on the way back."""
    low, a, high, b = crew
    if u < PULL and still < 0.5:
        v = u / PULL
        v = v * v * (3 - 2 * v)
        gap = np.abs(a[:, None] - (SEATS - 0.17 + 0.34 * v)).min(axis=1)
        mask = np.clip((0.10 - gap) / 0.012, 0, 1)[:, None]
        rgb[low] = rgb[low] * (1 - mask) + mask * colour * bright
    else:
        v = np.clip((u - PULL) / (1 - PULL), 0, 1)
        v = v * v * (3 - 2 * v)
        at = (0.17 - 0.34 * v) * (1 - still)
        gap = np.abs(b[:, None] - (SEATS + at)).min(axis=1)
        rgb[high] += np.clip((0.034 - gap) / 0.012, 0, 1)[:, None] * colour * bright * 0.5


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["calls"], st["rings"], st["drips"] = [], [], []
        st["wave"] = 9.0
    alive = min(1.0, 4 * f.energy)
    easy = s.calm > 3 or f.pad["easy all"].held
    racing = s.storm > 0.45 and not easy

    # The stroke keeps its own count of beats and leans gently on the heard one
    off = (a.beat - st["p"] + 0.5) % 1.0 - 0.5
    step = beats + off * min(1.0, 5 * f.dt)
    st["p"] = (st["p"] + step) % 1.0
    st["u"] += step / st["len"]
    caught = s.drop
    if s.drop:
        st["u"], st["p"], st["len"], st["wave"] = 0.0, 0.0, 2.0, 0.0
        st["rings"] = []
    elif st["u"] >= 1:
        st["u"] %= 1.0
        st["len"] = 2.0 if racing else 4.0
        caught = True
    u = st["u"] = max(0.0, st["u"])
    pulling = u < PULL
    if caught and not easy:
        st["nod"] = 1.0
        st["lap"] += 1
    st["nod"] *= np.exp(-beats / 0.5)
    if f.pad["bow wave"].pressed:
        st["wave"] = 0.0

    # --- water: moves in surges, as a boat does
    st["sea"] += beats * ((0.95 if pulling else 0.45) if racing else 0.05 if easy else 0.28 if pulling else 0.12)
    st["wave"] += beats
    low, lx, lz = st["low"], st["lx"], st["lz"]
    blue, foam = c["water"] * f.knob["water"], c["foam"] * f.knob["water"]
    puddles = racing and s.scene % 2 == 1
    if racing and not puddles:
        lane = (lz - 0.9 * np.abs(lx) - st["sea"]) / 1.5 % 1.0  # 1 is just astern of a crest
        body = np.clip((lane - 0.72) / 0.015, 0, 1)
        lip = np.clip((lane - 0.94) / 0.015, 0, 1)
        rgb[low] += (body * (1 - lip))[:, None] * blue * 0.8 + lip[:, None] * foam * 0.9
        # A crest breaks up the post it runs into
        hit = (st["pz"] - 0.9 - st["sea"]) / 1.5 % 1.0
        top = -1 + 1.25 * np.clip((hit - 0.55) / 0.45, 0, 1) ** 1.5
        rgb[st["post"]] += np.clip((top - st["py"]) / 0.03, 0, 1)[:, None] * blue * 0.7
        rgb[st["post"]] += np.clip(1 - np.abs(top - st["py"] - 0.03) / 0.05, 0, 1)[:, None] * foam * (hit > 0.6)[:, None] * 0.8
    elif not racing:
        # Paddling or drifting: two long, slow glints on the low rails
        glint = np.clip((np.cos(np.pi * (lz - 0.35 * lx - st["sea"])) - 0.78) / 0.06, 0, 1)
        rgb[low] += glint[:, None] * blue * (0.42 if easy else 0.55) * alive

    # --- puddles: rings on the water, astern with the boat's own way on
    if caught and puddles:
        st["rings"] += [[sd * 0.95, z + 0.17, 0.0] for sd in (-1, 1) for z in SEATS[::2] + 0.48 * (st["lap"] % 2)]
    if h.note and easy:
        st["seat"] = (st["seat"] + 3) % 8
        st["rings"].append([(-0.95, 0.95)[st["seat"] % 2], float(SEATS[st["seat"] // 2]), 0.0])
    for r in st["rings"]:
        r[2] += beats
        r[1] += beats * (0.22 if racing else 0.0)
    life = 5.0 if easy else 3.4
    st["rings"] = [r for r in st["rings"] if r[2] < life][-9:]
    for x, z, age in st["rings"]:
        far = np.hypot(lx - x, lz - z)
        ring = np.clip(1.6 - np.abs(far - 0.12 - 0.34 * age) / 0.05, 0, 1) * (1 - age / life)
        rgb[low] += ring[:, None] * foam * 0.85

    # --- drips off the lifted blades, down the posts
    if (not pulling and st.get("was", False) and not easy) or (easy and ear.beat and ear.beats % 2 == 0):
        st["drips"].append([0.95, 0.15, st["lap"] % 4 if easy else -1])
        st["lap"] += easy
    st["was"] = pulling
    for d in st["drips"]:
        d[1] += beats * 0.9
        d[0] -= beats * d[1]
    st["drips"] = [d for d in st["drips"] if d[0] > -1.1][-4:]
    for y, _, q in st["drips"]:
        bead = np.clip(1.5 - np.abs(st["py"] - y) / 0.045, 0, 1) * ((q < 0) | (st["pq"] == q))
        rgb[st["post"]] += bead[:, None] * foam * 0.55 * alive

    # --- the drop: the bow wave, two walls of water thrown open from the middle of the bow
    if st["wave"] < 4.5:
        g, w = st["at"], st["wave"]
        reach = 0.15 + 0.75 * w  # how far the wall has run from the bow post, out and then astern
        path = np.abs(g.x) + (g.z + 1)
        lift = 1 - 0.42 * w
        wall = np.clip((reach - path) / 0.03, 0, 1) * np.clip((path - reach + 0.75) / 0.03, 0, 1) * (g.y < lift)
        crest = wall * np.clip((path - reach + 0.13) / 0.03, 0, 1)
        rgb += ((wall - crest)[:, None] * blue + crest[:, None] * foam) * min(1.0, 4.5 - w)

    # --- the rival crew, half a stroke behind
    if s.drops > 1 and racing:
        _blades(rgb, st["theirs"], (u + 0.5) % 1.0, c["rival"], 0.9, 0.0)
    rgb *= s.light

    # --- our crew, over the water
    _blades(rgb, st["ours"], u, c["blade"], (1.0 if racing else 0.85) * alive * s.hero_light, 1.0 if easy else 0.0)

    # --- the cox, and the calls
    if h.note:
        st["calls"].append(-0.05)
        st["nod"] = max(st["nod"], 0.8)
    st["calls"] = [q + beats * 1.5 for q in st["calls"] if q < 2.5][-5:]
    shout = f.knob["call"] * s.hero_light * alive
    head = 0.10 + 0.13 * st["nod"]
    rgb[st["stern"]] += np.clip((head - np.abs(st["sx"])) / 0.02, 0, 1)[:, None] * c["cox"] * (0.55 + 0.45 * st["nod"]) * shout
    _, _, high, hz = st["ours"]
    for q in st["calls"]:
        back = (1 - hz) - q  # 0 at the head of the call, negative behind it
        call = np.clip(-back / 0.02, 0, 1) * np.clip(1 + back / 0.42, 0, 1)
        rgb[high] = rgb[high] * (1 - 0.8 * call[:, None]) + call[:, None] * c["cox"] * shout
