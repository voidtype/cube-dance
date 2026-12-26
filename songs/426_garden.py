"""Earthworms under a lawn.

The top half of the cube is night air and the bottom half is soil. Down in the brown, dull pink worms
haul themselves round the lowest edges: every bass note a head reaches out long and thin, then the tail
catches up and the body bunches thick, with a pale saddle showing. Now and then a grass-green tip pricks
up out of the ground on a post. The drop is a spade: one broad slanted sheet of bright steel slams down
through the whole frame, turns the soil orange-brown where it bites, and every worm recoils from the cut.
It digs again every four bars from another side. The second time it has rained: the worms leave the
ground, climb the posts and cross over the top, and the lawn stands up to meet them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Garden - Calibre Remix", "artist": "TEED/Calibre", "bpm": 174, "seconds": 358}
SWATCHES = {"worm": "#d2465c", "saddle": "#ff9d86", "soil": "#5a2606", "clod": "#c9560c",
            "grass": "#4be01e", "steel": "#cfe6ff"}
KNOBS = {"wriggle": Knob(1.0, 0.3, 2.0), "grass": Knob(1.0, 0.0, 1.5)}
PADS = {"spade": Pad("fire", "steel"), "rain": Pad("hold", "worm")}
# Closed ways round the frame: the floor, and two upright loops
LOOPS = [(0, 1, 5, 4), (0, 2, 6, 4), (5, 7, 3, 1)]
WORMS = 7
TILTS = [(0.6, 0.75), (2.3, 0.6), (4.0, 0.85), (5.4, 0.65)]


def setup(cube):
    at = Place(cube)
    strand = np.zeros(cube.n, np.float32)
    count = {}
    for part in cube.runs:
        key = int(at.edge[(part.start + part.stop) // 2]), bool(cube.corners[part.start])
        strand[part] = count.get(key, 0) % 4
        count[key] = count.get(key, 0) + 1
    loops = []
    for ring in LOOPS:
        idx, way = [], []
        for k in range(4):
            a, b = cube.route(ring[k], ring[(k + 1) % 4])
            idx.append(a), way.append(b + k)
        idx, way = np.concatenate(idx), np.concatenate(way).astype(np.float32)
        if ring is LOOPS[0]:
            keep = cube.xyz[idx, 1] < -0.98
            idx, way = idx[keep], way[keep]
        loops.append((idx, way, strand[idx]))
    rng = cube.rng
    blades = np.flatnonzero(at.post & (cube.xyz[:, 1] > -0.05))
    lane, blade = np.unique(at.run[blades], return_inverse=True)
    soil = np.flatnonzero((cube.xyz[:, 1] < -0.05) & (at.grain > 0.6))
    return {"hero": Hero("bass", 40, 190), "score": Score(), "at": at, "loops": loops,
            "soil": soil, "soil_dim": np.clip(-cube.xyz[soil, 1] / 1.3, 0.25, 1) * (0.4 + 0.6 * rng.random(len(soil))),
            "blades": blades, "blade": blade, "tall": 0.35 + 0.65 * rng.random(len(lane)), "grown": np.zeros(len(lane)),
            "head": np.arange(WORMS) * 4 / WORMS + rng.uniform(0, 0.2, WORMS),
            "tail": np.arange(WORMS) * 4 / WORMS - 0.4, "way": np.array([1, 1, -1, 1, -1, 1, -1]),
            "long": rng.uniform(0.55, 0.95, WORMS), "reach": np.zeros(WORMS), "turn": 0, "fear": 0.0,
            "dig": 99.0, "digs": 0, "drops": 0, "clock": 0.0, "wet": 0.0}


def render(f, rgb):
    st, c, rng, at = f.state, f.colour, f.cube.rng, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 0.45 + 2 * f.energy)
    if f.discontinuity:
        st["dig"], st["fear"] = 99.0, 0.0
    st["clock"] += beats
    st["dig"] += beats
    storm = s.storm if s.drops else 0.0
    if s.drop:
        st["drops"] += 1
    again = storm > 0.5 and s.ear.beat and (s.ear.beats - st.get("dug", 0)) >= 16 and s.since > 8
    if s.drop or again or f.pad["spade"].pressed:
        st["dig"], st["digs"], st["dug"] = 0.0, st["digs"] + 1, s.ear.beats
    wet = max(f.pad["rain"].held, storm if st["drops"] and st["drops"] % 2 == 0 else 0.0)
    st["wet"] += (wet - st["wet"]) * (1 - np.exp(-beats / 1.0))

    # Soil: barely there, breathing with the bass
    idx = st["soil"]
    rgb[idx] += c["soil"] * (st["soil_dim"] * alive * (0.38 + 0.35 * s.ear.rumble + 0.35 * storm * s.ear.thump))[:, None]

    # --- worms -------------------------------------------------------------------
    if h.note or (h.since > 3 and st["clock"] % 2 < beats):
        # Two or three heads set off with each note, by turns
        st["turn"] += 1
        st["reach"][(np.arange(WORMS) + st["turn"]) % 3 != 0] = 1.0
    st["reach"] *= np.exp(-beats / 0.8)
    pace = f.knob["wriggle"] * (0.10 + 0.85 * st["reach"]) * (0.45 + 0.35 * storm)
    st["fear"] *= np.exp(-beats / 1.6)
    bitten = 0.35 < st["dig"] < 0.75
    if bitten:
        st["fear"] = 1.0
    st["head"] += beats * pace * (1 - 2.2 * st["fear"])  # they pull back from the cut
    body = st["long"] * (1 - 0.62 * st["fear"])
    gap = st["head"] - st["tail"]
    pull = np.where(gap > body, 1.0, 0.12) * (gap - 0.42 * body) * (1.1 + 4 * st["fear"])
    st["tail"] += beats * pull
    gap = np.maximum(st["head"] - st["tail"], 0.16)
    st["tail"] = st["head"] - gap
    climbing = st["wet"] > 0.5
    for n in range(WORMS if storm > 0.3 else 5):
        idx, way, strand = st["loops"][n % 3 if climbing else 0]
        d = st["way"][n]
        behind = (st["head"][n] - d * way) % 4.0
        on = np.flatnonzero(behind < gap[n])
        if not len(on):
            continue
        b = behind[on]
        part = b / gap[n]
        squeeze = st["long"][n] / gap[n]  # short means fat
        wave = 0.5 + 0.5 * np.sin(2 * np.pi * (1.6 * part + 0.9 * st["head"][n] * 2))
        fat = np.clip(4 * squeeze * (0.35 + 0.55 * wave) * np.sqrt(np.clip(part * (1 - part) * 5, 0, 1)), 1, 4)
        ring = (b / gap[n] * 13) % 1.0 > 0.24
        lit = (strand[on] < fat) * (0.18 + 0.82 * ring)
        saddle = ((part > 0.24) & (part < 0.40))[:, None]
        glow = (0.68 + 0.4 * h.level + 0.35 * st["fear"]) * alive * s.hero_light
        tone = np.where(saddle, c["saddle"], c["worm"])
        st.setdefault("late", []).append((idx[on], tone * (lit * glow)[:, None]))

    # --- the lawn ------------------------------------------------------------------
    grown = st["grown"]
    if s.ear.snap or h.since > 4 and st["clock"] % 4 < beats:
        k = int(rng.integers(len(grown)))
        grown[k] = 1.0
        if storm > 0.3:
            grown[rng.integers(0, len(grown), 5)] = 1.0
    rest = (0.32 + 0.16 * s.ear.rumble) * storm + 0.3 * st["wet"]
    grown += (rest - grown) * (1 - np.exp(-beats / 2.2))
    idx, blade = st["blades"], st["blade"]
    tip = (grown * st["tall"])[blade] * 0.95 - 0.02
    y = f.cube.xyz[idx, 1]
    green = (y < tip) * (0.3 + 0.7 * np.clip(1 - (tip - y) / 0.22, 0, 1))
    rgb[idx] += c["grass"] * (green * alive * f.knob["grass"] * (0.75 + 0.25 * s.ear.crack))[:, None]

    rgb *= s.light
    for idx, tone in st.pop("late", ()):
        rgb[idx] = np.maximum(rgb[idx], tone)

    # --- the spade: down in half a beat, stuck and shaking, then levered out -------------
    t = st["dig"]
    if t < 7:
        yaw, tilt = TILTS[st["digs"] % 4]
        lean = tilt + 0.30 * np.clip((t - 3.5) / 2.5, 0, 1) ** 2 + 0.05 * np.sin(20 * t) * np.exp(-t / 0.7)
        p = turned(f.cube.xyz, yaw, lean)[:, 1]
        fall = min(1.0, t / 0.6)
        place = 1.9 - 2.15 * fall**2 + 2.4 * np.clip((t - 4.5) / 2.5, 0, 1) ** 2
        half = 0.20
        off = p - place
        blade = np.clip((half - np.abs(off)) * 40, 0, 1)
        gleam = 0.55 + 0.45 * np.clip(1 - np.abs(((at.across + 1.2) / 2.4 - (t * 0.6) % 1.4)) / 0.18, 0, 1)
        lip = np.clip((0.045 - np.abs(off + half)) * 50, 0, 1)
        gone = np.clip((7 - t) / 1.5, 0, 1)
        # Turned earth: what it has gone through glows and cools, in clods
        clod = (off > 0) * (at.y < 0.1) * (at.lane + 0.6 * np.sin(9 * at.y + 40 * at.lane) > 0.45)
        rgb += c["clod"] * (clod * (t > 0.3) * np.exp(-max(0.0, t - 0.4) / 1.8) * 0.8)[:, None]
        cut = np.maximum(blade * gleam, lip)
        keep = (1 - blade)[:, None]
        rgb *= keep
        rgb += c["steel"] * (cut * gone * 1.1)[:, None]
    f.light("spade", c["steel"], 0.2 + 0.8 * storm)
