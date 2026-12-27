"""A soda bottle with a marble in its neck, nodding off. Four pale aqua glass lines stand on the posts and
narrow to a short neck in the middle of the top rails, where one clear bead sits as the stopper. The soda
inside is a tilted waterline that droops as the bottle dozes and jerks level again. Peach bubbles climb the
posts and pile up under the stopper, and the bead twitches at every note of the tune.
Each eight bars tells it another way: one post fizzing alone, two opposite ones, only the waterline swinging
round in the dark, then all four posts filling up.

At the drop the bead is thumbed down with a clunk: a white collar slams to the pinch in the glass, bounces,
and pink froth spills over the shoulders. The bead then rattles round the neck, turning back at each note.
Later the bottle rolls over so the waterline tumbles right through the frame. Before the next drop everything drains
away but the marble, alone in the neck, and then the whole bottle goes: pink and white fizz shoots up all four posts
from the floor to the roof at once, and the rest happens upside down.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dream Soda", "artist": "Televisor", "bpm": 125, "seconds": 249}
SWATCHES = {"glass": "#5fe8d8", "soda": "#14c8dc", "peach": "#ff8a4a", "froth": "#ff3f8e", "bead": "#f2fffb"}
KNOBS = {"fizz": Knob(1.0, 0.0, 1.6), "froth": Knob(1.0, 0.0, 1.5)}
PADS = {"clunk": Pad("fire", "bead"), "shake": Pad("hold", "froth")}
BUBBLES = 20


def lap(x, z):
    """Way round the square, 0 to 4, a side for each whole number."""
    big = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-6)
    a, b = x / big, z / big
    return np.select([(b >= 1) & (a < 1), (a >= 1) & (b > -1), (b <= -1) & (a > -1)],
                     [(a + 1) / 2, 1 + (1 - b) / 2, 2 + (1 - a) / 2], 3 + (b + 1) / 2) % 4


def setup(cube):
    at, r = Place(cube), cube.rng
    post = np.where(at.x > 0, 1, 0) + np.where(at.z > 0, 2, 0)
    column = np.flatnonzero((np.abs(at.x) > 0.74) & (np.abs(at.z) > 0.74))
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "at": at, "lap": lap(at.x, at.z).astype(np.float32),
            "post": post, "column": column, "wall": (np.abs(at.x) + np.abs(at.z) > 1.9) & (np.abs(at.y) < 0.62), "thin": 0.0, "pops": 0, "tall": (np.abs(at.x) > 0.69) & (np.abs(at.z) > 0.69), "cell": r.random((64, 48)).astype(np.float32),
            "strip": at.run * 7 % 48, "side": (np.abs(lap(at.x, at.z) % 1 - 0.5) * 2).astype(np.float32),
            "b_post": np.arange(BUBBLES) % 4, "b_y": r.uniform(-1, 1, BUBBLES), "b_pace": r.uniform(0.6, 1.4, BUBBLES),
            "b_size": r.uniform(0.05, 0.12, BUBBLES), "pile": np.zeros(4), "bead": 0.5, "way": 1.0, "speed": 0.0,
            "hop": 0.0, "doze": 0.0, "roll": 0.0, "clunk": 99.0, "spill": 0.0, "slide": 0.0, "thump": 0.0, "wake": np.zeros(4), "swing": 0.0}


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v.update(clunk=99.0, spill=0.0, pile=np.zeros(4), roll=0.0)
    beats, ear = f.dt / s.span, s.ear
    storm = float(max(s.storm, f.pad["shake"].held))
    scene = s.scene % 3 if s.drops else 0
    v["pops"] += s.drop
    over = v["pops"] > 0 and v["pops"] % 2 == 0          # the bottle is standing on its head
    y = -g.y if over else g.y
    # The last four bars before a chorus drain away until there's only the marble
    thin = float(np.clip((16 - s.togo) / 8, 0, 1)) * (s.since > 32)
    v["thin"] = 0.0 if s.drop else v["thin"] + (thin - v["thin"]) * (1 - np.exp(-beats / 1.0))
    pink = s.since < 40 or s.storm > 0.75 or f.pad["shake"].held     # froth belongs to the drops
    v["thump"] = float(max(ear.thump, v["thump"] * np.exp(-f.dt / 0.12)))
    shine, light, hero_light = float(h.shine), float(s.light), float(s.hero_light)
    if s.drop or f.pad["clunk"].pressed:
        v.update(clunk=0.0, spill=0.0, pile=np.zeros(4), hop=1.0)
    v["clunk"] = min(99.0, v["clunk"] + beats)
    rolling = storm > 0.5 and scene == 1
    act = s.opened // 32 % 4 if storm < 0.5 else 3   # one post, two, just the waterline, all four
    awake = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]][act], np.float32)
    v["wake"] = v["wake"] + (awake - v["wake"]) * (1 - np.exp(-beats / 1.5))
    v["swing"] += beats * np.pi / 16 * (act == 2)

    # The soda: a waterline that nods off and jerks awake, or tumbles when the bottle rolls
    v["doze"] = (v["doze"] + beats / 16) % 1
    droop = v["doze"] ** 2 / 0.72 if v["doze"] < 0.85 else (1 - v["doze"]) / 0.15
    v["roll"] = v["roll"] + beats * np.pi / 8 if rolling else 0.0
    lean = v["roll"] if rolling else (0.75 if act == 2 else 0.55) * droop
    level = 0.0 if rolling else 0.15 - 0.25 * droop
    a, b = float(np.cos(lean)), float(np.sin(lean))
    tip = a * (y - level) + b * float(np.cos(v["swing"])) * g.x + b * float(np.sin(v["swing"])) * g.z
    line = np.clip(1.6 - np.abs(tip) / (0.10 + 0.05 * v["thump"] * storm), 0, 1)
    under = (tip < 0) * np.clip(1 + tip / 0.55, 0, 1)
    up = np.zeros(g.n, np.float32)
    up[v["column"]] = 1
    glass = v["wall"] * 0.34
    neck = (y > 0.8) * (v["side"] < 0.36)
    quiet = 1 - 0.75 * storm
    rgb += c["glass"] * ((glass * quiet + neck * 0.30) * (0.7 + 0.3 * shine))[:, None]
    rgb += c["glass"] * (line * (1.0 if rolling or act == 2 else 0.75))[:, None]
    rgb += c["soda"] * (under * (0.6 if rolling else 0.55 * (act == 2) * up))[:, None]

    # Bubbles climb and pile up under the stopper
    fizz = f.knob["fizz"]
    v["b_y"] += beats * v["b_pace"] * (0.16 + 0.20 * s.drive + 0.25 * v["thump"])
    for i in np.flatnonzero(v["b_y"] > 0.80 - 0.7 * v["pile"][v["b_post"]]):
        v["pile"][v["b_post"][i]] = min(1.0, v["pile"][v["b_post"][i]] + 0.012)
        v["b_y"][i] = -1.05
        v["b_post"][i] = f.cube.rng.integers(4)
    v["pile"] *= np.exp(-beats * (1.0 if storm > 0.5 else 0.25 * (v["wake"] < 0.3)))
    col = v["column"]
    gap = np.abs(np.subtract.outer(y[col], v["b_y"].astype(np.float32)))
    dots = np.clip(2 - 1.5 * gap / (v["b_size"] * f.size), 0, 1) * (v["post"][col][:, None] == v["b_post"])
    live = v["wake"][v["post"][col]]
    rgb[col] += c["peach"] * (dots.max(axis=1) * live * fizz * (0.75 - 0.45 * storm))[:, None]
    top = 0.84 - 0.7 * v["pile"][v["post"][col]]
    packed = (y[col] > top) * (y[col] < 0.84) * (0.35 + 0.65 * (np.sin(y[col] * 34 + v["strip"][col]) > 0))
    rgb[col] += c["peach"] * (packed * live * 0.45 * fizz)[:, None]

    # Froth over the shoulders, ragged at the front, with holes in it
    v["spill"] = min(1.0, v["spill"] + beats / 7) if storm > 0.4 else float(v["spill"] * np.exp(-beats / 2))
    v["slide"] += beats * (0.7 + 0.8 * v["thump"])
    if v["spill"] > 0.02 and storm > 0.05 and pink:
        reach = {0: 1.35, 1: 0.12, 2: 0.45}[scene] * v["spill"] + 0.16 * v["thump"]
        deep = (1 - y) + 0.35 * v["cell"][5, v["strip"]]
        row = ((y * 11 + v["slide"] * 2.2).astype(int)) % 64
        foam = v["cell"][row, v["strip"]]
        lit = (deep < reach) * (foam > 0.42) * (0.55 + 0.45 * foam)
        lip = np.clip(1 - np.abs(deep - reach) / 0.07, 0, 1) * up
        rgb += c["froth"] * ((lit * 0.8 + lip * 0.9) * storm * f.knob["froth"])[:, None]

    # Shaken: the next drop blows the cap off. Fizz up all four posts, as wide as they are
    k = v["clunk"]
    if over and k < 20:
        front = -1.15 + 2.4 * min(1.0, k / 1.2)
        cells = v["cell"][((g.y * 9 - v["slide"] * 3.0).astype(int)) % 64, v["strip"]]
        tower = v["tall"] * (g.y < front) * float(np.exp(-max(0.0, k - 8) / 5))
        rgb *= (1 - 0.8 * tower)[:, None]
        rgb += c["froth"] * (tower * (cells > 0.14) * (0.85 + 0.35 * v["thump"]))[:, None]
        rgb += c["bead"] * (tower * (cells > 0.72) * 0.9)[:, None]
        rgb += c["bead"] * (v["tall"] * np.clip(1.6 - np.abs(g.y - front) / 0.12, 0, 1) * (k < 2.0))[:, None]

    # The clunk: a collar slams from the lip down to the pinch and bounces to a stop
    if k < 5 and not over:
        fall = 1.0 - 0.75 * min(1.0, (k / 0.35) ** 2) + 0.35 * float(np.abs(np.sin(np.pi * k)) * np.exp(-k)) * (k > 0.35)
        rgb += c["bead"] * (np.clip(1.6 - np.abs(y - fall) / 0.09, 0, 1) * np.clip(1.6 - k / 3, 0, 1))[:, None]

    rgb *= (1 - 0.35 * shine) * light
    rgb *= 1 - 0.96 * v["thin"]
    # The bead. Every note knocks it: a twitch in the neck, or the other way round it
    if h.note:
        v["hop"] = 1.0
        v["way"] = -v["way"]
        v["speed"] = 1.0
    v["hop"] = float(v["hop"] * np.exp(-f.dt / 0.16))
    if storm > 0.4:
        v["speed"] = max(0.45, v["speed"] * np.exp(-beats / 1.2))
        v["bead"] = (v["bead"] + v["way"] * beats * 1.5 * v["speed"]) % 4
        spot = float(v["bead"])
    else:
        home = np.floor(v["bead"]) + 0.5
        v["bead"] += (home - v["bead"]) * (1 - np.exp(-beats * 2))
        spot = float(v["bead"]) + 0.10 * v["way"] * v["hop"]
    off = np.abs((v["lap"] - spot + 2) % 4 - 2)
    ball = np.clip(1.8 - off / (0.17 + 0.07 * v["hop"]), 0, 1) * (y > 0.76)
    rgb *= (1 - ball)[:, None]
    rgb += c["bead"] * (ball * (0.75 + 0.5 * v["hop"]) * hero_light)[:, None]
    if storm > 0.4:                                   # the rattle: its ring of glass lights where it's just been
        behind = ((spot - v["lap"]) * v["way"]) % 4
        rgb += c["glass"] * (np.clip(1 - behind / 0.9, 0, 1) ** 2 * (y > 0.8) * 0.8 * hero_light)[:, None]
    else:                                             # and a glint runs down the glass from a knock
        rgb += c["bead"] * (up * np.clip(1 - np.abs(y - (2.2 * v["hop"] - 1.2)) / 0.06, 0, 1)
                            * (v["hop"] > 0.08) * (1 - v["thin"]) * 0.8 * hero_light)[:, None]
