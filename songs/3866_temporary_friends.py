"""Two strangers on a chairlift. A bench with two lamps on it, a plum one and a mint one, rides up the front left
post and out along the top, swaying a little closer together each time a pylon rattles it. Snow drifts by.

At the top the safety bar lifts: a white line along the front splits in the middle and swings away. They ski off
down opposite posts and leave two carved tracks, plum on one side and mint on the other, that turn on every beat
and never cross. Snares throw up powder, the bass hums in the cable. The empty bench swings round for the next pair,
and new pairs keep coming, down the front, then down all four posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "09 - TEMPORARY FRIENDS", "artist": "", "bpm": 163.26, "seconds": 94}
SWATCHES = {"plum": "#a010c8", "mint": "#30ffa0", "snow": "#cfe4ff", "cable": "#2a2cff", "lamp": "#fff6ea"}
KNOBS = {"snowfall": Knob(1.0, 0, 2)}
PADS = {"bar": Pad("fire", "snow")}
RUN = 4.0  # beats from the top to the bottom, and between pairs


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.abs(cube.xyz).argmin(axis=1)
    post, rail = flat == 1, flat == 0
    front = z > 0.70
    # a run: 0 in the middle of the top, 0.33 at the corner, 1 at the foot, 1.33 in the middle of the floor
    run = np.where(rail & (y > 0), np.abs(x) / 3, np.where(rail, 1 + (1 - np.abs(x)) / 3, 1 / 3 + (1 - y) / 3))
    run = np.where(flat == 2, 9.0, run)
    # the lift: up the left post, across the top, and off the end
    lift = np.where(post & (x < 0), (y + 1) / 2, np.where(rail & (y > 0), 1 + (x + 1) / 2, 9.0))
    # the inner and outer strips of the truss: a turn swaps from one to the other
    lane = np.where(np.where(post, np.abs(x), np.abs(y)) > 0.85, 1.0, -1.0).astype(np.float32)
    # the carved track is worked out once: which lights are on the outside of each turn
    slope = (run < 2) & (np.sin(run * 8 * np.pi) * lane > -0.10)
    return {"slope": [np.flatnonzero(front & (run < 2)), np.flatnonzero(run < 2)], "carved": slope, "posts": np.flatnonzero(post),
            "cable": np.flatnonzero((y > 0) & rail & front), "tune": Hero("lead", 300, 900), "score": Score(), "run": run.astype(np.float32), "lift": np.where(front, lift, 9.0).astype(np.float32),
            "left": x < 0, "front": front, "top": (y > 0.85) & (z > 0.85) & rail, "y": y, "x": np.abs(x),
            "grain": at.grain, "fall": at.lane, "wire": np.flatnonzero(front & (lift < 9)),
            "clock": 0.0, "pairs": [], "bench": 0.0, "sway": 0.0, "bar": 9.0, "powder": 9.0, "closer": 0.0, "rattle": 0.0, "go": 9.0, "count": 0}


def render(f, rgb):
    s, c = f.state, f.colour
    tune = s["tune"]
    p = s["score"].follow(f, tune)
    ear = p.ear
    beats = f.dt / p.span
    if f.discontinuity:
        s["pairs"].clear()
        s.update(bar=9.0, powder=9.0, go=9.0)
    alive = min(1.0, 3 * f.energy)
    drums = p.drive > 0.4
    s["clock"] += beats
    s["bar"] += beats
    s["powder"] += beats
    s["go"] += beats
    front, left = s["front"], s["left"]

    # --- snow, drifting down past everything ---------------------------------------------------
    at = s["posts"]
    drop = s["fall"][at]
    flake = (s["y"][at] * 0.9 + 0.22 * s["clock"] * (0.7 + 0.6 * drop) + drop * 7) % 1.0
    rgb[at] += c["snow"] * ((flake < 0.05) * (0.22 + 0.4 * ear.air) * alive * f.knob["snowfall"])[:, None]

    # --- the cable hums with the bass along the top, and round the sides ---------------------------
    if drums:
        at = s["cable"]
        strand = (s["x"][at] * 5 + s["clock"] * 0.5) % 1.0 < 0.15 + 0.5 * ear.rumble
        rgb[at] += c["cable"] * (strand * (0.2 + 0.8 * ear.rumble) * alive)[:, None]

    # --- the bench: a pair of lamps riding up and over --------------------------------------------------
    if ear.kick:
        s["rattle"] = 1.0
        s["closer"] = min(1.0, s["closer"] + 0.09)
    s["rattle"] *= np.exp(-beats / 0.5)
    s["bench"] = (s["bench"] + beats / (4.0 if drums else 8.0)) % 1.0
    ride = s["bench"] * 2.15 - 0.1
    apart = 0.19 - 0.09 * s["closer"] + 0.025 * np.sin(s["clock"] * np.pi / 2) + 0.05 * s["rattle"] * np.sin(s["clock"] * 14)
    at = s["wire"]
    for start in (0.0, 1.075) if drums else (0.0,):
        spot = (ride + start + 0.1) % 2.15 - 0.1
        gap = s["lift"][at] - spot
        for way, name in ((-1, "plum"), (1, "mint")):
            lamp = np.abs(gap - way * apart) < 0.085
            core = np.abs(gap - way * apart) < 0.025
            rgb[at] += (c[name] * 1.1 * lamp[:, None] + c["lamp"] * 0.8 * core[:, None]) * alive * (0.75 + 0.5 * tune.shine) * (0.6 if drums else 1.0)
        seat = np.abs(gap) < max(0.0, apart - 0.10)
        rgb[at] += c["snow"] * (seat * 0.35 * alive)[:, None]

    # --- the safety bar lifts and they push off -----------------------------------------------------------
    pushed = f.pad["bar"].pressed
    if p.drop or pushed or drums and ear.beat and s["go"] >= RUN - 0.4:
        s["go"] = s["bar"] = 0.0
        s["count"] += 1
        s["closer"] = 0.0
        s["pairs"] = s["pairs"][-2:] + [[0.0, s["count"]]]
    if s["bar"] < 1.0:
        gate = s["x"] > 1.05 * min(1.0, 1.8 * s["bar"]) ** 0.7
        rgb += c["snow"] * (s["top"] * gate * (1 - 0.6 * s["bar"]) * alive)[:, None]

    # --- two tracks that never cross ------------------------------------------------------------------------
    wide = p.scene % 4 in (1, 3)  # every other eight bars, down all four posts
    for one in s["pairs"]:
        one[0] += beats
        age, count = one
        head = 1.36 * (min(age / RUN, 1.0) ** 1.25) if age < RUN else 1.36
        old = np.clip(1 - (age - RUN) / 3.0, 0, 1)
        at = s["slope"][int(wide)]
        behind = head - s["run"][at]
        trail = ((behind > 0) & (behind < 0.75)) * s["carved"][at] * np.exp(-np.maximum(behind, 0) / 0.7) * old
        skier = (np.abs(behind) < 0.075) * (age < RUN)
        where = np.where(front[at], 1.0, 0.7)
        swap = left[at] if count % 2 else ~left[at]  # the next pair takes the other side
        side = np.where(swap[:, None], c["plum"] * 1.15, c["mint"])
        rgb[at] += side * (trail * where * (0.8 + 0.5 * ear.thump) * alive)[:, None]
        rgb[at] += c["lamp"] * (skier * where * alive)[:, None]
        if s["powder"] < 0.8 and age < RUN + 1:  # powder off the edges of the skis
            puff = (np.abs(behind - 0.1) < 0.10 + 0.5 * s["powder"]) & (s["grain"][at] > 0.35 + 0.6 * s["powder"])
            rgb[at] += c["snow"] * (puff * where * (1 - s["powder"]) * 1.1 * alive)[:, None]
    s["pairs"] = [one for one in s["pairs"] if one[0] < RUN + 3]
    if ear.snap and s["powder"] > 0.9:
        s["powder"] = 0.0
    if p.since < 3:  # the first run of a chorus: both slopes light up under them
        slope = front & (s["run"] < 1.36 * min(1.0, p.since / 0.7)) & (s["run"] < 2)
        rgb += np.where(left[:, None], c["plum"], c["mint"]) * (slope * np.exp(-p.since / 1.0) * alive)[:, None]
    f.light("bar", c["snow"], 0.3 + 0.7 * ear.crack)
    rgb *= p.light
