"""A botanical automaton. Eight brass knuckles sit in the corners, each holding one stiff mint stem. On every
squelch of the bass one knuckle flares and cranks its stem to another angle, swinging it through the air to a
different edge and a different length, so no two ever agree. Between squelches nothing moves at all.

The intro has a single stem and wakes one more every eight beats. In a breakdown the stems fold away, and the
brass wind-up key turns in the middle, faster as the drop nears. On the drop it flies out through the frame, the
stems go limp and coral, wobble like rubber hose and slap the floor on the beat. Then they crank themselves
upright a notch per squelch, and the machine dances. The second drop hangs them from the lid instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, donut, turned

API = 1
SONG = {"title": "Botrok", "artist": "Opiuo", "bpm": 108.0, "seconds": 288}
SWATCHES = {"mint": "#38f5a0", "leaf": "#06803c", "brass": "#ffb02a", "coral": "#ff3c46", "cream": "#fff2cf"}
KNOBS = {"stems": Knob(1.0, 0.3, 1.4), "brass": Knob(1.0, 0.2, 1.4), "wobble": Knob(1.0, 0, 2)}
PADS = {"squelch": Pad("fire", "mint"), "key": Pad("fire", "brass"), "flop": Pad("hold", "coral")}

WAKE = [1, 6, 5, 0, 3, 4, 7, 2]  # the order they start up in


def setup(cube):
    corner = np.asarray(cube.corner_xyz, np.float32)
    rng = cube.rng
    # The 90 degree swing of a stem stays in one face, so each light only needs its place against the corner
    reach = np.abs(cube.xyz[:, None] - corner[None]).astype(np.float32)  # lights, knuckles, xyz
    reach = reach.transpose(1, 0, 2).copy()
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "reach": reach, "far2": np.square(reach).sum(axis=2).T.copy(),
            "from": np.eye(3, dtype=np.float32)[[1, 0, 2, 1, 0, 2, 1, 0]], "to": np.eye(3, dtype=np.float32)[[1, 0, 2, 1, 0, 2, 1, 0]],
            "axis": np.array([1, 0, 2, 1, 0, 2, 1, 0]), "swing": np.ones(8), "long": np.full(8, 1.7), "goal": 1.0 + 1.1 * rng.random(8),
            "flare": np.zeros(8), "turn": 0, "awake": 1.0, "since": 9.0, "wind": 0.0, "limp": 0.0,
            "key": 99.0, "way": np.array([1.0, 0.5, 0.8]), "crank": 0.0, "phase": 0.0, "slap": 0.0, "calm": 0.0,
            "tick": 0}


def crank(s, rng, i):
    """One knuckle moves its stem to another edge."""
    s["from"][i] = np.eye(3, dtype=np.float32)[s["axis"][i]]
    s["axis"][i] = (s["axis"][i] + rng.integers(1, 3)) % 3
    s["to"][i] = np.eye(3, dtype=np.float32)[s["axis"][i]]
    s["swing"][i], s["flare"][i] = 0.0, 1.0
    s["goal"][i] = rng.choice([0.9, 1.2, 1.5, 1.8, 2.1, 2.35])


def render(f, rgb):
    s, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    h = s["hero"]
    score = s["score"].follow(f, h)
    ear, span, beats = score.ear, score.span, f.dt / score.span
    y, rng = g.up, f.cube.rng
    if f.discontinuity:
        s.update(key=99.0, limp=0.0, crank=1.0, calm=0.0)
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))

    s["since"] += beats
    squelch = f.pad["squelch"].pressed or h.note and s["since"] > 0.22
    ease("calm", float(score.calm > 4 and score.opened > 12), 1.5, 0.2)
    calm = s["calm"]
    s["awake"] = 8.0 if score.drops else min(8, 1 + score.opened // 8)
    if score.drop or f.pad["key"].pressed:
        s["key"], s["limp"], s["crank"] = 0.0, 1.0, 0.0
        s["way"] = np.array([(1.0, 0.45, 0.75), (-0.8, 0.6, 0.9)][score.drops % 2])
    s["key"] += beats
    # Limp for the first eight bars, and again for every fourth scene
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus") or not f.track
    loose = score.since < 24 or (score.drops > 0 and score.scene % 4 == 2 and chorus and score.since < 500)
    ease("limp", max(float(loose), f.pad["flop"].held), 0.15, 0.8)
    limp = s["limp"]
    if ear.beat:
        s["slap"] = 1.0
        s["tick"] += 1
    s["slap"] *= np.exp(-beats / 0.35)

    # --- the machine: one joint per squelch ------------------------------------
    if squelch:
        s["since"] = 0.0
        awake = int(s["awake"])
        i = WAKE[s["turn"] % awake]
        s["turn"] += 1
        crank(s, rng, i)
        if score.storm > 0.6 and awake == 8:  # in a drop the one across the cube answers
            crank(s, rng, 7 - i)
        s["crank"] = min(1.0, s["crank"] + 1 / 12)
    s["flare"] *= np.exp(-beats / 0.45)
    s["swing"] = np.minimum(1, s["swing"] + beats / 0.3)
    s["long"] += (s["goal"] - s["long"]) * (1 - np.exp(-beats / 0.12))
    stiff = (1 - limp) * (1 - calm)
    if stiff > 0.02:
        a = s["swing"] * np.pi / 2
        way = (s["from"] * np.cos(a)[:, None] + s["to"] * np.sin(a)[:, None]).astype(np.float32)
        up = WAKE[:int(s["awake"])]
        gone = np.stack([s["reach"][i] @ way[i] for i in up], 1)
        long = s["long"][up].astype(np.float32)
        on = (s["far2"][:, up] - gone * gone < 0.096) & (gone < long) & (gone > 0.42)
        # Segmented like bamboo, and the tip is a bright bud
        joint = (gone % 0.42) > 0.055
        tip = on & (gone > long - 0.16)
        fresh = (0.40 + 0.60 * s["flare"][up]).astype(np.float32)
        stem = (on * joint * fresh).max(axis=1)
        rgb += c["mint"] * (stem * stiff * alive * k["stems"])[:, None]
        rgb += c["cream"] * ((tip * fresh).max(axis=1) * stiff * alive * 0.8)[:, None]

    # --- rubber hose: posts hang and sway, then climb back a notch at a time --------------
    if limp > 0.02:
        s["phase"] += beats * 0.5
        flip = score.drops % 2 == 0 and score.drops > 0
        high = 1 - y if flip else y
        tall = 0.3 + 0.7 * np.floor(s["crank"] * 6) / 6
        # each hose bulges as the bass pushes a lump along it
        lump = np.sin(2 * np.pi * (1.5 * high - 2 * s["phase"] + 0.25 * g.quarter))
        top = tall * (0.82 + 0.18 * np.sin(2 * np.pi * (s["phase"] + 0.25 * g.quarter)) * k["wobble"])
        hose = g.post & (high < top) & (lump > -0.25 - 0.9 * h.level)
        rgb += c["coral"] * (hose * limp * alive * (0.45 + 0.55 * h.level) * k["stems"])[:, None]
        # The slap: loose ends thrown flat along the floor from every corner, snaking back in
        floor = (high < 0.13) & ~g.post
        lash = g.arm < 0.25 + 0.75 * s["slap"]
        side = ((g.near + s["tick"]) % 2 == 0) | (score.since < 4)  # the first ones all hit together
        rgb += c["coral"] * (floor * lash * side * limp * alive * (0.25 + 0.85 * s["slap"]))[:, None]
        end = floor & side & (np.abs(g.arm - 0.25 - 0.75 * s["slap"]) < 0.09)
        rgb += c["cream"] * (end * limp * alive)[:, None]

    # --- the knuckles -------------------------------------------------------------
    awake = np.zeros(8)
    awake[WAKE[:int(s["awake"])]] = 1.0
    glow = (awake * (0.13 + 1.0 * s["flare"]))[g.near] * (g.gaps.min(axis=1) < 0.155)
    rgb += c["brass"] * (glow * alive * k["brass"] * (1 - 0.7 * calm))[:, None]

    # --- the wind-up key ---------------------------------------------------------------
    near = np.clip(1 - score.togo / 32, 0, 1) if score.togo < 90 else ear.lift
    s["wind"] += beats * (0.05 + 0.30 * near + 0.12 * h.level) * (1 if s["key"] > 6 else 6)
    if calm > 0.02:
        # Two broad wings, turning: a bow that sweeps the posts and rails
        p = turned(f.cube.xyz, 2 * np.pi * np.round(s["wind"] * 12) / 12 * 0.5 + 0.4, 0.0, 0.5)
        wing = (np.abs(p[:, 2]) < 0.24) & (np.abs(p[:, 1]) < 1.0) & (np.abs(p[:, 0]) > 0.4)
        rim = wing & (np.abs(p[:, 1]) > 0.78)
        rgb += c["brass"] * (wing * calm * alive * (0.4 + 0.6 * h.level))[:, None]
        rgb += c["cream"] * (rim * calm * alive * 0.7)[:, None]
    rgb *= score.light
    if s["key"] < 5:
        go = s["key"]
        p = turned(f.cube.xyz, 2.6 * go, 0.6 + 3 * go, 0, at=s["way"] * (go * 0.6 - 0.5))
        size = 0.75 + 0.2 * go
        shape = np.minimum(donut(p - np.array([size, 0, 0], np.float32), size, 0.27), donut(p + np.array([size, 0, 0], np.float32), size, 0.27))
        shape = np.minimum(shape, box(p, 0.2, 1.3, 0.2))
        hit = (shape < 0.03).astype(np.float32) * np.clip(5 - go, 0, 1)
        rgb *= (1 - hit)[:, None]
        rgb += c["brass"] * (hit * 1.1)[:, None] + c["cream"] * (hit * (np.abs(shape) < 0.05) * 0.5)[:, None]
    f.light("squelch", c["mint"], 0.2 + 0.8 * h.level)
    f.light("key", c["brass"], 0.2 + 0.8 * near)
