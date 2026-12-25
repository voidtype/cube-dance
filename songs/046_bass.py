"""The cube is one subwoofer and the bass is its voice coil. Every bass note throws a paper cone along
the box: the frame is lit only where the cone cuts it, and the distance it has travelled fills in deep blue.

1. Standby: a red amp light in one corner, the only thing never switched off. It flares when the cone
   over-travels, and it's what is left in the blackout before a drop.
2. The driver is built rail by rail: the intro gives the cone one rail, then two, then all four.
3. The grille: a perforated square in front of the cone. Snares rattle its holes sideways.
4. Dust: with the power down, copper grains settle on the frame into the still points of a slow
   standing wave, as sand does on a plate, and hop to a new pattern as the bass changes.
The drop punches the cone through its grille, which flies off down the box as a ring of holes. Every eight
bars the box is stood another way: facing you, firing up, then two cones back to back. From the second
drop the cone is blown: a slice is torn out of it, its lips glow hot copper, and the tear goes round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Bass", "artist": "A.M.C", "bpm": 174, "seconds": 275}
SWATCHES = {"box": "#0018d8", "paper": "#9fdcff", "coil": "#ff6a1c", "standby": "#ff0818"}
HALF = 1.3


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    ways = []
    # depth runs from the magnet (-1.3) to the grille (1.3), whichever way the box is stood
    for depth, a, b in ((z, x, y), (y, z, x), (2 * np.abs(x) - HALF, y, z)):
        flat = np.maximum(np.abs(a), np.abs(b))
        ways.append({"depth": depth, "bow": 0.95 * (np.hypot(a, b) - HALF),
                     "turn": np.arctan2(b, a) / (2 * np.pi) % 1.0,
                     "rail": (a > 0) * 1 + (b > 0) * 2,
                     "hole": np.where(np.abs(a) > np.abs(b), b, a),
                     "rim": (depth > 1.12) & (flat > 1.0)})
    lamp = np.linalg.norm(cube.xyz - cube.corner_xyz[5], axis=1)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "ways": ways, "lamp": lamp,
            "sum": x + y + z, "u": -0.8, "v": 0.0, "mean": 0.4, "rattle": 0.0, "shake": 0.0,
            "tear": 0.0, "mode": 2.0, "want": 2.0, "over": 0.0, "note": 0.0, "phase": 0.0, "way": 0}


def render(f, rgb):
    S, c = f.state, f.colour
    h, g = S["hero"], S["at"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        S.update(u=-0.8, v=0.0, rattle=0.0, over=0.0, note=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    torn = s.drops >= 2 and storm > 0.4

    # --- the voice coil: a weight on a spring, thrown by what the bass does -----------------
    S["mean"] += (h.pitch - S["mean"]) * (1 - np.exp(-beats / 12))
    if h.note:
        S["note"] = 1.0
        S["v"] += 3.0
    if ear.beat:
        S["v"] += 10.0 if storm > 0.4 else 5.5
    if s.drop:
        S["u"], S["v"] = -1.3, 16.0
    S["note"] *= np.exp(-beats / 0.5)
    goal = -0.85 + 0.3 * storm + (0.75 * h.level + 2.6 * (h.pitch - S["mean"])) * alive * (0.35 + 0.65 * max(drive, storm))
    step = min(beats, 0.25) / 4
    for _ in range(4):
        S["v"] += (22 * (goal - S["u"]) - 5.5 * S["v"]) * step
        S["u"] += S["v"] * step
    if S["u"] > 1.25:
        S["u"], S["v"] = 1.25, -0.3 * S["v"]
        S["rattle"] = 1.0
    S["u"] = max(S["u"], -1.25)
    u = S["u"]
    S["over"] = max(S["over"] * np.exp(-beats / 0.4), float(u > 0.5))

    # --- which way the box stands -----------------------------------------------------------
    S["way"] = (s.scene + (s.drops >= 2) * 2) % 3 if s.drops and storm > 0.3 else S["way"] if s.drops else 0
    w = S["ways"][S["way"]]
    depth = w["depth"]
    act = 3 if s.drops else min(2, s.opened // 16)
    rails = np.array([(1, 0, 0, 0), (1, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1)][act], np.float32)[w["rail"]]
    floats = float(np.clip((s.calm - 3) / 5, 0, 1)) * (1 - storm)

    # --- the travel: the cone's own path, from the magnet up to the paper --------------------
    cone = depth - (u + w["bow"])
    behind = np.clip(-cone / 0.03, 0, 1) * np.clip((depth + 1.12) / 0.03, 0, 1)
    wake = np.exp(np.minimum(cone, 0) / (0.42 + 0.3 * storm))
    paper = skin(cone, 0.13 + 0.07 * storm)
    hot = np.zeros_like(cone)
    if torn:  # a slice is gone and the lips of the tear glow
        S["tear"] = (S["tear"] + beats / 16) % 1.0
        gap = np.abs((w["turn"] - S["tear"] + 0.5) % 1.0 - 0.5)
        whole = gap > 0.15
        hot = np.clip(1 - np.abs(gap - 0.17) / 0.045, 0, 1) * (cone < 0.05)
        behind, paper = behind * whole, paper * whole
    power = alive * rails * (1 - 0.9 * floats)
    rgb += c["box"] * (behind * wake * power * (0.35 + 0.65 * h.level))[:, None]
    rgb += c["coil"] * (hot * alive * storm * (0.35 + 0.65 * S["note"]))[:, None]

    # --- the grille, and its holes shaking ---------------------------------------------------
    if ear.snap:
        S["rattle"] = 1.0
    S["rattle"] *= np.exp(-beats / 0.45)
    S["shake"] += beats * 3
    slip = 0.11 * S["rattle"] * np.sin(2 * np.pi * S["shake"])
    holes = ((w["hole"] + slip) / 0.26 % 1.0) < 0.42
    shown = S["rattle"] * (0.25 + 0.65 * storm) * alive * (1 - floats) * (act >= 1)
    rgb += c["paper"] * (w["rim"] * holes * shown)[:, None]
    # On the drop it's knocked off and flies back down the box
    if s.since < 6:
        off = 1.3 - 2.6 * np.clip((s.since - 0.5) / 4.5, 0, 1)
        ring = (np.abs(depth - off) < 0.13) * (holes | ~w["rim"])
        rgb += c["coil"] * (ring * (s.since > 0.4) * 1.1)[:, None]

    # --- dust on a still plate ----------------------------------------------------------------
    if floats > 0.01:
        S["want"] = 1.6 + 2.2 * float(np.clip(0.5 + 2 * (h.pitch - S["mean"]), 0, 1)) + (s.calm // 16 % 3) * 0.8
        S["mode"] += (S["want"] - S["mode"]) * (1 - np.exp(-beats / 2.5))
        S["phase"] += beats / 24
        wave = np.sin(S["mode"] * S["sum"] + 2 * np.pi * S["phase"])
        still = np.clip(1.6 - np.abs(wave) / 0.2, 0, 1) * (g.grain > 0.1 + 0.4 * h.level)
        rgb += c["coil"] * (still * floats * alive * (0.6 + 0.4 * h.level))[:, None]
    rgb *= s.light

    # --- the hero: the paper itself, cutting the frame ------------------------------------------
    bright = (0.45 + 0.35 * h.level + 0.5 * S["note"]) * s.hero_light
    rgb *= (1 - 0.8 * np.clip(paper * power, 0, 1))[:, None]
    rgb += c["paper"] * (paper * power * bright)[:, None]
    # Standby never goes out
    lamp = np.clip((0.30 + 0.16 * S["over"] - S["lamp"]) / 0.03, 0, 1)
    rgb *= (1 - lamp)[:, None]
    rgb += c["standby"] * (lamp * (0.55 + 0.45 * S["over"]))[:, None]
