"""A time capsule from 1998, dug up at midnight. Dull brown earth lies over the bottom of the cube; each
beat a spade takes a slanted cut of it away, and in one low corner the edges of a small ice-blue box show,
a little bigger with each cut. At the drop its lid tips over the whole frame and long pale paper blades
unfold one by one from a single hinge, like a fan. From then on the riff plays the fan: every note lights
one blade, low notes near the ground and high ones up over the top. Each new part hinges the fan on another
side: from the floor, from both sides at once so the blades mesh, standing on a post, hanging from above.
In the long breakdown the box floats open, turning, and only the notes' own blades hang in the dark.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, skin, turned

API = 1
SONG = {"title": "1998 (Victor Ruiz Extended Remix)", "artist": "Binary Finary", "bpm": 136, "seconds": 499}
SWATCHES = {"earth": "#8a4312", "ice": "#38b6ff", "paper": "#fff1dc", "lilac": "#8f7bff", "deep": "#123a8c"}
KNOBS = {"riff": Knob(1.0, 0, 1.5), "paper": Knob(1.0, 0, 1.5)}
PADS = {"unfold": Pad("fire", "paper")}
BLADES = 7
CUTS = 32
SLICE = np.arange(20)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    right = np.pi / 2
    hinges = [np.arctan2(y + 1.4, x + 1.4), np.arctan2(1.4 - y, 1.4 - x), np.arctan2(1.4 - z, 1.4 - x),
              np.arctan2(1.4 - y, z + 1.4)]
    # the earth: slanted spade cuts, in the order they are dug
    g = Place(cube)
    slant = (g.around * 16 + 0.8 * (y + 1.35)) % 16
    lower = y < -0.92
    piece = np.floor(slant).astype(int) + 16 * lower
    order = np.concatenate([cube.rng.permutation(16), 16 + cube.rng.permutation(16)])
    turn = np.empty(CUTS, int)
    turn[order] = np.arange(CUTS)
    level = y < -0.70 + 0.16 * np.sin(5 * g.around * 2 * np.pi)
    crumb = (slant % 1.0) > 0.52
    capsule = np.max(np.abs(p - cube.corner_xyz[5]), axis=1)  # one low corner, growing along its three edges
    return {"lead": Hero("lead", 300, 1000), "score": Score(), "at": g, "p": p,
            "fans": [(h / right * BLADES).astype(np.float32) for h in hinges],
            "turn": turn[piece], "earth": level & crumb, "capsule": capsule,
            "lid": np.arctan2(1.4 - y, z + 1.4).astype(np.float32),
            "dug": 0.0, "fall": 9.0, "lit": np.zeros(BLADES), "last": 0, "out": 0.0, "layout": -1, "spin": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    lead = st["lead"]
    s = st["score"].follow(f, lead)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dug"], st["layout"] = 0.0, -1
        st["lit"][:] = 0
    storm = s.storm if s.drops else 0.0
    quiet = 1 - storm
    st["spin"] += beats * 0.035 * (-1 if f.reverse else 1)
    st["out"] += beats

    # Every note lights a blade. The same note again moves on by one, so each one is seen.
    st["lit"] *= np.exp(-beats / (0.45 if storm > 0.5 else 0.8))
    if lead.note:
        now = min(BLADES - 1, int(lead.pitch * BLADES))
        if now == st["last"]:
            now = (now + 1) % BLADES
        st["last"] = now
        st["lit"][now] = 1.0
    elif lead.on:
        st["lit"][st["last"]] = max(st["lit"][st["last"]], 0.85 * lead.level)

    # --- the dig, until the first drop
    if not s.drops:
        if ear.beat:
            st["dug"], st["fall"] = min(CUTS, st["dug"] + 0.5), 0.0
        st["fall"] += beats
        gone = int(st["dug"])
        keep = st["turn"] >= gone
        this = st["turn"] == gone
        rgb += c["earth"] * ((st["earth"] & keep) * (0.45 + 0.30 * ear.thump))[:, None]
        rgb += c["paper"] * ((st["earth"] & this) * 0.8 * np.exp(-st["fall"] / 0.4))[:, None]
        size = 0.42 + 0.55 * st["dug"] / CUTS
        near = st["capsule"] < size
        rim = st["capsule"] > size - 0.10
        rgb[near] = 0
        rgb += c["ice"] * (near * (0.30 + 0.45 * rim + 0.4 * ear.thump))[:, None]

    # --- between the drops the open box floats and turns
    elif quiet > 0.02:
        yaw = st["spin"] * 2 * np.pi
        d = box(turned(st["p"], yaw, 0.55, 0.35), 1.12, 1.12, 1.12)
        rgb += c["ice"] * (skin(d, 0.08) * quiet * 0.95)[:, None]
        d = box(turned(st["p"], -yaw * 0.7, 0.2, 0.9), 0.98, 0.98, 1.5)
        rgb += c["deep"] * (skin(d, 0.08) * quiet)[:, None]

    # --- the fan
    layout = (s.drops - 1 + s.scene) % 4 if s.drops else 0
    if (layout != st["layout"] and storm > 0.5) or s.drop or f.pad["unfold"].pressed:
        st["layout"], st["out"] = layout, 0.0
    fans = [st["fans"][layout]] if layout != 1 else [st["fans"][0], st["fans"][1]]
    shown = np.clip(st["out"] * 2 - np.arange(BLADES) + 0.6, 0, 1)  # one more each half beat
    rest = 0.50 + 0.35 * ear.thump
    sheets = []
    for j, fan in enumerate(fans):
        # while it opens the blades are still squeezed together
        open_ = min(1.0, (st["out"] + 0.8) / 4.0)
        if layout == 3:
            open_ *= 0.82 + 0.18 * np.cos(np.pi * st["out"] / 8)  # it breathes
        # 20 slices to a blade: a thin sheet at rest, a wide white one while its note sounds
        thin, wide = np.abs(SLICE - 9.5) < (3 if len(fans) == 1 else 2), np.abs(SLICE - 9.5) < (7 if s.drops else 5)
        note = np.where(wide, st["lit"][:, None], 0) * (1.0 if s.drops else 0.6) * k["riff"]
        base = np.where(thin, (shown * rest)[:, None], 0) * storm * k["paper"] * (1 - 0.8 * np.minimum(note, 1))
        table = np.zeros((BLADES * 20 + 1, 3), np.float32)
        table[:-1] = (base[..., None] * c["ice" if j == 0 else "lilac"] + note[..., None] * c["paper"]).reshape(-1, 3)
        table[:-1][table[:-1].max(axis=1) < 0.13] = 0
        at = (fan * (20 / max(0.12, open_))).astype(np.int32)
        sheets.append(table[np.clip(at, 0, BLADES * 20)])
    rgb *= s.light
    for sheet in sheets:
        rgb += sheet * s.hero_light

    # --- the lid tips over, and the box it came from flares at its corner
    if s.since < 4:
        tip = np.pi / 2 * (s.since / 3) ** 1.6
        rgb += c["ice"] * ((np.abs(st["lid"] - tip - 0.06) < 0.13) * np.clip(4 - s.since, 0, 1))[:, None]
        rgb += c["paper"] * ((st["capsule"] < 1.0) * np.exp(-s.since / 0.9))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("unfold", c["paper"], 0.2 + 0.8 * lead.level)
