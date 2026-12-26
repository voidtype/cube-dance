"""An albatross asleep over a winter ocean. One very long white line, two edges of the cube from tip to tip
and bent where it turns a corner, rocks and glides along the top and never flaps: each note of the lead only
sends a shiver from its back out to its dark wingtips. Under it ink-black swells heave, seen as cold crests
sliding up and down the posts. In a breakdown the sea lies down flat and the bird hardly moves. The drop
stands the sea up in two ribbed steel walls with a black trough between them; the line leans over on one tip,
plunges down a post and slices round the cube on a slant. The bass heaves the walls. Every eight bars the
trough turns a quarter; the second drop flies the other slant, and its walls march instead of climbing.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Halcyon", "artist": "Noisia", "bpm": 172.0, "seconds": 365}
SWATCHES = {"feather": "#fff8ee", "tip": "#2238ff", "ink": "#04107a", "steel": "#3f83b8", "foam": "#8ff4ff"}
KNOBS = {"swell": Knob(1.0, 0.2, 1.6), "glide": Knob(1.0, 0.2, 2.0)}
PADS = {"plunge": Pad("fire", "feather"), "walls": Pad("hold", "steel")}
LEVEL = (2, 3, 7, 6)  # flat, along the top
SLANT = ((2, 3, 1, 5, 4, 6), (6, 7, 5, 1, 0, 2))  # over on one tip: six edges, each round a different corner


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    m = float(np.abs(cube.corner_xyz).max())
    legs = []
    for loop in (LEVEL, *SLANT):
        legs.append([(k, *cube.route(a, loop[(k + 1) % len(loop)])) for k, a in enumerate(loop)])
    return {"hero": Hero("lead", 300, 1300), "bass": Hero("bass"), "score": Score(), "m": m, "x": x, "y": y, "z": z,
            "legs": legs, "wall": [np.abs(x) > m - 0.33, np.abs(z) > m - 0.33], "low": y < 0.33 - m,
            "one": 1.5 * x + 0.8 * z, "two": 1.9 * z - 1.1 * x,
            # what's going on
            "sea": 0.0, "heave": 0.3, "at": [0.5, 0.3], "roll": 0.0, "sway": 0.0, "rush": 0.0, "bank": 0.0,
            "shiver": [], "stand": 0.0, "climb": 0.0, "since": 99.0, "side": 0}


def ease(now, goal, beats, slow):
    return now + (goal - now) * (1 - np.exp(-beats / slow))


def wing(st, loop, middle, roll, shivers, glow):
    """The long line on one of the loops: its white part and its dark tips."""
    white, tip = np.zeros((2, len(st["x"])), np.float32)
    n = len(st["legs"][loop])
    for k, where, along in st["legs"][loop]:
        far = (k - middle + n / 2) % n - n / 2
        if far > 1.6 or far < -2.6:
            continue
        d = far + along
        span = np.where(d > 0, 0.88 + 0.26 * roll, 0.88 - 0.26 * roll)  # the lower wing looks longer
        out = np.abs(d) / span
        light = np.full(len(d), glow, np.float32)
        for age in shivers:
            light += 0.6 * np.exp(-age / 1.2) * np.clip(1.5 - np.abs(out - age * 0.75) / 0.09, 0, 1)
        light += 0.4 * (np.abs(d) < 0.09)  # its back
        white[where] = np.maximum(white[where], light * (out < 0.8))
        tip[where] = np.maximum(tip[where], (out > 0.84) & (out < 1.0))
    return white, tip


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, m, beats = s.ear, st["m"], f.dt / s.span
    bass = st["bass"].hear(f.audio, ear, f.dt, s.span)
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st["shiver"], st["rush"] = [], 0.0
    awake = min(1.0, 0.3 + 2.5 * f.energy)
    plunge = s.drop or f.pad["plunge"].pressed
    st["since"] = 0.0 if plunge else st["since"] + beats
    wild = bool(s.drops and (s.storm > 0.6 or s.since < 20)) or f.pad["walls"].active
    st["side"] = (s.scene + s.drops) % 2
    slant = max(0, s.drops - 1) % 2

    # --- the swell
    st["sea"] += beats * (0.05 + 0.05 * s.drive)
    st["heave"] = ease(st["heave"], (0.1 + 0.3 * s.drive + 0.12 * ear.rumble) * f.knob["swell"], beats, 4.0)
    st["stand"] = 0.0 if s.drop else ease(st["stand"], float(wild), beats, 0.7 if wild else 3.0)
    st["climb"] += beats * (0.22 + 0.25 * bass.level)
    a, big = float(2 * np.pi * (st["sea"] % 1)), st["heave"]
    calm = float(1 - st["stand"])
    foam, ink, steel = np.zeros((3, len(x)), np.float32)
    if calm > 0.02:
        wave = np.sin(st["one"] - 2 * a) + 0.55 * np.sin(st["two"] + 3 * a)
        deep = float(big) * wave + float(0.12 - m + 1.1 * big) - y
        crest = np.clip(1.5 - np.abs(deep) / 0.06, 0, 1)
        shown = np.where(st["low"], (deep > 0.05) & (deep < 0.17), crest) * float(0.75 * calm * awake)  # along the floor the swell passes by
        foam, ink, steel = shown * 0.5, (deep > 0.06) * float(0.2 * calm * awake), shown * 0.4

    # --- the sea stood up: two ribbed walls and nothing between them
    if st["stand"] > 0.02:
        across, along = (x, z) if st["side"] == 0 else (z, x)
        wall = st["wall"][st["side"]]
        half = np.pi * st["climb"] * 0.5
        surge = 0.45 * bass.level
        high = np.where(across > 0, 0.55 + 0.75 * np.sin(half) + surge, 0.55 - 0.75 * np.sin(half) + surge)
        high = np.minimum(high, -m + st["since"] * 2.6) if st["since"] < 2 else high
        lip = wall * np.clip(1.5 - np.abs(high - y) / 0.07, 0, 1) + wall * (y > m - 0.33) * (high > m - 0.1) * 0.6
        way = np.sign(across) * along
        rib = (0.75 * y + 0.35 * np.abs(along) - st["climb"]) if slant == 0 else (0.3 * y + 0.8 * way - st["climb"])
        rib = rib % 0.62
        sheet = wall * (y < high) * (rib < 0.19)
        edge = wall * (y < high) * (rib < 0.05)
        steel = steel + sheet * (0.5 + 0.35 * bass.level + 0.2 * ear.thump) * st["stand"]
        foam = foam + (0.8 * np.minimum(lip, 1) + 0.6 * edge) * st["stand"]
        ink = ink + wall * (y < high) * 0.16 * st["stand"]

    # --- the bird. It's drawn last, but the sea goes dark round it
    if h.note:
        st["shiver"] = [*st["shiver"][-3:], 0.0]
    st["shiver"] = [age + beats for age in st["shiver"] if age < 3]
    st["sway"] += beats / 16
    roll = np.sin(2 * np.pi * st["sway"])
    st["roll"] = ease(st["roll"], roll * (1.0 if wild else 0.6), beats, 1.5)
    st["bank"] = ease(st["bank"], float(wild), beats, 0.12 if wild else 2.0)
    if plunge:
        st["rush"], st["at"][1] = 1.3, 1.0  # at the top of a post, about to go down it
    st["rush"] *= np.exp(-beats / 1.6)
    pace = f.knob["glide"] * (-1 if f.reverse else 1) * (0 if f.freeze else 1)
    st["at"][0] = (st["at"][0] + beats * pace * (0.02 + 0.05 * s.drive + 0.06 * np.cos(2 * np.pi * st["sway"]))) % 4
    st["at"][1] = (st["at"][1] + beats * pace * (0.24 + 0.12 * st["roll"] + st["rush"])) % 6
    glow = (0.55 + 0.25 * h.level) * awake
    white, tip = np.zeros((2, len(x)), np.float32)
    for loop, much in ((0, 1 - st["bank"]), (1 + slant, st["bank"])):
        if much > 0.03:
            p, q = wing(st, loop, st["at"][min(loop, 1)], st["roll"], st["shiver"], glow + 0.2 * (loop > 0))
            white, tip = np.maximum(white, p * much), np.maximum(tip, q * much)
    clear = (1 - np.clip(3 * np.maximum(white, tip), 0, 1)) * s.light
    white, tip = np.minimum(white, 1.2) * s.hero_light, tip * 0.9 * s.hero_light * awake
    rgb += np.stack((white, tip, ink * clear, steel * clear, foam * clear), 1).astype(np.float32) @ np.stack(
        [c[k] for k in ("feather", "tip", "ink", "steel", "foam")])
