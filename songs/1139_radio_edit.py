"""Making a long strip of paper short. A cream ribbon with chattering teal ticks hangs over the front of the
cube from the middle of the top bar, down both posts and off into the depth: far too long for the slot. Two
tangerine hands close in on the middle, the ribbon is sucked up between them, there's a crease, and the loop
is a piece shorter. Fold, crease, tuck, until just one fat pleat is left. The drop is that pleat bursting
open: tangerine folds with teal backs run out over the frame and squash flat on every kick like a concertina,
and the bass makes them shake. Every eight bars it's folded round another middle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Radio Edit", "artist": "Ian Carey Project", "bpm": 128.0, "seconds": 205}
SWATCHES = {"cream": "#ffe6b8", "teal": "#00b8a4", "tangerine": "#ff6a00"}
KNOBS = {"shake": Knob(1.0, 0.0, 2.0), "squash": Knob(1.0, 0.2, 1.4)}
PADS = {"crease": Pad("fire", "cream"), "back": Pad("hold", "teal")}
LONG = 4.1  # the whole ribbon from its middle to one end, in half edges


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    along = np.abs(p).argmin(axis=1)
    snapped = np.where(p >= 0, 1.0, -1.0)
    rows = np.arange(cube.n)
    snapped[rows, along] = p[rows, along]
    x, y, z = snapped.T
    sideways = along == 0

    def middle(height):  # the way along the frame from the middle of a front bar, in half edges
        drop = 1 - y * height
        home = sideways & (z > 0) & (drop < 0.5)
        return np.where(home, np.abs(x), drop + (1 - z) + 1 + (1 - np.abs(x))).astype(np.float32)

    top, low = middle(1), middle(-1)
    # and from two opposite corners of the front at once
    one = (1 + x) + (1 - y) + (1 - z)
    two = (1 - x) + (1 + y) + (1 - z)
    return {
        "hero": Hero("bass", 60, 320), "score": Score(), "at": g,
        "ways": [top, low, np.minimum(one, two).astype(np.float32)],
        "x": np.abs(x).astype(np.float32), "sideways": sideways,
        "weight": np.where(z > 0.72, 1.0, 0.5).astype(np.float32),
        "clock": 0.0, "feed": 0.0, "crease": 0.0, "folds": 0, "size": LONG, "hands": 1.0,
        "kick": 0.0, "snap": 0.0, "hot": 0.0, "wobble": 0.0, "open": 9.0, "jump": 9.0,
    }


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    weight = st["weight"]
    if f.discontinuity:
        st.update(clock=0.0, folds=0, size=LONG, crease=0.0, kick=0.0, snap=0.0, open=9.0)
    if s.drop:
        st["open"], st["clock"], st["folds"] = 0.0, 0.0, 0
    if ear.beat:
        st["kick"] = 1.0
    if ear.snap:
        st["snap"] = 1.0
    if h.note:
        st["jump"] = 0.0
    st["kick"] *= np.exp(-beats / 0.42)
    st["snap"] *= np.exp(-beats / 0.35)
    st["crease"] *= np.exp(-beats / 0.6)
    st["open"] += beats
    st["jump"] += beats
    kick, snap, drive = st["kick"], st["snap"], s.drive
    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    goal = max(s.storm if s.storm > 0.7 else 0.0, drive * (kind == "outro" and s.drops > 0))
    st["hot"] += (goal - st["hot"]) * (1 - np.exp(-beats / (0.05 if s.drop else 1.5)))
    hot = st["hot"] if s.since > 0.5 else 1.0

    # --- fold, crease, tuck: one fold a bar with the drums, one in four bars without
    turn = 4.0 if drive > 0.4 else 16.0
    st["clock"] += beats
    if st["clock"] >= turn or f.pad["crease"].pressed:
        st["clock"] = 0.0
        st["crease"] = 1.0
        st["folds"] = (st["folds"] + 1) % 8
    size = LONG - 0.5 * st["folds"]
    if s.togo < 32:  # the slot is getting close: no new ribbon now
        size = min(size, 0.22 + 3.4 * np.ceil(s.togo / 4) / 8)
    st["size"] += (size - st["size"]) * (1 - np.exp(-beats / 0.22))
    phase = st["clock"] / turn
    if drive > 0.4:  # the hands step in on the beat
        whole = np.floor(phase * 4)
        phase = (whole + min(1.0, 3 * (phase * 4 - whole))) / 4
    st["hands"] += (1.0 - 0.94 * phase - st["hands"]) * (1 - np.exp(-beats / 0.08))
    hands = max(0.05, st["hands"])
    st["feed"] += beats * (0.12 + 0.30 * drive) + 0.9 * beats * kick * drive
    st["wobble"] += beats * 2.0
    shake = k["shake"] * h.level * drive * 0.075 * np.sin(2 * np.pi * st["wobble"])

    # --- the ribbon
    cool = (1 - hot) * alive
    if cool > 0.01:
        way = st["ways"][0]
        # between the hands the same paper is pressed into less and less room
        press = np.where(way < hands, way / hands, way + 1 - hands)
        ticks = ((press + st["feed"] + 2 * shake) * 4.4) % 1.0
        paper = np.clip((st["size"] - way) * 14, 0, 1) * weight
        tick = ticks < 0.32
        gap = (ticks >= 0.32) & (ticks < 0.72)
        mid = 1 - 0.75 * np.clip(way - 0.4, 0, 1) * kick * drive
        cream = paper * ~tick * ~gap * mid * (0.30 + 0.20 * (1 - drive) + 0.45 * kick * drive)
        rgb += c["cream"] * (cream * cool)[:, None]
        rgb += c["teal"] * (paper * tick * cool * (0.50 + 0.65 * snap + 0.4 * h.level * drive))[:, None]
        # the cut end of the ribbon is a hard bright line
        rgb += c["cream"] * ((np.abs(way - st["size"]) < 0.045) * weight * cool)[:, None]
        # two hands, on every bar that runs across
        off = np.abs(st["x"] - hands)
        grip = st["sideways"] * np.clip((0.12 - off) * 20, 0, 1) * weight
        rgb += c["tangerine"] * (grip * cool * (0.8 + 0.5 * kick))[:, None]
        rgb += c["cream"] * ((way < 0.10 + 0.75 * (1 - st["crease"])) * (way > 0.55 * (1 - st["crease"]))
                             * st["crease"] * cool * 1.2)[:, None]

    # --- the pleat bursts open
    if hot > 0.01:
        way = st["ways"][s.scene % 3]
        width = (0.58 + 0.10 * (s.scene % 2)) * (1 - 0.48 * k["squash"] * kick)
        wide = min(6.2, 0.35 + 2.6 * st["open"])  # it runs out over the frame in two beats
        coming = np.clip((wide - way) * 10, 0, 1)
        place = way / width + 2.4 * shake + 0.16 * st["feed"]
        fold = np.floor(place)
        inside = place - fold
        face = fold.astype(np.int32) % 2 == 0
        back = 1.0 if f.pad["back"].held else snap
        # paper leaning away gets darker towards its crease
        lean = np.clip(1.15 - 0.75 * inside, 0, 1) * (inside < 0.68)
        amp = hot * alive * coming * weight * 1.15
        rgb += c["tangerine"] * (face * lean * amp * (0.62 + 0.55 * kick))[:, None]
        rgb += c["teal"] * (~face * (inside > 0.58) * (weight > 0.9) * amp * (0.08 + 1.0 * back))[:, None]
        rgb += c["cream"] * ((inside < 0.13) * face * amp * (0.45 + 0.6 * kick))[:, None]
        rgb += c["cream"] * ((np.abs(way - wide) < 0.16) * hot * alive * (wide < 6))[:, None]

    rgb *= s.light
    # --- each bass note cracks a crease along the paper, out from the middle
    if st["jump"] < 1.0 and drive > 0.3:
        way = st["ways"][s.scene % 3 if hot > 0.5 else 0]
        at = 3.4 * st["jump"]
        reach = way < (6.2 if hot > 0.5 else st["size"])
        line = np.clip((0.11 - np.abs(way - at)) * 25, 0, 1) * reach
        rgb += c["cream"] * (line * weight * alive * s.hero_light * (1 - st["jump"]) ** 0.6)[:, None]
    f.light("crease", c["cream"], 0.2 + 0.8 * st["crease"])
