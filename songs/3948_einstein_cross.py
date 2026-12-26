"""One star, seen four times. Something heavy and dark hangs in the middle of the cube. You never see
it, only the thin blue lines that it pushes apart, and the four ice-blue images burning in a cross
round it on the front. They look like quadruplets, but the piano gives them away: each plays every note a
moment after the last, because its light came the long way round. As the weight drifts, two of the images slide
together into a corner and blaze apricot, then part again.

On the drop it all lines up: the four smear along the frame and close into one perfect ring. From then on the
ring breathes with the kick, breaking into arcs and closing again while it turns. The snare shows
the cross that shouldn't be there, in the four corners. Then the double turns up: the ring at the back
is the same one in apricot, turning the other way, and later the two halves trade places every beat.
"""

import numpy as np

from cube_dance.program import colour
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Doppelgaenger", "artist": "Haywyre", "bpm": 105.0, "seconds": 235}
SWATCHES = {"ice": "#2aa4ff", "star": "#d4efff", "apricot": "#ff8a3c", "deep": "#1631a8"}
STEPS = 1440  # the ring is worked out on this many places, then handed to the lights
LATE = np.array([0.0, 0.5, 1.0, 1.5])  # beats each image is behind the first


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis].astype(np.float32)
    angle = np.arctan2(at.y, at.x).astype(np.float32)
    front, back = np.flatnonzero(at.z > 0.72), np.flatnonzero(at.z < -0.72)
    # Lines straight across the frame, pushed away from the middle of every edge by the weight
    bent = along + 0.55 * np.sign(along) * np.exp(-np.square(along / 0.5)) * np.minimum(1, np.abs(along) * 8)
    return {
        "hero": Hero("stab", 310, 1500), "score": Score(), "at": at,
        "front": front, "back": back, "ring": ((np.arange(STEPS) + 0.5) / STEPS * TAU).astype(np.float32),
        "a_front": (angle[front] % TAU / TAU * STEPS).astype(int) % STEPS,
        "a_back": (np.arctan2(at.y, -at.x)[back] % TAU / TAU * STEPS).astype(int) % STEPS,
        "bent": bent.astype(np.float32), "hole": np.abs(along) < 0.16, "side": np.flatnonzero((axis == 2) & ~at.corner),
        "depth": ((1 - at.z) / 2).astype(np.float32), "near": np.where(at.z > 0.5, 1.0, 0.55).astype(np.float32),
        "notes": [], "turn": 0.0, "drift": 0.0, "orbit": 0.0, "beat": 9.0, "ghost": 0.0, "swap": 0, "waves": [],
        "c": {k: colour(v) for k, v in SWATCHES.items()},
    }


def apart(angle, places):
    """How far every light is from every place on the ring, in radians."""
    return np.abs((angle[:, None] - np.asarray(places, np.float32) + np.pi) % TAU - np.pi)


def arc(gap, half):
    """A hard-ended arc."""
    return np.clip((half - gap) * 22 + 0.5, 0, 1)


def render(f, rgb):
    m, h, c = f.state, f.state["hero"], f.state["c"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["notes"], m["waves"] = [], []
        m.update(ghost=0.0, beat=9.0)
    alive = min(1.0, 3 * f.energy)
    full = float(np.clip(2 * max(s.storm, s.drive * (s.drops > 0)) - 0.8, 0, 1))
    scene = (s.scene + 2 * (s.drops > 1)) % 3
    drive = s.drive

    m["beat"] += beats
    if ear.beat:
        m["beat"], m["swap"] = 0.0, m["swap"] + 1
        m["waves"] = m["waves"][-2:] + [0.0]
    kick = float(np.exp(-m["beat"] / 0.40))
    m["ghost"] = 1.0 if ear.snap else m["ghost"] * np.exp(-beats / 0.30)
    m["drift"] += beats * (0.05 + 0.20 * drive)
    m["orbit"] += beats / 16
    m["turn"] += beats * full * (0.16 + 0.25 * ear.rumble)
    m["notes"] = [n + beats for n in m["notes"] if n + beats < 4][-10:]
    if h.note:
        m["notes"].append(0.0)

    # Every image answers each note, one after the other
    played = np.zeros(4)
    for age in m["notes"]:
        gone = age - LATE
        played = np.maximum(played, np.where(gone >= 0, np.exp(-np.maximum(gone, 0) / 0.42) * (1 - 0.12 * LATE), 0))
    played[0] = max(played[0], 0.8 * h.level * h.on)

    # --- the lines it bends ------------------------------------------------------------------
    wave = (m["bent"] * 3.2 + m["drift"]) % 1.0
    lines = (wave < 0.13 + 0.17 * ear.rumble * drive) & ~m["hole"]
    glow = lines * m["near"] * alive * (0.38 + 0.45 * ear.rumble * drive) * (1 - 0.55 * full)
    rgb += c["deep"] * (glow * 1.5)[:, None]
    # Each kick rolls away into the depth along the side rails
    side, depth = m["side"], m["depth"]
    m["waves"] = [w + beats for w in m["waves"] if w + beats < 1.6]
    for w in m["waves"]:
        band = np.clip(1.5 - np.abs(depth[side] - w * 0.8) / 0.09, 0, 1)
        rgb[side] += c["ice"] * (band * drive * alive * (0.9 - 0.4 * w))[:, None]

    # --- where the four images are --------------------------------------------------------------
    cycle = m["orbit"] % 1.0  # sixteen beats: the weight drifts out to one corner and comes back
    lean = max(0.0, np.sin(TAU * cycle)) ** 1.5 * (1 - full)
    pair = int(m["orbit"]) % 4
    places = np.array([1.0, 2.0, 3.0, 0.0]) * TAU / 4
    first, second = (0, 3) if pair == 0 else (1, 0) if pair == 1 else (2, 1) if pair == 2 else (3, 2)
    places[first] -= lean * TAU / 8
    places[second] += lean * TAU / 8
    warm = np.zeros(4)
    warm[[first, second]] = np.clip(lean * 3 - 1.8, 0, 1)
    places = places + m["turn"]
    calm_arc = 0.13 + 0.09 * played + (0.20 * kick + 0.04) * drive
    join = np.clip(s.since / 0.8, 0, 1) if s.since < 6 else 1.0
    breath = 0.24 + 0.36 * kick
    if s.since < 6:  # held shut as one whole ring to begin with
        breath = max(breath, 0.80 * np.clip((6 - s.since) / 2, 0, 1))
    storm_arc = 0.15 + (breath - 0.15) * join
    if scene == 2 and s.since >= 6:  # opposite halves trade places
        mine = np.array([1, 0, 1, 0]) if m["swap"] % 2 else np.array([0, 1, 0, 1])
        storm_arc = np.where(mine, 0.36 + 0.34 * kick, 0.10)
    half = calm_arc * (1 - full) + storm_arc * full

    front, back = m["front"], m["back"]
    ring = m["ring"]
    gap = apart(ring, places)
    images = arc(gap, half)
    body = 0.45 + 0.30 * kick * drive + 0.25 * full
    level = np.minimum(1.2, body + 0.7 * played)
    cold = (images * (level * (1 - warm))).max(axis=1)
    hot = (images * (level * warm * 1.4)).max(axis=1)
    show = c["ice"] * cold[:, None] + c["apricot"] * hot[:, None]

    # The cross that shouldn't be there
    ghosts = arc(apart(ring, places + TAU / 8), 0.10 + 0.08 * full).max(axis=1)
    ghosts = ghosts * m["ghost"] * (0.15 + 0.75 * drive)
    show = show + (c["ice"] * (1 - full) + c["apricot"] * full) * ghosts[:, None]

    # --- the double, behind: the same ring the other way round -------------------------------------
    rgb *= s.light
    if full > 0.02:
        strong = (0.75 if scene else 0.45) * full * s.light * alive
        size = np.full(4, 0.16 + 0.34 * (1 - kick)) if scene != 2 else 0.48 - np.minimum(0.40, half * 0.6)
        twin = arc(apart(ring, places), size).max(axis=1)
        rgb[back] += (c["apricot"] * (twin * strong)[:, None])[m["a_back"]]
        if scene == 1:  # and it leaks through to the front, turning against the ring
            between = arc(apart(ring, TAU / 8 - m["turn"] * 2 + np.arange(2) * TAU / 2), 0.26).max(axis=1)
            show = show * (1 - 0.95 * between * full)[:, None]
            show = show + c["apricot"] * (between * full * (0.65 + 0.5 * kick))[:, None]

    # --- everything lines up --------------------------------------------------------------------------
    if s.since < 3:
        flare = float(np.exp(-s.since / 0.9))
        show = show + c["star"] * (images.max(axis=1) * flare * 0.8)[:, None]
        shed = np.clip(1.5 - np.abs(depth[side] - s.since * 0.5) / 0.16, 0, 1)
        rgb[side] += c["apricot"] * (shed * 1.1)[:, None]

    # --- the piano: a white-hot core in each image, in turn ----------------------------------------------
    core = (arc(gap, 0.05 + 0.07 * played) * np.clip(played * 1.3, 0, 1)).max(axis=1)
    show = show * (s.light * alive * (1 - 0.18 * h.shine)) + c["star"] * (core * alive * s.hero_light * 1.1)[:, None]
    rgb[front] += show.astype(np.float32)[m["a_front"]]
