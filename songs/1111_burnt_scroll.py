"""A scroll burnt solid two thousand years ago, read without opening it. It lies lengthways in the frame, a dark
lump, and one mint X-ray slice slides through from end to end, showing the coiled layers for a moment before they
fade. Now and then a gold stroke of a letter winks and is lost. On the drop the scroll unrolls in light, both ways
from the middle of the front, and the frame itself becomes straight Greek capitals, gamma, pi, iota, sigma, omicron,
a new one on every kick and snare, with a slice whipping across to read each line. Later the coil turns to face the
crowd and spins with the bass, embers at its heart."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "X-Ray - Metrik Remix", "artist": "Sub Focus/Thomas Mundell/Metrik", "bpm": 174, "seconds": 230}
SWATCHES = {"xray": "#2dffb4", "gold": "#ffc248", "ember": "#ff4208", "char": "#6b5a56", "flash": "#e8fff4"}
# Left, top, right and bottom of a wall: gamma, pi, iota, sigma (written like a C), omicron, and a half-read corner
LETTERS = np.array([(1, 1, 0, 0), (1, 1, 1, 0), (0, 0, 1, 0), (1, 1, 0, 1), (1, 0, 0, 0), (1, 1, 1, 1),
                    (0, 1, 1, 0), (1, 0, 1, 0)], np.float32)
TAU = 2 * np.pi


def strokes(a, y, depth):
    """The four sides of one wall as seen from outside."""
    on = depth > 0.76
    return np.stack([on & (a < -0.78), on & (y > 0.78), on & (a > 0.78), on & (y < -0.78)], 1).astype(np.float32)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    return {"hero": Hero("lead", 370, 1100), "score": Score(), "x": x, "y": y, "rng": cube.rng,
            "coil": (np.hypot(y, z) * 4.5 - np.arctan2(y, z) / TAU).astype(np.float32),     # seen from the side
            "face": (np.hypot(x, y) * 4.5 - 2 * np.arctan2(y, x) / TAU).astype(np.float32),  # seen end on
            "hub": (1.45 - np.hypot(x, y)).astype(np.float32),
            "round": (np.abs(np.arctan2(x, z)) / np.pi).astype(np.float32),
            "front": (z > 0.7).astype(np.float32),
            "walls": (strokes(x, y, z), strokes(-x, y, -z)),
            "seen": np.zeros(cube.n, np.float32), "at": -1.2, "way": 1.0, "turn": 0.0, "open": 9.0, "word": 0,
            "ink": 0.0, "whip": 9.0, "side": 1, "wink": np.zeros(4), "kick": 0.0, "flat": 0.0, "pen": np.zeros((2, 4), np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear, rng, x = st["hero"], s.ear, st["rng"], st["x"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["seen"][:] = 0
        st["wink"][:] = 0
        st["open"] = 9.0
    heard = min(1.0, f.energy * 4)
    near = float(np.clip(s.togo / 16, 0.0, 1.0))
    busy = max(s.storm, 0.9 * s.drive)
    read = s.drops > 0 or s.opened > 96                   # it stays shut until the first drop
    st["flat"] += ((busy > 0.55 and read) - st["flat"]) * (1 - np.exp(-beats / 0.5))
    if s.drop or ear.drop and s.since > 4:
        st["open"], st["flat"], st["word"] = 0.0, 1.0, 5
        st["ink"] = 1.0
    st["open"] = min(99.0, st["open"] + beats)
    flat = st["flat"]
    scene = s.scene % 3 if s.since < 900 else 0
    spin = scene == 2 and st["open"] > 16                 # the coil turned to face the crowd

    # The slice. It crawls from end to end while the scroll is shut, and whips across on the snare once it's open.
    pace = (2.4 / 16) * (1 + (s.togo < 32))
    st["at"] += st["way"] * beats * pace
    if abs(st["at"]) > 1.15:
        st["way"] = -np.sign(st["at"])
        st["at"] = 1.15 * np.sign(st["at"])
    st["whip"] += beats
    if ear.snap and flat > 0.5 and st["whip"] > 1.5:
        st["whip"], st["side"] = 0.0, -st["side"]
    st["turn"] += beats * (0.05 + 0.30 * ear.rumble * (0.3 + 0.7 * flat))
    seen = st["seen"]
    seen *= np.exp(-beats / 2.6)
    crawl = inside(np.abs(x - st["at"]) - 0.10, 0.03) * (1 - flat)
    whip = 0.0
    if st["whip"] < 1:
        whip = inside(np.abs(x - st["side"] * (2.6 * st["whip"] - 1.3)) - 0.15, 0.04) * flat
    np.maximum(seen, crawl, out=seen)

    # Shut: a charred lump, and the layers the slice has just been through
    if flat < 0.98:
        layer = (np.abs((st["coil"] - st["turn"]) % 1.0 - 0.5) < 0.19).astype(np.float32)
        shut = (1 - flat) * heard * (0.35 + 0.65 * near)
        rgb += (layer * (0.75 * seen) * shut)[:, None] * c["xray"]
        rgb += (layer * (0.10 + 0.32 * ear.rumble) * shut * st["front"])[:, None] * c["ember"]

    # Open: the frame is the writing. Kick and snare each bring the next letter.
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.6)
    if flat > 0.5 and (ear.kick or ear.snap) and st["open"] > 1.5 and st["ink"] < 0.5:
        st["word"] += 1
        st["ink"] = 1.0
    st["ink"] *= np.exp(-beats / (6.0 if st["open"] < 4 else 2.2))
    far = min(1.2, st["open"] / 2.5)
    out = st["round"] < far
    if flat > 0.02 and not spin:
        n = st["word"]
        both = scene == 1 or st["open"] < 8
        pen = st["pen"]                                   # each stroke fades out, never snaps off
        pen *= np.exp(-beats / 0.7)
        level = 0.42 + 0.58 * st["ink"]
        np.maximum(pen, np.stack((LETTERS[n % 8], LETTERS[(n + 3) % 8 if both else 2])) * level, out=pen)
        text = np.maximum((st["walls"][0] * pen[0]).max(axis=1), (st["walls"][1] * pen[1]).max(axis=1))
        text *= out * flat * heard * (0.3 + 0.7 * near)
        rgb += text[:, None] * (c["gold"] * (0.35 + 0.65 * st["ink"]) + c["ember"] * 0.5 * (1 - st["ink"]))
        # Behind the writing the layers still turn, on the walls the crowd sees through
        back = np.abs((st["coil"] - st["turn"]) % 1.0 - 0.5) < 0.05 + 0.10 * ear.rumble
        rgb += (back * (text < 0.05) * (1 - st["front"]) * 0.55 * ear.rumble * flat * near)[:, None] * c["xray"]
    elif flat > 0.02:
        ring = np.abs((st["face"] - 2 * st["turn"]) % 1.0 - 0.5) < 0.12 + 0.12 * ear.rumble
        rgb += (ring * (0.35 + 0.65 * st["front"]) * (0.35 + 0.65 * ear.rumble) * flat * heard * near)[:, None] * c["xray"]
        heart = inside(0.32 + 0.12 * (1 - st["kick"]) - st["hub"], 0.03) * st["kick"] * st["front"]
        rgb *= (1 - 0.9 * heart)[:, None]
        rgb += (heart * flat * heard * near)[:, None] * c["ember"]

    # The roll itself, running away round both sides as it opens
    if st["open"] < 3:
        edge = inside(np.abs(st["round"] - far) - 0.05, 0.02)
        rgb += edge[:, None] * c["flash"]
    rgb *= s.light

    # The slice stays on top, and the tune winks a stroke of a letter inside the lump
    beam = np.maximum(crawl * (0.65 + 0.35 * h.level), whip) * heard * s.hero_light
    rgb *= (1 - np.clip(beam, 0, 1))[:, None]
    rgb += beam[:, None] * (c["xray"] * 0.75 + c["flash"] * 0.25)
    if h.note:
        st["wink"][rng.integers(4)] = 1.0
    st["wink"] *= np.exp(-beats / 1.0)
    if flat < 0.98 and st["wink"].max() > 0.05:
        lit = (st["walls"][0] * st["wink"]).max(axis=1)
        lit = lit * (np.abs(st["y"] * x) < 0.62) * (1 - flat) * heard * s.hero_light
        rgb += lit[:, None] * c["gold"] * 0.85
