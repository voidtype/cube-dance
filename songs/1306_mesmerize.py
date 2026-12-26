"""A cuttlefish charming its dinner. Cream and chocolate bands roll without end over a plump body towards its
head, low on the front right, lurching with each kick, while the snare ruffles the skirt fin along the front
rails. The voice is a little coral dot that edges down the far front post and along the floor to have a look,
a hop for every syllable. At a drop the bands freeze wide open, two pale arms shoot round the front from the
head to the far corner, and the dot is gone. Then the bands roll on, pinker each time, and a new dot comes."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mesmerize", "artist": "Ja Rule, Ashanti", "bpm": 180, "seconds": 279}
SWATCHES = {"cream": "#ffd9a0", "cocoa": "#a8500a", "coral": "#ff1f4b", "arm": "#e4f0ff", "blush": "#ffa0a8",
            "cherry": "#8a3a5c"}
HEAD = (1.2, -0.75, 1.2)
ROUND = 5.2  # metres from the head's corner to the far one, either way round the front


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    far = np.sqrt(np.square(x - HEAD[0]) + np.square(1.15 * (y - HEAD[1])) + np.square(0.7 * (z - HEAD[2])))
    slant = np.arctan2(y - HEAD[1], HEAD[0] - x + 0.4)
    front = z > 0.95
    # How far each front light is from the bottom right corner: left then up, or up then left
    low = np.where(y < -0.95, 1.3 - x, 2.6 + y + 1.3)
    high = np.where(x > 0.95, y + 1.3, 2.6 + 1.3 - x)
    inner = (np.abs(x) < 1.06) & (np.abs(y) < 1.06)  # the strips round the opening: arms are thin
    on_low = front & ((y < -0.95) | (x < -0.95))
    on_high = front & ((x > 0.95) | (y > 0.95))
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "far": far.astype(np.float32), "ruffle": (0.16 * np.sin(3 * slant)).astype(np.float32), "slant": slant.astype(np.float32),
            "fin": (np.abs(y) > 0.95) & (np.abs(x) < 0.97) & front, "skirt": (np.abs(y) > 0.95) & (np.abs(z) < 0.97),
            "low": low, "high": high, "on_low": on_low, "on_high": on_high, "inner": inner,
            "shade": np.where(front, 1.0, 0.6).astype(np.float32),
            "roll": 0.0, "push": 0.0, "fan": 0.0, "wave": 0.0, "plump": 0.0, "walk": 0.0, "shown": 0.0, "blush": [], "wait": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["blush"], st["walk"] = [], 0.0
    alive, drive = min(1.0, 3 * f.energy), s.drive
    hush = float(np.clip(s.togo / 12, 0, 1)) if s.togo < 12 else 1.0
    strike = s.since < 6  # frozen, arms out
    hit = float(np.exp(-max(0.0, s.since - 4) / 4)) if s.since < 40 else 0.0
    sweet = min(1.0, 0.33 * s.drops)

    # --- the roll: always forward, with a lurch on every kick
    st["push"] = 1.0 if ear.kick else st["push"] * np.exp(-beats / 0.8)
    st["fan"] = 1.0 if ear.snap else st["fan"] * np.exp(-beats / 0.8)
    st["plump"] += (ear.rumble - st["plump"]) * (1 - np.exp(-dt / 0.18))
    if not strike:
        st["roll"] += (-1 if f.reverse else 1) * beats * (0.06 + 0.05 * drive + 0.26 * st["push"] * drive)
    scene = s.scene % 3 if s.drops else 0
    if scene == 1 and not strike:  # passing clouds: tall bands sweep across the whole body, left to right
        phase = 0.42 * (1.3 - st["x"]) + 0.13 * np.sin(2.2 * st["y"] + 1.5 * st["roll"]) + 0.12 * st["z"] + st["roll"]
    elif scene == 2 and not strike:  # a pinwheel of bands turning about the head
        phase = st["slant"] * 0.95 + 0.22 * st["far"] + st["roll"]
    else:
        phase = st["far"] / (1.35 + 0.12 * st["plump"]) + st["ruffle"] + st["roll"]
    band = phase % 1.0
    wide = (0.14 + 0.04 * st["plump"] * drive + 0.10 * hit) * (0.35 + 0.65 * hush)
    cream = np.clip(np.minimum(band, wide - band) * 28 + 0.5, 0, 1)
    cocoa = np.clip(np.minimum(band - wide, 1.9 * wide - band) * 28 + 0.5, 0, 1)
    pale = c["cream"] + (c["blush"] - c["cream"]) * 0.6 * sweet
    dark = c["cocoa"] + (c["cherry"] - c["cocoa"]) * sweet
    glow = alive * (0.25 + 0.75 * hush) * st["shade"]
    rgb += np.outer(cream * glow * (0.56 + 0.24 * st["push"] * drive + 0.20 * hit), pale)
    rgb += np.outer(cocoa * glow * (0.55 + 0.45 * st["plump"] * drive), dark)

    # --- the skirt fin: ruffles that ripple along the rails, flared by the snare
    st["wave"] += beats * (0.25 + 0.3 * drive)
    flare = st["fan"] * drive * hush
    if flare > 0.03:
        ripple = np.clip(np.sin(7.5 * st["x"] + 6 * st["wave"] * np.sign(st["y"])) * 4 - 0.4, 0, 1)
        rgb += np.outer(st["fin"] * ripple * flare * 0.95, c["arm"])
        side = np.clip(np.sin(7.5 * st["z"] + 6 * st["wave"]) * 4 - 0.4, 0, 1)
        rgb += np.outer(st["skirt"] * side * flare * 0.45, c["arm"])

    # --- every syllable also sends a thin blush out from the head over the skin
    st["wait"] -= beats
    if h.note and st["wait"] <= 0 and not strike:
        st["blush"] = st["blush"][-2:] + [0.0]
        st["wait"] = 1.5
    st["blush"] = [p + beats * 0.9 for p in st["blush"] if p < 4]
    for p in st["blush"]:
        ring = np.clip(1.6 - np.abs(st["far"] - p) / 0.07, 0, 1) * (1 - p / 4.4)
        rgb += np.outer(ring * 0.6 * hush * alive, c["blush"])
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the arms
    if s.since < 12:
        reach = ROUND * min(1.0, s.since / 0.9) * float(np.clip((8 - s.since) / 4, 0, 1))
        for path, on in ((st["low"], st["on_low"]), (st["high"], st["on_high"])):
            arm = on * st["inner"] * np.clip((reach - path) * 10, 0, 1)
            club = on * np.clip(2 - np.abs(path - reach) / 0.2, 0, 1) * (reach > 0.05)
            rgb *= (1 - 0.85 * arm)[:, None]
            rgb += np.outer(np.maximum(arm * (0.62 + 0.15 * st["push"]), club), c["arm"])

    # --- the dot, last and on top: down the far post, then along the floor towards the head
    if s.since < 14:
        st["walk"] = 0.0
        want = 0.0 if s.since < 0.4 or s.since > 1 else st["shown"]
    else:
        want = alive
        close = 4.5 if s.togo < 16 else 3.9
        st["walk"] += (close - st["walk"]) * (0.035 * h.note + 0.004 * beats + (0.03 * beats if s.togo < 16 else 0))
    st["shown"] += (want - st["shown"]) * (1 - np.exp(-dt / (0.05 if want < st["shown"] else 0.5)))
    if st["shown"] > 0.02:
        # it leans in with the voice and sways back between the words
        path = ROUND - st["walk"] - 0.22 * h.level - 0.10 * np.sin(0.5 * np.pi * st["wave"])
        spot = (-1.2, path - 3.9, 1.2) if path > 2.6 else (1.3 - path, -1.2, 1.2)
        gap = np.sqrt(np.square(st["x"] - spot[0]) + np.square(st["y"] - spot[1]) + np.square(st["z"] - spot[2]))
        size = 0.42 + 0.18 * h.level
        clear = np.clip((size + 0.38 - gap) * 8, 0, 1) * st["shown"]
        rgb *= (1 - clear)[:, None]  # a dark ring keeps it apart from the bands
        rgb += np.outer(np.clip((size - gap) * 12, 0, 1) * st["shown"] * (0.8 + 0.3 * h.shine) * max(s.hero_light, 0.0), c["coral"])
