"""A black cloth and a bottle of bleach. Every kick lands a splash that eats outwards: a burning rust
rim with raw bone inside, ragged, then a hole where the thread has rotted through. Snares flick small
spatters and long runs crawl down the front posts. Under it the cloth is only a faint indigo weave.
The drop is the bottle swung by the neck, one lash of splats along the roof and down the far post.
Later the cloth is wrung out and the bleach has come through it in twisted bands.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In Bleach", "artist": "Dimension", "bpm": 174, "seconds": 310}
SWATCHES = {"weave": "#2c1cb0", "rust": "#ff4a08", "bone": "#fff0dc"}
SPOTS = np.array([(-1, 0.95), (0.95, -0.7), (0.05, 1), (1, 0.6), (-0.95, -0.75), (0.5, -1), (-1, 0.1), (1, 1), (-0.4, -1)])
LASH = np.array([(-1, 0.2), (-1, 0.95), (-0.45, 1), (0.1, 1), (0.6, 1), (1, 0.8), (1, 0.2), (1, -0.45), (0.8, -1)])
SLOTS = 12


class Weight:
    """How loud and how low it really is, and the moment the bass lands, even if no deck says so."""

    def __init__(self):
        self.peak, self.top, self.low, self.slow, self.fast = 0.5, 0.10, 0.0, 0.05, 0.0
        self.amp, self.held, self.since = 0.3, 0.0, 0.0
        self.slam = False

    def hear(self, f, span):
        wave, dt = f.audio.wave, f.dt
        self.since += dt / span
        self.slam = False
        if wave is None or len(wave) < 64 or dt <= 0:
            self.amp += (min(1.0, f.energy) - self.amp) * 0.2
            self.low = f.audio.bass
            return self
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        total = np.cumsum(mono)
        n = max(2, len(mono) // 12)
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.05))
        self.top = max(self.fast, self.top * np.exp(-dt / 200))
        self.held = self.held + dt if self.fast > 0.5 * self.top else 0.0
        self.slam = self.held > 0.12 and self.slow < 0.32 * self.top and self.since > 24
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 1.6))
        self.peak = max(0.3, self.peak * np.exp(-dt / 200), self.peak + (loud - self.peak) * (1 - np.exp(-dt / 0.4)))
        self.amp += (min(1.0, loud / self.peak) - self.amp) * (1 - np.exp(-dt / 0.35))
        self.low = min(1.0, self.fast / self.top)
        if self.slam:
            self.since = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = (np.abs(z) < 0.88) & (np.abs(x) > 0.88)
    u = np.where(side, z * np.sign(x), x * np.sign(z)).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 1300), "score": Score(), "ears": Weight(), "rng": cube.rng,
        "x": x.astype(np.float32), "y": y.astype(np.float32), "deep2": np.square(1 - np.abs(z)).astype(np.float32),
        "u": u, "post": (np.abs(x) > 0.82) & (np.abs(z) > 0.82), "right": (x > 0).astype(int),
        "rough": np.stack((np.sin(9 * x + 7 * y + 3 * z), np.sin(14 * y - 11 * x + 8 * z))).astype(np.float32),
        "near": (0.5 + 0.5 * np.clip(z + 0.6, 0, 1)).astype(np.float32),
        "where": np.zeros((SLOTS, 2)), "size": np.zeros(SLOTS), "age": np.full(SLOTS, 99.0), "kind": np.zeros(SLOTS),
        "next": 0, "spot": 0, "queue": [], "runs": np.array([[1.0, 99.0], [1.0, 99.0]]), "wring": 0.0, "wrung": 0.0,
        "since": 999.0, "drops": 0, "fold": 0.0, "wait": 0.0, "beats": 0,
    }


def splash(s, spot, size):
    k = s["next"]
    s["next"] = (k + 1) % SLOTS
    s["where"][k], s["size"][k], s["age"][k] = spot, size, 0.0
    s["kind"][k] = s["rng"].random() * 6.28
    if abs(spot[0]) > 0.8 and spot[1] > -0.4 and size > 0.3:  # it runs down the post
        s["runs"][int(spot[0] > 0)] = spot[1], 0.0


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    hero, ear, span = s["hero"], score.ear, score.span
    w, beats = s["ears"].hear(f, span), f.dt / span
    if f.discontinuity:
        s["age"][:] = 99.0
        s["queue"].clear()
        s.update(since=999.0, drops=0)
    s["since"] += beats
    if (score.drop or w.slam) and s["since"] > 20:
        s["since"], s["beats"] = 0.0, 0
        s["drops"] += 1
        w.since = 0.0
        way = 1 if s["drops"] % 2 else -1
        s["queue"] = [[0.22 * i, (px * way, py), 0.72] for i, (px, py) in enumerate(LASH)]
        if s["drops"] >= 3:  # both hands
            s["queue"] += [[0.22 * i + 0.1, (-px * way, -py), 0.6] for i, (px, py) in enumerate(LASH[:5])]
    loud = w.amp ** 1.3
    full = float(np.clip((loud - 0.45) / 0.3, 0, 1))  # as intense as the song is, whatever the section is called
    holding = score.togo < 4 and s["since"] > 20
    s["beats"] += ear.beat
    act = s["beats"] // 32
    wrung = full > 0.5 and act % 3 == 1 and s["since"] > 20
    s["wrung"] += (wrung - s["wrung"]) * (1 - np.exp(-beats / 0.5))

    # --- where the bleach lands
    for q in s["queue"]:
        q[0] -= beats
    while s["queue"] and min(q[0] for q in s["queue"]) <= 0:
        q = min(s["queue"], key=lambda v: v[0])
        s["queue"].remove(q)
        splash(s, q[1], q[2])
    s["wait"] += beats
    if not s["queue"] and not holding:
        due = s["wait"] > (3.9 if full < 0.3 else 1.9)  # a slow drip if there's no kick
        if (ear.kick and s["wait"] > 0.9) or (due and ear.beat):
            s["wait"] = 0.0
            s["spot"] += 1
            splash(s, SPOTS[s["spot"] * 4 % 9], (0.32 + 0.37 * full) * (1 - 0.45 * s["wrung"]))
        elif ear.snap or hero.note and full < 0.4:
            for _ in range(2 if full > 0.4 and s["wrung"] < 0.5 else 1):
                a, b = s["rng"].uniform(-1, 1), s["rng"].choice((-1.0, 1.0))
                splash(s, (a, b) if s["rng"].random() < 0.5 else (b, a), 0.17 + 0.10 * full)
    age = s["age"] = s["age"] + beats
    s["runs"][:, 1] += beats

    # --- the cloth: a faint weave with folds sliding through it
    x, y, u, near = s["x"], s["y"], s["u"], s["near"]
    s["fold"] += beats * (0.12 + 0.2 * w.low)
    fold = np.sin(3.1 * u + 2.3 * y + 2.2 * s["fold"]) + 0.6 * np.sin(5.3 * y - 2.0 * u - 3.0 * s["fold"])
    cloth = np.clip(fold - 0.6, 0, 1) * (0.22 + 0.30 * w.low * full + 0.25 * (1 - full) * hero.shine)

    # --- splashes: rust at the rim, bone inside, and then a hole
    rust = np.zeros_like(y)
    bone = np.zeros_like(y)
    lives = 1.9 + 1.5 * (1 - full)
    for k in np.flatnonzero(age < lives + 0.7):
        a, size = float(age[k]), float(s["size"][k])
        px, py = (float(v) for v in s["where"][k])
        d = np.sqrt(np.square(x - px) + np.square(y - py) + s["deep2"])
        rough = s["rough"]
        d += 0.09 * min(1.0, size * 2) * (float(np.cos(s["kind"][k])) * rough[0] + float(np.sin(s["kind"][k])) * rough[1])
        r = size * (1 - np.exp(-(a + 0.12) / 0.22)) + 0.04 * a
        rim = 0.07 + 0.05 * a * size
        hole = size * 1.2 * max(0.0, a - 0.35 * lives) / (0.65 * lives)
        there = np.clip((r - d) * 30, 0, 1) * np.clip((d - hole) * 30, 0, 1) if hole > 0 else np.clip((r - d) * 30, 0, 1)
        white = np.clip((r - rim - d) * 18, 0, 1) * np.clip((d - hole - 0.6 * rim) * 18, 0, 1) if hole > 0 \
            else np.clip((r - rim - d) * 18, 0, 1)
        dim = np.clip((lives + 0.7 - a) / 0.7, 0, 1)
        np.maximum(rust, there * dim, out=rust)
        np.maximum(bone, white * there * dim * max(0.25, 1 - 0.22 * a), out=bone)
    # the runs down the front posts, thin at the end
    top, old = s["runs"][s["right"]].T
    tail = top - 0.55 * np.sqrt(old + 0.01) * 1.3
    run = np.where(s["post"] & (y < top) & (y > tail), np.clip(1.3 - old / 5, 0, 1), 0)
    tip = run * (y < tail + 0.13)
    np.maximum(rust, 0.75 * run, out=rust)
    np.maximum(bone, tip, out=bone)

    # --- wrung out: twisted bands, a notch further on every beat
    s["wring"] += beats * 0.35 + 0.35 * ear.beat * (1 if act % 2 else -1)
    if s["wrung"] > 0.02:
        lean = 1 if act % 2 else -1
        band = np.sin(3.3 * u * lean + 4.6 * y + s["wring"]) + 0.12 * s["rough"][1]
        edge = 0.80 - 0.30 * ear.thump
        np.maximum(rust, s["wrung"] * np.clip((band - edge + 0.28) * 9, 0, 1), out=rust)
        np.maximum(bone, s["wrung"] * np.clip((band - edge) * 9, 0, 1), out=bone)

    power = (0.30 + 0.70 * loud) * near
    if holding:
        power = power * 0.5
    cloth *= 1 - np.maximum(rust, bone)
    rust *= 1 - 0.9 * bone
    rgb += (cloth * near)[:, None] * c["weave"]
    rgb += (rust * power)[:, None] * c["rust"] + (bone * power * 0.92)[:, None] * c["bone"]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= score.light
