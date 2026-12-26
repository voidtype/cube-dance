"""Indigo cloth stretched over the front of the cube, and a bottle of bleach. Every kick lands a big splash
that eats outwards: solid bone inside a wide burning rust rim, then a black hole where the thread has
rotted through, and the cloth creeps back. Snares flick spatters and long runs crawl down the front posts.
In the quiet parts one or two stains spread very slowly by themselves. The drop: everything goes dark for a
beat, then the bottle is swung, one solid lash along the whole roof edge and down both front posts.
Later the cloth is wrung out and the bleach has come through it in twisted bands.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In Bleach", "artist": "Dimension", "bpm": 174, "seconds": 310}
SWATCHES = {"weave": "#3a20ff", "rust": "#ff4a08", "bone": "#fff0dc"}
SPOTS = np.array([(-1, 0.95), (0.95, -0.7), (0.05, 1), (1, 0.6), (-0.95, -0.75), (0.5, -1), (-1, 0.1), (1, 1), (-0.4, -1)])
STAINS = np.array([(-1, 0.3), (0.35, 1), (1, -0.15), (-0.45, 1), (1, 0.75), (-1, -0.5)])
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
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    side = (np.abs(z) < 0.88) & (np.abs(x) > 0.88)
    front = z > 0.7
    # How far along the lash each light is: left post -3 to -1, roof -1 to 1, right post 1 to 3
    down = np.abs(x) > 0.82
    path = np.where(down & (y < 0.82), np.sign(x) * (2 - y), np.clip(x, -1.05, 1.05)).astype(np.float32)
    rough = np.stack((np.sin(9 * x + 7 * y + 3 * z), np.sin(14 * y - 11 * x + 8 * z))).astype(np.float32)
    fore = np.flatnonzero(z > 0.15)  # all that a splash on the front can reach
    return {
        "hero": Hero("lead", 300, 1300), "score": Score(), "ears": Weight(), "rng": cube.rng,
        "x": x, "y": y,
        "u": np.where(side, z * np.sign(x), x * np.sign(z)).astype(np.float32),
        "post": down & front, "right": (x > 0).astype(int), "path": path, "swung": front & (down | (y > 0.7)),
        "home": (front & (down | (y > 0.7))).astype(np.float32),  # the cloth always hangs here
        "rough": rough, "fore": fore, "wide": (x, y, np.square(1 - np.abs(z)), rough),
        "close": (x[fore], y[fore], np.square(1 - z[fore]), rough[:, fore]),
        "near": (0.45 + 0.55 * np.clip(z + 0.3, 0, 1)).astype(np.float32),
        "where": np.zeros((SLOTS, 2)), "size": np.zeros(SLOTS), "age": np.full(SLOTS, 99.0), "kind": np.zeros(SLOTS),
        "life": np.ones(SLOTS), "slow": np.zeros(SLOTS, bool),
        "next": 0, "spot": 0, "stain": 0, "stained": 99.0, "runs": np.array([[1.0, 99.0], [1.0, 99.0]]),
        "wring": 0.0, "wrung": 0.0, "since": 999.0, "drops": 0, "fold": 0.0, "wait": 0.0, "beats": 0, "dark": 1.0, "acts": 0,
        "togo": 99.0, "here": None, "hop": 99.0, "lash": 99.0, "from": 0.0, "span": (-9.0, 9.0),
    }


def splash(s, spot, size, life, slow=False):
    k = s["next"]
    for _ in range(SLOTS):  # don't wipe out a stain that's still spreading
        if not (s["slow"][k] and s["age"][k] < s["life"][k]):
            break
        k = (k + 1) % SLOTS
    s["next"] = (k + 1) % SLOTS
    s["where"][k], s["size"][k], s["age"][k], s["life"][k], s["slow"][k] = spot, size, 0.0, life, slow
    s["kind"][k] = s["rng"].random() * 6.28
    if abs(spot[0]) > 0.8 and spot[1] > -0.4 and size > 0.3 and not slow:  # it runs down the post
        s["runs"][int(spot[0] > 0)] = spot[1], 0.0


def swing(s, start, span):
    """The bottle: a solid lash that starts at one place on the front and races outwards."""
    s["lash"], s["from"], s["span"] = 0.0, start, span


def countdown(f, s, span, beats):
    """Beats to the next chorus the deck has marked, and whether one just began. This song's bass is back eight
    bars before the chorus, so Score calls that the drop. Here both count."""
    song = f.track if f.track and f.track.phrase else None
    here = song.elapsed if song else None
    s["hop"] += beats
    if here is not None and s["here"] is not None and here < s["here"] - 0.09:
        s["hop"] = 0.0  # the deck went back, a loop
    s["here"] = here
    was, s["togo"] = s["togo"], 99.0
    if not song:
        return False
    if song.phrase.kind == "chorus":
        return was < 1.5 and s["hop"] > 4 and s["since"] > 20 and f.energy > 0.1
    after = song.next_phrase
    if after and after.kind == "chorus" and song.next_phrase_in is not None:
        s["togo"] = song.next_phrase_in / span
    return False


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    hero, ear, span = s["hero"], score.ear, score.span
    w, beats = s["ears"].hear(f, span), f.dt / span
    if f.discontinuity:
        s["age"][:] = 99.0
        s.update(since=999.0, drops=0, lash=99.0, stained=99.0)
        s["runs"][:, 1] = 99.0
    s["since"] += beats
    s["lash"] += beats
    s["stained"] += beats
    chorus, togo = countdown(f, s, span, beats), s["togo"]
    if chorus or (score.drop or w.slam and not f.track) and s["since"] > 20 and togo > 40:
        s["since"], s["beats"], s["wait"] = 0.0, 0, 0.0
        s["age"][:] = 99.0
        s["runs"][:, 1] = 99.0
        swing(s, (0.0, -1.0, 1.0)[s["drops"] % 3], (-9.0, 9.0))
        s["drops"] += 1
        w.since = 0.0
    elif (score.drop or w.slam) and togo > 4 and s["since"] > 20 and s["lash"] > 20:  # the bass is back, the chorus isn't: half a swing
        swing(s, -1.0, (-9.0, 0.0))
    loud = w.amp ** 1.3
    full = float(np.clip((loud - 0.45) / 0.3, 0, 1))  # as intense as the song is, whatever the section is called
    fresh = s["since"] < 20
    holding = togo < 4 and not fresh
    build = togo < 33 and not fresh
    if ear.beat:
        s["beats"] += 1
        if s["beats"] % 32 == 0:
            s["acts"] += 1
            if full > 0.5 and not build:  # every eight bars, one side again
                way = 1 if s["acts"] % 2 else -1
                swing(s, way * 1.0, (0.0, 9.0) if way > 0 else (-9.0, 0.0))
    act = s["beats"] // 32
    wrung = full > 0.5 and act % 3 == 1 and not fresh and not build
    s["wrung"] += (wrung - s["wrung"]) * (1 - np.exp(-beats / 0.5))

    # --- where the bleach lands
    s["wait"] += beats
    if not holding and s["since"] > 1.9:
        due = s["wait"] > (3.9 if full < 0.3 else 1.9)  # a slow drip if there's no kick
        if (ear.kick and s["wait"] > (1.4 if full > 0.3 else 2.9)) or (due and ear.beat):
            s["wait"] = 0.0
            s["spot"] += 1
            size = (0.40 + 0.28 * full) * (1 - 0.35 * s["wrung"]) * (0.8 if build else 1.0)
            splash(s, SPOTS[s["spot"] * 4 % 9], size, 4.4)
        elif ear.snap or hero.note and full < 0.4:
            a, b = s["rng"].uniform(-1, 1), s["rng"].choice((-1.0, 1.0))
            splash(s, (a, b) if s["rng"].random() < 0.5 else (b, a), 0.22 + 0.10 * full, 2.2)
        if full < 0.4 and s["stained"] > 9 and f.energy > 0.03:
            s["stained"] = 0.0
            s["stain"] += 1
            splash(s, STAINS[s["stain"] % len(STAINS)], 0.80, 17.0, True)
    age = s["age"] = s["age"] + beats
    s["runs"][:, 1] += beats

    # --- splashes: rust at the rim, bone inside, and then a hole
    y, u, near, rough, fore = s["y"], s["u"], s["near"], s["rough"], s["fore"]
    rust, bone, eaten = np.zeros((3, len(y)), np.float32)
    layers = (rust, bone, eaten), np.zeros((3, len(fore)), np.float32)
    for k in np.flatnonzero(age < s["life"] + 1.0):
        a, size, life, slow = float(age[k]), float(s["size"][k]), float(s["life"][k]), bool(s["slow"][k])
        px, py = (float(v) for v in s["where"][k])
        big = int(size > 0.36 or k % 2)  # thrown at the front. Half the small ones hit the back too
        sx, sy, deep2, grain = s["close"] if big else s["wide"]
        reds, whites, holes = layers[big]
        d = np.sqrt(np.square(sx - px) + np.square(sy - py) + deep2)
        torn = float(np.cos(s["kind"][k])) * grain[0] + float(np.sin(s["kind"][k])) * grain[1]
        if slow:
            r = size * np.sqrt((a + 0.6) / (life + 0.6))
        else:
            r = size * (1 - np.exp(-(a + 0.14) / 0.16)) + 0.02 * a
        rim = 0.30 * r
        hole = r * max(0.0, (a / life - 0.5) / 0.5) ** 0.8
        ragged = d + 0.05 * torn
        there = np.clip((r - ragged) * 25, 0, 1)
        dim = min(1.0, life + 1.0 - a)
        left = np.clip((ragged - hole) * 25, 0, 1) if hole > 0 else np.float32(1)
        white = np.clip((r - rim - d) * 20, 0, 1)
        if hole > 0:
            white = white * np.clip((d - hole - 0.10) * 20, 0, 1)
        np.maximum(holes, there * dim, out=holes)
        np.maximum(reds, there * left * dim, out=reds)
        np.maximum(whites, white * dim * (0.6 if slow else max(0.45, 1 - 0.14 * a)), out=whites)
    for all_, part in zip(*layers):
        all_[fore] = np.maximum(all_[fore], part)
    # the runs down the front posts, thin at the end
    top, old = s["runs"].astype(np.float32)[s["right"]].T
    tail = top - 0.72 * np.sqrt(old + 0.01)
    run = np.where(s["post"] & (y < top) & (y > tail), np.clip(1.3 - old / 5, 0, 1), 0)
    np.maximum(rust, 0.8 * run, out=rust)
    np.maximum(bone, run * (y < tail + 0.16), out=bone)

    # --- wrung out: twisted bands, a notch further on every beat
    s["wring"] += beats * 0.35 + 0.35 * ear.beat * (1 if act % 2 else -1)
    if s["wrung"] > 0.02:
        lean = 1 if act % 2 else -1
        band = np.sin(3.3 * u * lean + 4.6 * y + s["wring"]) + 0.12 * rough[1]
        edge = 0.80 - 0.30 * ear.thump
        np.maximum(rust, s["wrung"] * np.clip((band - edge + 0.28) * 9, 0, 1), out=rust)
        np.maximum(bone, s["wrung"] * np.clip((band - edge) * 9, 0, 1), out=bone)

    # --- the lash: out along the roof and down the posts in under a beat, whole for two bars, then it rots
    a = s["lash"]
    if a < 11:
        path = s["path"]
        gone = np.abs(path - s["from"])
        reach = 0.7 + (3.6 + abs(s["from"])) * min(1.0, a / 0.8)
        on = s["swung"] * (path >= s["span"][0]) * (path <= s["span"][1])
        wet = on * np.clip((reach - gone + 0.10 * rough[0]) * 20, 0, 1)
        rot = 2.6 * np.clip((a - 5.0) / 6.0, 0, 1) - 1.3  # -1.3 whole, 1.3 all gone
        grain = 0.65 * rough[0] + 0.6 * rough[1]
        solid = np.clip((grain - rot) * 5, 0, 1) if a > 5 else 1.0
        core = np.clip((reach - 0.32 - gone) * 20, 0, 1) * (np.clip((grain - rot - 0.35) * 5, 0, 1) if a > 5 else 1.0)
        np.maximum(eaten, wet * min(1.0, (11 - a) / 2), out=eaten)
        np.maximum(rust, wet * solid, out=rust)
        np.maximum(bone, on * core, out=bone)

    # --- the cloth: always hanging on the front posts and the roof, folds sliding through it
    s["fold"] += beats * (0.12 + 0.2 * w.low)
    fold = np.sin(3.1 * u + 2.3 * y + 2.2 * s["fold"]) + 0.6 * np.sin(5.3 * y - 2.0 * u - 3.0 * s["fold"])
    cloth = np.clip(fold - 1.0, 0, 1) * (0.50 + 0.30 * w.low * full + 0.25 * (1 - full) * hero.shine)
    cloth = np.maximum(cloth, s["home"] * (0.45 + 0.50 * np.clip(0.5 + 0.8 * fold, 0, 1)))
    cloth *= (1 - eaten) * np.clip(1 - 5 * np.maximum(rust, bone), 0, 1) * min(1.0, 0.4 + 4 * f.energy)

    power = (0.60 + 0.40 * loud) * near * (0.6 if holding else 1.0)
    rust *= 1 - 0.9 * bone
    rgb += (cloth * near * (0.6 if holding else 1.0))[:, None] * c["weave"]
    rgb += (rust * power)[:, None] * c["rust"] + (bone * power)[:, None] * c["bone"]
    np.clip(rgb, 0, 1, out=rgb)
    # A whole beat of black before the bottle is swung
    black = togo < 1.1 and not fresh and s["hop"] > 4.5
    s["dark"] += ((0.0 if black else 1.0) - s["dark"]) * (1 - np.exp(-f.dt / (0.03 if black else 0.01)))
    rgb *= score.light * s["dark"]
