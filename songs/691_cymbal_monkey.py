"""A clockwork monkey with cymbals, over and over and over. Seen from the crowd, two brass cymbals hang at the two
front posts, almost edge on. They swing in along the top and bottom rails, clash in the middle on the
snare, spring back to the posts, and do it again, the same again. Each clash throws a short gold ring to the corners.
Under them is a red waistcoat that thumps with the kick, its brass buttons jumping with the bass. The singer is the pair
of eyes in the top front corners. The key in its back ticks round the roof an eighth of a turn a beat.

When the song drops away the arms run down: slow, wide, dim swings that hardly touch. At the drop the key
spins free and the clashes won't stop: a gold ring on every beat, flying out through the corners and off down the
depth of the cube, while the cymbals go double time, then take turns, top against bottom.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Over And Over", "artist": "Hot Chip", "bpm": 120.0, "seconds": 347}
SWATCHES = {"brass": "#ff9a12", "gold": "#ffc648", "flash": "#fff2cc", "coat": "#e0061a", "eye": "#9ff4ff"}


class Side:
    """Some of the lights, with their places, so each part is only worked out where it shows."""

    def __init__(self, g, idx):
        self.idx = idx
        for name in ("x", "y", "z", "around"):
            setattr(self, name, getattr(g, name)[idx].astype(np.float32))
        self.far = np.sqrt(self.x**2 + self.y**2 + (self.z - 1) ** 2)       # from the point where they clash
        self.roof = np.clip((self.y - 0.76) * 14, 0, 1)
        self.coat = ((np.abs(self.x) > 0.76) & (self.y < 0.25)).astype(np.float32)
        self.half = (self.y > 0)


def setup(cube):
    at = Place(cube)
    F, B = Side(at, np.flatnonzero(at.z > 0.76)), Side(at, np.flatnonzero(at.z <= 0.76))
    F.hem = np.maximum(F.coat, (F.y < -0.76).astype(np.float32))
    F.eyes = ((F.y > 0.74) & (np.abs(F.x) > 0.74)).astype(np.float32)
    F.tall = np.sqrt(np.clip(1 - (F.y / 1.35) ** 2, 0, 1))                  # a cymbal narrows to its ends
    B.fade = (0.55 + 0.45 * np.clip(B.z, -1, 1)).astype(np.float32)
    return {"hero": Hero("voice"), "score": Score(), "at": at, "front": F, "back": B,
            "pos": 0.0, "thump": 0.0, "snap": 0.0, "clash": 0.0, "rings": [], "key": 0.0, "full": 0.0,
            "tally": np.zeros(2), "shift": 0, "eye": 0.0, "bounce": 0.0}


def swing(p):
    """How far each cymbal is from the middle, for a clash at every whole number. It bounces off, like brass."""
    return 1.02 * abs(np.sin(np.pi * p))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    F, B, h = st["front"], st["back"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span, drive = s.ear, s.span, s.drive
    if f.discontinuity:
        st["rings"].clear()
        st["full"] = 0.0
    step = 0.0 if f.freeze else dt / span * (-1 if f.reverse else 1)
    old = st["pos"]
    st["pos"] += step
    st["pos"] += (((f.audio.beat - st["pos"]) + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    pos = st["pos"]
    # Learn which of the two beats the snare is on, and clash there
    st["tally"] *= np.exp(-dt / (16 * span))
    if ear.snap:
        st["tally"][int(round(pos)) % 2] += 1
        want = int(st["tally"].argmax())
        if want != st["shift"] and st["tally"][want] > 2 + 1.6 * st["tally"][1 - want]:
            st["shift"] = want
    now, then = pos - st["shift"], old - st["shift"]
    alive = 1.0 if s.since < 4 else min(1.0, 3 * f.energy)
    st["full"] += ((1.0 if s.since < 4 else drive) - st["full"]) * (1 - np.exp(-dt / (0.03 if s.since < 2 else 0.6)))
    full = st["full"]
    st["thump"] = 1.0 if ear.beat or s.drop else st["thump"] * np.exp(-dt / (0.30 * span))
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-dt / (0.35 * span))
    free = s.drops > 0 and s.storm > 0.3 and full > 0.4        # the key has slipped
    scene = s.scene % 4 if free else -1
    act = s.opened // 32 % 4

    # --- the arms: a clash every two beats, every beat when it's wild, every eight when it runs down
    fast = scene in (0, 2) or not free and act == 3 and int(now // 1) % 8 >= 6
    pace = 1.0 if fast else 2.0
    if full < 0.35:
        pace = 8.0
    split = scene in (1, 3) or not free and act == 2 and full > 0.35     # top rail against bottom rail
    d_top = swing(now / pace)
    d_low = swing(now / pace + 0.5) if split else d_top
    if full < 0.35:
        d_top = d_low = 0.30 + 0.70 * d_top                              # hardly touching
    hit = int(np.floor(now / pace)) != int(np.floor(then / pace)) and full > 0.35
    also = split and int(np.floor(now / pace + 0.5)) != int(np.floor(then / pace + 0.5)) and full > 0.35
    st["clash"] = 1.0 if hit or also or s.drop else st["clash"] * np.exp(-dt / (0.28 * span))
    if s.drop or hit or also:
        st["rings"] = st["rings"][-3:] + [[0.0, 1.0 if free or s.drop else 0.0]]
    for ring in st["rings"]:
        ring[0] += abs(step)
    st["rings"] = [r for r in st["rings"] if r[0] < (2.4 if r[1] else 0.8)]

    fr = np.zeros((len(F.idx), 3), np.float32)
    bk = np.zeros((len(B.idx), 3), np.float32)

    # --- the waistcoat, and buttons that jump with the bass
    red = (0.07 + full * (0.05 + 0.85 * st["thump"])) * alive
    fr += np.asarray(c["coat"] * red, np.float32) * F.hem[:, None]
    bk += np.asarray(c["coat"] * (full * 0.80 * st["thump"] * alive), np.float32) * B.coat[:, None]
    st["bounce"] += (ear.rumble * full - st["bounce"]) * (1 - np.exp(-dt / 0.05))
    button = np.clip((0.085 - np.abs((F.y - 0.16 * st["bounce"] + 1.0) % 0.42 - 0.21)) * 24, 0, 1) * F.coat
    fr *= (1 - button)[:, None]
    fr += np.asarray(c["gold"] * ((0.22 + 0.6 * st["bounce"]) * alive), np.float32) * button[:, None]

    # --- the key: two brass wings going round the roof
    if free:
        st["key"] = (st["key"] + step * 0.5) % 1.0
        turn = st["key"]
    else:
        ease = 1 - (1 - min(1.0, (pos % 1.0) * 4)) ** 2                  # a ratchet: snaps, then waits
        turn = ((np.floor(pos) + ease) / 8) % 1.0 if full > 0.35 else pos / 32 % 1.0
        st["key"] = turn
    for part, buf, k in ((F, fr, 0.6), (B, bk, 1.0)):
        off = np.abs((part.around - turn + 0.25) % 0.5 - 0.25)
        wing = part.roof * np.clip((0.055 + 0.03 * free - off) * 60, 0, 1)
        buf += np.asarray(c["brass"] * ((0.25 + 0.45 * full + 0.3 * free) * alive * k), np.float32) * wing[:, None]

    # --- rings thrown out by the clash
    for age, wild in st["rings"]:
        r = 0.80 + (1.15 if wild else 0.95) * age
        dim = np.clip((2.4 - age) * 1.2, 0, 1) * 0.95 if wild else np.clip(1 - age / 0.8, 0, 1) * 0.75
        tone = np.asarray((c["flash"] * max(0.0, 1 - 2 * age) + c["gold"] * min(1.0, 2 * age)) * (dim * alive), np.float32)
        band = np.clip((0.15 - np.abs(F.far - r)) * 14, 0, 1)
        fr += tone * band[:, None]
        if wild or r > 1.3:
            bk += tone * (np.clip((0.17 - np.abs(B.far - r)) * 14, 0, 1) * (1.0 if wild else 0.4))[:, None]
    fr *= s.light
    bk *= s.light

    # --- the cymbals
    glow = s.hero_light * alive
    d = np.where(F.half, d_top, d_low).astype(np.float32)
    fat = (0.40 + 0.10 * st["clash"]) * F.tall
    gap = fat - np.abs(np.abs(F.x) - d)
    disc = np.clip(gap * 14, 0, 1)
    rim = disc * np.clip((0.12 - gap) * 14, 0, 1)
    level = (0.34 + full * (0.30 + 0.12 * free)) * glow
    fr *= (1 - disc)[:, None]
    fr += np.asarray(c["brass"] * level, np.float32) * disc[:, None]
    fr += np.asarray(c["gold"] * (0.4 * level), np.float32) * rim[:, None]
    if st["clash"] > 0.03:                                              # white-hot where they meet
        spark = np.clip((0.12 + 0.42 * st["clash"] - np.abs(F.x)) * 10, 0, 1) * (np.abs(F.y) > 0.72)
        fr += np.asarray(c["flash"] * (st["clash"] * (0.75 + 0.25 * st["snap"]) * glow), np.float32) * spark[:, None]

    # --- the eyes are the singer
    st["eye"] += (h.level * (0.3 + 0.7 * h.shine) - st["eye"]) * (1 - np.exp(-dt / 0.05))
    look = F.eyes * float(np.clip(st["eye"] * 1.5 - 0.15, 0, 1)) * glow
    fr *= (1 - 0.9 * look)[:, None]
    fr += np.asarray(c["eye"], np.float32) * look[:, None]
    rgb[F.idx] = fr
    rgb[B.idx] = bk
