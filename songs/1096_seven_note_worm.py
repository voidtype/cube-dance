"""An Ohrwurm is a tune that crawls into your ear and lives there. Here it's seven fat canary beads, one for each
note, inching round the front of a sleeping block of flats: every note heard makes it hunch up and lunge. Whoever it
passes catches it. Their window comes on in tangerine and hums the same notes back a little late, so the tune is
seen spreading from flat to flat. Kicks bang the ground floor doors, snares slam rose shutters upstairs. On the
drop the worm bursts out to fill the whole front and the block whistles in canon, a worm on every wall, each a beat
behind. From the second drop the girl upstairs has it slightly wrong: a mint worm crawls the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ohrwurm", "artist": "Culture Shock", "bpm": 174, "seconds": 253}
SWATCHES = {"worm": "#ffd800", "lamp": "#ff6a00", "door": "#ff2f12", "shutter": "#ff2c8c", "wrong": "#22ffb0",
            "pipe": "#5a22ff"}
BINS = 1024
RING = np.arange(BINS, dtype=np.float32) * 8 / BINS     # once round a wall is 8 long, 2 to a side
TUNE = np.array([1.0, 0.72, 0.9, 0.62, 1.0, 0.8, 0.66], np.float32)   # seven notes, seven sizes


def lap(a, y):
    """How far round a wall's frame each light is, clockwise from the top left."""
    flat = np.abs(y) >= np.abs(a)
    s = np.where(flat, np.where(y > 0, a + 1, 5 - a), np.where(a > 0, 3 - y, 7 + y))
    return (np.clip(s, 0, 7.999) * BINS / 8).astype(int)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    walls = []
    for on, a in ((z > 0.74, x), (x > 0.74, -z), (z < -0.74, -x), (x < -0.74, z)):
        i = np.flatnonzero(on)
        walls.append((i, lap(a[i], y[i])))
    # Flats: every corner is one, and every edge between them is two
    cut = [np.digitize(v, (-0.74, 0.0, 0.74)) for v in (x, y, z)]
    code = cut[0] * 16 + cut[1] * 4 + cut[2]
    names, flat = np.unique(code, return_inverse=True)
    where = np.array([[v[flat == k].mean() for v in (x, y, z)] for k in range(len(names))])
    far = np.linalg.norm(where - np.array([-1, 1, 1]), axis=1)     # the tune starts top left at the front
    order = np.argsort(np.argsort(far))
    front = where[:, 2] > 0.6
    edge = np.stack([np.abs(np.abs(v) - 0.37) for v in (x, y, z)], 1)
    pane = np.where(np.abs(np.stack((x, y, z), 1)) < 0.74, edge, 0).max(axis=1) < 0.29   # a gap between windows
    return {"hero": Hero("lead", 330, 1250), "score": Score(), "walls": walls, "flat": flat, "count": len(names),
            "order": order, "pane": pane.astype(np.float32), "rng": cube.rng,
            "low": np.flatnonzero(where[:, 1] < -0.6), "high": np.flatnonzero(where[:, 1] > 0.3),
            "front": front, "pipes": np.flatnonzero((z < -0.74) & (np.abs(x) > 0.74)), "y": y.astype(np.float32),
            "past": np.zeros(128, np.float32), "tick": 0.0, "head": 1.0, "tail": 0.0, "goal": 1.0, "burst": 0.0,
            "door": np.zeros(len(names)), "slam": np.zeros(len(names)), "note": 0, "flare": 0.0, "caught": 2.0,
            "flow": 0.0}


def worm(head, tail, size, flare, note):
    """Seven beads between a head and a tail, drawn on one lap of a wall."""
    out = np.zeros(BINS, np.float32)
    for k in range(7):
        gap = np.abs((RING - (head + (tail - head) * k / 6) + 4) % 8 - 4)
        glow = 0.62 + 0.38 * flare if k == note % 7 else 0.62
        out = np.maximum(out, np.clip(1.6 - 1.6 * gap / (size * TUNE[k]), 0, 1) * glow)
    return out


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear, rng = st["hero"], s.ear, st["rng"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["past"][:] = 0
        st["caught"] = 2.0
        st["tail"] = st["goal"] - 1.6
        st["head"] = st["goal"]
    busy = max(s.storm, 0.85 * s.drive)
    heard = min(1.0, f.energy * 4)
    near = float(np.clip(s.togo / 16, 0.0, 1.0))

    # Remember the tune, eight steps to a beat, so that others can sing it late
    st["tick"] += beats * 8
    while st["tick"] >= 1:
        st["past"] = np.roll(st["past"], 1)
        st["past"][0] = h.level * max(h.shine, 0.35)
        st["tick"] -= 1

    # The tune spreads: another flat every couple of bars, all of them after a drop, few again when it's quiet
    top = st["count"] if s.storm > 0.6 else 4 + s.opened / 8
    top = min(top, 6) if s.calm > 8 else min(top, st["count"])
    st["caught"] += (top - st["caught"]) * (1 - np.exp(-beats / 6))
    late = np.minimum(st["order"] * 2 + 4, 127)
    sing = st["past"][late] * (st["order"] < st["caught"] * (0.3 + 0.7 * near))
    sing = np.clip(sing * 1.7 - 0.55, 0, 1) * (0.75 - 0.3 * s.storm)

    # Doors downstairs on the kick, shutters upstairs on the snare
    st["door"] *= np.exp(-beats / 0.55)
    st["slam"] *= np.exp(-beats / 0.55)
    for hit, name, floor in ((ear.kick, "door", st["low"]), (ear.snap, "slam", st["high"])):
        if hit:
            mine, others = floor[st["front"][floor]], floor[~st["front"][floor]]
            st[name][rng.choice(mine, 2, replace=False)] = 1.0
            st[name][rng.choice(others, 2, replace=False)] = 0.8
    hits = (0.3 + 0.7 * busy) * (0.25 + 0.75 * near) * heard
    window = np.outer(sing, c["lamp"])
    door, slam = (np.clip(st[k] * 1.2 - 0.2, 0, 1) for k in ("door", "slam"))
    window = window * (1 - np.maximum(door, slam))[:, None]
    window += np.outer(door * hits, c["door"]) + np.outer(slam * hits, c["shutter"])
    rgb += window[st["flat"]] * st["pane"][:, None]

    # The pipes at the back gulp with the bass
    st["flow"] += beats * (0.25 + 0.75 * ear.rumble)
    p = st["pipes"]
    gulp = np.abs((st["y"][p] * 1.2 - st["flow"]) % 1.0 - 0.5) < 0.10 + 0.15 * ear.rumble
    rgb[p] += (gulp * 0.7 * ear.rumble * (0.25 + 0.75 * busy) * near)[:, None] * c["pipe"]
    rgb *= s.light

    # The worm. A note bunches it up and throws its head forward, the tail catches up after.
    if h.note:
        st["note"] += 1
        st["flare"] = 1.0
        st["goal"] += 0.42
    if ear.kick:
        st["goal"] += 0.5 * busy
    if s.drop:
        st["burst"] = 1.0
    st["flare"] *= np.exp(-beats / 0.5)
    st["burst"] *= np.exp(-beats / (9.0 if s.since < 8 else 2.0))
    st["goal"] += 0.12 * beats
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 0.18))
    st["tail"] += (st["head"] - 1.45 - st["tail"]) * (1 - np.exp(-beats / 0.8))
    long = max(st["head"] - st["tail"], 1.45)
    long = min(long, 2.7)
    st["tail"] = st["head"] - long
    b = st["burst"]
    size = 0.17 + 0.07 * ear.rumble * busy + 0.20 * b
    shine = heard * (0.55 + 0.45 * max(h.level, busy)) * s.hero_light * (0.5 + 0.5 * near)

    # Before the first drop a full beat brings the neighbours in too, but quietly
    canon = max(float(np.clip((s.storm - 0.4) * 3, 0, 1)), 0.5 * near * (s.drive > 0.7) * min(1.0, s.opened / 96))
    for k, (i, bins) in enumerate(st["walls"]):
        power = shine if k == 0 else 0.8 * shine * canon * (s.since > k)
        if power < 0.02:
            continue
        head = st["head"] - k * 0.9                      # each wall is a beat behind the last
        body = worm(head, head - long - (6.86 - long) * b, size, st["flare"], st["note"] - k)
        lit = body[bins] * power
        rgb[i] *= (1 - np.clip(lit * 2.5, 0, 1))[:, None]
        rgb[i] += lit[:, None] * c["worm"]
        if k == 0 and s.drops >= 2 and s.storm > 0.4:       # slightly wrong, and going the other way
            head = 3.0 - 0.8 * st["head"]
            lit = worm(head, head + long, 0.9 * size, st["flare"], st["note"] + 3)[bins] * power * canon * (1 - b)
            rgb[i] *= (1 - np.clip(lit * 2.5, 0, 1))[:, None]
            rgb[i] += lit[:, None] * c["wrong"]
