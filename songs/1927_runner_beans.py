"""Runner beans on chain-link. A hard grey diamond fence fills the front under one orange sodium lamp, which
surges on the snare, and a lime tip feels its way round it, over, under, over, a step on every shaker hit.
Another comes the other way. The fence pulls tight and dark before a drop, then springs wide open and
scarlet flowers pop at the crossings, half of them on each kick, while the bass makes the wire sag. Every
third scene the fence falls back off its feet and lies down as a green garden bed, and the front becomes
bean rows with flowers climbing the poles. Without the beat there are only the tips, the lamp and shut buds.
"""
import numpy as np
from cube_dance.songkit import Place, Score

API = 1
SONG = {"title": "Ghettos & Gardens - Claude VonStroke Beverly Hills Coyote Mix", "artist": "Justin Martin/Claude VonStroke",
        "bpm": 123.0, "seconds": 470}
SWATCHES = {"wire": "#8d9bab", "sodium": "#ff8c14", "lime": "#a6ff14", "leaf": "#157a1e", "scarlet": "#ff1220", "eye": "#fff0c8"}


def setup(cube):
    at = Place(cube)
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = np.asarray(at.x), np.asarray(at.y), np.asarray(at.z)
    # Round the front square from the bottom left: up, across, down, back. The back copies it.
    upright = np.abs(x) >= np.abs(y)
    loop = np.where(upright, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2), np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2))
    # A flower at every corner and two on every edge
    spots = [np.asarray(p, np.float32) for p in cube.corner_xyz]
    for a in range(8):
        for d in (4, 2, 1):
            if a < a ^ d:
                p, q = np.asarray(cube.corner_xyz[a]), np.asarray(cube.corner_xyz[a ^ d])
                spots += [p + (q - p) / 3, p + (q - p) * 2 / 3]
    spots = np.array(spots, np.float32)
    gaps = np.linalg.norm(xyz[:, None] - spots[None], axis=2)
    near = gaps.argmin(axis=1)
    cells = np.round((spots / 1.3 + 1) * 1.5).astype(int).sum(axis=1)
    lamp = np.linalg.norm(xyz - np.array([-1.3, 1.3, 1.3], np.float32), axis=1)
    return {"score": Score(), "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "loop": (loop % 4).astype(np.float32),
            "faces": np.abs(z) > 0.84, "front": z > 0, "side": (np.abs(x) > 0.9) & (np.abs(z) <= 0.95), "post": at.post | at.corner,
            "near": near, "gap": gaps[np.arange(len(near)), near].astype(np.float32), "odd": cells % 2, "high": (spots[:, 1] / 1.3 + 1) / 2,
            "lamp": lamp.astype(np.float32), "bloom": np.zeros(len(spots)), "kicks": 0, "grow": 0.4, "tip": 0.4, "sag": 0.0,
            "fall": 0.0, "open": 0.0, "tight": 0.0, "surge": 0.0, "slide": 0.0, "slid": 0.0, "climb": 0.0, "act": 0.0}


def wires(a, b, cell, wide):
    """Two sets of slanting lines that cross in diamonds."""
    return (((a + b) / cell % 1.0) < wide) | (((a - b) / cell % 1.0) < wide)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["bloom"][:] = 0.0
        st["grow"] = st["tip"] = 0.4
        st["fall"] = st["open"] = st["tight"] = 0.0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive
    party = s.storm if s.drops else 0.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    scene = (s.scene + (2 if s.drops >= 3 else 0)) % 3
    bed = party > 0.35 and busy > 0.4 and scene == 2
    ease("fall", 1.0 if bed else 0.0, 1.0)
    ease("open", 1.0 if party > 0.3 and busy > 0.4 else 0.0, 0.25, 2.0)
    ease("tight", float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 and s.since > 4 else 0.0, 0.4, 0.05)
    ease("sag", ear.rumble * busy, 0.12, 0.6)
    ease("act", 1.0 if s.opened >= 32 or s.drops else 0.0, 1.0)
    st["surge"] = 1.0 if ear.snap else st["surge"] * np.exp(-beats / 0.45)
    if ear.snap:
        st["grow"] += 0.10  # the shaker moves the tips on
    st["grow"] += beats * (0.05 + 0.10 * ear.air)
    st["tip"] += (st["grow"] - st["tip"]) * (1 - np.exp(-beats / 0.12))
    if ear.beat and ear.beats % 4 == 0 and busy > 0.4:
        st["slide"] += 0.5
    st["slid"] += (st["slide"] - st["slid"]) * (1 - np.exp(-beats / 0.25))
    st["climb"] += beats / 8
    hush = 1 - 0.8 * st["tight"]

    # The fence: upright at the front, or fallen back on the ground
    x, y, z = st["x"], st["y"], st["z"]
    down = st["fall"] ** 2 * np.pi / 2
    e, g = float(np.cos(down)), float(np.sin(down))
    off = (y + 1.3) * g + (z - 1.3) * e
    tall = (y + 1.3) * e - (z - 1.3) * g
    cell = 0.62 + 0.40 * st["open"] - 0.16 * st["tight"]
    droop = (0.10 + 0.32 * st["open"]) * st["sag"] * (1.25 - np.square(x / 1.35))
    mesh = (np.abs(off) < 0.30) & wires(x + st["slid"] * cell, tall + droop, cell, 0.24)
    if st["act"] > 0.05:
        mesh = mesh | ((st["side"] | (z < -1.0)) & (st["fall"] < 0.5) & wires(x + z, y + droop, cell, 0.13))
    gleam = 0.75 + 0.25 * np.sin(2.2 * (x + y) - st["climb"] * 2 * np.pi)  # the lamp's buzz sliding along the wire
    grey = (0.26 + 0.18 * busy + 0.22 * st["sag"]) * gleam * alive * hush * (0.35 + 0.65 * busy)
    paint = c["wire"] + (c["leaf"] * 1.5 - c["wire"]) * st["fall"]
    k = np.flatnonzero(mesh)
    rgb[k] += (paint * grey[k, None]).astype(np.float32)
    # The sodium lamp on the top left corner. Its light only shows on what it hits
    pool = np.clip(1 - st["lamp"] / (1.5 + 0.9 * st["surge"] * busy + 0.3 * st["act"]), 0, 1)
    k = np.flatnonzero(pool > 0)
    shine = (0.55 + 0.6 * st["surge"] * busy) * alive * hush * (1 - 0.7 * st["fall"])
    rgb[k] += c["sodium"] * (pool[k] * (0.18 + 0.95 * mesh[k]) * shine).astype(np.float32)[:, None]

    # Bean rows: poles of leaf with gaps climbing them, while the fence is a bed
    if st["fall"] > 0.05:
        rungs = ((y / 1.3 - st["climb"] * 2) * 1.5 % 1.0) < 0.62
        rgb += c["leaf"] * (st["post"] * rungs * st["fall"] * (0.75 + 0.5 * st["sag"]) * alive * hush)[:, None]

    # Flowers at the crossings, half of them on each kick
    bloom = st["bloom"]
    bloom *= np.exp(-beats / 0.8)
    if ear.kick and busy > 0.4 and party > 0.25:
        st["kicks"] += 1
        if bed:  # they climb the rows instead, a step a kick
            bloom[np.abs(st["high"] - (st["kicks"] % 4) / 3) < 0.1] = 1.0
        else:
            bloom[st["odd"] == st["kicks"] % 2] = 1.0
    rgb *= s.light

    # The vines. Bright where they go over the wire, dark where they go under
    long = 0.9 + 0.25 * st["act"]
    heads = []
    for i in range(2):
        if i and st["act"] < 0.05:
            break
        way = st["loop"] if i == 0 else (3 - st["loop"]) % 4
        behind = (st["tip"] - way) % 4.0
        body = st["faces"] & (behind < min(long, st["grow"]))
        body &= st["front"] | (st["act"] > 0.5)
        over = (way * 5 % 1.0) < 0.58
        fade = np.clip(1.15 - behind / long, 0, 1)
        k = (0.7 + 0.3 * st["surge"]) * alive * s.hero_light * (1.0 if i == 0 else st["act"])
        green = np.where(over[:, None], c["lime"] * 0.85, c["leaf"] * 0.55)
        heads.append((body & (behind < 0.10 + 0.05 * st["surge"]), k))
        rgb[body] = rgb[body] * 0.15 + green[body] * (fade[body] * k)[:, None]

    # The flowers sit on the vines, and the tips stay on top of everything
    size = bloom[st["near"]]
    bud = 0.055 if s.drops or st["act"] > 0.5 else 0.0
    k = np.flatnonzero(st["gap"] < np.maximum(bud, (0.09 + 0.31 * np.sqrt(size)) * st["open"]))
    size = size[k].astype(np.float32)
    rgb[k] = c["scarlet"] * ((0.40 + 0.65 * size) * float(alive * hush * s.light))[:, None]
    rgb[k] += c["eye"] * ((st["gap"][k] < 0.07) * size * float(st["open"] * alive * s.light))[:, None]
    for head, bright in heads:
        rgb[head] = (c["lime"] * 0.7 + c["eye"] * 0.4) * bright
