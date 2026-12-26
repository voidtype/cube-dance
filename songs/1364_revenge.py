"""Revenge, served cold. One pale icicle grows down the front left post, a bead at a time, always
pointing at the same dull red spot on the floor. Frost creeps out from its root, and the red spot aches
along the floor with each kick. Nothing hurries.

In the black before the drop it lets go: one straight fall, the only light there is. Where it lands the
red shatters, and splinters of red and ice race out along the whole frame and stand there, hard-edged.
Kicks make one half of the splinters stab out and then the other, snares turn a third of them white, and the bass
heats the floor. Meanwhile the next icicle is already growing on the other front post, and every sixteen
beats it falls and shatters everything again. In the second drop two grow and fall together.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Revenge", "artist": "Gridlok, Prolix", "bpm": 171.87, "seconds": 276}
SWATCHES = {"ice": "#8fd0ff", "frost": "#2c6cc8", "dull": "#8c0a04", "red": "#ff1808", "white": "#eef8ff"}
BEADS = 16
FEET = (1, 5)  # the front bottom corners, left and right


def splinters(cube, at, u, rng):
    """Cut the frame into uneven shards, counted outwards from where the icicle lands."""
    cuts = np.cumsum(0.17 + 0.20 * rng.random(24))
    slant = 0.035 * np.sin(9.0 * at.lane) + 0.03 * (at.x + at.y - at.z)
    v = np.clip(u + slant, 0, cuts[-2])
    cell = np.searchsorted(cuts, v)
    low = np.concatenate(([0.0], cuts))
    part = (v - low[cell]) / (low[cell + 1] - low[cell])
    name = cell + 25 * at.edge
    lots = 25 * 12
    return {"u": u.astype(np.float32), "part": part.astype(np.float32), "half": ((cell + at.edge) % 2).astype(int),
            "third": rng.integers(0, 3, lots)[name], "long": (0.25 + 0.75 * rng.random(lots)).astype(np.float32)[name],
            "tint": rng.random(lots).astype(np.float32)[name]}


def setup(cube):
    at = Place(cube)
    spots = np.asarray(cube.corner_xyz) / 1.3
    xyz = np.stack((at.x, at.y, at.z), 1)
    walk = [np.abs(xyz - spots[k]).sum(axis=1) / 2 for k in range(8)]  # along the frame, 1 is an edge
    posts = []
    for foot in FEET:
        mine = np.flatnonzero((np.sign(at.x) == spots[foot][0]) & (np.abs(at.x) > 0.72) & (at.z > 0.72))
        posts.append((mine, (1 - at.y[mine]) / 2))
    return {"hero": Hero("lead", 320, 1100), "score": Score(), "at": at, "walk": walk, "posts": posts,
            "shards": [splinters(cube, at, walk[k], cube.rng) for k in FEET],
            "near": (0.6 + 0.4 * (at.z > 0.6)).astype(np.float32),
            "size": 2.0, "drop_at": None, "side": 0, "age": 99.0, "n": 0, "kick": 0.0, "snap": 0.0, "ache": 9.0,
            "turn": 0, "third": 0, "stab": np.zeros(2), "bead": 0.0, "power": 0.0, "creep": 0.0, "raged": False, "hit": 0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(size=2.0, drop_at=None, age=99.0, n=0, creep=0.0, power=0.0)
    alive = min(1.0, 3 * f.energy)
    storming = s.since < 20 or s.storm > 0.6 or s.drops > 0 and s.drive > 0.6
    st["power"] += (storming - st["power"]) * (1 - np.exp(-beats / (0.05 if storming else 2.0)))
    if st["raged"] and not storming:
        st["size"], st["creep"], st["drop_at"] = 2.0, 0.0, None  # it starts again from nothing
    st["raged"] = storming
    power, both = st["power"], s.drops >= 2

    # --- when it grows, when it falls
    st["age"] += beats
    st["ache"] += beats
    st["kick"] *= np.exp(-beats / 0.45)
    st["snap"] *= np.exp(-beats / 0.45)
    st["bead"] *= np.exp(-beats / 0.5)
    st["stab"] *= np.exp(-beats / 1.1)
    landed = False
    if st["drop_at"] is not None:
        st["drop_at"] += beats
        landed = st["drop_at"] > 0.75
    if ear.beat:
        st["kick"], st["ache"] = 1.0, 0.0
        st["turn"] ^= 1
        st["stab"][st["turn"]] = 1.0
        if storming:
            st["n"] += 1
            st["size"], st["bead"] = min(BEADS - 2.0, st["size"] + 1), 1.0
            if st["n"] % 16 == 15 and s.since > 8:
                st["drop_at"] = 0.0
        else:  # patient: about eight beats for each bead
            was = int(st["size"])
            st["size"] = min(BEADS - 3.0, st["size"] + 0.12)
            st["bead"] = 1.0 if int(st["size"]) > was else max(st["bead"], 0.4)
        if not storming:
            st["n"] += 1
    if ear.snap:
        st["snap"] = 1.0
        st["third"] = (st["third"] + 1) % 3
    if h.note and not storming:
        st["bead"] = 1.0
        st["size"] = min(BEADS - 3.0, st["size"] + 0.04)
    if not storming and s.togo < 0.75 and st["drop_at"] is None:
        st["drop_at"] = 0.75 - s.togo
    if s.drop:
        landed, st["n"] = True, 0
        if s.drops == 1:
            st["side"] = 0
    if landed:
        st["age"], st["drop_at"], st["size"] = 0.0, None, 1.0
        st["hit"] = st["side"]
        st["side"] ^= 1
    if not storming and power < 0.05 and st["n"] == 0:
        st["side"] = 0
    side = st["side"]

    # --- waiting: frost from the root, and the red spot that it means
    wait = (1 - power) * alive
    if wait > 0.01:
        st["creep"] += ((0.35 + 1.0 * st["size"] / BEADS) - st["creep"]) * (1 - np.exp(-beats / 8))
        root = st["walk"][FEET[side] + 2]
        frost = np.clip((st["creep"] + 0.10 * np.sin(17 * at.lane) - root) * 14, 0, 1)
        bite = 0.20 + 0.35 * st["snap"] * (at.grain > 0.5) + 0.35 * h.level * (at.grain > 0.6)
        rgb += (frost * bite * st["near"] * wait)[:, None] * c["frost"]
        floor = st["walk"][FEET[side]]
        sore = np.clip((0.20 + 0.10 * st["kick"] - floor) * 14, 0, 1) * (0.55 + 0.45 * st["kick"])
        wave = np.clip((0.13 - np.abs(floor - 0.1 - 1.1 * st["ache"])) * 14, 0, 1) * np.exp(-st["ache"] / 0.7) * s.drive
        low = at.y < -0.7
        rgb += ((sore + 0.8 * wave * low) * wait)[:, None] * c["dull"]

    # --- shattered
    if power > 0.01:
        hit = st["hit"]
        shard = st["shards"][hit]
        u = np.minimum(st["shards"][0]["u"], st["shards"][1]["u"]) if both else shard["u"]
        front = st["age"] * 2.6 + 0.35
        there = np.clip((front - u) * 14, 0, 1)
        fresh = max(0.0, 1 - st["age"] / 10)
        reach = shard["long"] * (0.22 + 0.62 * st["stab"][shard["half"]] + 0.30 * fresh)
        part = shard["part"]
        if s.scene % 2:  # they stop standing still and slide away from the blow
            part = (part - 0.25 * s.ear.beats - 0.25 * (1 - st["kick"])) % 1.0
        lit = np.clip((reach - part) * 9, 0, 1) * there * st["near"] * power
        blood = 0.62 if s.scene % 4 < 2 else 0.38
        cold = shard["tint"] > blood
        glow = lit * (0.55 + 0.45 * st["stab"][shard["half"]])
        rgb += (glow * ~cold)[:, None] * c["red"]
        rgb += (glow * cold * 0.9)[:, None] * c["ice"]
        flash = (shard["third"] == st["third"]) * st["snap"] * lit
        rgb += (flash * 0.9)[:, None] * c["white"]
        edge = np.clip(1 - np.abs(u - front) / 0.16, 0, 1) * (st["age"] < 1.6)
        rgb += (edge * power)[:, None] * c["white"]
        heat = np.clip((-0.97 + 0.25 * ear.rumble - at.y) * 14, 0, 1) * ear.rumble
        rgb += (heat * 0.45 * power)[:, None] * c["red"]
    rgb *= s.light

    # --- the icicle, over everything, falling even in the dark
    for k, (idx, down) in enumerate(st["posts"]):
        if k != side and not (both and power > 0.5):
            continue
        size = int(st["size"]) / BEADS
        if st["drop_at"] is not None:
            gone = np.clip(st["drop_at"] / 0.75, 0, 1) ** 2 * (1 - size)
            top, tip, bright = gone * 1.2, gone + size, 1.0
        else:
            top, tip, bright = -1.0, size, s.hero_light
        solid = (down < tip) & (down > top)
        rows = (down * BEADS) % 1.0
        bead = np.where(rows < 0.72, 1.0, 0.0) if st["drop_at"] is None else 1.0
        last = np.clip(1 - np.abs(down - tip + 0.03) * BEADS / 1.2, 0, 1)
        clear = np.clip((tip + 0.12 - down) * 14, 0, 1)
        rgb[idx] *= (1 - clear * bright)[:, None]  # it has the post to itself
        body = solid * bead * (0.50 + 0.25 * h.level + 0.25 * (st["drop_at"] is not None)) * alive * bright
        rgb[idx] += body[:, None] * c["ice"]
        rgb[idx] += (last * solid * (0.35 + 0.65 * st["bead"]) * alive * bright)[:, None] * c["white"]
