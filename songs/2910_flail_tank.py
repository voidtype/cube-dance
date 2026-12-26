"""A mine-clearing tank with its flail going. A striped drum lies across the front of the frame and never stops turning.
Steel chains whirl off it, seen as hard bright links racing out along everything around it, and each kick beats khaki
dust up the posts. Two slit lamps glow behind, dull mustard, and small red dots wait under the soil.
The drop is the chains finding them: one after another a black-and-orange fountain goes straight up a post and spills
along the top. After that every snare finds a mine. The drum climbs the frame every few bars and flails both ways."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tanktastic2", "artist": "", "bpm": 174.0, "seconds": 312}
SWATCHES = {"khaki": "#a8843a", "mustard": "#d9a400", "steel": "#cfdde0", "fire": "#ff4a00", "flash": "#ffd27a", "mine": "#ff0010"}
TAU = 2 * np.pi
SPOTS = ((-1, 1), (1, 1), (0, 1), (-1, -1), (1, -1))  # under each post, and one in the middle of the front


def setup(cube):
    at = Place(cube)
    x, z, up = at.x, at.z, at.up * 2
    top, low = at.y > 0.74, at.y < -0.74
    paths = []
    for a, b in SPOTS:
        if a:  # up the post, then out along the top. On the floor, only a short way.
            out = np.abs(x - a) + np.abs(z - b)
            d = np.where(top, 1.8 + out, np.where(low, out * 1.5 + 0.1, np.where(out < 0.6, up, 9.0)))
        else:  # out along the front floor, then up both front posts
            d = np.where(z < 0.7, 9.0, np.where(low, np.abs(x), np.where(top, 3.0 + 1 - np.abs(x), 0.9 + up)))
        paths.append(d)
    noise = cube.rng.random((64, 97)).astype(np.float32)
    return {"hero": Hero("bass", 60, 320), "score": Score(), "at": at, "path": np.stack(paths).astype(np.float32),
            "noise": noise, "far": np.abs(x).astype(np.float32), "row": np.floor(at.up * 15).astype(int), "col": (at.run * 7) % 97, "dim": np.where(z > 0.7, 1.0, 0.6).astype(np.float32),
            "side": np.where(x > 0, 0.5, 0.0), "post4": (x > 0).astype(int) + 2 * (z < 0),
            "spin": 0.0, "height": -0.92, "dust": np.zeros(4), "foot": 0, "crack": 0.0, "snapped": 9.0,
            "age": np.full(5, 99.0), "next": 0, "reach": 1.2, "tick": 0.0, "wild": 0.0, "count": 0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["dust"][:], st["age"][:] = 0.0, 99.0
        st.update(height=-0.92, crack=0.0, wild=0.0)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    ease = lambda now, to, slow: float(now + (to - now) * (1 - math.exp(-beats / slow)))
    hush = float(np.clip((s.togo - 0.7) / 10, 0, 1)) if s.togo < 90 else 1.0  # the chains are reeled in before a drop
    raid = s.drops > 0 and drive > 0.3
    scene = (s.scene if s.drops else ear.beats // 32) % 4

    # --- the break ---
    if ear.beat or ear.kick:
        st["foot"] += 1
        st["dust"][[st["foot"] % 2, 2 + (st["foot"] + 1) % 2]] = 1.0
    st["dust"] *= math.exp(-beats / 0.55)
    st["snapped"] += beats
    snare = ear.snap and st["snapped"] > 0.8
    if snare:
        st["snapped"], st["crack"] = 0.0, 1.0
    st["crack"] *= math.exp(-beats / 0.3)

    def blow(i):
        st["age"][i] = 0.0

    chain = raid and s.since < 16  # down the floor, one a beat
    if s.drop:
        st["next"], st["count"] = 0, 0
        blow(2)
        if s.drops >= 2:
            blow(3), blow(4)
    elif raid and hush == 1.0 and (ear.beat if chain else snare):
        blow((0, 1, 3, 2, 4, 1, 0, 2)[st["next"] % 8])
        if s.drops >= 2 and st["next"] % 2:
            blow((4, 3, 0, 0, 1, 3, 4, 3)[st["next"] % 8])
        st["next"] += 1
    st["age"] += beats

    # --- the drum and its chains ---
    st["height"] = ease(st["height"], (-0.92, -0.92, 0.0, 0.92)[scene] if hush == 1.0 and drive > 0.4 else -0.92, 1.6)
    st["wild"] = ease(st["wild"], 1.0 if raid else 0.0, 0.5)
    st["spin"] += way * beats * (1.25 + 0.5 * st["wild"] + 0.6 * h.level * drive)
    dy, dz = at.y - st["height"], at.z - 0.92
    r = np.hypot(dy, dz)
    ang = np.arctan2(dy, -dz) / TAU
    drum = r < 0.30
    st["reach"] = ease(st["reach"], (0.55 + 1.0 * ear.rumble + 0.5 * h.level + 0.5 * st["crack"]) * (0.35 + 0.65 * drive), 0.25)
    reach = st["reach"] * (0.12 + 0.88 * hush)
    arms = 2 if scene % 2 == 0 else 3
    lash = (arms * ang + 1.35 * r + st["side"] * (1 if scene != 1 else 0) + 1.5 * st["far"] * (r > 1.4) - st["spin"]) % 1.0
    link = np.clip((0.27 + 0.12 * st["crack"] - np.abs(lash - 0.5) * 2) * 9, 0, 1) * np.clip((reach + 0.35 - r) * 10, 0, 1) * ~drum
    steel = c["steel"] * (0.62 + 0.5 * st["crack"]) + c["mustard"] * 0.12
    rgb += steel * (link * st["dim"])[:, None]
    stripes = (at.x * 2.2 + 3 * ang + 0.6 * st["spin"]) % 1.0 < 0.5
    rgb += c["mustard"] * (drum * np.where(stripes, 0.75 + 0.3 * h.level, 0.05))[:, None]

    # --- khaki dust, beaten up the posts in ragged clods ---
    clod = st["noise"][(st["row"] + st["foot"] * 5) % 64, st["col"]]
    puff = st["dust"][st["post4"]] * drive * hush
    dust = (at.up < puff * (0.30 + 0.50 * clod)) * (clod > 0.25) * ~drum
    rgb += c["khaki"] * (dust * (0.40 + 0.45 * puff))[:, None]
    ground = (at.y < -0.74) * ~drum * (clod < 0.15 + 0.3 * ear.rumble)
    rgb += c["khaki"] * (ground * 0.22 * (0.3 + 0.7 * hush))[:, None]

    # --- two slit lamps behind ---
    slit = (np.abs(at.y - 0.28) < 0.07) * (at.z < -0.7) * at.post
    slit = slit + (np.abs(at.y - 0.92) < 0.10) * (at.z < -0.7) * (np.abs(np.abs(at.x) - 0.5) < 0.22)
    rgb += c["mustard"] * (np.minimum(slit, 1) * (0.45 + 0.5 * st["crack"]))[:, None]

    # --- the mines, and the fountains when the chains find them ---
    st["tick"] += way * beats / 2
    for i, d in enumerate(st["path"]):
        age = st["age"][i]
        if age > 3:
            blink = 0.35 + 0.65 * (0.5 + 0.5 * np.cos(TAU * (st["tick"] + i / 5))) ** 2
            dot = d < (0.16 if i == 2 else 0.24)
            rgb[dot] = c["mine"] * blink * (1.0 if at.z[dot].max() > 0 else 0.7)
        else:
            tall = 3.0 if s.since < 40 else 2.5
            head = tall * (1 - (1 - min(1.0, age / 0.9)) ** 2)
            tail = tall * np.clip((age - 0.9) / 1.6, 0, 1)
            near = np.flatnonzero((d < head) & (d >= tail))
            lump = st["noise"][(np.floor(d[near] * 6 - 5 * age).astype(int)) % 64, st["col"][near]]
            heat = np.clip(1.25 - (head - d[near]) / 1.1 - 0.25 * age, 0, 1)[:, None]
            tone = c["fire"] + (c["flash"] - c["fire"]) * heat
            rgb[near] = tone * (np.where(lump > 0.30, 1.0, 0.03) * np.clip(1.25 - 0.3 * age, 0.25, 1))[:, None]
    rgb *= alive * max(s.light, 0.25 if s.togo < 1 else 0.0)
