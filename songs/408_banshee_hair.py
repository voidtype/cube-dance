"""A banshee combing her hair at a window. Long silver strands hang from the front top left corner, along the top, down
both front posts and over the floor, and a comb of darkness draws slowly down them with a glint on every tooth. The
drop is the scream: the hair whips out flat across the ceiling, cracking back the other way on every snare, while the
glass-green edges of the window split into shards that jump apart on the kick and shiver with the bass. Later it
is thrown down the posts, then from corner to corner. Every shriek tears a white gash out through the hair."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01-04 - Noisia  - Banshee (Original Mix)", "artist": "", "bpm": 172.0, "seconds": 301}
SWATCHES = {"silver": "#cfdcff", "moon": "#3a50e0", "glass": "#10ff80", "deep": "#008a52", "white": "#ffffff"}
KNOBS = {"hair": Knob(1.0, 0.4, 1.5), "glass": Knob(1.0, 0.3, 1.5)}
PADS = {"scream": Pad("fire", "white")}


def setup(cube):
    at = Place(cube)
    xyz = np.array(cube.xyz, np.float32) / 1.33
    x, y, z = xyz.T
    axis = np.abs(xyz).argmin(axis=1)
    rng = cube.rng
    # How far hair from each front top corner has to hang to reach a light, in edges
    left = ((x + 1) + (1 - y) + (1 - z)) / 2
    right = ((1 - x) + (1 - y) + (1 - z)) / 2
    top = y > 0.70
    along = np.where(axis == 0, x, np.where(axis == 1, -y, -z))  # rightwards, down, or away from the crowd
    piece = np.floor((along + 1.2) / 0.22).astype(int)
    edge = at.edge
    shard = (piece * 7 + edge * 31) % 64
    return {"hero": Hero("lead", 600, 1500), "score": Score(), "at": at, "left": left, "right": right,
            "top": top, "along": along.astype(np.float32), "piece": piece, "shard": shard,
            "in": ((along + 1.2) / 0.22 - piece - 0.5).astype(np.float32),
            "throw": rng.random((16, 64)).astype(np.float32), "lane": at.lane.astype(np.float32),
            "wave": rng.random((32, 256)).astype(np.float32), "pick": (at.lane * 997).astype(int) % 32,
            "near": np.where(z > 0.70, 1.0, np.where(z > -0.70, 0.42, 0.22)).astype(np.float32), "front": z > 0.70,
            "flow": 0.0, "comb": 0.0, "whip": 0.0, "way": 1, "burst": 0.0, "toss": 0, "gash": [], "grown": 0.0,
            "side": 0, "jolt": 0, "snap": 0.0}


def strands(st, dist, move, long, share):
    """Hair: every strip is one strand, a row of long locks sliding along it with dark between."""
    v = dist / long - move / long + 7.3 * st["lane"]
    n = np.floor(v).astype(int)
    part = v - n
    keep = st["wave"][st["pick"], n % 256] < share
    # Bright at the front end, thinning out behind
    return keep * np.clip((0.94 - part) / 0.04, 0, 1) * (0.30 + 0.70 * part)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["gash"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    wild = float(np.clip((s.storm - 0.36) / 0.10, 0, 1))
    calm = 1 - wild
    scene = s.scene % 4 if wild > 0 else 0
    n = ear.beats

    if ear.kick:
        st["burst"], st["jolt"] = 1.0, st["jolt"] + 1
    st["burst"] *= np.exp(-beats / 0.45)
    if ear.snap:
        st["way"], st["snap"] = -st["way"], 1.0
        st["toss"] += 1
    st["snap"] *= np.exp(-beats / 0.5)
    if s.drop or f.pad["scream"].pressed:
        st["gash"] = [[-0.5 * j, 1.0] for j in range(3)]
        st["way"], st["burst"] = 1, 1.0
    elif h.note and (not st["gash"] or st["gash"][-1][0] > 0.4):
        st["gash"] = st["gash"][-3:] + [[0.0, 0.55 + 0.45 * h.level]]
    left, right, near = st["left"], st["right"], st["near"]
    dist = left if st["side"] == 0 else right

    # --- combing: hair hangs from one corner and darkness is drawn down it ----------------
    if calm > 0.01:
        st["side"] = 0
        st["flow"] += way * beats * (0.05 + 0.05 * drive)
        st["grown"] = min(1.0, st["grown"] + beats / 48)
        st["comb"] = (st["comb"] + way * beats / 16) % 1.0
        hair = strands(st, left, st["flow"], 0.95, 0.40 + 0.10 * drive)
        hair = hair * np.clip((1.1 + 2.3 * st["grown"] - left) * 8, 0, 1)  # it grows as she sits there
        # Five teeth in a row
        gap = left - (-0.6 + 3.4 * st["comb"])
        tooth = (gap + 0.5) / 0.20
        inside = (gap > -0.5) & (gap < 0.5)
        dark = inside * (np.abs(tooth % 1 - 0.5) < 0.30)
        glint = inside * np.clip(1 - np.abs(np.abs(tooth % 1 - 0.5) - 0.36) / 0.06, 0, 1)
        hair *= 1 - dark
        light = hair * near * (0.24 + 0.24 * drive + 0.20 * h.shine + 0.2 * ear.thump * drive) * calm * alive
        cool = np.clip(left / 2.6, 0, 1)[:, None]
        rgb += (c["silver"] * (1 - cool) + c["moon"] * cool) * light[:, None]
        rgb += c["white"] * (glint * near * (0.35 + 0.65 * st["snap"]) * calm * alive * 0.75)[:, None]
        # The window she sits at: its sill answers the kick
        sill = st["front"] * ~st["top"] * (st["piece"] % 2 == st["jolt"] % 2)
        rgb += c["glass"] * (sill * (np.abs(st["in"]) < 0.34) * st["burst"] * drive * calm * 0.75 * alive)[:, None]

    # --- the scream -------------------------------------------------------------------------
    if wild > 0.01:
        st["grown"] = 1.0
        full = (0.78 + 0.22 * s.storm) * (1 + 0.38 * np.clip(1.5 - s.since / 16, 0, 1))  # the drop hits hardest
        # The whip: fast along the ceiling, and it cracks round to the other side on the snare
        st["whip"] += way * st["way"] * beats * (0.75 + 0.75 * ear.rumble + 1.6 * st["snap"])
        if scene == 0:
            where, path = st["top"], st["along"] * 0.5
        elif scene == 1:  # thrown down the posts, the window breaks above
            where, path = ~st["top"], left * 0.8
        elif scene == 2:  # thrown from one front corner, then the other
            if ear.beat and n % 4 == 0:
                st["side"] ^= 1
            where, path = dist < 1.75, dist * 0.8
        else:  # round and round over everything in front
            where, path = st["front"], np.where(st["top"], left, -left) * 0.8
        hair = strands(st, path, st["whip"] if scene != 2 else abs(st["whip"]), 0.42, 0.72 + 0.20 * st["snap"])
        light = hair * where * near * (0.70 + 0.40 * st["snap"]) * full * wild * alive * k["hair"]
        warm = st["lane"][:, None] < 0.35
        rgb += np.where(warm, c["moon"], c["silver"]) * light[:, None]
        # The glass: shards, each thrown its own way by the kick
        jump = st["throw"][st["jolt"] % 16, st["shard"]]
        shiver = 0.20 * (jump - 0.5) * (st["burst"] + 0.5 * ear.rumble * np.sin(f.t * 40 + 40 * jump))
        half = 0.38 - 0.18 * st["burst"] * jump
        body = np.abs(st["in"] + shiver) < half
        on = jump < 0.44 + 0.34 * st["burst"]
        pane = ~where if scene != 3 else ~st["front"] | (st["burst"] > 0.55) & ~st["top"]
        lit = pane * body * on * near * (0.32 + 0.30 * ear.rumble + 0.60 * st["burst"]) * full * wild * drive * alive * k["glass"]
        rgb += np.where((jump > 0.22)[:, None], c["glass"], c["deep"]) * lit[:, None]
    rgb *= s.light

    # --- the shriek: a gash that tears out from her head, through everything -----------------
    st["gash"] = [[q + beats, p] for q, p in st["gash"] if q < 2.0]
    for q, power in st["gash"]:
        if q > 0:
            gap = dist - 1.7 * q
            cut = np.clip(1.4 - np.abs(gap) / 0.10, 0, 1)
            shadow = np.clip(1.4 - np.abs(gap + 0.22) / 0.14, 0, 1)
            rgb *= (1 - 0.95 * shadow)[:, None]
            rgb += c["white"] * (cut * near * power * (1 - 0.35 * q) * (0.55 + 0.45 * wild) * alive * s.hero_light)[:, None]
    head = np.clip(1.5 - dist / 0.16, 0, 1)
    rgb += c["white"] * (head * (0.25 + 0.75 * h.level) * alive * s.hero_light)[:, None]
    f.light("scream", c["white"], 0.3 + 0.7 * h.shine)
