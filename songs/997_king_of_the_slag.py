"""King of the slag heap. Rough black lumps tumble down the front posts and pile up, and a small gold
crown scrambles to stay on the peak, hopping and throwing gold sparks along the rail with each syllable.
At the drop the heap catches fire from underneath: every kick heaves it, the gaps between the lumps
crack open and orange shows through, higher the harder it hits, with the crown untouched on top. Later the
peak slides from side to side, the heap caves in and is climbed again, and finally the lumps themselves
glow white-hot with black cracks between them."""
import math

import numpy as np
from cube_dance.songkit import Hero, Score, box, turned

API = 1
SONG = {"title": "On Top Feat. T.Shirt", "artist": "Flume", "bpm": 186, "seconds": 228}
SWATCHES = {"slag": "#5a4a86", "ember": "#ff2400", "fire": "#ff5c00", "gold": "#ffd030", "hot": "#fff0b0"}


def setup(cube):
    use = np.flatnonzero(cube.xyz[:, 2] > -0.6)  # the far side stays dark
    p = cube.xyz[use].astype(np.float32)
    rng = cube.rng
    # rough lumps: every light belongs to its nearest stone, and the gaps are where two are equally near
    seeds = p[rng.choice(len(p), 900, replace=False)]
    keep = []
    for q in seeds:
        if all(np.linalg.norm(q - k) > 0.42 for k in keep):
            keep.append(q)
    seeds = np.array(keep, np.float32)
    gap = np.linalg.norm(p[:, None] - seeds[None], axis=2)
    two = np.sort(gap, axis=1)[:, :2]
    stone = gap.argmin(axis=1)
    x, y, z = p.T
    return {"use": use, "draw": np.zeros((len(use), 3), np.float32), "hero": Hero("voice", 250, 1400), "score": Score(), "p": p, "x": x, "y": y, "z": z,
            "seam": two[:, 1] - two[:, 0], "stone": stone, "sy": seeds[stone, 1], "sx": seeds[stone, 0],
            "sz": seeds[stone, 2], "luck": rng.random(len(seeds)).astype(np.float32)[stone],
            "depth": np.where(z > 0.85, 1.0, 0.65).astype(np.float32),
            "front": z > 0.85, "peak": 1.15, "goal": 1.15, "high": -1.2, "kick": 0.0, "heave": 0.0,
            "falls": [], "side": 1, "hop": 0.0, "sparks": [], "tick": 0, "burn": 0.0, "cave": 0.0, "crack": 0.0}


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def render(f, out):
    st, c = f.state, f.colour
    rgb = st["draw"]
    rgb.fill(0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, float(f.dt / s.span)
    x, y, z, front, depth = st["x"], st["y"], st["z"], st["front"], st["depth"]
    if f.discontinuity:
        st["falls"].clear(), st["sparks"].clear()
        st.update(kick=0.0, hop=0.0, burn=0.0, cave=0.0, crack=0.0)
    alive = float(min(1.0, 4 * f.energy))
    busy = float(max(s.storm, s.drive))
    storm = s.storm > 0.5
    scene = s.scene % 4 if storm else 0

    # --- what's heard
    st["kick"] = 1.0 if ear.kick else st["kick"] * math.exp(-db / 0.9)
    st["crack"] = 1.0 if ear.snap else st["crack"] * math.exp(-db / 0.7)
    st["hop"] = 1.0 if h.note else st["hop"] * math.exp(-db / 0.6)
    st["burn"] += ((busy if s.drops else 0.25 * busy) - st["burn"]) * (1 - math.exp(-db / (0.3 if s.since < 4 else 3)))
    st["tick"] += int(ear.beat)

    # --- where the peak is, and the scramble to stay on it
    if ear.beat and st["tick"] % 8 == 0:
        if not storm:
            st["goal"] = -st["goal"] if abs(st["goal"]) > 0.9 else 1.15
        elif scene == 1:
            st["goal"] = -1.15 if st["goal"] > 0 else 1.15
        else:
            st["goal"] = (-0.55, 0.35, 0.7, -0.2)[st["tick"] // 8 % 4]
    if s.drop:
        st["goal"], st["cave"] = 0.0, 0.0
    if storm and scene == 2 and ear.beat and st["tick"] % 16 == 0:
        st["cave"] = 1.0
        st["goal"] = 1.15 if st["goal"] < 0 else -1.15
    st["cave"] *= math.exp(-db / 5)
    st["peak"] += (st["goal"] - st["peak"]) * (1 - math.exp(-db / 0.7))
    grown = 1.0 if storm else min(0.85, -0.9 + 0.045 * s.opened) if not s.drops else 0.45 + 0.3 * s.drive
    grown -= 1.5 * st["cave"]
    st["high"] += (grown - st["high"]) * (1 - math.exp(-db / (0.35 if grown > st["high"] and storm else 1.5)))
    peak, high = st["peak"], st["high"] + 0.10 * st["kick"] * busy

    # --- the heap, stone by stone, so its outline is rough
    slope = 0.62
    top = high - slope * np.abs(st["sx"] - peak) - 0.22 * (1.15 - st["sz"]) + 0.25 * (st["luck"] - 0.5)
    heap = st["sy"] < top
    flame = -1.35 + 2.9 * st["burn"] * (0.42 + 0.58 * st["kick"])
    heat = np.clip((flame - y) / 1.1 + 0.25, 0, 1) * st["burn"]
    wide = 0.07 + 0.20 * heat + 0.05 * st["kick"] * busy
    seam = np.clip(1.5 - 1.5 * st["seam"] / wide, 0, 1)
    if scene == 3:  # white-hot stones, black cracks
        seam = np.clip(st["seam"] / 0.07 - 0.5, 0, 1) * (st["luck"] < 0.30 + 0.45 * st["kick"])
    glow = seam * heap * depth * alive * (0.30 + 0.70 * heat)
    mix = np.clip(heat * 1.25 - 0.15, 0, 1)[:, None]
    rgb += glow[:, None] * ((1 - mix) * c["ember"] + mix * c["fire"]) * (1.0 if s.drops else 0.7)
    add(rgb, glow * np.clip(heat - 0.9, 0, 1) * 1.5, c["hot"])
    # Coals: some stones glow through with the bass, others take over at each snare
    coal = heap & (np.abs((st["luck"] + 0.31 * (st["tick"] // 2)) % 1.0 - 0.5) < 0.25)
    add(rgb, coal * (1 - seam) * depth * alive * busy * (0.24 + 0.5 * float(ear.rumble)), c["ember"])
    # The top layer of slag catches a cold light, so the heap has an edge
    crust = heap & (st["sy"] > top - 0.42)
    add(rgb, crust * (1 - seam) * depth * alive * (0.38 + 0.5 * st["crack"]), c["slag"])

    # --- lumps tumble down on the snare, both front posts at once in the storm
    if ear.snap and len(st["falls"]) < 5:
        st["side"] = -st["side"]
        for side in ((-1, 1) if storm else (st["side"],)):
            st["falls"].append([0.0, side, 0.3 + (st["tick"] % 5) * 0.6])
    for lump in list(st["falls"]):
        lump[0] += db / (1.6 if busy > 0.5 else 2.6)
        age, side, spin = lump
        if age >= 1:
            st["falls"].remove(lump)
            continue
        at = (side * 1.15, 1.35 - 2.6 * age * age, 1.15)
        near = front & (np.abs(y - at[1]) < 0.5) & (x * side > 0.6)
        idx = np.flatnonzero(near)
        d = box(turned(st["p"][idx], roll=spin + 4 * age * side, at=at), 0.27, 0.20, 0.3)
        body = np.clip(0.5 - d / 0.03, 0, 1)
        rim = body * np.clip(1.6 + d / 0.05, 0, 1)
        rgb[idx] *= (1 - 0.95 * body)[:, None]
        rgb[idx] += (alive * (0.25 * body + 0.75 * rim))[:, None] * (0.55 * c["slag"] + 0.45 * c["hot"])
    rgb *= float(s.light)

    # --- the king
    shown = alive * float(s.hero_light)
    ledge = 0.95 if abs(peak) < 0.95 else float(np.clip(high - 0.05, -1.2, 0.95))
    base = ledge + 0.10 * st["hop"] * (ledge < 0.9)
    half, tall = (0.46, 0.38) if ledge > 0.9 else (0.36, 0.52)
    middle = peak if ledge > 0.9 else (1.15 if peak > 0 else -1.15)
    u = (x - middle) / half
    teeth = np.abs((u * 1.5 + 0.5) % 1.0 - 0.5) * 2  # three points
    crown = front & (np.abs(u) < 1) & (y > base) & (y < base + tall * (0.42 + 0.58 * (1 - teeth)))
    halo = front & (np.hypot(x - middle, y - base - 0.2) < 0.72)
    rgb[halo] *= 1 - 0.92 * s.hero_light
    add(rgb, crown * (0.62 + 0.38 * st["hop"]) * shown, c["gold"])
    add(rgb, crown * (0.25 + 0.6 * st["hop"]) * shown, c["hot"])
    if h.note:
        st["sparks"] = st["sparks"][-3:] + [[0.0, middle, base + 0.2]]
    for spark in list(st["sparks"]):  # gold runs out along the frame both ways from the crown
        spark[0] += db
        if spark[0] > 1.5:
            st["sparks"].remove(spark)
            continue
        off = np.abs(np.abs(x - spark[1]) + np.abs(y - spark[2]) - 0.6 - 1.5 * spark[0])
        run = front & (off < 0.09) & (y > min(0.9, spark[2] - 0.5))
        add(rgb, run * (1 - spark[0] / 1.5) * shown, c["gold"])
    out[st["use"]] = np.clip(rgb, 0, 1)
