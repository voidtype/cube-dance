"""A saxophone under a hammer. A bent brass tube runs along three edges, thin at the mouthpiece and wide at the bell, and
the sax is breath: every note is a pale gold bulge that shoots down the tube and bursts out of the bell.
Each snare is the hammer. The tube is squashed flat and white, turquoise keys squirt out of its joints along the empty
edges, and it springs back lumpier than before. Every fourth blow leaves it bent into a sillier shape.
The intro draws the tube one beat at a time. In a breakdown it lies limp with only the breath moving. The drop blows it up
round and fat like a balloon, its skin sliding out over the neighbouring edges, then twists it into sausages.
Every second drop swaps the metals: a turquoise horn that spits brass.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Smash the Funk", "artist": "GRiZ", "bpm": 103, "seconds": 410}
SWATCHES = {"brass": "#ff7a00", "keys": "#00e5c0", "breath": "#ffcf5a", "steel": "#e8f4ff", "rust": "#a01c00"}
KNOBS = {"breath": Knob(1.0, 0, 1.4), "fat": Knob(1.0, 0.4, 1.5)}
PADS = {"hammer": Pad("fire", "steel")}
# Corners the tube runs through, mouthpiece first and bell last
BENDS = ((7, 5, 1, 3), (3, 7, 5, 4), (6, 7, 5, 1), (1, 3, 7, 6), (4, 5, 7, 3), (0, 1, 5, 7), (5, 7, 6, 4), (6, 4, 5, 1))


def setup(cube):
    at = np.asarray(cube.corner_xyz, np.float32) * 0.93
    return {"hero": Hero("voice", 330, 1500), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "bend": 0, "tube": at[list(BENDS[0])].copy(), "drawn": 0.12, "flat": 0.0, "blows": 0, "since": 9.0,
            "lump": 0.0, "air": 0.0, "fat": 0.0, "puffs": [], "keys": [], "roll": 0.0, "burst": 0.0}


def squirt(st, cube, bend, many):
    """Keys fly from the tube's joints, along edges the tube isn't using."""
    used = {frozenset(p) for p in zip(bend, bend[1:])}
    ways = [(a, a ^ d) for a in bend for d in (4, 2, 1) if frozenset((a, a ^ d)) not in used]
    for i in cube.rng.permutation(len(ways))[:many]:
        st["keys"].append([0.0, ways[i], float(cube.rng.uniform(0.55, 1.0))])
    st["keys"] = st["keys"][-10:]


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, xyz = s.ear, st["xyz"]
    alive, tick = min(1.0, 3 * f.energy), 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["puffs"].clear(), st["keys"].clear()
        st.update(flat=0.0, since=9.0, fat=0.0, drawn=0.12, lump=0.0)
    storm = s.storm * (s.drops > 0)
    swap = s.drops > 0 and s.drops % 2 == 0
    metal, spit = (c["keys"], c["brass"]) if swap else (c["brass"], c["keys"])
    scene = int(s.scene) % 4 if storm > 0.4 else -1

    # --- the hammer -------------------------------------------------------------------------
    st["since"] += tick
    blow = f.pad["hammer"].pressed or ear.snap and st["since"] > 0.9 and s.drive > 0.3
    if s.drop:
        st.update(fat=1.6, burst=1.0, lump=0.0, drawn=1.0, blows=0, bend=(st["bend"] + 1) % len(BENDS))
        squirt(st, f.cube, BENDS[st["bend"]], 5)
    elif blow:
        st["since"], st["flat"] = 0.0, 1.0
        st["blows"] += 1
        st["lump"] = min(1.0, st["lump"] + 0.16)
        if st["blows"] % 4 == 0:
            st["bend"] = (st["bend"] + 1) % len(BENDS)
        squirt(st, f.cube, BENDS[st["bend"]], 3 if storm < 0.4 else 4)
    st["flat"] *= np.exp(-tick / 0.42)
    st["burst"] *= np.exp(-tick / 0.8)
    if ear.beat:
        st["drawn"] = min(1.0, st["drawn"] + 0.04)
    limp = float(np.clip(s.calm / 6, 0, 1)) * (1 - storm)
    goal = (1.0 if scene in (0, 2) else 0.72) * storm + 0.25 * (1 - limp) * (1 - storm)
    st["fat"] += (goal - st["fat"]) * (1 - np.exp(-tick / 0.7))
    st["roll"] += tick * (0.25 + 0.5 * storm)
    st["air"] += (h.level - st["air"]) * (1 - np.exp(-tick / 0.15))

    # --- the shape of the tube ---------------------------------------------------------------
    st["tube"] += (st["at"][list(BENDS[st["bend"]])] - st["tube"]) * (1 - np.exp(-tick / 0.12))
    p = st["tube"].astype(np.float32)
    best, along = np.full(len(xyz), 99.0, np.float32), np.zeros(len(xyz), np.float32)
    for i in range(3):
        way = p[i + 1] - p[i]
        off = xyz - p[i]
        q = np.clip(off @ way / max(float(way @ way), 1e-3), 0, 1)
        gap = np.einsum("ij,ij->i", off, off) - q * (2 * (off @ way) - q * float(way @ way))
        nearer = gap < best
        best = np.where(nearer, gap, best)
        along = np.where(nearer, (q + i) / 3, along)
    best = np.sqrt(np.maximum(best, 0))
    bell = 0.10 + 0.20 * along + 0.30 * np.clip((along - 0.80) / 0.20, 0, 1) ** 2
    lumps = 1 + st["lump"] * 0.55 * np.sin(23 * along + 1.7 * st["blows"])
    round_ = (0.22 + bell * (0.5 + 1.6 * st["fat"] * k["fat"] * (1 + 0.16 * ear.thump))) * lumps
    # each breath swells the tube as it goes by
    puff = np.zeros(len(xyz), np.float32)
    if h.note:
        st["puffs"] = st["puffs"][-3:] + [[0.0, 0.6 + 0.4 * h.level]]
    for one in st["puffs"]:
        one[0] += tick / 1.1
        puff += one[1] * np.clip(1.6 - np.abs(along - one[0] * 1.08) / 0.055, 0, 1)
    st["puffs"] = [one for one in st["puffs"] if one[0] < 1.1]
    puff = np.minimum(puff, 1.0)
    radius = (round_ + 0.14 * puff) * (1 - 0.62 * st["flat"])
    gap = best - radius
    drawn = np.clip((st["drawn"] - along) / 0.01, 0, 1) if st["drawn"] < 1 else 1.0
    body = np.clip(0.5 - gap / 0.03, 0, 1) * drawn
    rim = np.clip(1.5 - 1.5 * np.abs(gap + 0.05) / 0.075, 0, 1) * drawn

    # --- light ----------------------------------------------------------------------------------
    flat, quiet = st["flat"], 1 - 0.35 * h.shine
    fill = 0.30 - 0.14 * limp + 0.10 * storm + 0.18 * ear.thump * s.drive
    if scene in (1, 3):  # twisted into sausages that roll along towards the bell
        links = (along * (5 if scene == 1 else 8) - st["roll"]) % 1.0
        body = body * np.clip((0.33 - np.abs(links - 0.5)) / 0.03, 0.04, 1)
        rim = rim * (links > 0.12) * (links < 0.88)
        fill += 0.2
    shade = np.clip(along * 1.1, 0.0, 1)[:, None]  # rusty at the mouthpiece, polished at the bell
    polish = metal if swap else c["rust"] + (metal - c["rust"]) * shade
    rgb += polish * (body * fill * quiet)[:, None]
    rgb += metal * (rim * (0.40 + 0.45 * storm) * (1 - 0.7 * limp) * quiet)[:, None]
    # squashed: white for an instant, then red-hot
    rgb += c["steel"] * (body * 0.70 * flat**2 * (0.6 + 0.4 * storm))[:, None]
    # the drop: the skin's own shock running ahead of the swelling balloon
    if st["burst"] > 0.03:
        front = best - (0.25 + 1.5 * (1 - st["burst"]))
        rgb += spit * (np.clip(1.4 - np.abs(front) / 0.06, 0, 1) * st["burst"] * 1.1)[:, None]
    # keys
    for key in st["keys"]:
        key[0] += tick
        idx, far = f.cube.route(*key[1])
        where = 0.12 + key[2] * 0.85 * (1 - np.exp(-key[0] / 0.55))
        glow = np.clip(2.2 - key[0] * 1.2, 0, 1)
        rgb[idx] += spit * (np.clip((0.045 - np.abs(far - where)) / 0.01, 0, 1) * glow * 1.2)[:, None]
    st["keys"] = [key for key in st["keys"] if key[0] < 1.8]
    rgb *= alive * s.light
    # the sax itself
    bright = body * puff
    rgb *= (1 - 0.8 * bright)[:, None]
    mouth = np.clip((along - 0.86) / 0.05, 0, 1) * np.clip(0.5 - (best - radius) / 0.03, 0, 1) * drawn
    rgb += c["breath"] * ((bright * 1.15 + mouth * st["air"] * h.shine * 0.8) * k["breath"] * alive * s.hero_light)[:, None]
    f.light("hammer", c["steel"], 0.2 + 0.8 * flat)
