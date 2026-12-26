"""A blood pressure cuff on the cube. Every kick is a crimson block of blood that leaves the middle of the
front top edge, splits, runs down both front posts and round the floor, with the back following. A slate-blue
cuff sits on the posts and puffs tighter on each snare, so less and less blood gets past, until nothing does.
Then it lets go. The drop is the gush: the cuff springs off both ways and the blocked beats pour through in fat
thumps. Later scenes fill the front posts like a mercury gauge, send the blood back up to the heart, and run
arteries against veins. The voice is the pale needle that ticks along the gauge on the front top edge."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feel Your Pulse - Mind Vortex Remix", "artist": "Camo & Krooked/Mind Vortex", "bpm": 175, "seconds": 252}
SWATCHES = {"blood": "#ff0a24", "dark": "#8c0018", "vein": "#c01068", "cuff": "#4a7dc8", "hiss": "#dcecff"}

END = 7.8       # metres of vessel from the heart to the far side of the floor
CUFF = 0.15     # how high up the posts the cuff sits


def vessels(cube):
    """Metres of vessel from the middle of the front top edge to each light."""
    x, y, z = cube.xyz.T
    pts = cube.corner_xyz * 0.89
    best, kind = np.full(cube.n, 9.0), np.zeros(cube.n, int)
    for a in range(8):
        for bit, axis in ((4, 0), (2, 1), (1, 2)):
            if a & bit:
                continue
            p, way = pts[a], pts[a | bit] - pts[a]
            t = np.clip((cube.xyz - p) @ way / (way @ way), 0, 1)
            gap = np.linalg.norm(cube.xyz - p - t[:, None] * way, axis=1)
            here = gap < best
            best[here], kind[here] = gap[here], axis
    side, down, back = 1.3 - np.abs(x), 1.3 - y, 1.3 - z
    far, low = back > 1.3, down > 1.3
    s = np.where(kind == 1, np.where(far, 3.9, 1.3) + down,
                 np.where(kind == 2, np.where(low, 3.9, 1.3) + back,
                          np.where(far, np.where(low, 6.5, 3.9) + side, np.where(low, 3.9 + side, np.abs(x)))))
    return np.clip(s, 0, END).astype(np.float32), kind


def setup(cube):
    s, kind = vessels(cube)
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    front = z > 1.0
    return {"hero": Hero("voice", 300, 950), "score": Score(), "at": Place(cube), "s": s,
            "x": x, "y": y, "post": kind == 1, "front": front, "below": y < CUFF,
            "gauge": front & (kind == 0) & (y > 0), "sill": front & (kind == 0) & (y < 0),
            "column": front & (kind == 1), "flow": [], "rings": [], "puff": 0.0, "tight": 0.0,
            "needle": 0.0, "count": 0, "gush": 0.0, "open": 0.0, "fill": 0.0}


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        v["flow"].clear(), v["rings"].clear()
        v.update(puff=0.0, tight=0.0, count=0, gush=0.0, open=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, busy = s.storm, max(s.drive, s.storm)
    loose = storm > 0.6
    scene = (s.scene + 2 * (s.drops > 2)) % 4 if loose else 0

    # --- what the arm feels ---------------------------------------------------
    near = float(np.clip((16 - s.togo) / 13, 0, 1)) if s.since > 4 else 0.0
    turn = v["count"] % 16 / 16  # the cuff is pumped up over four bars, then let out
    goal = max(0.0 if loose else 0.15 + 0.7 * turn, near)
    v["tight"] += (goal - v["tight"]) * (1 - np.exp(-beats / (0.15 if goal < v["tight"] else 0.5)))
    tight = v["tight"]
    v["open"] += ((1.0 if loose and near < 0.1 else 0.0) - v["open"]) * (1 - np.exp(-beats / 0.4))
    v["puff"] *= np.exp(-beats / 0.45)
    v["gush"] *= np.exp(-beats / 2.5)
    if s.drop:
        v["gush"] = 1.0
        v["flow"] = [[0.0, 2.6, 1.0, 0]]
        v["rings"] = [0.0]
    elif ear.beat:
        v["count"] += 1
        if busy > 0.45 or v["count"] % 2 == 0:
            size = 0.50 + 0.22 * storm
            if scene == 3:
                size = 0.42
                v["flow"].append([0.0, size, 0.9, 1])
            v["flow"].append([0.0, size, 1.0, int(scene == 2)])
    if ear.snap:
        v["puff"] = 1.0
        if busy > 0.45 and (not v["rings"] or v["rings"][-1] > 0.6):
            v["rings"].append(0.0)

    # --- the blood --------------------------------------------------------------
    pace = 1.3 + 1.3 * busy + 0.8 * v["gush"]
    red = np.zeros(g.n, np.float32)
    blue = np.zeros(g.n, np.float32)
    past = np.where(v["below"], 1 - tight, 1.0).astype(np.float32)  # what gets under the cuff
    for one in v["flow"]:
        one[0] += beats * pace
        behind = one[0] - (END - v["s"] if one[3] else v["s"])
        size = one[1] * (0.25 + 0.75 * past)
        block = np.clip(behind * 25, 0, 1) * np.clip((size - behind) * 9, 0, 1)
        if not loose:  # lub, and a shorter dub after it
            late = behind - 0.95
            block = np.maximum(block, 0.6 * np.clip(late * 25, 0, 1) * np.clip((0.35 * size - late) * 9, 0, 1))
        np.maximum(blue if one[3] else red, block * one[2], out=blue if one[3] else red)
    v["flow"] = [one for one in v["flow"] if one[0] < END + 2.6][-9:]
    gate = np.clip(past * 1.6, 0, 1)
    rgb += c["blood"] * (red * gate * (0.75 + 0.35 * ear.thump))[:, None]
    rgb += c["vein"] * (blue * gate * 0.85)[:, None]

    # The bass swells the floor, or drives the two front gauges in the mercury scene
    v["fill"] += (ear.rumble - v["fill"]) * (1 - np.exp(-beats / 0.12))
    fill = v["fill"] * busy * (1 - 0.8 * tight)
    rgb += c["dark"] * (v["sill"] * np.clip((1.15 * fill - np.abs(v["x"])) * 12, 0, 1) * 0.8)[:, None]
    if scene == 1:
        top = -1.35 + 2.75 * fill
        lit = v["post"] * np.clip((top - v["y"]) * 14, 0, 1) * np.where(v["front"], 1.0, 0.45)
        rgb += c["dark"] * (0.75 * lit)[:, None]
        rgb += c["hiss"] * (v["column"] * np.clip(1.5 - np.abs(v["y"] - top) / 0.06, 0, 1))[:, None]

    # --- the cuff -----------------------------------------------------------------
    shut = 1 - v["open"]
    if shut > 0.02:
        half = 0.24 + 0.16 * v["puff"] + 0.10 * tight
        away = np.abs(v["y"] - CUFF)
        band = v["post"] * np.clip((half - away) * 25, 0, 1)
        weave = np.where((away * 9 + 0.3 * v["puff"]) % 1.0 < 0.62, 1.0, 0.35)
        rgb *= (1 - 0.9 * band * shut)[:, None]
        rgb += c["cuff"] * (band * weave * shut * np.where(v["front"], 1.0, 0.5) * (0.55 + 0.45 * v["puff"]))[:, None]
        # a quiet stretch: air hissing out of it along the top edge
        leak = np.clip(1 - busy, 0, 1) * (0.3 + 0.7 * ear.air)
        fizz = np.square(np.sin(np.pi * (g.grain + f.t * (0.5 + g.grain)))) * (g.grain > 0.55)
        rgb += c["cuff"] * ((v["gauge"] | v["column"]) * fizz * leak * shut * 0.7)[:, None]
    for i, gone in enumerate(v["rings"]):  # each snare throws a ring of it up and down the posts
        v["rings"][i] = gone = gone + beats
        wide = 0.13 + 0.12 * v["gush"]
        ring = np.clip(1.5 - np.abs(np.abs(v["y"] - CUFF) - 1.25 * gone) / wide, 0, 1) * v["post"]
        rgb += c["cuff"] * (ring * np.clip(1.5 - gone, 0, 1) * (0.35 + 0.65 * storm) * 1.1)[:, None]
    v["rings"] = [r for r in v["rings"] if r < 1.4][-3:]

    # Hold the build down: the narrower the vessel, the less light
    rgb *= alive * s.light * (1 - 0.6 * near)

    # --- the needle ---------------------------------------------------------------
    v["needle"] += ((2 * h.pitch - 1) * 1.1 - v["needle"]) * (1 - np.exp(-beats / 0.12))
    show = h.shine * h.level * alive * s.hero_light * (1 - 0.5 * near)
    if show > 0.02:
        off = np.abs(v["x"] - v["needle"])
        tick = np.clip((0.17 + 0.1 * np.exp(-h.since / 0.12) - off) * 25, 0, 1)
        where = v["gauge"] * tick
        rgb *= (1 - 0.8 * show * v["gauge"] * np.clip((0.45 - off) * 8, 0, 1))[:, None]
        rgb += c["hiss"] * (where * show * 1.2)[:, None]
