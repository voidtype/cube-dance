"""A sea monster worked by hand from under a stage. Cut-out waves in bottle green saw left and right along the
bottom of the frame in three rows, under a thin pale lamp ring at the top. A thick ink-purple hump rises up one
post, arches over the top and dives down the next, a side further along each time. On the drop two huge arms
wind up opposite posts, feel along the top ring until they have it clamped, and drag its light down the posts
into the waves, which leap as it goes under. The growl of the bass swells the arms and burns in their suckers.
Later there are four arms, then a hunt round the frame with one yellow eye open in the corner above it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kraken", "artist": "Ganja White Night", "bpm": 194, "seconds": 211}
SWATCHES = {"bottle": "#00702c", "foam": "#7dffb0", "ink": "#5a0ac8", "sucker": "#ff9ad8", "lamp": "#ffe08a"}
RING = (5, 1, 0, 4)  # the feet of the four posts, going round
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    low = np.flatnonzero(g.up < 0.5)
    row = np.where(g.z[low] > 0.7, 0, np.where(g.z[low] < -0.7, 2, 1))
    posts, tops, gaps, wind = [], [], [], []
    signs = [np.sign(cube.corner_xyz[k]) for k in RING]
    for px, _, pz in signs:
        idx = np.flatnonzero((g.x * px > 0.70) & (g.z * pz > 0.70))
        posts.append(idx)
        wind.append(np.arctan2(cube.xyz[idx, 2] - 1.15 * pz, cube.xyz[idx, 0] - 1.15 * px).astype(np.float32))
    ring = np.flatnonzero(cube.xyz[:, 1] > 0.96)
    for px, _, pz in signs:
        gaps.append(((np.abs(g.x[ring] - px) + np.abs(g.z[ring] - pz)) / 2).astype(np.float32))  # edges from that post
    humps = []  # up a post, over the top, down the next
    for i, foot in enumerate(RING):
        nxt = RING[(i + 1) % 4]
        legs = [cube.route(foot, foot + 2), cube.route(foot + 2, nxt + 2), cube.route(nxt + 2, nxt)]
        idx = np.concatenate([np.asarray(a) for a, _ in legs])
        along = np.concatenate([b + j for j, (_, b) in enumerate(legs)])
        keep = np.unique(idx, return_index=True)[1]
        humps.append((idx[keep], along[keep].astype(np.float32)))
    return {"hero": Hero("bass"), "score": Score(), "at": g, "low": low, "row": row,
            "s": np.where(row == 1, g.z[low], g.x[low]).astype(np.float32), "posts": posts, "wind": wind, "ring": ring,
            "gaps": gaps,
            "skin": (cube.xyz[ring, 1] > 1.25) | (np.abs(cube.xyz[ring][:, [0, 2]]).max(axis=1) > 1.31), "humps": humps, "saw": 0.0, "rise": 9.0, "side": 0, "tick": 0.0, "surge": 0.0, "coil": 0.0,
            "lunge": 0.0}


def waves(s, f, rgb, high, bright):
    """Three rows of painted waves: a sloping back, a sheer front and a thin foam edge."""
    g, c, idx = s["at"], f.colour, s["low"]
    row = s["row"]
    slide = 0.42 * np.sin(s["saw"] + np.array([0.0, 2.1, 4.2]))[row]  # sawing to and fro, each row in its own time
    w = (s["s"] * np.array([1.25, 1.0, 1.25])[row] + slide) % 1.0
    top = high * (0.25 + 0.75 * w)
    depth = top - g.up[idx]
    cut = w > np.array([0.44, 0.56, 0.62])[row]  # black gaps between them, wider further back
    body, foam = (depth > 0.03) & cut, np.abs(depth - 0.012) < 0.022
    lamp = np.array([1.0, 0.7, 0.5])[row] * bright
    rgb[idx] += c["bottle"] * (body * (0.45 + 0.55 * w) * lamp)[:, None] + c["foam"] * (foam * cut * lamp * 0.8)[:, None]


def flesh(s, f, rgb, idx, on, along, bright, growl):
    """Ink-purple skin with a row of suckers that glow with the bass."""
    c = f.colour
    spot = (along * 8.5) % 1.0 < 0.30
    rgb[idx] = np.where(on[:, None], 0.0, rgb[idx])  # it's in front of everything
    rgb[idx] += c["ink"] * (on * ~spot * bright)[:, None] + c["sucker"] * (on * spot * (0.12 + 1.1 * growl) * bright)[:, None]


def arm(s, f, rgb, i, reach, grip, bright, growl):
    """Winds up post i to ``reach``, thinner to the tip, then along the ring by ``grip`` edges both ways."""
    g, idx = s["at"], s["posts"][i]
    y = g.up[idx]
    thick = 0.65 + 0.75 * np.clip((reach - y) / 0.8, 0, 1) + 0.5 * growl
    round_ = np.abs((s["wind"][i] - 5.0 * y - s["coil"] * (1 if i % 2 else -1) + np.pi) % TAU - np.pi)
    flesh(s, f, rgb, idx, (y < reach) & (round_ < thick), y, bright, growl)
    if grip > 0.01:
        d = s["gaps"][i]
        flesh(s, f, rgb, s["ring"], (d < grip) & s["skin"], d, bright, growl)


def hump(s, f, rgb, i, head, length, bright, growl):
    idx, along = s["humps"][i % 4]
    flesh(s, f, rgb, idx, (along < head) & (along > head - length), along - head, bright, growl)


def render(f, rgb):
    s, c = f.state, f.colour
    h, g = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    alive = min(1.0, 3 * f.energy)
    s["tick"] = 1.0 if ear.beat else s["tick"] * np.exp(-beats / 0.6)
    s["saw"] += beats * TAU / 16
    s["coil"] += beats * 0.35
    s["rise"] += beats
    s["surge"] *= np.exp(-beats / 2.5)
    if h.note:
        s["lunge"] = 1.0
    s["lunge"] *= np.exp(-beats / 0.8)
    growl = h.level**1.3 * h.shine
    wild = sc.storm > 0.45 and sc.since < 900
    if sc.drop:
        s["side"], s["surge"] = 0, 1.0

    if not wild:
        # The lamps over the little stage, and the waves. Now and then something goes by
        lit = alive * sc.light
        build = max(0.0, 1 - sc.togo / 16)
        ring = s["ring"]
        lamp = (g.up[ring] > 0.985) & ((g.around[ring] * 32) % 1.0 < 0.36)
        rgb[ring] += c["lamp"] * (lamp * (0.45 + 0.5 * build) * alive * sc.hero_light)[:, None]
        waves(s, f, rgb, 0.17 + 0.05 * s["tick"] * sc.drive + 0.12 * build, 0.9 * lit)
        if s["rise"] > 16 and sc.togo > 9 and (ear.beat or s["rise"] > 20):
            s["rise"], s["side"] = 0.0, s["side"] + 1
        head = s["rise"] * 0.42
        if head < 5:
            hump(s, f, rgb, s["side"] - 1, head, 1.3, (0.85 + 0.35 * s["tick"]) * lit, growl)
        return

    beat = sc.since
    act = (sc.scene + sc.drops - 1) % 3
    lit = alive * max(sc.light, 0.15)
    lap, p = int(beat // 16), beat % 16
    sunk = 0.0
    ring = s["ring"]
    if act in (0, 1):
        # Up in two beats, two more to close its grip, hold, then everything it holds comes down
        reach = 0.30 + 0.82 * np.clip(p / 1.6, 0, 1)
        grip = 0.50 * np.clip((p - 1.8) / 2.0, 0, 1)
        down = np.clip((p - 8) / 5, 0, 1) ** 1.6
        if p > 8:
            reach, grip = 1.12 - 1.05 * down, grip * (1 - min(1.0, 6 * down))
        reach = reach + 0.06 * s["lunge"] * (p > 13)
        pairs = (0, 2) if (lap + sc.drops) % 2 else (1, 3)
        # The lamp ring is whole until it's taken, and then its light slides down the posts with them
        whole = ((g.up[ring] > 0.985) & ((g.around[ring] * 32) % 1.0 < 0.66)) if p < 8 else np.zeros(len(ring), bool)
        rgb[ring] += c["lamp"] * (whole * (0.9 + 0.2 * s["tick"]) * lit)[:, None]
        if 8 <= p < 13.2:
            level = 1 - down
            for idx in s["posts"]:
                pull = np.abs(g.up[idx] - level) < 0.06
                rgb[idx] += c["lamp"] * (pull * 1.2 * lit)[:, None]
            rgb[ring] += c["lamp"] * ((np.abs(g.up[ring] - level) < 0.05) * lit)[:, None]
            sunk = max(0.0, down - 0.8) * 5
        if sunk > 0.9:
            s["surge"] = 1.0
        waves(s, f, rgb, 0.18 + 0.05 * s["tick"] + 0.20 * s["surge"], (1.0 + 0.4 * s["surge"]) * lit)
        for i in pairs:
            arm(s, f, rgb, i, reach, grip, 1.25 * lit, growl)
        if act == 1:  # the other two come up as well, and thrash with the growl
            for i in (0, 1, 2, 3):
                if i not in pairs:
                    arm(s, f, rgb, i, 0.16 + 0.55 * h.level * (0.5 + 0.5 * s["lunge"]), 0.0, 1.1 * lit, growl)
    else:  # the hunt: it goes round and round, fast, under one eye
        waves(s, f, rgb, 0.17 + 0.10 * s["tick"], lit)
        q = beat % 8
        for k in (0, 2):
            hump(s, f, rgb, int(beat // 8) + k, q * 0.60, 1.0 + 0.4 * growl, 1.25 * lit, growl)
        corner = f.cube.corner[RING[0] + 2]
        blink = 1.0 if beat % 16 < 14.5 else 0.0
        rgb[corner] = c["lamp"] * (1.1 * blink * lit)
