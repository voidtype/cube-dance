"""Two star clusters on a collision course, after the Bullet Cluster: the stars sail straight
through each other, the gas can't and is torn out behind them as long pink tails.

The intro is one clump of a few stars, gathering more with every kick, until a second one shows up
on another orbit. The orbits cross in the middle of two opposite edges. Each time the clumps meet
there, the overlap burns solid white and a thin shock ring leaves that edge and crosses the cube.
The hero is the growling bass: it stretches the tails, and each note flings a shard of stars out
of a clump on a path of its own. A breakdown shatters both into crumbs on a slow, thin thread of
gas. The first drop is the head-on hit in the dark. Later on a third, violet cluster cuts
in, and every other scene the pair lock into a tight binary, spinning round each other as they go.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cluster", "artist": "Tantrum Desire", "bpm": 174, "seconds": 249}
SWATCHES = {"blue": "#1457ff", "amber": "#ffa21a", "violet": "#8a1cff", "gas": "#ff1a62", "hot": "#fff2e0"}
KNOBS = {"tails": Knob(1.0, 0.2, 1.8), "size": Knob(1.0, 0.6, 1.5)}
PADS = {"collide": Pad("fire", "gas"), "shard": Pad("fire", "hot")}

LAGS = 16
# Orbits run between the middles of edges, never over an empty face. Each pair of them
# crosses in the middle of an edge.
PLANES = np.array([(1, 1, 1), (-1, 1, 1), (1, 1, -1), (1, -1, 1)], float) / np.sqrt(3)
PAIRS = ((0, 1, 2), (2, 0, 3), (1, 3, 0), (3, 2, 1))


def setup(cube):
    way = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    star = np.zeros(cube.n, np.float32)  # four lights together make one star
    for run in cube.runs:
        n = run.stop - run.start
        star[run] = np.repeat(cube.rng.random(n // 4 + 1), 4)[:n]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "way": way.astype(np.float32),
            "sky": np.ascontiguousarray(way.T, np.float32), "far": np.flatnonzero(star > 0.975),
            "star": star, "rng": cube.rng, "phase": 1.0, "shards": [], "pull": 0.0, "kick": 0.0, "blast": 99.0,
            "node": np.array([0.0, 1, 1]) / np.sqrt(2), "side": 0}


def orbit(phase, scene, drops, late):
    """Unit directions of the three clumps at each phase (beats), and where the first two meet."""
    a, b, c = PLANES[list(PAIRS[(scene + drops) % 4])]
    u = np.cross(a, b)
    u /= np.linalg.norm(u)
    p = np.asarray(phase)[:, None] * np.pi / 4
    one = np.cos(p) * u + np.sin(p) * np.cross(a, u)
    if late and scene % 2:  # a tight binary: both wind round one path
        side, q = np.cross(a, u), p * 4
        out = np.cos(q) * a + np.sin(q) * (np.cos(p) * side - np.sin(p) * u)
        one, two = one + 0.42 * out, one - 0.42 * out
    else:
        two = np.cos(p) * u - np.sin(p) * np.cross(b, u)
    v = np.cross(c, u)
    v /= np.linalg.norm(v)
    three = np.cos(p * 0.5 + 2) * v - np.sin(p * 0.5 + 2) * np.cross(c, v)
    return [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (one, two, three)], u


def render(f, rgb):
    st, c = f.state, f.colour
    h, way, star = st["hero"], st["way"], st["star"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shards"].clear()
        st["blast"] = 99.0
    drive, storm = s.drive, s.storm
    broken = float(np.clip((0.55 - drive) * 3, 0, 1)) if s.opened >= 8 else 0.0
    # Time on the orbit: slow when shattered, locked to the beat when there is one
    go = 0.0 if f.freeze else 1 - 0.75 * broken
    before = st["phase"]
    st["phase"] += beats * go
    if s.drop:
        st["phase"], before = 0.0, -0.01
    elif drive > 0.5 and f.audio.bpm:
        off = (f.audio.beat - st["phase"] + 0.5) % 1 - 0.5
        st["phase"] += off * (1 - np.exp(-beats / 2))
    phase = st["phase"]
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["pull"] += (h.level - st["pull"]) * (1 - np.exp(-beats / (0.12 if h.level > st["pull"] else 0.7)))
    pull, alive = st["pull"], min(1.0, 0.35 + 4 * f.energy)

    late = s.drops >= 2 or s.drops and s.scene >= 4
    grown = min(1.0, s.opened / 40) if not s.drops else 1.0
    count = 1 if s.opened < 32 and not s.drops else 3 if late and storm > 0.5 else 2
    reach = (1.0 + 2.2 * pull * (0.4 + 0.6 * storm) + 3.0 * broken) * f.knob["tails"] * (0.25 + 0.75 * grown)
    turn = -1 if f.reverse else 1
    lag = np.linspace(0, 1, LAGS)
    paths, node = orbit(turn * phase - turn * lag * reach, s.scene if s.drops else s.opened // 32, s.drops, late)
    # They meet every four beats
    tight = late and s.scene % 2 and not s.drop
    met = np.floor(phase / 4) > np.floor(before / 4)
    if (met and count > 1 and broken < 0.5 and not tight and s.opened > 32) or s.drop or f.pad["collide"].pressed:
        st["blast"], st["node"] = 0.0, node * (1 if round(phase / 4) % 2 == 0 else -1)
    st["blast"] += beats

    # --- a few far stars, glinting with the hats ---
    far = st["far"]
    rgb[far] += c["blue"] * (0.10 + 0.35 * ear.air) * alive

    # --- gas and stars ---
    size = f.knob["size"] * f.size * (0.34 + 0.14 * grown + 0.10 * storm) * (1 + 0.16 * st["kick"] * drive)
    thin = np.cos((0.26 + 0.12 * storm) * (1 - 0.7 * lag) * (1 - 0.35 * broken)).astype(np.float32)
    fade = ((1 - lag) ** 0.8).astype(np.float32)
    tints = (c["blue"], c["amber"], c["violet"])
    solid = []
    for i in range(count):
        near = paths[i].astype(np.float32) @ st["sky"]  # a row for each lag
        gas = np.where(near > thin[:, None], fade[:, None], np.float32(0)).max(axis=0)
        rgb += (gas * (0.35 + 0.65 * pull) * alive * (0.75 if i < 2 else 0.4))[:, None] * c["gas"]
        gap = np.arccos(np.clip(near[0], -1, 1)) / size  # 0 in the middle, 1 at the rim
        crowd = np.clip(1.25 - gap, 0, 1) * (0.35 + 0.65 * grown) * (1 - 0.4 * broken)
        lit = (star < crowd) & (gap < 1.2)
        rgb[lit] *= 0.15
        rgb[lit] += tints[i] * alive * (0.7 + 0.3 * max(st["kick"] * drive, 0.5 * broken))
        core = gap < 0.28
        rgb[core] += c["hot"] * alive * 0.55 * (0.4 + 0.6 * st["kick"])
        solid.append(gap < 1.05)
    if count > 1:  # only where one passes through the other
        both = solid[0] & solid[1]
        rgb[both] = c["hot"] * alive

    # --- the shock leaving the edge where they hit ---
    b = st["blast"]
    big = s.since < 8 and s.drops > 0
    if b < (4.2 if big else 2.4):
        ang = np.arccos(np.clip(way @ st["node"].astype(np.float32), -1, 1))
        front, wide = (0.15 + 0.78 * b, 0.17) if big else (0.2 + 0.62 * b, 0.07)
        ring = np.abs(ang - front) < wide
        power = (1.0 if big else 0.35 + 0.5 * storm) * (1 - b / (5.5 if big else 2.4))
        rgb[ring] = c["gas"] * power
        rim = np.abs(ang - front - wide) < 0.035
        rgb[rim] = c["hot"] * power
    rgb *= s.light

    # --- the hero: shards torn off by each bass note ---
    many = 7 if s.drop else 1 if h.note or f.pad["shard"].pressed else 0
    for _ in range(many):
        st["side"] = (st["side"] + 1) % count
        src = paths[st["side"]][0]
        axis = np.cross(src, st["rng"].standard_normal(3))
        axis /= np.linalg.norm(axis) + 1e-6
        st["shards"].append([src, np.cross(axis, src), 0.0, st["side"], 0.45 + 0.35 * h.pitch])
    st["shards"] = [q for q in st["shards"][-10:] if q[2] < 2.5]
    for q in st["shards"]:
        q[2] += beats
        age, trail = q[2], np.array([0, 0.12, 0.24, 0.36])
        turnby = q[4] * 1.6 * (1 - np.exp(-np.maximum(age - trail, 0) * 1.1)) / 0.9 + 0.2
        spot = np.cos(turnby)[:, None] * q[0] + np.sin(turnby)[:, None] * q[1]
        close = spot.astype(np.float32) @ st["sky"]
        left = (1 - age / 2.5) * s.hero_light * alive
        for j in (3, 2, 1):
            tail = close[j] > np.cos(0.13 - 0.015 * j)
            rgb[tail] = np.maximum(rgb[tail], tints[q[3]] * left * (1 - 0.2 * j))
        rgb[close[0] > np.cos(0.16)] = c["hot"] * left
