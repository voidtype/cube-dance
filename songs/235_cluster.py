"""Two star clusters on a collision course, after the Bullet Cluster: the stars sail straight
through each other, the gas can't and is torn out behind them as long pink tails.

The intro is one clump of a few stars, gathering more with every kick, until a second one shows up
on another orbit. The orbits cross in the middle of two opposite edges. Each time the clumps meet
there, the overlap burns solid white and a thin shock ring leaves that edge and crosses the cube.
The hero is the growling bass: it stretches the tails, each note sends a bright pulse down them and
flings a shard of stars out of a clump on a path of its own. In a breakdown the stars are gone and
only the dark matter is left, two huge thin bubbles drifting through the frame, white where they
touch. Before a drop two lone dots race at each other in the dark. Every drop is a new crash: one
white crater, a head-on pair, three at once, two side by side burning where they overlap, and
last a belt round the middle that splits and closes on both ends. Later on a third, violet cluster
cuts in, every other scene the pair lock into a tight binary, and at the end a disc of wreckage
swings through it all, a step on every bar.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, slab, turned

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
CRASH = 5.0  # beats a drop's crash lasts


def setup(cube):
    way = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    star = np.zeros(cube.n, np.float32)  # four lights together make one star
    for run in cube.runs:
        n = run.stop - run.start
        star[run] = np.repeat(cube.rng.random(n // 4 + 1), 4)[:n]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "way": way.astype(np.float32),
            "sky": np.ascontiguousarray(way.T, np.float32), "far": np.flatnonzero(star > 0.975),
            "xyz": cube.xyz.astype(np.float32),
            "star": star, "rng": cube.rng, "phase": 1.0, "shards": [], "pull": 0.0, "kick": 0.0, "blast": 99.0, "hit": 99.0,
            "poles": [], "wide": 1.0, "heart": 0.7, "belt": False, "pulses": [], "disc": 0.0, "void": 0.0,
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


def crash(kind, u, side):
    """Where each drop breaks out: (direction, colour) for every crater, how wide they start and
    how much of that is white."""
    if kind == 0:
        return [(u, "gas")], 1.15, 0.74
    if kind == 1:
        return [(u, "blue"), (-u, "amber")], 0.80, 0.6
    if kind == 2:
        turns = [np.cos(q) * u + np.sin(q) * side for q in (0, 2.094, 4.189)]
        return list(zip(turns, ("violet", "amber", "blue"))), 0.62, 0.6
    if kind == 3:
        return [(np.cos(0.6) * u + np.sin(0.6) * side, "amber"), (np.cos(0.6) * u - np.sin(0.6) * side, "violet")], 0.88, 0.45
    return [(u, "gas")], 0.36, 0.74  # the belt


def render(f, rgb):
    st, c = f.state, f.colour
    h, way, star = st["hero"], st["way"], st["star"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shards"].clear()
        st["pulses"].clear()
        st["blast"] = st["hit"] = 99.0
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
    if (met and count > 1 and broken < 0.5 and not tight and s.opened > 32) or f.pad["collide"].pressed:
        st["blast"], st["node"] = 0.0, node * (1 if round(phase / 4) % 2 == 0 else -1)
    st["blast"] += beats
    st["hit"] += beats
    if s.drop:
        st["hit"], st["blast"] = 0.0, 99.0
        kind = (s.drops - 1) % 5
        st["poles"], st["wide"], st["heart"] = crash(kind, node, np.cross(PLANES[PAIRS[s.drops % 4][0]], node))
        st["belt"] = kind == 4
    hit = st["hit"]
    if h.note:
        st["pulses"].append(0.0)
    st["pulses"] = [q + beats / 1.5 for q in st["pulses"][-4:] if q + beats / 1.5 < 1]

    # --- a few far stars, glinting with the hats ---
    far = st["far"]
    rgb[far] += c["blue"] * (0.10 + 0.35 * ear.air) * alive

    # --- gas and stars ---
    size = f.knob["size"] * f.size * (0.34 + 0.14 * grown + 0.10 * storm) * (1 + 0.16 * st["kick"] * drive)
    thin = np.cos((0.26 + 0.12 * storm) * (1 - 0.7 * lag) * (1 - 0.35 * broken)).astype(np.float32)
    fade = ((1 - lag) ** 0.8).astype(np.float32)
    tints = (c["blue"], c["amber"], c["violet"])
    solid = []
    # A breakdown opens on the bubbles alone, then trades them for the crumbs every eight bars
    hollow = broken * float(np.clip((s.calm - 6) / 4, 0, 1)) * (int(s.calm) // 32 % 2 == 0)
    st["void"] += (hollow - st["void"]) * (1 - np.exp(-beats / 0.8))
    void = st["void"]
    stars = alive * (1 - void)
    for i in range(count):
        near = paths[i].astype(np.float32) @ st["sky"]  # a row for each lag
        gas = np.where(near > thin[:, None], fade[:, None], np.float32(0)).max(axis=0)
        rgb += (gas * (0.35 + 0.65 * pull) * stars * (0.75 if i < 2 else 0.4))[:, None] * c["gas"]
        for q in st["pulses"]:  # each bass note runs out along the tail
            rgb[near[int(q * LAGS)] > 0.978] = (0.35 * tints[i] + 0.65 * c["hot"]) * stars * (1 - 0.6 * q)
        gap = np.arccos(np.clip(near[0], -1, 1)) / size  # 0 in the middle, 1 at the rim
        crowd = np.clip(1.25 - gap, 0, 1) * (0.35 + 0.65 * grown) * (1 - 0.4 * broken - 0.5 * void)
        lit = (star < crowd) & (gap < 1.2)
        rgb[lit] *= 0.15
        rgb[lit] += tints[i] * alive * (0.7 + 0.3 * max(st["kick"] * drive, 0.5 * broken))
        core = gap < 0.28
        rgb[core] += c["hot"] * stars * 0.55 * (0.4 + 0.6 * st["kick"])
        solid.append(gap < 1.05)
    if count > 1:  # only where one passes through the other
        both = solid[0] & solid[1]
        rgb[both] = c["hot"] * stars

    # --- breakdown: two bubbles of dark matter, seen only where the frame cuts their skin ---
    if void > 0.02:
        drift, sheet = phase * 0.35, 0.05 + 0.09 * pull
        skins = []
        for k, tint in ((1, "violet"), (-1, "blue"))[0 if s.drops else 1:]:  # one until the first drop
            at = k * np.array([0.95 * np.cos(drift), 0.55 * np.sin(drift * 0.7 + k), 0.95 * np.sin(drift)])
            d = np.abs(ball(st["xyz"] - at.astype(np.float32), 1.45 + 0.25 * k * np.sin(drift * 0.5)))
            rgb[d < sheet] = c[tint] * void * alive
            skins.append(d < sheet + 0.12)
        if len(skins) == 2:
            rgb[skins[0] & skins[1]] = c["hot"] * void * alive

    # --- the last choruses: a disc of wreckage that swings a step on every bar ---
    if s.drops >= 4 and storm > 0.5 and broken < 0.5:
        goal = ear.beats // 4 * 0.7
        st["disc"] = goal if abs(goal - st["disc"]) > 3 else st["disc"] + (goal - st["disc"]) * (1 - np.exp(-beats / 0.25))
        cut = slab(turned(st["xyz"], st["disc"], 0.9, 0.35), 0.13) < 0
        rgb[cut] = c["violet"] * alive
        rgb[cut & (solid[0] | solid[1])] = c["hot"] * alive

    # --- the shock leaving the edge where they meet ---
    b = st["blast"]
    if b < 2.4 and hit > CRASH:
        ang = np.arccos(np.clip(way @ st["node"].astype(np.float32), -1, 1))
        front, power = 0.2 + 0.62 * b, (0.35 + 0.5 * storm) * (1 - b / 2.4)
        rgb[np.abs(ang - front) < 0.07] = c["gas"] * power
        rgb[np.abs(ang - front - 0.07) < 0.035] = c["hot"] * power
    rgb *= s.light

    # --- the last beats before a drop: only two dots, racing at each other in the dark ---
    near_drop = s.togo < 4 and s.since > 19
    if near_drop:
        if s.togo < 1.5:
            rgb[:] = 0
        ends, _ = orbit([-turn * s.togo], 0, s.drops + 1, False)
        for spot, tint in zip(ends[:2], ("blue", "amber")):
            close = spot[0].astype(np.float32) @ st["sky"]
            rgb[close > np.cos(0.21)] = c[tint] * alive
            rgb[close > np.cos(0.10)] = c["hot"] * alive

    # --- the drop: craters blown solid for one beat, then hollow, their walls flying round the cube ---
    if hit < CRASH:
        if hit < 1:
            rgb[:] = 0  # nothing else for that beat
        times = np.zeros(len(rgb), np.int8)
        for pole, tint in st["poles"]:
            ang = np.arccos(np.clip(way @ pole.astype(np.float32), -1, 1))
            if st["belt"]:
                ang = np.abs(ang - np.pi / 2)
            if hit < 1:
                out = st["wide"] + 0.25 * hit
                body, heart = ang < out, ang < out * st["heart"]
            else:
                out = st["wide"] + 0.25 + (0.32 if st["belt"] else 0.5) * (hit - 1)
                wall = 0.42 - 0.07 * (hit - 1)
                body, heart = (ang < out) & (ang > out - wall), (ang < out) & (ang > out - 0.09)
            power = 1.0 if hit < 3 else 1 - 0.8 * (hit - 3) / (CRASH - 3)
            rgb[body] = c[tint] * power
            rgb[heart] = c["hot"] * power
            times += body
        rgb[times > 1] = c["hot"] * min(1.0, CRASH - hit)

    # --- the hero: shards torn off by each bass note ---
    many = 7 if s.drop else 1 if (h.note and hit > 1 and s.togo > 1.5) or f.pad["shard"].pressed else 0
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
        left = (1 - age / 2.5) * s.hero_light * alive * (s.togo > 1.5)
        for j in (3, 2, 1):
            tail = close[j] > np.cos(0.13 - 0.015 * j)
            rgb[tail] = np.maximum(rgb[tail], tints[q[3]] * left * (1 - 0.2 * j))
        rgb[close[0] > np.cos(0.16)] = c["hot"] * left
