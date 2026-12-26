"""The bug zapper outside a kebab shop. Two upright ultraviolet tubes hum in a black wire cage, and small
brown specks can't stay away. On each snap one of them touches a tube: spit, crack, a white burst, and a few
orange sparks fall. The night gets busier as the song goes on.

The drop is something far too big landing on it: a huge moth, two amber sheets hinged like a V that beat with
the music, lit only where they cross the frame. Every bass note shorts the grid. A jagged blue-white arc jumps
from one tube to the other along the floor and the roof, and the tubes stutter in rage. Later the arcs climb the
bare posts like a Jacob's ladder, one tube dies and the moth circles the other, and then the whole swarm comes.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "07. Trampa - All Night (feat. Nolay)", "artist": "", "bpm": 124, "seconds": 271}
SWATCHES = {"uv": "#4a12ff", "violet": "#a04dff", "bug": "#a8560f", "wing": "#ff8a1c", "arc": "#d3ecff",
            "spark": "#ff5a08"}
CELLS = 28  # pieces of an arc from one tube to the other


def setup(cube):
    g = Place(cube)
    left = np.hypot(g.x + 1, g.z - 1).astype(np.float32)   # to one tube
    right = np.hypot(g.x - 1, g.z + 1).astype(np.float32)  # to the other, across the cube
    tube = np.where(g.post & (left < 0.5), 1, np.where(g.post & (right < 0.5), 2, 0))
    # How far along the way from one tube to the other each rail is, 0 to 1, both ways round
    front, east, back = g.z > 0.8, g.x > 0.8, g.z < -0.8
    way = np.where(front, (g.x + 1) / 4, np.where(east, 0.5 + (1 - g.z) / 4,
                   np.where(back, 0.5 + (g.x + 1) / 4, (1 - g.z) / 4)))
    rail = (np.abs(g.y) > 0.8) & (tube == 0)
    # Neighbouring strips take different sides of a zigzag
    flip = (g.run * 7 % 3).astype(int)
    return {"hero": Hero("bass"), "score": Score(), "at": g, "tube": tube,
            "way": np.clip(way, 0, 0.999).astype(np.float32), "rail": rail, "flip": flip,
            "bugs": Walkers(cube, 18), "strip": g.run % CELLS,
            "cell": np.clip(((g.y + 1) * 7).astype(int), 0, CELLS - 1), "core": (g.lane * 5).astype(int) % 2 == 0,
            "spill": np.where(tube == 0, np.clip(1 - np.minimum(left, right) / 0.75, 0, 1) ** 2, 0),
            "spot": (np.clip(way, 0, 0.999) * CELLS).astype(int), "pace": 0.6 + 0.8 * cube.rng.random(18), "rng": cube.rng,
            "noise": cube.rng.random((64, CELLS)).astype(np.float32),
            "jag": cube.rng.integers(0, 3, (64, CELLS)),
            "stutter": 0.0, "arcs": [], "zaps": [], "wait": 0.0, "arc_wait": 0.0, "tick": 0.0, "turn": 0,
            "flap": 0.0, "yaw": 0.0, "rage": False, "thin": 9.0}


def glow_on(rgb, colour, amount):
    """Add light only where there is some."""
    lit = np.flatnonzero(amount)
    rgb[lit] += amount[lit, None] * colour


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, min(f.dt / s.span, 0.25), st["rng"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["arcs"], st["zaps"], st["rage"] = [], [], False
        st["stutter"] = 0.0
    # The beat is half empty, so only a long gap ends the rage, not the holes between bass notes
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and s.drops)
    st["thin"] = 0.0 if s.storm > 0.3 or chorus and f.energy > 0.15 else st["thin"] + beats
    raging = st["rage"] = s.storm > 0.7 or st["rage"] and st["thin"] < 6
    scene = (s.scene + max(0, s.drops - 1)) % 4 if raging else -1
    if s.since < 15:
        scene = 0
    st["tick"] += beats * 3
    now = int(st["tick"]) % 64
    tube, high = st["tube"], g.y + 1
    dead = 2 if scene == 2 else 0  # this tube has given up

    # --- the hero: a bass note shorts the grid
    st["stutter"] *= np.exp(-beats / 0.55)
    st["arc_wait"] -= beats
    if s.drop or h.note and st["arc_wait"] <= 0:
        st["arc_wait"] = 0.45
        st["stutter"] = 1.0
        if raging:
            st["turn"] += 1
            st["arcs"] = [arc for arc in st["arcs"] if arc[2] == 2][-1:] + [arc for arc in st["arcs"] if arc[2] != 2][-1:] + [[0.12 if s.drop else 0.0, st["turn"], 2 if s.since < 2 else st["turn"] % 2]]

    # --- the tubes
    gone = st["noise"][(now // 2 + 20 * tube) % 64, st["cell"]] < st["stutter"] * (0.60 if raging else 0.28)
    hum = (0.38 + 0.32 * h.level) if raging else 0.26 + 0.20 * h.level + 0.10 * min(3, s.opened // 32)
    if s.drive < 0.5 and not raging:
        hum *= 0.7
    on = (tube > 0) & (tube != dead) & ~gone
    core = st["core"]
    glow = on * hum * alive
    glow_on(rgb, c["uv"], glow * np.where(core, 1.0, 1.5))
    glow_on(rgb, c["violet"], glow * core * 0.9)
    glow_on(rgb, c["uv"], st["spill"] * hum * 0.55 * alive)
    if dead:  # just its ends, still warm
        glow_on(rgb, c["spark"], (tube == dead) * (np.abs(np.abs(g.y) - 0.62) < 0.05) * (0.25 + 0.3 * h.level))

    # --- the bugs
    crowd = 18 if scene == 3 else 7 if raging else min(9, 2 + s.opened // 24) if not s.drops else 8
    if s.drive < 0.5 and not raging:
        crowd = min(crowd, 3)
    dart = 0.6 + 0.4 * np.sin(st["tick"] * st["pace"] + np.arange(18))  # they can't fly straight
    st["bugs"].move(beats * 0.22 * st["pace"] * dart * (2.0 if scene == 3 else 1.0))
    for start, axis, along in zip(st["bugs"].start[:crowd], st["bugs"].axis[:crowd], st["bugs"].along[:crowd]):
        idx, far = f.cube.route(int(start), int(start) ^ (4, 2, 1)[int(axis)])
        a, b = np.searchsorted(far, (along - 0.030, along + 0.030))
        bug = idx[a:b]
        rgb[bug[tube[bug] == 0]] += c["bug"] * (1.1 * alive)

    # --- zap
    st["wait"] -= beats
    if ear.snap and st["wait"] <= 0 and not s.drop:
        st["wait"] = 0.5 if scene == 3 else 0.9
        which = int(rng.integers(1, 3)) if not dead else 1
        st["zaps"] = st["zaps"][-3:] + [[0.0, which, float(rng.uniform(0.5, 1.6)), int(rng.integers(64))]]
        k = int(rng.integers(max(1, crowd)))  # that one's gone, and another comes from the dark
        st["bugs"].start[k], st["bugs"].along[k] = 0 if rng.random() < 0.5 else 7, 0.0
    for zap in st["zaps"]:
        zap[0] += beats
        age, which, at, seed = zap
        mine = tube == which
        burst = np.abs(high - at) < 0.10 + 0.32 * min(1.0, age * 6) * st["noise"][seed][st["strip"]]
        glow_on(rgb, c["arc"], mine * burst * 1.3 * np.exp(-age / 0.28))
        fall = at - 0.9 * age**2
        crumb = mine & (np.abs(high - fall - 0.18 * g.lane) < 0.035) & (g.lane > 0.3)
        glow_on(rgb, c["spark"], crumb * max(0.0, 1 - age / 1.4) * 1.1)
    st["zaps"] = [zap for zap in st["zaps"] if zap[0] < 1.5]

    # --- the moth: two sheets hinged along the middle
    if ear.beat:
        st["flap"] = 0.0
    st["flap"] += beats
    if scene in (0, 2):
        st["yaw"] += beats * (0.02 if scene == 0 else 0.16)
        turn = st["yaw"] + (np.pi / 4 if s.drops % 2 else -np.pi / 4)
        out = np.abs(g.x * np.cos(turn) - g.z * np.sin(turn))
        # Wings snap down on the beat and come up slowly
        wing = np.clip(st["flap"], 0, 1)
        tilt = -0.55 + 1.35 * wing**1.5
        land = 1.0 * np.exp(-s.since / 0.5) if scene == 0 else 0.0
        sheet = np.abs(g.y - 0.05 - land - tilt * (out - 0.35)) < 0.17
        eye = out > 0.15
        rgb[sheet & eye] *= 0.05  # it blots out the tubes as well
        glow_on(rgb, c["wing"], sheet * eye * (tube == 0) * (0.80 + 0.35 * ear.thump))

    # --- the arcs
    rgb *= s.light if s.since > 1 else 1.0
    if scene == 1:  # up the bare posts, wider as it climbs
        climb = (ear.beats % 2 + float(f.audio.beat)) / 2
        for k, lag in enumerate((0.0, 0.5)):
            up = (climb + lag) % 1.0
            bow = up * 2.0 + 0.13 * (st["noise"][(now + 9 * k) % 64][st["strip"]] - 0.5)
            rung = (tube == 0) & g.post & (np.abs(high - bow) < 0.05 + 0.09 * up)
            glow_on(rgb, c["arc"], rung * (0.45 + 0.75 * h.level))
    spot = st["spot"]
    for arc in st["arcs"]:
        arc[0] += beats
        age, seed, where = arc
        reach = age * 3.2
        side = np.ones(g.n, bool) if where == 2 else (g.y > 0) == bool(where)
        along = st["way"] if seed % 2 or where == 2 or dead else 1 - st["way"]
        jag = st["jag"][(now + 11 * seed) % 64][spot] == st["flip"]
        hot = st["rail"] & side & jag & (along < reach)
        glow_on(rgb, c["arc"], hot * 1.25 * np.exp(-max(0.0, age - 0.3) / (1.3 if where == 2 else 0.35)) * s.hero_light)
        rim = st["rail"] & side & ~jag & (along < reach)
        glow_on(rgb, c["uv"], rim * 0.40 * np.exp(-age / 0.6))
    st["arcs"] = [arc for arc in st["arcs"] if arc[0] < (4 if arc[2] == 2 else 1.8)]
