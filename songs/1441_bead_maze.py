"""The bead maze from a waiting room. Three bent wires, red, blue and yellow, each go up a post, over the
roof and down another post, with fat wooden beads threaded on them. A hand shoves each stack up its hump, a
notch for every chord, until the top bead teeters on the crest and rolls back. At the drop the hand lets the
lot go: they tip over one by one, race down the far side, clack into a pile and get shoved back the other
way. For the second drop the maze is turned round, with more beads and faster hands."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dema Beats - Original Mix", "artist": "Calibre", "bpm": 175.01, "seconds": 331}
SWATCHES = {"red": "#ff1808", "blue": "#0838ff", "yellow": "#ffb000", "wood": "#ffd9a0", "green": "#00c840"}
WIRES = ((1, 3, 7, 5), (4, 6, 2, 0), (5, 7, 6, 4))  # the corners each wire goes through
MOST, GAP = 7, 0.19                                # beads on a wire, and a bead's width in edges


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    ends = np.asarray(cube.corner_xyz, np.float32)
    ways = []
    for flip in (1, -1):  # the maze, and the maze turned round
        X = x * flip
        top, wide = y > 0.8, 0.8
        right = X > z  # a post that holds two wires gives each its own faces
        red = (z > wide) & (top | (X < -wide) | (X > wide) & ~right)
        yellow = (X > wide) & (top & (np.abs(z) < wide) | (z > wide) & right & ~top | (z < -wide) & (X > -z) & ~top)
        blue = (z < -wide) & (top | (X < -wide) | (X > wide) & ~(X > -z))
        spots = ends[np.array(WIRES)] * np.array([flip, 1, 1], np.float32)
        # a wire is on its own faces, but a bead is fat and goes all the way round the post
        round_ = ((z > wide) & (top | (np.abs(X) > wide)), (z < -wide) & (top | (np.abs(X) > wide)),
                  (X > wide) & (top | (np.abs(z) > wide)))
        lights = [np.flatnonzero(m) for m in round_]
        own = [m[i].astype(np.float32) for m, i in zip((red, blue, yellow), lights)]
        along = []
        for k, i in enumerate(lights):  # how far along its wire each light is, 0 to 3
            p, best, far = cube.xyz[i], np.zeros(len(i)), np.full(len(i), 9.0)
            for leg in range(3):
                a, b = spots[k][leg], spots[k][leg + 1]
                w = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                d = np.linalg.norm(p - a - w[:, None] * (b - a), axis=1)
                best, far = np.where(d < far, leg + w, best), np.minimum(d, far)
            along.append(best.astype(np.float32))
        jolt = []
        for k in range(3):  # the board under each end of a wire
            jolt.append([(y < -0.8) * np.clip(1.25 - np.linalg.norm(cube.xyz - spots[k][e], axis=1) / 1.3, 0, 1) for e in (0, 3)])
        ways.append((lights, along, own, jolt))
    return {"hero": Hero("stab", 250, 1600), "score": Score(), "ways": ways,
            "v": np.tile(np.arange(MOST) * GAP, (3, 1)) + 0.05, "speed": np.zeros((3, MOST)), "clack": np.zeros((3, MOST)),
            "hand": np.array([0.3, 0.0, 0.15]), "goal": np.array([0.3, 0.0, 0.15]), "back": np.zeros(3, bool),
            "wait": np.zeros(3), "hit": np.zeros(3), "turn": 0, "twang": 0.0}


def roll(s, beats, count, pushing, pace):
    """Beads on three wires, each measured from the end its hand is at. The hand holds them up from below."""
    v, speed = s["v"], s["speed"]
    if beats <= 0:
        return
    s["hand"] += np.clip(s["goal"] - s["hand"], -1.5 * beats, pace * beats)
    speed += np.clip((v - 1.5) * 2.2, -1, 1) * 2.6 * beats
    speed *= np.exp(-0.25 * beats)
    was = speed.copy()
    v += speed * beats
    for j in range(count):  # the hand and the beads below
        floor = s["hand"] if j == 0 else v[:, j - 1] + GAP
        low = v[:, j] < floor
        v[low, j] = floor[low]
        speed[low, j] = np.maximum(speed[low, j], 0) * 0.4
    for j in range(count - 1, -1, -1):  # the far end and the pile on it
        roof = np.full(3, 2.93) if j == count - 1 else v[:, j + 1] - GAP
        high = v[:, j] > roof
        v[high, j] = roof[high]
        speed[high, j] *= -0.25
    s["clack"] = np.maximum(s["clack"] * np.exp(-beats / 0.35), np.clip((np.abs(was - speed) - 0.9) * 1.2, 0, 1))


def render(f, rgb):
    h, c = f.state["hero"], f.colour
    s, score = f.state, f.state["score"].follow(f, f.state["hero"])
    beats = f.dt / score.span
    storm, alive = score.storm, min(1.0, 3 * f.energy)
    second = score.drops >= 2 and score.drops % 2 == 0
    count = MOST if score.drops >= 2 else 5
    lights, along, own, jolt = s["ways"][int(second)]
    if f.discontinuity or score.drop:
        s["speed"][:] = 0
        if f.discontinuity:
            s["v"][:] = np.arange(MOST) * GAP + 0.05
            s["hand"][:] = s["goal"][:] = 0
    letgo = score.drops > 0 and storm > 0.35
    crest = 1.47 - (count - 1) * GAP  # the hand here puts the top bead on the crest
    if letgo:
        # every wire has its turn: shoved right over, a rest on the pile, then back
        s["goal"][:] = np.where(s["wait"] <= 0, 1.75, s["hand"])
        pace = 0.55 if score.scene % 2 else 0.38
        if score.drop:
            s["hand"] = np.maximum(s["hand"], crest - np.array([0.0, 0.15, 0.3]))
            s["wait"][:] = 0
        pace = 2.2 if score.since < 3 else pace * (1.25 if second else 1)
    else:
        pace = 1.2
        if h.note:  # one more notch
            k = s["turn"] % 3
            s["turn"] += 1
            s["goal"][k] = min(s["goal"][k] + 0.11, crest)
            s["hit"][k] = 1.0
        # the weight wins a little back, more when the stack is nearly there
        s["goal"] -= beats * (0.018 + 0.05 * np.clip(s["goal"] / crest, 0, 1) ** 4)
        s["goal"][:] = np.clip(s["goal"], 0, 1.75)
    s["wait"] -= beats
    roll(s, beats, count, letgo, pace)
    done = s["v"][:, 0] > 2.9 - count * GAP
    for k in np.flatnonzero(done):  # all over: the hand goes round to the other end
        s["v"][k, :count] = 3 - s["v"][k, :count][::-1]
        s["speed"][k, :count] = -s["speed"][k, :count][::-1]
        s["clack"][k, :count] = s["clack"][k, :count][::-1]
        s["v"][k, count:] = s["v"][k, count - 1] + GAP * np.arange(1, MOST - count + 1)
        s["back"][k] = ~s["back"][k]
        s["hand"][k] = s["goal"][k] = 0.0
        s["wait"][k] = 0.5 + 0.5 * k
    if letgo and h.note:
        s["hit"][:] = 1.0
    s["hit"] *= np.exp(-beats / 0.45)
    s["twang"] = 1.0 if score.ear.beat and score.drive > 0.4 else s["twang"] * np.exp(-beats / 0.4)
    paint = (c["red"], c["blue"], c["yellow"])
    other = (c["wood"], c["wood"], c["green"])
    # In a bare intro the wires come in one at a time
    shown = 3 if score.drops or score.drive < 0.4 else 1 + min(2, score.opened // 32)
    for k in range(3):
        if k >= shown:
            continue
        u = 3 - along[k] if s["back"][k] else along[k]
        v = s["v"][k, :count]
        gap = np.abs(np.subtract.outer(u, v.astype(np.float32)))
        near = gap.argmin(axis=1)
        d = gap[np.arange(len(u)), near]
        bead = np.clip((GAP * 0.43 - d) * 60, 0, 1)
        glow = (0.75 + 0.25 * storm + 0.45 * s["clack"][k] + 0.2 * s["hit"][k])[near] * bead
        top = near == (count - 1 if not letgo else int(np.abs(v - 1.6).argmin()))
        # what a fast bead leaves on the wire behind it
        trail = np.zeros(len(u), np.float32)
        for j in np.flatnonzero(s["speed"][k, :count] > 0.35):
            behind = v[j] - u
            trail = np.maximum(trail, (behind > 0) * np.clip(1 - behind / (0.35 * s["speed"][k, j]), 0, 1))
        wave = np.clip(1 - np.abs(u - 3 * (1 - s["twang"])) / 0.35, 0, 1) * s["twang"]  # a kick plucks the wire
        wire = own[k] * (0.11 + 0.25 * storm + (0.25 + 0.5 * storm) * wave * score.drive) + 0.8 * trail
        wire *= 1 - bead
        out = paint[k] * (wire * alive)[:, None]
        odd = (near % 2 == 1)[:, None]
        tone = np.where(odd, other[k], paint[k])
        lead = (top * bead * np.clip(s["hit"][k] + 0.3 * h.shine, 0, 1))[:, None]
        far = int(not s["back"][k])
        smack = float(s["clack"][k, :count].max()) if letgo else 0.0
        if smack > 0.05:
            rgb += paint[k] * (0.9 * smack * jolt[k][far] * alive * score.light)[:, None]
        rgb[lights[k]] *= (1 - bead)[:, None]
        rgb[lights[k]] += out * score.light + (tone * (1 - lead) + c["wood"] * 1.25 * lead) * (glow * alive * score.hero_light)[:, None]
