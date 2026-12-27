"""A black widow at work. One silver thread is walked from corner to corner, knotted, then plucked to test it.
Threads are real strings: they lie on the outside of the truss and bend inwards when something moves them.
The drop throws a heavy body into the finished web: every string bows right in and springs back, and the
knots flash as the shock reaches them. While the drums play the web is never still: the bass swells
night blue in the middle of the front threads, each kick drops a red weight on the top or bottom threads and
each snare snaps the upright ones white from their knots. Then she hunts, winds her catch in silk, and works with a mate. Later the
snare cuts threads: the ends whip back to their knots and she has to spin them again.
A breakdown is dew running down the threads at night."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "The Technique", "artist": "Zero T", "bpm": 174, "seconds": 245}
SWATCHES = {"silk": "#a9bcff", "pluck": "#f2f5ff", "widow": "#ff0a1c", "night": "#1b16a8"}
KNOBS = {"silk": Knob(1.0, 0.3, 1.6)}
PADS = {"hit": Pad("fire", "widow"), "pluck": Pad("fire", "pluck")}


def setup(cube):
    at = Place(cube)
    ends = [(a, a ^ d) for a in range(8) for d in (4, 2, 1) if a < a ^ d]
    which = {frozenset(p): i for i, p in enumerate(ends)}
    hops = np.array([[bin(a ^ b).count("1") for b in range(8)] for a in range(8)], np.float32)
    wire = np.flatnonzero(~at.corner)
    edge, u, deep = (np.zeros(len(wire), t) for t in (int, np.float32, np.float32))
    where = np.full(cube.n, -1)
    where[wire] = np.arange(len(wire))
    for i, (a, b) in enumerate(ends):
        idx, along = cube.route(a, b)
        ok = where[idx] >= 0
        k = where[idx[ok]]
        edge[k], u[k] = i, along[ok]
    # How far in from the outside of the truss each strip lies: 0 the outer rail, 1 the inner one
    for i in range(12):
        k = edge == i
        axis = (4, 2, 1).index(ends[i][0] ^ ends[i][1])
        two = [j for j in range(3) if j != axis]
        deep[k] = np.abs(cube.xyz[wire][k][:, two]).sum(axis=1)
    deep = np.clip((2.61 - deep) / 0.62, 0, 1)
    ea, eb = np.array(ends).T
    far = np.minimum(hops[:, ea[edge]] + u, hops[:, eb[edge]] + 1 - u)  # along the threads from each corner
    # Her round: always on to a gap that needs a thread, or over a laid thread to the next one
    here, todo, walk = 3, set(range(12)), []
    while todo:
        steps = [here ^ d for d in (4, 1, 2)]
        fresh = [n for n in steps if which[frozenset((here, n))] in todo]
        if fresh:
            go = min(fresh, key=lambda n: not (here & n & 1))  # the crowd's side first
        else:
            go = min(steps, key=lambda n: min(hops[n, c] for e in todo for c in ends[e]))
        todo.discard(which[frozenset((here, go))])
        walk.append((here, go))
        here = go
    knot = np.flatnonzero(cube.diagonals)
    front = [i for i, (a, b) in enumerate(ends) if a & b & 1]
    front = [front[j] for j in (0, 2, 1, 3)]
    upright = np.array([a ^ b == 2 for a, b in ends])[edge]
    high = np.array([bool(a & b & 2) for a, b in ends])[edge]
    near = np.array([1.0 if a & b & 1 else 0.6 if (a | b) & 1 else 0.0 for a, b in ends], np.float32)[edge]
    x, y, z = cube.xyz[wire].T
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "at": at, "wire": wire, "edge": edge, "u": u, "deep": deep,
            "far": far, "hops": hops, "which": which, "ends": ends, "walk": walk, "knot": knot, "knot_at": at.near[knot],
            "xyz": cube.xyz[wire], "arch": 4 * u * (1 - u),
            "sway": np.abs(np.sin(np.pi * np.arange(4)[:, None] * u)).astype(np.float32), "mid": np.abs(2 * u - 1),
            "lap": np.arctan2(z, x) / (2 * np.pi) % 1.0, "level": (y / 1.35 + 1) / 2 * 6,
            "front": front, "upright": upright, "high": high, "near": near, "kick": 9.0, "snap": 9.0, "stamp": 0,
            "laid": np.zeros(12), "from_a": np.ones(12, bool), "shake": np.zeros(12), "phase": np.zeros(12), "mode": np.ones(12),
            "ties": np.zeros(8), "spiders": [[2, 0, 0.0], [5, 4, 0.0]], "step": 0, "pace": 0.0, "bow": 99.0, "from": 1,
            "waves": [], "turn": 0, "wind": 0.0, "dew": 0.0, "cut": np.full(12, 9.0), "hunt": 0,
            "storm": 0.0, "on": False}


def _thread(q, e):
    return q["which"][frozenset(e)]


def _run(q, one, goal, edges):
    """Move a spider along the threads towards a corner."""
    a, b, p = one
    p += edges
    while p >= 1:
        a, p = b, p - 1
        steps = [a ^ d for d in (4, 2, 1)]
        if a == goal:
            p, b = 0.0, a
            break
        b = min(steps, key=lambda n: q["hops"][n, goal])
    if a == b and a != goal:
        b = min((a ^ d for d in (4, 2, 1)), key=lambda n: q["hops"][n, goal])
    elif a == b:
        p = 0.0
    one[:] = [a, b, p]


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    edge, u, deep, wire = q["edge"], q["u"], q["deep"], q["wire"]
    if f.discontinuity:
        q["waves"].clear()
        q.update(bow=99.0, storm=0.0, on=False)
        q["shake"][:] = 0
        if f.energy > 0.35:
            q["laid"][:], q["step"] = 1.0, len(q["walk"])
    alive = min(1.0, 0.45 + 2.5 * f.energy)
    # The hunt goes on for as long as the drums do, whatever the deck calls that part
    heard = ear.drive if s.drops else 0.0
    q["storm"] = 1.0 if s.drop else q["storm"] + (heard - q["storm"]) * (1 - np.exp(-beats / (2 if heard > q["storm"] else 6)))
    q["on"] = s.drop or bool(s.drops) and (q["storm"] > 0.25 if q["on"] else q["storm"] > 0.8 and s.drive > 0.8 and s.togo > 32)
    storm = max(0.7, q["storm"]) if q["on"] else 0.0
    calm = float(np.clip(s.calm / 6, 0, 1)) if s.drops and not q["on"] else 0.0
    order = (1, 3, 2, 0) if s.drops % 2 == 0 else (0, 1, 2, 3)
    scene = order[s.scene % 4] if storm > 0.5 else -1

    # --- something heavy lands in the web
    if s.drop or f.pad["hit"].pressed:
        q["bow"], q["from"] = 0.0, (1, 7, 5, 3)[s.drops % 4]
        q["laid"][:], q["step"] = 1.0, len(q["walk"])
        q["cut"][:] = 9.0
    q["bow"] += beats
    bow = q["bow"]

    # --- spinning: an edge every six beats, then a pluck
    building = q["step"] < len(q["walk"]) and storm < 0.5
    lead = q["spiders"][0]
    if building:
        q["pace"] += beats / 6
        a, b = q["walk"][q["step"]]
        t = min(1.0, q["pace"] * 1.35)
        t = (np.floor(t * 8) + np.clip((t * 8 % 1) * 2.5, 0, 1)) / 8  # eight careful steps
        i = spin = _thread(q, (a, b))
        q["from_a"][i] = a < b if q["laid"][i] < 0.99 else q["from_a"][i]
        q["laid"][i] = max(q["laid"][i], t)
        lead[:] = [a, b, min(t, 0.999)]
        if q["pace"] >= 1:
            q["pace"], q["step"] = 0.0, q["step"] + 1
            q["ties"][b] = 1.0
            q["shake"][i], q["phase"][i] = 1.0, 0.0
    elif storm < 0.5 and lead[2] >= 0.999:
        lead[2] = 0.0

    # --- each stab plucks a string
    if h.note or f.pad["pluck"].pressed:
        q["turn"] += 1
        if building:
            hit = [_thread(q, q["walk"][max(0, q["step"] - 1 - q["turn"] % min(3, q["step"] + 1))])]
        else:
            a, b, _ = lead
            hit = [_thread(q, (a, b))] if a != b and q["turn"] % 3 == 0 else [q["front"][q["turn"] % 4]]
            hit += [(q["turn"] * 5) % 12] if storm > 0.5 else []
        for i in hit:
            q["shake"][i], q["phase"][i], q["mode"][i] = 1.0, 0.0, 1 + q["turn"] % 3
    q["phase"] += beats * 0.9
    q["shake"] *= np.exp(-beats / 1.6)
    q["ties"] *= np.exp(-beats / 1.1)

    # --- the snare cuts threads in the second drop
    if ear.snap and scene == 3 and q["cut"].min() > 1.2:
        q["cut"][(q["turn"] * 5 + s.ear.beats) % 12] = 0.0
    q["cut"] += beats
    cut = q["cut"]
    gap = np.where(cut < 4, np.clip(cut * 2.2, 0, 0.92), np.clip(0.92 - (cut - 4) * 0.5, 0, 1))
    gap = np.where(cut >= 8.5, 0, gap)

    # --- the drums and the bass, all over the web
    q["kick"], q["snap"] = q["kick"] + beats, q["snap"] + beats
    if ear.kick and q["kick"] > 0.4:
        q["kick"], q["stamp"] = 0.0, q["stamp"] + 1
    if ear.snap and q["snap"] > 0.4:
        q["snap"] = 0.0
    beat = max(storm, 0.4 * s.drive * (1 - calm))
    struck = ~q["upright"] & (q["high"] == bool(q["stamp"] % 2))

    # --- where every string is: bent by the blow, or humming from a pluck
    push = np.zeros(len(u), np.float32)
    if bow < 14:
        late = np.maximum(0, bow - 0.25 * q["far"][q["from"]])
        push += (np.exp(-late / 4.0) * np.sin(np.minimum(late, 0.5) * np.pi) * np.cos(np.maximum(0, late - 0.5) * np.pi / 2) * 1.25) * q["arch"]
    if q["kick"] < 3 and beat > 0.05:
        push += struck * q["arch"] * (0.9 * beat * np.exp(-q["kick"] / 0.6))
    live = q["shake"] > 0.03
    if live.any():
        amp = (q["shake"] * np.abs(np.cos(np.pi * q["phase"])))[edge]
        push += 1.1 * amp * q["sway"][q["mode"].astype(int)[edge], np.arange(len(u))]
    on = np.clip(1.6 - np.abs(deep - np.abs(push)) * (4.6 if storm else 3.8), 0, 1)
    p = np.where(q["from_a"][edge], u, 1 - u)
    on *= p <= q["laid"][edge]
    if gap.max() > 0.01:
        on *= q["mid"] >= gap[edge]
    thin = {-1: 0.34, 0: 0.24, 1: 0.10, 2: 0.18, 3: 0.45}[scene] * (1 - 0.65 * calm)
    slack = on * (thin + 0.6 * np.exp(-bow / 3)) * alive * (1 - 0.5 * h.shine * (storm > 0.5))
    light = np.zeros((len(u), 3), np.float32)
    light += c["silk"] * slack[:, None]

    laid = p <= q["laid"][edge]
    if building:  # the thread she's on is the bright one
        light += c["silk"] * ((edge == spin) * laid * (deep < 0.5) * 0.5 * alive)[:, None]
    if beat > 0.05:
        sag = 0.2 + 0.85 * min(1.0, ear.rumble)
        belly = (deep < sag) & (q["mid"] < 0.25 + 0.6 * ear.rumble) & (q["near"] == 1)
        if q["kick"] < 1:
            belly &= ~struck  # the red stays red
        light += c["night"] * (belly * laid * (0.15 + 0.75 * ear.rumble) * beat)[:, None]
        if q["kick"] < 2.5:
            wide = 0.25 + 0.6 * min(1.0, q["kick"] * 2.5)
            light += c["widow"] * (struck * laid * q["near"] * (q["mid"] < wide) * 1.1 * beat * np.exp(-q["kick"] / 0.45))[:, None]
        if q["snap"] < 1.5:
            light += c["silk"] * (q["upright"] * laid * q["near"] * (q["mid"] > q["snap"] * 1.1) * 0.9 * beat * np.exp(-q["snap"] / 0.7))[:, None]

    # --- scenes of the hunt
    if ear.beat and scene in (0, 2) and s.since > 6 and ear.beats % 2 == 0:
        q["hunt"] = (7, 1, 5, 3, 2, 7, 3, 5)[ear.beats // 2 % 8]
        q["waves"] = q["waves"][-2:] + [[0.0, q["hunt"]]]
        q["ties"][q["hunt"]] = 1.0
        if scene == 2:
            q["waves"].append([0.0, q["hunt"] ^ 6])
            q["ties"][q["hunt"] ^ 6] = 1.0
    for w in q["waves"]:
        w[0] += beats * 1.1
        ring = np.clip(1.5 - np.abs(q["far"][w[1]] - w[0]) * 11, 0, 1) * np.clip(3 - w[0], 0, 1)
        light += c["silk"] * (0.9 * ring * storm)[:, None]
    q["waves"] = [w for w in q["waves"] if w[0] < 3]
    if storm > 0.5 and s.since > 1:
        _run(q, lead, q["hunt"], beats * 1.25)
        if scene == 2:
            _run(q, q["spiders"][1], q["hunt"] ^ 6, beats * 1.25)
    if scene == 1:  # she winds the catch in silk: one long line going round, from the floor up
        q["wind"] += beats
        top = (q["wind"] % 32) / 32
        lap, level = q["lap"], q["level"]
        turns = (level - lap) % 1.0
        head = (q["wind"] / 4) % 1.0
        coil = (np.abs(turns - 0.5) < 0.17) * (level < 0.4 + 6.4 * top)
        pull = 0.22 + 0.9 * np.clip(1 - ((head - lap) % 1.0) * 2.6, 0, 1)
        light += c["silk"] * (coil * pull * storm)[:, None]
    else:
        q["wind"] = 0.0

    # --- night: dew runs along the threads and hangs at the bottom
    if calm > 0.02:
        q["dew"] += beats * 0.09
        bead = (p * 2 + q["dew"] * (0.7 + 0.12 * (edge % 5)) + edge * 0.37) % 1.0
        light += c["pluck"] * (np.clip(1 - bead * 16, 0, 1) * (deep < 0.2) * calm * 0.8)[:, None]
        light += c["night"] * ((deep > 0.8) * calm * 0.30 * alive)[:, None]
    # The body that hits: a ball that comes in from one side, seen where the frame cuts it
    if bow < 3:
        way = f.cube.corner_xyz[q["from"]]
        deep_in = 1.5 - 1.5 * np.sin(np.clip(bow / 1.5, 0, 1) * np.pi / 2) + np.maximum(0, bow - 1.5) * 1.0
        d = ball(q["xyz"] - (way * deep_in).astype(np.float32), 1.35)
        light += c["widow"] * (skin(d, 0.34) * 1.3 * min(1.0, 1.5 * (3 - bow)))[:, None]
    rgb[wire] += light
    rgb[q["knot"]] += c["silk"] * ((0.10 + 0.14 * (storm > 0.5) * (scene != 1)) * alive * (1 - 0.6 * calm))
    rgb *= s.light

    # --- the hero: plucked strings, white hot, with their knots
    if live.any():
        hot = on * np.clip(q["shake"] * 1.5, 0, 1)[edge]
        rgb[wire] += c["pluck"] * (hot * 1.1 * s.hero_light)[:, None]
    shock = np.exp(-np.square((bow * 1.0 - 0.3 - q["hops"][q["from"]]) / 0.5)) if bow < 6 else np.zeros(8)
    rgb[q["knot"]] += c["pluck"] * (np.clip(q["ties"] + 1.3 * shock, 0, 1)[q["knot_at"]] * s.hero_light)[:, None]
    # and the widow herself: a red dot with dark round her, legs on the truss
    for n, (a, b, t) in enumerate(q["spiders"][: 2 if scene == 2 else 1]):
        spot = f.cube.corner_xyz[a] * (1 - t) + f.cube.corner_xyz[b] * t
        far = np.sqrt(np.square(f.cube.xyz - spot).sum(axis=1))
        body, legs = np.clip((0.32 - far) * 14, 0, 1), np.clip(1.5 - np.abs(far - 0.48) * 22, 0, 1)
        rgb *= (1 - 0.9 * np.clip((0.62 - far) * 12, 0, 1))[:, None]
        rgb += c["widow"] * ((1.2 * body + 0.7 * legs * (ear.beats % 2 == 0 or storm < 0.5)) * s.hero_light)[:, None]
    rgb *= f.knob["silk"]
