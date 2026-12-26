"""A kolam, the rice-flour drawing made on a doorstep before dawn. White dots are pinched out one a beat, the front
of the cube first, then one unbroken line threads between them: it walks every edge twice, once along each side, weaving
round the dots, and closes on itself. Feet scuff it to pink haze as the sun comes up. When the bass lands, one swipe of
water crosses the doorstep as a clean black step with a wet blue lip, and behind it the dots are set down again,
far larger, in marigold, hopping from place to place on every beat. The second time the water falls from the top and the
powder is vermilion. It listens for the weight of the bass, so it needs nothing from the deck."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01-11 (2 - 16 - 44kHz) Begin Again", "artist": "", "bpm": 124.0, "seconds": 452}
SWATCHES = {"rice": "#fff4e0", "dusk": "#2436c8", "pink": "#ff4f86", "marigold": "#ff9a00", "vermilion": "#ff2410",
            "water": "#38c8ff", "leaf": "#00b478"}
RING = (1, 5, 7, 3)  # the front, clockwise from the bottom left
LOBES = (3, 5, 4, 2)  # big dots on an edge, by scene


def _walk():
    """Every edge once each way, in one closed line that starts with the front."""
    ways = {a: [a ^ 1, a ^ 4, a ^ 2] for a in range(8)}
    for a, b in zip(RING, RING[1:] + RING[:1]):
        ways[a].remove(b)
    stack, out = [1], []
    while stack:
        if ways[stack[-1]]:
            stack.append(ways[stack[-1]].pop())
        else:
            out.append(stack.pop())
    out = out[::-1]
    return list(zip(RING, RING[1:] + RING[:1])) + list(zip(out[:-1], out[1:]))


def setup(cube):
    p = np.asarray(cube.xyz)
    axis = np.abs(p).argmin(axis=1)
    n = np.arange(cube.n)
    along = p[n, axis]
    side = np.where(axis == 1, 0, 1)  # which way is across the beam, as the crowd sees it
    v = np.clip((np.abs(p[n, side]) - 1.17) / 0.15, -1, 1)
    front = np.where((p[:, 2] > 0.9), 1.0, 0.0)
    corner = (p[:, 0] > 0) * 4 + (p[:, 1] > 0) * 2 + (p[:, 2] > 0) * 1
    bit = np.array([4, 2, 1])[axis]
    low = corner & ~bit  # the corner this edge starts from
    u = np.zeros((2, cube.n), np.float32)
    for i, (a, b) in enumerate(_walk()):
        there = (bit == (a ^ b)) & (low == min(a, b))
        q = (along[there] + 1.35) / 2.7
        u[1 if a > b else 0, there] = i + (q if b > a else 1 - q)
    # five small dots an edge, in the order they are pinched out
    slot = np.clip(((along + 1.35) / 0.54).astype(int), 0, 4)
    edge_id = axis * 8 + low
    first = {}
    for k in np.unique(edge_id):
        here = edge_id == k
        first[k] = u[:, here].min() + (0 if front[here].min() > 0 else 20)
    base = {k: 5 * i for i, k in enumerate(sorted(first, key=first.get))}
    rank = np.array([base[k] for k in edge_id]) + slot
    off = np.abs(along - (slot * 0.54 - 1.08))
    feet = np.array([[-0.85, -1.15, 1.2], [-0.3, -1.15, 1.2], [0.3, -1.15, 1.2], [0.85, -1.15, 1.2],
                     [1.15, -0.4, 1.2], [1.15, 0.45, 1.2], [0.6, 1.15, 1.2], [0.0, 1.15, 1.2],
                     [-0.6, 1.15, 1.2], [-1.15, 0.45, 1.2], [-1.15, -0.4, 1.2]])
    near = np.stack([np.linalg.norm((p - c) * (1, 1, 0.35), axis=1) for c in feet]).astype(np.float32)
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False), "at": Place(cube),
            "along": along.astype(np.float32), "v": v.astype(np.float32), "u": u, "rank": rank, "off": off.astype(np.float32),
            "near": near, "grain": cube.rng.random(cube.n).astype(np.float32), "front": front.astype(np.float32),
            "odd": (edge_id % 2).astype(np.float32), "deep": 0.0, "ref": 0.36, "full": 0.0, "count": 0.0, "line": 0.0,
            "bead": 0.0, "swipe": 99.0, "swipes": 0, "up": False, "rest": 99.0, "scuff": np.zeros(cube.n, np.float32),
            "foot": 0, "hop": 0, "hopping": 1.0, "slide": 0.0, "beats": 0, "sun": 0.0, "pop": 0.0, "began": 0, "hush": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        q["scuff"][:] = 0
        q.update(deep=0.0, up=False, rest=99.0, swipe=99.0, count=0.0, line=0.0, full=0.0)
    # --- how much bass there is, which is what tells this song's two halves apart
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        deep = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
    else:
        deep = 0.4 * f.audio.bass
    q["deep"] += (deep - q["deep"]) * (1 - np.exp(-dt / (0.12 if deep > q["deep"] else 0.7)))
    q["ref"] = max(0.36, q["ref"] * np.exp(-dt / 200), q["deep"] * 0.9)
    weight = q["deep"] / q["ref"]
    q["rest"] += beats
    q["swipe"] += beats
    if not q["up"] and weight > 0.68:
        q["up"] = True
        if q["rest"] > 6:
            q["swipe"], q["began"] = 0.0, q["beats"]
            q["swipes"] += 1
            q["scuff"][:] = 0
    elif q["up"] and weight < 0.42:
        q["up"], q["rest"] = False, 0.0
        q["count"], q["line"] = 4.0, 0.0
    q["full"] += (q["up"] - q["full"]) * (1 - np.exp(-dt / (0.05 if q["up"] else 1.2)))
    full = q["full"]
    alive = min(1.0, 5 * f.energy)
    if ear.beat:
        q["beats"] += 1
        q["count"] = min(60.0, q["count"] + 1)
        q["hop"] += 1
        q["hopping"], q["pop"] = 0.0, 1.0
    q["hopping"] = min(1.0, q["hopping"] + beats / 0.35)
    q["pop"] *= np.exp(-beats / 0.35)
    q["line"] = min(24.0, q["line"] + beats * (0.14 if q["count"] > 8 else 0.0))
    q["bead"] += beats * (0.35 + 0.65 * full)
    scene = (q["beats"] - q["began"]) // 32
    second = q["swipes"] % 2 == 0 and q["swipes"] > 0
    late = float(np.clip((q["beats"] - q["began"]) / 200, 0, 1)) if not q["up"] else 0.0
    q["sun"] += (late - q["sun"]) * (1 - np.exp(-dt / 3))
    along, v, u = q["along"], q["v"], q["u"]

    # --- feet: a powder print on each snare or chord, walking round the front
    if ear.snap or h.note and h.since == 0 and not q["up"]:
        q["foot"] = (q["foot"] + 1) % 11
        d = q["near"][q["foot"]]
        q["scuff"] = np.maximum(q["scuff"], np.clip(1.6 - d / 0.3, 0, 1) * (0.35 + 0.65 * q["grain"]))
    q["scuff"] *= np.exp(-beats / 2.2)

    small = 1 - full
    if small > 0.02:
        # the doorstep before dawn, just light enough to find the dots on
        # when the bass thins out the drawing waits, half lit; as it swells the whole line catches light
        swell = float(np.clip((weight - 0.17) / 0.3, 0, 1))
        q["hush"] += ((weight < 0.13 and q["count"] > 50) - q["hush"]) * (1 - np.exp(-dt / 1.5))
        alive *= 1 - 0.45 * q["hush"] * (1 - swell)
        ground = (0.08 + 0.05 * q["pop"]) * alive * small * q["front"]
        rgb += ground[:, None] * (c["dusk"] * (1 - 0.6 * q["sun"]) + c["pink"] * 0.8 * q["sun"])
        # the line: its two passes weave opposite ways, so they make a loop round every dot
        w = np.sin(np.pi * along / 0.54 + np.pi / 2) * v
        for k, turn in enumerate((1, -1)):
            drawn = u[k] < q["line"]
            strand = np.clip(4 * turn * w - 0.6, 0, 1) * drawn
            run = ((q["bead"] - u[k]) % 3.0)
            glow = np.maximum(0.09 + 0.62 * np.clip(1.15 - run / 1.3, 0, 1), swell)
            tint = c["rice"] if k == 0 else c["dusk"] * 0.5 + c["pink"] * 0.6
            rgb += (strand * glow * small * alive)[:, None] * tint
            head = np.clip(1 - np.abs(u[k] - q["line"]) / 0.09, 0, 1) * (0.5 < q["line"] < 23.9)
            rgb += (1.5 * head * small * alive)[:, None] * c["marigold"]
        # the dots, one more on every beat, all swelling with the kick
        age = q["count"] - q["rank"]
        size = np.where(age > 0, 0.07 + 0.05 * swell + 0.03 * q["pop"] + 0.09 * (age <= 1) * q["pop"], 0)
        dot = np.clip((size - q["off"]) / 0.02, 0, 1) * (0.75 + 0.25 * h.level)
        rgb *= (1 - dot * small)[:, None]
        rgb += (dot * small * alive)[:, None] * c["rice"]
    if full > 0.02:
        kind = int(scene) % 4
        n = LOBES[kind]
        gap = 2.7 / n
        one, two = (c["vermilion"], c["marigold"]) if second else (c["marigold"], c["vermilion"])
        # loops round the big dots, the rope sliding while the bass runs
        q["slide"] += beats * (0.25 if kind != 1 else 0.8)
        w = np.sin(2 * np.pi * (along / gap - 0.5 * q["slide"])) * v
        lift = 0.1 + 0.8 * ear.crack
        rope = np.clip(4 * w - 0.8, 0, 1)
        back = np.clip(-4 * w - 0.8, 0, 1)
        bead = np.clip(1 - ((q["bead"] * 1.5 - u[0]) % 2.0) / 0.7, 0, 1)
        trail = np.clip(1 - ((q["bead"] * 1.5 - u[1]) % 2.0) / 0.9, 0, 1)
        wide = 1.0 if kind == 1 else 0.6
        rgb += (rope * full * wide * np.maximum(lift, bead))[:, None] * c["rice"]
        rgb += (back * full * np.maximum(0.1, 0.8 * trail))[:, None] * (c["leaf"] if second else c["pink"])
        # marigold: half the dots are down, and on each beat they all hop to the empty places
        ease = q["hopping"] * q["hopping"] * (3 - 2 * q["hopping"])
        shift = gap * (0.5 * (q["hop"] - 1 + ease) + 0.5 * q["odd"])
        phase = (along + 1.35 - shift) / gap
        which = np.floor(phase)
        off = np.abs(phase - which - 0.5) * gap
        r = gap * (0.20 + 0.11 * q["pop"] + 0.03 * h.level) * (0.8 if kind == 1 else 1.0)
        big = np.clip((r - off) / 0.025, 0, 1) * full
        rim = np.clip((r + 0.07 - off) / 0.025, 0, 1) * full
        rgb *= (1 - rim)[:, None]
        rgb += big[:, None] * np.where((which % 2 == 0)[:, None], one, one * 0.55 + two * 0.45)
        heart = np.clip((0.3 * r - off) / 0.02, 0, 1) * full * h.level
        rgb += (0.8 * heart)[:, None] * c["rice"]
    # pink haze where it has been trodden on
    haze = q["scuff"] * (0.75 - 0.3 * full)
    rgb *= (1 - 0.6 * q["scuff"])[:, None]
    rgb += haze[:, None] * c["pink"]
    # water: a clean black step with a bright lip. Ahead of it the old drawing, behind it the new.
    if q["swipe"] < 1.5:
        place = g.x if not second else -g.y
        d = place - (-1.3 + 2.6 * q["swipe"] / 1.0)
        rgb *= np.where(d > 0, 0.3, np.where(d > -0.4, 0.0, 1.0))[:, None]
        lip = np.clip(1.4 - np.abs(d) / 0.1, 0, 1)
        rgb += lip[:, None] * (c["water"] * 0.8 + 0.2)
    np.clip(rgb, 0, 1, out=rgb)
