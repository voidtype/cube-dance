"""A headless horseman, late for a name. He is a tall slice of blackness, edged in cold moonlight, riding from post
to post past a violet moor whose bare trees slide by behind him. He holds his own head out at arm's length: a waxy
green-white lump with two black eyes that lands half a beat before he does, looks round, and splits its grin open
on every stab of the synth.

Quiet parts: the trees stop. The head floats alone round the front, peering this way and that, and he waits.
Beat: the head hops half a side on every beat and the body lunges after it. The kick strikes hoof sparks off the
ground at his feet, and the snare cracks open the scarlet lining of his cape.
Drop: he throws it. The head bowls across the roof and round the front, leaving a string of laughs, and the body
gallops after it with both red arms out. In the second drop there are two heads, bowling at each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cocaine", "artist": "Phantoms", "bpm": 121.0, "seconds": 264}
SWATCHES = {"moor": "#4a12c8", "wax": "#b8ff6a", "bone": "#f2ffd8", "moon": "#8fc4ff", "cape": "#ff0a24", "spark": "#ff7a10"}

FRONT = (1, 3, 7, 5)  # up the left post, over the top, down the right one, back along the ground
ROOF = (3, 7, 6, 2)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    turned = np.zeros(cube.n, bool)  # the rails that run away from the crowd
    for run in cube.runs:
        turned[run] = np.ptp(p[run], axis=0).argmax() == 2
    x, y, z = (np.ascontiguousarray(v) for v in p.T)
    return {"hero": Hero("stab", 330, 1500), "score": Score(), "p": p, "x": x, "y": y, "z": z,
            "far": np.where(turned, z * 0.5 + np.sign(x) * 0.65, x), "ends": np.asarray(cube.corner_xyz, np.float32),
            "nearer": np.where(z > 1.0, 1.0, 0.5).astype(np.float32),
            "head": 1.5, "to": 1.5, "was": 1.5, "due": 9.0, "body": 0.0, "goal": 0.0, "way": 1.0, "trees": 0.0,
            "tb": 9.0, "hoof": 9.0, "hoof_x": 0.0, "cape": 0.0, "grin": 0.0, "roll": 0.0, "scene": -1, "hits": 0}


def spot(ends, loop, u):
    """A place on a loop of four edges, and which way is forward there."""
    k = int(np.floor(u)) % 4
    a, b = ends[loop[k]], ends[loop[(k + 1) % 4]]
    return a + (b - a) * (u % 1.0), (b - a) / 2.6


def gap2(st, q):
    """How far every light is from a point, squared."""
    a, b, e = (float(v) for v in q)
    return np.square(st["x"] - a) + np.square(st["y"] - b) + np.square(st["z"] - e)


def put(rgb, colour, amount):
    """Add a colour where there is any of it."""
    i = np.flatnonzero(amount)
    rgb[i] += (colour * amount[i, None]).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, p = s.ear, st["x"], st["y"], st["p"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(head=1.5, to=1.5, was=1.5, due=9.0, body=0.0, goal=0.0, hoof=9.0, cape=0.0, scene=-1)
    ride = float(np.clip((s.drive - 0.3) / 0.3, 0, 1))
    wild = s.storm > 0.6 and ride > 0.5

    # --- where the head goes ---
    st["tb"] += beats
    st["due"] -= beats
    st["roll"] += beats
    if s.drop:
        st["roll"], st["cape"] = 0.0, 1.0
    if s.scene != st["scene"]:
        st["scene"], st["way"] = s.scene, -st["way"]
    if ear.beat:
        st["tb"], st["hits"] = 0.0, st["hits"] + 1
        st["hoof"], st["hoof_x"] = 0.0, st["body"]
        if ride > 0.5 and not wild:
            st["to"] += 0.5 * st["way"]
            st["due"] = 0.5
    if ear.snap:
        st["cape"] = 1.0
    if h.note:
        st["grin"] = 1.0
    st["hoof"] += beats
    st["cape"] *= np.exp(-beats / 0.45)
    st["grin"] = max(st["grin"] * np.exp(-beats / 0.4), 0.6 * h.level * h.on)
    if wild:
        st["to"] += beats * st["way"] * (0.75 if s.since < 32 or s.scene % 2 else 1.0)
        st["head"] = st["to"]
    else:
        if ride < 0.5:
            st["to"] += beats * 0.10 * st["way"]
        st["head"] += (st["to"] - st["head"]) * (1 - np.exp(-beats / 0.10))
    u = st["head"]
    # The throw goes over the roof first, and so does every other scene of a chorus
    loop = ROOF if wild and (s.since < 8 or s.scene % 2) else FRONT
    heads = [u]
    if wild and (loop is ROOF or s.drops > 1):
        heads.append(u + 2 if loop is ROOF else 3 - u)
    places = [spot(st["ends"], loop, v) for v in heads]

    # --- the body comes after ---
    front = max(places, key=lambda q: q[0][2])[0]
    if wild:
        st["goal"] = float(front[0]) - 0.8 * np.sign(front[0] - st["body"]) * (abs(front[0]) < 1.2)
    elif st["due"] <= 0 or ride < 0.5:
        st["goal"] = float(np.clip(front[0], -1.3, 1.3)) if ride > 0.5 else -0.9 * float(np.sign(front[0]) or 1)
    st["body"] += (st["goal"] - st["body"]) * (1 - np.exp(-beats / (0.12 if ride > 0.5 else 2.5)))
    bx = st["body"]
    st["trees"] += beats * 0.32 * ride * st["way"]

    # --- the moor: hard gaps of violet between black trees, thicker with the bass ---
    gap = (st["far"] + st["trees"]) / 0.72 % 1.0
    wide = 0.25 + 0.15 * ride * (0.4 + 0.6 * ear.rumble)
    pale = (gap < wide) * (0.28 + (0.36 + 0.2 * wild) * ride * (0.5 + 0.5 * ear.rumble)) * alive * st["nearer"]
    put(rgb, c["moor"], pale)

    # --- hoof sparks run out along the ground, in broken clods ---
    if st["hoof"] < 1.1 and ride > 0.2:
        out = np.abs(x - st["hoof_x"])
        reach = 1.9 * min(1.0, st["hoof"] / 0.4)
        clods = (out < reach) * (out > reach - 0.95) * (out / 0.24 % 1.0 < 0.62) * (y < -1.0 + 0.30 * (1 - st["hoof"]))
        put(rgb, c["spark"], clods * ride * alive * np.clip(1.3 - st["hoof"], 0, 1) * 1.2 * st["nearer"])

    # --- the man himself is where the light isn't ---
    off = np.abs(x - bx)
    half = 0.30 + 0.05 * ear.thump * ride
    rgb[off <= half] = 0
    behind = -st["way"] * (x - bx)
    if wild:  # arms out, reaching past the crowd on both sides
        arm = (off > half + 0.10) * (off < half + 0.35 + 0.85 * max(st["cape"], 0.45 * ear.thump)) * (np.abs(y) > 1.0)
    else:
        arm = (behind > half + 0.10) * (behind < half + 0.10 + 1.5 * st["cape"]) * (np.abs(y) > 0.35)
    arm = arm * (0.25 + 1.0 * st["cape"]) * ride * st["nearer"] * (ride if wild else min(1.0, 3 * st["cape"]))
    rgb[arm > 0.1] = 0
    put(rgb, c["cape"], arm * alive)
    edge = np.clip(2 - np.abs(off - half - 0.045) / 0.04, 0, 1)
    put(rgb, c["moon"], edge * alive * (0.45 + 0.55 * ear.thump * ride) * st["nearer"])

    # --- his laugh, left behind it in lumps ---
    rgb *= s.light
    glow = alive * s.hero_light
    look = 0.13 * np.sin(2 * np.pi * st["tb"]) * (st["tb"] < 1) if ride > 0.5 else 0.16 * np.sin(st["roll"] * 0.8)
    size = 0.50 + 0.10 * st["grin"]
    if wild:
        laugh = np.zeros(len(x), np.float32)
        for v in heads:
            sense = st["way"] * (-1 if loop is FRONT and v is not heads[0] else 1)
            for k in range(1, 4):
                q, _ = spot(st["ends"], loop, v - sense * (0.12 + 0.26 * k))
                laugh[gap2(st, q) < (0.24 - 0.03 * k) ** 2] = 1.0 - 0.2 * k
        rgb[laugh > 0] = 0
        put(rgb, c["wax"], laugh * (0.55 + 0.45 * st["grin"]) * glow)
    for q, along in places:
        d = gap2(st, q)
        near = np.flatnonzero(d < (size + 0.10) ** 2)
        rgb[near] = 0  # a dark rim, so it stands clear of everything
        i = near[d[near] < size**2]
        t = (p[i] - q) @ along - look
        eyes = np.abs(np.abs(t) - 0.22) < 0.06
        mouth = np.abs(t) < 0.11 * st["grin"]
        rgb[i] = (c["wax"] * 1.05 + c["bone"] * 0.35 * st["grin"]) * (~eyes & ~mouth)[:, None] * glow
        rgb[i] += c["spark"] * (mouth * 1.2 * glow)[:, None]
