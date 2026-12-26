"""The moon caught in a bucket. A white disc lies on black water in the bottom square of the cube, and
every drum stroke smashes it to slivers that wobble about and find each other again. Handclaps go round
the worn clay rim above it in ochre, one block a clap. The voice warms the moon from bone to cream.

A breakdown lets the water go still, so the disc is whole and drifts. The drop throws the water up the
posts, and the moon goes up with it and hangs from the top square, whole and dripping, while the rim
turns over and the claps ring the floor. Then a shadow eats it to a crescent, then it swings like a
bucket being carried. From the second drop it has its broken twin in the water below as well.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Toto La Momposina, Jude & Frank-La Luna feat. Toto La Momposina", "artist": "", "bpm": 125.0, "seconds": 419}
SWATCHES = {"moon": "#eef2ff", "cream": "#ffd9a0", "clay": "#a8381a", "ochre": "#ff9a14", "water": "#0b4a78", "spray": "#5cc8ff"}


def setup(cube):
    g = Place(cube)
    p = np.array(cube.xyz, np.float32)
    top, floor = p[:, 1] > 1.12, p[:, 1] < -1.12
    worn = 0.5 + 0.5 * np.sin(9 * p[:, 0] + 2.1 * np.sin(5 * p[:, 2])) * np.sin(7 * p[:, 2] + 1.3 * p[:, 0])
    return {"voice": Hero("voice", 300, 1300), "score": Score(), "p": p.T.copy(),
            "posts": [g.post & (g.quarter == k) for k in range(4)], "around": g.around.astype(np.float32),
            "lane": g.lane.astype(np.float32), "foam": np.where(g.grain > 0.6, 1.0, 0.45).astype(np.float32),
            "low": p[:, 1] < -0.75, "ripple": 3.3 * p[:, 0] + 4.1 * p[:, 2], "top": top, "floor": floor,
            "worn": ((worn > 0.45) * (0.5 + 0.5 * g.grain)).astype(np.float32), "slant": 6.1 * p[:, 0] - 7.7 * p[:, 2] + 5.0 * p[:, 1],
            "shake": 0.0, "slop": 0.0, "high": 0.0, "drift": 0.0, "clap": 0, "claps": [], "rings": [], "swing": 0.0,
            "gap": 9.0, "warm": 0.0, "drip": 0.0}


def far(q, x, y, z):
    """Metres from every light to a point."""
    dx, dy, dz = q[0] - np.float32(x), q[1] - np.float32(y), q[2] - np.float32(z)
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def moon(q, at, r, shake, slop, slant):
    """A disc with a hard rim. Shaken, it spreads out and falls into slivers."""
    d = far(q, *at)
    whole = np.clip((r * (1 + 0.55 * shake) - d) * 22, 0, 1)
    if shake > 0.03:
        cut = np.sin(slant + 1.5 * np.sin(slop) + 3.0 * shake * np.sin(1.7 * slop + 2.2 * d))
        whole = whole * np.clip((cut + 1.05 - 1.75 * shake) * 5, 0, 1)
    return whole, d


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, p, y = st["voice"], st["p"], st["p"][1]
    spray, ochre = np.zeros(len(rgb), np.float32), np.zeros(len(rgb), np.float32)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["claps"].clear(), st["rings"].clear()
        st.update(shake=0.0, high=0.0)

    up = s.storm > 0.6 and s.drops > 0 and s.drive > 0.3 or s.since < 24
    st["high"] += ((1.0 if up else 0.0) - st["high"]) * (1 - np.exp(-beats / (0.55 if up else 5.0)))
    high = st["high"]
    stroke = ear.beat or ear.kick and st["shake"] < 0.35
    if stroke and alive > 0.1:
        st["shake"] = 1.0 if s.drive > 0.4 else 0.6
        st["rings"] = st["rings"][-2:] + [0.0]
    st["shake"] *= np.exp(-beats / 0.42)
    st["slop"] += beats * (2.0 + 5.0 * st["shake"])
    st["drift"] += beats / 32
    st["swing"] += beats / 8
    st["drip"] += beats
    st["warm"] += (h.level * h.shine - st["warm"]) * (1 - np.exp(-dt / 0.15))
    st["gap"] += beats
    if ear.snap and st["gap"] > 0.45 and alive > 0.1:
        st["gap"] = 0.0
        st["clap"] += 3
        st["claps"] = st["claps"][-3:] + [[0.0, st["clap"] % 8]]

    scene = s.scene % 3 if s.drops else 0
    turn = TAU * st["drift"]

    # --- the clay rim, and the claps going round it. It turns over when the moon goes up
    rim = st["floor"] if high > 0.5 else st["top"]
    rgb += c["clay"] * (rim * st["worn"] * (0.16 + 0.10 * ear.rumble) * alive)[:, None]
    for one in st["claps"]:
        one[0] += beats
        glow = np.exp(-one[0] / 0.55)
        if glow > 0.04:
            away = np.abs((st["around"] - (one[1] + 0.5) / 8 + 0.5) % 1.0 - 0.5)
            ochre += rim * (away < 0.055) * np.float32(glow * 0.95 * alive)

    # --- the water: black, with a ring running out from each stroke
    low = st["low"]
    glint = np.sin(st["slant"] * 1.3 + 1.1 * st["slop"]) * np.sin(st["ripple"] - np.float32(0.8 * st["slop"]))
    rgb += c["water"] * (low * np.clip(glint * 3 - 1.5, 0, 1) * 0.5 * alive * (1 - 0.6 * high))[:, None]
    lie = 0.85 * (1 - high) + 0.12 * high
    cx, cz = lie * np.cos(turn), lie * np.sin(turn)
    reach = far(p, cx, -1.3, cz)
    for i, age in enumerate(st["rings"]):
        st["rings"][i] = age = age + beats
        if age < 1.6:
            spray += low * (np.abs(reach - 0.9 - 2.2 * age) < 0.07) * np.float32((1 - age / 1.6) * 0.7 * alive)

    # --- the drop throws the water up the posts, and it falls back in ropes
    if s.since < 7:
        t = s.since
        speed = 2.0 + 1.6 * st["lane"]
        head = -1.3 + speed * (t + 0.25) - 0.42 * (t + 0.25) ** 2
        rope = (y < head) & (y > head - 0.7 - 0.5 * st["lane"]) & ~st["top"]
        spray += rope * st["foam"] * np.float32(min(1.0, (7 - t) / 3))

    # --- drips off the hanging moon, one on each post in turn
    if high > 0.5:
        for k in range(4):
            fall = (st["drip"] + k * 1.0) % 4.0
            foot = 1.25 - 0.32 * fall * fall
            drop = st["posts"][k] & (y > foot) & (y < foot + 0.16 + 0.12 * fall)
            spray += drop * np.float32(high * 0.95 * alive)
    rgb += np.stack((spray, ochre), 1) @ np.stack((c["spray"], c["ochre"]))
    rgb *= s.light

    # --- the moon
    at, r = [cx, -1.3 + 2.6 * high, cz], 1.15 + 0.36 * high + 0.12 * np.sin(np.pi * high)
    shake = st["shake"] * (1 - high) if s.drive > 0.2 or high < 0.5 else 0.0
    if scene == 2 and high > 0.9:  # carried, swinging from side to side
        a = 1.05 * np.sin(TAU * st["swing"] / 2)
        at = [1.45 * np.sin(a) * 0.8, 1.45 * np.cos(a), 1.45 * np.sin(a) * 0.6]
        r = 1.42
    disc, _ = moon(p, at, r, shake, st["slop"], st["slant"])
    if scene == 1 and high > 0.9:  # the shadow crossing it
        go = 1.9 * np.sin(TAU * st["swing"] / 4)
        disc = disc * np.clip((far(p, go * 0.8, 1.3, go * 0.6) - 1.42) * 20, 0, 1)
    tone = c["moon"] + (c["cream"] - c["moon"]) * min(1.0, 1.2 * st["warm"])
    glow = (0.72 + 0.28 * max(st["warm"], ear.thump * high)) * alive * s.hero_light
    rgb *= (1 - 0.85 * disc)[:, None]
    rgb += tone * (disc * glow)[:, None]
    if s.drops >= 2 and high > 0.5:  # and its twin in the water
        twin, _ = moon(p, [-at[0], -at[1], -at[2]], 1.45, st["shake"], st["slop"], st["slant"])
        rgb *= (1 - 0.7 * twin)[:, None]
        rgb += c["spray"] * (twin * 0.6 * glow * high)[:, None]
