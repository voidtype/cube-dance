"""A string vest pulled over the frame: big gold diamonds of net, hauled down a notch by every kick and sagging after it.
Each MC shout tears one hole in the front, black with a green rim, that closes up again. The drop rips the vest from
top to bottom down the middle of the front, the two halves lash apart and red shows through the tear on the kick.
Later stretches haul the halves past each other, pull the net into giant patches, or leave only flying rags.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ragga Bomb (with Ragga Twins) - Skrillex & Zomboy Remix", "artist": "Skrillex, Ragga Twins, Zomboy",
        "bpm": 100.0, "seconds": 230}
SWATCHES = {"gold": "#ffb000", "green": "#00f04a", "red": "#ff1410", "white": "#fff2c8"}
# Where a shout can land, all on the front face: x, y in metres
SPOTS = np.array([(-1.3, 0.55), (1.3, -0.45), (-0.45, 1.3), (1.3, 0.75), (-1.3, -0.6), (0.5, 1.3), (-0.5, -1.3), (0.6, -1.3)])


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, back = z >= np.abs(x), -z > np.abs(x)
    # How far round from the middle of the front, the same to left and right: 1 at the front posts, 4 behind
    m = np.where(front, np.abs(x), np.where(back, 4 - np.abs(x), 2 - z)).astype(np.float32)
    near = np.flatnonzero(z > 0.6)
    return {"hero": Hero("voice", 260, 1500), "score": Score(), "m": m, "y": y.astype(np.float32),
            "side": np.where(x < 0, -1.0, 1.0).astype(np.float32), "near": near, "fx": cube.xyz[near, 0].astype(np.float32),
            "fy": cube.xyz[near, 1].astype(np.float32),
            "low": ((1 - y) / 2).astype(np.float32), 
            "holes": [], "spot": 0, "wait": 0.0, "pull": 0.0, "goal": 0.0, "sag": 0.0, "speed": 0.0, "spin": 0.0,
            "lash": 0.0, "kick": 0.0, "snap": 0.0, "patch": 0, "open": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["holes"].clear()
        st["open"] = st["sag"] = st["speed"] = 0.0
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    hard = max(storm, drive * 0.8)
    build = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.since > 4 else 0.0

    # What the drums do to the cloth
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.30)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.25)
    if ear.kick:
        st["goal"] += 0.5
        st["speed"] += 1.6 + 1.6 * storm
    if ear.snap:
        st["patch"] += 1
    st["goal"] += beats * (0.10 + 0.25 * drive)
    st["pull"] += (st["goal"] - st["pull"]) * (1 - np.exp(-beats / 0.12))
    for _ in range(2):  # a springy cloth
        step = min(beats, 0.2) / 2
        st["speed"] += (-60 * st["sag"] - 5 * st["speed"]) * step
        st["sag"] += st["speed"] * step
    st["spin"] += beats * (0.25 + 0.6 * ear.rumble) * hard
    st["lash"] += beats * (0.5 + 0.5 * storm)

    act = (s.scene + (s.drops - 1) * 2) % 4 if storm > 0.4 and s.drops else -1
    if s.drops and s.since < 24:
        act = 0
    m, y, low = st["m"], st["y"], st["low"]
    swing = float(np.sin(np.pi * st["lash"]))

    # The tear: it runs from top to bottom in one beat, then flaps
    want = {0: 0.62 + 0.25 * swing + 0.12 * st["kick"], 1: 0.18, 2: 0.0, 3: 0.32 + 0.2 * swing}.get(act, 0.0)
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / (0.12 if storm > 0.4 else 1.0)))
    ripped = np.clip((min(s.since, 9.0) * 2.4 - (1 - y)) * 4, 0, 1) if s.drops else 0.0
    tear = st["open"] * ripped * (0.75 + 0.6 * low * (1 + 0.4 * swing))
    cloth = m - tear

    # Bend it: it hangs lowest between the posts, and loose rags whip sideways
    hang = np.cos(np.pi * np.minimum(m, 4) / 2) * (0.16 * st["sag"] + 0.10 * (1 - hard))
    u, v = cloth, y + hang + 0.5 * st["pull"]
    cell, width = 1.0, 0.095 + 0.035 * hard + 0.045 * st["kick"] * drive
    if act == 1:
        u = u + st["side"] * st["spin"]
        width = 0.14
    elif act == 2:
        cell, width = 1.5, 0.07
    elif act == 3:
        u = u + 0.45 * low * np.sin(2 * np.pi * (st["lash"] + 0.4 * y))
        width = 0.22
    width *= 1 - 0.55 * build
    a, b = (u + v) / cell, (u - v) / cell
    ia, ib = np.floor(a), np.floor(b)
    da, db = np.abs(a - ia - 0.5), np.abs(b - ib - 0.5)
    ta = np.clip((width - da) * 14, 0, 1)
    tb = np.clip((width - db) * 14, 0, 1) * (act != 3)
    net = np.maximum(ta, tb)
    knot = ta * tb
    on_cloth = np.clip(cloth * 18 + 0.5, 0, 1)

    # The vest is pulled on over the front first, then round the sides
    reach = 1.12 + 0.05 * min(s.opened, 60) if act not in (0, 3) else 2.3
    reach = 5.0 if act == 1 else min(reach, 3.0)
    on_cloth = on_cloth * np.clip((reach - m) * 10, 0, 1)
    if hard < 0.5 and s.drops:  # hung out to dry: only the front of it catches the light
        on_cloth = on_cloth * np.clip(1.25 - 0.35 * m, 0.15, 1)

    glow = (0.34 + 0.32 * hard + 0.30 * st["kick"] * drive) * (1 - 0.6 * build)
    gold, white, red, green = ink = np.zeros((4, len(m)), np.float32)
    gold += net * on_cloth * glow
    white += knot * on_cloth * (0.25 + 0.6 * st["snap"]) * hard * (1 - build)
    # Whole diamonds light with the bass, and change places on the snare
    pick = (ia + 2 * ib + st["patch"]) % (4 if act == 2 else 7)
    solid = (1 - net) * on_cloth * ear.rumble * hard * (1 - build)
    amount = 0.75 if act == 2 else 0.42
    red += (pick == 0) * solid * amount
    green += (pick == 1) * solid * amount * (0.8 if act in (1, 2) else 0.35)
    # Bare skin in the tear on each kick, and its frayed edge
    if s.drops and st["open"] > 0.04:
        gap = np.clip(-cloth * 18 - 0.5, 0, 1) * ripped
        red += gap * st["kick"] * drive
        edge = np.clip(1.4 - np.abs(cloth) / 0.07, 0, 1) * ripped
        white += edge * (0.35 + 0.65 * hard)
    if s.since < 1.2:
        line = np.clip(1.5 - np.abs((1 - y) - s.since * 2.4) / 0.14, 0, 1) * (m < 1.6)
        white += line * (1.2 - s.since)
    rgb += ink.T @ np.stack([c[k] for k in ("gold", "white", "red", "green")])
    rgb *= s.light

    # The shouts tear holes
    st["wait"] -= beats
    if h.note and st["wait"] < 0:
        st["wait"] = 0.7
        st["spot"] = (st["spot"] + 3) % len(SPOTS)
        st["holes"] = st["holes"][-3:] + [[0.0, st["spot"], 0.62 + 0.3 * h.pitch]]
    near = st["near"]
    cut, rims = np.ones(len(near), np.float32), np.zeros(len(near), np.float32)
    for hole in st["holes"]:
        hole[0] += beats
        age = hole[0]
        r = hole[2] * min(1.0, age / 0.18) * float(np.clip((3.4 - age) / 1.6, 0, 1))
        if r < 0.05:
            continue
        x0, y0 = SPOTS[hole[1]]
        d = np.sqrt(np.square(st["fx"] - x0) + np.square(st["fy"] - y0)) - r
        rim = np.clip(1.8 - np.abs(d) / 0.075, 0, 1)
        shine = (0.45 + 0.75 * np.exp(-age / 0.5)) * max(s.hero_light, 0.0) * (1 - 0.4 * build)
        cut *= 1 - np.clip(0.5 - d * 14, 0, 1)
        rims = np.maximum(rims * np.clip(0.5 + d * 14, 0, 1), rim * shine)
    if st["holes"]:
        rgb[near] = rgb[near] * cut[:, None] + c["green"] * rims[:, None]
    st["holes"] = [one for one in st["holes"] if one[0] < 3.4]
    rgb *= alive
