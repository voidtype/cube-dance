"""A flooded attic. Black water has a hard bright skin that slops across the frame, and a cream paper
boat rides it: along the floor in the intro, up a post as the water rises, round the rafters once it's full.
The hero notes are drips. Each one rings out from the boat as a thin shell that only shows where it cuts the frame.
A torch lies lit under the water, and an old trunk and a hoop roll over down there in lamp amber.
First drop: the flood heaves up through the floor and throws the boat into the roof, then the sheet of
water circles like a basin being swirled. Second drop: the house capsizes. The water turns right over,
end over end, with a second boat hanging upside down as the first one's reflection.
A breakdown drains to a still line, the boat and its ripples."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, box, cone, donut, inside, skin, turned

API = 1
SONG = {"title": "Waterlogged", "artist": "Random Movement", "bpm": 173, "seconds": 416}
SWATCHES = {"deep": "#0018A8", "water": "#0070E8", "skin": "#30E0F0", "paper": "#FFE2B0", "lamp": "#FF7A10"}


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    return {"hero": Hero("lead", 330, 1100), "score": Score(fade=False), "at": Place(cube), "p": p,
            "rows": [p @ np.array(v, np.float32) for v in ((3.1, 1.7, 2.2), (-2.4, 2.6, 2.9), (1.3, -3.3, 3.6))],
            "level": -1.1, "tilt": 0.05, "way": 0.6, "roll": 0.0, "boat": 0.3, "flow": 0.0, "drips": [],
            "kick": 0.0, "snap": 0.0, "side": 1.0, "slop": 0.0, "slopv": 0.0, "sheen": 0.0, "last": np.zeros(3)}


def rim(u):
    """A point on the square seen from above, a side for each whole number."""
    side, along = int(u % 4), 2.6 * (u % 1) - 1.3
    return ((along, 1.3), (1.3, -along), (-along, -1.3), (-1.3, along))[side]


def render(f, rgb):
    st, h, c, g, p = f.state, f.state["hero"], f.colour, f.state["at"], f.state["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    go = 0 if f.freeze else -beats if f.reverse else beats
    if f.discontinuity:
        st["drips"].clear()
    alive = min(1.0, 4 * f.energy)
    storm, drive = s.storm if s.drops else 0.0, s.drive
    wild = storm > 0.4
    capsized = wild and s.drops % 2 == 0
    act = s.scene % 4 if s.drops else min(1, s.opened // 32) + max(0, s.opened // 32 - 1) % 4

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the water: how high, how steep, and which way it leans
    still = drive < 0.4
    if still:
        level, tilt = -1.12, 0.04
    elif wild:
        level, tilt = (0.75, 0.0, 0.9, -0.1)[act], (0.45, 0.95, 0.3, 0.8)[act]
    else:
        level, tilt = ((-0.45, 0.2, 0.95, 0.4)[act] if s.drops else (-1.0, -0.55, 0.1, 1.0, 0.45)[act]), (0.12, 0.3, 0.45, 0.22, 0.6)[act]
    if s.drop:
        st["level"], st["slopv"] = -1.7, 0.9
    ease("level", level, 1.1 if s.since < 8 else 7.0)
    ease("tilt", tilt, 5.0)
    if ear.beat:
        st["kick"], st["side"] = 1.0, -st["side"]
        st["slopv"] += 0.30 * st["side"] * drive
    if ear.snap:
        st["snap"] = 1.0
    st["kick"] *= np.exp(-beats / 0.5)
    st["snap"] *= np.exp(-beats / 0.35)
    st["slopv"] += beats * (-2.2 * st["slop"] - 0.7 * st["slopv"])  # it slops back, like a full bath
    st["slop"] = float(np.clip(st["slop"] + beats * st["slopv"], -0.6, 0.6))
    st["way"] += go * TAU / (16 if wild else 48)
    st["flow"] += go * (0.10 + 0.22 * drive)
    if capsized:
        st["roll"] += go * TAU / 32
    else:
        st["roll"] += (np.round(st["roll"] / TAU) * TAU - st["roll"]) * (1 - np.exp(-beats / 4))
    lean = np.arctan(st["tilt"] + 0.6 * st["slop"])
    up = np.array([np.sin(lean) * np.cos(st["way"]), np.cos(lean), np.sin(lean) * np.sin(st["way"])])
    a, b = np.cos(st["roll"]), np.sin(st["roll"])
    up = np.array([a * up[0] - b * up[1], b * up[0] + a * up[1], up[2]], np.float32)
    height = st["level"] * (0.25 if capsized else 1.0)
    q, w = st["rows"], TAU * st["flow"]
    swell = np.sin(q[0] + w)
    deep = height + 0.05 * swell * (0.3 + drive) - p @ up  # metres under the surface
    wet = np.clip(deep * 25, 0, 1)

    # --- light from beneath: broken nets of it, kept thin
    net = np.abs(swell + np.sin(q[1] - 0.8 * w) + np.sin(q[2] + 0.6 * w))
    net = np.clip(1 - net / (0.20 + 0.16 * st["snap"]), 0, 1)
    rgb += c["water"] * (net * wet * alive * (0.35 + 0.55 * st["snap"]) * (0.25 + 0.75 * drive + 0.3 * storm))[:, None]
    rgb += c["deep"] * (wet * np.clip(1 - deep / 0.5, 0, 1) * alive * (0.35 + 0.65 * storm) * drive)[:, None]

    # The torch, lying on the floor and swinging with the current
    torch = act in (1, 3) if s.drops else act in (2, 4)
    if torch and not still:
        turn = 1.1 * np.sin(st["flow"] * 2.4)
        beam = cone(turned(p, yaw=st["flow"] * 2, pitch=turn, at=(0, -1.5, 0)), 0.30)
        glow = inside(beam, 0.03) * wet
        rgb += c["skin"] * (glow * alive * (0.6 + 0.5 * st["kick"]))[:, None]

    # What was stored up here: a trunk and a hoop, rolling over
    if not still and (act == 2 if s.drops else act in (1, 3)) or capsized and act == 0:
        trunk = turned(p, yaw=st["flow"] * 2.1, pitch=st["flow"] * 3.0, roll=0.5, at=(0.35, 0.1 * st["slop"], 0))
        hoop = turned(p, yaw=-st["flow"] * 1.7, pitch=1.0 + st["flow"] * 2.2, at=(-0.2, 0, 0.2))
        both = np.maximum(skin(box(trunk, 1.35, 0.85, 0.95), 0.12), skin(donut(hoop, 1.55, 0.22), 0.10))
        rgb *= (1 - 0.8 * both)[:, None]
        rgb += c["lamp"] * (both * alive * (0.9 + 0.5 * st["kick"]))[:, None]

    # The skin of the water, a hard line, thicker as it's thrown about
    ease("sheen", 0.55 + 0.45 * drive, 2.0)
    line = skin(deep, 0.045 + 0.05 * drive + 0.16 * storm + 0.05 * st["kick"] * drive)
    rgb += c["skin"] * (line * alive * st["sheen"] * (0.55 + 0.45 * st["kick"] * drive))[:, None]
    if s.since < 6:  # the heave: water torn open into two sheets as it comes up through the floor
        torn = np.exp(-s.since / 2.0)
        second = skin(deep + 0.55 * (1 + s.since), 0.16)
        rgb += (c["paper"] * line[:, None] + c["water"] * second[:, None]) * (1.1 * torn)

    # --- the hero: the paper boat and its drips. Everything makes way.
    rgb *= 1 - 0.45 * h.shine * (0.5 + 0.5 * (not wild))
    boats = []
    x, z = rim(st["boat"])
    top = (height - up[0] * x - up[2] * z) / (up[1] if abs(up[1]) > 0.25 else 0.25)
    y = float(np.clip(top, -1.25, 1.25))
    aground = abs(y) > 1.0  # there are only rails to sail on at the floor and the rafters
    if aground:
        st["boat"] += go * (0.25 if wild else 0.07)
    else:
        near = np.round(st["boat"])  # so between them it climbs a post
        st["boat"] += (near - st["boat"]) * (1 - np.exp(-beats / 0.8))
    want = np.array([x, y, z])
    st["last"] += (want - st["last"]) * (1 - np.exp(-beats / 0.35))
    boats.append(st["last"])
    if capsized:
        boats.append(-st["last"])
    if h.note and alive > 0.3:
        st["drips"] = st["drips"][-2:] + [[0.0, st["last"].astype(np.float32).copy(), 0.6 + 0.4 * h.level]]
    for drip in st["drips"]:
        drip[0] += beats
    st["drips"] = [d for d in st["drips"] if d[0] < 5]
    for age, at, loud in st["drips"]:
        far = np.sqrt(np.square(p - at).sum(axis=1))
        ring = skin(far - 0.35 - 0.85 * age, 0.09 + 0.04 * storm) + 0.5 * skin(far - 0.05 - 0.85 * age, 0.04) * (age > 0.4)
        tone = c["skin"] + (c["paper"] - c["skin"]) * np.exp(-age)
        rgb += tone * (ring * loud * (1 - age / 5) * 1.1)[:, None]
    for at in boats:
        off = np.abs(p - at.astype(np.float32))
        hull = np.clip(1.5 - np.maximum(off[:, 0], np.maximum(off[:, 1], off[:, 2])) / (0.27 + 0.10 * h.shine), 0, 1)
        hull = (hull > 0.5) * hull
        rgb *= (1 - 0.95 * (hull > 0))[:, None]
        rgb += c["paper"] * (hull * max(alive, 0.12) * (0.65 + 0.55 * h.shine))[:, None]
