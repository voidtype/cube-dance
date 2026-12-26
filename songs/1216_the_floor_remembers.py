"""The floor remembers. A black, well mopped ballroom, and a woman in one long satin line of champagne strolls round the
front of it, brighter when she sings, with an atomiser: puff on every clap. Wherever the mist lands a cold blue glow
comes up, soles and heels, and each kick treads another pair into it. The drop sprays the lot: a ring of mist runs out from
the middle, every print comes up at once, and two sets of bright blue footprints dance the whole number again, mirrored, with
nobody in them. After eight bars one set stops dead in the middle of the bottom edge, and the other keeps dancing round it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Murder On The Dancefloor", "artist": "Sophie Ellis-Bextor", "bpm": 117.29, "seconds": 230}
SWATCHES = {"satin": "#ffb050", "sheen": "#fff3dc", "glow": "#0a5cff", "fresh": "#a8ecff", "mist": "#9fb4e8"}
ROUTINE = (1, 1, -1, 2, 1, -1, 1, 0, 1, 1, 2, -1, -1, 2, 1, 0)  # quarters of an edge, one step a beat


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    big = np.maximum(np.abs(x), np.abs(y)) + 1e-6
    a, b = x / big, y / big  # clockwise round the front from the top left corner, one a side
    p = np.where(b >= 0.9999, 0.5 + a / 2, np.where(a >= 0.9999, 1.5 - b / 2, np.where(b <= -0.9999, 2.5 - a / 2, 3.5 + b / 2)))
    flat = np.stack((x, y, z), 1)
    along = flat[np.arange(cube.n), np.abs(flat).argmin(axis=1)]
    v = np.clip((along + 1) * 2, 0, 3.999) % 1.0
    sole, heel = (v > 0.06) & (v < 0.58), (v > 0.70) & (v < 0.92)
    front = z > 0.74
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "p": p.astype(np.float32), "front": front,
            "near": z > -0.25, "print": (sole | heel).astype(np.float32), "cell": (p * 4).astype(int) % 16,
            "deep": np.clip(0.55 + 0.45 * z, 0.15, 1).astype(np.float32),
            "far": np.sqrt(x**2 + y**2 + (z - 1) ** 2).astype(np.float32),
            "mem": np.zeros(cube.n, np.float32), "head": 0.6, "puffs": [], "tread": 0.0, "side": 0, "spray": 9.0,
            "one": 13, "two": 10, "steps": [], "n": 0, "swing": 0.0}


def _there(p):
    """Where on the front square p is, from -1 to 1."""
    p %= 4
    k = 2 * (p % 1) - 1
    return ((k, 1), (1, -k), (-k, -1), (-1, k))[int(p)]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, p, front, mark = s.ear, st["p"], st["front"], st["print"]
    beats = min(f.dt / s.span, 0.3)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["mem"][:] = 0
        st["puffs"], st["steps"], st["spray"] = [], [], 9.0
    dance = s.drops > 0 and s.storm > 0.75
    hold = float(np.clip(s.togo / 8, 0.12, 1)) if s.togo < 8 else 1.0  # the lights go down before the spray

    # --- the mist and what it finds ---
    st["head"] = (st["head"] + beats * (0.16 + 0.14 * s.drive)) % 4
    if s.drop:
        st["spray"], st["n"], st["one"], st["two"], st["steps"] = 0.0, 0, 13, 10, []
    st["spray"] = min(99.0, st["spray"] + beats)
    if ear.snap and not dance:
        st["puffs"] = st["puffs"][-2:] + [[0.0, *_there(st["head"] + f.cube.rng.uniform(-0.1, 0.5))]]
    st["mem"] *= np.exp(-beats / ((60.0 if dance else 11.0) if hold == 1 else 5.0))
    keep = []
    for puff in st["puffs"]:
        puff[0] += beats
        if puff[0] > 1.6:
            continue
        keep.append(puff)
        gap = np.sqrt((g.x - puff[1]) ** 2 + (g.y - puff[2]) ** 2 + (g.z - 1) ** 2)
        cloud = np.clip((0.15 + 0.55 * puff[0] - gap) * 8, 0, 1)
        np.maximum(st["mem"], cloud * mark, out=st["mem"])
        rgb += c["mist"] * (cloud * (1 - puff[0] / 1.6) ** 2 * 0.6 * alive * hold)[:, None]
    st["puffs"] = keep
    if st["spray"] < 3:  # the drop: a wall of mist runs out from the middle of the front
        ring = 0.7 + 1.3 * st["spray"]
        np.maximum(st["mem"], (st["far"] < ring) * mark, out=st["mem"])
        rgb += c["mist"] * (np.clip(2 - np.abs(st["far"] - ring) / 0.06, 0, 1) * (1 - st["spray"] / 3) * alive)[:, None]

    # --- a pair of feet on every kick ---
    st["tread"] *= np.exp(-beats / 0.6)
    if ear.kick:
        st["tread"] = 1.0
        st["side"] ^= 1
    foot = st["cell"] % 2 == st["side"]
    lift = np.where(foot, 0.45 + 0.55 * st["tread"], 0.45)
    rgb += c["glow"] * (st["mem"] * lift * st["deep"] * (0.45 if dance else 0.95) * alive * hold)[:, None]

    if dance:
        # --- two sets of footprints, nobody in them ---
        if ear.beat or s.drop:
            hop = ROUTINE[st["n"] % 16]
            dead = st["n"] >= 32
            st["n"] += 1
            st["one"] = (st["one"] + hop) % 16
            st["two"] = 10 if dead else (st["two"] - hop) % 16
            st["steps"] = st["steps"][-7:] + [[st["one"], 0.0]] + ([] if dead else [[st["two"], 0.0]])
        shown = np.zeros(16, np.float32)
        for step in st["steps"]:
            step[1] += beats
            shown[step[0]] = max(shown[step[0]], np.exp(-max(0.0, step[1] - 0.8) / 1.0))
        feet = shown[st["cell"]] * front
        rgb += c["fresh"] * (feet * (0.12 + 0.88 * mark) * (0.8 + 0.2 * st["tread"]) * alive)[:, None]
        if st["n"] > 32:  # the one that stopped, dead still
            body = front & ((st["cell"] == 9) | (st["cell"] == 10))
            rgb[body] = c["sheen"] * (0.95 * mark[body] * alive)[:, None]
        # her voice is all that's left of her, a slip of satin along the top
        slip = front & (g.y > 0.74) & (np.abs(g.x) < 0.08 + 0.45 * h.level)
        rgb[slip] = c["satin"] * (h.shine * (0.45 + 0.55 * h.level) * alive)
    rgb *= s.light

    if not dance:
        # --- her ---
        st["swing"] += beats * 0.25
        lag = (st["head"] - p) % 4
        long = (0.75 + 0.45 * s.drive + 0.35 * h.level) * (0.4 + 0.6 * hold)
        cloth = np.clip((long - lag) * 6, 0, 1) * np.where(front, 1.0, 0.45) * st["near"]
        fold = 0.55 + 0.45 * np.sin(9 * lag - 6.283 * st["swing"] + 2.5 * g.z)
        lit = (0.28 + 0.72 * h.level) * alive * s.hero_light * (0.4 + 0.6 * hold)
        rgb *= (1 - 0.85 * cloth)[:, None]
        rgb += c["satin"] * (cloth * (0.35 + 0.65 * fold) * lit)[:, None]
        tip = np.clip((0.10 - lag) * 20, 0, 1) * front
        rgb += c["sheen"] * (tip * (0.5 + 0.5 * h.level) * alive * s.hero_light * hold)[:, None]
