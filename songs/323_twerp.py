"""A small pest and something very big and slow. One lime dot hides in a corner; when the lead sounds it darts along
the frame, pokes a huge maroon slab that stands across the cube, and is gone behind another post before the slab has
finished flinching. The slab only turns, a little sour, and shudders with the bass.

At the drop it finally swings, one and a quarter turns at once, misses, and wedges itself across a corner, where it
strains on every kick while the dot runs laps with a long tail. Then it comes loose and chases the dot round like a
revolving door, always one step late, and then tries to squash it flat between ceiling and floor while the dot nips up
the posts. The record has three makers, so from the second drop there are three pests."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Twerp", "artist": "Waeys/Bensley/Hoax", "bpm": 175, "seconds": 219}
SWATCHES = {"slab": "#a80028", "sore": "#ff3a4c", "pest": "#8cff00", "second": "#00ffb0", "third": "#fff000"}
PESTS = ("pest", "second", "third")
TURN = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], np.float32) * 1.15  # x, z of the corners in walking order


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    samples = np.arange(0, 4, 0.04)
    return {"hero": Hero("lead", 290, 1300), "score": Score(), "xyz": xyz, "samples": samples,
            "tails": np.zeros((3, cube.n), np.float32),
            "dots": [[0.0, -1.0], [2.0, -1.0], [3.0, 1.0]],  # how far round, how high
            "goal": [0.0, -1.0], "mood": "hide", "nook": 0, "yaw": 0.5, "off": 0.0, "speed": 0.0, "sore": 0.0,
            "from": 0.5, "clock": 0.0, "count": 0, "level": 1.0, "normal": np.array([1.0, 0.0, 0.0]), "half": 0.2,
            "blade": 0.5}


def spot(u, y):
    k = int(np.floor(u)) % 4
    part = u - np.floor(u)
    x, z = TURN[k] + (TURN[(k + 1) % 4] - TURN[k]) * part
    return np.array([x, 1.15 * y, z], np.float32)


def run(dot, u, y, budget, way=0):
    """Move a dot along the frame: posts only at the corners. Gives the places it went through."""
    seen = [spot(*dot)]
    for _ in range(6):
        if budget <= 1e-4:
            break
        if abs(dot[1] - y) > 1e-3:
            corner = np.ceil(dot[0] - 1e-4) if way > 0 else np.round(dot[0])
            gap = corner - dot[0]
            if abs(gap) > 1e-3:
                step = np.clip(gap, -budget, budget)
                dot[0] = corner if abs(step) >= abs(gap) - 1e-6 else dot[0] + step
                budget -= abs(step)
            else:
                step = np.clip(y - dot[1], -2 * budget, 2 * budget)
                dot[1] = float(np.clip(dot[1] + step, -1, 1))
                budget -= abs(step) / 2
        else:
            gap = budget if way > 0 else (u - dot[0] + 2) % 4 - 2
            step = np.clip(gap, -budget, budget)
            if abs(step) < 1e-4:
                break
            edge = np.floor(dot[0] + 1e-4) + 1 - dot[0] if step > 0 else np.ceil(dot[0] - 1e-4) - 1 - dot[0]
            step = np.clip(step, -abs(edge), abs(edge))
            dot[0] += step
            budget -= abs(step)
        seen.append(spot(*dot))
    dot[0] %= 4
    return seen


def streak(xyz, seen, size):
    """Everything within reach of the way it just went."""
    best = np.full(len(xyz), 9.0, np.float32)
    for a, b in zip(seen[:-1] or seen, seen[1:] or seen):
        v = b - a
        k = int(np.abs(v).argmax())  # every step is along one axis
        q = xyz - a
        if abs(v[k]) > 1e-5:
            t = np.clip(q[:, k] / v[k], 0, 1)
            q[:, k] -= t * v[k]
        np.minimum(best, np.einsum("ij,ij->i", q, q), out=best)
    return np.clip((size - np.sqrt(best)) * 20, 0, 1)


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    st["clock"] += beats
    now = st["clock"]
    raging = s.storm > 0.5 and s.drops > 0
    act = s.scene % 3 if raging else -1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["tails"][:] = 0
        st["off"] = st["speed"] = st["sore"] = 0.0
    if s.drop:
        st["from"], st["sore"], st["count"], st["half"] = st["yaw"], 1.0, 0, 0.62
    if ear.beat:
        st["count"] += 1
    dot, half = st["dots"][0], 0.2

    # --- where the slab wants to be
    flat = np.array([np.cos(st["yaw"]), 0.0, np.sin(st["yaw"])])
    middle, haste = 0.0, 0.5
    if act == -1:
        st["yaw"] += beats * 0.022
        aim, haste = flat, 0.6
    elif act == 0:
        if s.since < 4:  # the swing: slow to start, then all of it at once
            p = s.since / 4
            st["yaw"] = st["from"] + 2.5 * np.pi * p * p * (3 - 2 * p)
            aim, haste, half = np.array([np.cos(st["yaw"]), 0.0, np.sin(st["yaw"])]), 0.02, 0.62
            st["sore"] = 1.0  # red hot for as long as it swings
        else:
            side = -1.0 if s.drops >= 2 else 1.0
            aim, middle, haste, half = np.array([side, side, 1.0]) / np.sqrt(3), 1.16, 0.25, 0.56
    elif act == 1:
        goal = -0.25 * np.pi * st["count"]  # an eighth of a turn on every beat
        st["blade"] += ((goal - st["blade"] + np.pi) % (2 * np.pi) - np.pi) * (1 - np.exp(-beats / 0.16))
        st["yaw"] = st["blade"] + np.pi / 2
        aim, haste, half = np.array([np.cos(st["yaw"]), 0.0, np.sin(st["yaw"])]), 0.02 if s.since > 34 else 0.2, 0.42
    else:
        bar = st["count"] % 4
        down = bar in (0, 1)
        st["level"] += ((-1.12 if down else 1.12) - st["level"]) * (1 - np.exp(-beats / (0.13 if down else 0.6)))
        aim, middle, haste, half = np.array([0.0, 1.0, 0.0]), st["level"], 0.2, 0.26
    ease = 1 - np.exp(-beats / haste)
    normal = st["normal"] + (aim - st["normal"]) * ease
    normal /= max(1e-3, np.sqrt((normal ** 2).sum()))
    st["normal"] = normal
    st["half"] += (half - st["half"]) * (1 - np.exp(-beats / 0.3))
    # it flinches from a poke and is pulled back
    st["speed"] += (-st["off"] * 5.0 - st["speed"] * 2.2) * min(beats, 0.2)
    st["off"] = float(np.clip(st["off"] + st["speed"] * min(beats, 0.2), -0.5, 0.5))
    st["sore"] *= np.exp(-beats / 0.8)
    place = st.setdefault("middle", 0.0)
    st["middle"] = place = place + (middle - place) * (ease if act != 2 else max(ease, 1 - np.exp(-beats / 0.1)))

    # --- the pest
    tail = 0.25
    if act == -1:
        if h.note and st["mood"] == "hide":
            ring = st["samples"]
            k = np.floor(ring).astype(int) % 4
            at = TURN[k] + (TURN[(k + 1) % 4] - TURN[k]) * (ring % 1)[:, None]
            gap = np.abs(np.abs(at @ normal[[0, 2]] - place - st["off"]) - st["half"])
            far = np.abs((ring - dot[0] + 2) % 4 - 2)
            st["goal"] = [float(ring[(gap + 0.12 * far).argmin()]), dot[1]]
            st["mood"] = "poke"
        seen = run(dot, *st["goal"], beats * 2.6)
        if abs((dot[0] - st["goal"][0] + 2) % 4 - 2) < 0.02 and abs(dot[1] - st["goal"][1]) < 0.02:
            if st["mood"] == "poke":
                side = np.sign(float(spot(*dot) @ normal) - place - st["off"]) or 1.0
                st["speed"] -= 1.3 * side
                st["sore"] = 1.0
                st["nook"] = (int(round(dot[0])) + 1 + st["nook"] % 2) % 4
                st["goal"] = [float(st["nook"]), -dot[1] if st["nook"] % 2 else dot[1]]
                st["mood"] = "flee"
            elif st["mood"] == "flee":
                st["mood"] = "hide"
        paths, tail = [seen], 0.3
        bright = 0.45 + 0.2 * np.sin(now * 1.6) if st["mood"] == "hide" else 1.0
        size = 0.27 if st["mood"] == "hide" else 0.36
    else:
        st["mood"], st["goal"] = "hide", [float(round(dot[0])) % 4, dot[1]]
        bright, size, paths = 1.0, 0.36, []
        for i in range(3 if s.drops >= 2 else 1):
            d = st["dots"][i]
            if act == 0:
                high = 1.0 if (st["count"] // 4 + i) % 2 else -1.0
                paths.append(run(d, 0, high, beats * (1.0 + 0.5 * h.level), 1))
                tail = 0.55
            elif act == 1:  # one step ahead of the blade
                ahead = 0.5 - st["blade"] / (np.pi / 2) + 0.62 + 2.0 * (i == 1)
                paths.append(run(d, ahead % 4, (-1.0, -1.0, 1.0)[i], beats * 3.2))
                tail = 0.4
            else:  # up the post as the slab comes down, and a new post for every try
                out = st["count"] // 4 + i
                paths.append(run(d, float(out % 4), 1.0 if st["count"] % 4 in (0, 1) else -1.0, beats * 2.4))
                tail = 0.4

    # --- draw the slab: a dull body with a sore edge
    d = np.abs(xyz @ normal.astype(np.float32) - np.float32(place + st["off"])) - st["half"]
    body = np.clip(-d * 25, 0, 1)
    rim = np.clip(1.4 - np.abs(d + 0.05) * 22, 0, 1)
    strain = ear.thump * (0.55 if raging else 0.25)
    rgb += (body * ((0.45 if raging else 0.3) + strain + 0.4 * st["sore"]) * alive)[:, None] * c["slab"]
    rgb += (rim * (0.12 + 0.85 * max(st["sore"], 0.6 * ear.thump * raging)) * alive)[:, None] * c["sore"]
    rgb *= s.light

    # --- and the pest over everything
    tails = st["tails"]
    tails *= np.exp(-beats / tail)
    for i in range(3):
        if i < len(paths):
            head = streak(xyz, paths[i], size)
            np.maximum(tails[i], head, out=tails[i])
        elif tails[i].max() < 0.02:
            continue
        shown = np.clip(tails[i] * 1.15 - 0.15, 0, 1)
        rgb *= 1 - 0.9 * shown[:, None]
        rgb += (shown * bright * s.hero_light)[:, None] * c[PESTS[i]]
