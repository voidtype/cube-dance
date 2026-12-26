"""A night watchman does the rounds of a factory block. One torch-yellow dot walks the bottom edges, stops at each
corner and turns his key, and the small red clock face there sweeps round to green. By the time he's been
half way round again it has run out. Each lap is brisker, and the bass makes him flick his torch along the wall ahead.
The drop is a break-in: every clock flips to red and he sprints up a post, over the roof and down the other side, his
beam slashing from corner to corner. Then he stands on the roof and sweeps, and then the locks are tried
one by one. The second time there's somebody to chase, a cold blue dot, and he gains on it bar by bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Run the Block", "artist": "Document One", "bpm": 174, "seconds": 245}
SWATCHES = {"torch": "#ffc414", "alarm": "#ff1208", "clear": "#10e050", "thief": "#3a7bff", "bulb": "#fff2c0"}
RING = (0, 1, 5, 4)              # his round, the four bottom corners
SPRINT = (0, 2, 3, 7, 6, 4, 5, 1)  # up, over three sides of the roof, down, and along the ground


def setup(cube):
    at = Place(cube)
    dial = np.zeros(cube.n, np.float32)  # each clock face as an angle, 0-1, for the sweep of the key
    for i, idx in enumerate(cube.corner):
        out = cube.corner_xyz[i] / np.linalg.norm(cube.corner_xyz[i])
        side = np.cross(out, (0, 1, 0))
        side /= np.linalg.norm(side)
        rel = cube.xyz[idx] - cube.xyz[idx].mean(axis=0)
        dial[idx] = np.arctan2(rel @ side, rel @ np.cross(side, out)) / (2 * np.pi) % 1.0
    alarm = at.gaps[:, list(RING)].min(axis=1).astype(np.float32)  # edges from the nearest clock on the ground
    return {"alarm": alarm, "hero": Hero("bass", 60, 320), "score": Score(), "at": at, "dial": dial,
            "xyz": cube.xyz.astype(np.float32), "corners": np.asarray(cube.corner_xyz, np.float32),
            "walk": 0.0, "legs": 0, "keys": np.full(4, 9.0), "run": 0.0, "flick": 0.0, "aim": np.array([0.0, 1.0, 0.0]),
            "goal": np.array([0.0, 1.0, 0.0]), "to": 7, "swing": 0.0, "bell": 0.0, "rung": 0, "locks": np.zeros(8),
            "lock": 0, "since": 9.0, "gap": 3.0, "steps": 0.0, "caught": 0.0}


def spot(st, path, u):
    """Where he is, u edges along a closed path of corners."""
    n, i = len(path), int(np.floor(u))
    a, b = st["corners"][path[i % n]], st["corners"][path[(i + 1) % n]]
    return a + (b - a) * (u - i)


def trail(cube, line, path, u, length, back=True):
    """Light the edges behind (or ahead of) him, fading along the way."""
    n, i = len(path), int(np.floor(u))
    for j in range(int(length) + 2):
        k = i - j if back else i + j
        idx, p = cube.route(path[k % n], path[(k + 1) % n])
        far = (u - k - p) if back else (k + p - u)
        line[idx] = np.maximum(line[idx], (far >= 0) * np.clip(1 - far / length, 0, 1))


def beam(st, eye, aim, spread):
    """A torch beam with a hard side, seen only where the frame cuts it."""
    rel = st["xyz"] - eye.astype(np.float32)
    along = rel @ aim.astype(np.float32)
    off = np.sqrt(np.maximum(np.square(rel).sum(axis=1) - along * along, 0))
    return (along > 0.1) * np.clip((spread * along + 0.05 - off) * 25, 0, 1)


def render(f, rgb):
    st, c, dt, cube = f.state, f.colour, f.dt, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity:
        st.update(legs=0, walk=0.0, keys=np.full(4, 9.0), caught=0.0)
    alive = min(1.0, 4 * f.energy)
    st["flick"] = 1.0 if h.note else st["flick"] * np.exp(-beats / 0.8)
    st["bell"] *= np.exp(-beats / 0.45)
    if s.ear.beat:
        st["bell"], st["rung"] = 1.0, st["rung"] + 1
    st["since"] += beats
    st["caught"] *= np.exp(-beats / 3)
    size = 0.17 * f.size
    raging = s.storm > 0.5 and s.drops > 0 or s.storm > 0.8

    if not raging:
        # --- the round -------------------------------------------------------------------
        lap = min(3, st["legs"] // 4)
        pace = (6.0, 4.0, 3.0, 2.0)[lap]  # beats to a side, with a stop at the clock
        if s.togo < 17:
            pace = 2.0
        elif s.calm > 8:
            pace = max(pace, 4.0)
        was = st["walk"]
        st["walk"] += beats / pace
        st["keys"] += beats / pace
        if np.floor(st["walk"]) > np.floor(was):
            st["legs"] += 1
        i, part = int(st["walk"]) % 4, st["walk"] % 1.0
        stop = 0.34
        if part < stop:  # at clock i, turning the key
            st["keys"][i] = min(st["keys"][i], 0.0) if was % 1.0 < stop and st["keys"][i] < 0.5 else 0.0
            turn = part / stop
        else:
            turn = 1.0
        u = int(st["walk"]) + max(0.0, (part - stop) / (1 - stop))
        for j in range(4):
            idx = cube.corner[RING[j]]
            good = st["keys"][j] < 2.4
            swept = st["dial"][idx] < (turn if j == i else 1.0) if good else np.zeros(len(idx), bool)
            low = 0.42 + 0.3 * st["bell"] * (st["rung"] % 4 == j) * s.drive
            rgb[idx] += np.where(swept[:, None], c["clear"] * (0.62 if j != i else 0.95), c["alarm"] * low) * alive
        rgb *= s.light
        # His torch: a short pool on the wall ahead, and the bass flicks it right to the next clock
        pool = np.zeros(cube.n, np.float32)
        trail(cube, pool, RING, u, 0.35 + 0.75 * st["flick"], back=False)
        rgb += c["torch"] * (pool * (0.55 + 0.55 * st["flick"]) * ~st["at"].corner * alive * s.hero_light)[:, None]
        him = spot(st, RING, u)
        if s.calm > 6 or lap >= 2:  # he looks up now and then
            st["swing"] += beats / 16
            w = 2 * np.pi * st["swing"]
            aim = np.array([-0.55 * him[0] / 1.3 + 0.5 * np.sin(w), 0.95, -0.55 * him[2] / 1.3 + 0.5 * np.cos(w)])
            rgb += c["torch"] * (beam(st, him, aim / np.linalg.norm(aim), 0.17)
                                 * (0.30 + 0.45 * st["flick"]) * alive * s.hero_light)[:, None]
        far = np.sqrt(np.square(st["xyz"] - him.astype(np.float32)).sum(axis=1))
        rgb += c["bulb"] * (np.clip(2 - 2 * far / size, 0, 1) * alive * s.hero_light)[:, None]
        return

    # --- the break-in ----------------------------------------------------------------------
    second = s.drops >= 2
    scene = s.scene % 3
    if s.drop:
        st["run"], st["gap"], st["bell"] = 0.0, 3.0, 1.0
        st["locks"][:] = 0
        st["legs"], st["keys"][:] = 8, 9.0
        st["to"], st["since"] = 7, 0.0
        st["aim"] = st["corners"][7] - spot(st, SPRINT, 0.0)
        st["flick"] = 1.0
    st["run"] += beats * (0.5 if scene != 1 else 0.0) * (1 + 0.5 * second)
    u = st["run"]
    if (h.note or s.ear.snap) and st["since"] > 0.9:  # the beam slashes to another corner
        st["since"] = 0.0
        st["to"] = (st["to"] + 3) % 8
        st["lock"] = (st["lock"] + 5) % 8
        st["locks"][st["lock"]] = 1 - st["locks"][st["lock"]]
    # All the clocks are red. The alarm rings round them, two at a time.
    for j in range(8):
        if scene == 2:  # the locks tried one by one: green holds, red gives
            idx = cube.corner[j]
            new = np.exp(-st["since"] / 0.8) * (j == st["lock"])
            tone = c["clear"] if st["locks"][j] else c["alarm"]
            rgb[idx] += tone * (0.30 + 0.9 * new)
        elif j in RING:
            ring = st["bell"] * (RING.index(j) % 2 == st["rung"] % 2)
            tone = c["alarm"] + (c["clear"] - c["alarm"]) * min(1.0, st["caught"])
            rgb[cube.corner[j]] += tone * (0.32 + 0.9 * ring)
    # At the break-in red shoots out of every clock, along the ground and up the walls, and drains back
    reach = 0.62 * np.exp(-max(0.0, s.since - 1.5) / 1.6) if scene != 2 else 0.0
    reach = max(reach, 0.13 + 0.17 * st["bell"] * (scene != 2))
    red = (st["alarm"] < reach) & (st["alarm"] > reach - 0.22) & ~st["at"].corner
    rgb += c["alarm"] * (red * (0.55 + 0.5 * st["bell"]))[:, None]
    if scene == 1:  # on the roof, sweeping: the beam goes round and dips on the bass
        him = np.array([0.0, 1.3, 0.0])
        st["swing"] += beats / 8 * (1 + second)
        w = 2 * np.pi * st["swing"]
        dip = -0.15 - 0.75 * st["flick"]
        aims = [np.array([np.cos(w), dip, np.sin(w)])]
        aims += [np.array([-np.cos(w), dip, -np.sin(w)])]
        spread = 0.30
    else:
        him = spot(st, SPRINT, u)
        aims, spread = [st["corners"][st["to"]] - him], 0.24
        if np.linalg.norm(aims[0]) < 1.0:
            aims = [-him]
    light = np.zeros(cube.n, np.float32)
    for k, aim in enumerate(aims):
        aim = aim / np.linalg.norm(aim)
        if k == 0 and scene != 1:  # a quick, hard swing and not a jump
            st["aim"] += (aim - st["aim"]) * (1 - np.exp(-beats / 0.12))
            aim = st["aim"] / max(np.linalg.norm(st["aim"]), 0.2)
        light = np.maximum(light, beam(st, him, aim, spread + 0.12 * st["flick"]))
    rgb *= (s.light * (1 - 0.7 * light))[:, None]
    rgb += c["torch"] * (light * (0.75 + 0.5 * st["flick"]) * s.hero_light)[:, None]
    if scene != 1:
        tail = np.zeros(cube.n, np.float32)
        trail(cube, tail, SPRINT, u, 1.3)
        steps = 0.35 + 0.65 * ((tail * 7) % 1.0 < 0.55)  # his footprints
        rgb += c["torch"] * (tail * steps * 0.9 * s.hero_light)[:, None]
        far = np.sqrt(np.square(st["xyz"] - him.astype(np.float32)).sum(axis=1))
        rgb += c["bulb"] * (np.clip(2 - 2 * far / (1.5 * size), 0, 1) * 1.2 * s.hero_light)[:, None]
    if second:  # somebody to chase
        st["gap"] -= beats * 0.045
        if st["gap"] < 0.3:
            st["gap"], st["caught"] = 3.0, 1.0
        blue = np.zeros(cube.n, np.float32)
        trail(cube, blue, SPRINT, u + st["gap"], 0.45)
        rgb += c["thief"] * (blue * 1.3)[:, None]
