"""Devil's fingers, the fungus that hatches. A pale leathery egg sits on the floor in one corner of the
cube and every bass note presses against its skin from inside. It tears, and one wet scarlet arm blotched
with black feels its way out along the frame, moving only while the bass does and otherwise dead still.

In a breakdown the arm is gone and a new egg swells in the dark, veins showing. At the drop it bursts and
five arms uncurl at once, along the floor, up the posts and over the top, and grey-green flies come to the
smell. Bass notes run up the arms as wet swellings. The second egg is in the opposite corner, and the third
time both corners hatch and the arms reach for each other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "The Creeps - Club Mix", "artist": "Camille Jones, Fedde Le Grand", "bpm": 126.02, "seconds": 437}
SWATCHES = {"egg": "#c9a878", "scarlet": "#ff1206", "wet": "#ffb09a", "vein": "#c01024", "fly": "#7fae6a"}
KNOBS = {"blotches": Knob(0.45, 0.0, 0.7), "flies": Knob(0.9, 0.0, 1.2)}
PADS = {"hatch": Pad("fire", "scarlet")}


def _arms(cube, root, rng):
    """Five ways out of one corner. Each gives lights, edges from the root, and taper and blotch masks."""
    x, y, z = (4, 2, 1)
    arms = []
    for path in ((y, x, z), (y, z, x), (x, y, z), (z, y, x), (x, z, y)):
        idx, far, a = [], [], root
        for k, turn in enumerate(path):
            i, p = cube.route(a, a ^ turn)
            keep = p > 0.11 if k else p > -1  # the corner was already covered by the leg before
            idx.append(i[keep]), far.append(p[keep] + k)
            a ^= turn
        idx, far = np.concatenate(idx), np.concatenate(far).astype(np.float32)
        # how deep into the beam a light is: 0 on the outer rim, 1 on the inside
        deep = np.sort(np.abs(cube.xyz[idx]), axis=1)[:, 1]
        deep = np.clip((1.33 - deep) / 0.3, 0, 1)
        noise = np.interp((far * 24 + 5 * deep) % 96, np.arange(97), rng.random(97))
        arms.append((idx, far, deep, noise.astype(np.float32)))
    return arms


def setup(cube):
    rng = cube.rng
    roots = [5, 0]  # opposite corners of the floor
    eggs = []
    for r in roots:
        mid = cube.corner_xyz[r] * 0.93
        off = cube.xyz - mid
        gap = np.sqrt(np.square(off).sum(axis=1))
        near = np.flatnonzero(gap < 1.5)
        eggs.append({"idx": near, "gap": gap[near], "way": np.abs(off[near]) / (gap[near][:, None] + 1e-3),
                     "grain": rng.random(len(near))})
    return {"hero": Hero("bass"), "score": Score(), "arms": [_arms(cube, r, rng) for r in roots], "eggs": eggs,
            "flies": Walkers(cube, 9), "rest": np.zeros(9), "long": np.zeros((2, 5)), "goal": np.zeros((2, 5)),
            "speed": np.zeros((2, 5)), "swell": [], "press": 0.0, "side": 0, "torn": 0.0, "nod": 0.0, "smell": 0.0,
            "stretch": 0.0, "burst": 99.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["long"][:], st["speed"][:] = 0, 0
        st["swell"].clear()
        st.update(torn=0.0, burst=99.0)
    if s.drop or f.pad["hatch"].pressed:
        st["burst"], st["torn"] = 0.0, 1.0
        st["swell"].clear()
        st["long"][:] = 0.3
    st["burst"] += beats
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.4)
    st["press"] = max(st["press"] * np.exp(-beats / 0.45), 1.0 if h.note else 0.0)
    if h.note:
        st["side"] = (st["side"] + 1) % 3
        st["swell"] = st["swell"][-3:] + [0.0]
    storm = s.storm > 0.45
    calm = s.calm > 2
    # which corners are alive: one, the other, then both
    turn = max(0, s.drops - 1) % 3
    if calm:
        turn = s.drops % 3  # the next egg is already sitting there
    live = {0: (0,), 1: (1,), 2: (0, 1)}[turn]

    # --- how far each arm has come ------------------------------------------------------
    goal = st["goal"]
    goal[:] = 0.0
    if storm and not calm:
        for r in live:
            mine = [0, 1, 2, 3, 4] if len(live) == 1 else ([0, 2, 4] if r == 0 else [1, 3])
            goal[r, mine] = [(2.15, 1.75, 1.95, 1.6, 2.3)[i] for i in mine]
            scene = s.scene % 4
            if st["burst"] > 8 and scene == 1:  # they take turns, half of them curled up
                back = [i for i in mine if (i + ear.beats // 4) % 2]
                goal[r, back] = 0.7
            elif scene == 2:  # all curl and uncurl together, once a bar
                goal[r, mine] *= 1.0 if ear.beats % 4 < 2 else 0.6
    elif s.drive > 0.4:
        st["torn"] = min(1.0, st["torn"] + beats / 8 * (s.opened > 16))
        if st["torn"] > 0.5:
            # one arm, feeling its way: it only gains ground while the bass is sounding
            st["stretch"] += beats * 0.2 * (h.level > 0.45)
            goal[live[0], 0] = 0.35 + 1.5 * (0.5 - 0.5 * np.cos(st["stretch"]))
    if calm:
        st["torn"] = max(0.0, st["torn"] - beats / 4)
        st["stretch"] = 0.0
    step = min(beats, 0.1)
    quick = 34.0 if storm else 16.0
    moving = 1.0 if storm or calm or h.level > 0.35 else 0.0  # when the bass stops, so does it
    st["speed"] += (quick * (goal - st["long"]) - (6.5 if storm else 8.0) * st["speed"]) * step
    st["speed"] *= moving
    st["long"] = np.clip(st["long"] + st["speed"] * step, 0, 2.95)
    st["swell"] = [w + beats * 1.6 for w in st["swell"] if w < 3.0]

    # --- the egg --------------------------------------------------------------------------
    ready = float(np.clip(1 - s.togo / 16, 0, 1)) if s.calm > 4 else 0.0
    for r in live:
        e = st["eggs"][r]
        bulge = e["way"][:, st["side"]] ** 3 * st["press"]
        size = 0.50 + 0.10 * (1 - st["torn"]) + 0.42 * ready + 0.20 * bulge * (1 - 0.7 * storm)
        deep = size - e["gap"]
        shell = (deep > 0) * (0.28 + 0.62 * (deep < 0.10)) * (0.6 + 0.4 * e["grain"])
        shell *= (1 - 0.65 * st["torn"]) * (0.6 + 0.4 * st["nod"] * s.drive)
        vein = (deep > 0) * (e["grain"] > 0.75 - 0.4 * ready) * (0.45 + 0.55 * bulge) * (0.6 + 0.65 * ready + 0.3 * st["press"])
        rgb[e["idx"]] += c["egg"] * (shell * alive)[:, None] + (c["vein"] + 0.5 * ready * c["scarlet"]) * (vein * alive)[:, None]
    rgb *= max(s.light, 0.0)

    # --- the arms ----------------------------------------------------------------------------
    light = np.zeros(f.cube.n, np.float32)
    gleam = np.zeros(f.cube.n, np.float32)
    shut = f.knob["blotches"]
    for r in range(2):
        for i in range(5):
            long = st["long"][r, i]
            if long < 0.06:
                continue
            idx, far, deep, noise = st["arms"][r][i]
            behind = long - far
            on = (behind > 0) & (deep < 0.12 + 0.75 * behind)  # pointed at the tip, thick at the root
            meat = on * (0.46 + 0.20 * st["nod"] * s.drive) * np.where(noise < shut, 0.0, 1.0)
            wet = on * (behind < 0.13) * 0.9
            for w in st["swell"]:
                wave = np.abs(far - w) < 0.15
                meat = np.where(wave & on, 1.0, meat)
                wet = np.maximum(wet, (np.abs(far - w) < 0.05) * on * 0.8)
            light[idx] = np.maximum(light[idx], meat)
            gleam[idx] = np.maximum(gleam[idx], wet)
    power = alive * s.hero_light
    rgb *= (1 - 0.9 * np.maximum(light > 0, gleam > 0))[:, None]
    rgb += c["scarlet"] * (light * power)[:, None]
    rgb += c["wet"] * (gleam * power * (0.55 + 0.45 * h.shine))[:, None]

    # --- flies ------------------------------------------------------------------------------------
    st["smell"] += ((1.0 if storm and st["burst"] > 4 else 0.0) - st["smell"]) * (1 - np.exp(-beats / 3))
    if st["smell"] > 0.03:
        # they dart, then sit
        st["rest"] -= beats
        up = st["rest"] < -0.8
        st["rest"][up] = 0.4 + 2.2 * f.cube.rng.random(int(up.sum()))
        st["flies"].move(np.where(st["rest"] < 0, 1.1, 0.0) * beats)
        dots = st["flies"].light(0.10 * f.size).max(axis=1) * st["smell"] * f.knob["flies"] * alive
        rgb *= (1 - np.minimum(dots, 1))[:, None]
        rgb += c["fly"] * dots[:, None]
    f.light("hatch", c["egg"], 0.3 + 0.7 * st["press"])
