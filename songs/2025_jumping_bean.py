"""A jumping bean. One plain tan box sits shut in a corner of the floor and something inside is throwing itself
at the walls. Each note is a hit: a magenta bruise shows from within, somewhere new, and the box jolts that way.
After enough of them the whole bean leaps, tumbling, and thuds down in another corner. When the first beat comes
it just hops faster. At the real drop the grub bores a round hole, a ring of light bursts from it, and a silver
moth squeezes out, wider than the cube: you see only where its two wings cut the frame, a matched pair of bars
that beat from the roof to the floor. The empty bean keeps throbbing. The last drop hatches a second moth."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Bass Inside", "artist": "AC Slater", "bpm": 126.0, "seconds": 263}
SWATCHES = {"tan": "#c98238", "seam": "#ffd9a0", "bruise": "#ff1470", "silver": "#dfeaff", "dusk": "#5a4bd8"}
SPOT = 0.63  # the bean sits this far along from the middle of the cube to a corner


def setup(cube):
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "corner": np.asarray(cube.corner_xyz, float), "bean": 5, "was": 5, "fly": 1.0, "land": 9.0, "axis": 0,
            "hits": [], "pent": 0, "rest": 9.0, "wait": 0.0, "jolt": np.zeros(3), "flap": 0.0, "lag": 0.0, "up": 1.0,
            "hatched": 0.0, "born": 99.0, "moths": 0, "yaw": 0.0, "gleam": 0.0, "early": False}


def wings(xyz, yaw, flap, lag, height, reach):
    """Two sheets hinged on the moth's back: the lights they cut, and the air they have just swept through."""
    ca, sa = float(np.cos(yaw)), float(np.sin(yaw))
    ahead = xyz[:, 0] * ca + xyz[:, 2] * sa
    out = np.abs(xyz[:, 2] * ca - xyz[:, 0] * sa)
    v = xyz[:, 1] - height
    fore, hind = ahead > 0, 0.65 * flap + 0.35 * lag  # the hind wings trail behind
    gap = v * np.where(fore, np.float32(np.cos(flap)), np.float32(np.cos(hind)))
    gap -= out * np.where(fore, np.float32(np.sin(flap)), np.float32(np.sin(hind)))
    old = v * float(np.cos(lag)) - out * float(np.sin(lag))
    there = (out * out + v * v < reach * reach) & (np.abs(ahead) > 0.07)
    swept = ((gap > 0) != (old > 0)) | (np.abs(old) < 0.12)
    return np.clip((0.25 - np.abs(gap)) * 16, 0, 1) * there, (swept & there).astype(np.float32), ahead


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    before = st["score"].opened
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["hits"].clear()
        st.update(born=99.0, moths=0, hatched=0.0, pent=0, fly=1.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0

    if s.drop:
        # A drop right at the start of the song is only the beat arriving. The bean isn't ripe yet.
        st["early"] = before < 24 and s.drops == 1 and bool(f.track and f.track.elapsed and f.track.elapsed < 80 * s.span)
        if not st["early"]:
            st["moths"] += 1
            st["born"], st["up"] = 0.0, 1.0
    st["born"] += beats
    out = storm if st["moths"] and not st["early"] else 0.0
    st["hatched"] += ((out > 0.3) - st["hatched"]) * (1 - np.exp(-beats / 0.4))
    hatched = st["hatched"]

    # --- the grub throws itself about ------------------------------------------------------------
    st["rest"] += beats
    st["land"] += beats
    corner = st["corner"]
    if h.note and st["rest"] > 0.24 and f.energy > 0.03:
        st["rest"] = 0.0
        arm = (st["axis"] + 1 + int(rng.integers(2))) % 3  # never the same wall twice
        st["axis"] = arm
        spot = corner[st["bean"]] * 0.885
        spot[arm] = np.sign(spot[arm]) * (1.2 - rng.random() * 0.75)
        st["hits"] = st["hits"][-4:] + [[0.0, spot, 0.65 + 0.35 * h.level]]
        push = np.zeros(3)
        push[arm] = -np.sign(spot[arm]) if rng.random() < 0.6 else np.sign(spot[arm])
        st["jolt"] += 0.15 * push
        st["pent"] += 1
        st["gleam"] = 1.0
    st["jolt"] *= np.exp(-beats / 0.22)
    st["gleam"] *= np.exp(-beats / 0.3)

    # --- and the bean leaps -----------------------------------------------------------------------
    st["wait"] += beats
    lively = s.drive > 0.5
    every = 8.0 if hatched > 0.5 else 2.0 if lively and s.drops else 4.0 if s.togo < 32 else 8.0
    ripe = ear.beat if lively else h.note
    if ripe and st["wait"] > every - 0.4 and st["fly"] >= 1 and st["born"] > 3:
        st["wait"], st["fly"], st["was"], st["pent"] = 0.0, 0.0, st["bean"], 0
        ways = (4, 1) if s.drops < 2 or st["was"] & 2 == 0 and rng.random() < 0.6 else (4, 2, 1)
        st["bean"] ^= int(ways[int(rng.integers(len(ways)))])
        st["hits"].clear()
    if st["fly"] < 1:
        st["fly"] = min(1.0, st["fly"] + beats / 0.9)
        if st["fly"] >= 1:
            st["land"] = 0.0
    fly = st["fly"]
    a, b = corner[st["was"]] * SPOT, corner[st["bean"]] * SPOT
    at = a + (b - a) * fly + st["jolt"]
    at[1] += 0.75 * 4 * fly * (1 - fly) * (1 if b[1] < 0.1 or a[1] < 0.1 else -1)
    squash = 0.30 * np.exp(-st["land"] / 0.25) * np.cos(6 * st["land"])
    turn = np.pi / 2 * fly
    p = turned(xyz, 0.0, turn if abs(b[2] - a[2]) > 0.1 else 0.0, turn if abs(b[2] - a[2]) <= 0.1 else 0.0, at)
    wide, tall = float(0.62 + 0.15 * squash), float(0.62 - 0.35 * squash)
    p = np.abs(p)
    d = np.maximum(np.maximum(p[:, 0], p[:, 2]) - wide, p[:, 1] - tall)
    body = np.clip(0.5 - d * 22, 0, 1)
    seam = np.clip(1 - np.abs(d + 0.035) / 0.05, 0, 1)
    shell = (0.34 + 0.12 * ear.thump * s.drive) * (1 - 0.55 * hatched) * alive
    rgb += c["tan"] * (body * shell)[:, None] + c["seam"] * (seam * (0.75 - 0.3 * hatched) * alive)[:, None]
    if st["land"] < 2.5:  # the thud: dust runs out along the floor from under it
        level = np.flatnonzero(np.abs(xyz[:, 1] - corner[st["bean"]][1]) < 0.36)
        away = np.abs(xyz[level] - corner[st["bean"]].astype(np.float32)).sum(axis=1)
        front = 0.9 + 1.5 * st["land"]
        puff = np.clip(1 - np.abs(away - front) / 0.22, 0, 1) * np.exp(-st["land"] / 0.7)
        rgb[level] += c["tan"] * (1.1 * puff * alive * (1 - 0.6 * hatched))[:, None]
    rgb *= s.light

    # --- the moth -------------------------------------------------------------------------------------
    if ear.beat:
        st["up"] = -st["up"]
    st["flap"] += (0.80 * st["up"] - st["flap"]) * (1 - np.exp(-beats / 0.17))
    st["lag"] += (st["flap"] - st["lag"]) * (1 - np.exp(-beats / 0.30))
    scene = s.scene % 4
    goal = (0.0, np.pi / 2, 0.0, np.pi / 2)[scene]
    if scene == 2:  # it banks round and round
        st["yaw"] += beats * np.pi / 16
    else:
        st["yaw"] += (goal - st["yaw"]) * (1 - np.exp(-beats / 1.5))
    if hatched > 0.02:
        size = min(1.0, st["born"] / 1.5)
        gleam = 0.62 + 0.38 * st["gleam"]
        pair = 2 if st["moths"] >= 2 else 1
        for k in range(pair):
            sign = 1 - 2 * k
            cut, ghost, ahead = wings(xyz, st["yaw"] + k * np.pi / 2, sign * st["flap"], sign * st["lag"], 0.06, 0.6 + 1.6 * size)
            veins = 0.55 + 0.45 * (np.sin(ahead * 15 + 2.0 * st["axis"]) > -0.2)
            tone = c["silver"] if k == 0 else 0.45 * c["silver"] + 0.55 * c["dusk"]
            rgb *= (1 - 0.8 * cut * hatched)[:, None]
            rgb += tone * (cut * veins * gleam * hatched * storm * 1.15 * (1 - 0.25 * k))[:, None]
            rgb += c["dusk"] * (ghost * (1 - cut) * 0.7 * hatched * storm)[:, None]

    # --- the hole it left, and the ring that burst out of it ----------------------------------------------
    centre = (corner[st["bean"]] * 0.885).astype(np.float32)
    if hatched > 0.02 or st["born"] < 6:
        gap = np.sqrt(np.square(xyz - centre).sum(axis=1))
        bore = 0.46 * min(1.0, st["born"] / 0.5)
        if fly >= 1:
            rgb *= (1 - hatched * np.clip((bore - gap) * 25, 0, 1))[:, None]
            rim = np.clip(1.4 - np.abs(gap - bore - 0.06) / 0.07, 0, 1)
            rgb += c["bruise"] * (rim * hatched * (0.45 + 0.75 * h.level) * alive)[:, None]
        if st["born"] < 2.2:
            burst = np.clip(1.6 - np.abs(gap - 0.4 - 2.3 * st["born"]) / 0.17, 0, 1)
            rgb += (0.7 * c["bruise"] + 0.3 * c["silver"]) * (burst * 1.2 * np.clip(2.2 - st["born"], 0, 1))[:, None]

    # --- what's inside hits the wall -------------------------------------------------------------------------
    skin = np.flatnonzero(body > 0.01)
    for one in st["hits"]:
        one[0] += beats
        fade = np.exp(-one[0] / 0.55)
        if fade < 0.03:
            continue
        gap = np.sqrt(np.square(xyz[skin] - one[1].astype(np.float32)).sum(axis=1))
        size = 0.30 + 0.22 * min(1.0, one[0] / 0.4)
        mark = np.clip((size - gap) * 7, 0, 1) * body[skin] * fade * one[2] * s.hero_light * alive
        rgb[skin] *= (1 - 0.8 * mark)[:, None]
        rgb[skin] += c["bruise"] * (1.25 * mark * (1 - 0.3 * hatched))[:, None]
        rgb[skin] += c["silver"] * (0.35 * mark * np.clip(1 - one[0] / 0.25, 0, 1))[:, None]
    st["hits"] = [v for v in st["hits"] if v[0] < 2.5]
