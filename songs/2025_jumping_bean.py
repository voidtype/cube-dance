"""A jumping bean. One plain tan box sits shut in a corner of the floor and something inside is throwing itself
at the walls. Each note is a hit: a magenta bruise shows from within, somewhere new, and the box jolts that way.
After enough of them the whole bean leaps, tumbling, and thuds down in another corner. When the first beat comes
it just hops faster. At the real drop the grub bores a round hole, a ring of light bursts from it, and a silver
moth squeezes out, wider than the cube: you see only where its two wings cut the frame, a matched pair of bars
that beat from the roof to the floor. The empty bean keeps throbbing. The last drop hatches a second moth.
It all happens at the front. Once the drums play a second bean wakes in the opposite front corner: whatever one does the
other does upside down, so they leap past each other, and each snare cracks a pink ring out of them both."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bass Inside", "artist": "AC Slater", "bpm": 126.0, "seconds": 263}
SWATCHES = {"tan": "#c98238", "seam": "#ffd9a0", "bruise": "#ff1470", "silver": "#dfeaff", "dusk": "#5a4bd8"}
SPOT = 0.63  # the bean sits this far along from the middle of the cube to a corner


def setup(cube):
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "corner": np.asarray(cube.corner_xyz, float), "bean": 5, "was": 5, "fly": 1.0, "land": 9.0, "axis": 0,
            "hits": [], "pent": 0, "rest": 9.0, "wait": 0.0, "jolt": np.zeros(3), "flap": 0.0, "lag": 0.0, "up": 1.0,
            "hatched": 0.0, "twin": 0.0, "crack": 9.0, "born": 99.0, "moths": 0, "yaw": 0.0, "gleam": 0.0, "early": False}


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
    return np.clip((0.32 - np.abs(gap)) * 16, 0, 1) * there, (swept & there).astype(np.float32), ahead


def bean(xyz, at, turn, wide, tall):
    """Metres from every light to the skin of a bean that has tumbled this far, negative inside."""
    ca, sa = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    x, y = xyz[:, 0] - np.float32(at[0]), xyz[:, 1] - np.float32(at[1])
    side = np.maximum(np.abs(x * ca + y * sa), np.abs(xyz[:, 2] - np.float32(at[2])))
    return np.maximum(side - np.float32(wide), np.abs(y * ca - x * sa) - np.float32(tall))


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
            st["born"], st["up"], st["twin"] = 0.0, 1.0, 1.0  # both beans burst at once
            st["hatched"] = max(st["hatched"], 0.6)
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
        # along the floor, or up a front post: never to the back, where nobody would see it
        st["bean"] ^= 2 if lively and rng.random() < 0.45 else 4
        st["hits"].clear()
    if st["fly"] < 1:
        st["fly"] = min(1.0, st["fly"] + beats / 0.9)
        if st["fly"] >= 1:
            st["land"] = 0.0
    fly = st["fly"]
    a, b = corner[st["was"]] * SPOT, corner[st["bean"]] * SPOT
    at = a + (b - a) * fly + st["jolt"]
    rise = 0.75 * 4 * fly * (1 - fly) * (1 if b[1] < 0.1 or a[1] < 0.1 else -1)
    sideways = abs(b[0] - a[0]) > 0.1
    at[1] += rise if sideways else 0.0
    squash = 0.30 * np.exp(-st["land"] / 0.25) * np.cos(6 * st["land"])
    turn = np.pi / 2 * fly
    wide, tall = float(0.62 + 0.15 * squash), float(0.62 - 0.35 * squash)
    # The second bean sleeps in a quiet part and shrinks away as a drop comes near
    awake = s.drive * float(np.clip(s.togo / 10, 0, 1)) if s.opened > 8 else 0.0
    st["twin"] += (awake - st["twin"]) * (1 - np.exp(-beats / 0.7))
    twin = st["twin"]
    d = bean(xyz, at, turn, wide, tall)
    if twin > 0.05:
        d = np.minimum(d, bean(xyz, (-at[0], -at[1], at[2]), turn, wide * twin, tall * twin))
    body = np.clip(0.5 - d * 22, 0, 1)
    seam = np.clip(1 - np.abs(d + 0.035) / 0.05, 0, 1)
    shell = (0.32 + 0.30 * ear.thump * s.drive) * (1 - 0.35 * hatched) * alive
    here = np.flatnonzero(d < 0.06)  # only the lights in or on a bean
    rgb[here] += c["tan"] * (body[here] * shell)[:, None] + c["seam"] * (seam[here] * (0.75 - 0.3 * hatched) * alive)[:, None]
    if st["land"] < 2.5:  # the thud: dust runs out along the floor from under it
        level = np.flatnonzero(np.abs(xyz[:, 1] - corner[st["bean"]][1]) < 0.36)
        away = np.abs(xyz[level] - corner[st["bean"]].astype(np.float32)).sum(axis=1)
        front = 0.9 + 1.5 * st["land"]
        puff = np.clip(1 - np.abs(away - front) / 0.22, 0, 1) * np.exp(-st["land"] / 0.7)
        rgb[level] += c["tan"] * (1.1 * puff * alive * (1 - 0.6 * hatched))[:, None]
    st["crack"] += beats
    if ear.snap and lively:
        st["crack"] = 0.0
    if st["crack"] < 1.0 and lively:  # the snare: a ring cracks out of each bean and runs off along the front
        near = np.flatnonzero(xyz[:, 2] > 0.3)
        q = xyz[near]
        gap = np.sqrt(np.square(q - (corner[st["bean"]] * 0.885).astype(np.float32)).sum(axis=1))
        if twin > 0.3:
            there = (corner[st["bean"] ^ 6] * 0.885).astype(np.float32)
            gap = np.minimum(gap, np.sqrt(np.square(q - there).sum(axis=1)))
        ring = np.clip(1.6 - np.abs(gap - 0.5 - 1.5 * st["crack"]) / 0.13, 0, 1) * (1 - st["crack"]) * alive
        rgb[near] = np.maximum(rgb[near], (0.95 * ring)[:, None] * c["bruise"].astype(np.float32))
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
        size = min(1.0, 0.35 + st["born"] / 0.8)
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
            there = (corner[st["bean"] ^ 6] * 0.885).astype(np.float32)
            gap = np.minimum(gap, np.sqrt(np.square(xyz - there).sum(axis=1)))
            burst = np.clip(1.6 - np.abs(gap - 0.5 - 2.3 * st["born"]) / 0.24, 0, 1)
            rgb += (0.7 * c["bruise"] + 0.3 * c["silver"]) * (burst * 1.2 * np.clip(2.2 - st["born"], 0, 1))[:, None]

    # --- what's inside hits the wall -------------------------------------------------------------------------
    skin = np.flatnonzero(body > 0.01)
    on, bruise, spark = xyz[skin], np.zeros(len(skin), np.float32), np.zeros(len(skin), np.float32)
    flip = on * np.array([-1, -1, 1], np.float32)
    for one in st["hits"]:
        one[0] += beats
        fade = np.exp(-one[0] / 0.55)
        if fade < 0.03:
            continue
        spot = one[1].astype(np.float32)
        gap = np.square(on - spot).sum(axis=1)
        if twin > 0.3:  # the other one is hit in the mirror
            gap = np.minimum(gap, np.square(flip - spot).sum(axis=1))
        size = 0.30 + 0.22 * min(1.0, one[0] / 0.4)
        mark = np.clip((size - np.sqrt(gap)) * 7, 0, 1) * np.float32(fade * one[2] * s.hero_light * alive)
        bruise = np.maximum(bruise, mark)
        spark = np.maximum(spark, mark * np.float32(np.clip(1 - one[0] / 0.25, 0, 1)))
    if st["hits"]:
        bruise, spark = bruise * body[skin], spark * body[skin]
        rgb[skin] = rgb[skin] * (1 - 0.8 * bruise)[:, None] + c["bruise"] * (1.25 * bruise * (1 - 0.3 * hatched))[:, None] + c["silver"] * (0.35 * spark)[:, None]
    st["hits"] = [v for v in st["hits"] if v[0] < 2.5]
