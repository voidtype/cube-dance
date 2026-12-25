"""Two drummers face each other across the cube, one clay red and one yellow. TA is a red stroke,
KA is the yellow answer. Four ideas:

The skins: each drum is a square head on one side of the cube. A stroke lands at one spot on its
rim and hard rings ripple away from it, round the frame. A kick dents the head inwards and it
wobbles back out along the rails.
The throw: every stroke also flings a block of its own colour across the gap, and the other skin
shivers where it lands.
The intro is two lone posts, corner to corner, talking. Then the whole rims join in. In the
breakdown there's one loose skin floating flat with dust hopping on it, until a second comes down
to meet it.
The drop: both heads burst apart from the middle. Then the drummers trade, walk round, cross
barrels (cream where red and yellow meet) and tumble. The second time they play floor against
ceiling, and clap their skins together in the middle.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Taka Taka Original Mix", "artist": "Carlo Giannico", "bpm": 128, "seconds": 213}
SWATCHES = {"clay": "#ff2408", "yellow": "#ffb400", "cream": "#fff0c8", "kiln": "#7a1204"}
KNOBS = {"strokes": Knob(1.0, 0, 1.5), "skins": Knob(1.0, 0, 1.5)}
PADS = {"both hands": Pad("fire", "cream")}
R = 1.25  # metres from the middle to a drum head at rest
# Where the hands land on a head, in turn: rim middles and corners, never the same one twice
SPOTS = np.array([(1, 0), (-1, 1), (0, -1), (1, 1), (-1, 0), (1, -1), (0, 1), (-1, -1)], np.float32) * 1.3


def setup(cube):
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": Place(cube),
            "strokes": [], "count": 0, "dent": np.zeros(2), "speed": np.zeros(2),
            "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "float": 0.0, "last": 9.0,
            "round": 0, "began": 0, "since": 99.0, "rest": 0.0}


def band(d, half):
    """Hard-sided: 1 within half of the middle, gone 3 cm later."""
    return np.clip((half - np.abs(d)) * 33.0 + 1, 0, 1)


def render(f, rgb):
    st, h, g, c = f.state, f.state["hero"], f.state["at"], f.colour
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["strokes"].clear()
        st["dent"][:] = st["speed"][:] = 0
        st.update(last=9.0, round=0, began=0, since=99.0, rest=0.0)
    # Only a real rest earns a new round. A fill in the middle of one doesn't start it over.
    st["since"] += beats
    st["rest"] = max(st["rest"], s.calm)
    drop = s.drop and (st["round"] == 0 or st["rest"] > 16)
    if drop:
        st.update(round=st["round"] + 1, began=ear.beats, since=0.0, rest=0.0)
    rounds, since, scene = st["round"], st["since"], (ear.beats - st["began"]) // 32
    alive = min(1.0, 3 * f.energy)
    tones = (c["clay"], c["yellow"])
    playing = s.drive > 0.5
    raging = s.storm > 0.5
    second = rounds >= 2
    # what the drummers are up to: trade, walk, barrels, tumble, clap
    acts = ("floor", "clap", "tumble", "barrels") if second else ("trade", "walk", "barrels", "tumble")
    act = acts[scene % 4] if raging else "trade"

    # --- the hands -----------------------------------------------------------------
    st["last"] += beats
    both = drop or f.pad["both hands"].pressed
    struck = h.note or playing and ear.snap
    if both or struck and st["last"] > 0.2 or playing and ear.beat and st["last"] > 0.9:
        st["last"] = 0.0
        for side in ((0, 1) if both else (st["count"] % 2,)):
            spot = SPOTS[(st["count"] // 2 * 3 + 4 * side) % 8]
            st["strokes"] = st["strokes"][-4:] + [[0.0, side, spot]]
            st["speed"][side] += 2.2
        st["count"] += 1
    if ear.beat and playing:
        st["speed"][ear.beats % 2] += 5.0
    # a stretched skin: a spring that rings for a beat or so
    step = min(beats, 0.1)
    for _ in range(4):
        st["speed"] += (-150 * st["dent"] - 5.0 * st["speed"]) * step / 4
        st["dent"] += st["speed"] * step / 4
    st["strokes"] = [k for k in st["strokes"] if k[0] < 2.6]
    for k in st["strokes"]:
        k[0] += beats

    # --- which way the drums face ---------------------------------------------------
    way = -1 if f.reverse else 1
    ease = 1.0 if drop else 1 - np.exp(-beats / 0.7)  # a drop starts with them in place
    if act == "tumble":
        st["yaw"] += way * beats * np.pi / 16
        st["roll"] += way * beats * np.pi / 24
    else:
        q = np.pi / 2
        yaw = q * (scene * 4 + ear.beats // 8 % 4) if act == "walk" else 0.0
        roll = q if act in ("floor", "clap") else 0.0
        for name, to in (("yaw", yaw), ("roll", roll)):  # the short way round
            st[name] += ((to - st[name] + np.pi) % (2 * np.pi) - np.pi) * ease
    p = turned(xyz, st["yaw"], 0.0, st["roll"])
    a, u, v = p.T
    # brightness of each colour: red, yellow, cream. The world, then the hero
    world, hero = np.zeros((3, g.n), np.float32), np.zeros((3, g.n), np.float32)
    paint = np.stack((*tones, c["cream"]))

    # --- the drums --------------------------------------------------------------------
    calm = float(np.clip((s.calm - 2) / 6, 0, 1))
    drum = (1 - calm) * alive * f.knob["skins"]
    sparse = not rounds and s.opened < 32  # the intro: one post each, corner to corner
    lone = g.post & (g.x * g.z > 0) if sparse else np.ones(g.n, bool)
    burst = 1 - float(np.exp(-since / 0.8)) if since < 6 else 1.0  # the heads fly out from the middle
    home = R * burst
    if act == "clap" and since > 6:
        home = 0.12 + 1.1 * float(np.abs(np.sin(np.pi * (ear.beats % 2 + f.audio.beat) / 2)) ** 0.7)
    tumbling = act == "tumble"
    if act != "barrels" and drum > 0.01:
        for side, sign in ((0, -1), (1, 1)):
            where = float(home - np.clip(st["dent"][side], -0.05, 0.8) * (since > 3) * 1.6)
            head = band(sign * a - where, 0.09 if raging and since < 6 or tumbling else 0.05) * lone
            world[side] += head * drum * (0.45 if raging else 0.3)
            if since < 4:  # the burst drags its colour out behind it
                tail = (sign * a < where) & (sign * a > where - 0.75 * float(np.exp(-since / 1.2)))
                world[side] += tail * 0.7
    if act == "barrels" and drum > 0.01:
        # red barrel lies along x, yellow along z: each stroke swells one, cream where they cross
        x, y, z = xyz.T
        skins = []
        for side, gap in ((0, np.hypot(y, z)), (1, np.hypot(x, y))):
            ages = [k[0] for k in st["strokes"] if k[1] == side]
            on = np.zeros(g.n, np.float32)
            for age in ages[-2:]:
                on = np.maximum(on, band(gap - 1.32 - 0.50 * min(age, 1.3), 0.06) * np.clip(2.2 - age, 0, 1))
            skins.append(on)
            hero[side] += on
        hero[2] += 1.5 * skins[0] * skins[1]

    # --- one loose skin in the breakdown, dust on top, another coming down -----------------
    st["float"] += way * beats
    if calm > 0.01:
        t = st["float"]
        near = float(np.clip((s.calm - 40) / 56, 0, 1))
        if s.togo < 32:
            near = max(near, 1 - s.togo / 32)
        x, y, z = xyz.T
        sway = 0.20 * np.sin(1.9 * x + t * np.pi / 8) + 0.16 * np.sin(2.3 * z - t * np.pi / 6)
        quake = 0.10 * h.level * np.sin(9 * np.hypot(x - 1.3, z - 1.3) - t * np.pi)
        low = -0.75 + 0.45 * near + sway + quake
        world[0] += band(y - low, 0.07) * calm * alive * 0.75
        high = 1.9 - 1.5 * near - sway + quake
        world[1] += band(y - high, 0.07) * calm * alive * 0.75
        hop = np.abs(np.sin(np.pi * (t / 2 + g.lane)))  # dust, a grain to each strip of the posts
        dust = band(y - low - 0.1 - (0.25 + 0.5 * g.lane + 0.3 * h.level) * hop, 0.03) * g.post
        world[2] += dust * calm * alive * 0.8
    world *= float((1 - 0.4 * h.shine) * s.light)

    # --- the strokes, on top of it all --------------------------------------------------------
    for age, side, spot in st["strokes"]:
        sign, spot = (-1, 1)[side], spot.tolist()
        fade = float(np.clip(1.25 - age / 2.1, 0, 1))
        if calm > 0.5:  # a hand on the loose skin: one soft ring climbing away from a corner
            d = np.sqrt((xyz[:, 0] - sign * 1.3) ** 2 + (xyz[:, 1] + 0.6) ** 2 + (xyz[:, 2] - spot[0]) ** 2)
            hero[side] += band(d - 0.15 - 1.1 * age, 0.07) * fade * 0.8
            continue
        if act == "barrels":
            continue
        d = np.hypot(u - spot[0], v - spot[1])
        face = (np.abs(sign * a - (home if tumbling or act == "clap" else R)) < (0.14 if tumbling else 0.24)) & lone
        if sparse:  # on a lone post the ripple runs out from the middle
            d = np.abs(xyz[:, 1])
        reach = 1.7 * age
        rings = band(d - reach, 0.10) + 0.55 * band(d - reach + 0.42, 0.07) + 0.3 * band(d - reach + 0.8, 0.05)
        hero[side] += rings * face * fade * 1.2
        hero[2] += (d < 0.34) * face * float(np.exp(-age / 0.22)) * 1.3
        if not sparse and act != "clap":  # the throw, along the nearest rails, and the shiver where it lands
            on_rail = np.maximum(np.abs(u - spot[0]), np.abs(v - spot[1])) < 1.45
            fly = sign * (R - 2 * R * age / 0.9)
            if age < 0.95:
                hero[side] += band(a - fly, 0.13) * on_rail * 1.1
            else:
                far = band(d - 1.7 * (age - 0.95), 0.07) * (np.abs(sign * a + R) < 0.22)
                hero[side] += far * fade * 0.7
    world += hero * float(alive * f.knob["strokes"] * s.hero_light)
    rgb += world.T @ paint
