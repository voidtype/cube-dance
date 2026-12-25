"""Two drummers face each other across the cube, one clay red and one yellow. TA is a red stroke,
KA is the yellow answer. Four ideas:

The skins: each drum is a square head on one side of the cube. A stroke lands at one spot on its
rim and hard rings ripple away from it, round the frame. A kick dents the head inwards and it
wobbles back out along the rails.
The throw: every stroke also flings a block of its own colour across the gap, and the other skin
shivers where it lands.
The intro is two lone posts, corner to corner, talking: each stroke throws its post open. Then half a rim each: red low, yellow high.
In the breakdown one loose skin floats flat with dust hopping on it, a second cuts through it
(cream where they cross), then both pull tight and four sticks climb the posts hand over hand,
and for the last bars only the head being struck is lit, low, high, low, high.
The drop: TA, KA. Solid quarters of the cube, red against yellow, slam on opposite corners and
swap on every beat, each one squeezed outwards until only the drum head is left. Then the drummers
trade, share a post, cross barrels and tumble through each other. The second time they play floor
against ceiling: the solids are cut like a pinwheel and wheel round on the beat, and later the
drums clap together in the middle. Every eight bars the band stops dead and TA KA brings it back.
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
            "round": 0, "began": 0, "since": 99.0, "rest": 0.0,
            "quiet": 0.0, "body": 1.0, "loose": 0.0, "split": 0.0, "scene": 0, "slam": 99.0, "long": 8, "clap": 9.0}


def band(d, half):
    """Hard-sided: 1 within half of the middle, gone 3 cm later."""
    return np.clip((half - np.abs(d)) * 33.0 + 1, 0, 1)


def dark(level, floor):
    """The last beat before a drop is really black."""
    return max(0.0, (level - floor) / (1 - floor))


def render(f, rgb):
    st, h, g, c = f.state, f.state["hero"], f.state["at"], f.colour
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["strokes"].clear()
        st["dent"][:] = st["speed"][:] = 0
        st.update(last=9.0, round=0, began=0, since=99.0, rest=0.0,
                  quiet=0.0, loose=0.0, scene=0, slam=99.0, clap=9.0)
    # Only a real rest earns a new round. A fill in the middle of one doesn't start it over.
    st["since"] += beats
    st["rest"] = max(st["rest"], s.calm)
    stopped = st["quiet"]  # beats without the weight of the band, up to now
    st["quiet"] = st["quiet"] + beats if ear.drive < 0.5 else 0.0
    back = f.track is None and not st["round"] and s.opened > 32 and ear.beat and stopped > 2.5 and ear.drive >= 0.5
    drop = back or s.drop and (st["round"] == 0 or st["rest"] > 16)
    if drop:
        st.update(round=st["round"] + 1, began=ear.beats, since=0.0, rest=0.0,
                  scene=0, slam=0.0, long=8, loose=0.0, quiet=0.0)
    rounds, since, scene = st["round"], st["since"], (ear.beats - st["began"]) // 32
    alive = min(1.0, 3 * f.energy)
    tones = (c["clay"], c["yellow"])
    # a stop of a bar or two stays black. Only a long one lets the skins come loose
    adrift = not drop and (s.calm > 30 or st["quiet"] > 10)
    st["loose"] += (adrift - st["loose"]) * (1 - np.exp(-beats / 2.0))
    playing = ear.drive > 0.5 and not adrift
    st["body"] += (playing - st["body"]) * (1 - np.exp(-beats / 0.15))
    raging = not adrift and (rounds > 0 or s.opened > 96)
    st["slam"] += 0.0 if drop else beats
    if scene != st["scene"]:  # eight bars on: TA KA, and a new game
        if raging and rounds and ear.thump > 0.4:
            st.update(slam=0.0, long=4, scene=scene)
        elif adrift or (ear.beats - st["began"]) % 32 > 1:  # too late: nobody came in on the one
            st["scene"] = scene
    if ear.drive < 0.3 and 1.3 < st["slam"] < 8 and since > 8:
        st["slam"] = 99.0  # the band didn't come with them
    slam = st["slam"] if st["slam"] < st["long"] and not adrift else None
    second = rounds >= 2
    # what the drummers are up to
    acts = ("floor", "clap", "barrels", "tumble") if second else ("trade", "walk", "barrels", "tumble")
    act = acts[scene % 4] if raging else "trade"

    # --- the hands -----------------------------------------------------------------
    st["last"] += beats
    st["clap"] = 0.0 if f.pad["both hands"].pressed else st["clap"] + beats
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
    # walking and tumbling they stand side by side, so their skins cut through each other
    st["split"] += ((np.pi / 2 if act in ("walk", "tumble") else 0.0) - st["split"]) * ease
    views = [turned(xyz, st["yaw"] + k * st["split"], 0.0, st["roll"]).T for k in (0, 1)]
    # brightness of each colour: red, yellow, cream. The world, then the hero
    world, hero = np.zeros((3, g.n), np.float32), np.zeros((3, g.n), np.float32)
    paint = np.stack((*tones, c["cream"]))

    # --- the drums --------------------------------------------------------------------
    x, y, z = xyz.T
    calm = st["loose"]
    drum = (1 - calm) * alive * f.knob["skins"] * st["body"] * (slam is None)
    sparse = not rounds and s.opened < 32 or second and adrift  # one post each, corner to corner
    if sparse:
        lone = (g.post & (g.x * g.z < 0),) * 2
    elif not rounds and not raging:  # the build: red has the low half of its rim, yellow the high half
        lone = (y < 0, y > 0)
    else:
        lone = (np.ones(g.n, bool),) * 2
    tumbling = act == "tumble"
    home = 0.45 if tumbling else R
    if act == "clap":
        home = 0.10 + 1.12 * float(np.abs(np.sin(np.pi * (ear.beats % 2 + f.audio.beat) / 2)) ** 0.7)
    if sparse and slam is None:
        # two solid posts talking: a stroke throws its post open to full height, then it closes to a stub
        for side, sign in ((0, -1), (1, 1)):
            age = min([k[0] for k in st["strokes"] if k[1] == side], default=9.0)
            tall = 0.42 + 0.95 * float(np.clip(1 - age / 1.8, 0, 1))
            talk = alive * f.knob["skins"] * (1.0 if second else 1 - calm)
            world[side] += band(xyz[:, 1], tall) * lone[side] * (sign * x > 0) * talk * (0.75 if age < 1 else 0.5)
    elif act != "barrels" and drum > 0.01:
        thick = 0.32 if tumbling else 0.22 if act == "clap" else 0.11 if raging else 0.20
        heads = []
        for side, sign in ((0, -1), (1, 1)):
            where = float(home - np.clip(st["dent"][side], -0.05, 0.8) * (0.5 if tumbling else 1.6))
            heads.append(band(sign * views[side][0] - where, thick) * lone[side])
        cross = heads[0] * heads[1]
        level = drum * (0.95 if tumbling else 0.85 if act == "clap" else 0.6 if raging else 0.5)
        world[0] += (heads[0] - cross) * level
        world[1] += (heads[1] - cross) * level
        world[2] += cross * drum
    if slam is not None:
        # TA, KA: hard-sided solids, half of them red and half yellow, that swap places on the beat
        n, part = int(slam), slam % 1.0
        squeeze = float(np.clip((part - 0.3) / 0.7, 0, 1)) ** 0.8
        if not second:
            cut = y if n % 8 < 4 else z  # low and high, then front and back
            turn = 1 if (n + scene) % 2 else -1
            depth = np.abs(x) - (0.05 + 1.02 * squeeze)
            solid = np.clip(depth * 33, 0, 1) * (np.abs(cut) > 0.05)
            hero[0] += solid * (x < 0) * (cut * turn > 0)
            hero[1] += solid * (x > 0) * (cut * turn < 0)
        else:  # floor against ceiling, wheeling round an eighth on each beat
            angle = way * (n + min(1.0, part * 3)) * np.pi / 4 + scene * np.pi / 2
            wing = np.sin(2 * (np.arctan2(z, x) + angle)) > 0
            solid = np.clip((np.abs(y) - (0.05 + 0.55 * squeeze)) * 33, 0, 1)
            hero[0] += solid * (y < 0) * wing
            hero[1] += solid * (y > 0) * ~wing
            hero[2] += band(np.abs(y) - 1.3 * part, 0.08) * g.post * (1 - part) * 1.3  # the clap itself
    if act == "barrels" and drum > 0.01:
        # red barrel lies along x, yellow along z: each stroke swells one, cream where they cross
        skins = []
        gaps = (np.hypot(y, z), np.hypot(x, y))
        for side, gap in enumerate(gaps):
            ages = [k[0] for k in st["strokes"] if k[1] == side]
            on = np.zeros(g.n, np.float32)
            for age in ages[-2:]:
                on = np.maximum(on, band(gap - 1.32 - 0.50 * min(age, 1.3), 0.06) * np.clip(2.2 - age, 0, 1))
            skins.append(on)
            hero[side] += on
        hero[2] += 1.5 * skins[0] * skins[1]

    # --- one loose skin in the breakdown, dust on top, another coming down -----------------
    st["float"] += way * beats
    if calm > 0.01 and not second:
        t, mist = st["float"], calm * alive
        cutting = float(np.clip((s.calm - 34) / 6, 0, 1))  # the yellow skin arrives
        tight = float(np.clip((s.calm - 62) / 4, 0, 1))  # both pull tight, and the sticks begin
        climb = float(np.clip(1 - s.togo / 32 if s.togo < 32 else (s.calm - 64) / 32 % 1.0, 0, 1))
        sway = (0.20 * np.sin(1.9 * x + t * np.pi / 8) + 0.16 * np.sin(2.3 * z - t * np.pi / 6)) * (1 - tight)
        quake = 0.10 * h.level * np.sin(9 * np.hypot(x - 1.3, z - 1.3) - t * np.pi)
        low = -0.6 - 0.6 * tight + sway + quake
        lean = (1 - tight) * (0.8 * x * np.cos(t * np.pi / 16) + 0.8 * z * np.sin(t * np.pi / 16))
        high = 2.2 - 2.3 * cutting + 1.3 * tight + lean + quake
        red, yellow = band(y - low, 0.15), band(y - high, 0.15) * (cutting > 0)
        if tight > 0 and climb > 1 / 8:  # the last bars: one head at a time, whichever hand is up. TA low, KA high
            hand = ear.beats % 2
            red, yellow = band(y - low, 0.10) * (hand == 0), band(y - high, 0.10) * (hand == 1)
        cross = red * yellow
        world[0] += (red - cross) * mist * 0.9
        world[1] += (yellow - cross) * mist * 0.9
        world[2] += cross * mist
        if tight < 1:  # dust, a grain to each strip of the posts
            hop = np.abs(np.sin(np.pi * (t / 2 + g.lane)))
            dust = band(y - low - 0.2 - (0.25 + 0.5 * g.lane + 0.3 * h.level) * hop, 0.05) * g.post
            world[2] += dust * mist * (1 - tight) * 0.8
            # the drummers wait at opposite corners: a solid post each, filling from the floor, on to the next every bar
            corner, fill = int(t // 4) % 4, min(1.0, t % 4 / 1.5)
            ax, az = ((1, 1), (-1, 1), (-1, -1), (1, -1))[corner]
            for side, sign in ((0, 1), (1, -1)):
                mine = g.post & (g.x * ax * sign > 0) & (g.z * az * sign > 0)
                post = (y < -1.3 + 2.6 * fill) * mine
                world *= 1 - post * calm * (1 - tight)  # it stands in front of the dust and the skins
                world[side] += post * mist * (1 - tight) * 0.85
        if tight > 0:  # left hand, right hand: diagonal pairs of posts take turns to climb a rung
            for hand, pair in enumerate((g.x * g.z > 0, g.x * g.z < 0)):
                rung = np.floor(climb * 16 + hand * 0.5) / 16
                fresh = 1.0 if ear.beats % 2 == hand else 0.45
                stick = band(y + 1.05 - 2.0 * rung, 0.10 + 0.16 * climb) * g.post * pair
                world[hand] += stick * mist * tight * fresh
    world *= float((1 - 0.4 * h.shine) * dark(s.light, 0.12))

    # --- the strokes, on top of it all --------------------------------------------------------
    for age, side, spot in st["strokes"]:
        sign, spot = (-1, 1)[side], spot.tolist()
        fade = float(np.clip(1.25 - age / 2.1, 0, 1))
        if calm > 0.5 and not second:  # a hand on the loose skin: one soft ring climbing away from a corner
            d = np.sqrt((xyz[:, 0] - sign * 1.3) ** 2 + (xyz[:, 1] + 0.6) ** 2 + (xyz[:, 2] - spot[0]) ** 2)
            hero[side] += band(d - 0.15 - 1.1 * age, 0.07) * fade * 0.8
            continue
        a, u, v = views[side]
        if act == "barrels" or slam is not None:
            continue
        d = np.hypot(u - spot[0], v - spot[1])
        face = (np.abs(sign * a - home) < (0.36 if tumbling else 0.24)) & lone[side]
        if sparse:  # on a lone post the ripple runs out from the middle
            d, face = np.abs(xyz[:, 1]), lone[side] & (sign * xyz[:, 0] > 0)
        reach = 1.7 * age
        rings = band(d - reach, 0.10) + 0.55 * band(d - reach + 0.42, 0.07) + 0.3 * band(d - reach + 0.8, 0.05)
        hero[side] += rings * face * fade * 1.2
        hero[2] += (d < 0.34) * face * float(np.exp(-age / 0.22)) * 1.3
        if not sparse and act not in ("clap", "tumble"):  # the throw, along the nearest rails, and the shiver where it lands
            on_rail = np.maximum(np.abs(u - spot[0]), np.abs(v - spot[1])) < 1.45
            on_rail &= lone[side]
            fly = sign * (R - 2 * R * age / 0.9)
            if age < 0.95:
                hero[side] += band(a - fly, 0.13) * on_rail * 1.1
            else:
                far = band(d - 1.7 * (age - 0.95), 0.07) * (np.abs(sign * a + R) < 0.22) * lone[side]
                hero[side] += far * fade * 0.7
    world += hero * float(alive * f.knob["strokes"] * dark(s.hero_light, 0.45))
    if st["clap"] < 1:  # both hands by the pad: cream splits from the middle of every post, whatever is on
        world[2] += band(np.abs(y) - 1.3 * st["clap"], 0.16) * g.post * (1 - st["clap"]) * 1.3
    rgb += world.T @ paint
