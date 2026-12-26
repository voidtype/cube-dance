"""One steel bollard on an empty street, and it couldn't care less. A stout grey post with one white
band stands at a front corner and never moves, blinks or fades with anything. Every bass note is a
pair of sour lemon headlights that comes at it along the floor and bursts into glass. In the
breakdown the glass hangs in the air and hazard lights blink across the road. The drop sends
something enormous, which folds in half round the post while shock lines tear up the other three
uprights. Later comes a wrecking ball and a pile-up. The second drop starts with the ball, in brake
red. Before each drop everything goes black except the white band.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "IDGAF", "artist": "Halogenix", "bpm": 172, "seconds": 320}
SWATCHES = {"steel": "#59636e", "band": "#ffffff", "lemon": "#e6ff00", "glass": "#7dffe0", "brake": "#ff1408",
            "hazard": "#ff7a00"}
POST = 5  # the front corner on the floor where it stands
ROADS = ((1, 5), (4, 5), (3, 7), (6, 7))  # two along the floor, two overhead


def setup(cube):
    at = Place(cube)
    gap = cube.corner_xyz[POST] - cube.xyz
    side_x, side_z = gap[:, 0].astype(np.float32), gap[:, 2].astype(np.float32)
    column = np.hypot(side_x, side_z) < 0.42
    bollard = column & (at.up < 0.80)
    foot = cube.corner_xyz[POST] + np.array([0, 0.9, 0], np.float32)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": at,
        "bollard": (bollard & ~((at.up > 0.50) & (at.up < 0.64))).astype(np.float32),
        "band": (bollard & (at.up > 0.50) & (at.up < 0.64)).astype(np.float32),
        "clear": (~column).astype(np.float32),          # nothing ever covers the post
        "deep": (side_x + side_z) / np.sqrt(2),         # metres back from the post
        "wide": np.abs(side_x - side_z) / np.sqrt(2),   # metres to either side of it
        "from_post": np.linalg.norm(cube.xyz - foot, axis=1).astype(np.float32),
        "others": (at.post | at.corner) & ~column & (np.abs(side_x - 1.3) > 0.85) & (np.abs(side_z - 1.3) > 0.85),
        "roads": [cube.route(a, b) for a, b in ROADS],
        "far": (np.linalg.norm(cube.xyz - cube.corner_xyz[0], axis=1) < 0.42),
        "xyz": cube.xyz.astype(np.float32),
        "clock": 0.0, "cars": [], "bursts": [], "shock": 99.0, "road": 0, "wait": 0.0, "pile": 0.0,
        "drift": 0.0, "last": 0, "was": -1,
    }


def crash(st, power, high=False):
    st["bursts"] = st["bursts"][-4:] + [[0.0, power, high]]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cars"].clear(), st["bursts"].clear()
        st.update(clock=0.0, shock=99.0, pile=0.0, last=0)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st["cars"].clear()
        st.update(clock=0.0, shock=0.0, pile=0.0, last=0)
        crash(st, 1.6)
    st["shock"] += beats
    st["wait"] -= beats
    st["drift"] += beats
    second = s.drops >= 2
    raging = s.storm > 0.45
    scene = ((3, 2, 0, 1) if second else (0, 1, 3, 2))[int(s.scene) % 4] if raging else -1
    thing = c["brake"] if second else c["lemon"]
    clear = st["clear"]

    # --- what comes at it -------------------------------------------------------
    push = raging and (ear.kick or ear.snap) and (scene == 1 or st["wait"] < -1.5)  # the drums drive too
    if (h.note or push) and st["wait"] <= 0:
        lanes = 4 if scene == 1 else 2
        st["road"] = (st["road"] + 1) % lanes
        st["wait"] = 0.45 if raging else 0.9
        pace = 1.0 if raging else min(0.8, 0.34 + 0.12 * (s.opened // 32))  # harder each phrase
        st["cars"].append([st["road"], 0.0, pace, 0.65 + 0.35 * h.level])
    going = []
    for car in st["cars"][-8:]:
        car[1] += beats * car[2] * (0.6 + 0.9 * car[1])
        if car[1] < 0.88:
            going.append(car)
        else:
            crash(st, 0.5 + 0.5 * car[2], car[0] > 1)
            st["pile"] = min(9.0, st["pile"] + 1)
    st["cars"] = going

    beat8 = st["clock"] % 8
    if scene in (0, 3) and int(st["clock"] // 8) != st["last"]:  # the next one lands
        st["shock"] = 0.0
        crash(st, 1.4)
    st["last"] = int(st["clock"] // 8)

    if scene == 0:
        if beat8 > 5.5:  # it fills the street
            back, fold, thick = 3.6 * (1 - ((beat8 - 5.5) / 2.5) ** 2), 0.0, 0.13
            lit = skin(st["deep"] - back, thick)
        else:
            fold = min(1.0, beat8 / 0.7)
            fold = 1 - (1 - fold) ** 3
            lit = inside(np.abs(st["deep"] - 0.05 - fold * st["wide"]) - 0.17, 0.02)
            pleat = (st["wide"] * 2.6 + g.up * 0.9 + 0.12 * beat8) % 1.0  # crumpled like a bonnet
            lit = lit * (pleat < 0.62 - 0.07 * beat8)
            lit = lit * np.clip(4.6 - beat8, 0, 1)
        rgb += (lit * clear)[:, None] * thing
    elif scene == 3:  # a wrecking ball, swung in from the far side
        swing = np.cos(beat8 / 8 * 2 * np.pi)  # 1 as it hits
        reach = 1.0 - swing  # 0 as it hits, 2 at the top of its swing
        centre = (0.1 - 1.25 * reach, 0.12 + 0.35 * reach**2, 0.1 - 1.25 * reach)
        d = ball(st["xyz"] - np.array(centre, np.float32), 1.70)
        rgb += (inside(np.abs(d) - 0.14, 0.02) * clear)[:, None] * thing
    elif scene == 2:  # the pile-up: wrecks stack back along both floors
        if st["was"] != 2:
            st["pile"] = 0.0
        for idx, along in st["roads"][:2]:
            back = (0.9 - along) / 0.085
            wreck = (back > 0) & (back < st["pile"]) & (back % 1 < 0.66)
            fresh = 0.45 + 0.55 * (back > st["pile"] - 1)
            rgb[idx] += (wreck * fresh * clear[idx])[:, None] * thing
        hit = np.clip(1 - (st["clock"] % 2) / 0.8, 0, 1)
        rgb += (skin(st["deep"] - 0.6 - 2.6 * (st["clock"] % 2) / 2, 0.09) * clear * (0.25 + 0.5 * hit))[:, None] * c["glass"]

    st["was"] = scene

    # --- the shock up the other three uprights ------------------------------------
    if st["shock"] < 4:
        age = st["shock"]
        torn = g.up + 0.22 * g.lane
        top = age * 0.75
        crack = (torn < top) & (torn > top - 0.42 * np.exp(-age * 0.5)) & st["others"]
        rgb += (crack * np.clip(1.6 - age * 0.45, 0, 1))[:, None] * c["band"] * 0.9

    # --- a breakdown: hazard lights over the road, and glass that forgot to fall ----
    hush = np.clip((s.calm - 3) / 5, 0, 1) * (1 - s.storm) * min(1, 4 * f.energy)
    if hush > 0.01:
        blink = np.clip(3 - 6 * abs((st["clock"] / 4) % 1 - 0.3), 0, 1)
        rgb += (st["far"] * hush * blink)[:, None] * c["hazard"]
        shell = st["from_post"] - 1.5 - 0.5 * np.sin(st["drift"] / 8)
        height = (g.up + 0.012 * st["drift"] + g.lane) % 1
        hung = (g.grain < 0.10) & (np.abs(shell) < 0.75) & (height < 0.5)
        rgb += (hung * hush * (0.35 + 0.5 * h.level))[:, None] * c["glass"]

    # --- glass ------------------------------------------------------------------
    left = []
    for burst in st["bursts"]:
        burst[0] += beats
        age, power, _ = burst
        if age < 2.4:
            left.append(burst)
            reach = (0.5 + 1.3 * power) * (1 - np.exp(-1.5 * age))
            where = np.abs(st["from_post"] - 0.25 - reach) < 0.12 + 0.22 * reach
            piece = (g.grain * 7.3 + 0.31 * power) % 1 < 0.20 * np.clip(1.3 - age / 2, 0, 1)
            rgb += (where & piece)[:, None] * (c["glass"] * np.clip(1.4 - age / 1.9, 0, 1))
    st["bursts"] = left

    rgb *= s.light
    # --- the headlights, one pair for each note --------------------------------------
    for road, along_now, _, power in st["cars"]:
        idx, along = st["roads"][road]
        ahead = along - along_now
        lamp = (np.abs(ahead) < 0.045) | (np.abs(ahead + 0.13) < 0.045)
        beam = np.where((ahead > 0) & (ahead < 0.34), 0.30 * (1 - ahead / 0.34), 0)
        rgb[idx] = np.maximum(rgb[idx], (np.maximum(lamp, beam) * clear[idx] * power * s.hero_light)[:, None] * c["lemon"])
    # --- and the bollard, which doesn't care ---------------------------------------------
    rgb *= clear[:, None]
    rgb += (st["bollard"] * 0.55 * (0.15 + 0.85 * s.light))[:, None] * c["steel"]
    rgb += (st["band"] * (0.5 + 0.5 * s.hero_light))[:, None] * c["band"]
