"""The cube is a well, sunk along its long diagonal. A scrap of daylight sits at its mouth, courses of
broken stone slide past as we fall, and pebbles drop from the mouth to the corner at the bottom, where
the kick makes black water ring. Something lives in that corner.

Four ideas. The stones: slices across the diagonal, so each ring is born a small triangle, opens to a
hexagon and closes again, split by mortar. The eye: a hard shell of iris round a black pupil, cut by two
lids; the bass is its muscle, so every growl throws the pupil wide. The pebble: one white point
falling down the edges. The arms: three crooked limbs that feel their way out of the bottom corner.
Intro: daylight shrinks, pebbles fall. First drop: the daylight goes out and a sick yellow-green eye
opens at the bottom, then we fall, then arms come up, then small eyes answer in the other corners.
Breakdown: still, tilted water, and a slit that's not quite shut. Second drop: it's out. The well
runs upside down and the eye hangs over the crowd, red, with a second eye across from it.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "The Hole", "artist": "Tom Finster", "bpm": 171.92, "seconds": 315}
SWATCHES = {"stone": "#5f86a8", "sky": "#dff4ff", "water": "#0a2cff", "bile": "#b4ff00",
            "deep": "#007a4a", "blood": "#ff1408", "bruise": "#7a0050", "hot": "#fff3b0"}
KNOBS = {"fall": Knob(1.0, 0.2, 2.5), "eye": Knob(1.0, 0.3, 1.5)}
PADS = {"blink": Pad("fire", "sky"), "stare": Pad("hold", "bile"), "pebble": Pad("fire", "stone")}
EDGE = 2.6


def setup(cube):
    corners = np.asarray(cube.corner_xyz)
    # The bottom of the well is a low corner; its mouth is the one farthest away
    low = int(np.argmin(corners @ np.array([0.2, 1.0, -0.3])))
    xyz = cube.xyz.astype(np.float32)
    axis = corners[low ^ 7] - corners[low]
    long = np.linalg.norm(axis)
    axis = axis / long
    side = np.cross(axis, [0, 1, 0])
    side /= np.linalg.norm(side)
    up = np.cross(side, axis)
    walks = [[(low, low ^ a), (low ^ a, low ^ a ^ b), (low ^ a ^ b, low ^ 7)]
             for a, b in ((4, 2), (2, 1), (1, 4))]
    limbs = []
    for legs in walks:  # each arm: every light on its way and how many edges along it is
        idx, along = zip(*((cube.route(*leg)[0], cube.route(*leg)[1] + i) for i, leg in enumerate(legs)))
        limbs.append((np.concatenate(idx), np.concatenate(along).astype(np.float32)))
    gap = np.stack([np.linalg.norm(xyz - c, axis=1) for c in corners], 1).astype(np.float32)
    lid = np.stack([np.abs((xyz - c) @ up) for c in corners], 1).astype(np.float32)
    iris = np.arctan2(xyz @ side, xyz @ up) / TAU
    deep = ((xyz - corners[low]) @ axis / long).astype(np.float32)
    # Courses pack together towards the bottom, like looking down a real well
    return {"deep": (deep, 1 - deep), "well": (np.log2(0.16 + deep), np.log2(1.16 - deep)), "hero": Hero("bass", 45, 260), "score": Score(), "low": low, "corners": corners, "limbs": limbs,
            "out": False, "turn": (iris % 1.0).astype(np.float32), "gap": gap, "lid": lid,
            "fleck": (0.55 + 0.45 * np.sign(np.sin(37 * TAU * iris))).astype(np.float32), "xyz": xyz,
            "slide": 0.0, "pupil": 0.3, "open": 0.0, "blink": 9.0, "ripples": [], "pebbles": [], "count": 0,
            "reach": np.zeros(3), "arm": 0, "small": np.zeros(8), "pick": 0, "still": 0.0, "sway": 0.0,
            "from": low, "to": low, "gone": 1.0, "next": 0.0}


def stones(s, depth, spread, thick):
    """Courses of stone, tighter towards the bottom like looking down a real well."""
    far = depth * spread - s["slide"]
    course = np.floor(far)
    part = far - course
    wall = part < thick
    around = s["turn"] * 3 + 0.5 * (course % 2)
    worn = 0.55 + 0.45 * (course * 0.618 % 1.0)
    return wall * (around % 1.0 > 0.09) * worn


def paint(rgb, colour, amount):
    """Add a colour, touching only the lights that get any."""
    lit = np.flatnonzero(amount)
    rgb[lit] += colour * amount[lit, None]


def eye(s, gap, lid, pupil, width, opening):
    """Iris and the hot rim of the pupil, both cut by the lids."""
    seen = np.clip((opening * 1.9 - lid) * 14, 0, 1)
    iris = np.clip((gap - pupil) * 25, 0, 1) * np.clip((pupil + width - gap) * 25, 0, 1)
    rim = np.clip(1.6 - np.abs(gap - pupil) / 0.05, 0, 1)
    return iris * seen, rim * seen


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["ripples"], s["pebbles"] = [], []
        s["reach"][:] = s["small"][:] = 0
        s["from"] = s["to"] = s["low"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["out"] = False
    if sc.drop:  # past the middle of the song, or the second time if the deck can't say
        far = f.track.progress if f.track else None
        s["out"] = sc.drops >= 2 if far is None else far > 0.5
    out = s["out"]  # it has climbed out
    storm, drive = sc.storm, sc.drive
    calm = min(1.0, sc.calm / 8) * (1 - drive)
    scene = sc.scene % 4 if storm > 0.4 else -1
    if out and scene >= 0:
        scene = (0, 3, 2, 1)[scene]
    home = s["low"] ^ (7 if out and storm > 0.3 else 0)
    way = -1 if f.reverse else 1
    depth = s["deep"][home != s["low"]]
    look = s["well"][home != s["low"]]
    iris_c, dark_c = (c["blood"], c["bruise"]) if out else (c["bile"], c["deep"])

    # --- falling: the stones ------------------------------------------------------
    pull = 0.10 + 0.16 * drive + (0.45 if scene == 1 else 0.15) * storm * (0.4 + h.level)
    s["slide"] = (s["slide"] + way * beats * pull * f.knob["fall"]) % 840.0
    wall = stones(s, look, 1.7 if sc.drops else 1.15, 0.24 if scene != 1 else 0.40)
    much = (0.62 + 0.35 * ear.thump * drive) * (1 - 0.9 * storm) * (1 - 0.8 * calm)
    if scene == 1:
        much = 0.95
    reached = np.clip(1.4 - depth, 0.25, 1)  # they come out of the dark as they rise
    tone = c["stone"] if scene != 1 else c["stone"] * 0.35 + iris_c * 0.65
    paint(rgb, tone, wall * much * alive * (reached if scene == 1 else 1.0))

    # --- daylight at the mouth, smaller the longer we fall --------------------------
    coin = 0.85 - 0.45 * min(1.0, sc.opened / 96)
    far = s["gap"][:, s["low"] ^ 7]
    day = (1 - storm) * (0.25 if sc.drops else 1.0) * alive
    if day > 0.01:
        paint(rgb, c["sky"], (far < coin) * day * (0.55 + 0.25 * ear.air))

    # --- pebbles, and the water at the bottom ------------------------------------------
    if ear.beat and storm < 0.4:
        s["count"] += 1
        if s["count"] % 4 == 1:
            s["pebbles"].append([0.0, s["count"] // 4 % 3])
    if f.pad["pebble"].pressed:
        s["pebbles"].append([0.0, s["count"] % 3])
    if (ear.beat and storm < 0.4 and drive > 0.4) or (scene == 2 and ear.beat):
        s["ripples"].append([0.0, 0.7])
    for one in s["pebbles"]:
        one[0] += beats
        fallen = 3 * min(1.0, one[0] / 4) ** 1.7
        idx, along = s["limbs"][one[1]]
        behind = along - (3 - fallen)
        rgb[idx] += c["sky"] * ((behind > 0) * np.clip(1 - behind / (0.10 + 0.12 * fallen), 0, 1) * 1.4)[:, None]
        if one[0] >= 4:
            s["ripples"].append([0.0, 1.2])
    s["pebbles"] = [p for p in s["pebbles"] if p[0] < 4][-4:]
    near = s["gap"][:, home]
    for one in s["ripples"]:
        one[0] += beats
        ring = np.abs(near - 0.25 - 0.40 * one[0]) < 0.07
        paint(rgb, c["water"], ring * one[1] * np.exp(-one[0] / 1.2) * (1 - 0.6 * storm) * 1.6)
    s["ripples"] = [r for r in s["ripples"] if r[0] < 5][-6:]

    # --- the breakdown: a tilting sheet of black water with one bright skin -----------
    s["sway"] = (s["sway"] + way * beats / 32) % 1.0
    if calm > 0.01:
        a = TAU * s["sway"]
        lean = s["xyz"] @ np.array([0.42 * np.cos(a), 1.0, 0.42 * np.sin(a)], np.float32)
        level = -0.55 + 0.75 * np.sin(a * 2) + 0.05 * np.sin(5 * s["xyz"][:, 0] + 6 * a)
        paint(rgb, c["water"], (np.abs(lean - level) < 0.09) * calm * alive * 1.1)
        under = (lean < level - 0.35) & (sc.drops > 0) & (np.sin(TAU * (3 * s["turn"] + 4 * s["sway"]) + 9 * lean) > 0.86)
        paint(rgb, c["deep"], under * calm * alive * 0.6)

    # --- arms -----------------------------------------------------------------------------
    if scene == 2 and h.note:
        s["arm"] = (s["arm"] + 1) % 3
    for i in range(3):
        goal = 0.0
        if scene == 2:
            goal = 1.0 + 1.75 * h.level if i == s["arm"] else 0.75 + 0.35 * ear.thump
        s["reach"][i] += (goal - s["reach"][i]) * (1 - np.exp(-beats / (0.18 if goal > s["reach"][i] else 0.9)))
        r = s["reach"][i]
        if r > 0.03:
            idx, along = s["limbs"][i]
            if home != s["low"]:
                along = 3 - along
            on = along < r
            joints = (along * 5 - 0.5 * r) % 1.0 > 0.28  # knuckles
            tip = np.clip(1 - (r - along) / 0.16, 0, 1) * on
            rgb[idx] += dark_c * (on * joints * 0.75)[:, None] + iris_c * (tip * 1.2)[:, None]

    # --- little eyes answering --------------------------------------------------------------
    s["small"] *= np.exp(-beats / 1.3)
    if scene == 3 and (ear.snap or ear.beat):
        s["pick"] = (s["pick"] + 3) % 8
        for k in (s["pick"], s["pick"] ^ 7):
            s["small"][k] = 1.0
    for k in np.flatnonzero(s["small"] > 0.05):
        if k != home:
            v = float(s["small"][k])
            i, r = eye(s, s["gap"][:, k], s["lid"][:, k], 0.18 + 0.16 * h.level, 0.62, min(1.0, 1.6 * v) * 0.55)
            paint(rgb, iris_c, i * 0.8 * min(1, 2 * v))
            paint(rgb, c["hot"], r * v * 0.8)

    rgb *= (1 - 0.45 * h.level * storm) * sc.light

    # --- it looks back ----------------------------------------------------------------------
    s["blink"] += beats
    if f.pad["blink"].pressed or (ear.beat and storm > 0.4 and ear.beats % 16 == 15):
        s["blink"] = 0.0
    lids = min(1.0, abs(s["blink"] - 0.35) / 0.35) if s["blink"] < 0.7 else 1.0
    peep = 0.10 * (sc.drops > 0 or sc.opened > 32) * (0.5 + 0.5 * np.sin(TAU * 2 * s["sway"]))
    goal = 1.0 if storm > 0.4 or f.pad["stare"].held else peep
    s["open"] += (goal - s["open"]) * (1 - np.exp(-beats / (0.5 if goal > s["open"] else 2.0)))
    size = {0: 1.0, 1: 0.45, 2: 0.4, 3: 0.75}.get(scene, 0.35) * f.knob["eye"]
    wide = 0.22 + size * (0.25 + 1.45 * h.level * (0.55 + 0.45 * h.pitch))
    s["pupil"] += (wide - s["pupil"]) * (1 - np.exp(-beats / (0.10 if wide > s["pupil"] else 0.35)))
    width = 0.35 + 0.75 * size
    pair = [home, home ^ 5] if out and scene == 0 else [home]
    for k in pair:
        i, r = eye(s, s["gap"][:, k], s["lid"][:, k], s["pupil"], width, s["open"] * lids)
        glow = sc.hero_light * alive * (0.75 + 0.35 * h.level)
        paint(rgb, iris_c, s["fleck"] * i * glow)
        paint(rgb, dark_c, 0.5 * (1 - s["fleck"]) * i * glow)
        paint(rgb, c["hot"], r * glow)
        if scene == 0:  # the white of the eye isn't white
            white = (s["gap"][:, k] > s["pupil"] + width + 0.14) & (s["lid"][:, k] < 1.5 * s["open"] * lids)
            paint(rgb, dark_c, white * (s["gap"][:, k] < 2.5) * glow * 0.55)
    # The drop: the lids fly apart. The eye is already huge on the first beat, then its black pupil
    # swallows the well from the bottom up. Once it's out, both eyes do it at the same time
    if sc.since < 5 and scene == 0:
        since, two = sc.since, len(pair) > 1
        if two:
            near = np.minimum(near, s["gap"][:, pair[1]])
        edge = (1.7 if two else 2.3) + (0.45 if two else 0.55) * since
        hole = 0.12 + (0.55 if two else 0.75) * since
        fade = float(np.clip((4.8 - since) / 2, 0, 1))
        rgb *= (near < edge)[:, None]
        burst = np.clip((edge - near) * 20, 0, 1) * np.clip((near - hole) * 20, 0, 1) * fade
        flecks = 1 + (s["fleck"] - 1) * min(1.0, since / 2)  # solid at first, then it breaks into an iris
        paint(rgb, iris_c, burst * flecks)
        paint(rgb, c["hot"], (np.minimum(np.abs(near - edge), np.abs(near - hole)) < 0.12) * fade)
    f.light("stare", iris_c, 0.2 + 0.8 * h.level)
