"""A black leather glove pulling tight on a steering wheel, at night, in the rain.

A red neon tube runs round the front of the cube. Dark fingers close over it one at a time, half on each side,
until only slivers show between the knuckles, and each kick squeezes them. The voice heats the neon from blood red to white
hot, and each syllable burns through one gap. When the fist opens, the red tears back along the roof as
two tail lights, split from the middle of the front, and runs down the front posts as if they were wet.
Then cold headlights come the other way along the floor. Later the fingers drum on the wheel.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Starboy", "artist": "The Weeknd, Daft Punk", "bpm": 186.0, "seconds": 230}
SWATCHES = {"blood": "#ff0818", "hot": "#ffb0a0", "steel": "#3f6cff", "white": "#dcecff", "deep": "#5a0010"}
FINGERS = 16  # round the front, four to a side


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.80
    # once round the front face: 0-1 top, 1-2 right, 2-3 bottom, 3-4 left
    side = np.select([(y >= np.abs(x)), (x >= np.abs(y)), (-y >= np.abs(x))], [0, 1, 2], 3)
    way = np.select([side == 0, side == 1, side == 2], [(x + 1) / 2, (1 - y) / 2, (1 - x) / 2], (y + 1) / 2)
    lap = (side + np.clip(way, 0, 0.9999)) * 4
    finger = lap.astype(int) % FINGERS
    knuckle = np.abs(lap % 1.0 - 0.5) * 2  # 0 in the middle of a finger, 1 in the gap between two
    # how far a tail light has gone from the middle of the front: out, back along the side, in behind
    road = np.where(front, np.abs(x), np.where(z < -0.8, 4 - np.abs(x), 1 + (1 - z)))
    drip = 1 + (1 - y)  # down a front post
    fpost = front & (np.abs(x) > 0.8) & (np.abs(y) < 0.85)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "front": front, "finger": finger,
            "knuckle": knuckle, "road": road.astype(np.float32), "drip": drip.astype(np.float32), "fpost": fpost,
            "roof": (y > 0.8), "floor": (y < -0.8), "grip": np.zeros(FINGERS), "flare": np.zeros(FINGERS), "gap": 0,
            "run": 0.0, "thump": 0.0, "crack": 0.0, "heat": 0.0, "burst": 9.0, "step": 0, "rain": 0.0, "open": 0.0,
            "order": np.array([0, 3, 1, 2])}


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span / 2  # the song is counted at double time: this is half of that
    alive = min(1.0, 3 * f.energy)
    v["thump"] = 1.0 if ear.kick else v["thump"] * np.exp(-beats / 0.40)
    v["crack"] = 1.0 if ear.snap else v["crack"] * np.exp(-beats / 0.40)
    loud = s.drive
    v["heat"] += (h.level - v["heat"]) * (1 - np.exp(-dt / 0.07))
    if ear.beat:
        v["step"] += 1
    if s.drop:
        v["burst"], v["run"] = 0.0, 0.0
    v["burst"] += beats
    # the drop opens the fist, then every eight bars: road, glove, road with traffic, drumming fingers
    scene = s.scene % 4 if s.drops and loud > 0.35 else 1
    driving = scene in (0, 2)
    v["open"] += (float(driving) - v["open"]) * (1 - np.exp(-beats / 0.25))
    road_on = v["open"]

    # --- the glove: which fingers are down
    beat = v["step"] // 2  # real beats
    grip = v["grip"]
    if driving:
        goal = np.zeros(FINGERS)
    elif scene == 3:  # drumming, little finger to first, over and over
        goal = np.where((np.arange(FINGERS) % 4 + v["step"]) % 4 < 2, 1.0, 0.25)
    else:
        down = beat % 8 if loud > 0.35 else beat % 16 / 2
        goal = (v["order"][np.arange(FINGERS) % 4] < down).astype(float)
        if s.togo < 16:
            goal = np.maximum(goal, float(s.togo < 14))
    fast = np.where(goal > grip, 0.12, 0.35)
    grip += (goal - grip) * (1 - np.exp(-beats / fast))
    squeeze = 0.80 + 0.13 * v["thump"] - 0.45 * v["crack"] * loud * (s.togo > 90)
    if s.togo < 14:
        squeeze = 0.90
    cover = (grip * squeeze)[v["finger"]]
    shown = np.clip((v["knuckle"] - cover) / 0.05, 0, 1) * v["front"]
    if h.note:  # each syllable burns through the next gap along
        v["gap"] = (v["gap"] + 5) % FINGERS
        v["flare"][v["gap"]] = 1.0
    v["flare"] *= np.exp(-beats / 0.6)
    warm = float(np.clip(0.75 * v["heat"], 0, 1))
    neon = c["blood"] * (1 - 0.35 * warm) + c["hot"] * (0.35 * warm)
    low = 0.30 + 0.45 * loud
    rgb += neon * (shown * (low + 0.45 * v["heat"] + 0.35 * v["thump"] * loud) * alive * (1 - 0.92 * road_on))[:, None]
    # street light sliding over the knuckles
    v["rain"] += beats
    ridge = np.clip(1.4 - np.abs(v["knuckle"] - 0.10) / 0.10, 0, 1) * grip[v["finger"]] * v["front"]
    slide = np.square(np.sin(np.pi * (g.x * 0.5 + g.y * 0.35 - 0.25 * v["rain"])))
    rgb += c["steel"] * (ridge * slide * (0.35 + 0.65 * v["crack"]) * alive * (1 - road_on))[:, None]
    # behind the glove the sleeves run back along the roof and floor, a band for each kick
    sleeve = ~v["front"] & (v["roof"] | v["floor"])
    cuff = np.clip(1.5 - np.abs(v["road"] - 1.1 - 2.4 * (1 - v["thump"])) / 0.30, 0, 1)
    stitch = (v["road"] * 2.5) % 1.0 < 0.62
    rgb += c["blood"] * (sleeve * (cuff * v["thump"] * 0.8 + stitch * (0.26 + 0.2 * v["heat"])) * loud * alive * (1 - road_on))[:, None]

    # --- the road: tail lights away along the roof, headlights towards us along the floor
    if road_on > 0.02:
        v["run"] += beats * (1.7 + 0.5 * (scene == 2) + 0.4 * (s.drops > 1))
        run = v["run"]
        away = v["road"]
        lamp = (run - away) % 2.0  # since a lamp went by; a new pair leaves the middle again and again
        seen = np.clip((run - away) / 0.05, 0, 1)
        tail = np.clip(lamp / 0.04, 0, 1) * np.clip((1.50 - lamp) / 0.4, 0, 1) * seen
        head = np.clip(1.4 - np.abs(lamp - 0.13) / 0.14, 0, 1) * seen
        push = 0.55 + 0.45 * v["thump"] + 0.30 * v["heat"]
        rgb += c["blood"] * (v["roof"] * tail * push * road_on)[:, None]
        rgb += c["hot"] * (v["roof"] * head * road_on * 1.1)[:, None]
        # the wet: the same red running down the front posts, broken up by ripples
        wet = (run - v["drip"]) % 2.0
        ripple = (np.sin(23 * g.y + 9 * v["rain"]) > -0.35 + 0.9 * (1 - v["heat"]) - 0.6 * v["thump"])
        down = np.clip((1.45 - wet) / 0.4, 0, 1) * np.clip((run - v["drip"]) / 0.05, 0, 1)
        rgb += c["blood"] * (v["fpost"] * ripple * down * push * road_on)[:, None]
        if scene == 2:  # traffic
            near = (run * 0.8 + away) % 2.0
            beam = np.clip(near / 0.04, 0, 1) * np.clip((0.75 - near) / 0.15, 0, 1)
            rgb += c["white"] * (v["floor"] * beam * (0.45 + 0.6 * v["crack"]) * road_on)[:, None]
        else:  # its reflection in the road
            rip = np.sin(19 * (g.x + g.z) - 7 * v["rain"]) > 0.0
            rgb += c["blood"] * (v["floor"] * tail * rip * 0.7 * push * road_on)[:, None]
        # the snare is a street lamp overhead: the two front top corners and the lintel's ends
        lampost = v["front"] & (np.abs(g.x) > 0.55) & (np.abs(g.y) > 0.8)
        rgb += c["steel"] * (lampost * v["crack"] * road_on * 0.9)[:, None]
    # the fist bursts open: red tears out of the middle of the front
    if v["burst"] < 1.2:
        out = np.minimum(v["road"], v["drip"])
        torn = np.clip((v["burst"] * 4 - out) / 0.05, 0, 1) * np.clip((1.2 - v["burst"]) / 0.4, 0, 1)
        rgb += c["blood"] * (torn * v["front"] * 0.9)[:, None]
    rgb *= s.light

    # --- the voice, burning through one gap at a time
    hot = v["flare"][v["finger"]] * np.clip((v["knuckle"] - 0.55) / 0.06, 0, 1) * v["front"]
    rgb *= (1 - 0.8 * hot * h.shine)[:, None]
    rgb += (c["hot"] * 0.9 + c["white"] * 0.25) * (hot * (0.45 + 0.75 * h.level) * s.hero_light)[:, None]
