"""The river they buried under the high street, still running. The top of the cube is dry black tarmac with one iron
grating in its front edge, and through the bars slips a glint of eel-green water whenever somebody speaks. Below, the
river streams along the floor and every kick licks it up the inside of the posts, wet brick showing red above it,
while pale feet step across the road without noticing. In a breakdown it sinks to a trickle and drips.
The drop is the road being torn open from one end to the other: daylight falls in through the gap and the river
stands up blue-white in the posts, leaping from one side of the street to the other and spilling over the top.
The next drop tears it from the other end, and later the whole river climbs out and runs round the shopfront."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Live Stream (Original Mix)", "artist": "Mark Knight, Rene Amesz, Green Velvet", "bpm": 122, "seconds": 402}
SWATCHES = {"eel": "#18e848", "deep": "#006b3c", "brick": "#e02408", "foot": "#ffc890", "day": "#a8dcff", "stream": "#2f8cff"}
KNOBS = {"river": Knob(1.0, 0, 1.4), "road": Knob(1.0, 0, 1.4)}
PADS = {"flood": Pad("fire", "day")}
WIDE = 2.6
SLOTS = 7


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def setup(cube):
    x, y, z = np.clip(cube.xyz.T / 1.3, -1.04, 1.04).astype(np.float32)
    g = Place(cube)
    # Water: streaks, long the way it runs, a different one for every strip
    far = np.minimum(np.arange(512), 512 - np.arange(512))
    grain = np.fft.irfft(np.fft.rfft(cube.rng.standard_normal((32, 512))) * np.fft.rfft(np.exp(-np.square(far / 5.0))), 512)
    order = np.argsort(np.argsort(grain, axis=1), axis=1) / 511.0
    water = np.clip((order - 0.30) / 0.25, 0, 1).astype(np.float32)
    lane = (g.run * 7) % 32
    front = z > 0.6
    turn = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, x + 1, 5 - x), np.where(x > 0, 3 - z, 7 + z))  # 0-8, left to right in front
    column = g.post | g.corner
    top, low = (y > 0) & ~column, (y < 0) & ~column
    up = (y + 1) / 2
    slot = np.floor((x + 0.7) / 1.4 * SLOTS)
    place = ((x + 0.7) / 1.4 * SLOTS) % 1.0
    grate = np.where(top & front & (slot >= 0) & (slot < SLOTS) & (np.abs(place - 0.5) < 0.31), slot, -1).astype(int)
    # The river's way out: up the left post, along the shopfront, down the right one and back under it
    way = np.where(column, np.where(x < 0, up, 3 - up), np.where(y > 0, 1.5 + x / 2, 3.5 - x / 2))
    course = (np.floor(up * 22) % 2 == 0)  # rows of brick
    return {"hero": Hero("voice", 280, 1500), "score": Score(), "x": x, "z": z, "up": up, "front": front, "turn": turn, "column": column,
            "top": top, "low": low, "grate": grate, "way": way, "water": water, "lane": lane, "course": course,
            "roof": (y > 0.6) & ~g.post, "post": np.where(x < 0, 0, 1) + np.where(z > 0, 0, 2), "rim": 1 - np.abs(x),
            "level": np.full(4, 0.2), "wet": np.full(4, 0.2), "leap": np.zeros(4), "flow": 0.0, "climb": 0.0, "tear": 0.0,
            "open": 0.0, "feet": [], "step": 0, "beat": 0, "slots": np.zeros(SLOTS + 1), "next": 0, "drips": [], "loop": 0.0, "pump": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["feet"].clear(), st["drips"].clear()
        st["open"] = st["tear"] = 0.0
    alive = min(1.0, 3 * f.energy + 0.1)
    way = -1 if f.reverse else 1
    up, post, col = st["up"], st["post"], st["column"]
    storm = s.storm > 0.6
    busy = s.drive > 0.4
    if s.drop:
        st["tear"] = 0.0
        st["beat"] = 0
    if ear.beat:
        st["beat"] += 1
    n = st["beat"]
    act = (s.scene + s.drops - 1) % 3 if storm else -1
    st["open"] += ((1.0 if storm else 0.0) - st["open"]) * (1 - np.exp(-beats / (0.12 if storm else 1.5)))
    st["tear"] = min(9.0, st["tear"] + beats)
    st["pump"] = 1.0 if ear.beat and busy else st["pump"] * np.exp(-beats / 0.45)

    # How high the water stands in each post
    rest = 0.16 if busy else 0.05
    fall = np.exp(-beats / (0.75 if storm else 0.55))
    st["leap"] *= fall
    if ear.beat and busy or f.pad["flood"].pressed:
        if storm:
            st["leap"][[0, 3] if n % 2 else [1, 2]] = 1.0  # from one side of the street to the other
            if act == 2 or s.drop or f.pad["flood"].pressed:
                st["leap"][:] = 1.0
        else:
            st["leap"][:] = np.maximum(st["leap"], [0.52, 0.40, 0.40, 0.52] if n % 2 else [0.40, 0.52, 0.52, 0.40])
    goal = rest + (0.95 if storm else 1.0) * st["leap"] * (1 if busy else 0.3)
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / 0.09))
    st["wet"] = np.maximum(st["level"], st["wet"] - beats * 0.13)

    st["flow"] += way * beats * (26 + 30 * st["pump"]) * (1.5 if storm else 1.0 if busy else 0.45)
    st["climb"] += way * beats * (60 if storm else 26)
    streak = st["water"][st["lane"], np.where(col, up * 130 - st["climb"], st["turn"] * 55 - st["flow"]).astype(int) % 512]

    # The river: along the floor, and up the posts
    level = st["level"][post]
    in_post = col * np.clip((level - up) / 0.03 + 0.5, 0, 1)
    body = 0.05 + 0.95 * streak
    bright = alive * k["river"]
    blend = float(np.clip(st["open"], 0, 1))
    tone = c["eel"] * (1 - blend) * 0.62 + c["stream"] * blend * 0.95
    flood = st["low"] * (0.55 + 0.45 * st["pump"] if busy else 0.45) + in_post * (0.95 if busy else 0.6)
    if act == 1:  # out of its bed and round the shopfront
        flood *= np.where(st["front"], 0.12, 0.8)
    rgb += tone * (flood * body * bright)[:, None]
    # Wet brick, red in its courses, from the water up to where the last wave reached
    wet = st["wet"][post]
    bricks = col * st["course"] * (up > level) * np.clip((wet + 0.10 - up) / 0.05, 0, 1)
    rgb += c["brick"] * (bricks * (0.75 - 0.35 * blend) * alive)[:, None]

    if not storm and s.calm > 4:  # nothing but drips off the brick, on the front
        if (ear.snap or ear.kick) and len(st["drips"]) < 6:
            st["step"] += 1
            st["drips"].append([0.92, 0.0, st["step"] % 2])
        for d in st["drips"]:
            d[1] += beats * 0.9
            d[0] -= beats * d[1]
            fallen = col & (post == d[2])
            tail = np.clip(1 - (up - d[0]) / 0.30, 0, 1) * (up >= d[0])
            rgb += c["eel"] * (fallen * tail * 0.9 * alive)[:, None]
        st["drips"] = [d for d in st["drips"] if d[0] > -0.1]
    elif st["drips"]:
        st["drips"].clear()

    # Feet over the top, one step a beat, some going each way
    if ear.beat and not storm and (busy or n % 2 == 0):
        for foot in st["feet"]:
            foot[0] += foot[1] * 0.36
            foot[2] = 1.0
        st["feet"] = [foot for foot in st["feet"] if abs(foot[0]) < 1.2]
        if n % 4 == 0:
            side = 1 if n % 8 else -1
            st["feet"].append([-1.05 * side, side, 1.0])
    if storm:
        st["feet"].clear()
    for foot in st["feet"]:
        foot[2] *= np.exp(-beats / 0.6)
        sole = st["roof"] & st["front"] & (np.abs(st["x"] - foot[0]) < 0.10)
        rgb += c["foot"] * (sole * (0.25 + 0.75 * foot[2]) * 0.8 * alive * k["road"])[:, None]

    if blend > 0.02:
        # Torn from one end to the other, and the daylight comes down through the gap
        side = 1 if s.drops % 2 else -1
        edge = -1.1 + 2.2 * smooth(st["tear"] / 1.5) + (0.3 if st["tear"] > 1.5 else 0)
        along = st["x"] * side
        gap = np.clip((edge - along) / 0.05, 0, 1) * blend
        shaft = 0.35 + 0.65 * st["pump"]
        # Over the top: spray runs in from the post that has just leapt
        over = np.clip((st["leap"][post] * 1.25 - st["rim"]) / 0.08, 0, 1)
        sky = st["top"] * (0.10 + (0.9 * over if act != 1 else 0.05))
        rgb += c["day"] * (gap * sky * shaft * alive * k["road"])[:, None]
        blade = np.clip(1.5 - np.abs(along - edge) / 0.09, 0, 1) * (st["tear"] < 1.6)
        rgb += c["day"] * (blade * alive)[:, None]
        fallen = np.clip(1 - (1 - up) / (0.1 + 1.2 * smooth(st["tear"] / 2)), 0, 1) * np.exp(-max(0.0, st["tear"] - 1) / 1.5)
        rgb += c["day"] * (gap * col * fallen * 0.8 * alive)[:, None]
    if act == 1:
        st["loop"] = (st["loop"] + way * beats * (0.5 + 0.9 * st["pump"])) % 4.0
        behind = (st["loop"] - st["way"]) % 4.0
        snake = st["front"] * np.clip((2.3 - behind) * 4, 0, 1)
        head = np.clip(1.5 - behind / 0.12, 0, 1) * st["front"]
        rgb += c["stream"] * (snake * (0.35 + 0.65 * streak) * bright)[:, None]
        rgb += c["day"] * ((head + 0.35 * snake * streak * st["pump"]) * bright)[:, None]
    rgb *= s.light

    # The voice: a glint through the bars, a slot for every word. In daylight it's the white crest of the water.
    if h.note:
        st["next"] = (st["next"] + 3) % SLOTS
        st["slots"][st["next"]] = 1.0
    st["slots"] *= np.exp(-beats / 0.8)
    st["slots"][-1] = 0.0
    glint = (0.16 + 0.35 * h.level + 0.8 * st["slots"][st["grate"]]) * (st["grate"] >= 0)
    power = alive * s.hero_light
    rgb += (c["eel"] + 0.25 * c["day"]) * (glint * (0.5 + 0.5 * streak) * power * (1 - blend))[:, None]
    crest = col * np.clip(1.4 - np.abs(up - level) / (0.05 + 0.05 * h.level), 0, 1)
    pale = c["day"] if blend > 0.5 else 0.6 * c["eel"] + 0.4 * c["day"]
    rgb += pale * (crest * power * (0.45 + 0.55 * max(h.level, st["pump"])) * (0.0 if act == 1 else 1.0))[:, None]
    f.light("flood", c["day"], 0.2 + 0.8 * st["pump"])
