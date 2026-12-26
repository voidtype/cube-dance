"""A river changing its course on an old chart. The land is sepia contour lines; a turquoise river winds in from
the back, along two edges of the front face and out again, with a foam crest rolling down it on every kick. Each
clap shoves the contours along a notch and throws a gold bank outward from the bend the water is leaning on, and
every sung word is a lantern boat riding the current. Before a drop the river is dammed and shrinks back to its
spring. Then it bursts through a corner, floods a new way down and leaves the old bed dry and black. It moves
again every eight bars, splits round both sides of the front, and by the second drop the plain is under water."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Liquid Spirit (Claptone Remix)", "artist": "Gregory Porter", "bpm": 121, "seconds": 384}
SWATCHES = {"water": "#00d8b8", "deep": "#005c78", "foam": "#d8fff4", "sepia": "#b8621c", "gold": "#ffb030",
            "lantern": "#fff0c4"}
# Corners in the order the water meets them. Each course crosses the front along two edges.
COURSES = ((2, 3, 7, 5, 4), (2, 3, 1, 5, 4), (6, 7, 3, 1, 0), (6, 7, 5, 1, 0))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ways = []
    for course in COURSES:
        way = np.full(cube.n, -99.0, np.float32)
        for leg, (a, b) in enumerate(zip(course, course[1:])):
            idx, along = cube.route(a, b)
            new = way[idx] < -9
            way[idx[new]] = leg + along[new]
        ways.append(way)
    land = 0.55 * np.sin(2.1 * x + 0.8 * z) + 0.45 * np.cos(1.9 * y - 1.3 * x) + 0.35 * z * y + 0.2 * np.sin(4 * y + z)
    chart = np.flatnonzero((z > 0.7) | (at.lane < np.where(z > -0.7, 0.5, 0.25)))  # fewer lines further back
    beds = [np.flatnonzero(w > -9) for w in ways]
    return {"hero": Hero("voice", 160, 900), "score": Score(), "at": at, "ways": ways, "land": (land[chart] * 4.5).astype(np.float32), "chart": chart, "beds": beds,
            "bends": [(at.gaps[:, c[2]] * 2.6).astype(np.float32) for c in COURSES],
            "wave": 0.05 * np.sin(5 * x + 2 * z), "now": 0, "old": 3, "age": 9.0, "seen": 0, "flow": 0.0,
            "crests": [], "boats": [], "gap": 9.0, "push": 0.0, "goal": 0.0, "clap": 9.0, "wide": 0.5}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["crests"].clear(), st["boats"].clear()
        st.update(age=9.0, seen=0, clap=9.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    st["age"] += b
    st["clap"] += b
    st["gap"] += b
    st["flow"] += b * (0.55 + 0.6 * drive + 0.5 * ear.rumble * storm)

    # --- a new course: on the drop, and every eight bars while the beat is on
    if s.drop or s.scene != st["seen"] and drive > 0.5 and s.togo > 16:
        st["old"], st["now"], st["age"] = st["now"], (st["now"] + 1) % 4, 0.0
        st["crests"].clear(), st["boats"].clear()
    st["seen"] = s.scene
    way, bed = st["ways"][st["now"]], st["ways"][st["old"]]
    dammed = float(np.clip(1 - s.togo / 16, 0, 1))
    head = min(4.3, 1.4 * st["age"] + 0.6) * (1 - 0.85 * dammed)

    # --- the land
    if ear.snap and st["clap"] > 0.8:
        st["clap"] = 0.0
        st["goal"] += 0.5
    st["push"] += (st["goal"] - st["push"]) * (1 - np.exp(-b / 0.15))
    chart = st["chart"]
    drawn = (st["land"] - float(st["push"] + 0.03 * st["flow"])) % 1.0 < 0.27
    if st["age"] <= 28:  # nothing grows in the old bed for a while
        drawn &= bed[chart] < -9
    rgb[chart[drawn]] += c["sepia"] * float((0.45 + 0.25 * storm + 0.20 * ear.crack) * (1 - 0.7 * dammed) * alive)
    if st["clap"] < 1.6:
        out = 0.15 + 1.5 * st["clap"]
        bank = skin(st["bends"][st["now"]] - out, 0.20 + 0.08 * storm)
        hit = np.flatnonzero(bank)
        rgb[hit] += c["gold"] * (bank[hit] * (1 - st["clap"] / 1.6) * (0.45 + 0.55 * drive) * alive)[:, None]

    # --- the river
    st["wide"] += (0.50 + 0.20 * drive + 0.40 * storm - st["wide"]) * (1 - np.exp(-b / 1.0))
    wet = (way > -9) & (way < head) & (at.lane < st["wide"])
    split = storm > 0.7 and s.scene % 3 == 1
    if split:  # round both sides of the front at once
        twin = st["ways"][st["now"] ^ 1]
        fork = (twin > -9) & (twin < head) & (way < -9) & (at.lane < 0.8)
        way, wet = np.where(fork, twin, way), wet | fork
    drain = (bed > 1.4 * st["age"]) & (st["age"] < 4)
    if s.drops and s.drops % 2 == 0 and storm > 0.5:  # the plain goes under
        top = 0.16 + 0.16 * ear.thump + st["wave"] * np.sin(1.5 * st["flow"])
        flood = inside((at.up - top) * 2.6, 0.03) * (at.z > -0.6) * storm
        rgb *= (1 - flood)[:, None]
        rgb += c["water"] * (flood * ~wet * 0.55 * alive)[:, None]
    on = np.flatnonzero(wet)
    here = way[on]
    ripple = (2.5 * here - float(1.6 * st["flow"])) % 1.0 < 0.62
    rgb[on] = np.where(ripple[:, None], c["water"], c["deep"] * 0.2) * float((0.70 + 0.30 * ear.thump * drive) * alive)
    rgb[drain & ~wet] += c["deep"] * (0.7 * alive)
    if ear.beat and drive > 0.4:
        st["crests"] = st["crests"][-2:] + [0.7]
    foam = np.zeros(len(on), np.float32)
    for i, place in enumerate(st["crests"]):
        st["crests"][i] = place + 1.3 * b
        behind = float(place) - here
        foam = np.maximum(foam, (behind > 0) & (behind < 0.14 + 0.14 * storm))
    if head < 4.3 and dammed == 0:
        foam = np.maximum(foam, here > head - 0.35)
    foam = foam * float((0.55 + 0.45 * storm) * alive)
    st["crests"] = [p for p in st["crests"] if p < 4.4]
    rgb[on] += c["foam"] * foam[:, None]
    if s.since < 2:  # the corner it cuts through
        burst = skin(st["bends"][st["now"]] - 1.7 * s.since, 0.35) * (1 - s.since / 2)
        rgb += c["foam"] * (burst * alive)[:, None]
    rgb *= s.light

    # --- the voice: lantern boats
    if h.note and st["gap"] > 0.9:
        st["gap"] = 0.0
        st["boats"] = st["boats"][-3:] + [0.9]
    track = st["beds"][st["now"]]
    cover = np.zeros(len(track), np.float32)
    for i, place in enumerate(st["boats"]):
        st["boats"][i] = place + 0.85 * b
        off = np.abs(st["ways"][st["now"]][track] - float(place))
        cover = np.maximum(cover, np.clip((0.11 + 0.04 * h.level - off) * 25, 0, 1))
    st["boats"] = [p for p in st["boats"] if p < 3.3]
    rgb *= float(1 - 0.25 * h.shine)
    rgb[track] *= (1 - cover)[:, None]
    rgb[track] += c["lantern"] * (cover * (0.8 + 0.2 * h.level) * s.hero_light * alive)[:, None]
