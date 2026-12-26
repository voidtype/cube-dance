"""A nightingale on one branch, at night. Only the top front edge is lit, and the song is written along it as a
sonogram by a moving pen: ticks for short notes, a line for a whistle, low on the beam for low notes and high for
high ones. At a drop the last trill flies off the end of the branch, and the edge across from it starts to answer.
In the drop the two sing at each other over a hard slice of moonlight, dew falls down the trunks with the kicks,
then the song runs round the whole crown of the tree, then every note becomes a bird. The last drops bring dawn.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "07. Hugh Hardie - Nightingale (Original)", "artist": "", "bpm": 174.0, "seconds": 314}
SWATCHES = {"silver": "#e4ecff", "whistle": "#ffd890", "moon": "#2f62ff", "moss": "#16a860", "dusk": "#2a14a8",
            "dawn": "#ff5a4a"}
KNOBS = {"song": Knob(1.0, 0.2, 1.4), "moonlight": Knob(1.0, 0, 1.5)}
PADS = {"bird": Pad("fire", "whistle"), "moon": Pad("hold", "moon")}
# Ways off the branch, as corners. The branch runs from 3 to 7, the one that answers from 6 to 2.
FLIGHTS = ((7, 6, 2), (3, 2, 6), (7, 5, 4, 6), (3, 1, 0, 2))
PAST = 64  # what was sung lately, in eighths of a beat


def setup(cube):
    def way(*stops):
        legs = [cube.route(a, b) for a, b in zip(stops, stops[1:])]
        return np.concatenate([i for i, _ in legs]), np.concatenate([u + k for k, (_, u) in enumerate(legs)])

    leaf = np.zeros(cube.n, np.float32)  # leaves on the two side boughs, in four bunches
    for bunch, (a, b, turn) in enumerate(((7, 6, 0), (3, 2, 1), (7, 6, 2), (3, 2, 3))):
        idx, u = cube.route(a, b)
        on = np.abs((u * 6 + 0.25 * turn) % 1 - 0.5) < 0.17
        leaf[idx[on & ((np.floor(u * 6) % 2 == bunch // 2))]] = bunch % 2 + 1
    idx, u = cube.route(1, 5)  # and the undergrowth along the front, where everybody can see it
    on = np.abs((u * 6) % 1 - 0.5) < 0.30
    leaf[idx[on]] = np.floor(u[on] * 6).astype(int) % 2 + 1
    v = np.clip((cube.xyz[:, 1] - 0.97) / 0.36, 0, 1)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": Place(cube), "v": v, "leaf": leaf,
            "branch": way(3, 7), "reply": way(6, 2), "crown": way(3, 7, 6, 2, 3),
            "trunks": (way(3, 1), way(7, 5)), "ground": way(1, 5), "flights": [way(*x) for x in FLIGHTS],
            "ink": np.zeros(cube.n, np.float32), "tone": np.zeros(cube.n, np.float32), "clock": 0.0,
            "past": np.zeros((PAST, 3)), "birds": [], "dew": [], "hum": 0.0, "side": 0, "perch": 0, "turn": 0.0, "leaves": 0.0, "bunch": 1,
            "answer": 0.0, "last": 0.0, "crowned": False}


def write(s, way, long, was, now, level, pitch, tick):
    """Move a pen along a branch. It wipes the old song just ahead and leaves the new one behind."""
    idx, u = way
    wide = 0.034 if tick else 0.0  # a new note starts with a thick stroke
    new = (u - now + max((now - was) % long, wide)) % long <= max((now - was) % long, wide)
    ahead = (u - now) % long < 0.10 * long
    s["ink"][idx[ahead & ~new]] = 0
    row = np.abs(s["v"][idx] - (0.12 + 0.76 * pitch)) < 0.36
    mark = min(1.0, 0.45 + 0.6 * level) if level > 0.22 else 0.0
    part = idx[new]
    s["ink"][part] = np.where(row[new] | tick, 1.0 if tick else mark, 0.0)
    s["tone"][part] = pitch


def render(f, rgb):
    st, k, c, dt = f.state, f.knob, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["ink"][:] = 0
        st["past"][:] = 0
        st["birds"].clear(), st["dew"].clear()
        st["answer"] = 0.0
    alive = min(1.0, 4 * f.energy)
    storm, scene = s.storm * (s.drops > 0), s.scene % 3
    late = s.drops >= 2
    was = st["clock"]
    now = st["clock"] = was + beats
    pitch = float(np.clip(h.pitch, 0, 1))
    level = float(h.level)

    # What the other bird will repeat, four beats from now
    a, b = int(was * 8), int(now * 8)
    for j in range(a + 1, min(b, a + PAST) + 1):
        st["past"][j % PAST] = 0
    here = st["past"][b % PAST]
    here[0], here[1], here[2] = max(here[0], level), pitch, max(here[2], h.note)
    said = st["past"][(b - 32) % PAST]
    st["answer"] += ((0.22 + 0.78 * storm if s.drops else 0.0) - st["answer"]) * (1 - np.exp(-beats / 2))

    # --- the moon, a sheet of light that only shows where it cuts the tree ---
    st["turn"] += beats / 32 * (1 + storm)
    moon = max(storm * 0.8, 0.30 * (s.drive < 0.5) * min(1, s.calm / 8) * (s.drops > 0), f.pad["moon"].held)
    if moon > 0.02:
        wide = 0.07 + 0.13 * storm + 0.10 * np.exp(-s.since / 3) + 0.05 * ear.crack * storm
        sheet = turned(f.cube.xyz, st["turn"] * 1.7, 0.95 + 0.35 * np.sin(st["turn"] * 2.3), 0,
                       (0, -0.25 + 0.55 * np.sin(st["turn"] * 3.1), 0))
        ray = inside(slab(sheet, wide), 0.02)
        if late:  # dawn comes through from the other side as well, and the two shafts cross
            other = turned(f.cube.xyz, 1.3 - st["turn"] * 1.3, -1.05 + 0.3 * np.sin(st["turn"] * 1.9), 0,
                           (0, 0.25 * np.sin(st["turn"] * 2.7), 0.35))
            ray = np.maximum(ray, inside(slab(other, wide * 0.8), 0.02) * storm)
        tint = c["dawn"] if late else c["moon"]
        rgb += tint * (ray * moon * k["moonlight"] * alive * (0.62 + 0.38 * ear.rumble))[:, None]

    # --- the bass hums in the roots: the trunks fill from the ground, and the ground with them ---
    st["hum"] += (ear.rumble * min(1.0, s.drive * 1.5) - st["hum"]) * (1 - np.exp(-beats / (0.08 if ear.rumble > st["hum"] else 0.35)))
    if st["hum"] > 0.04:
        root = c["dawn"] * 0.75 if late else c["dusk"] * 1.1
        for side, (idx, u) in enumerate(st["trunks"]):
            tall = st["hum"] * (0.26 + 0.34 * storm) * (1 + 0.35 * np.sin(st["turn"] * 25 + 3.1 * side))
            rgb[idx[u > 1 - tall]] += root * (0.55 + 0.45 * st["hum"]) * alive
        idx, u = st["ground"]
        rgb[idx[np.abs(u - 0.5) > 0.5 - 0.42 * st["hum"]]] += root * 0.7 * alive

    # --- dew: a kick shakes a drop down one trunk, then the other ---
    if ear.beat and s.drive > 0.4 and (s.opened > 32 or s.drops):
        st["side"] ^= 1
        st["dew"] = st["dew"][-3:] + [[st["side"], 0.0]]
    for drop in st["dew"]:
        drop[1] += beats
        idx, u = st["trunks"][drop[0] & 1]
        back = drop[1] ** 1.6 * 0.55 - u
        on = (back > 0) & (back < 0.09 + 0.24 * storm)
        rgb[idx[on]] += c["dusk"] * (0.5 + 0.5 * storm) + c["moon"] * 0.9 * storm
    st["dew"] = [d for d in st["dew"] if d[1] < 2.6]

    # --- the backbeat rustles the side boughs ---
    st["leaves"] *= np.exp(-beats / 0.55)
    if ear.snap and storm > 0.3 and st["leaves"] < 0.4:
        st["leaves"], st["bunch"] = 1.0, 3 - st["bunch"]
    if st["leaves"] > 0.03:
        rgb += c["moss"] * ((st["leaf"] == st["bunch"]) * st["leaves"] * storm)[:, None]
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the song, written on the wood ---
    crowned = storm > 0.5 and scene == 1
    if crowned != st["crowned"]:
        st["crowned"] = crowned
        st["ink"] *= 0.4
    st["ink"] *= np.exp(-beats / (9 if s.drive > 0.5 else 16))
    if crowned:  # round the whole crown, an edge every four beats, with a second bird half a lap behind
        write(st, st["crown"], 4, was / 4 % 4, now / 4 % 4, level, pitch, h.note)
        write(st, st["crown"], 4, (was / 4 + 2) % 4, (now / 4 + 2) % 4, said[0], said[1], said[2] > 0)
        pens = ((st["crown"], now / 4 % 4, 4, 1.0), (st["crown"], (now / 4 + 2) % 4, 4, 1.0))
    else:
        page = 8 if s.drive > 0.5 else 16
        write(st, st["branch"], 1, was / page % 1, now / page % 1, level, pitch, h.note)
        write(st, st["reply"], 1, was / page % 1, now / page % 1, said[0], said[1], said[2] > 0)
        pens = ((st["branch"], now / page % 1, 1, 1.0), (st["reply"], now / page % 1, 1, st["answer"]))
    faint = np.ones(f.cube.n, np.float32)
    if not crowned:
        faint[st["reply"][0]] = st["answer"]
    tone = st["tone"][:, None]
    ink = c["silver"] * (1 - tone) + c["whistle"] * tone
    song = k["song"] * alive * s.hero_light
    rgb += ink * (st["ink"] * faint * song)[:, None]
    idx, u = st["branch"]
    bark = st["v"][idx] < 0.1
    rgb[idx[bark]] += c["dusk"] * (0.55 * alive * s.hero_light)
    if s.since < 1.5:  # the whole page lifts off the branch, towards the end the bird leaves from
        rgb[idx] += c["silver"] * ((u > s.since / 1.4)[:, None] * 1.0)
    for n, ((idx, u), at, long, much) in enumerate(pens):  # the beak, open while it sings
        sung = level if n == 0 else said[0]
        beak = np.abs((u - at + long / 2) % long - long / 2) < 0.016 + 0.03 * sung
        rgb[idx[beak]] += c["silver"] * ((0.30 + 0.9 * sung) * much * song)

    # --- birds: the last trill leaves at the drop. Later every note takes wing ---
    if s.drop:
        st["birds"] = [[0, 0.0, 1.0, 1.0], [1, 0.0, 1.0, 1.0]]
        if s.drops >= 2:
            st["birds"] += [[2, 0.0, 1.0, 0.7], [3, 0.0, 1.0, 0.7]]
    elif (h.note and storm > 0.5 and scene == 2 and len(st["birds"]) < 6) or f.pad["bird"].pressed:
        st["perch"] = (st["perch"] + 1) % 4
        st["birds"].append([st["perch"], 0.0, 0.45, pitch])
    for bird in st["birds"]:
        bird[1] += beats * (0.62 if bird[2] == 1.0 else 0.8)
        idx, u = st["flights"][bird[0]]
        back = bird[1] - u
        long = 1.3 if bird[2] == 1.0 else 0.6
        body = (back > 0) & (back < long)
        beat = (back * 6 - 2 * bird[1]) % 1 < 0.68  # its wings
        glow = np.where(back < 0.12, 1.0, (1 - back / long) * beat)
        rgb[idx[body]] += (c["silver"] + (c["whistle"] - c["silver"]) * bird[3]) * (glow[body] * alive * 1.1)[:, None]
    st["birds"] = [b for b in st["birds"] if b[1] < 4.4]
    f.light("bird", c["whistle"], 0.2 + 0.8 * h.shine)
