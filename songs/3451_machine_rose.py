"""A machine that was promised roses and has never seen one. In a gunmetal workshop an arm on the roof rail
carries flat steel plates to the front of the cube, drops each into place and pins it with a white spot
weld round a crimson coal. The first ones come out wrong and get knocked down the posts. At the drop the
bud springs open: square petals with red-hot lips turn like a lock, layer against layer from the heart at
the back to the front, a notch on every kick. The arm goes still, then carefully carries one petal away.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The M Machine - Promise Me A Rose Garden", "artist": "", "bpm": 128, "seconds": 331}
SWATCHES = {"steel": "#5f86a8", "gunmetal": "#16283c", "rose": "#e00030", "lip": "#ff5a14", "weld": "#f4f8ff"}
KNOBS = {"turn": Knob(1.0, 0.2, 2.0), "heat": Knob(1.0, 0.3, 1.3)}
PADS = {"weld": Pad("fire", "weld"), "spring": Pad("fire", "rose")}
PLATES = 12


def setup(cube):
    at = Place(cube)
    # Round the front face as a square, so a petal's side stays straight and its corner stays sharp
    x, y = at.x, at.y
    big = np.maximum(np.abs(x), np.abs(y)) + 1e-6
    u, v = x / big, y / big
    lap = np.where(v >= 1 - 1e-5, u + 1, np.where(u >= 1 - 1e-5, 3 - v, np.where(v <= -1 + 1e-5, 5 - u, 7 + v))) / 8 % 1
    front = at.z > 0.70
    return {"hero": Hero("voice", 280, 1500), "score": Score(), "at": at, "lap": lap.astype(np.float32),
            "deep": ((1 - at.z) / 2).astype(np.float32), "front": np.flatnonzero(front),
            "plate": np.floor(lap * PLATES).astype(int), "within": (lap * PLATES % 1).astype(np.float32),
            "dim": np.where(front, 1.0, np.where(at.z < -0.7, 0.6, 0.7)).astype(np.float32),
            "order": np.array([0, 6, 3, 9, 1, 7, 10, 4, 2, 8, 5, 11]), "placed": 0, "wrong": 0,
            "arm": 0.0, "goal": 0.0, "fall": [], "weld": np.zeros(PLATES, np.float32), "notch": 0.0,
            "turned": 0.0, "flip": 0, "heat": 0.0, "burst": 9.0, "open": 0.0, "tally": 0,
            "up": False, "rest": 0.0, "opens": 0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["fall"], st["burst"], st["placed"], st["wrong"] = [], 9.0, 0, 0
        st["weld"][:] = 0
    alive = min(1.0, 5 * f.energy)
    scene = s.scene % 4
    front, lap, deep = st["front"], st["lap"], st["deep"]

    # Full weight or not, by ear alone: it opens on the first kick back and closes after two thin beats.
    st["rest"] = st["rest"] + step if ear.drive < 0.72 else 0.0
    if st["up"] and st["rest"] > 2:
        st["up"] = False
    spring = (not st["up"] and ear.drive > 0.86 and (ear.kick or ear.beat)) or s.drop
    if (spring and st["burst"] > 8) or f.pad["spring"].pressed:
        st["burst"], st["placed"], st["wrong"], st["fall"] = 0.0, 0, 0, []
        st["opens"] += 1
        st["up"] = True
    second = st["opens"] % 2 == 0
    st["burst"] += step
    going = float(st["up"])
    st["open"] += (going - st["open"]) * (1 - np.exp(-step / (0.06 if going else 0.8)))
    wide = st["open"]
    surge = float(np.exp(-st["burst"] / 6)) if st["up"] else 0.0
    st["heat"] += (max(ear.rumble, 0.8 * ear.thump) - st["heat"]) * (1 - np.exp(-step / 0.15))
    st["weld"] *= np.exp(-step / 0.45)
    if ear.snap:
        st["flip"] ^= 1

    # --- The workshop. One plate every two beats, some of them wrong.
    if wide < 0.98:
        shut = (1 - wide) * alive
        if ear.beat and ear.beats % 2 == 0 and going < 0.5:
            n = st["order"][st["placed"] % PLATES]
            if st["wrong"] % 5 == 1:  # came out square: knocked down the post
                st["fall"] = st["fall"][-3:] + [[0.0, -1 if n >= 6 else 1]]
            else:
                st["weld"][n] = 1.0
                st["placed"] += 1
                if st["placed"] > PLATES:  # tight as it goes: start the next bud
                    st["placed"] = 0
            st["wrong"] += 1
            m = (st["order"][st["placed"] % PLATES] + 0.5) / PLATES * 8
            st["goal"] = m - 1 if m < 2 else 1.0 if m < 4 else 5 - m if m < 6 else -1.0
        have = np.zeros(PLATES, bool)
        have[st["order"][:st["placed"]]] = True
        i = front
        p, w = st["plate"][i], st["within"][i]
        solid = have[p] & (w > 0.07) & (w < 0.93)
        rgb[i] += c["steel"] * (solid * shut * (0.32 + 0.26 * ear.thump))[:, None]
        rgb[i] += c["rose"] * (~have[p] * (np.abs(w - 0.5) < 0.17) * shut * (0.18 + 0.45 * st["heat"]))[:, None]
        # the plates behind, one layer in, half a plate round
        back = have[(lap * PLATES + 0.5).astype(int) % PLATES] & (at.z < 0.2) & (at.z > -0.45)
        rgb += c["gunmetal"] * (back * shut * 1.2)[:, None]
        # the coal, breathing at the heart, far side
        coal = (at.z < -0.72) & (np.abs(at.x) + np.abs(at.y) < 1.15 + 0.6 * st["heat"])
        rgb += c["rose"] * (coal * shut * (0.35 + 0.5 * max(st["heat"], h.level)) * k["heat"])[:, None]
        # the arm: a carriage on the roof rail and the plate it is holding
        st["arm"] += (st["goal"] - st["arm"]) * (1 - np.exp(-step / 0.45))
        x = at.x[i] - st["arm"]
        up = at.y[i] > 0.72
        rgb[i[up & (np.abs(x) < 0.16)]] = c["weld"] * 0.8 * shut
        jaw = up & (np.abs(np.abs(x) - 0.26) < 0.05)
        rgb[i] += c["lip"] * (jaw * shut * 0.9)[:, None]
        for one in st["fall"]:
            one[0] += step
            y = 0.8 - 1.1 * one[0] ** 2
            tile = (np.abs(at.y[i] - y) < 0.20) & (at.x[i] * one[1] > 0.72)
            rgb[i] += c["steel"] * (tile * shut * 0.9)[:, None]
        st["fall"] = [one for one in st["fall"] if one[0] < 1.6]

    # --- The rose. Square petals in layers, cut out hard, each with a red-hot lip.
    if wide > 0.02:
        if ear.kick:
            st["notch"] += 1.0
        # it turns in notches, like a lock: fast into each one, then still
        st["turned"] += (st["notch"] - st["turned"]) * (1 - np.exp(-step / 0.14))
        turn = st["turned"] * k["turn"] / 8
        if scene == 0:      # one spiral from heart to front
            q = lap * 4 + deep * 1.0 - turn * 2
            duty = 0.32 + 0.16 * ear.thump
        elif scene == 1:    # the front turns one way, the heart the other
            q = lap * 4 + np.where(deep < 0.3, -turn * 2, turn * 2) + 0.5 * (np.abs(deep - 0.5) < 0.2)
            duty = np.where(deep < 0.3, 0.42, 0.24 + 0.2 * ear.thump)
        elif scene == 2:    # petals open and shut from their corners
            q = lap * 4 + 0.125 * 4 * (st["flip"] ^ 1) + 0.5 * (deep > 0.5)
            duty = 0.24 + 0.28 * ear.thump + 0.12 * surge
            q = q + duty / 2
        else:               # eight narrow blades, a bud wound tight and let go
            q = lap * 8 - deep * 3 - turn * 3
            duty = 0.32 + 0.18 * ear.thump
        if scene != 2:
            duty = duty + 0.16 * surge
        if second:
            q = -q
        q = q % 1
        petal = q < duty
        # opening: from the heart at the back to the front in a beat and a half
        reached = (1 - deep) * 1.0 < st["burst"] if st["burst"] < 1.2 else True
        petal = petal & reached
        lip = petal & (q > duty - 0.13)
        body = c["rose"] * (0.65 + 0.35 * max(st["heat"], surge))
        inner = c["rose"] * 0.35 + c["steel"] * 0.75
        steel = (np.floor(lap * 4 + 0.001).astype(int) + st["flip"]) % 2 == 0 if scene in (1, 3) else deep > 0.62
        shine = petal * wide * alive * st["dim"]
        rgb += np.where(steel[:, None], inner * (0.55 + 0.4 * ear.crack), body) * (shine * k["heat"])[:, None]
        rgb += c["lip"] * (lip * wide * alive * st["dim"])[:, None]
        if ear.snap:  # two welds across from each other
            st["tally"] += 1
            a = st["tally"] * 5 % PLATES
            st["weld"][[a, (a + 6) % PLATES]] = 1.0
        # the one petal the arm takes back to look at, slowly, along the roof
        if st["burst"] > 16:
            x = 1.1 * np.sin(st["burst"] * np.pi / 32)
            i = front
            up = at.y[i] > 0.72
            near = np.abs(at.x[i] - x)
            rgb[i[up & (near < 0.42)]] *= 0.05
            rgb[i] += c["weld"] * (up * (near < 0.13) * wide * alive * 0.8)[:, None]
            rgb[i] += c["rose"] * (up * (near > 0.17) * (near < 0.32) * wide * alive)[:, None]

    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- Spot welds, and the voice as heat along the lips: last, so they stay on top
    if f.pad["weld"].pressed:
        st["weld"][::3] = 1.0
    i = front
    pin = st["weld"][st["plate"][i]] * (np.abs(st["within"][i] - 0.5) < 0.30)
    rgb[i] += c["weld"] * (pin * alive * s.hero_light)[:, None]
    say = h.level * h.on
    if say > 0.05:
        # a sung note is a hot line out from the middle of the front's top and bottom edge to the posts
        reach = 0.25 + 0.75 * say
        flat = (np.abs(at.y[i]) > 0.86) & (np.abs(at.x[i]) < reach)
        rgb[i] *= (1 - 0.8 * flat)[:, None]
        rgb[i] += (c["lip"] * 0.8 + c["weld"] * 0.2) * (flat * say * alive * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
