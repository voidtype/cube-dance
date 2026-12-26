"""A machine that was promised roses and has never seen one. In a gunmetal workshop an arm on the roof rail
carries flat steel plates to the front of the cube, drops each into place and pins it with a white spot weld.
The first ones come out wrong and get knocked down the posts. All the colour there is, is one crimson ember
at the foot of the front, and every eight bars the plates go dark to listen to it. When the bass lands the bud
springs open: four solid crimson petals with orange lips snap out of the front corners, turn like a lock a notch
on every kick, open and shut in pairs, then wind up tight. The arm goes still, then carefully carries one away.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The M Machine - Promise Me A Rose Garden", "artist": "", "bpm": 128, "seconds": 331}
SWATCHES = {"steel": "#5f86a8", "gunmetal": "#16283c", "rose": "#f00030", "lip": "#ff5a14", "weld": "#f4f8ff"}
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
    rail = (at.z <= 0.70) & (at.z > -0.70)
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "at": at, "lap": lap.astype(np.float32),
            "front": np.flatnonzero(front), "rail": np.flatnonzero(rail), "back": np.flatnonzero(at.z <= -0.70),
            "deep": ((1 - at.z) / 2).astype(np.float32),
            "plate": np.floor(lap * PLATES).astype(int), "within": (lap * PLATES % 1).astype(np.float32),
            "order": np.array([0, 6, 3, 9, 1, 7, 10, 4, 2, 8, 5, 11]), "placed": 0, "wrong": 0,
            "arm": 0.0, "goal": 0.0, "fall": [], "weld": np.zeros(PLATES, np.float32), "notch": 0, "turned": 0.0,
            "heat": 0.0, "pump": 0.0, "burst": 99.0, "up": False, "shut": 9.0, "opens": 0, "tally": 0, "ember": 1.0,
            "fast": 0.0, "usual": 0.0, "slow": 0.0, "hold": 0.0, "count": 0.0}


def listen(st, f, step):
    """True on the frame the bass lands after a quieter stretch. Everything here is by ear."""
    ease = lambda v, goal, beats: v + (goal - v) * (1 - np.exp(-step / beats))
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        return False
    mono = np.asarray(wave).mean(axis=1)
    low = 2 * float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono))))[1:6]).sum())) / len(mono)
    now = float(np.sqrt(np.square(mono).mean()))
    st["fast"], st["usual"], st["slow"] = ease(st["fast"], now, 0.12), ease(st["usual"], now, 6), ease(st["slow"], now, 2)
    if st["up"]:
        st["hold"] = ease(st["hold"], now, 4) if st["burst"] < 16 else max(st["hold"], 0.9 * st["slow"])
        if st["burst"] > 8 and st["slow"] < 0.68 * st["hold"]:   # the weight has gone: it shuts
            st["up"], st["shut"], st["placed"], st["wrong"] = False, 0.0, 0, 0
        return False
    st["shut"] += step
    lands = st["shut"] > 3 and st["fast"] > max(0.10, 1.4 * st["usual"], 0.72 * st["hold"]) and low > 0.6 * now
    if lands:
        st["hold"] = st["fast"]
    return lands


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["fall"], st["burst"], st["placed"], st["wrong"], st["up"], st["shut"] = [], 99.0, 0, 0, False, 9.0
        st["weld"][:] = 0
        st["fast"] = st["usual"] = st["slow"] = st["hold"] = st["count"] = 0.0
    alive = min(1.0, 5 * f.energy)
    i = st["front"]
    lap = st["lap"][i]

    if listen(st, f, step) or f.pad["spring"].pressed:
        st["up"], st["burst"], st["fall"], st["count"], st["ember"] = True, 0.0, [], 0.0, 0.0
        st["opens"] += 1
        st["turned"] = st["notch"] = 0
    st["burst"] += step
    st["count"] = st["count"] + step if f.energy > 0.05 else 0.0
    t = st["burst"]
    st["heat"] += (max(ear.rumble, 0.8 * ear.thump) - st["heat"]) * (1 - np.exp(-step / 0.15))
    st["pump"] = 1.0 if ear.kick else st["pump"] * np.exp(-step / 0.4)
    st["weld"] *= np.exp(-step / 0.45)
    say = h.level * h.on

    if not st["up"]:
        # --- The workshop, all steel. Round the turn of every eight bars, and whenever it's nearly silent, only the ember.
        wait = st["count"] > 20 and (st["count"] - 27.5) % 32 < 7 or st["slow"] < 0.3 * st["hold"]
        st["ember"] += (float(wait) - st["ember"]) * (1 - np.exp(-step / 0.35))
        work = (1 - st["ember"]) * alive
        if ear.beat and ear.beats % 2 == 0 and not wait:
            n = st["order"][st["placed"] % PLATES]
            if st["wrong"] % 5 == 1:  # came out square: knocked down the post
                st["fall"] = st["fall"][-3:] + [[0.0, -1 if n >= 6 else 1]]
            else:
                st["weld"][n] = 1.0
                st["placed"] = (st["placed"] + 1) % (PLATES + 1)  # tight as it goes: start the next bud
            st["wrong"] += 1
            m = (st["order"][st["placed"] % PLATES] + 0.5) / PLATES * 8
            st["goal"] = m - 1 if m < 2 else 1.0 if m < 4 else 5 - m if m < 6 else -1.0
        have = np.zeros(PLATES, bool)
        have[st["order"][:st["placed"]]] = True
        w = st["within"][i]
        solid = have[st["plate"][i]] & (w > 0.06) & (w < 0.94)
        rgb[i] += c["steel"] * (solid * work * (0.34 + 0.24 * ear.thump))[:, None]
        r = st["back"]   # a second layer behind, half a plate round
        behind = have[(st["lap"][r] * PLATES + 0.5).astype(int) % PLATES]
        rgb[r] += c["gunmetal"] * (behind * work * 1.6)[:, None]
        # the arm: a carriage on the roof rail and the plate it is holding
        st["arm"] += (st["goal"] - st["arm"]) * (1 - np.exp(-step / 0.45))
        x = at.x[i] - st["arm"]
        top = at.y[i] > 0.72
        rgb[i[top & (np.abs(x) < 0.32)]] = c["steel"] * 0.8 * work
        rgb[i[top & (np.abs(x) < 0.13)]] = c["weld"] * 0.9 * work
        for one in st["fall"]:
            one[0] += step
            y = 0.8 - 1.1 * one[0] ** 2
            tile = (np.abs(at.y[i] - y) < 0.22) & (at.x[i] * one[1] > 0.72)
            rgb[i] += c["steel"] * (tile * work * 0.8)[:, None]
        st["fall"] = [one for one in st["fall"] if one[0] < 1.6]
        # the ember, the only red there is. The voice blows on it.
        coal = (at.y[i] < -0.70) & (np.abs(at.x[i]) < 0.20 + 0.10 * say)
        rgb[i[coal]] = c["rose"] * (alive * k["heat"] * (0.55 + 0.45 * max(st["heat"], say)))
    else:
        # --- The rose. Four solid petals, one on each front corner, with a red-hot lip at both ends.
        if ear.kick:
            st["notch"] += 1
        scene = int(t // 32) % 4
        way = 1 if st["opens"] % 2 else -1
        goal = 0.0 if scene in (0, 2) else st["notch"] * 0.25 * k["turn"] * way
        st["turned"] += (goal - st["turned"]) * (1 - np.exp(-step / 0.12))
        snap = min(1.0, (t + 0.10) / 0.45) ** 0.5
        pump, hit = st["pump"], float(np.exp(-t / 3))
        if scene == 3:   # wound tight: eight narrow blades going round
            q, wide = (lap * 8 - st["turned"] + 0.5) % 1 - 0.5, 0.34 + 0.18 * pump
        else:
            q, wide = (lap * 4 - st["turned"] + 0.5) % 1 - 0.5, 0.52 + 0.14 * pump + 0.16 * hit
        if scene == 2:   # they open and shut in pairs, corner against corner
            mine = (np.floor(lap * 4 + 0.5).astype(int) + st["notch"]) % 2 == 0
            wide = np.where(mine, 0.60 + 0.24 * pump, 0.24)
        reach = wide / 2 * snap
        far = np.abs(q)
        petal = far < reach
        lip = petal & (far > reach - (0.045 if scene != 3 else 0.06) - 0.03 * say)
        glow = alive * k["heat"] * (0.72 + 0.28 * max(st["heat"], hit))
        rgb[i] += c["rose"] * (petal & ~lip)[:, None] * glow + c["lip"] * lip[:, None] * alive
        # Each petal is bent back along the rail behind its corner, and every kick sends its lip down it
        r = st["rail"]
        d = st["deep"][r]
        tip = (0.42 + 0.20 * pump + 0.25 * hit) * snap if scene != 3 else 0.30 + 0.25 * pump
        rgb[r] += c["rose"] * ((d < tip) * 0.8 * glow)[:, None]
        rgb[r] += c["lip"] * ((d < tip) & (d > tip - 0.07))[:, None] * alive * 0.8
        if t > 2 and ear.snap:  # two welds across from each other
            st["tally"] += 1
            a = st["tally"] * 5 % PLATES
            st["weld"][[a, (a + 6) % PLATES]] = 1.0
        # the one petal the arm takes back to look at, slowly, along the roof
        if t > 32:
            x = 1.1 * np.sin(t * np.pi / 32)
            near = np.abs(at.x[i] - x)
            top = at.y[i] > 0.72
            rgb[i[top & (near < 0.42)]] = 0
            rgb[i[top & (near < 0.13)]] = c["weld"] * 0.8 * alive
            rgb[i[top & (near > 0.17) & (near < 0.34)]] = c["rose"] * alive

    # --- Spot welds last, so they stay on top
    if f.pad["weld"].pressed:
        st["weld"][::3] = 1.0
    pin = st["weld"][st["plate"][i]] * (np.abs(st["within"][i] - 0.5) < 0.30) * (0.55 if not st["up"] else 0.9)
    rgb[i] += c["weld"] * (pin * alive * s.hero_light * (1 - st["ember"]))[:, None]
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
