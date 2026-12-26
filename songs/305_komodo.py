"""At first only the tongue: a forked yellow line flicks out of a low back corner, splits at the front and
tastes a post and the floor, then slides back into the dark. In the breakdown the front of the frame is one
slit eye, half shut, looking about. The drop is the lunge. The tongue goes the whole way, a scaly mud-brown
body drags itself round the front a step to a kick, and on each snare the jaws slam from above and below
and a jagged bite goes missing from the frame. It stays gone, even for the tongue, red round the edge, until it slowly heals.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Komodo", "artist": "Whiney", "bpm": 175, "seconds": 290}
SWATCHES = {"tongue": "#ffd800", "mud": "#8a3c06", "olive": "#6a7a08", "gum": "#ff1408", "bone": "#fff0c8"}
KNOBS = {"crawl": Knob(1.0, 0.2, 2.0), "bite": Knob(1.0, 0.4, 1.6)}


def lay(cube, corners):
    """The lights along a way through the corners, once each, and how many edges along it they are."""
    idx, pos = [], []
    for k, (a, b) in enumerate(zip(corners, corners[1:])):
        i, along = cube.route(a, b)
        idx.append(i)
        pos.append(k + along)
    idx, pos = np.concatenate(idx), np.concatenate(pos)
    idx, first = np.unique(idx, return_index=True)
    return idx, pos[first].astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y = cube.xyz[:, 0], cube.xyz[:, 1]
    return {"hero": Hero("bass", 90, 520), "score": Score(), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
            "bodies": [lay(cube, [1, 5, 7, 3, 1]), lay(cube, [0, 2, 6, 4, 0])], "row": (at.run % 2) * 0.5,
            # From each back corner a shaft to the front, then two tines
            "tongues": [[lay(cube, w) for w in ([4, 5, 7, 3], [4, 5, 1, 3])], [lay(cube, w) for w in ([0, 1, 3, 7], [0, 1, 5, 7])]],
            "streak": np.sin(26 * np.arctan2(y, x)) > -0.25, "flat": np.float32(1) - 0.75 * (at.run % 2), "wait": 0.0, "teeth": ((x * 3.1) % 1.0).astype(np.float32),
            "out": np.zeros(2), "goal": np.zeros(2), "mouth": 0, "flicks": 0, "head": 1.0, "kick": 0.0, "snap": 9.0,
            "bites": [], "feet": [], "steps": 0, "look": 0.0, "glance": 0.0, "lid": 0.0, "bit": 0}


def render(f, rgb):
    m, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, dt, up = s.ear, f.dt, s.drive
    beats = dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        m["bites"].clear(), m["feet"].clear()
        m["out"][:] = m["goal"][:] = 0
    alive = min(1.0, 4 * f.energy)
    full, loud = s.storm > 0.6, up > 0.45
    scene = s.scene % 4 if full else -1
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-dt / (0.5 * s.span))
    kick = float(m["kick"])
    m["snap"] = 0.0 if ear.snap and loud and m["snap"] > 0.8 or s.drop else m["snap"] + beats
    snapped = m["snap"] == 0.0
    tight = float(np.clip(s.togo / 8, 0.2, 1)) if s.togo < 8 else 1.0  # crouching before the lunge
    front = at.z > 0.6
    rgb += c["mud"] * ((at.y < -0.93) * alive * (0.12 + 0.12 * ear.rumble) * tight)[:, None]

    # --- the eye: the front of the frame is the iris, with a slit that looks about ---
    if ear.beat and ear.beats % 4 == 0 or h.note and not loud and h.since == 0 and m["flicks"] % 3 == 0:
        m["glance"] = float(f.cube.rng.uniform(-0.75, 0.75))
    m["look"] += (m["glance"] - m["look"]) * (1 - np.exp(-dt / (0.25 * s.span)))
    eye = 1.0 if scene == 2 else 0.0 if full else 0.85 * (1 - up) * alive * tight
    m["lid"] += (eye - m["lid"]) * (1 - np.exp(-dt / (0.25 if full else 0.9)))
    lid = float(m["lid"])
    if lid > 0.03:
        open_ = front & (np.abs(at.y) < 1.02 * min(1.0, lid * 1.25) * (0.80 + 0.22 * max(kick * up, 1 - up)))
        slit = np.abs(at.x - float(m["look"])) < 0.17 + 0.18 * kick * up
        iris = open_ * (1.0 * m["streak"] + 0.22 * ~m["streak"])
        rgb += (c["tongue"] * 0.75 + c["gum"] * 0.12) * (iris * ~slit * (0.30 + 0.45 * up + 0.35 * kick * up))[:, None]
        rgb += c["gum"] * (front * (np.abs(np.abs(at.x - float(m["look"])) - 0.24 - 0.18 * kick * up) < 0.06) * open_ * 0.9)[:, None]

    # --- the body: scales that pull past the frame, a step to a kick ---
    m["head"] = (m["head"] + beats * f.knob["crawl"] * (0.06 + (0.08 + 0.75 * kick) * up)) % 4
    if ear.kick and loud:
        m["steps"] += 1
        m["feet"] = m["feet"][-2:] + [[0.0, f.cube.corner_xyz[(1, 5, 7, 3)[m["steps"] % (4 if full else 2)]].astype(np.float32)]]
    shown = up * alive * tight * (0.55 if scene == 2 else 1)
    if shown > 0.03:
        long = (2.3 if full else 1.3) - 0.5 * (scene == 1)
        tone, hide = np.zeros(at.n, int), np.zeros(at.n, np.float32)
        for k, (idx, pos) in enumerate(m["bodies"]):
            if scene == 2 and k == 0:
                continue  # the eye has the front
            behind = (float(m["head"]) + 2.0 * k - pos) % 4
            on = behind < long
            row = behind * 7 + m["row"][idx]
            scale = on * (row % 1.0 < 0.72 - 0.45 * behind / long)
            spot = scale * (row.astype(int) % 3 == 0)
            glow = float(shown * (0.55 + 0.45 * kick) * (1.0 if k == 0 else 0.7))
            snout = behind < 0.20
            tone[idx] = np.where(snout, 2 + (np.abs(behind - 0.10) > 0.035), spot)
            hide[idx] = np.where(snout, float(0.9 * shown * (0.6 + 0.4 * kick)), scale * glow)
        coat = np.array([c["mud"], c["mud"] + c["olive"] * (0.6 + 0.8 * float(ear.rumble)), c["mud"] * 0, c["bone"]], np.float32)
        rgb += coat[tone] * hide[:, None]
    for foot in m["feet"]:
        foot[0] += beats
        if foot[0] < 1.2:
            rgb += c["olive"] * (skin(ball(m["xyz"] - foot[1], 0.35 + 0.95 * float(foot[0])), 0.16) * up * (1.1 - 0.9 * foot[0]))[:, None]

    # --- the jaws: from above and below on every snare ---
    snap = float(m["snap"])
    if snap < 1.6 and (full or loud):
        big = 1.0 if full else 0.6
        gap = 0.02 + (1.05 - 0.02) * min(1.0, (snap / 1.3)) ** 1.5 if full else 0.5 + 0.55 * min(1.0, snap)
        jaw = (front | ((at.z < -0.6) & (scene == 3))) * (np.abs(at.y) > gap)
        rail = np.abs(at.y) > 0.9
        tooth = np.where(rail, np.where(at.y > 0, m["teeth"] < 0.5, m["teeth"] > 0.5), np.abs(np.abs(at.y) - gap) < 0.30)
        keep = max(0.0, 1 - snap / 1.6) * big * alive
        rgb *= (1 - 0.8 * keep * jaw)[:, None]
        rgb += c["bone"] * (jaw * tooth * keep * 1.05)[:, None] + c["gum"] * (jaw * ~tooth * keep * 0.75)[:, None]
    # --- the bites, and how they heal ---
    if snapped and (full or loud):
        m["bit"] += 1
        spot = f.cube.rng.uniform(-1.05, 1.05)
        side = m["bit"] % 4
        place = [(spot, 1.2), (1.2, spot), (spot, -1.2), (-1.2, spot)][side]
        dx, dy = m["xyz"][:, 0] - place[0], m["xyz"][:, 1] - place[1]
        jag = np.abs((np.arctan2(dy, dx) * 1.7507 + m["bit"]) % 1.0 - 0.5) * 4 - 1  # eleven teeth
        reach = (np.sqrt(dx * dx + dy * dy) / (1 + 0.45 * jag)).astype(np.float32)
        m["bites"] = m["bites"][-2:] + [[0.0, reach, 0.75 if s.drop else 0.52 if full else 0.34]]
    whole = np.ones(at.n, np.float32)
    for b in m["bites"]:
        b[0] += beats
        size = b[2] * f.knob["bite"] * max(0.0, 1 - (b[0] / 9) ** 1.5)
        if size < 0.03 or b[0] < 0.35:
            continue  # the teeth are still in it
        off = b[1] - size
        whole *= off > 0
        rgb += c["gum"] * ((np.abs(off - 0.05) < 0.06) * front * (1.0 - 0.07 * b[0]) * (0.7 + 0.3 * kick))[:, None]
    rgb *= whole[:, None] * s.light

    # --- the tongue, over everything ---
    m["wait"] -= beats
    if h.note and m["wait"] <= 0:
        m["wait"] = 0.9 if full else 1.8  # one flick at a time
        m["flicks"] += 1
        m["mouth"] = (m["flicks"] // (2 if full else 4)) % 2
        far = 1.55 + 1.0 * h.pitch + 0.4 * (scene == 1)
        m["goal"][m["mouth"]] = far
        if scene == 1:
            m["goal"][:] = far
    if s.drop:
        m["goal"][:] = 3.0
    under, gold, pale = (np.zeros(at.n, np.float32) for _ in range(3))
    for k in range(2):
        m["goal"][k] *= np.exp(-dt / ((0.55 + 0.35 * h.held + 0.9 * (s.since < 3)) * s.span))
        speed = 0.045 if m["goal"][k] > m["out"][k] else 0.09
        m["out"][k] += (m["goal"][k] - m["out"][k]) * (1 - np.exp(-dt / speed))
        reach = float(m["out"][k])
        if reach < 0.08:
            continue
        for t, (idx, pos) in enumerate(m["tongues"][k]):
            wag = 0.10 * float(np.sin(f.t * 19 + 2.6 * t)) * (reach > 1)  # the tips never keep still
            back = float(reach + wag) - pos
            on = np.clip(back * 30, 0, 1) * np.clip(1.5 - back * 0.8, 0.22, 1) * m["flat"][idx] * whole[idx] * float(s.hero_light) * alive
            tip = np.clip(3 - np.abs(back - 0.10) * 22, 0, 1)
            under[idx] = np.maximum(under[idx], np.clip(back * 30, 0, 1) * (back < 1.2) * 0.85)
            gold[idx] = np.maximum(gold[idx], on * np.where(pos < 1, 0.5, 1.0).astype(np.float32))
            pale[idx] = np.maximum(pale[idx], on * tip)
    rgb *= (1 - under)[:, None]
    rgb += c["tongue"] * (gold * (0.8 + 0.4 * float(h.level)))[:, None] + c["bone"] * (pale * 0.7)[:, None]
