"""One glow stick, standing on a single post in the dark. Each kick bends it a little further: the tube
goes black where it bows and the strain shows as two hot lips. Then it cracks, and lime light seeps along
from the break. A few more are bent and cracked on the way up, and each note of the riff squirts two beads
out of the break. In a breakdown the liquid slops about slowly. The drop shakes the first stick hard and the
other eleven snap awake one after another in hot pink and lime. Then the ravers take over: shaken together,
passed hand to hand a direction at a time, twirled into a hoop, and poured half and half.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "Rave Daze", "artist": "Genix", "bpm": 129.0, "seconds": 226}
SWATCHES = {"lime": "#7dff00", "pink": "#ff0a78", "spark": "#f0ffd0", "tube": "#123a20"}
KNOBS = {"shake": Knob(1.0, 0.2, 1.6), "beads": Knob(1.0, 0, 1.5)}
PADS = {"snap": Pad("fire", "spark"), "shake": Pad("hold", "pink")}


def setup(cube):
    stick, u = np.full(cube.n, -1), np.zeros(cube.n, np.float32)
    mid, way = [], []
    for i, path in enumerate(cube.paths):
        p = cube.xyz[path]
        axis = int(np.ptp(p, axis=0).argmax())
        stick[path], u[path] = i, p[:, axis] / np.abs(p[:, axis]).max()
        mid.append(p.mean(axis=0)), way.append(axis)
    mid, way = np.array(mid), np.array(way)
    first = max(np.flatnonzero(way == 1), key=lambda i: mid[i][2] * 1.1 + mid[i][0])
    far = np.linalg.norm(mid - mid[first], axis=1)
    posts = [i for i in np.argsort(-far) if way[i] == 1 and i != first]
    order = [first] + [i for i in np.argsort(far + 0.01 * np.arange(12)) if i != first]
    return {"hero": Hero("lead", 300, 640), "score": Score(), "at": Place(cube), "on": np.flatnonzero(stick >= 0),
            "stick": stick[stick >= 0], "u": u[stick >= 0], "way": way, "first": first, "early": [first] + posts,
            "order": order, "pink": np.array([order.index(i) % 2 for i in range(12)], np.float32),
            "bend": np.zeros(12), "seep": np.zeros(12), "flash": np.zeros(12), "count": 0, "sets": 0,
            "slop": 0.0, "speed": 0.0, "clock": 0.0, "beads": [], "cue": [], "flip": 0.0, "axis": 0, "yaw": 0.0,
            "hand": np.where(cube.corners, np.sign(cube.xyz).prod(axis=1) > 0, 9).astype(int)}


def snap(st, i):
    if st["seep"][i] <= 0:
        st["seep"][i], st["flash"][i], st["bend"][i] = 0.01, 1.0, 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"], st["cue"], st["count"] = [], [], 0
        st["bend"][:] = st["seep"][:] = st["flash"][:] = 0
    alive = min(1.0, 3 * f.energy)
    b *= 0 if f.freeze else 1
    st["clock"] += b
    storm = s.storm > 0.45 or f.pad["shake"].held
    seep, bend, flash = st["seep"], st["bend"], st["flash"]

    # --- bend, bend, crack: one stick every 32 beats, 16 to bend it and then it goes
    if ear.beat and alive > 0.3:
        st["count"] += 1
        n = st["count"]
        if not storm and s.drops == 0:
            who = st["early"][min(3, n // 32)]
            if n % 32 >= 17 or n >= 128:
                snap(st, who)
            elif seep[who] <= 0:
                bend[who] = min(1.0, bend[who] + 0.085)
                flash[who] = max(flash[who], 0.35)
        if storm:
            st["axis"] = (st["axis"] + 1) % 3
        st["speed"] += (2.6 if n % 2 else -2.6) * (1.0 if storm else 0.35)
    if s.drop:
        st["sets"] += 1
        seep[:] = 0
        order = st["order"] if st["sets"] % 2 else st["order"][:1] + st["order"][:0:-1]
        st["cue"] = [[0.25 * k, i] for k, i in enumerate(order)]
    for one in st["cue"]:
        one[0] -= b
        if one[0] <= 0:
            snap(st, one[1])
    st["cue"] = [one for one in st["cue"] if one[0] > 0]
    if storm and s.since > 8:
        for i in range(12):
            snap(st, i)
    if f.pad["snap"].pressed:
        asleep = [i for i in st["order"] if seep[i] <= 0]
        snap(st, asleep[0]) if asleep else flash.fill(0.8)
    elif s.drops and not storm:  # after a drop they die off, the first one last
        for k, i in enumerate(st["order"]):
            if k >= 3:
                seep[i] = max(0.0, seep[i] - b / (30 - 2 * k))
    seep[seep > 0] = np.minimum(1.0, seep[seep > 0] + b * (3.0 if storm else 0.075))
    flash *= np.exp(-b / 0.5)

    # --- the liquid has weight: kicks throw it to one end and it swings back
    st["speed"] += (-7.0 * st["slop"] - (1.6 if storm else 0.8) * st["speed"]) * b
    st["slop"] = float(np.clip(st["slop"] + st["speed"] * b * f.knob["shake"], -0.62, 0.62))
    u, k = st["u"], st["stick"]
    out = np.zeros((len(u), 3), np.float32)
    calm = 1 - s.drive
    scene = s.scene % 4 if storm and s.since < 900 else 0
    pink = np.abs(st["pink"] - (st["sets"] + 1) % 2 * (st["sets"] > 0))
    tone = (c["lime"] + (c["pink"] - c["lime"]) * pink[:, None])[k]

    # An empty tube: barely there, with the strain where it bows
    known = (seep > 0) | (bend > 0.01)
    if s.drops == 0:
        known[st["first"]] = True
    gap = (0.62 * bend * (1 + 0.12 * ear.thump))[k]
    rod = known[k] * (np.abs(u) > gap)
    out += c["tube"] * (rod * (seep[k] < 1) * 0.75 * alive)[:, None]
    lips = np.clip(1.4 - np.abs(np.abs(u) - gap) / 0.07, 0, 1) * (bend[k] > 0.01) * (seep[k] <= 0)
    out += c["spark"] * (lips * (0.25 + 0.75 * ear.thump) * alive)[:, None]

    # Light spreading from the break
    reach = seep[k]
    if storm:
        push = st["slop"] * np.where(pink[k] > 0.5, -1, 1)
        half = 0.56
        if scene == 1:  # passed from hand to hand: one direction of stick at a time
            half = np.where(st["way"][k] == st["axis"], 0.95, 0.10)
            push = push * 0.12
        elif scene == 2:
            half, push = 0.13, push * 1.2
        body = np.clip((np.minimum(half, reach) - np.abs(u - push)) * 14, 0, 1)
        if scene == 3:  # poured together, the join thrown up and down
            body = (np.abs(u) < reach) * np.clip(np.abs(u - push) * 7 - 0.7, 0, 1)
            body *= np.where((k + s.scene // 4 + ear.beats // 4) % 3 == 0, 0.08, 1.0)
            tone = np.where((u > push)[:, None], c["pink"], c["lime"])
        level = 0.80 + 0.40 * ear.thump
    else:
        wave = 0.35 * np.sin(0.4 * st["clock"] + 1.7 * k) * calm + 0.4 * st["slop"]
        half = 1.0 - 0.52 * calm * (reach >= 1)
        body = np.clip((np.minimum(half, reach) - np.abs(u - wave * (reach >= 1))) * 14, 0, 1)
        level = 0.50 + 0.25 * ear.thump * s.drive + 0.15 * calm
    front = np.clip(1.3 - np.abs(np.abs(u) - reach) / 0.05, 0, 1) * ((reach > 0) & (reach < 0.99))
    dim = 1 - 0.35 * h.shine
    out += tone * (body * (reach > 0) * level * dim * alive)[:, None]
    out += c["spark"] * (front * 0.7 * alive)[:, None]
    # The crack itself: a hard white break in the middle
    out += c["spark"] * (np.clip(1.4 - np.abs(u) / 0.16, 0, 1) * flash[k] * (seep[k] > 0) * 1.4)[:, None]
    rgb[st["on"]] += out

    # The hands holding them: four corners on one kick, the other four on the next, never two that touch
    if storm and scene != 2:
        hold = (st["hand"] == ear.beats % 2) * np.clip(ear.thump * 1.3 - 0.15, 0, 1) * 0.75
        grip = c["pink"] if ear.beats % 2 else c["lime"]
        rgb += grip * (hold * alive)[:, None]

    # Twirled so fast it draws a hoop, a bright head and a long tail
    if storm and scene == 2:
        st["yaw"] += b * 0.16
        for sign, col in ((1, "lime"), (-1, "pink")):
            p = turned(f.cube.xyz, yaw=sign * st["yaw"], pitch=1.15 * sign, roll=0.5)
            turn = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) - sign * st["clock"] * 0.5) * sign % 1.0
            hoop = skin(donut(p, 1.5, 0.0), 0.34)
            rgb += c[col] * (hoop * np.clip(1.25 * turn ** 1.5, 0, 1) * (0.8 + 0.3 * ear.thump))[:, None]
    rgb *= s.light

    # --- the riff: two beads squirted out of the break, both ways
    if h.note:
        st["beads"] = st["beads"][-5:] + [[0.0, 0.5 + h.pitch]]
    if st["beads"]:
        lit = (seep > 0.12)[k]
        if storm:
            lit &= (st["way"][k] == 1) | (scene == 1)
        glow = np.zeros(len(u), np.float32)
        for one in st["beads"]:
            one[0] += b * 1.5
            glow = np.maximum(glow, np.clip(1.5 - np.abs(np.abs(u) - one[0]) / 0.10, 0, 1) * np.exp(-one[0] * 0.9))
        st["beads"] = [one for one in st["beads"] if one[0] < 1.1]
        rgb[st["on"]] += c["spark"] * (glow * lit * np.minimum(1, seep[k] * 3) * f.knob["beads"] * s.hero_light * alive * 1.1)[:, None]
    f.light("shake", c["pink"], 0.3 + 0.7 * ear.thump)
