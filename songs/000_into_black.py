"""An event horizon sits in one top corner of the cube, and everything falls up into it.

Falling: single scraps of light leave the far corner one beat at a time, speed up along the wires,
stretch, redden and are swallowed. The horizon is truly black, with a thin burning rim.
The growl: the bass is the jaw round the hole. Each note throws hot blocks out along the three wires
that meet there, as far as the bass is open, and drops an echo that is eaten (or flung out).
Breakdown: the black grows until it has eaten the cube, and starlight bends round its edge.
First drop: the hole turns inside out. An icy shell leaves the corner, then it spits hard blocks of
light, two a beat, down the wires and out the far corner, while one amber disc tilts through the frame.
Then space is dragged round it, then it prowls the frame.
Second drop: two shells, amber and ice, start in opposite corners and pass through each other. The two
holes are crescents, each eclipsed by its own turning shadow, and gold beads are torn from one to the
other. Then the whole frame rings: some edges stretch while the others shrink.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, slab, turned

API = 1
SONG = {"title": "Into Black", "artist": "Joe Ford", "bpm": 172, "seconds": 300}
SWATCHES = {"ember": "#c81400", "amber": "#ff7a12", "gold": "#ffd9a0", "ice": "#a8dcff", "deep": "#2a22e0"}
KNOBS = {"growl": Knob(1.0, 0, 1.5), "gravity": Knob(1.0, 0.3, 2.0), "horizon": Knob(1.0, 0.4, 1.8)}
PADS = {"swallow": Pad("hold", "ember"), "burst": Pad("fire", "ice")}
HOME = 7  # a top corner
ORBIT = (4, 1, 4, 1)  # a hole walks round the top square


def setup(cube):
    # Distance along the wires: 0 in a corner, 3 in the one across the cube
    spots = np.clip(cube.corner_xyz / 2.6 + 0.5, 0, 1)
    spots = np.round(spots)
    falls = {}
    for home in range(8):
        ways = []
        for order in ((4, 2, 1), (1, 4, 2), (2, 1, 4), (4, 1, 2), (2, 4, 1), (1, 2, 4)):
            at, idx, gap = home ^ 7, [], []
            for i, turn in enumerate(order):
                pixels, along = cube.route(at, at ^ turn)
                idx.append(pixels), gap.append(3 - i - along)
                at ^= turn
            ways.append((np.concatenate(idx), np.concatenate(gap)))
        falls[home] = ways
    axis = np.array([1, 1, 1]) / np.sqrt(3)
    a = np.cross(axis, [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    at = Place(cube)
    for name in ("grain", "arm"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    at.edge = at.edge.astype(np.float32)
    lie = np.abs(cube.xyz01 - 0.5).argmin(axis=1)  # which way each edge runs
    return {"hero": Hero("bass"), "score": Score(), "at": at, "lie": lie,
            "spots": spots, "falls": falls, "where": cube.xyz01.astype(np.float32), "xyz": cube.xyz.astype(np.float32),
            "swirl": (np.arctan2(cube.xyz @ b, cube.xyz @ a)  / (2 * np.pi)).astype(np.float32),
            "home": HOME, "from": HOME, "gone": 9.0, "flow": 0.0, "turn": 0.0,
            "scraps": [], "shells": [], "echo": [], "gulp": 0.0, "size": 0.3, "thump": 0.0,
            "notes": 0, "count": 0, "wave": 0.0, "tilt": 0.0, "spits": 0, "burst": 9.0, "acts": 0, "ago": 999.0}


def heat(c, t):
    """Light loses energy as it climbs out: ice far away, amber, then ember at the edge."""
    steps = np.linspace(0, 1, 64)
    ramp = np.stack([np.interp(steps, (0, 0.5, 1), (c["ember"][i], c["amber"][i], c["ice"][i])) for i in range(3)], 1)
    return ramp.astype(np.float32)[(np.clip(t, 0, 1) * 63).astype(np.int8)]


def render(f, rgb):
    v, k, c, dt = f.state, f.knob, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        v["scraps"], v["shells"], v["echo"] = [], [], []
        v.update(home=HOME, gone=9.0, size=0.3, burst=9.0, acts=0, ago=999.0)
    v["thump"] = 1.0 if ear.beat else v["thump"] * np.exp(-beats / 0.6)
    v["gulp"] *= np.exp(-beats / 0.5)
    alive = min(1.0, 3 * f.energy)
    if s.drop or f.pad["burst"].pressed:
        v["burst"], v["shells"], v["scraps"], v["count"] = 0.0, [], [], 0
        v.update(home=HOME, gone=9.0)
    v["burst"] += beats
    v["ago"] += beats
    if s.drop:  # a second hit within the same chorus isn't a new chapter
        v["acts"] += v["ago"] > 200
        v["ago"] = 0.0
    eaten = s.togo < 10  # just before a drop the hole takes everything
    # Between the drops the hole is only a hole again
    storm = float(np.clip((s.storm - 0.57) / 0.25, 0, 1)) * (not f.pad["swallow"].held and not eaten)
    raging = storm > 0.4
    second = v["acts"] >= 2
    scene = s.scene % 3
    out = raging and scene == 0 and not second  # inside out
    twin = raging and second and scene < 2
    prowl = raging and scene == 2 and not second
    ringing = raging and second and scene == 2

    # --- where the hole is --------------------------------------------------------------
    v["gone"] += beats
    if ear.beat and raging and (prowl or twin):
        v["count"] += 1
        if v["count"] % (4 if prowl else 4 if scene == 0 else 2) == 0:
            v["from"] = v["home"]
            step = v["count"] // (4 if prowl else 2)
            v["home"] = v["home"] ^ ((4, 2, 1)[step % 3] if prowl else ORBIT[step % 4])
            if twin and v["home"] == v["from"]:
                v["home"] ^= 1
            v["gone"] = 0.0
    elif not raging and v["home"] != HOME:
        v.update({"from": v["home"], "home": HOME, "gone": 0.0})
    go = min(1.0, v["gone"] / 0.9)
    go = go * go * (3 - 2 * go)
    spot = (v["spots"][v["from"]] * (1 - go) + v["spots"][v["home"]] * go).astype(np.float32)
    apart = np.abs(v["where"] - spot)
    far = apart.sum(axis=1)  # 0 at the hole, 3 across the cube
    arm = apart.argmax(axis=1)
    side, whole = np.zeros(g.n, bool), far
    if twin:  # the other hole is always across the cube
        side = far > 1.5
        arm = np.where(side, (1 - apart).argmax(axis=1), arm)
        far = np.where(side, 3 - far, far)

    # The horizon. In a breakdown it eats the cube
    calm = min(1.0, s.calm / 56) if s.calm > 4 else 0.0
    goal = (0.24 + 0.05 * v["thump"] * s.drive) * k["horizon"]
    if out:
        goal = 0.0
    elif calm:
        goal = 0.3 + 1.9 * calm + 0.10 * np.sin(f.t * 0.6)
    if eaten:
        goal = max(goal, 3.2 * np.clip((10 - s.togo) / 9, 0, 1) ** 1.3)
    if f.pad["swallow"].held:
        goal = 3.2
    v["size"] += (goal - v["size"]) * (1 - np.exp(-beats / (0.3 if raging or eaten else 2.5)))
    size = v["size"]
    v["flow"] += beats * k["gravity"] * (0.16 + 0.16 * ear.rumble * s.drive)
    fall = far * np.sqrt(far)  # even steps of this are even steps of time, so things speed up and stretch

    # --- before the drop: scraps falling in -----------------------------------------------
    lone = (1 - storm) * alive
    act = min(3, s.opened // 32)
    if ear.beat and s.drive > 0.4 and not raging:
        for j in range(1 if act < 2 else 2):
            v["scraps"].append([0.0, (s.opened * 5 + j * 3) % 6])
        v["scraps"] = v["scraps"][-10:]
    for scrap in v["scraps"]:
        scrap[0] += beats * k["gravity"]
        head = 3.0 * max(0.0, 1 - scrap[0] / 5) ** (2 / 3)
        idx, gap = v["falls"][HOME][scrap[1]]
        long = 0.12 + 0.55 * (1 - head / 3) ** 1.5
        glow = np.clip((gap - head) * 14 + 1, 0, 1) * np.clip(1 - (gap - head) / long, 0, 1)
        rgb[idx] += heat(c, gap / 2.0) * (glow * lone * 1.1)[:, None]
        if scrap[0] > 5:
            v["gulp"] = 1.0
    v["scraps"] = [x for x in v["scraps"] if x[0] <= 5]
    if act and s.drive > 0.4 and lone > 0.05:  # snares crack the far corner, where it all comes from
        rgb += c["ice"] * (np.clip((far - 2.45) * 6, 0, 1) * ear.crack * lone * 0.7 * (ear.beats % 2))[:, None]

    # --- breakdown: starlight bent round a growing shadow ------------------------------------
    quiet = (1 - s.drive) * lone
    if quiet > 0.02:
        near = np.clip(1.5 - (far - size), 0, 1.5)
        star = (g.grain > 0.965) * (0.4 + 0.6 * np.sin(f.t * 0.8 + 60 * g.grain) ** 2)
        drift = (fall * 0.9 + v["flow"] + 0.37 * g.edge) % 1.0
        smear = np.clip((0.13 - drift) * 20, 0, 1) * (g.edge % 3 == 0) * near
        rgb += heat(c, (far - size) / 1.1 + 0.1) * ((star * 0.8 + 0.55 * smear) * quiet)[:, None]
        rgb += c["deep"] * (np.clip(far - size, 0, 1) * 0.07 * quiet)[:, None]

    # --- the drop ---------------------------------------------------------------------------
    if storm > 0.02:
        power = storm * (0.65 + 0.35 * ear.rumble)
        if (out or twin) and ear.beat:  # matter leaves the hole along the wires
            for j in range(2):
                v["spits"] += 1
                v["shells"].append([0.0, v["home"], (v["spits"] * 5 + j) % 6])
            v["shells"] = v["shells"][-6:]
        if out:  # one amber disc tips through the frame, a lurch on every beat
            v["tilt"] += beats * (0.10 + 0.55 * v["thump"] ** 2)
            disc = slab(turned(v["xyz"], yaw=v["tilt"], pitch=0.95), 0.17)
            rgb += (c["amber"] * 0.8 + c["ember"] * 0.2) * (inside(disc, 0.015) * power * 0.9)[:, None]
            rgb += c["ice"] * (np.clip((0.4 - far) * 16, 0, 1) * power * (0.25 + 0.75 * v["thump"]))[:, None]
        elif ringing:  # one axis stretches while the others shrink
            v["wave"] += beats / 4
            lie = v["lie"]
            reach = 0.5 + 0.5 * np.sin(2 * np.pi * (v["wave"] - lie / 3))
            reach = 0.10 + 0.85 * reach**2
            gap = 1 - g.arm  # 0 mid-edge, 1 in a corner
            tip = np.exp(-np.square((gap - reach) / 0.07))
            body = np.clip((reach - gap) * 12, 0, 1)
            rgb += c["deep"] * (body * (lie == 1) * power * 0.5)[:, None]
            rgb += c["gold"] * (tip * power * (0.5 + 0.5 * v["thump"]))[:, None]
        elif twin:  # two crescents: each hole eclipsed by a shadow that goes round it
            v["turn"] += beats / 4
            centre = (spot - 0.5) * 2.6
            a = 2 * np.pi * v["turn"]
            shade = 0.85 * np.array([np.cos(a), np.cos(a - 2.1), np.cos(a + 2.1)], np.float32)
            for sign, tone in ((1, c["amber"] * 0.8 + c["ember"] * 0.2), (-1, c["deep"] * 0.6 + c["ice"] * 0.4)):
                p = v["xyz"] - sign * centre
                moon = inside(ball(p, 1.65)) * (1 - inside(ball(p - shade, 1.25)))
                rgb += tone * (moon * power * (0.6 + 0.4 * v["thump"]))[:, None]
            # The tear between them opens on the snare
            rgb += c["gold"] * (np.clip((0.09 - np.abs(whole - 1.5)) * 30, 0, 1) * ear.crack * power)[:, None]
        elif prowl:  # it hunts from corner to corner, and the light has to turn and follow
            drift = (fall * 0.8 + v["flow"] * 2.8 + 0.31 * g.edge) % 1.0
            lit = np.clip((0.24 - drift) * 14, 0, 1) * np.clip((2.1 - far) * 8, 0, 1)
            rgb += heat(c, (far - 0.2) / 1.9) * (lit * power)[:, None]
        else:  # space itself dragged round the hole, faster further in
            v["turn"] += beats / 8
            wound = 2 * (v["swirl"] + v["turn"]) - 0.6 * far
            blade = 1 - np.abs(wound % 1.0 - 0.5) * 2
            lit = np.clip((blade - 0.66) * 16, 0, 1)
            rgb += heat(c, (far - 0.3) / 1.8) * (lit * power * (0.55 + 0.35 * v["thump"]))[:, None]

        for one in v["shells"]:
            one[0] += beats
            idx, gap = v["falls"][one[1]][one[2]]
            behind = 3.5 * (one[0] / 3) ** 0.8 - gap
            long = 0.16 if twin else 0.42
            block = np.clip(behind * 30, 0, 1) * np.clip((long - behind) * 30, 0, 1)
            tone = c["gold"] if twin else c["ice"] * 0.55 + c["deep"] * 0.45
            if out or twin:
                rgb[idx] = np.maximum(rgb[idx], tone * (block * power)[:, None])
        v["shells"] = [x for x in v["shells"] if x[0] < 3]

    # --- nothing leaves the black, and its rim burns ------------------------------------------
    rgb *= 1 - (0.35 + 0.25 * (not raging)) * h.shine * min(1.0, k["growl"])
    if not out:
        rgb *= np.clip((far - size) * 16, 0, 1)[:, None]
        rim = np.exp(-np.square((far - size - 0.07) / 0.05))
        glow = (0.30 + 0.7 * v["gulp"] + 0.4 * v["thump"] * s.drive) * alive
        rgb += (c["amber"] * 0.8 + c["ember"] * 0.2) * (rim * min(1.0, glow))[:, None]
    if v["burst"] < 2.2:  # the hole turns inside out: a hard shell, and nothing yet where it hasn't been
        front = 3.3 * (v["burst"] / 2.0) ** 0.75
        first = np.clip((front - whole) * 30, 0, 1) * np.clip((whole - front + 0.34) * 30, 0, 1)
        if second:  # two shells go through each other, gold where they cross
            other = np.clip((front - 3 + whole) * 30, 0, 1) * np.clip((3 - whole - front + 0.34) * 30, 0, 1)
            rgb *= np.clip((front - far) * 30, 0, 1)[:, None] * (1 - np.maximum(first, other))[:, None]
            both = first * other
            rgb += c["amber"] * (first - both)[:, None] + c["ice"] * (other - both)[:, None] + c["gold"] * both[:, None]
        else:
            rgb *= (np.clip((front - far) * 30, 0, 1) * (1 - first))[:, None]
            tail = np.clip((front - whole) * 30, 0, 1) * np.clip((whole - front + 0.85) * 30, 0, 1) - first
            rgb += c["ice"] * first[:, None] + c["deep"] * np.maximum(tail, 0)[:, None]
    rgb *= s.light

    # --- the growl ------------------------------------------------------------------------------
    reach = size + 0.12 + 1.05 * h.pitch
    if h.note:
        v["notes"] += 1
        v["echo"] = v["echo"][-3:] + [[0.0, reach, v["notes"] % 3]]
    loud = k["growl"] * alive * s.hero_light
    lead = arm == v["notes"] % 3  # one wire at a time, a new one each note
    tone = c["gold"] if not out else c["amber"]
    if twin:  # each hole growls in its own colour
        tone = np.where(side[:, None], c["ice"] * 0.6 + c["deep"] * 0.4, c["amber"] * 0.6 + c["gold"] * 0.4)
    if h.shine > 0.03:
        back = reach - far
        bite = np.clip((back + 0.02) * 16, 0, 1) * np.clip(1 - back / (0.16 + (0.30 if raging else 0.55) * h.level), 0, 1) ** 0.7
        bite = bite * (far > size)
        rgb += tone * (bite * lead * h.shine * (0.35 + 0.95 * h.level) * loud)[:, None]
    for one in v["echo"]:
        one[0] += beats
        place = one[1] + 1.5 * one[0] ** 0.8 if out else one[1] - 0.5 * one[0] ** 2
        fade = np.exp(-one[0] / 0.7)
        if fade > 0.04 and place > size:
            bar = np.exp(-np.square((far - place) / 0.09)) * (arm == one[2])
            rgb += (tone if twin else c["amber"]) * (bar * fade * 0.9 * loud)[:, None]
