"""Someone in a current who stops swimming. A small coral figure works its way along the frame
while cold navy sheets of water come down at it, one after another, always dead against it. Each
note of the riff is a stroke: an arm reaches out ahead, pulls through, and gains a little ground.
Each sheet that breaks over the figure takes it back again. Every so often the current wins, drags
it back round a corner, and comes from a new side.

At the drop it stops fighting. It lies back with its arms gone, the water turns soft lilac, and the
sheets swing open into great blades that wheel round one long diagonal of the cube, carrying the
figure the whole way round, six edges, without a stroke. Now each note is only a ripple spreading
from where it floats. The second time it's carried the other way, wearing a ring of still water.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "12A - Let It Happen - Soulwax Remix", "artist": "125", "bpm": 124.99, "seconds": 555}
SWATCHES = {"navy": "#0a24a0", "cold": "#4a86ff", "coral": "#ff4a30", "skin": "#ffd0b0", "lilac": "#9a50ff", "foam": "#e6d8ff"}
KNOBS = {"figure": Knob(1.0, 0.2, 1.5), "water": Knob(1.0, 0.1, 1.5), "current": Knob(1.0, 0.4, 2.0)}
PADS = {"let go": Pad("hold", "lilac"), "wave": Pad("fire", "cold")}
WAY = (5, 7, 3, 2, 0, 4)  # corners round the six edges that never touch the long diagonal


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    points = np.array([cube.corner_xyz[i] for i in WAY], np.float32) * 0.885
    axis = np.array([1, 1, -1]) / np.sqrt(3)
    u = points[0] - axis * (points[0] @ axis)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    if points[1] @ w < 0:
        w = -w
    angle = np.arctan2(xyz @ w, xyz @ u) / TAU % 1.0
    # Where the figure's own angle is, for blades that carry it exactly
    steps = np.linspace(0, 6, 241)
    k = steps.astype(int) % 6
    along = points[k] + (points[(k + 1) % 6] - points[k]) * (steps % 1)[:, None]
    turn = np.unwrap(np.arctan2(along @ w, along @ u)) / TAU
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "xyz": xyz, "points": points,
            "angle": angle.astype(np.float32), "steps": steps, "turn": turn, "at": 0.4, "zone": 0, "act": 0,
            "normal": np.array([0.0, -1.0, 0.0]), "sheets": np.array([-1.2, 0.3, 1.8]), "stroke": 9.0, "arm": 0,
            "push": 0.0, "hit": 0.0, "rings": [], "ease": 0.0, "big": False, "round": -1.0}


def spot(v, p):
    p = p % 6
    i = int(p)
    a, b = v["points"][i], v["points"][(i + 1) % 6]
    return a + (b - a) * (p - i)


def far(v, p):
    return np.sqrt(np.square(v["xyz"] - np.asarray(p, np.float32)).sum(axis=1))


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["rings"], v["ease"], v["big"], v["act"] = [], 0.0, False, 0
    awake = min(1.0, 0.25 + 2.5 * f.energy) if f.energy > 0.01 else 0.12
    v["big"] = s.drop or f.pad["let go"].held or s.storm > (0.42 if v["big"] else 0.62)
    if s.drop:
        v["ease"], v["round"] = 1.0, 1.0 if s.drops % 2 == 0 else -1.0
        v["rings"] = [[0.0, spot(v, v["at"])]]
    v["ease"] += (v["big"] - v["ease"]) * (1 - np.exp(-beats / (0.3 if v["big"] else 3.0)))
    ease = v["ease"]
    way = -1 if f.reverse else 1
    here = spot(v, v["at"])

    # --- cold sheets of water, always dead against the way it's swimming
    zone = v["zone"]
    p = v["points"]
    against = p[zone % 6] - p[(zone + 1) % 6] + 0.55 * (p[(zone + 1) % 6] - p[(zone + 2) % 6])
    against = against / np.linalg.norm(against)
    v["normal"] += (against - v["normal"]) * (1 - np.exp(-beats / 2.5))
    normal = v["normal"] / (np.linalg.norm(v["normal"]) + 1e-6)
    lurch = 0.16 + 0.55 * ear.thump * s.drive
    v["sheets"] = v["sheets"] + way * beats * lurch * k["current"] 
    v["sheets"] = np.where(v["sheets"] > 2.3, v["sheets"] - 4.5, v["sheets"])
    if f.pad["wave"].pressed:
        v["sheets"][int(v["sheets"].argmin())] = -1.6
    depth = v["xyz"] @ normal.astype(np.float32)
    mine = float(here @ normal)
    breaking = float(np.clip(1 - np.abs(v["sheets"] - mine).min() / 0.22, 0, 1))
    if ease < 0.98:
        many = 3 if s.opened > 32 or s.drops else 2
        for q in v["sheets"][:many]:
            behind = q - depth  # metres since the front went over
            sheet = np.clip(behind / 0.03, 0, 1) * np.clip(1 - behind / 0.50, 0, 1) ** 0.8
            front = (behind > 0) & (behind < 0.07)
            rgb += c["navy"] * (sheet * (0.75 + 0.35 * ear.thump) * awake * (1 - ease) * k["water"])[:, None]
            rgb += c["cold"] * (front * 0.55 * awake * (1 - ease) * k["water"])[:, None]

    # --- the same water once it's let go: blades wheeling round the long diagonal
    if ease > 0.02:
        mark = float(np.interp(v["at"] % 6, v["steps"], v["turn"]))
        view = s.scene % 3
        blades, wide = ((3, 0.44), (1, 0.42), (6, 0.36))[view]
        back = ((mark - v["angle"]) * v["round"] * way * blades + 0.10) % 1.0
        blade = np.where(back < wide, 1 - 0.75 * back / wide, 0)
        lip = back < 0.035 * blades ** 0.5
        swell = 0.85 + 0.40 * ear.thump + 0.12 * h.level
        rgb += c["lilac"] * (blade * swell * ease * k["water"])[:, None]
        rgb += c["foam"] * (lip * 0.55 * ease * k["water"])[:, None]

    # --- the figure
    v["stroke"] += beats
    v["hit"] *= np.exp(-beats / 0.5)
    if h.note:
        if ease > 0.5:
            v["rings"] = v["rings"][-3:] + [[0.0, here]]
        elif v["stroke"] > 0.4:
            v["stroke"], v["push"] = 0.0, v["push"] + 0.17
            v["arm"] ^= 1
    if ease > 0.5:
        v["at"] = (v["at"] + way * v["round"] * beats * 6 / 32 * k["current"]) % 6
        v["zone"] = int(v["at"])
        v["push"] = 0.0
    else:
        act = s.opened // 64
        if act != v["act"]:  # the current wins and drags it back round a corner, or it claws its way up again
            v["act"], v["zone"] = act, 0 if zone else 5
        ground = (v["at"] - v["zone"] + 1.5) % 6 - 1.5
        step = v["push"] * (1 - np.exp(-beats / 0.25))
        v["push"] -= step
        loss = 0.10 + 0.50 * breaking + (0.9 if ground > 0.85 else 0)
        loss = 0.0 if ground < 0.15 else loss * (0.3 if s.calm > 4 else 1)
        v["at"] = (v["at"] + step - loss * beats) % 6
        v["hit"] = max(v["hit"], breaking)

    # Ripples, the only thing it still does
    for ring in v["rings"]:
        ring[0] += beats
        gap = np.abs(far(v, ring[1]) - 0.35 - 0.75 * ring[0])
        rgb += c["foam"] * (np.clip(1.4 - gap / 0.05, 0, 1) * max(0, 1 - ring[0] / 2.6) * 0.9)[:, None]
    v["rings"] = [ring for ring in v["rings"] if ring[0] < 2.6]
    rgb *= s.light * (1 - 0.25 * h.shine)

    power = k["figure"] * awake * s.hero_light
    here = spot(v, v["at"])
    gap = far(v, here)
    ahead = v["round"] if ease > 0.5 else 1.0
    body = np.minimum(gap, far(v, spot(v, v["at"] - 0.11 * ahead)))
    if ease > 0.5:
        body = np.minimum(body, far(v, spot(v, v["at"] - 0.22 * ahead)))
        calm = 0.92 if s.drops >= 2 else 0.66
        rgb *= np.clip((gap - calm) / 0.06, 0.06, 1)[:, None]  # still water round it
        if s.drops >= 2:
            rgb += c["skin"] * ((np.abs(gap - calm) < 0.05) * 0.8 * power)[:, None]
    else:
        rgb *= np.clip((gap - 0.55) / 0.06, 0.10, 1)[:, None]
        reach = v["stroke"] / 0.8
        if reach < 1:  # out in front, pulled through, gone behind
            hand = far(v, spot(v, v["at"] + 0.42 - 0.75 * reach ** 1.3))
            rgb += c["skin"] * ((hand < 0.25) * (1.2 - 0.5 * reach) * power)[:, None]
    shape = np.clip((0.36 - body) / 0.04, 0, 1)
    head = np.clip((0.27 - gap) / 0.03, 0, 1)
    glow = 1.25 - 0.35 * v["hit"] * (ease < 0.5) + 0.25 * h.level
    rgb *= (1 - shape)[:, None]
    rgb += c["coral"] * (shape * glow * power)[:, None]
    rgb += c["skin"] * (head * 0.28 * glow * power)[:, None]
    f.light("let go", c["lilac"], 0.3 + 0.7 * ease)
