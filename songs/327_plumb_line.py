"""A plumb line. The whole frame leans: every post and rail is painted in crooked bands of dusty rose and slate, and
they rock with the bass. One thin silver thread is true: it hangs from the middle of the front top, down both front
posts, to a weight at rest in the middle of the front floor, and the voice is what makes it glow. The kick drops a
splash from the weight along the floor, the snare plucks the thread. At the drop it is plucked hard, the weight starts
to swing up the posts and back, and one post after another swings upright to agree with it, then falls crooked again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Commix - Be True", "artist": "", "bpm": 174.0, "seconds": 400}
SWATCHES = {"rose": "#e0355e", "blush": "#ff7a86", "slate": "#3a6cc0", "silver": "#eaf2ff"}
KNOBS = {"lean": Knob(1.0, 0.3, 1.6), "thread": Knob(1.0, 0.4, 1.5)}
PADS = {"pluck": Pad("fire", "silver")}


def setup(cube):
    at = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    axis = np.abs(xyz).argmin(axis=1)
    # Down the thread: 0 in the middle of the front top, 4 at the weight, minus on the left
    ax, ay = np.abs(x) / 1.35, y / 1.35
    mid = axis == 0  # the rails across the front; corners go by whichever side they're nearer
    down = np.where((np.abs(y) > 0.95) & (mid | (np.abs(ay) >= ax)) & (ay > 0), ax,
                    np.where((np.abs(y) > 0.95) & (mid | (np.abs(ay) >= ax)), 4 - ax, 2 - ay))
    # Which post each light belongs to, 0 and 1 are the front ones
    col = (x > 0) * 1 + (z < 0) * 2
    front = z > 0.9
    # Across the front of a post or along a rail, to slant the bands with
    side = np.where(np.abs(x) > 0.93, np.abs(x) - 1.18, 0) * np.sign(x) + 0.7 * np.where(np.abs(z) > 0.93, np.abs(z) - 1.18, 0)
    rail = np.where(axis == 0, x, z)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "down": (np.sign(x) * down).astype(np.float32),
            "far": down.astype(np.float32), "col": col, "front": front, "side": side.astype(np.float32), "y": y, "x": x,
            "post": np.abs(y) < 1.02, "axis": axis, "rail": rail.astype(np.float32),
            "thread": (z > 1.30) & (np.maximum(np.abs(x), np.abs(y)) > 1.25),
            "near": np.where(front, 1.0, np.where(z > -0.9, 0.42, 0.20)).astype(np.float32),
            "true": np.zeros(4), "rock": 0.0, "vel": 0.0, "roll": 0.0, "swing": 0.0, "reach": 0.0,
            "splash": [], "pluck": 0.0, "phase": 0.0, "slam": 0.0, "turn": 0, "ring": []}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["splash"].clear()
        st["ring"].clear()
        st["true"][:] = 0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    n, scene = ear.beats, s.scene % 4
    far, y = st["far"], st["y"]

    # --- what the drums do ------------------------------------------------------------
    if ear.kick and drive > 0.3:
        st["splash"] = st["splash"][-3:] + [0.0]
        st["vel"] += 1.1 if n % 2 else -1.1
    if ear.snap or f.pad["pluck"].pressed:
        st["pluck"] = 1.0
        if drive > 0.4:
            st["ring"] = st["ring"][-2:] + [0.0]
    if s.drop:
        st["slam"], st["pluck"], st["phase"], st["swing"] = 1.0, 1.0, 0.0, 0.0
        st["true"][:] = 0
    st["pluck"] *= np.exp(-beats / 1.1)
    st["slam"] *= np.exp(-beats / 3.0)
    # The crooked frame rocks like something heavy on a spring, pushed by the kick
    if dt > 0:
        st["vel"] += (-7.0 * st["rock"] - 1.6 * st["vel"]) * min(beats, 0.2)
        st["rock"] += st["vel"] * min(beats, 0.2)
    st["rock"] = float(np.clip(st["rock"], -1, 1))

    # --- which posts agree with the thread --------------------------------------------
    goal = np.zeros(4)
    if storm > 0.5:
        if scene == 0:
            goal[[(0, 1, 3, 2)[n // 2 % 4], (3, 2, 0, 1)[n // 2 % 4]]] = 1  # in turn, one front, one back
        elif scene == 1:
            goal[[n % 2, 3 - n % 2]] = 1
        elif scene == 2:
            goal[: 1 + n // 4 % 4] = 1  # one more each bar until all are true
        else:
            goal[:] = n // 4 % 2
    elif drive > 0.4 and s.opened > 32:
        goal[n // 4 % 2] = 1
    st["true"] += (goal - st["true"]) * (1 - np.exp(-beats / 0.16))
    true = st["true"][st["col"]].astype(np.float32)

    # --- the leaning world: bands, slanted on a crooked post, level on a true one ------
    st["roll"] += way * beats * (0.02 + 0.05 * drive)
    lean = k["lean"] * (1 - true) * np.float32(1.15 + 0.75 * st["rock"])
    wide = 0.72
    level = np.where(st["post"], y + lean * st["side"] * 1.5 + 0.22 * st["rock"] * np.sign(st["x"]) * (1 - true),
                     st["rail"] + lean * (y - np.sign(y) * 1.18) * 1.5 + 0.22 * st["rock"])
    v = (level + st["roll"]) / wide
    cell = np.floor(v).astype(int)
    part = v - cell
    fill = np.float32(0.20 + 0.10 * drive * ear.rumble + 0.12 * ear.thump * drive)
    band = np.clip((fill - np.abs(part - 0.5) * 2 * 0.72) / 0.03, 0, 1)
    rose = (cell + st["col"]) % 2 == 0
    loud = (0.30 + 0.35 * drive + 0.25 * storm) * (1 - 0.35 * h.shine)
    beat = np.where(rose, 0.65 + 0.6 * ear.thump, 0.8 + 0.6 * ear.crack)
    base = band * loud * beat * alive * st["near"]
    rgb += np.where(rose[:, None], c["rose"], c["slate"]) * base[:, None]
    # A post that agrees goes blush all the way up, between its bands
    rgb += c["blush"] * (st["post"] * true * (1 - band) * (np.abs(part - 0.5) > 0.44) * drive * 0.75 * st["near"] * alive)[:, None]

    # --- the kick: a splash from the weight, out along the floor and up the posts ------
    st["splash"] = [q + beats for q in st["splash"] if q < 1.9]
    for q in st["splash"]:
        gap = (4 - far) - 1.9 * q
        rgb += c["blush"] * (st["front"] * np.clip(1 - np.abs(gap + 0.16) / 0.20, 0, 1) * (1 - q / 1.9) * drive * alive * 1.3)[:, None]
    # --- the snare: the pluck runs down the front from the hook -------------------------
    st["ring"] = [q + beats for q in st["ring"] if q < 1.5]
    for q in st["ring"]:
        gap = far - 2.8 * q
        rgb += c["silver"] * (st["front"] * np.clip(1 - np.abs(gap) / 0.13, 0, 1) * (1 - q / 1.5) * drive * alive * 0.8)[:, None]
    # The drop: all true at once for a moment, then the lean comes back
    if st["slam"] > 0.03:
        beads = np.abs((y + 1.35) / 0.45 % 1 - 0.5) < 0.16
        rgb += c["blush"] * (st["post"] * beads * st["slam"] * 0.8)[:, None]
    rgb *= s.light

    # --- the thread and its weight, the only true thing --------------------------------
    st["phase"] += way * beats * 2 * np.pi * 0.75
    # A plucked string: standing waves with still points, as wide as it was hit
    wave = np.sin(np.pi * 1.5 * far) * np.sin(st["phase"])
    shake = st["pluck"] * (0.35 + 0.65 * drive)
    glow = (0.09 + 0.16 * (1 - drive) + 0.50 * h.level * (1 - 0.6 * storm)) * (1 - 0.55 * shake * np.abs(wave))
    line = st["thread"] * glow
    # As it shakes it spreads over the lanes next to it
    line = np.maximum(line, st["front"] * (np.abs(wave) * shake > 0.70) * 0.70)
    shown = alive * s.hero_light * k["thread"]
    rgb += c["silver"] * (line * shown)[:, None]
    # The weight: still in the middle, until the drop sets it swinging
    st["reach"] += ((1.0 if storm > 0.5 else 0.0) - st["reach"]) * (1 - np.exp(-beats / (0.5 if storm > 0.5 else 4.0)))
    st["swing"] += way * beats / (8.0 if scene in (0, 2) else 4.0)
    where = 1.9 * st["reach"] * np.sin(2 * np.pi * st["swing"])
    half = (0.30 + 0.12 * h.level + 0.10 * ear.thump * drive) * f.size
    for place in ((where, -where) if storm > 0.5 and scene == 3 else (where,)):
        d = np.sign(st["x"]) * (4 - far) - place
        weight = np.clip((half - np.abs(d)) / 0.04, 0, 1) * st["front"]
        clear = np.clip((half + 0.16 - np.abs(d)) / 0.04, 0, 1) * st["front"]  # dark round it, so it stands out
        rgb *= (1 - clear * min(1.0, 2 * shown))[:, None]
        rgb += c["silver"] * (weight * shown * (0.85 + 0.15 * h.level))[:, None]
    # and the hook it hangs from
    hook = (far < 0.12) * st["front"]
    rgb += c["silver"] * (hook * shown * 0.8)[:, None]
    f.light("pluck", c["silver"], 0.3 + 0.7 * st["pluck"])
