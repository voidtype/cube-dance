"""A ripe avocado as big as the cube. Every edge is a cut through it: brown stone at its middle, then rings of butter
and lime out to a dark green skin in the corners. A steel blade chops along it a slice at a time, and the bass
swells the stone and pushes butter rings out of it. At first you see the half that holds the stone; the halves slide apart and twist opposite ways. On
the drop the stone is flicked up the posts and out through the roof, and falls back in for the next one. Later drops
quarter the fruit, and the stone leaves through the walls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Avocado", "artist": "Receptor", "bpm": 175.0, "seconds": 266}
SWATCHES = {"stone": "#b23a06", "glint": "#ff9c50", "butter": "#f4ee4a", "lime": "#62d012", "skin": "#0c5a20",
            "steel": "#cfe4ff"}
KNOBS = {"twist": Knob(1.0, 0.2, 2.5), "ripe": Knob(1.0, 0.5, 1.6)}
PADS = {"flick": Pad("fire", "stone"), "chop": Pad("fire", "steel")}


def unit(*v):
    return np.array(v, np.float32) / np.float32(np.linalg.norm(v))


CUTS = (unit(0, 1, 0), unit(1, 0, 0.25), unit(1, 1, 0), unit(0.25, 0, 1), unit(0, 1, -1))
WAYS = (unit(0, 1, 0), unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1), unit(-1, 0, 0), unit(0, 0, -1))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    # every rail of a truss counts as its middle line, so a cut goes straight across all of them
    small = np.abs(xyz).argmin(1)
    xyz = np.where(np.arange(3) == small[:, None], xyz, np.sign(xyz) * 1.3).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "xyz": xyz, "rr": (xyz * xyz).sum(1),
            "cut": 0, "open": 0.0, "speed": 0.0, "turn": 0.0, "rings": [], "flight": 99.0, "throws": 0, "blade": 99.0,
            "step": 0, "swell": 0.0, "chop": 99.0, "wait": 0.0}


def spun(axis, about, angle):
    """An axis turned about another."""
    c, s = np.cos(angle), np.sin(angle)
    return (axis * c + np.cross(about, axis) * s + about * float(about @ axis) * (1 - c)).astype(np.float32)


def pear(along, rr):
    """How deep in the fruit a light is, in metres from the middle: long, and narrower at the stalk."""
    return np.sqrt((along * 0.84)**2 + np.maximum(rr - along * along, 0) * (1 + 0.10 * along)**2)


def render(f, rgb):
    st, c, k, xyz, rr = f.state, f.colour, f.knob, f.state["xyz"], f.state["rr"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["flight"] = st["chop"] = 99.0
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    st["wait"] += beats

    # --- when to cut: at the drop, then every eight beats of it, and every sixteen elsewhere, on a beat
    every = 8 if storm > 0.4 else 16
    due = s.ear.beat and st["wait"] > every - 0.5 and alive > 0.2 and (s.opened > 32 or s.drops > 0)
    if s.drop or due or f.pad["chop"].pressed:
        st["cut"] = 0 if s.drop and s.drops == 1 else (st["cut"] + 1) % len(CUTS)
        st["wait"] = st["blade"] = 0.0
        st["speed"], st["open"], st["turn"] = 9.0 if storm > 0.4 or s.drop else 3.0, 0.0, 0.0
    if s.drop or due and storm > 0.4 or f.pad["flick"].pressed:
        st["flight"] = 0.0
        st["throws"] = 0 if s.drop else st["throws"] + 1
    for name in ("blade", "flight", "chop"):
        st[name] = min(99.0, st[name] + beats)
    normal = CUTS[st["cut"]]
    parted = s.opened > 32 or s.drops > 0
    quarters = s.drops >= 2 and storm > 0.3
    # the halves slide apart, and their twist is flung then slows
    st["open"] += ((0.17 if parted else 0.0) - st["open"]) * (1 - float(np.exp(-beats / 0.5)))
    drift = 0.30 + 0.6 * storm
    st["speed"] += (drift - st["speed"]) * (1 - float(np.exp(-beats / 0.7)))
    st["turn"] += 0.35 * st["speed"] * beats * k["twist"] * parted

    # --- the fruit
    side = xyz @ normal
    half = side > 0
    lean = unit(*(normal + 1.3 * np.roll(normal, 1) + (0.2, 0.1, 0.3)))
    along = np.where(half, xyz @ spun(lean, normal, st["turn"]), xyz @ spun(lean, normal, -st["turn"]))
    gap = np.abs(side)
    if quarters:                                          # a second blade, square to the first
        other = unit(*np.cross(normal, (0.3, 0.5, 1.0)))
        side2 = xyz @ other
        along = np.where(side2 > 0, along, -along)
        gap = np.minimum(gap, np.abs(side2))
    deep = pear(along, rr)
    st["swell"] = float(max(st["swell"] * np.exp(-beats / 0.5), h.level))
    push = 0.05 * st["swell"]
    flesh = np.clip(1.4 - np.abs(deep - 1.93 - push) / 0.028, 0, 1)
    rind = np.clip(1.4 - np.abs(deep - 2.09 - push) / 0.024, 0, 1)
    skin = np.clip((deep - 2.26) * 30, 0, 1)
    body = alive * (0.35 + 0.35 * min(1.0, s.opened / 32) + 0.7 * storm)
    butter, lime = flesh * float(body), rind * float(body * 0.8)
    skin *= float(alive * (0.6 + 0.8 * s.ear.thump))
    # each bass note squeezes a ring of butter out of the middle
    if h.note and alive > 0.2:
        st["rings"].append([0.0, 0.6 + 0.4 * h.level])
    st["rings"] = st["rings"][-3:]
    for ring in st["rings"]:
        ring[0] += beats
        far = 1.72 + 0.62 * (1 - np.exp(-ring[0] / 0.9))
        i = np.flatnonzero(np.abs(deep - far) < 0.03 * k["ripe"])
        lit, green = float(1.2 * ring[1] * np.exp(-ring[0] / 1.1) * alive), 0.6 * min(1.0, ring[0])
        butter[i] += lit * (1 - green)
        lime[i] += lit * green
    st["rings"] = [r for r in st["rings"] if r[0] < 3.5]
    whole = gap > st["open"]
    skin *= whole
    if storm < 0.3:                                       # till the drop you're shown the half with the stone in it
        whole &= half
    rgb += np.stack((butter * whole, lime * whole, skin), 1).astype(np.float32) @ np.stack((c["butter"], c["lime"], c["skin"]))

    # --- the blade: it chops along the fruit on the snare, and goes right through for a real cut
    if s.ear.snap and st["chop"] > 0.8 and storm < 0.4 and s.drive > 0.3:
        st["chop"], st["step"] = 0.0, (st["step"] + 1) % 7
    if st["chop"] < 1.6:
        x = xyz @ CUTS[1] - (-1.2 + 0.4 * st["step"])
        fallen = 1.5 - 3.4 * min(1.0, st["chop"] / 0.25)  # it comes down from the top
        i = np.flatnonzero((np.abs(x) < 0.055) & (xyz[:, 1] > fallen))
        rgb[i] += c["steel"] * float(np.exp(-st["chop"] / 0.5) * alive)
    if st["blade"] < 2.5:
        reach = -1.9 + 3.8 * min(1.0, st["blade"] / 0.6)
        a = xyz @ unit(*np.cross(normal, (0.3, 0.5, 1.0)))
        i = np.flatnonzero((gap < 0.075) & (a < reach))
        rgb[i] = c["steel"] * float(1.2 * np.exp(-max(0, st["blade"] - 0.6) / 0.7) * alive)
    rgb *= s.light

    # --- the stone. It sits in one half, or it's on its way out, gone, and back.
    t = st["flight"]
    size, middle, out = 1.68 + 0.07 * st["swell"], normal * 0.27, 0.0
    if t < 6:
        way = WAYS[st["throws"] % 6] if quarters else WAYS[0]
        if t < 2.5:
            out = 3.3 * (1 - (1 - t / 2.5)**1.7)
        elif t < 3.5:
            out = 3.3
        else:
            out = 3.3 * (1 - ((t - 3.5) / 2.5)**2)
        size, middle = size + (1.92 - size) * min(1, out / 0.7), way * out + normal * 0.27 * max(0, 1 - out)
    d = np.sqrt(np.maximum(rr - 2 * (xyz @ middle.astype(np.float32)) + float(middle @ middle), 0))
    size = float(size)
    rgb *= np.clip((d - size - 0.015) * 30, 0, 1)[:, None]
    i = np.flatnonzero(d < size)
    rim = np.clip(1 - (size - d[i]) / 0.035, 0, 1)        # a wet shine round the outside
    grain = 0.75 + 0.25 * np.sin(11 * xyz[i, 0] + 9 * xyz[i, 1] - 7 * xyz[i, 2])
    glow = (0.40 + 0.65 * st["swell"] + 0.45 * (t < 6)) * alive * s.hero_light
    rgb[i] += c["stone"] * (grain * glow)[:, None] + c["glint"] * (rim * glow * 0.8)[:, None]
    f.light("flick", c["stone"], 0.3 + 0.7 * st["swell"])
