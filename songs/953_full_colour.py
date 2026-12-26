"""Tie-dye. The frame is white cotton, bunched and bound with black string at all eight corners. Every kick drops
fresh dye in the middle of an edge, fuchsia, indigo or turmeric: it soaks outwards with a ragged front, pushes
the last colour ahead of it, and stops dead at the knot. Every snare yanks the strings and the white wraps show.
Before the drop the knots tighten until the colour is squeezed into the middle of each edge.
On the drop the strings are cut: the cloth springs open from the corners into huge ragged bands of dye with a thin
white line where each string had been. They are rings, then a pinwheel, then folded chevrons, then rings from two
corners at once, always on the move and shoved on by each kick. The second time the cloth opens as the pinwheel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "09 Full Colour", "artist": "", "bpm": 172.0, "seconds": 267}
SWATCHES = {"fuchsia": "#ff0f8a", "indigo": "#3412ff", "turmeric": "#ffa400", "cotton": "#fff4e6"}
KNOBS = {"dye": Knob(1.0, 0.2, 1.4), "bleed": Knob(1.0, 0.2, 2.0)}
PADS = {"cut": Pad("fire", "cotton")}
FRONT = (2, 10, 0, 1)                       # left post, top, right post, bottom, as Place numbers the edges
BEHIND = {2: (4, 7), 10: (8, 3), 0: (6, 9), 1: (5, 11)}   # what gets dyed along with each of them


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    rng = cube.rng
    # A ragged edge: a few smooth waves through space, and each strip of cotton takes the dye differently
    rag = sum(np.sin(cube.xyz @ rng.normal(0, w, 3) + rng.random() * TAU) for w in (4, 7, 12)) / 3
    rag = (0.6 * rag + 0.9 * (at.lane - 0.5) + 0.25 * (at.grain - 0.5)).astype(np.float32)
    back = 1 - z
    low = np.sqrt(x * x + (y + 1) ** 2 + 0.6 * back**2)
    two = np.minimum(np.hypot(x + 1, y - 1), np.hypot(x - 1, y - 1))
    two = np.sqrt(two**2 + 0.6 * back**2)
    wheel = np.arctan2(y, x) * 6 / TAU + 0.9 * back
    fold = 1.7 * np.abs(x) - 1.5 * y + 0.7 * back + 4
    cloth = np.stack((low * 1.35, wheel / 2 + 9, 0.66 * fold, two * 1.5)).astype(np.float32)
    # The pinwheel has to meet itself, so its ragged edge is smaller
    cloth += rag * np.array([0.12, 0.11, 0.12, 0.12], np.float32)[:, None]
    return {
        "hero": Hero("lead", 350, 1500), "score": Score(), "at": at, "x": x, "y": y,
        "front": z > 0.7, "face": np.where(z > 0.7, 1.0, 0.7).astype(np.float32),
        "thin": np.where(z > 0.7, 1.0, 0.55).astype(np.float32), "arm": at.arm.astype(np.float32), "rag": rag, "cloth": cloth,
        "reach": np.full(12, 0.5), "age": np.full(12, 30.0), "new": np.arange(12) % 3, "old": (np.arange(12) + 1) % 3,
        "turn": 0, "seep": 0.0, "knot": 0.3, "yank": 0.0, "push": 0.0, "flow": 0.0, "open": 0.0, "cut": 9.0, "drops": [],
    }


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h, dt = v["hero"], f.dt
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    dyes = np.stack((c["fuchsia"], c["indigo"], c["turmeric"]))
    if f.discontinuity:
        v["drops"].clear()
        v.update(open=0.0, cut=9.0, push=0.0)

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    if s.drop or f.pad["cut"].pressed:
        v["cut"], v["open"], v["flow"] = 0.0, 1.0, 0.0
    v["cut"] += beats
    ease("open", float(s.storm > 0.6 and s.drive > 0.4 or v["cut"] < 8), 1.0, 2.0)
    opened, drive = v["open"], s.drive
    v["yank"] = 1.0 if ear.snap else v["yank"] * np.exp(-beats / 0.6)
    v["push"] = v["push"] * np.exp(-beats / 0.35) + (ear.kick or ear.beat and ear.thump < 0.5)
    v["seep"] += beats

    # --- bound: dye soaks along each edge and stops at the knots
    if opened < 0.99:
        busy = drive > 0.5
        if busy and ear.kick or v["seep"] > (2 if busy else 4):
            v["seep"] = 0.0
            v["turn"] += 1
            one = FRONT[v["turn"] % 4]
            wet = (one, BEHIND[one][v["turn"] // 4 % 2]) if busy else (one,)
            for e in wet + ((FRONT[(v["turn"] + 2) % 4],) if busy else ()):
                v["old"][e], v["new"][e] = v["new"][e], (v["new"][e] + 1) % 3
                v["reach"][e] = v["age"][e] = 0.0
        v["age"] += beats
        v["reach"] += (1.0 - v["reach"]) * (1 - np.exp(-beats * k["bleed"] * (0.55 if busy else 0.16)))
        squeeze = np.clip(1 - s.togo / 16, 0, 1) if s.togo < 90 else 0.0
        ease("knot", 0.36 + 0.40 * squeeze - 0.05 * ear.rumble * drive, 0.3)
        e = v["at"].edge
        out = 1 - v["arm"] + 0.12 * v["rag"]            # 0 in the middle of an edge, 1 in a corner
        end = 1 - v["knot"] + 0.02 * ear.rumble
        soaked = (1 - v["arm"]) < end                    # the string: a hard stop
        reach = (v["reach"] * end * 1.05).astype(np.float32)[e]
        inner = out < reach
        rim = np.clip(1 - np.abs(out - reach) / 0.05, 0, 1)
        # fresh dye is bright, and it dries: by the time the string has moved on it has gone dark
        dry = 1.5 if busy else 4.0
        wet = np.exp(-v["age"] / dry).astype(np.float32)[e]
        power = np.where(inner, 1.15 * wet, 0.9 * wet**2) * (wet > 0.17)
        hue = np.where(inner, v["new"][e], v["old"][e])
        level = power * soaked * v["face"] * (1 - opened) * alive * k["dye"]
        if not busy:  # by itself the back stays plain, unlit cotton
            level *= np.where(v["front"], 1.0, 0.25 + 0.75 * drive)
        rgb += dyes[hue] * level[:, None]
        rgb += c["cotton"] * (rim * soaked * wet * v["face"] * 0.45 * (1 - opened) * alive)[:, None]
        # the wraps of string at each knot, pulled tight by the snare
        wrap = (np.abs(1 - v["arm"] - end - 0.07) < 0.028) | (np.abs(1 - v["arm"] - end - 0.17) < 0.028)
        tight = v["yank"] * (0.25 + 0.75 * drive) + 0.8 * squeeze
        rgb += c["cotton"] * (wrap * v["face"] * min(1.0, tight) * (1 - opened) * alive * 0.9)[:, None]

    # --- cut loose: the whole cloth in moving bands
    if opened > 0.01:
        surge = 0.17 + 0.95 * v["push"] * (0.5 + 0.5 * drive)
        v["flow"] += beats * surge * k["bleed"]
        kind = (s.scene + (1 if s.drops >= 2 else 0)) % 4
        way = -1 if kind == 1 and s.scene % 2 else 1
        # whole turns of six bands keep the numbers small and the colours in step
        band = v["cloth"][kind] - way * (v["flow"] % 6) + 6
        if v["cut"] < 3:  # crumpled up in the corners at first, then it springs flat
            band = band + 2.5 * np.exp(-2.2 * v["cut"]) * (1 - v["arm"])
        whole = band.astype(np.int32)
        part = band - whole
        wide = (0.40 + 0.18 * ear.rumble) * v["thin"]     # the crowd's side is the good side of the cloth
        dyed = part < wide
        line = v["front"] & (np.abs(part - 0.78) < 0.045 + 0.05 * v["yank"])
        glow = np.where(dyed, 1.12 - 0.30 * part / wide, 0) * (0.82 + 0.30 * min(1.0, v["push"]))
        show = v["face"] * opened * alive
        if v["cut"] < 1.2:
            spring = 1.7 * v["cut"] - v["arm"]
            show = show * (spring > 0)
            rgb += c["cotton"] * (np.clip(1 - np.abs(spring) / 0.14, 0, 1) * v["face"] * alive)[:, None]
        rgb += dyes[whole % 3] * (glow * show * k["dye"])[:, None]
        rgb += c["cotton"] * (line * show * (0.40 + 0.60 * v["yank"]))[:, None]

    rgb *= s.light

    # --- the tune: drops of bleach. Each note burns a white hole in the colour along the front, low left to high right
    if h.note:
        v["drops"] = v["drops"][-3:] + [[0.0, float(np.clip(1.7 * h.pitch - 0.85, -0.85, 0.85))]]
    for one in v["drops"]:
        one[0] += beats
        if one[0] < 1.6:
            gap = np.abs(v["x"] - one[1]) + 0.05 * v["rag"]
            size = 0.10 + 0.28 * (1 - np.exp(-one[0] / 0.4))
            here = v["front"] & (np.abs(v["y"]) > 0.7)
            fade = (1 - one[0] / 1.6) * alive * s.hero_light
            rgb *= (1 - 0.85 * fade * (here & (gap < size + 0.08)))[:, None]
            ring = here & (gap < size) & (gap > size - 0.13)
            rgb += c["cotton"] * (ring * fade * 1.1)[:, None]
    f.light("cut", c["cotton"], 0.2 + 0.8 * v["yank"])
