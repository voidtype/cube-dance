"""A cane field at night. Every upright strip is its own green stalk, with dark joints and its own height, and
the growling bass is the sap: each note lights the stalks from the root, the more open the sound the higher.
On a snare a thin steel line crosses on a slant, the tops slide downhill along the cut and off down the top
rail, and the stubs grow back. In a breakdown only a breath of moonlight moves through uncut cane.
At the drop the cuts come crosswise, both ways, and each opens a slot of hard daylight straight through the
whole frame. The next eight bars, and the start of the
second drop, dice it: three parallel slots at a time, in a low red sun."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01. A.M.C & Sota - Machete (A.M.C Remix)", "artist": "", "bpm": 174.0, "seconds": 181}
SWATCHES = {"leaf": "#0f8a12", "sap": "#86f01c", "steel": "#d4ecff", "day": "#fff0c4", "sun": "#ff5a1a", "moon": "#2f9f86"}

# Slants: the blade's normal, and the axis and way the cut tops slide (downhill)
GENTLE = (((0.50, 0.85, 0.12), 0, 1), ((0.12, 0.85, -0.50), 2, -1), ((-0.50, 0.85, 0.12), 0, -1), ((0.10, 0.85, 0.50), 2, 1))
STEEP = ((0.74, 0.62, 0.26), (-0.74, 0.62, 0.26), (0.26, 0.62, -0.74), (0.26, 0.62, 0.74))


def setup(cube):
    rng, xyz = cube.rng, cube.xyz
    x, y, z = xyz.T
    upright = np.array(cube.posts)
    for part in cube.runs:  # the uprights of the corner pieces carry the stalks to floor and roof
        size = np.ptp(xyz[part], axis=0)
        if cube.corners[part.start] and size[1] > 0.12 and size[1] > 5 * max(size[0], size[2]):
            upright[part] = True
    cane = np.flatnonzero(upright)
    spot = np.round(xyz[cane][:, [0, 2]] / 0.07).astype(int)
    _, which = np.unique(spot, axis=0, return_inverse=True)
    which = np.ravel(which)
    k = which.max() + 1
    joint = (y[cane] / 0.46 + rng.random(k)[which]) % 1.0
    skin = np.where(joint < 0.13, 0.0, 0.62 + 0.38 * joint)
    tall = 0.35 + 1.0 * rng.random(k)[which]  # where the tip is, in metres above the middle
    gentle = []
    for normal, axis, way in GENTLE:
        n = np.array(normal) / np.linalg.norm(normal)
        slide = way * xyz[:, axis] / 1.3
        roof = np.flatnonzero((y > 0.96) & (np.abs(xyz[:, 2 - axis]) > 0.96))  # the two top rails it slides along
        gentle.append({"d": (xyz @ n).astype(np.float32), "w": ((slide + 1.05) / 2.1).astype(np.float32),
                       "roof": roof, "slide": slide[roof].astype(np.float32)})
    steep = []
    for normal in STEEP:
        n = np.array(normal) / np.linalg.norm(normal)
        steep.append({"d": (xyz @ n).astype(np.float32), "w": ((xyz @ np.array([n[2], 0.5, -n[0]]) + 1.7) / 3.4).astype(np.float32)})
    return {"hero": Hero("bass", 45, 260), "score": Score(), "cane": cane, "skin": skin.astype(np.float32),
            "tall": tall.astype(np.float32), "rank": rng.random(k)[which].astype(np.float32), "y": y[cane].astype(np.float32),
            "wind": (0.6 * x + 0.5 * z + 0.25 * y)[cane].astype(np.float32), "gentle": gentle, "steep": steep,
            "cut": None, "cuts": [], "n": 0, "last": 99.0, "sap": 0.0, "blow": 0.0, "hard": 0.0, "kick": 0.0, "red": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, ear = f.dt / s.span, s.ear
    if f.discontinuity:
        st["cuts"].clear()
        st.update(cut=None, last=99.0, hard=0.0)
    alive = 0.10 + 0.90 * min(1.0, 3 * f.energy)
    big = float(np.clip((s.storm - 0.62) * 5, 0, 1))
    goal = max(big, 0.55 * s.drive * (s.drops > 0))  # after the first drop the cutting never quite stops
    st["hard"] += (goal - st["hard"]) * (1 - np.exp(-f.dt / (0.03 if s.since < 1 else 0.4)))
    hard = st["hard"]
    st["last"] += beats
    st["blow"] += beats * 0.13
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.5)
    st["sap"] = max(st["sap"] * np.exp(-beats / 0.9), h.level)

    cane, y, rank = st["cane"], st["y"], st["rank"]
    show = np.clip((y < st["tall"]) + 0.0, 0, 1)
    slash = None

    # --- the slow cutting: one slant, the tops slide off ------------------------------------
    if hard < 0.3:
        wait = 16 if s.opened < 24 or s.drive < 0.5 else 8
        if s.drop is False and s.togo > 3 and st["last"] > wait and (ear.snap or ear.beat and st["last"] > wait + 4) and f.energy > 0.05:
            st["cut"] = {"k": st["n"] % 4, "c": (0.05, 0.40, -0.25)[st["n"] % 3], "age": 0.0}
            st["n"] += 1
            st["last"] = 0.0
        st["cuts"].clear()
    else:
        st["cut"] = None
    one = st["cut"]
    if one:
        one["age"] += beats
        g, age = st["gentle"][one["k"]], one["age"]
        d, w = g["d"] - one["c"], g["w"]
        gone = np.clip(age / 1.0 - w[cane], 0, None)  # beats since the blade went through this stalk
        fall = np.clip((gone - 0.25) / 2.5, 0, 1) ** 1.6
        dc = d[cane]
        grow = np.clip((age - 5) / 5, 0, 1) * 2.8
        top = (dc > 0.03 + 0.05 * np.clip(gone * 3, 0, 1)) * (y < 1.4 - 2.6 * fall)
        cutoff = gone > 0
        show = show * np.where(cutoff, (dc < 0) | top | (dc < grow), True)
        wound = np.clip(1 - np.abs(dc + 0.05) / 0.06, 0, 1) * cutoff * np.exp(-gone / 1.6) * (st["skin"] >= 0)
        front = age / 1.0
        blade = np.clip(1.6 - np.abs(d) / 0.075, 0, 1) * np.clip(1 - (front - w) / 0.45, 0, 1) * (w < front)
        slash = blade * (age < 1.6), wound
        if 0.4 < age < 5:  # the tops, going downhill along the roof
            p = -1.0 + 2.6 * np.clip((age - 0.4) / 3.2, 0, 1) ** 1.6
            block = np.abs(g["slide"] - p) < 0.24
            rgb[g["roof"]] += c["sap"] * (block * 0.55 * alive * np.clip(5 - age, 0, 1))[:, None]
        if age > 11:
            st["cut"] = None

    # --- crosswise ---------------------------------------------------------------------------
    dice = s.drops >= 2 and s.drops % 2 == 0
    if s.scene % 2 and big > 0.5:
        dice = not dice
    every = 1.9 if big > 0.5 else 3.8
    if hard >= 0.3 and (s.drop or st["last"] > every and (h.note or ear.snap or ear.beat)):
        k, n = st["n"], st["n"] % 4
        for i in range(2 if s.drop and not dice else 1):  # the drop itself is both ways at once
            st["cuts"] = st["cuts"][-2:] + [{"k": (n + i) % 4, "c": 0.0 if s.drop else (0.35, -0.3, 0.0, -0.55, 0.6)[k % 5],
                                             "age": 0.0, "dice": dice}]
        st["n"] += 1
        st["last"] = 0.0
    day = np.zeros(f.cube.n, np.float32)
    steel = np.zeros(f.cube.n, np.float32)
    for one in st["cuts"]:
        one["age"] += beats
        g, age = st["steep"][one["k"]], one["age"]
        d = g["d"] - one["c"]
        if one["dice"]:
            d = (d + 0.45) % 0.9 - 0.45
        d = np.abs(d)
        front = age / 0.55 + 0.25
        through = g["w"] < front
        wide = (0.13 if one["dice"] else 0.21) * np.clip(age / 0.8, 0.25, 1) * np.clip((4.2 - age) / 1.2, 0, 1)
        slot = (d < wide) * through
        np.maximum(day, slot * (0.30 + 0.70 * np.exp(-age / 1.4)), out=day)
        if age < 1:
            np.maximum(steel, (d < 0.07) * through * np.clip(1 - (front - g["w"]) / 0.5, 0, 1), out=steel)
        show = show * ~((d[cane] < wide + 0.09) & through[cane])  # a hard dark lip on either side
    st["cuts"] = [one for one in st["cuts"] if one["age"] < 4.2]

    # --- the cane, and the bass in it ----------------------------------------------------------
    breath = np.clip(1 - np.abs((st["wind"] - 2.6 * st["blow"]) % 2.6 - 1.3) / 0.45, 0, 1)
    rest = 1 - s.drive
    few = rank < 0.45 + 0.30 * hard + 0.35 * h.shine * s.drive
    dim = (0.13 + 0.10 * s.drive + 0.12 * hard) * few
    rgb[cane] += c["leaf"] * (show * st["skin"] * dim * 1.6 * alive)[:, None]
    rgb[cane] += c["moon"] * (show * st["skin"] * breath * rest * 0.85 * alive * (1 - hard))[:, None]
    root = np.clip((0.12 - (y + 1.32) / 2.6) * 30, 0, 1)
    rgb[cane] += c["sap"] * (root * st["kick"] * s.drive * 0.45 * alive)[:, None]
    st["red"] += (bool(st["cuts"] and st["cuts"][-1]["dice"]) - st["red"]) * (1 - np.exp(-beats / 0.3))
    if day.any():
        tone = c["day"] + (c["sun"] - c["day"]) * (0.85 * st["red"])
        rails = np.where(f.cube.posts, 1.0, 0.25 + 0.75 * big)
        rgb += tone * (day * rails * (0.45 + 0.45 * hard))[:, None]
    rgb *= s.light

    reach = 0.30 + 0.85 * h.pitch + 0.45 * hard  # how far up the sap goes
    fill = np.clip((reach - (y + 1.32) / 2.65) * 14, 0, 1)
    rgb[cane] += c["sap"] * (show * st["skin"] * few * fill * st["sap"] * (0.50 + 0.45 * hard) * alive * s.hero_light
                             * (0.35 + 0.65 * s.drive))[:, None]
    if slash:
        rgb += c["steel"] * (slash[0] * 1.2 * alive * s.hero_light)[:, None]
        rgb[cane] += c["steel"] * (slash[1] * 0.9 * alive * s.hero_light)[:, None]
    if steel.any():
        rgb += c["steel"] * (steel * hard)[:, None]
