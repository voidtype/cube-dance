"""Two raindrops on a ridge. The front rail of the roof is one sharp crest, with a folded moss-green paper
mountain falling away from it down the front and down the back. Each plink lands a clear aqua drop right on
the crest; it wobbles, chooses left or right, front or back, and runs down to its ocean, cutting a thin blue groove
that the next drop finds. At the drop one fat drop breaks the crest in the middle and two violet rivers pour
off both ends, down the posts and back together along the floor, dragging the mountain under. The second drop
is the flood: one tilted sheet of water sloshes up and down the whole cube with the river underneath.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Raindrops (feat. Of the Trees & Perkulat0r)", "artist": "Stylust", "bpm": 160, "seconds": 203}
SWATCHES = {"moss": "#3f8a1c", "crest": "#c8f090", "aqua": "#50fff0", "groove": "#0068ff", "violet": "#6410ff", "foam": "#e6ffff"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    flat = np.abs(np.stack((x, y, z))).argmin(axis=0)  # the way each edge runs
    rail, post, side = flat == 0, flat == 1, flat == 2
    thin = np.delete(np.sort(np.abs(cube.xyz), axis=1), 0, axis=1).sum(axis=1) > 2.5
    crest = rail & (y > 0) & (z > 0)
    # How far water has run from the middle of the crest, in edges: down the front, and down the back
    far = np.full((2, cube.n), 99.0, np.float32)
    far[:, crest] = 0.5 * np.abs(x[crest])
    a = post & (z > 0)
    far[0, a] = 0.5 + (1 - y[a]) / 2
    a = rail & (y < 0) & (z > 0)
    far[0, a] = 1.5 + 0.5 * (1 - np.abs(x[a]))
    a = side & (y > 0)
    far[1, a] = 0.5 + (1 - z[a]) / 2
    a = post & (z < 0)
    far[1, a] = 1.5 + (1 - y[a]) / 2
    a = rail & (y < 0) & (z < 0)
    far[1, a] = 2.5 + 0.5 * (1 - np.abs(x[a]))
    ways = []  # the four ways down: (lights, distance, outer strips only)
    for sign in (-1, 1):
        for face in (0, 1):
            q = np.where(crest, 0.5 * sign * x, np.where(sign * x > 0, far[face], 99))
            i = np.flatnonzero(q < 50)
            ways.append((i, q[i], thin[i]))
    rivers = [(np.flatnonzero(d < 50), d[d < 50]) for d in far]
    fold = 1.9 * y + 1.1 * np.abs(x) - 0.8 * z
    hill = np.flatnonzero(~crest & (far.min(axis=0) < 50))
    down = far.min(axis=0)[hill]
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "xyz": np.stack((x, y, z), 1), "ways": ways, "rivers": rivers,
            "crest": np.flatnonzero(crest & thin), "crest_x": x[crest & thin], "rng": cube.rng, "hill": hill, "down": down,
            "fold": fold[hill], "bottom": (y * 0.5 + 0.5)[hill], "thin": thin,
            "drops": [], "reach": np.zeros(4), "wear": np.zeros(4), "pours": [], "grown": 0.0, "gone": 0.0,
            "wait": 9.0, "last": 9.0, "clock": 0.0, "slosh": 0.0, "level": -1.2, "tilt": 0.0, "shake": 9.0, "n": 0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, beats, rng = o.ear, f.dt / o.span, s["rng"]
    if f.discontinuity:
        s["drops"].clear(), s["pours"].clear()
        s["reach"][:] = s["wear"][:] = 0
        s.update(grown=0.0, gone=0.0, level=-1.2)
    alive = min(1.0, 4 * f.energy)
    wild = o.storm > 0.5
    s["clock"] += beats
    s["wait"] += beats
    s["last"] += beats
    s["shake"] = 0.0 if ear.kick else s["shake"] + beats
    flood = wild and (o.drops >= 2 or o.scene % 2 == 1)

    # --- the mountain: paper facets, unfolded from the crest down, dragged off by the drop
    if wild:
        s["gone"] = min(1.3, s["gone"] + beats / 5)
        s["reach"] *= np.exp(-beats / 2)
    else:
        s["gone"] = max(0.0, s["gone"] - beats / 8) if s["gone"] < 1.2 else 0.0 if o.drops and o.drive < 0.99 else s["gone"]
        s["grown"] = min(2.6, s["grown"] + beats * alive / 20) if s["gone"] == 0 else 0.0
    if s["gone"] < 1.2:
        crumple = 0.10 * np.sin(s["shake"] * 14) * np.exp(-s["shake"] * 3)
        facet = np.floor(s["fold"] * (1.25 + 0.5 * s["gone"]) + crumple + 1.5 * s["gone"] + 40).astype(int) % 3
        shade = np.array([0.04, 0.6, 0.0], np.float32)[facet]
        shade *= (s["down"] < s["grown"]) & (s["bottom"] < 1.15 - s["gone"])
        rgb[s["hill"]] += c["moss"] * (shade * alive * (0.75 + 0.25 * ear.rumble))[:, None]

    # --- the flood
    if flood:
        s["slosh"] += beats * 0.39
        goal = -0.15 + 0.6 * np.sin(s["slosh"] * 0.5)
        s["level"] += (goal - s["level"]) * (1 - np.exp(-beats / 3))
        s["tilt"] = 0.42 * np.sin(s["slosh"])
        x, y, z = s["xyz"].T
        top = s["level"] + s["tilt"] * x + 0.25 * np.cos(s["slosh"]) * z
        gap = top - y
        rgb[(gap > -0.05) & (gap < 0.16)] = c["violet"]
        rgb[np.abs(gap) < 0.045] = c["aqua"]
        deep = np.flatnonzero((gap > 0.16) & s["thin"])
        glint = (gap[deep] * 2.6 - s["clock"] * 0.25) % 1 < 0.3
        rgb[deep] += c["violet"] * (0.6 * glint * alive * (0.5 + 0.5 * ear.rumble))[:, None]
    elif s["level"] > -1.2:
        s["level"] = -1.2

    # --- the rivers
    if o.drop:
        s["drops"].clear()
        s["reach"][:] = 0
        s["pours"] = [[0.0, 0, 1.7], [0.0, 1, 1.4]]
        s["last"] = 0.0
        s["wear"][:] = 0
    elif wild and s["last"] > 1.9 and (ear.beat or ear.kick):
        s["n"] += 1
        s["pours"].append([-0.05, s["n"] % 2, 1.0])
        s["last"] = 0.0
    for p in s["pours"]:
        p[0] += beats * (0.6 + 0.4 * min(1.5, max(0.0, p[0])))
        i, d = s["rivers"][p[1]]
        body = np.flatnonzero((d < p[0]) & (d > p[0] - p[2]))
        back = (p[0] - d[body]) / p[2]
        ripple = 0.8 + 0.2 * np.sign(np.sin(d[body] * 40 - s["clock"] * 8))
        rgb[i[body]] = np.maximum(rgb[i[body]], c["violet"] * ((1 - 0.5 * back) * ripple * alive)[:, None])
        rgb[i[(d < p[0]) & (d > p[0] - 0.07)]] = c["aqua"] * alive
    s["pours"] = [p for p in s["pours"] if p[0] - p[2] < 2.1 + p[1]][-5:]
    rgb *= o.light

    # --- the crest: one sharp line, broken from the middle by the fat drop
    split = 0.0 if not wild else min(1.1, o.since * 0.7)
    on = np.abs(s["crest_x"]) >= split
    rgb[s["crest"][on]] = c["crest"] * (0.55 * alive * o.hero_light)
    if o.since < 1.5:
        i, d = s["rivers"][0]
        rgb[i[d < 0.30 * np.exp(-o.since * 1.3) * (1 + 0.3 * np.sin(o.since * 25))]] = c["foam"]

    # --- the raindrops, which are the plinks
    heard = f.energy > 0.05
    plink = h.note or ear.snap and s["wait"] > 1.9
    if heard and s["wait"] > (0.9 if wild else 0.45) and len(s["drops"]) < 6 and (plink or s["wait"] > 4 and ear.beat):
        x0 = float(rng.uniform(-0.75, 0.75)) if h.note else float(rng.choice((-0.3, 0.3)))
        side = int(rng.random() < 0.5 + 0.4 * x0)
        a, b = 1 + s["wear"][2 * side], 1 + s["wear"][2 * side + 1]
        way = 2 * side + int(rng.random() > a / (a + b))
        s["drops"].append([way, 0.5 * x0 * (1 if side else -1), 0.0, 0.0])
        s["wait"] = 0.0
    glow = alive * o.hero_light
    s["wear"] *= np.exp(-beats / 60)
    for k, (i, q, thin) in enumerate(s["ways"]):
        if s["reach"][k] > 0.5:
            cut = np.flatnonzero(thin & (q < s["reach"][k]) & (q > 0.42))
            run = 0.75 + 0.25 * np.sin(q[cut] * 25 - s["clock"] * 5)
            rgb[i[cut]] = c["groove"] * (run * min(0.5, 0.17 + 0.07 * s["wear"][k]) * glow)[:, None]
    for d in s["drops"]:
        d[2] += beats
        way, start, age, at = d
        i, q, thin = s["ways"][way]
        if age < 0.8:  # it lands and wobbles, undecided
            size = 0.055 + 0.035 * np.sin(age * 16) * np.exp(-age * 2)
            at = start + 0.03 * np.sin(age * 8)
            if age < 0.3:  # the splash
                rgb[i[np.abs(np.abs(q - start) - 0.05 - age * 0.5) < 0.018]] = c["foam"] * glow
        else:
            at = start + 0.15 * (age - 0.8) + 0.24 * (age - 0.8) ** 2
            size = 0.06
            tail = thin & (q < at) & (q > at - 0.35)
            rgb[i[tail]] = c["groove"] * glow
        d[3] = at
        gap = np.abs(q - at)
        rgb[i[gap < size]] = c["aqua"] * glow
        rgb[i[gap < size * 0.4]] = c["foam"] * glow
        if not wild:
            s["reach"][way] = max(s["reach"][way], at)
    for d in s["drops"]:
        if d[3] > 2 + d[0] % 2:
            s["wear"][d[0]] += 1
    s["drops"] = [d for d in s["drops"] if d[3] <= 2 + d[0] % 2]
