"""A favela street party by night, and the cube is the block it happens on.

Strings: the top and floor edges carry strings of round party bulbs with dark gaps between. Every
sung or stabbed note throws the next string on in its own colour, hopping from roof to roof.
Windows: in the intro a few amber windows come on up the posts, one house at a time.
Paredao: one face becomes a wall of speakers. Cabinets stack up its two posts with each kick and a
woofer's ring is punched from the middle of its edges out to the corners.
Rooftop: a rocket climbs a post and bursts at its roof corner. The shell is a real sphere, so it
runs off down three edges at once and closes on the far corner, then gold drips down the posts.
Breakdown: the power goes out. One bare bulb swings, a neighbour's torch swings against it, and the
street only lights pink where the two beams cross.
Drops: the first is one solid pink ball of light sitting on a single roof. At the second the next
roof answers in sea green and the two go white where they cut each other. From the third every
speaker cabinet on the block is stacked to the top and a lime ball bursts up out of the street.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "Fm Bailalo (Original Mix) A-Cray NF/JNGL", "artist": "A-Cray & Zigi SC", "bpm": 175, "seconds": 160}
SWATCHES = {"bulb": "#ff9a2e", "pink": "#ff1470", "sea": "#00d8c0", "lime": "#9dff10", "blue": "#2438ff",
            "gold": "#ffb030", "hot": "#fff0d8"}
KNOBS = {"strings": Knob(1.0, 0, 1.5), "fireworks": Knob(1.0, 0, 1.4), "speakers": Knob(1.0, 0, 1.4)}
PADS = {"rocket": Pad("fire", "pink"), "power cut": Pad("hold", "blue")}
PARTY = ("pink", "sea", "lime", "bulb")
ROOFS = (2, 0, 3, 1)  # each rocket goes up across the street from the last
STEPS = (0, 3, 6, 10, 12)  # the clave of the baile, in sixteenths


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis]
    beam = ~at.corner
    roofs = [c for c in cube.corner_xyz if c[1] > 0]
    roofs.sort(key=lambda c: np.arctan2(c[2], c[0]))
    foot = [np.hypot(cube.xyz[:, 0] - c[0], cube.xyz[:, 2] - c[2]) < 0.3 for c in roofs]
    walls = []
    for across, depth in ((at.x, at.z), (at.z, at.x), (at.x, -at.z), (at.z, -at.x)):
        walls.append((depth > 0.7, np.hypot(across, at.y), (np.abs(across) > 0.7) & (depth > 0.7) & at.post))
    cabinet = (at.up * 5) % 1.0
    # The strings in walking order: round the roofs, dropping to the street between
    level = [i for i in range(12) if np.median(axis[(at.edge == i) & beam]) != 1]
    high = [i for i in level if at.y[(at.edge == i) & beam].mean() > 0]
    low = [i for i in level if i not in high]
    return {"hero": Hero("stab", 330, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "along": along, "beam": beam, "high": high, "low": low, "foot": foot,
            "far": [np.linalg.norm(cube.xyz - c, axis=1) for c in roofs],
            "street": [np.linalg.norm(cube.xyz - c * np.array([1, -1, 1]), axis=1) for c in roofs],
            "walls": walls, "box": np.floor(at.up * 5), "gap": (cabinet > 0.14) & (cabinet < 0.86),
            "pane": np.where(at.post, np.floor(at.up * 6) + 6 * at.quarter, -1).astype(int),
            "frame": (at.up * 6 % 1 > 0.2) & (at.up * 6 % 1 < 0.8), "order": cube.rng.permutation(24),
            "lit": np.zeros(12), "tint": np.zeros(12, int), "step": 0, "sway": 0.0, "shells": [], "rockets": [],
            "shot": 0, "rings": [], "stack": 0.0, "power": 1.0, "houses": 0.0, "last": -1, "feet": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        for name in ("shells", "rockets", "rings"):
            st[name] = []
        st["lit"][:] = 0
        st["houses"], st["power"] = 0.0, 1.0
    alive = min(1.0, 3 * f.energy)
    st["sway"] += beats
    out = (s.calm > 3 and s.opened > 8 and s.since > 24) or f.pad["power cut"].held
    st["power"] += ((0.0 if out else 1.0) - st["power"]) * (1 - np.exp(-beats / 0.5))
    if s.drop:
        st["power"] = 1.0  # somebody finds the breaker
    power = st["power"]
    duel = s.drops >= 2
    show = s.scene % 3 if s.drops else -1  # 0 rooftop, 1 paredao, 2 the dance
    if not s.drops and s.opened > 72:
        show = 1 + s.opened // 32 % 2  # mixed in halfway: the party's already going
    if s.drops and s.since < 32:
        show = 0

    def paint(mask, name, amount=1.0):
        where = np.flatnonzero(mask)
        if len(where):
            rgb[where] += (np.asarray(mask, np.float32) * amount)[where, None] * c[name]

    # --- windows: one more house awake every two beats, until the party starts -------------
    if ear.beat:
        st["houses"] += 0.5
    if show in (-1, 2):
        many = min(7, 1 + int(st["houses"]) % 8)
        first = int(st["houses"]) // 8 * 5
        awake = np.isin(st["pane"], st["order"][(np.arange(many) + first) % 24]) & st["frame"]
        paint(awake, "bulb", (0.55 + 0.4 * ear.thump) * alive * power)

    # --- paredao: cabinets stack with the kick, a cone punches out from the middle -----------
    if ear.beat and s.drive > 0.4:
        st["rings"] = st["rings"][-2:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r < 1.6]
    st["stack"] = max(st["stack"] - 2.6 * beats, 5.0 * max(ear.thump, 0.7 * ear.crack))
    loud = k["speakers"] * alive * power * (1.0 if show == 1 else 0.0 if show == 0 and s.since < 32 else 0.35 if show >= 0 else 0.0)
    if loud > 0.02:
        face = (ear.beats // 8) % 4
        for n in ((face, (face + 2) % 4) if duel and show == 1 else (face,)):
            plane, radius, posts = st["walls"][n]
            boxes = posts & st["gap"] & (st["box"] < np.ceil(st["stack"]))
            paint(boxes & (st["box"] < 3), "blue", 0.9 * loud)
            paint(boxes & (st["box"] >= 3), "pink", 0.9 * loud)
            for age in st["rings"]:
                reach = 0.92 + 0.55 * min(1.0, age / 0.9) ** 0.6
                paint(plane * inside(np.abs(radius - reach) - 0.05), "sea", loud * np.clip(1.4 - age, 0, 1))

    # --- the dance: couples who step on the clave, meeting and parting along the street -------
    if show == 2 and power > 0.1:
        now = (s.ear.beats % 4 + f.audio.beat) * 4
        goal = sum(now >= q for q in STEPS) + 5 * (ear.beats // 4)
        st["feet"] += (goal - st["feet"]) * (1 - np.exp(-beats / 0.12)) if abs(goal - st["feet"]) < 3 else goal - st["feet"]
        reach = 0.62 * np.cos(st["feet"] * np.pi / 5)
        for j, edge in enumerate(st["low"]):
            on = (g.edge == edge) & st["beam"]
            paint(on & (np.abs(st["along"] - reach) < 0.10), PARTY[j % 2], 0.95 * alive * power)
            paint(on & (np.abs(st["along"] + reach) < 0.10), PARTY[2 + j % 2], 0.95 * alive * power)

    # --- rockets ------------------------------------------------------------------------------
    every = 16 if show else 8 if s.drops == 2 else 4
    beat_now = ear.beats
    fresh = ear.beat and beat_now != st["last"]
    st["last"] = beat_now

    def burst(roof, big=1.0):
        st["shells"] = st["shells"][-3:] + [[0.0, roof, st["shot"] % 3, big]]
        st["shot"] += 1

    if s.drop:
        st["rockets"], st["shells"] = [], []
        burst(ROOFS[0], 1.5)
        if duel:
            burst((ROOFS[0] + 2) % 4, 1.5)
    bar = round(s.since)  # the first rocket leaves two beats after the drop and bursts on the next bar
    due = bar == 2 or bar % every == every - 2 if s.since < 32 else beat_now % every == every - 2
    if s.drop:
        pass
    elif f.pad["rocket"].pressed or fresh and s.drops and (s.storm > 0.3 or s.since < 32) and s.since > 1 and due:
        roof = ROOFS[st["shot"] % 4]
        st["rockets"].append([0.0, roof])
        if duel and show == 0:
            st["rockets"].append([0.0, (roof + 2) % 4])
    flying = []
    for r in st["rockets"]:
        r[0] += beats / 2
        if r[0] >= 1:
            burst(r[1])
        else:
            flying.append(r)
            tail = r[0] ** 1.4 - g.up
            paint(st["foot"][r[1]] * (tail > 0) * np.exp(-np.maximum(tail, 0) / 0.12), "hot", 0.9 * k["fireworks"])
    st["rockets"] = flying
    meet = []
    for shell in st["shells"]:
        shell[0] += beats
        age, roof, tint, big = shell
        far = st["far"][roof]
        reach = 0.45 + 4.3 * (1 - np.exp(-age / 1.7))
        fade = np.clip((5 - age) / 2.5, 0, 1) * k["fireworks"] * min(1.0, 0.75 * big)
        head = inside(np.abs(far - reach) - (0.17 if duel else 0.22) * big, 0.05)
        inner = inside(np.abs(far - 0.62 * reach) - 0.12 * big, 0.05)
        paint(head, PARTY[tint], 1.1 * fade)
        paint(inner, PARTY[(tint + 1) % 3], 0.8 * fade)
        paint(far < 0.5, "hot", np.exp(-age / 0.5) * k["fireworks"])
        # Willow: gold embers slide down the posts and wink out
        if age > 1.2 and shell is st["shells"][-1]:
            fall = 1.05 - 0.17 * (age - 1.2) - 0.35 * g.grain
            paint(g.post & (np.abs(g.up - fall) < 0.03) & (far < reach), "gold", 0.9 * fade)
        meet.append(head)
    if duel and len(meet) >= 2:
        paint(np.minimum(meet[-1], meet[-2]), "hot", 1.0)
    st["shells"] = [x for x in st["shells"] if x[0] < 5]

    # --- the drop itself: solid balls of light with a hard skin, bigger on each of three beats ----
    if s.since < 4:
        size = 1.35 + 0.22 * min(2, int(s.since))
        glow = k["fireworks"] * (1.0 if s.since < 3 else 4 - s.since)
        one = inside(st["far"][ROOFS[0]] - size)
        if s.drops >= 3:
            other, tint = inside(st["street"][(ROOFS[0] + 2) % 4] - size), "lime"
            boxes = g.post & st["gap"]
            paint(boxes & (st["box"] < 3), "blue", glow)
            paint(boxes & (st["box"] >= 3), "bulb", glow)
        else:
            other, tint = inside(st["far"][(ROOFS[0] + 1) % 4] - size) * (s.drops == 2), "sea"
        paint(one, "pink", 1.2 * glow)
        paint(other, tint, 1.2 * glow)
        paint(np.minimum(one, other), "hot", glow)

    # --- the power cut: one bare bulb on a wire, its light sliding over the street -------------
    if power < 0.95:
        swing = 0.62 * np.sin(st["sway"] * np.pi / 8)
        turn = st["sway"] * np.pi / 64
        lamp = turned(st["xyz"], turn, swing + np.pi, 0.0, at=(0, 1.35, 0))
        beam = cone(lamp, 0.62)
        dim = (1 - power) * alive
        paint(skin(beam, 0.09) * (g.y < 0.8), "bulb", 1.0 * dim)
        # The neighbour's torch swings the other way; the street lights only where the beams cross
        torch = cone(turned(st["xyz"], turn + 0.9, np.pi - 0.8 * swing, 0.0, at=(0, 1.35, 0)), 0.5)
        paint(skin(torch, 0.07) * (g.y < 0.8), "sea", 0.7 * dim)
        paint(inside(np.maximum(beam, torch)) * (g.y < -0.7), "pink", 0.8 * dim)
        wire = st["high"][int(st["sway"] / 16) % 4]
        paint((g.edge == wire) & st["beam"] & (np.abs(st["along"] - 1.2 * np.sin(swing)) < 0.09), "hot", dim)
        # The fuse: a spark runs along the street to the post the rocket leaves from
        if s.togo < 12:
            gone = 1 - np.clip(s.togo / 12, 0, 1)
            spot = np.abs(st["far"][ROOFS[0]] - (4.5 - 4.5 * gone))
            paint(spot < 0.10, "pink", 1.0)

    rgb *= s.light

    # --- the strings: each note throws the next one on ------------------------------------------
    if h.note and alive > 0.2:
        st["step"] += 1
        n = st["step"]
        edge = st["high"][n * 3 % 4] if n % 3 else st["low"][n // 3 * 3 % 4]
        st["lit"] *= 0.62
        st["lit"][edge], st["tint"][edge] = 1.0, int(h.pitch * 2.99 + n) % 4
    if s.drop:  # the power is back: the rooftop strings, then the street's too, then the street's alone under the stacks
        for j, edge in enumerate(st["low"] if s.drops >= 3 else st["high"] + (st["low"] if duel else [])):
            st["lit"][edge], st["tint"][edge] = 1.0, (j + j // 4) % 4
    st["lit"] *= np.exp(-beats / (1.6 + 2.0 * h.level))
    drift = 0.05 * np.sin(st["sway"] * np.pi / 4 + g.edge * 1.7)
    bead = np.abs((st["along"] + drift) * 4.5 % 1.0 - 0.5)
    bulbs = st["beam"] & (bead < 0.33)
    level = np.where(st["lit"] > 0.04, st["lit"], 0)[g.edge]
    tints = np.array([c[n] for n in PARTY])[st["tint"]]
    tints = (tints * 0.85 + 0.15 * c["hot"])[g.edge]
    where = np.flatnonzero(bulbs & (level > 0))
    rgb[where] += (level[where] * 1.2 * k["strings"] * s.hero_light)[:, None] * tints[where]
    np.clip(rgb, 0, 1, out=rgb)
