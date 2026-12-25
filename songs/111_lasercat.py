"""A blueprint of a laser cat that draws itself, gets built in amber, then opens its eyes.

DRAW: a white pen rules one thin construction line at a time, a quarter edge a beat, leaving dimension
ticks; snares throw a pair of measuring marks apart. In breakdowns the finished model turns on the sheet
as pale blue points where a tilted box cuts the frame.
BUILD (first drop, and whenever the bass comes back): six amber girders shoot out of two opposite corners, then a girder slides home every beat along
the pen's own route and is welded white. They're drawn as section hatching, and the growl fills them solid.
Every other scene a white laser sheet slices the cube and only one side of it is built.
WAKE (second drop): two top corners are the cat's slit eyes. Red beams from both burn the far frame where
they land, pouncing to a new spot on each beat, while the growl
runs down its cheeks. The head turns every eight beats. After the next breakdown the eyes
melt the girders as they're built. Everything else stays black paper.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, skin, turned

API = 1
SONG = {"title": "Original Mix", "artist": "Posij", "bpm": 172, "seconds": 226}
SWATCHES = {"chalk": "#eaf4ff", "plan": "#2f7dff", "amber": "#ff8a00", "laser": "#ff1c08"}
KNOBS = {"lines": Knob(1.0, 0, 1.5), "amber": Knob(1.0, 0.2, 1.4)}
PADS = {"eyes": Pad("hold", "laser"), "girders": Pad("fire", "amber")}

# One pen route over all twelve edges, lifted only three times. Bits of a corner: 4 is x, 2 is y, 1 is z.
TOUR = [(0, 4), (4, 6), (6, 2), (2, 0), (0, 1), (1, 5), (5, 7), (7, 3), (3, 1), (4, 5), (7, 6), (2, 3)]
RING = (2, 3, 7, 6)  # the top corners in order, where the eyes can be


def setup(cube):
    edge, along, thin = np.full(cube.n, 12), np.zeros(cube.n, np.float32), np.zeros(cube.n, bool)
    mine = np.zeros(cube.n, bool)
    mine[np.flatnonzero(cube.edges)] = True
    at = Place(cube)
    for k, (a, b) in enumerate(TOUR):
        idx, p = cube.route(a, b)
        keep = mine[idx]
        edge[idx[keep]], along[idx[keep]] = k, p[keep]
        runs = np.unique(at.run[idx[keep]])
        far = [np.square(cube.xyz[cube.runs[r]]).sum(axis=1).min() for r in runs]
        thin[cube.runs[runs[int(np.argmax(far))]]] = True
    thin &= edge < 12
    s = {"hero": Hero("bass"), "score": Score(), "at": at, "edge": edge, "along": along, "thin": thin,
         "tick": np.abs((along * 8 + 0.5) % 1 - 0.5) / 8, "xyz": cube.xyz.astype(np.float32),
         "corner": np.asarray(cube.corner_xyz, np.float32)}
    clear(s)
    return s


def clear(s):
    s.update(pen=0.0, goal=0.6, built=np.full(13, 99.0), slot=0, measure=9.0, gauge=0, turn=0.0, sheet=0.0,
             beat=0, solid=0.0, blink=0.0, aim=np.array([[0.0, -1.3, 0.0]] * 2, np.float32), spot=0, fresh=99.0,
             wake=0.0, act=0, rest=99.0, clock=0.0, joint=np.full(8, 9.0))


def paint(rgb, amount, colour):
    rgb += amount.astype(np.float32)[:, None] * colour


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    if f.discontinuity:
        clear(st)
    h = st["hero"]
    s = st["score"].follow(f, h)
    d, ear = f.dt / s.span, s.ear
    edge, along, xyz = st["edge"], st["along"], st["xyz"]
    alive = min(1.0, 4 * f.energy)
    storm = s.storm
    # A bar of missing bass isn't a breakdown: only a real one turns the page to the next act
    chorus = f.track.phrase.kind == "chorus" if f.track and f.track.phrase else s.calm == 0
    st["rest"] += 0 if chorus else d
    st["clock"] += d
    if s.drop and st["rest"] > 24:
        st["act"], st["rest"], st["clock"] = st["act"] + 1, 0.0, 0.0
    act = st["act"]
    eyes_up = act >= 2 and s.storm > 0.3 or f.pad["eyes"].held
    st["wake"] += (eyes_up - st["wake"]) * (1 - np.exp(-d / 0.3))
    girders = act != 2

    # --- the pen ------------------------------------------------------------
    if ear.beat and alive > 0.3:
        st["goal"] += 0.25
        st["beat"] += 1
    elif s.drive < 0.4:
        st["goal"] += 0.12 * d * alive
    st["pen"] += (st["goal"] - st["pen"]) * (1 - np.exp(-d / 0.18))
    pen = st["pen"]
    age = (int(pen) - np.arange(13)) % 12  # 0 is the edge being drawn
    age[12] = 99
    reach = np.where(age == 0, pen % 1, 1.0)
    ink = np.where(age < 5, 1 - age / 5.5, 0.0) * (pen + 1 > np.arange(13))
    if storm < 0.95:
        drawn = (along <= reach[edge]) * ink[edge]
        line = drawn * (0.5 * st["thin"] + 0.9 * (st["tick"] < 0.008))
        nib = (edge == int(pen) % 12) * np.clip(1.6 - np.abs(along - pen % 1) / 0.03, 0, 1)
        paint(rgb, (line + 1.3 * nib) * (1 - storm) * alive * f.knob["lines"], c["chalk"])

    # A pair of measuring marks runs out from the middle of an edge on each snare
    st["measure"] += d
    if ear.snap and st["measure"] > 0.9:
        st["measure"], st["gauge"] = 0.0, (int(pen) + 6 + st["gauge"] % 3) % 12
    if st["measure"] < 2:
        out = 0.46 * (1 - np.exp(-4 * st["measure"]))
        off = np.abs(along - 0.5)
        mark = (np.abs(off - out) < 0.022) + 0.35 * st["thin"] * (off < out)
        paint(rgb, (edge == st["gauge"]) * mark * (1 - st["measure"] / 2) * (1 - 0.6 * storm) * alive, c["chalk"])

    # --- the model turning on the sheet, when the beat is away ----------------
    float_ = np.clip(s.calm / 6, 0, 1) * (1 - storm) * alive
    st["turn"] += 0.09 * d
    if float_ > 0.01:
        p = turned(xyz, st["turn"], 0.6 * np.sin(st["turn"] * 0.7), 0.5)
        paint(rgb, skin(box(p, 1.3, 0.75, 1.3), 0.10) * float_ * 0.9, c["plan"])

    # --- girders --------------------------------------------------------------
    st["built"] += d
    st["joint"] += d
    st["fresh"] += d
    st["solid"] += (h.level - st["solid"]) * (1 - np.exp(-d / 0.12))
    if s.drop and girders or f.pad["girders"].pressed:
        st["built"][:12] = 99
        st["built"][[0, 3, 4, 6, 7, 10]] = 0.0  # all that meets in corners 0 and 7
        st["joint"][[0, 7]], st["slot"], st["fresh"] = 0.0, 7, 0.0
    elif ear.beat and girders and storm > 0.4 and s.since > 1.5:
        st["slot"] = (st["slot"] + 1) % 12
        st["built"][st["slot"]] = 0.0
        st["joint"][TOUR[st["slot"]][1]] = -0.35
    amount = max(storm if girders else 0.0, 1.0 if st["built"].min() < 4 and act in (0, 2) else 0.0)
    if amount > 0.02:
        old = st["built"]
        way = np.isin(np.arange(13), (3, 6, 10))  # ruled towards those corners, so turn them round
        head = 1 - np.exp(-np.maximum(old, 0) * 5)
        place = np.where(way[edge] & (old[edge] == st["fresh"]), 1 - along, along)
        here = (place < head[edge] * 1.03) * np.clip((4.6 - old) / 0.6, 0, 1)[edge]
        hatch = ((along * 9 + g.lane * 0.5 - 0.25 * s.since) % 1) < 0.3 + 0.75 * st["solid"]
        body = here * hatch * (0.35 + 0.65 * st["solid"])
        weld = here * np.clip(1.5 - np.abs(place - head[edge]) / 0.03, 0, 1) * np.clip(1.4 - old, 0, 1)[edge]
        if st["clock"] // 32 % 2 and act < 3:  # the laser cutter
            yaw = (st["clock"] // 64) * np.pi / 2
            sweep = 1.25 * np.sin(s.since * np.pi / 8)
            cut = xyz[:, 0] * np.cos(yaw) + xyz[:, 2] * np.sin(yaw) + 0.35 * xyz[:, 1] - sweep
            body = body * (cut < 0)
            paint(rgb, np.clip(1.5 - np.abs(cut) / 0.03, 0, 1) * amount * alive, c["chalk"])
        paint(rgb, body * amount * alive * f.knob["amber"], c["amber"])
        paint(rgb, weld * amount * alive, c["chalk"])
        j = st["joint"]
        glow = np.where(j >= 0, np.exp(-np.maximum(j, 0) / 0.5), 0)
        paint(rgb, g.corner * glow[g.near] * amount * alive, c["amber"])
    rgb *= s.light

    # --- the cat --------------------------------------------------------------
    wake = st["wake"] * alive
    if wake > 0.02:
        face = st["beat"] // 8 % 4
        if ear.beat:
            st["spot"] += 1
        st["blink"] = 1.0 if h.note else st["blink"] * np.exp(-d / 0.35)
        pair = RING[face], RING[(face + 1) % 4]
        mid = (st["corner"][pair[0]] + st["corner"][pair[1]]) / 2
        side = st["corner"][pair[1]] - st["corner"][pair[0]]
        low = (-1.3, 0.1, -1.3, 0.9)[st["spot"] % 4]
        slide = (0.0, 0.42, -0.3, 0.2, -0.45)[st["spot"] % 5]
        # Its brow and cheeks: the edges round the eyes, a hatched drawing the growl makes solid
        skull = np.array([set(e) == set(pair) or (e[0] ^ e[1]) == 2 and bool(set(e) & set(pair)) for e in TOUR] + [False])
        depth = np.minimum(np.abs(xyz[:, 1] - 1.3) / 2.6, 1)  # down the cheeks as far as the growl is loud
        fur = skull[edge] * ((along * 9 + 0.5 * g.lane) % 1 < 0.3 + 0.75 * st["solid"]) * (depth < 0.12 + 0.75 * st["solid"])
        paint(rgb, fur * wake * s.hero_light * 0.7 * (0.4 + 0.6 * st["solid"]) * (not girders), c["amber"])
        for k, eye in enumerate(pair):
            spread = (-1 if k == 0 else 1) * (0.5 if st["spot"] % 2 else 0.18)
            goal = -mid * (1, 0, 1) + side * (slide * 0.4 + spread) + np.array([0, low, 0])
            st["aim"][k] += (goal - st["aim"][k]) * (1 - np.exp(-d / 0.10))
            ray = st["aim"][k] - st["corner"][eye]
            ray = (ray / (np.linalg.norm(ray) + 1e-6)).astype(np.float32)
            q = xyz - st["corner"][eye]
            t = q @ ray
            gap = np.sqrt(np.maximum(np.square(q).sum(axis=1) - t * t, 0))
            wide = 0.30 + 0.25 * h.level + 0.5 * np.exp(-st["clock"] / 2)
            burn = np.clip(1.6 - 1.6 * gap / wide, 0, 1) * (t > 0.7)
            core = np.clip(1.4 - 2.5 * gap / wide, 0, 1) * (t > 0.7)
            hot = wake * (0.55 + 0.45 * h.level) * s.hero_light
            rgb *= (1 - burn * wake)[:, None]
            paint(rgb, burn * hot, c["laser"])
            paint(rgb, core * hot * 0.8, c["amber"])
            # The eye: amber iris with a black slit that opens on each growl
            mine = g.corner & (g.near == eye)
            slit = np.abs((q[:, 0] * side[0] + q[:, 2] * side[2]) / 2.6 * (1 if k == 0 else -1) - 0.16)
            iris = mine * (slit > 0.02 + 0.07 * st["blink"])
            rgb *= (1 - mine * wake)[:, None]
            paint(rgb, iris * wake * s.hero_light * (0.6 + 0.4 * h.level), c["amber"])
    np.clip(rgb, 0, 1, out=rgb)
