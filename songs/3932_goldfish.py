"""A goldfish that knows your face. A fat orange fish with a trailing veil laps a round bowl of soft blue,
slows at the front to look, and forgets, a shade paler each lap, while a warm white fingertip waits on
the glass. Then it remembers: it flares to full copper and goes wherever the finger taps, up posts and
over corners. Each sung word is a tap that sends a ring through the water. Later the bowl magnifies it
into a huge scaled fish gliding past the frame, it spins on its tail with its veil flung out, and it
forgets you all over again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, turned

API = 1
SONG = {"title": "Remember Me - Sure Is Pure 7 Inch Edit", "artist": "Blue Boy", "bpm": 101.11, "seconds": 229}
SWATCHES = {"copper": "#ff4a00", "gold": "#ffa018", "pale": "#8a6a66", "veil": "#ff1e08", "water": "#0a4cff",
            "glass": "#58c8ff", "finger": "#ffe9c8"}
KNOBS = {"swim": Knob(1.0, 0.3, 1.6), "water": Knob(1.0, 0.0, 1.5)}
PADS = {"tap": Pad("fire", "finger"), "remember": Pad("hold", "copper")}
LAP = {1: 5, 5: 4, 4: 6, 6: 2, 2: 3, 3: 1, 7: 5, 0: 4}  # six edges round the bowl, past the front at 5
SCENES = ("follow", "huge", "forget", "follow", "spin", "huge", "follow", "forget", "spin")
# how far behind the nose, how big, and how much of it is veil
BODY = ((0.00, 0.22, 0.0), (0.18, 0.31, 0.0), (0.42, 0.26, 0.1), (0.68, 0.20, 0.6), (0.94, 0.25, 0.8), (1.24, 0.30, 1.0), (1.56, 0.32, 1.0))


def setup(cube):
    at = Place(cube)
    far = np.linalg.norm(cube.xyz, axis=1)
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "at": at,
            "xyz": cube.xyz.astype(np.float32), "columns": cube.xyz.T.astype(np.float32).copy(), "corner": np.asarray(cube.corner_xyz, np.float32),
            "rim": np.clip(1.6 - np.abs(far - 1.50) / 0.035, 0, 1), "inside": (far < 1.50).astype(np.float32),
            "came": 1, "to": 5, "along": 0.0, "trail": [np.array(cube.corner_xyz[1], float)],
            "memory": 1.0, "finger": 7, "was": 7, "slide": 1.0, "bit": 2, "tapped": 9.0, "rings": [],
            "flare": 0.0, "orbit": 0.125, "spin": 0.0, "slosh": 0.0, "beat": 0.0, "look": 0.0}


def _swim(st, step, chasing):
    """Along the frame, edge by edge. True as it gets to a corner."""
    if st["to"] == st["came"]:  # waiting at the finger
        gone = st["to"] ^ st["finger"]
        if chasing and not gone:
            return False
        st["to"] = st["came"] ^ (gone & -gone) if chasing else LAP[st["came"]]
        st["along"] = 0.0
    st["along"] += step
    if st["along"] < 1:
        return False
    st["came"], st["along"] = st["to"], 0.0
    gone = st["came"] ^ st["finger"]
    st["to"] = (st["came"] ^ (gone & -gone) if gone else st["came"]) if chasing else LAP[st["came"]]
    return True


def _behind(trail, far):
    """Points this many metres back along where it has been."""
    way = np.array(trail[::-1])
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))))
    return np.stack([np.interp(far, gone, way[:, j]) for j in range(3)], 1).astype(np.float32)


def _within(st, low, high):
    """The lights in a box, so that small things cost little."""
    x, y, z = st["columns"]
    return np.flatnonzero((x > low[0]) & (x < high[0]) & (y > low[1]) & (y < high[1]) & (z > low[2]) & (z < high[2]))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at, xyz, corner = st["hero"], st["at"], st["xyz"], st["corner"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    still = 0 if f.freeze else 1
    if f.discontinuity:
        st.update(rings=[], flare=0.0, memory=1.0, trail=st["trail"][-1:])
    alive = min(1.0, 3 * f.energy)
    knows = s.drops and s.storm > 0.3 or f.pad["remember"].held
    scene = SCENES[s.scene % len(SCENES)] if knows else "forget"
    if f.pad["remember"].held:
        scene = "follow"
    chasing = scene == "follow"
    if s.drop:
        st["flare"], st["memory"] = 1.0, 1.0
    st["flare"] *= np.exp(-beats / 5)
    st["beat"] = 1.0 if ear.beat or ear.kick else st["beat"] * np.exp(-beats / 0.35)
    st["slosh"] += still * beats

    # --- the finger: a tap on every word, and it goes somewhere new ---
    st["tapped"] += beats
    st["slide"] = min(1.0, st["slide"] + beats * 3.5)
    if (h.note and st["tapped"] > 0.9) or f.pad["tap"].pressed or s.drop:
        st["tapped"] = 0.0
        if chasing:
            st["was"], st["bit"] = st["finger"], st["bit"] * 2 % 7 if f.cube.rng.random() < 0.7 else st["bit"] * 4 % 7
            st["finger"] ^= st["bit"]
            st["slide"] = 0.0
        st["rings"] = st["rings"][-2:] + [[0.0, st["finger"]]]
    if not chasing and st["finger"] != 7 and st["slide"] >= 1:  # back to rest on the front, an edge at a time
        gone = st["finger"] ^ 7
        st["was"], st["slide"] = st["finger"], 0.0
        st["finger"] ^= gone & -gone
    ease = st["slide"] ** 2 * (3 - 2 * st["slide"])
    finger = corner[st["was"]] + (corner[st["finger"]] - corner[st["was"]]) * ease

    # --- the water: a round bowl, its surface tipping, rings running through it ---
    top = 0.62 + 0.16 * np.sin(TAU * st["slosh"] / 8) * at.x + 0.16 * np.cos(TAU * st["slosh"] / 8) * at.z
    under = at.y < top
    fill = (st["inside"] * (0.09 + 0.12 * ear.rumble) + st["rim"] * (0.40 + 0.30 * st["beat"])) * under
    wet = k["water"] * alive
    on = np.flatnonzero(fill)
    rgb[on] += c["water"] * (fill[on] * wet)[:, None]
    rgb[np.abs(at.y - top) < 0.022] += c["glass"] * (0.45 * wet)
    for ring in st["rings"]:
        ring[0] += beats
        wave = np.abs(at.gaps[:, ring[1]] * 2.6 - 1.7 * ring[0]) < 0.055
        rgb[wave] += c["glass"] * (max(0.0, 1 - ring[0] / 2.0) * 0.9 * alive)
    st["rings"] = [r for r in st["rings"] if r[0] < 2]

    # --- where the fish goes ---
    front = 5 in (st["came"], st["to"]) and not chasing
    near = st["along"] if st["to"] == 5 else 1 - st["along"]
    looking = max(0.0, near - 0.55) / 0.45 if front else float(st["came"] == st["to"])
    st["look"] += (looking - st["look"]) * (1 - np.exp(-beats / 0.3))
    pace = 1.9 if chasing else 0.75 * (1 - 0.7 * looking)
    if _swim(st, still * beats * pace * k["swim"], chasing) and scene == "forget" and st["came"] == 4:
        st["memory"] *= 0.62  # past the front, and it's gone
    if scene != "forget":
        st["memory"] += (1 - st["memory"]) * (1 - np.exp(-beats / 1.5))
    here = corner[st["came"]] + (corner[st["to"]] - corner[st["came"]]) * st["along"]
    if np.linalg.norm(here - st["trail"][-1]) > 0.04:
        st["trail"] = st["trail"][-79:] + [here.astype(float)]
    m = st["memory"]
    skin = c["pale"] * (1 - m) + c["copper"] * m
    belly = c["pale"] * (1 - m) + c["gold"] * m
    fin = c["pale"] * 0.6 * (1 - m) + c["veil"] * m
    glow = alive * (0.82 + 0.18 * st["beat"] + 0.25 * st["flare"])
    rgb *= 1 - 0.3 * h.shine

    if scene in ("follow", "forget"):
        grow = f.size * (1 + 0.5 * st["flare"] + 0.12 * st["beat"])
        spots = _behind(st["trail"] + [here.astype(float)], np.array([b[0] for b in BODY]) * grow)
        near = _within(st, spots.min(axis=0) - 0.6, spots.max(axis=0) + 0.6)
        mine = xyz[near]
        flesh, silk = np.zeros(len(near), np.float32), np.zeros(len(near), np.float32)
        for i, ((_, size, veil), spot) in enumerate(zip(BODY, spots)):
            off = mine - spot
            gap = np.sqrt(np.square(off).sum(axis=1))
            part = np.clip((size * grow - gap) / 0.02, 0, 1)
            if veil < 0.5:
                flesh = np.maximum(flesh, part)
            else:  # the veil opens and shuts in folds
                fold = 0.30 + 0.70 * (np.sin(26 * gap - TAU * st["slosh"] + i) > 0)
                silk = np.maximum(silk, part * fold * (1.15 - 0.6 * veil))
        silk *= 1 - flesh
        light = rgb[near] * (1 - np.maximum(flesh, silk))[:, None]
        light += (belly * st["look"] + skin * (1 - st["look"])) * (flesh * glow)[:, None] + fin * (silk * glow)[:, None]
        eye = np.linalg.norm(mine - spots[0], axis=1)
        light[(eye < 0.12) & (eye > 0.055)] *= 0.05
        light[eye < 0.055] = c["finger"] * alive
        rgb[near] = light
    elif scene == "huge":  # the bowl magnifies it: a solid fish gliding round, lit where the frame cuts it
        st["orbit"] -= still * beats / 12 * k["swim"]
        a = TAU * st["orbit"]
        middle = (1.12 * np.cos(a), 0.22 * np.sin(TAU * st["slosh"] / 6), 1.12 * np.sin(a))
        p = turned(xyz, np.pi / 2 - a, 0.0, 0.10 * np.sin(TAU * st["slosh"] / 4), middle)
        p[:, 2] *= 0.8
        near = np.flatnonzero((np.abs(p[:, 1]) < 1.05) & (np.abs(p[:, 2]) < 0.9) & (p[:, 0] > -2.7) & (p[:, 0] < 1.5))
        p = p[near]
        bend = p[:, 0] + 0.35 * p[:, 2]
        body = np.sqrt(np.square(bend / 1.15) + np.square(p[:, 1] / 0.78) + np.square(p[:, 2] / 0.62))
        inside = body < 1
        scale = 0.35 + 0.65 * ((np.sin(17 * bend) * np.sin(17 * p[:, 1]) + 0.25 * st["beat"]) > -0.15)
        tail = ~inside & (bend < -0.9) & (bend > -2.3) & (np.abs(p[:, 1]) < 0.15 - 0.62 * (bend + 0.9)) & (np.abs(p[:, 2]) < 0.9)
        rays = np.sin(14 * p[:, 1] / (0.6 - bend) * 3 + 2 * np.sin(TAU * st["slosh"] / 2)) > -0.2
        light = rgb[near] * ~(inside | tail)[:, None]
        light += np.where(p[:, 1:2] < -0.25, belly, skin) * (inside * scale * glow)[:, None]
        light += fin * (tail * rays * 0.8 * glow)[:, None]
        rgb[near] = light
    else:  # on its tail, spinning, the veil flung out in three
        st["spin"] += still * beats * (0.20 + 0.25 * st["beat"])
        turn = (3 * (at.around - st["spin"] / 3 + 0.10 * at.y)) % 1.0
        wide = 0.16 + 0.14 * (at.y + 1) / 2 + 0.10 * h.level
        body = turn < wide * 0.45
        veil = (turn >= wide * 0.45) & (turn < wide * 1.7) & (np.sin(70 * turn) > -0.1)
        rgb[body | veil] = 0
        rgb += skin * (body * glow)[:, None] + fin * (veil * 0.75 * glow * np.clip(1.3 - turn / wide / 1.7, 0, 1))[:, None]
        rgb += c["gold"] * ((turn < 0.035) * glow)[:, None]

    # --- the hero: a fingertip on the glass ---
    press = np.exp(-st["tapped"] / 0.4)
    near = _within(st, finger - 0.55, finger + 0.55)
    gap = np.linalg.norm(xyz[near] - finger, axis=1)
    tip = np.clip((0.15 + 0.14 * press - gap) / 0.02, 0, 1)
    halo = (np.abs(gap - 0.30 - 0.16 * press) < 0.022) * 0.7 * h.shine
    lit = alive * (0.50 + 0.5 * max(press, h.shine))
    rgb[near] = rgb[near] * (1 - tip)[:, None] + c["finger"] * (np.maximum(tip, halo) * lit)[:, None]
    f.light("tap", c["finger"], 0.3 + 0.7 * press)
