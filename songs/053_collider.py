"""A particle collider. Six edges of the cube make one closed ring that runs round a body diagonal, and
a blue and a red bunch race round it opposite ways, so they always meet at the same two corners.

1. The ring: the intro is one blue bunch alone in the dark. Then red comes the other way. They pass
   through each other and only the meeting corner ticks white.
2. The energy: in a breakdown the beams coast, and a few leftover yellow particles wander the frame.
   Towards a drop the bunches lap faster and faster while everything else goes black.
3. The hit: on the drop they strike. A solid ball of acid yellow stands on that corner for a beat, then
   hollows out into tracks that race off along single strips and fork at every corner. After that each
   growl of the bass knocks out more tracks and drops a detector plate across the frame, further along
   the more open the growl; the beams burn yellow inside it.
4. The next collision is stranger: the whole ring flares yellow and is sucked into the corner, and a
   second ring joins. The third strikes at both ends at once: a blue and a red shell fly through each
   other and burn yellow where they overlap, and from then on two plates cross.
In a breakdown after the first hit only the bare bunches are left, crossing one slow, turning sheet.
Every eight bars the ring tips over to another diagonal, so the hits come from new corners.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Collider", "artist": "Noisia", "bpm": 124, "seconds": 286}
SWATCHES = {"blue": "#0a4dff", "red": "#ff1c08", "track": "#e6ff14", "white": "#ffffff"}
KNOBS = {"beams": Knob(1.0, 0, 1.4), "tracks": Knob(1.0, 0, 1.4)}
PADS = {"collide": Pad("fire", "track")}
LOOP = (1, 3, 2, 6, 4, 5)  # corners of the ring round the diagonal from 0 to 7
FAR = 7.8  # metres along the frame from a corner to the one opposite


def setup(cube):
    corner = np.asarray(cube.corner_xyz)
    rings = []
    for pole in (0, 5, 3, 6):  # the four diagonals
        u, best = np.full(cube.n, -99, np.float32), np.full(cube.n, 9.0)
        walk = [pole ^ c for c in LOOP]
        for j in range(6):
            a, b = walk[j], walk[(j + 1) % 6]
            led, along = cube.route(a, b)
            line = corner[a] + (corner[b] - corner[a]) * np.asarray(along)[:, None]
            off = np.linalg.norm(cube.xyz[led] - line, axis=1)
            nearer = off < best[led]
            u[led[nearer]], best[led[nearer]] = j + np.asarray(along)[nearer], off[nearer]
        rings.append((u, u > -9, walk, pole))
    delta = np.abs(cube.xyz[None] - corner[:, None])
    at = Place(cube)
    axis = np.stack([corner[k] / np.linalg.norm(corner[k]) for k in (0, 5, 3, 6)])
    return {"axis": axis, "deep": (cube.xyz @ axis.T).T.astype(np.float32),  # metres along each diagonal
            "xyz": cube.xyz.astype(np.float32), "plate": [0.0, 0.0], "turn": 0.0,
            "hero": Hero("bass"), "score": Score(), "rings": rings, "run": at.run, "runs": len(cube.runs),
            "path": delta.sum(axis=2).astype(np.float32),  # the way along the frame from each corner
            "gap": np.sqrt(np.square(delta).sum(axis=2)).astype(np.float32),
            "strays": Walkers(cube, 5), "rng": cube.rng, "phase": 0.4, "laps": 0, "hits": [], "tick": [0, 0.0],
            "last": 0, "pace": 8.0, "red": 0.0, "calm": 0.0, "pole": 0.0, "flip": 0,
            "rod": 0.75, "rest": 9.0, "open": 0.0}


def collide(s, corner, big, back=False, kind=0):
    """Tracks leave a corner. Each strip is hit or missed, and has its own speed."""
    rng, n = s["rng"], s["runs"]
    hit = rng.random(n) < (0.85 if big else 0.4)
    s["hits"].append({"corner": corner, "age": 0.3 if big else 0.1, "big": big, "back": back, "kind": kind,
                      "hit": hit[s["run"]], "speed": rng.uniform(0.65, 1.15, n).astype(np.float32)[s["run"]]})
    del s["hits"][:-5]


def strike(kind, age, here, there):
    """The solid that stands on the frame as the bunches hit: where it's yellow, blue and red."""
    none = np.zeros(len(here), bool)
    if kind == 1:  # a ball that hollows out from its corner
        size = 2.0 + 0.75 * min(1.0, age)
        return (here < size) & (here > size * np.clip((age - 1.0) / 1.2, 0, 1)), none, none
    if kind == 2:  # the whole ring, then down the drain
        fall = np.clip((age - 1.0) / 1.2, 0, 1) ** 1.5
        return (here > 2.25 * (1 - fall)) & (here < 0.2 + 3.45 * (1 - fall)), none, none
    size = 2.25 + 2.35 * np.clip((age - 0.9) / 1.6, 0, 1)  # both ends at once, then two shells cross
    core = size * np.clip((age - 0.9) / 0.5, 0, 1) - 0.8 * (age > 0.9)
    blue, red = (here < size) & (here > core), (there < size) & (there > core)
    if age < 0.9:
        return ((here < size - 0.25) | (there < size - 0.25)), here < size, there < size
    return blue & red, blue, red


def bunch(u, on, where, way, train, rod):
    """A solid rod with a white tip and a train of dashes behind it, in edges."""
    back = ((where - u) * way) % 6.0
    tip = (back < 0.16) | (back > 5.90)
    head = tip | (back < rod)
    dash = (back < train) & (back % 0.3 < 0.17)
    return on * np.maximum(head, dash * 0.6 * np.clip(1 - back / (train + 0.3), 0, 1)), on * tip


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["hits"].clear()
        st["plate"][1] = 0.0
        st.update(red=0.0, calm=0.0, laps=0, phase=0.4)
    alive = min(1.0, 4 * f.energy)
    storm, late = s.storm, s.drops >= 2

    # --- how fast they lap: beats from one meeting to the next
    if s.togo < 5 and s.calm > 4:
        pace = 1.0
    elif s.togo < 12 and s.calm > 4 or storm > 0.5:
        pace = 2.0
    elif s.calm > 6:
        pace = 8.0 if s.calm < 32 or s.calm > 96 else 4.0
    else:
        pace = 8.0 if s.opened < 32 else 4.0
    st["pace"] += (pace - st["pace"]) * (1 - np.exp(-beats / 1.0))
    ring = st["rings"][(s.scene + s.drops) % 4]
    st["phase"] += beats * 3 / st["pace"] * (0 if f.freeze else 1)
    if ear.beat:  # keep the meetings on the beat
        step = 3 / pace
        st["phase"] += 0.4 * (round(st["phase"] / step) * step - st["phase"])
    if s.drop:
        st["phase"] = 3.0 * round(st["phase"] / 3)
    laps = int(np.floor(st["phase"] / 3 + 0.02))
    met, st["laps"] = laps > st["laps"], max(laps, st["laps"])
    st["red"] += ((s.opened >= 16 or s.drops > 0 or s.calm > 6) - st["red"]) * (1 - np.exp(-beats / 0.5))
    st["calm"] += ((s.calm > 6) - st["calm"]) * (1 - np.exp(-beats / 4))
    meeting = ring[2][3 * (st["laps"] % 2)]
    if met:
        st["last"] = meeting
        if alive > 0.3 and st["red"] > 0.5:
            st["tick"] = [meeting, 1.0]

    # --- what comes out
    if s.drop or f.pad["collide"].pressed:
        st["hits"].clear()
        st["open"] = 2.5 if f.pad["collide"].pressed else 0.0
        kind = (max(s.drops, 1) - 1) % 3 + 1
        if kind == 3:
            collide(st, meeting ^ 7, True)
        collide(st, meeting, True, kind == 2, kind)
        st["plate"][1] = 0.0
        st["last"] = meeting
    elif storm > 0.4 and s.since > 3.5 and h.note and (not st["hits"] or st["hits"][-1]["age"] > 0.9):
        st["flip"] += 1
        big = ear.beats % 8 == 0 and s.since > 7
        # later on the two meeting corners take turns, so the spray answers itself
        corner = ring[2][3 * (st["flip"] % 2)] if late else st["last"]
        collide(st, corner, big, late and st["flip"] % 4 == 0)
    sprayed, solid, stood = 0.0, None, 0.0
    for e in st["hits"]:
        e["age"] += beats
        path, age = st["path"][e["corner"]], e["age"]
        life = 4.0 if e["big"] else 2.0
        reach = (FAR if e["big"] else 5.0) * 1.1
        way = np.sin(min(1.0, age / life) * np.pi) ** 0.7 if e["back"] else 1 - (1 - min(1.0, age / life)) ** 2.2
        front = reach * way * e["speed"]
        long = 2.7 if e["big"] else 1.2
        behind = front - path
        lit = e["hit"] & (behind > 0) & (behind < long)
        fade = min(1.0, 2.5 * (1 - age / life)) if age < life else 0.0
        power = fade * (1.0 if e["big"] else 0.8) * f.knob["tracks"]
        rgb += (lit * (0.4 + 0.6 * (1 - behind / long)) * power)[:, None] * c["track"]
        rgb += (lit & (behind < 0.14))[:, None] * (power * 0.7) * c["white"]
        if e["kind"] and age < 2.5:
            stood = age
            solid = strike(e["kind"], age - 0.3, st["gap"][e["corner"]], st["gap"][e["corner"] ^ 7])
        elif e["big"] and age < 2.5 and s.since > 4:  # the shock: a thin hard shell running ahead of the tracks
            r = 4.7 * (1 - age / 2.5 if e["back"] else age / 2.5)
            shell = np.abs(st["gap"][e["corner"]] - r) < 0.2
            rgb += shell[:, None] * (1 - 0.3 * age) * (c["red"] if e["back"] else c["blue"])
        if age < 0.7:
            rgb += (st["gap"][e["corner"]] < 0.45)[:, None] * (1 - age / 0.7) * c["white"]
        sprayed = max(sprayed, fade if e["big"] else 0)
    st["hits"][:] = [e for e in st["hits"] if e["age"] < (4 if e["big"] else 2)]

    # The detector plates: each growl drops one across the ring's diagonal, further along when it's open
    d = (s.scene + s.drops) % 4
    cut = None
    st["rest"] += beats  # beats since the last plate fell: never more than about 2.5 a second
    if h.note and storm > 0.4 and s.since > 3.5 and h.since < 0.01 and st["rest"] > 0.8:
        st["rest"] = 0.0
        st["plate"] = [float(np.clip(h.pitch * 3.4 - 1.7, -1.7, 1.7)), 1.0]
    st["plate"][1] *= np.exp(-beats / (0.5 + 1.2 * h.level))
    if st["plate"][1] > 0.12 and sprayed < 0.6:
        where, power = st["plate"][0], (0.35 + 0.65 * st["plate"][1]) * alive
        cut = np.abs(st["deep"][d] - where) < 0.17
        first, second = ("blue", "red") if s.scene % 2 == 0 else ("red", "blue")
        rgb[cut] = c[first] * power
        if s.drops >= 3:
            other = np.abs(st["deep"][(d + 2) % 4] + where) < 0.17
            rgb[other] = c[second] * power
            rgb[cut & other] = c["track"] * power
            cut = cut | other
    elif s.drops and st["calm"] > 0.1 and storm < 0.4:  # the breakdown's one slow sheet
        st["turn"] += beats * np.pi / 32
        a, b = np.cos(st["turn"]), np.sin(st["turn"])
        cut = np.abs(st["xyz"] @ np.array([a * 0.8, 0.6, b * 0.8], np.float32)) < 0.07
        rgb[cut] = c["blue"] * (0.4 * st["calm"] * alive)

    # The two corners the ring never touches are the detectors: they answer the snare in turn
    if ear.snap and s.drive > 0.4:
        st["pole"], st["flip"] = 1.0, st["flip"] + 1
    st["pole"] *= np.exp(-beats / 0.35)
    if st["pole"] > 0.05 and sprayed < 0.3:
        eye = np.abs(st["gap"][ring[3] ^ (7 * (st["flip"] % 2))] - 0.45 * (1.15 - st["pole"])) < 0.07
        rgb += (eye * st["pole"] * 0.6)[:, None] * c["white"]

    # What was left over drifts about in the breakdown
    if st["calm"] > 0.02:
        st["strays"].move(np.array([0.10, 0.16, 0.07, 0.13, 0.2]) * beats)
        dots = st["strays"].light(0.2).max(axis=1)
        rgb += (np.clip(dots * 2, 0, 1) * st["calm"] * (0.35 + 0.5 * ear.voice) * alive)[:, None] * c["track"]
    if solid is not None:  # the strike has hard sides and nothing muddies it
        gold, blue, red = solid
        rgb *= np.clip((stood - 1.2) / 0.5, 0, 1)  # it stands alone in the dark before the tracks get out
        rgb[blue], rgb[red] = c["blue"], c["red"]
        rgb[gold] = c["track"]
    st["open"] = max(0.0, st["open"] - beats)
    rgb *= max(s.light, min(1.0, st["open"]))  # the pad's strike shows even in the black before a drop

    # --- the beams, last and on top
    growl = h.level * alive
    glow = f.knob["beams"] * alive * s.hero_light * (0.55 + 0.45 * max(growl, 0.7 * (storm < 0.4))) * (1 - 0.6 * sprayed)
    train = 0.35 + 2.2 * growl * (1 if storm > 0.4 else 0.6) + (0.9 if pace <= 2 and storm < 0.4 else 0)
    if s.drops and storm < 0.4 and s.calm > 6 and pace > 2:
        train *= 1 - 0.5 * st["calm"]
    st["rod"] += ((0.16 if storm > 0.4 else 0.75) - st["rod"]) * (1 - np.exp(-beats / 0.5))
    clear = 1.0 if solid is None else ~(solid[0] | solid[1] | solid[2])
    pairs = [ring] + ([st["rings"][(s.scene + s.drops + 1) % 4]] if late and storm > 0.4 and solid is None else [])
    for k, (u, on, _, _) in enumerate(pairs):
        for way, name, much in ((1, "blue", 1.0), (-1, "red", st["red"])):
            if much > 0.02:
                light, head = bunch(u, on, way * (st["phase"] + 1.5 * k), way, train, st["rod"])
                light, head = light * clear, head * clear
                np.maximum(rgb, (light * glow * much)[:, None] * c[name], out=rgb)
                rgb += (head * glow * much * 0.3)[:, None] * c["white"]
                if cut is not None:  # a beam burns yellow where a plate cuts it
                    hot = cut & (light > 0.05)
                    rgb[hot] = c["track"] * min(1.0, glow * much * 1.3)
    st["tick"][1] *= np.exp(-beats / 0.3)
    if st["tick"][1] > 0.05:
        rgb += ((st["gap"][st["tick"][0]] < 0.4) * st["tick"][1] * 0.8 * s.hero_light * alive)[:, None] * c["white"]
