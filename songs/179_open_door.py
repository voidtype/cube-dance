"""A door ajar at the end of a long corridor. A lamp burns in the next room, and only what it can
really see through the doorway is lit: a hard-sided spill of light over a dark frame.

Each note sends somebody across the threshold, or makes those already there take a stride. They
are a head on the lintel and feet on the sill, and their shadows swing down the whole beam. Kicks
are footfalls, left and right of the door. The intro is a crack of light that widens every eight
bars. In a breakdown the door is nearly shut, one cold slit feels its way round the walls, and
somebody with a lantern walks the dark house a stride per note. Before every drop the door is drawn
shut. The first drop kicks a whole wall open on its hinge, a corner post. The second opens two doors
at once, in two colours, white-hot only where both rooms' light meets. The third opens one door
downstairs and another upstairs, on opposite walls. In between come the corridor's door frames
striding by on the beat, and a revolving door. Later rounds swap the rooms' colours.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "Open Door  Original Mix", "artist": "LoSoul", "bpm": 126.87, "seconds": 693}
SWATCHES = {"lamp": "#ffc93a", "other": "#ff2d5e", "hall": "#0b3f5c", "moon": "#4fb4d8", "person": "#fff4dc"}
KNOBS = {"ajar": Knob(1.0, 0.4, 1.6), "people": Knob(1.0, 0, 1.4)}
PADS = {"open": Pad("fire", "lamp"), "shut": Pad("hold", "moon")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / np.abs(cube.xyz).max()
    # The same cube as seen by a door in each of its four walls. The door is at depth 0, the far wall at 2.
    walls = [(x, 1 - z), (z, 1 + x), (-x, 1 + z), (-z, 1 - x)]
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "lantern": Walkers(cube, 3), "y": y,
            "walls": walls, "wall": 0, "scene": -1, "open": 0.05, "swing": 0.0, "thump": 0.0, "side": 0,
            "people": [], "next": 1, "glow": 0.0, "turn": 0.0, "hall": 0.0, "stride": 0.0, "walk": 0.0, "flung": 99.0, "behind": 2}


def spill(w, y, lamp, high, middle, half):
    """What a lamp behind the wall can see through a doorway. Also where each ray crosses the wall."""
    across, deep = w
    t = 1.1 / (1.1 + np.maximum(deep, 0))
    cx, cy = lamp + (across - lamp) * t, high + (y - high) * t
    gap = np.maximum(np.abs(cx - middle) - half, cy - 0.93)
    fill = np.clip(0.5 - gap * 45, 0, 1)
    line = np.clip(1.5 - np.abs(np.abs(cx - middle) - half) / (0.030 * t + 0.006), 0, 1) * (cy < 0.95)
    return fill, line, cx


def hinge(w, wide, sheet=0.05):
    """A whole wall swung open on its left post by this angle: the light let in, and the door itself."""
    across, deep = w
    a, b = across + 1.0, np.maximum(deep, 0)
    turn = np.arctan2(b, np.maximum(a, 1e-3))
    off = np.abs(a * np.sin(wide) - b * np.cos(wide))
    leaf = np.clip(1.5 - off / sheet, 0, 1)
    post = (a < 0.09) & (b < 0.09)
    return np.clip((wide - turn) * 40 + 0.5, 0, 1), np.maximum(leaf, post)


def frames(way, gone, apart):
    """Door frames this far apart, standing across the corridor. Also which of them is the odd one."""
    at = way + gone + apart / 2 - 0.10
    return np.clip((0.125 - np.abs(at % apart - apart / 2)) * 60, 0, 1), np.floor(at / apart) % 2 < 1


def render(f, rgb):
    s, c, h, y = f.state, f.colour, f.state["hero"], f.state["y"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span * (0 if f.freeze else -1 if f.reverse else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["people"].clear()
        s.update(open=0.05, scene=-1, thump=0.0, flung=99.0)
    s["thump"] *= np.exp(-abs(beats) / 0.4)
    if ear.beat:
        s["thump"], s["side"] = 1.0, 1 - s["side"]
        s["stride"] += 0.5
    if m.drop or f.pad["open"].pressed:
        s["open"] = 0.0
    s["flung"] = 0.0 if f.pad["open"].pressed else s["flung"] + abs(beats)
    floats = m.drive < 0.45 and m.since > 4 or f.pad["shut"].held
    slam = float(np.exp(-m.since / 1.6))  # the drop's first two beats: the door bangs on the wall
    closing = float(np.clip((m.togo - 2) / 30, 0, 1))  # and before it, it's drawn shut over eight bars
    if m.scene != s["scene"]:  # every eight bars the light comes from another room
        s["scene"], s["wall"] = m.scene, (s["wall"] + 1) % 4
    s["swing"] += beats / 16
    s["turn"] += beats / 16
    step = s["stride"] * (1 - np.exp(-abs(beats) / 0.10))  # the corridor moves in strides, one a beat
    s["stride"] -= step
    s["hall"] = (s["hall"] + step) % 6
    wide = 0.05 if floats else (0.12 + 0.12 * min(3, m.opened // 32) if not m.drops else 0.42)
    wide *= 0.10 + 0.90 * closing
    s["open"] += (wide * f.knob["ajar"] - s["open"]) * (1 - np.exp(-abs(beats) / 1.5))
    s["glow"] = 1.0 if h.note else s["glow"] * np.exp(-abs(beats) / 0.5)
    sway = float(np.sin(2 * np.pi * s["swing"]))
    w = s["walls"][s["wall"]]
    big = m.storm > 0.6 and not floats and m.drops > 0
    scene = m.scene % 4 if big else -1
    duck = 1 - 0.35 * h.shine * (1 - slam)
    lamp_c, other_c = (c["other"], c["lamp"]) if m.scene >= 4 else (c["lamp"], c["other"])

    # --- the rooms -----------------------------------------------------------------
    people = s["people"]
    shade = 1.0
    if scene == 0 and m.drops >= 3:  # one door open downstairs, another upstairs across the house
        angle = 0.60 + 0.12 * sway * (1 - slam) + 0.40 * slam * np.cos(np.pi * min(m.since, 4)) ** 2 - 0.10 * s["thump"] * (1 - slam)
        level = min(1.0, 0.50 + 0.38 * s["thump"] + 0.6 * slam) * duck
        for wall, floor, tint in ((w, y < -0.08, lamp_c), (s["walls"][(s["wall"] + 2) % 4], y > 0.08, other_c)):
            lit, leaf = hinge(wall, angle)
            rgb += tint * ((lit * level + 0.9 * leaf) * floor)[:, None]
            rgb += c["person"] * (np.maximum(leaf * (0.25 + 0.75 * slam), lit * 0.35 * slam) * floor)[:, None]
    elif scene in (0, 3):  # a whole wall flung open on its hinge, breathing with the kick
        angle = 0.72 + 0.25 * sway * (1 - slam) + 0.35 * slam - 0.10 * s["thump"] * (1 - slam)
        both = m.drops >= 2 or scene == 3
        angle *= 0.62 if both else 1.0  # two doors, each less open, so the hall stays dark
        lit, leaf = hinge(w, angle)
        cx = w[0] / (1 + 0.5 * w[1])
        for p in people:
            shade = shade * np.clip((np.abs(cx - p[0]) - 0.10) * 30, 0, 1)
        level = min(1.0, 0.40 + 0.38 * s["thump"] + 0.6 * slam) * duck
        rgb += lamp_c * (lit * shade * level + 0.95 * leaf)[:, None]
        rgb += c["person"] * (leaf * slam)[:, None]
        if both:  # the next room's door opens too
            lit2, leaf2 = hinge(s["walls"][(s["wall"] + 1) % 4], angle * 0.85)
            rgb += other_c * (lit2 * level + 0.9 * leaf2)[:, None]
            rgb += c["person"] * (np.minimum(lit, lit2) * 0.8)[:, None]
    elif scene == 1:  # down the corridor: door frames stride by, one step on every beat
        frame, odd = frames(w[1], s["hall"], 1.5)
        level = (0.60 + 0.40 * s["thump"]) * duck
        rgb += np.where(odd[:, None], lamp_c, other_c) * (frame * level)[:, None]
        if m.drops >= 3:  # and another corridor crosses it, white where a frame passes through a frame
            across, _ = frames(w[0] + 1, s["hall"] + 1, 3.0)
            rgb += c["moon"] * (across * (1 - frame) * level)[:, None]
            rgb += c["person"] * (across * frame)[:, None]
    elif scene == 2:  # a revolving door: two sheets crossing on a spindle, one quarter full of light
        a, b = w[0], w[1] - 1
        part = (np.arctan2(b, a) / (np.pi / 2) - s["turn"] * 2) % 4
        near = np.abs((part + 0.5) % 1 - 0.5) * np.hypot(a, b)
        rgb += c["person"] * (np.clip(1.5 - near / 0.05, 0, 1) * 0.85 * duck)[:, None]
        low, top = (y < 0, y > 0) if m.drops >= 2 else (True, y < -0.6)
        rgb += lamp_c * ((part < 1) * low * (0.35 + 0.40 * s["thump"]) * duck)[:, None]
        rgb += other_c * (((part >= 2) & (part < 3)) * top * (0.30 + 0.40 * s["thump"]) * duck)[:, None]
    else:  # the door ajar, and the lamp swinging behind it
        half = max(0.02, s["open"] + 0.03 * s["thump"] * (not floats))
        lamp, high = 1.3 * sway, 1.5 if floats or not m.drops else 0.9
        middle = -0.35 * sway if not floats else 0.7 * float(np.sin(np.pi * s["swing"]))
        lit, line, cx = spill(w, y, lamp, high, middle, half)
        for p in people:
            shade = shade * np.clip((np.abs(cx - p[0]) - 0.05) * 40, 0, 1)
        tint = c["moon"] if floats else c["lamp"]
        rgb += tint * ((lit * shade * (0.50 + 0.45 * s["thump"]) + line * 0.8) * alive * duck * (0.6 + 0.4 * closing))[:, None]
        if not floats and m.opened >= 64 and closing >= 1:  # later on, somebody has left the room behind you lit as well
            lit2, line2, _ = spill(s["walls"][(s["wall"] + 1) % 4], y, -lamp, 1.5, middle, half * 0.6)
            rgb += c["other"] * ((lit2 * (0.45 + 0.45 * s["thump"]) + line2 * 0.7) * alive * duck)[:, None]
            rgb += c["person"] * (np.minimum(lit * shade, lit2) * 0.8)[:, None]

    # --- footfalls: the sill's two ends, left then right ------------------------------
    foot = (y < -0.72) & (w[1] < 0.28) & ((w[0] > 0.72) if s["side"] else (w[0] < -0.72))
    rgb += c["other"] * (foot * s["thump"] * m.drive * (0.9 if scene < 0 else 0.5))[:, None]
    # In the hall itself there's only a skirting of light, when nothing else is on
    if floats:
        rgb += c["hall"] * ((y < -0.94) * 0.45 * alive)[:, None]
        # Somebody walks the dark house with a lantern, a stride per note. Later a second, and a third.
        s["walk"] += 0.22 * h.note
        go = s["walk"] * (1 - np.exp(-abs(beats) / 0.25))
        s["walk"] -= go
        s["lantern"].move((go + 0.03 * abs(beats)) * np.array([1.0, 0.8, 0.65]))
        dots = s["lantern"].light(0.20)[:, :1 + min(2, int(m.calm // 64))].max(axis=1)
        rgb *= 1 - dots[:, None]
        rgb += c["lamp"] * (dots * (0.7 + 0.5 * s["glow"]) * alive)[:, None]
    dark = 0.15 if m.togo < 1 and m.since > 19 else 1.0  # the latch clicks: one black beat
    rgb *= m.light * dark

    # --- the people --------------------------------------------------------------------
    if h.note:
        for p in people:
            p[2] += 0.30  # a stride
        if len(people) < 3 and (not people or min(1.05 + p[0] * p[1] for p in people) > 0.45):
            way = s["next"]
            s["next"] = -way
            people.append([-1.05 * way, way, 0.12, 0.0])
        if people:
            for p in people:
                p[3] *= 0.6
            people[s["side"] % len(people)][3] = 1.0
    for p in people:
        go = p[2] * (1 - np.exp(-abs(beats) / 0.18))
        p[2] -= go
        p[0] += p[1] * (go + 0.04 * abs(beats))
        p[3] *= np.exp(-abs(beats) / 1.2)
        wide = (0.055 + 0.055 * p[3]) * f.size
        shape = np.clip((wide - np.abs(w[0] - p[0])) * 40, 0, 1) * (w[1] < 0.16)
        keep = 1 - shape * min(1.0, alive)
        rgb *= keep[:, None]
        rgb += c["person"] * (shape * (0.55 + 0.9 * p[3]) * f.knob["people"] * alive * m.hero_light * dark)[:, None]
    s["people"] = [p for p in people if abs(p[0]) < 1.12]
    # --- the "open" pad: the door behind you is thrown open, whatever the show is doing, and falls shut again
    if s["flung"] == 0:
        s["behind"] = (s["wall"] + 2) % 4
    if s["flung"] < 4:
        swung = 0.35 + 0.55 * (1 - np.exp(-s["flung"] / 0.25))
        lit, leaf = hinge(s["walls"][s["behind"]], swung * min(1.0, (4 - s["flung"]) / 1.5))
        lit = lit * (y < 0)  # its light spills across the floor; the door itself stands full height
        rgb *= (1 - np.maximum(lit, leaf))[:, None]
        rgb += c["lamp"] * (lit * (1 - leaf) * (0.55 + 0.45 * np.exp(-s["flung"])))[:, None]
        rgb += c["person"] * leaf[:, None]
    f.light("open", c["lamp"], 0.3 + 0.7 * s["thump"])
