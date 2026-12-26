"""A room hung in plastic sheets under a green work light. The folds shiver in a draught and a tall dark figure slides along
behind them, only ever seen as a shadow with a bright rim. The growl is the hero: each one sends a red line down the front
post nearest to where the figure stands, and it spreads in a pool along the floor. On the drop the kicks rip the sheets off
their rail, one after another, and they fall in a heap and are hauled up again. Later the figure jumps to a new place on every
snare, then the sheets stay down and only the red is left running, then a knife goes through the whole row from one side."""
import math
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kill Room (Original Mix)", "artist": "Delta Heavy", "bpm": 174.0, "seconds": 273}
SWATCHES = {"plastic": "#4fd8a0", "tube": "#dcffe6", "blood": "#ff0014"}
KNOBS = {"sheets": Knob(1.0, 0.2, 1.4), "draught": Knob(0.5, 0.0, 1.0)}
PADS = {"rip": Pad("fire", "tube"), "blood": Pad("fire", "blood")}
HUNG = 9.0  # beats since a sheet was torn, when it's back on its rail
ORDER = ((0, 5), (3, 6), (1, 4), (2, 7))  # which sheets each kick takes: one on the front and one on the sides


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    front = (np.abs(z) > 0.95)  # the front and its twin at the back, posts and all
    u = np.where(front, x, z).astype(np.float32)
    sheet = np.clip(((u + 1.36) / 0.68).astype(int), 0, 3) + np.where(front, 0, 4)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "u": u, "x": x, "y": y, "up": g.up.astype(np.float32),
            "sheet": sheet, "post": g.post | g.corner, "floor": g.up < 0.13, "facing": front,
            "jag": ((g.lane - 0.5) * 0.12).astype(np.float32), "weave": ((g.run % 2 == 0) & (np.abs((u + 1.36) % 0.68 - 0.34) < 0.29)).astype(np.float32),
            "vein": g.run % 2 == 1,
            "torn": np.full(8, HUNG), "next": 0, "lines": [], "place": 0.0, "goal": 0.6, "wind": 0.0, "walk": 0.0,
            "side": 1, "hold": 1.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, up, u = st["hero"], st["up"], st["u"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["lines"].clear()
        st["torn"][:] = HUNG
    alive = min(1.0, 3 * f.energy)
    hard = s.drive > 0.6
    act = (s.scene + 2 * max(0, s.drops - 1)) % 4 if hard else -1

    # --- the sheets: torn, falling, in a heap, hauled up -------------------------------------
    torn = st["torn"]
    if act == 2:
        up_there = torn > 1.7
        torn[up_there] = (-0.35 * np.arange(8))[up_there]
        torn[:] = np.minimum(torn + beats, 1.6)  # they stay on the floor, and the kick stirs the heap
        if ear.kick:
            torn[torn > 0.9] = 0.72
    else:
        torn[:] = np.minimum(torn + beats, HUNG)
    if s.drop or f.pad["rip"].pressed:
        torn[:4] = (0.0, -0.5, -1.0, -1.5)
        torn[4:] = (-0.25, -0.75, -1.25, -1.75)
    elif ear.kick and s.since > 3:
        if act in (0, 1):
            for i in ORDER[st["next"] % 4]:
                if torn[i] > 2.5:
                    torn[i] = 0.0
            st["next"] += 1
        elif act == 3 and torn[:4].min() > 3.2:  # the knife, from one side and then the other
            row = -0.3 * np.arange(4)
            torn[:4] = torn[4:] = row if st["next"] % 2 else row[::-1]
            st["next"] += 1
    fall = np.clip(torn / 0.75, 0, 1) ** 2
    lift = np.clip((torn - 1.7) / 0.8, 0, 1)
    edge = np.where(torn < 1.7, 1.08 - 1.02 * fall, 0.06 + 1.02 * lift).astype(np.float32)[st["sheet"]] + st["jag"]
    moving = ((torn > 0) & (torn < 0.8))[st["sheet"]]
    landed = np.where(torn > 0.7, np.exp(-np.maximum(torn - 0.7, 0) / 0.5), 0) * (torn < 1.7)
    landed = landed.astype(np.float32)

    # --- the figure behind them ----------------------------------------------------------------
    st["walk"] += beats * (0.05 + 0.05 * s.drive)
    if act == 1 or act == 3:
        if ear.snap and abs(st["place"] - st["goal"]) < 0.15:
            st["side"] = -st["side"]
            st["goal"] = st["side"] * (0.35 + 0.65 * ((st["next"] * 0.618) % 1.0))
    else:
        st["goal"] = 1.05 * math.sin(st["walk"] * math.pi)
    st["place"] += (st["goal"] - st["place"]) * (1 - math.exp(-beats / 0.18))
    here = st["place"]
    away = np.abs(u - here - 0.05 * np.sin(st["y"] * 3))
    wide = 0.27 + 0.05 * ear.rumble
    shadow = away < wide
    rim = np.clip(1 - np.abs(away - wide - 0.03) * 22, 0, 1)

    # --- plastic: folds that shiver, and billow on the bass ------------------------------------
    st["wind"] += beats * (0.10 + 0.25 * s.drive) * (0.4 + 1.2 * f.knob["draught"])
    w = st["wind"] * 2 * np.pi
    shiver = np.sin(w + st["y"] * 2.4 + u * 1.5) + 0.5 * np.sin(2.7 * w - st["y"] * 5.0)
    fold = np.sin(u * 9 + st["y"] * 2.2 + shiver * (0.6 + 1.6 * ear.rumble))
    hang = st["weave"] * (up < edge) * np.clip(0.75 + 1.1 * fold, 0.05, 1.3)
    if s.drops == 0 or not hard:  # the light swings along the row, so not every sheet is lit at once
        swing = 0.35 + 0.65 * (np.cos(np.pi * (u / 1.3 - math.sin(w * 0.5))) > -0.1)
    else:
        swing = 1.0
    # Before a drop the work light goes off, sheet by sheet, until only the figure's rim is left
    goal = float(np.clip((s.togo - 1.5) / 8, 0.12, 1)) if s.togo < 10 else 1.0
    st["hold"] += (goal - st["hold"]) * (1 - math.exp(-beats / 0.25))
    if s.since < 2:
        st["hold"] = 1.0
    k = f.knob["sheets"] * st["hold"] * alive
    body = (0.30 + 0.25 * s.drive + 0.30 * ear.thump * s.drive + 0.3 * math.exp(-s.since / 6)) * swing
    heap = landed[st["sheet"]] * st["floor"]
    dim = 1 - 0.35 * h.shine * s.drive
    plastic = hang * ~shadow * body * dim * k + heap * 0.7 * k
    tube = np.clip(1 - np.abs(up - edge) * 14, 0, 1) * moving * 1.1 * k + heap * 0.35 * k
    tube += rim * (up < edge + 0.05) * (0.45 + 0.6 * ear.crack * s.drive) * alive * max(st["hold"], 0.6)
    # The snare: a flash of the work light along the bare rail where sheets are missing
    bare = (up > 0.87) & (up > edge) & (np.abs(np.abs(u) * 3.0 % 1.0 - 0.5) < 0.25)
    tube += bare * ear.crack * 0.7 * s.drive * k
    rgb += plastic[:, None] * c["plastic"] + tube[:, None] * c["tube"]
    rgb *= s.light

    # --- the red line, last ----------------------------------------------------------------------
    if h.note or s.drop or f.pad["blood"].pressed:
        near = 1 if here >= 0 else -1
        both = act == 2 or s.drop or f.pad["blood"].pressed
        for side in ((1, -1) if both else (near,)):
            if not any(q[1] == side and q[0] < 0.7 for q in st["lines"]):
                st["lines"].append([0.0, side])
        st["lines"] = st["lines"][-5:]
    red = np.zeros(len(up), np.float32)
    keep = []
    for line in st["lines"]:
        line[0] += beats
        age = line[0]
        if age > 4.0:
            continue
        keep.append(line)
        head = 1.05 - 1.1 * age / 0.9
        fade = max(0.0, 1 - (age - 0.9) / 2.2) if age > 0.9 else 1.0
        off = np.abs(st["x"] - line[1] * 1.17)
        thread = st["post"] & (off < 0.32) & st["vein"] & st["facing"]
        run = thread * (up > head) * (0.35 + 0.75 * np.exp(-np.maximum(up - head, 0) * 2.5) if age < 0.9 else 0.45)
        np.maximum(red, run * fade, out=red)
        if age > 0.8:
            dry = 2.4 if act != 2 else 1.1
            spread = (1.5 if act != 2 else 1.2) * (1 - math.exp(-(age - 0.8) / 0.9)) * (0.7 + 0.5 * h.level)
            np.maximum(red, (st["floor"] & (off < spread)) * 0.95 * min(1.0, max(0.0, 1 - (age - 1.6) / dry)), out=red)
    st["lines"] = keep
    red *= alive * s.hero_light
    rgb *= (1 - 0.9 * np.minimum(red * 1.5, 1))[:, None]
    rgb += (red * (0.85 + 0.35 * h.level))[:, None] * c["blood"]
    f.light("blood", c["blood"], 0.3 + 0.7 * h.level)
