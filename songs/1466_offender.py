"""A panopticon. The four walls are sixteen cells, and from a black tower in the middle one sour slit
of light checks them one by one, hopping on the beat and stopping to look, back and forth across the front. The bars
of every cell stand dimly in the gloom, and a cell that was just checked stays lit cold for a while. Something red moves only in
the cells it has just left, shifting side to side with every growl. At the drop every cell door is thrown
open, cold steel bars sliding back into their jambs, and the slit whips round lurching on the kicks
with the red always exactly half a turn from it, and every kick slams steel up the corner posts. Later the slit leans over like a falling mast, the lights go
out and the red is in several cells at once, and two slits hunt together while the red takes the way between them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Offender - Dimension & Grafix Remix", "artist": "Dimension/Grafix", "bpm": 174, "seconds": 182}
SWATCHES = {"slit": "#ecffa0", "red": "#ff0a14", "steel": "#1f6f8c"}
CELLS = 16


def setup(cube):
    x, y, z = cube.xyz.T
    turn = np.arctan2(z, x) / (np.pi / 2) + 0.5            # walls, counted round
    wall = np.floor(turn)
    along = np.tan((turn - wall - 0.5) * np.pi / 2)         # -1 to 1 across one wall
    cell = ((wall + 0.5 + 0.5 * along) * 4 % CELLS).astype(np.float32)
    return {"growl": Hero("bass"), "score": Score(), "at": Place(cube), "cell": cell,
            "which": cell.astype(int) % CELLS, "part": (cell % 1).astype(np.float32),
            "y": (y / 1.3).astype(np.float32), "look": 0.0, "goal": 0.0, "way": 1, "door": 1.0, "lit": 0.0,
            "side": 0, "seen": np.zeros((CELLS, 2)), "red": 8.0, "tier": 0, "beat": 0, "round": 0.0, "told": np.zeros(CELLS), "free": False}


def gap(a, b):
    return (a - b + CELLS / 2) % CELLS - CELLS / 2


def render(f, rgb):
    st, c = f.state, f.colour
    growl = st["growl"]
    s = st["score"].follow(f, growl)
    ear, beats, cell, y = s.ear, f.dt / s.span, st["cell"], st["y"]
    if f.discontinuity:
        st["seen"][:], st["lit"], st["door"] = 0, 0.0, 1.0
    alive = min(1.0, 3 * f.energy)
    loose = s.storm > 0.45 or s.drops > 0 and s.drive > 0.6
    st["lit"] += (loose - st["lit"]) * (1 - np.exp(-beats / (0.05 if loose else 1.0)))
    lit = st["lit"]
    scene = (int(s.scene) + (2 if s.drops % 2 == 0 and s.drops else 0)) % 4 if loose else -1
    if ear.beat:
        st["beat"] += 1
    if s.drop:
        st["door"], st["way"], st["beat"] = 1.0, (1 if s.drops % 2 else -1), 0

    # The slit: hops a cell and looks, or whips round
    if loose:
        if ear.beat and st["beat"] % 16 == 0 and s.drops % 2 == 0:
            st["way"] = -st["way"]
        st["look"] += st["way"] * beats * ((1.6 if scene == 2 else 2.2) + 4.0 * ear.thump)
        st["goal"] = np.round(st["look"])
        st["free"] = True
    else:
        if s.drive > 0.5:
            st["round"] = np.floor(st["round"]) + ear.beat
        else:
            st["round"] += beats / 4                        # hardly anyone on watch
        if st["free"]:
            st["free"], st["look"] = False, st["look"] % CELLS
        st["goal"] = 1.0 + abs(st["round"] % 18 - 9)        # the front is cells 4 to 7: there and back, a little past it
        st["look"] += (st["goal"] - st["look"]) * (1 - np.exp(-beats / 0.10))
    look = st["look"] + (0.5 if not loose else 0.0)
    lean = {1: 2.2, 3: -1.1}.get(scene, 0.0) * st["way"]
    off = np.abs(gap(cell, look + lean * y))
    half = 0.60 if loose else 0.24
    beam = np.clip((half - off) / 0.06, 0, 1)
    if scene == 3:
        beam = np.maximum(beam, np.clip((half - np.abs(gap(cell, look + 8 - lean * y))) / 0.06, 0, 1))
    spill = np.clip(1 - off / 1.5, 0, 1) * 0.10              # what little falls on the cells beside it

    # The red: where the slit has just been, or half a turn away
    if growl.note or ear.snap and loose:
        st["side"] ^= 1
        st["tier"] = 1 - st["tier"] if loose else int(st["beat"] // 8 % 2)
        if not loose:
            spots = [int(np.floor(look)) - 1 - st["beat"] % 2]
        elif scene == 2:
            spots = [int(np.floor(look)) + k for k in (4 + st["side"], 8 - st["side"], 11 + st["side"])]
        elif scene == 3:
            spots = [int(np.floor(look)) + 4 + st["side"], int(np.floor(look)) + 12 - st["side"]]
        else:
            spots = [int(np.floor(look)) + 8 - st["way"] * st["side"], int(np.floor(look)) + 8]
        for k, spot in enumerate(spots):
            st["seen"][spot % CELLS, (st["tier"] + k) % 2 if loose else st["tier"]] = 1.0
    st["seen"] *= np.exp(-beats / (0.75 if loose else 0.9))
    glow = st["seen"][st["which"], (y > 0).astype(int)]
    body = (np.abs(st["part"] - (0.32 if st["side"] else 0.68)) < (0.30 if not loose else 0.62)) * 1.0
    red = body * glow * np.clip((off - half - 0.15) / 0.05, 0, 1)

    # The doors: shut and unseen, then thrown open. Every snare rattles them.
    if ear.snap and loose:
        st["door"] = max(st["door"], 0.75)
    st["door"] *= np.exp(-beats / 0.45)
    shut = 0.36 + 0.60 * st["door"]
    bar = ((st["part"] < shut) & (st["part"] > 0.03)) * (0.42 + 0.7 * st["door"])
    rail = np.abs(y) > 0.86
    doors = bar * rail * lit * (0.45 if scene == 2 else 1.0)
    # Every kick slams steel up the four corner posts, from the floor to the roof
    slam = st["at"].post * (st["at"].up < 0.12 + 1.05 * ear.thump) * (0.30 + 0.55 * ear.thump)
    doors = np.maximum(doors, slam * lit * (~rail))

    # In the gloom: every cell's bars, and the ones just checked, still cold
    st["told"] *= np.exp(-beats / 5)
    st["told"][int(np.floor(st["look"] + 0.5)) % CELLS] = 1.0
    told = st["told"][st["which"]]
    grow = min(1.0, 0.55 + s.opened / 64) if s.drive > 0.5 else 0.55
    teeth = (st["part"] * 3) % 1 < 0.20 + 0.35 * grow
    gloom = teeth * rail * (0.36 + 0.12 * ear.thump * s.drive) + (st["part"] < 0.8) * told * (told > 0.2) * (0.42 + 0.35 * told)
    doors = np.maximum(doors, gloom * (1 - lit))

    watch = (0.85 + 0.25 * ear.thump) if s.drive > 0.5 else 0.5
    glows = np.stack(((beam * max(watch, 0.95 * lit) + spill * (1 - lit)) * alive * s.light,
                      doors * (1 - 0.9 * beam) * alive * s.light,
                      red * 1.25 * alive * s.hero_light), 1).astype(np.float32)
    rgb += glows @ np.stack((c["slit"], c["steel"], c["red"])).astype(np.float32)
