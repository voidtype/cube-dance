"""An ironing board tries to dance. One long stiff beige plank lies across the top of the cube on two thin legs
and gives a brave little clack on the kick, tipping one end and dropping flat again, while a mustard and a teal
wobble slink round the front of it on the snare. Before the drop it starts folding itself up by accident. Then
the legs give way in exactly the right place: the plank crashes to the floor, goes floppy as liquorice and whips
through the whole frame in an S. After eight bars it snaps flat and pinches somebody's finger, red, and then tries
the skipping rope and the scissors. The second time it's two boards, whipping against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "White People Funk", "artist": "Mr. Bill", "bpm": 99.0, "seconds": 194}
SWATCHES = {"board": "#ffdcae", "leg": "#8a6a48", "mustard": "#d98c00", "teal": "#009aa0", "red": "#ff0a1c"}
TOP = 0.88


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    # Distance round the front square, 0 to 4: along the top, down, back along the floor, up
    rim = np.select([(y >= np.abs(x)), (x >= np.abs(y)), (-y >= np.abs(x))],
                    [(x + 1) / 2, 1 + (1 - y) / 2, 2 + (1 - x) / 2], 3 + (y + 1) / 2).astype(np.float32)
    front = z > 0.5
    face = np.flatnonzero(np.abs(z) > 0.5)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "x": x, "y": y,
            "lag": (0.5 * (1 - z)).astype(np.float32),
            "near": np.where(front, 1.0, np.where(z < -0.5, 0.6, 0.8)).astype(np.float32),
            "face": face, "rim": rim[face], "dim": np.where(front, 1.0, 0.45).astype(np.float32)[face],
            "leg": np.flatnonzero(at.post & front & (at.run % 2 == 0)),
            "pinch": [np.flatnonzero(front & (at.gaps[:, k] < 0.42)) for k in (1, 5)],  # a front corner, low
            "height": TOP, "flop": 0.0, "tip": 0.0, "end": 1, "phase": 0.0, "clack": 0.0, "nip": 0.0, "hand": 0,
            "stiff": False, "slink": np.array([2.5, 0.5]), "goal": np.array([2.5, 0.5]), "open": 0.3, "legs": 1.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    busy, big = s.drive > 0.5, s.storm > 0.45
    if f.discontinuity:
        st.update(height=TOP, flop=0.0, tip=0.0, clack=0.0, nip=0.0, legs=1.0, stiff=False)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- floppy or stiff
    dance = s.scene % 3 if big else 0
    stiff = not big or s.since > 8 and (ear.beats % 32) >= 30  # the snap at the end of every eight bars
    if stiff and not st["stiff"] and big:
        st["nip"], st["hand"] = 1.0, 1 - st["hand"]
    st["stiff"] = stiff
    falling = s.since < 0.8
    if s.drop:
        st["clack"], st["phase"], st["flop"] = 1.0, 0.0, 0.0
    ease("height", -TOP if falling else TOP if stiff else 0.0, 0.16 if falling else 0.12 if stiff else 0.35)
    ease("flop", 0.0 if stiff or falling else 0.80 + 0.35 * h.level, 0.10 if stiff else 0.4)
    ease("legs", 0.0 if big else 1.0, 0.15 if big else 1.0)
    if ear.kick and busy or ear.beat and not busy and ear.beats % 4 == 0:
        st["clack"], st["tip"], st["end"] = 1.0, 0.75 if busy else 0.4, -st["end"]
        if big:
            st["phase"] += 0.10 * way  # a kick shoves the whip along
    ease("tip", 0.0, 0.22)
    ease("clack", 0.0, 0.35)
    ease("nip", 0.0, 0.9)
    st["phase"] += way * beats * (0.22 + 0.10 * h.level)
    if ear.beat:
        st["open"] = 1.45 if ear.beats % 2 else 0.35  # the scissors

    # --- the board: a surface across the cube, lit where the frame cuts it
    x, y, lag = st["x"], st["y"], st["lag"]
    swing = float(6.2832 * st["phase"])
    if stiff or falling or dance == 0:
        bend = np.sin(3.1416 * (x + lag) - swing) * np.float32(st["flop"])
    elif dance == 1:  # a skipping rope, both ends held
        bend = (np.cos(1.5708 * x) * np.float32(1.7 * np.cos(swing)) - np.float32(0.35 * np.cos(swing))) * np.float32(st["flop"])
    else:
        ease("tip", 0.0, 0.1)
        st["swing"] = st.get("swing", 0.4) + (st["open"] - st.get("swing", 0.4)) * (1 - np.exp(-beats / 0.18))
        bend = x * np.float32(st["swing"] * min(1.0, st["flop"] * 1.2))
    flat = st["height"] - st["tip"] * (0 if big and not stiff else 1) * (1 - x * st["end"]) * 0.5
    thick = 0.19 + 0.05 * ear.thump if stiff else 0.42 if falling else 0.36 + 0.10 * ear.thump
    fold = min(1.0, s.togo / 14 + 0.10) if not big else 1.0  # folding itself up before the drop
    power = np.float32(alive * ((0.60 if stiff else 0.85) + (0.30 if stiff else 0.15) * max(st["clack"], ear.thump)) * (1 if busy else 0.75))
    lit = (np.abs(y - flat - bend) < thick) & (np.abs(x) <= fold * 1.01)
    if stiff:
        lit &= lag < 0.45  # a plank, not a table: nothing towards the back
    body = lit * st["near"] * power
    rgb += body[:, None] * c["board"]
    if big and not stiff and not falling and (dance == 2 or s.drops % 2 == 0):  # the other blade, or the second board
        other = (np.abs(y - st["height"] + bend) < thick) * st["near"] * power * ~lit
        rgb += other[:, None] * (c["board"] if dance == 2 else c["teal"])
    if st["legs"] > 0.03:
        leg = st["leg"]
        up = y[leg] < flat[leg] if np.ndim(flat) else y[leg] < flat
        rgb[leg] += (up * np.float32(alive * st["legs"] * fold * (0.45 + 0.55 * st["clack"])))[:, None] * c["leg"]
    rgb *= s.light

    # --- the hero: two wobbles slinking round the front, one each way, a step for every snare
    if ear.snap and busy or ear.beat and not busy and ear.beats % 4 == 2:
        st["goal"] += np.array([1.0, -1.0]) * way
    st["goal"] += np.array([0.12, -0.12]) * beats * way
    st["slink"] += (st["goal"] - st["slink"]) * (1 - np.exp(-beats / 0.40))
    face, rim = st["face"], st["rim"]
    size = (0.10 + 0.24 * h.level + 0.06 * h.pitch) * (1.0 if big else 0.85) * max(0.4, fold)
    for k, name in enumerate(("mustard", "teal")):
        off = (rim - np.float32(st["slink"][k]) + 2) % 4 - 2
        i = np.flatnonzero(np.abs(off) < size)
        a = (st["dim"][i] * np.float32(alive * s.hero_light * (0.45 + 0.55 * h.level)))[:, None]
        rgb[face[i]] = rgb[face[i]] * (1 - a) + a * c[name]
    # --- the finger
    if st["nip"] > 0.03:
        i = st["pinch"][st["hand"]]
        a = np.float32(min(1.0, 1.4 * st["nip"]) * alive)
        rgb[i] = rgb[i] * (1 - a) + a * c["red"]
