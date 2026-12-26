"""A steel tape measure. One stiff yellow blade with black ticks creeps out from a floor corner, along, up a
post and over the roof, pushed on by each word and wobbling more the further it gets, until the shout: the
catch goes, the lot whips home round every bend in one beat, and the case clacks. The drop fires a tape out of
all eight corners at once and every one snaps back on the same shout. In other choruses two long blades
run a square each, on facing sides of the cube, one from the floor and one from the roof. When the beat goes away the yellow dims and only the ticks are left to read.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Re-Rewind (The Crowd Say Bo Selecta) (feat. Craig David) - Radio Edit",
        "artist": "Artful Dodger/Craig David", "bpm": 129.99, "seconds": 244}
SWATCHES = {"blade": "#ffb400", "mark": "#ff1e00", "hook": "#fff6e0", "case": "#d23c00"}
ROUND = (0, 1, 5, 4, 6, 7, 3, 2, 0)  # once round the frame, through every corner
LAYS = {
    "one": ((5, 1, 3, 7, 6, 2, 0),),
    "two": ((4, 5, 7, 3, 2), (1, 0, 4, 6, 2)),
    "eight": tuple(ROUND[k:k + 2] for k in range(8)),
    "squares": ((0, 1, 3, 2, 0), (7, 5, 4, 6, 7)),
}


def setup(cube):
    def lay(stops):
        idx, far, side = [], [], []
        for leg, (a, b) in enumerate(zip(stops, stops[1:])):
            i, along = cube.route(a, b)
            across = [k for k in range(3) if k != (4, 2, 1).index(a ^ b)][leg % 2]
            idx.append(i)
            far.append(leg + along)
            side.append((np.abs(cube.xyz[i, across]) - 1.17) / 0.18)
        return (np.concatenate(idx), np.concatenate(far).astype(np.float32),
                np.concatenate(side).astype(np.float32), len(stops) - 1, stops[0])
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "lays": {k: [lay(p) for p in v] for k, v in LAYS.items()},
            "lay": "one", "out": 0.0, "goal": 0.3, "tail": 0.0, "snap": -1.0, "from": 0.0, "age": 0.0, "clack": 0.0,
            "wob": 0.0, "t": 0.0, "count": 0, "nth": 0, "place": 0.0, "word": 0.0, "ticks": 0.0, "scene": 0,
            "quiet": 9.0, "let": False}


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    waited = st["quiet"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.5)
    place = getattr(f.track, "elapsed", None) or 0.0
    if f.discontinuity:
        st.update(lay="one", out=0.0, goal=0.3, tail=0.0, snap=-1.0, age=0.0, clack=0.0, count=0)
        if place < st["place"]:
            st["nth"] = 0
    st["place"] = place
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5 and st["nth"] > 0
    still = s.calm > 6 and not storm
    st["t"] += beats
    st["age"] += beats
    st["quiet"] = 0.0 if h.on else st["quiet"] + beats

    def load(name):
        st.update(lay=name, out=0.0, goal=0.3, tail=0.0, snap=-1.0, age=0.0, let=False)

    if s.drop:
        st["nth"] += 1
        st["count"], st["scene"] = 0, 0
        load("eight" if st["nth"] % 2 else "squares")
        st["out"], st["goal"], st["clack"], st["wob"], st["ticks"] = 0.25, 9.0, 1.0, 1.0, 0.0
        storm = True
    elif storm and ear.beat:
        st["count"] += 1
    longest = st["lays"][st["lay"]][0][3]
    home = st["snap"] < 0 and st["age"] > 0.4

    # Who pulls the tape out, and what makes the catch go
    shout = False
    if storm:
        n = st["count"] % 8
        if ear.beat or s.drop:
            if n == 7:
                shout = True
            elif st["count"] >= 8 and home:
                st["goal"] = longest * (n + 1) / 6
                st["wob"] = max(st["wob"], 0.5)
    else:
        st["goal"] += beats * (0.02 if still else 0.05)
        if h.note:
            st["goal"] += 0.10 if still else 0.24
            st["wob"] = min(1.0, st["wob"] + 0.3)
        # A shout: a word out of a gap once the blade is well out, or no tape left
        shout = home and (h.note and waited > 1.5 and st["out"] > 0.6 * longest or ear.beat and st["out"] > longest - 0.05)
    st["goal"] = min(st["goal"], longest)
    if h.note:
        st["word"] = 1.0
    st["word"] *= np.exp(-beats / 0.8)
    st["wob"] *= np.exp(-beats / 3)
    st["clack"] *= np.exp(-beats / 0.7)

    if shout and st["snap"] < 0 and st["out"] > 0.2:
        st["snap"], st["from"] = 0.0, st["out"]
        st["let"] = storm and st["nth"] > 1 and st["count"] % 16 > 8  # now and then the case lets go instead
    if st["snap"] >= 0:
        st["snap"] += beats / 0.92
        gone = min(1.0, st["snap"]) ** 2
        if st["let"]:
            st["tail"] = st["from"] * gone
        else:
            st["out"] = st["from"] * (1 - gone)
        if st["snap"] >= 1:
            st["clack"] = 1.0
            fresh = storm and s.scene != st["scene"]
            st["scene"] = s.scene
            if storm:
                load({"eight": "squares", "squares": "eight"}.get(st["lay"], "eight") if fresh else st["lay"])
            else:
                load("one" if st["nth"] == 0 or still else {"one": "two"}.get(st["lay"], "one"))
    else:
        st["out"] += (st["goal"] - st["out"]) * (1 - np.exp(-beats / (0.16 if storm else 0.4)))
    st["ticks"] += (float(still) - st["ticks"]) * (1 - np.exp(-beats / 1.5))

    out, tail = float(st["out"]), float(st["tail"])
    power = float(alive * ((0.72 + 0.2 * ear.thump) if storm else 0.5 + 0.2 * st["word"]))
    whip = 1.0 if st["snap"] >= 0 else 0.0
    tips = []
    for k, (idx, far, side, most, corner) in enumerate(st["lays"][st["lay"]]):
        # The case the tape lives in glows a little, and flashes as the hook hits it
        box = cube.corner[corner]
        rgb[box] = c["case"] * float(alive * (0.10 + 0.9 * st["clack"]))
        on = np.flatnonzero((far < out) & (far >= tail))
        if not len(on):
            continue
        i, x, q = idx[on], far[on], side[on]
        # The ticks are printed on the blade, so they travel with the hook
        read = (out - x) * 10
        step = read % 1.0
        tick = step > 0.72
        big = (read % 5) > 4.0
        # The further out, the more it twists: one side of the blade turns out of sight
        sway = np.sin(4.2 * x - 2.6 * st["t"] + 1.7 * k) * (x / max(most, 2)) * float(0.45 + 0.9 * st["wob"] + whip)
        seen = q * sway > -0.30
        blade = seen & ~tick
        dim = 1 - st["ticks"]
        if dim > 0.02:
            rgb[i[blade & ~big]] = c["blade"] * float(power * dim)
            rgb[i[blade & big]] = c["mark"] * float(power * dim)
        if st["ticks"] > 0.02:
            rgb[i[tick]] = c["blade"] * float(0.6 * alive * st["ticks"])
        tips.append(i[(read < 0.65)])
    rgb *= s.light
    # The hook on the end is the voice
    for i in tips:
        rgb[i] = c["hook"] * float(alive * s.hero_light * (0.45 + 0.55 * max(st["word"], h.level * h.shine, whip)))
    np.clip(rgb, 0, 1, out=rgb)
