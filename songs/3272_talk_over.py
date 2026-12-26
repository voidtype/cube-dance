"""Two people who used to take it in turns. The left front post talks in peach and the right one in petrol blue:
every syllable is a block that leaves the post, turns the corner and heads for the middle of the front, where the
two of them grind up a grubby mauve. In the quiet one waits for the other; once the beat's on they both go at once.
The drop is a finger on the mute. Both go flat, two hard thin lines, and the bassline has the room to itself:
a big shiny orange slab that struts a step for every note and stamps on every kick."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No More Conversations (Mylo Remix)", "artist": "Freeform Five/Mylo", "bpm": 126.99, "seconds": 430}
SWATCHES = {"peach": "#ff7a6a", "petrol": "#0090b8", "mauve": "#8a4a86", "orange": "#ff5a00", "shine": "#fff0c8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    post, front = (np.abs(x) > 0.75) & (np.abs(z) > 0.75), z > 0.75
    # How far a word has gone: up or down the post, round the corner, then to the middle or away down the side
    gone = np.where(post & front, np.abs(y), np.where(front, 2 - np.abs(x), np.where(np.abs(x) > 0.75, 2 - z, 9.0)))
    gone = np.where(post & ~front, 9.0, gone).astype(np.float32)
    thin = np.zeros(cube.n, bool)  # one strip on each front post
    for sign in (-1, 1):
        best = [p for p in cube.runs if (post & front & ~at.corner & (np.sign(x) == sign))[p].all()]
        if best:
            thin[max(best, key=lambda p: cube.xyz[p, 2].mean() - 0.1 * abs(cube.xyz[p, 0]).mean())] = True
    return {"voice": Hero("voice", 280, 1400), "bass": Hero("bass", 45, 240), "score": Score(),
            "x": x, "y": y, "z": z, "gone": gone, "left": x < 0, "front": front, "thin": thin,
            "low": y < -0.75, "high": y > 0.75, "around": at.around, "post": at.post, "corner": at.corner,
            "words": [], "last": 9.0, "turn": 0, "pile": 0.0, "grind": 0.0,
            "to": 0.0, "slab": 0.0, "way": 1, "stamp": 0.0, "clap": 0.0, "glint": 0.0, "gap": 9.0, "mute": 0.0}


def render(f, rgb):
    st, c, talk, bass = f.state, f.colour, f.state["voice"], f.state["bass"]
    s = st["score"].follow(f, talk)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["words"].clear()
        st.update(pile=0.0, mute=0.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm > 0.6
    squeeze = float(np.clip(1 - s.togo / 8, 0, 1))
    x, y, z, gone, left = st["x"], st["y"], st["z"], st["gone"], st["left"]
    st["last"] += beats
    st["gap"] += beats
    st["grind"] += beats
    st["glint"] += beats / 4
    st["stamp"] *= np.exp(-beats / 0.35)
    st["clap"] *= np.exp(-beats / 0.4)
    st["pile"] *= np.exp(-beats / 3)
    st["mute"] += (storm - st["mute"]) * (1 - np.exp(-beats / 0.15))
    if s.drop:
        st["words"].clear()
        st.update(pile=0.0, stamp=1.0, to=0.0, slab=0.0)
    if ear.beat:
        st["stamp"] = 1.0
        if ear.beats % 4 == 0:
            st["turn"] ^= 1
    if ear.snap:
        st["clap"] = 1.0
    scene = (s.scene + s.drops - 1) % 4

    # --- the talking -----------------------------------------------------------------
    chat = not storm or scene == 3 and s.since > 8
    said = talk.note or ear.beat or ear.snap and drive > 0.4
    if chat and said and st["last"] > 0.42 and squeeze < 0.7:
        st["last"] = 0.0
        both = drive > 0.4
        for side in (0, 1):
            if both or side == st["turn"]:
                st["words"].append([0.0, float(f.cube.rng.uniform(0.18, 0.5 if both else 0.34)), side])
        st["words"] = st["words"][-12:]
    for w in st["words"]:
        w[0] += beats * (0.8 if drive > 0.4 else 0.5)
        lit = (gone < w[0]) & (gone > w[0] - w[1]) & (left == (w[2] == 0))
        fade = min(1.0, max(0.0, 3.1 - w[0])) * (0.5 if storm else 1.0)
        rgb[lit] = c["peach" if w[2] == 0 else "petrol"] * (fade * (0.7 + 0.3 * talk.level))
        if 2.0 < w[0] < 2.0 + 0.9 * beats:
            st["pile"] = min(1.0, st["pile"] + 0.14)
    st["words"] = [w for w in st["words"] if w[0] < 3.1]
    if st["pile"] > 0.03:  # where they meet
        teeth = np.sin(26 * np.abs(x) - 9 * st["grind"]) > -0.3
        heap = st["front"] & (np.abs(x) < 0.55 * st["pile"]) & teeth
        rgb[heap] = c["mauve"] * (0.6 + 0.4 * ear.rumble)
    if not storm:
        # each mouth, open as wide as it's loud
        mouth = st["front"] & (np.abs(x) > 0.75) & (np.abs(y) < 0.08 + 0.32 * talk.level)
        mine = np.where(left, st["turn"] == 0, st["turn"] == 1) | (drive > 0.4)
        rgb += np.where(left[:, None], c["peach"], c["petrol"]) * (mouth * np.where(mine, 0.9, 0.2))[:, None]
        # somebody's foot under the table
        foot = st["front"] & st["low"] & (np.abs(x) < 0.12 + 0.12 * st["stamp"])
        rgb[foot] = c["orange"] * (0.25 + 0.75 * st["stamp"] * drive)

    # --- the bassline has the room ---------------------------------------------------------
    if st["mute"] > 0.02:
        if bass.note and st["gap"] > 0.45 or ear.beat and st["gap"] > 0.95:
            st["gap"] = 0.0
            st["to"] += 0.4 * st["way"]
            if abs(st["to"]) > 0.55 and scene != 1:
                st["way"] = -int(np.sign(st["to"]))
        if scene != 1:
            st["to"] = float(np.clip(st["to"], -0.6, 0.6))
        st["slab"] += (st["to"] - st["slab"]) * (1 - np.exp(-beats / 0.10))
        here, stamp = st["slab"], st["stamp"]
        long, tall = 0.66 + 0.16 * stamp, 0.0 + 0.5 * bass.level - 0.3 * stamp
        if scene == 1:    # right round the floor, with another one opposite
            off = np.abs((st["around"] - 0.25 - here / 4) * 2 % 1.0 - 0.5) * 2
            block = (1 - off < 0.56 + 0.1 * stamp) & (y < tall)
        elif scene == 2:  # one on the floor, one on the ceiling, passing
            block = (np.abs(x - here) < long) & (y < tall) | (np.abs(x + here) < long) & (y > -tall)
        else:
            block = (np.abs(x - here) < long) & (y < tall)
        if scene != 2:    # the polish on the ceiling throws it back
            back = st["high"] & (np.abs(x - here) < long * 0.8) & st["front"]
            rgb += c["orange"] * (back * 0.55 * st["mute"])[:, None]
        rgb[block] = c["orange"] * ((0.75 + 0.25 * stamp) * st["mute"])
        streak = block & (np.abs((x + 0.35 * z - here * 0.4 - 2 * st["glint"]) % 1.6 - 0.8) < 0.09)
        rgb[streak] = c["shine"] * st["mute"]
        # two flat lines, looking at their plates
        flat = np.where(left[:, None], c["peach"], c["petrol"])
        rgb += flat * (st["thin"] & ~block)[:, None] * (0.85 * st["mute"])
        plate = st["corner"] & st["high"] & st["front"]
        rgb += flat * (plate * st["clap"] * 0.9 * st["mute"])[:, None]

    rgb *= alive * (1 - 0.5 * squeeze) * s.light
    np.clip(rgb, 0, 1, out=rgb)
