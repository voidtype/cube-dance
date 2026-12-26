"""A tangram: seven flat pieces in jade, vermilion and cream, cut from one square that fits the front of the
cube exactly. On every beat one piece slides and turns to its next place, so two bars make a new figure: a hat,
a boat, a strutting man, a cat. They never overlap, a dark seam always shows between them, and none is left out.

The kick punches the pieces back into the depth of the cube like thick wooden blocks. The snare flips one over
to its pale side. A breakdown lays the figure out thin and lets it drift. When the weight comes back all seven
spin at once and land in the one tight square.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "La Fong feat. D-Sens (Original Mix)", "artist": "Opiuo", "bpm": 111, "seconds": 379}
SWATCHES = {"jade": "#00c878", "vermilion": "#ff2408", "cream": "#ffe2ac", "ink": "#003c34"}
# The square cut in seven, on a 4 by 4 board, each going round anticlockwise
CUT = (((0, 0), (4, 0), (2, 2)), ((0, 4), (0, 0), (2, 2)), ((4, 4), (2, 4), (4, 2)), ((4, 0), (4, 2), (3, 1)),
       ((3, 1), (4, 2), (3, 3), (2, 2)), ((2, 2), (3, 3), (1, 3)), ((0, 4), (1, 3), (3, 3), (2, 4)))
TONES = ("jade", "vermilion", "cream", "vermilion", "jade", "cream", "vermilion")
# Where each piece's middle goes, and its turn in eighths, on a frame that runs from -1 to 1
FIGURES = (
    # hat: a wide brim along the floor, a crown with a feather
    ((-.62, -.95, 0), (.62, -.95, 2), (0, .98, 5), (-.98, .10, 1), (.98, .80, 1), (.98, .05, 3), (-.80, .85, 0)),
    # boat: a hull, a mast up one side and a pennant
    ((0, -.98, 4), (-.98, .45, 0), (.90, -.72, 0), (-.92, -.80, 5), (.98, .15, 0), (.95, .88, 2), (.05, .98, 0)),
    # strutting man: one leg out, one arm up
    ((-.90, .70, 3), (.95, -.55, 1), (-.80, -.90, 2), (.25, -1., 4), (.10, 1., 1), (-.98, -.15, 6), (.85, .85, 2)),
    # cat: two ears, a back and a long tail
    ((.95, .10, 4), (-.25, -.98, 6), (-.85, .88, 7), (.70, .95, 3), (-.98, -.10, 0), (.02, .98, 4), (.80, -.92, 1)),
)


def setup(cube):
    at = Place(cube)
    normals, offsets, home = [], [], []
    for piece in CUT:
        p = np.array(piece, float) / 2 - 1
        p *= 1.03
        mid = p.mean(axis=0)
        p = p - mid
        way = np.roll(p, -1, axis=0) - p
        out = np.stack((way[:, 1], -way[:, 0]), 1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        if (out * p).sum() < 0:
            out = -out
        normals.append(out.astype(np.float32))
        offsets.append((out * p).sum(axis=1).astype(np.float32))
        home.append((mid[0], mid[1], 0.0))
    figures = np.array(FIGURES, float)
    figures[:, :, 2] *= np.pi / 4
    here = np.flatnonzero(at.z > -0.8)  # the back of the cube stays dark
    return {"hero": Hero("bass", 45, 240), "score": Score(fade=False), "here": here,
            "x": at.x[here].astype(np.float32), "y": at.y[here].astype(np.float32),
            "deep": ((1 - at.z[here]) / 2).astype(np.float32), "corner": at.corner[here],
            "normals": normals, "offsets": offsets, "home": np.array(home), "figures": figures,
            "now": np.array(home), "goal": np.array(home), "tones": None, "figure": 0, "step": 0, "flip": np.zeros(7),
            "flash": np.zeros(7), "punch": 0.0, "spin": 0.0, "quiet": 0.0, "loud": 0.0, "busy": False, "square": 8.0, "turn": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(quiet=0.0, loud=0.0, busy=False, spin=0.0, step=0)
    alive = min(1.0, 3 * f.energy)
    st["busy"] = busy = ear.drive > (0.42 if st["busy"] else 0.55)
    st["quiet"] += beats * (not busy)
    st["loud"] = st["loud"] + beats if busy else 0.0
    drop = st["quiet"] > 8 and busy and (ear.kick or ear.beat)
    if drop or st["loud"] > 6:
        st["quiet"] = 0.0
    calm = min(1.0, st["quiet"] / 6)

    # One piece moves on each beat: seven moves and a rest make a figure
    st["square"] = max(0.0, st["square"] - beats)
    if drop:
        st["spin"], st["square"], st["step"] = 1.0, 8.0, 0
        st["goal"] = st["home"].copy()
        st["goal"][:, 2] = 2 * np.pi * np.round(st["now"][:, 2] / (2 * np.pi))
        st["flash"][:] = 1.0
    elif ear.beat and st["square"] <= 0 and (busy or ear.beats % 2 == 0):
        i = st["step"] % 8
        if i < 7:
            to = st["home"] if st["figure"] % 5 == 4 else st["figures"][st["figure"] % 5]
            old = st["now"][i, 2]
            turn = to[i, 2] + 2 * np.pi * np.round((old - to[i, 2]) / (2 * np.pi))
            st["goal"][i] = (to[i, 0], to[i, 1], turn)
            st["flash"][i] = 1.0
        else:
            st["figure"] += 1
        st["step"] += 1
    st["now"] += (st["goal"] - st["now"]) * (1 - np.exp(-beats / (0.16 if busy else 0.6)))
    st["spin"] = max(0.0, st["spin"] - beats / 4)
    st["flash"] *= np.exp(-beats / 0.6)
    st["flip"] *= np.exp(-beats / 0.8)
    if ear.snap and busy:
        st["turn"] += 1
        st["flip"][[(3 * st["turn"]) % 7, (3 * st["turn"] + 4) % 7]] = 1.0
    st["punch"] = 1.0 if ear.kick or drop else st["punch"] * np.exp(-beats / 0.45)

    # Each piece as a flat shape, looked at from the front and cut right through
    x, y, now = st["x"], st["y"], st["now"]
    spin = st["spin"] ** 2 * 4 * np.pi
    apart = 1 + 0.35 * np.sin(np.pi * st["spin"])
    sway = 0.10 * calm * np.sin(f.t / s.span * np.pi / 8 + np.arange(7))
    wobble = 0.16 * h.level * (1 - calm) * np.where(np.arange(7) % 2, 1, -1) * (st["square"] <= 0)
    gap = np.empty((7, len(x)), np.float32)
    for i in range(7):
        way = spin * (1 if i % 2 else -1)
        a = now[i, 2] + way + sway[i] + wobble[i]
        cs, sn = np.cos(a), np.sin(a)
        n = st["normals"][i] @ np.array([[cs, sn], [-sn, cs]], np.float32)  # turned with the piece
        px, py = now[i, 0] * apart, now[i, 1] * apart
        side = n[:, :1] * x + n[:, 1:] * y - (st["offsets"][i] + n[:, 0] * px + n[:, 1] * py)[:, None].astype(np.float32)
        gap[i] = side.max(axis=0)
    mine = gap.argmin(axis=0)
    two = np.partition(gap, 1, axis=0)
    seam = two[1] - two[0] > 0.07  # never overlapping: a dark cut between neighbours
    thin = 0.05 * calm
    on = (two[0] < 0.015 - thin) & seam

    # How far back each block reaches: thick on the kick, thicker still as the bass opens up
    reach = 0.16 + (0.34 * st["punch"] + 0.22 * h.level) * (1 - calm)
    if st["square"] > 0:
        reach = 0.30 + 0.45 * st["punch"]
    thick = reach + 0.25 * st["flash"][mine]
    deep = st["deep"]
    body = on & (deep < thick)
    lip = body & (deep > thick - 0.07) & (deep > 0.14)

    tone = np.array([c[t] for t in TONES])
    pale = np.clip(st["flip"], 0, 1)[:, None]
    tone = tone + (c["cream"] - tone) * pale
    tone = np.where((np.array(TONES) == "cream")[:, None] & (pale > 0.3), c["jade"], tone)
    power = (0.50 + 0.30 * st["punch"] + 0.45 * st["flash"]) if busy else 0.30 + 0.25 * st["flash"] - 0.08 * calm
    colour = (tone * np.asarray(power)[:, None]).astype(np.float32)
    fade = np.where(deep < 0.14, 1.0, 0.62)
    picture = colour[mine] * (body * fade)[:, None]
    picture += c["cream"] * (lip * (0.25 + 0.45 * st["punch"]))[:, None]
    # The table underneath shows in the holes of the figure, very faintly, while the beat is on
    hole = ~body & (deep < 0.14) & seam
    picture += c["ink"] * (hole * 0.35 * (1 - calm))[:, None]
    rgb[st["here"]] += picture * alive
    rgb *= s.light
