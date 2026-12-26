"""The line drawing of a cube that can't decide which face is in front. A pen draws it edge by edge: one square
solid cream, the one behind it dashed plum the way hidden lines are drawn, and four edges between them. On
the snare the two squares swap depth and nothing has moved. A breakdown melts them slowly through each other.
At the drop both squares claim the front at once, in double cream lines, and the four edges between flick back and forth
like a jammed switch. After that the cube changes its mind about which way it faces, trades single corners, and
turns into the impossible one, half of each square in front. In the second drop the switch sticks halfway."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Contradictions", "artist": "Alix Perez", "bpm": 172, "seconds": 344}
SWATCHES = {"cream": "#ffd894", "plum": "#a01880", "ink": "#ffffff"}
KNOBS = {"front": Knob(1.0, 0, 1.4), "behind": Knob(1.0, 0, 2.0)}
PADS = {"swap": Pad("fire", "cream")}
AXES = (2, 0, 1)  # front and back, then left and right, then up and down


def setup(cube):
    half = float(np.abs(cube.corner_xyz).max())
    xyz = np.asarray(cube.xyz)
    bold, thin, dash, along, edges = [], [], [], [], []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for a in (-1, 1):
            for b in (-1, 1):
                off = np.linalg.norm(xyz[:, others] - np.array([a, b]) * half, axis=1)
                mine = off < 0.45  # this edge with the corner pieces at its ends
                middle = mine & (np.abs(xyz[:, axis]) < half * 0.6)
                near = off[middle].min()
                outer = mine & (off < near + 0.04)
                bold.append(outer | middle & (off > off[middle].max() - 0.04))  # a second line inside the first
                thin.append(outer)
                dash.append(outer & (np.floor((xyz[:, axis] / half + 1) * 7 + 0.25) % 2 == 0))
                along.append(np.clip(xyz[:, axis] / half * 0.5 + 0.5, 0, 1))
                signs = {others[0]: a, others[1]: b}
                edges.append((axis, signs))
    # For each way of facing: which edges are the near square, the far one, and the four between
    faces = []
    for axis in range(3):
        near = [i for i, (x, s) in enumerate(edges) if x != axis and s[axis] > 0]
        far = [i for i, (x, s) in enumerate(edges) if x != axis and s[axis] < 0]
        between = [i for i, (x, _) in enumerate(edges) if x == axis]
        faces.append((near, far, between))
    # The pen goes round the near square, round the far one, then joins them up
    spots, pens = np.asarray(cube.corner_xyz), []
    for axis in range(3):
        across, up = [k for k in range(3) if k != axis]
        order = []
        for front in (True, False):
            ring = sorted(np.flatnonzero((spots[:, axis] > 0) == front),
                          key=lambda i: np.arctan2(spots[i][up], spots[i][across]))
            order += [(ring[i], ring[(i + 1) % 4]) for i in range(4)]
        order += [(i, i ^ (4, 2, 1)[axis]) for i in np.flatnonzero(spots[:, axis] > 0)]
        names = []
        for a, b in order:
            along_it = int(np.flatnonzero(spots[a] != spots[b])[0])
            signs = {k: int(np.sign(spots[a][k])) for k in range(3) if k != along_it}
            names.append((edges.index((along_it, signs)), bool(spots[b][along_it] > spots[a][along_it])))
        pens.append(names)
    return {"hero": Hero("lead", 330, 700), "score": Score(), "faces": faces, "pens": pens,
            "bold": np.array(bold, np.float32).T.copy(), "thin": np.array(thin, np.float32).T.copy(),
            "dash": np.array(dash, np.float32).T.copy(), "along": np.array(along, np.float32).T.copy(), "side": np.asarray(cube.corner_xyz) > 0,
            "drawn": 0.0, "face": 0, "front": 1.0, "goal": 1.0, "rest": 9.0, "switch": 1.0, "jam": 0,
            "turn": 0, "nib": 0.0, "melt": 0.0, "pulse": 0.0, "last": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(drawn=12.0 if f.energy > 0.45 else 0.0, face=0, rest=9.0)
    alive = min(1.0, 3 * f.energy + 0.12)
    storm = s.storm > 0.5 and s.drops > 0
    second = s.drops > 1 and s.drops % 2 == 0
    scene = s.scene % 4 if storm else -1
    st["rest"] += beats
    st["pulse"] = 1.0 if ear.snap else st["pulse"] * np.exp(-beats / 0.6)
    if storm:
        st["drawn"] = 12.0
    else:
        st["drawn"] = min(12.0, st["drawn"] + beats / 7 * min(1.0, 4 * f.energy))
    drawn = st["drawn"]
    calm = s.calm > 8 and not storm and drawn >= 12

    # --- the change of mind ---
    swap = ear.snap and st["rest"] > 0.8 and drawn >= 8 and not calm or f.pad["swap"].pressed
    if swap:
        st["rest"] = 0.0
        st["goal"] = 1.0 - st["goal"]
        st["turn"] += 1
        if scene == 1 and st["turn"] % 2 == 0:
            st["face"] = (st["face"] + 1) % 3  # it wasn't even facing this way
    if scene == 0 or not storm:
        st["face"] = 2 if second and storm else 0
    if calm:  # nobody decides, so it drifts
        st["melt"] += beats / 8
        st["front"] += (0.5 + 0.5 * np.cos(np.pi * st["melt"]) - st["front"]) * (1 - np.exp(-beats / 1.0))
    else:
        st["front"] += (st["goal"] - st["front"]) * (1 - np.exp(-beats / 0.07))
    v = float(st["front"])
    near, far, between = st["faces"][AXES[st["face"]]]
    pen = st["pens"][AXES[st["face"]]]
    cream, plum = np.zeros(12, np.float32), np.zeros(12, np.float32)
    front = k["front"] * alive * (0.62 + 0.20 * ear.rumble + 0.28 * st["pulse"])
    behind = k["behind"] * alive * 0.60
    along = st["along"][:, between]  # 1 at the near end
    lines, dashes = st["thin"][:, between], st["dash"][:, between]

    if scene in (0, 2) or scene == 3:
        behind *= 1.2
    if scene == 0:
        # Both in front. The switch between them jams: a stutter that never sits evenly.
        cream[near] = cream[far] = front * 1.15
        step = int(f.audio.beat * 4) % 4 + 4 * (ear.beats % 4)
        st["jam"] = (0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1)[step]
        st["switch"] += (st["jam"] - st["switch"]) * (1 - np.exp(-beats / 0.05))
        if second:  # stuck halfway, and shaking
            reach = np.abs(along - 0.5 - 0.10 * (2 * st["switch"] - 1)) < 0.10 + 0.10 * ear.thump
        else:
            reach = np.where(st["switch"] > 0.5, along > 0.52, along < 0.48)
        wide = st["bold"][:, between]
        rgb += c["cream"] * ((wide * reach).max(axis=1) * front * 1.2)[:, None]
        rgb += c["plum"] * ((dashes * ~reach).max(axis=1) * behind)[:, None]
    elif scene == 2:
        # Only the corners argue. The drawing itself is a faint plum outline.
        plum[:] = behind * 0.8
        axis = AXES[st["face"]]
        for i, where in enumerate(f.cube.corner):
            at = st["side"][i]
            mine = v if at[axis] else 1 - v
            odd = (int(at.sum()) + st["turn"]) % 2 == 0  # two of the four at a time
            rgb[where] += c["cream"] * (mine * (1.0 if odd else 0.12) * front * 1.25)
    elif scene == 3:
        # The impossible one: two sides of this square are in front, and two of that
        mixed = [near[0], near[1], far[2], far[3]], [far[0], far[1], near[2], near[3]]
        cream[mixed[0]], cream[mixed[1]] = front * 1.2 * v, front * 1.2 * (1 - v)
        plum[mixed[0]], plum[mixed[1]] = behind * (1 - v), behind * v
        lean = v * along + (1 - v) * (1 - along)
        lean[:, 1::2] = 1 - lean[:, 1::2]  # and the edges between disagree
        rgb += c["cream"] * ((lines * (lean > 0.55)).max(axis=1) * front)[:, None]
    else:
        # The plain drawing
        cream[near], cream[far] = front * v, front * (1 - v)
        plum[near], plum[far] = behind * (1 - v), behind * v
        if scene < 0:  # held back until the drop
            cream *= 0.62
        if drawn >= 8:
            begun = {edge: min(1.0, max(0.0, drawn - 8 - i)) for i, (edge, _) in enumerate(pen[8:])}
            shown = lines * (along >= 1 - np.array([begun[e] for e in between], np.float32) - 1e-4)
            lean = (v * along + (1 - v) * (1 - along)) * shown
            deep = np.where(lean > 0.5, lean, 0).max(axis=1)
            rgb += c["cream"] * (deep**2 * front * (0.45 if scene < 0 else 0.9))[:, None]
            rgb += c["plum"] * ((shown * dashes).max(axis=1) * (deep == 0) * behind)[:, None]
        if drawn < 8:  # not drawn yet
            for i, (edge, _) in enumerate(pen[:8]):
                if i >= int(drawn):
                    cream[edge] = plum[edge] = 0.0

    if cream.any():
        rgb += c["cream"] * np.minimum(st["bold" if storm else "thin"] @ cream, min(1.0, front * 1.3))[:, None]
    if plum.any():
        rgb += c["plum"] * np.minimum(st["dash"] @ plum, behind)[:, None]
    rgb *= s.light

    # --- the pen ---
    # It draws the cube to begin with. Afterwards the melody goes over the front square again, a side a note.
    if drawn < 12:
        edge, up = pen[int(drawn)]
        far_on = drawn % 1.0
        colour = c["cream"] if drawn < 4 else c["plum"]
        path = st["along"][:, edge] if up else 1 - st["along"][:, edge]
        rgb += colour * (st["thin" if drawn < 4 else "dash"][:, edge] * (path < far_on) * alive * 0.8)[:, None]
        tip = st["thin"][:, edge] * np.clip(1.5 - np.abs(path - far_on) / 0.05, 0, 1)
    else:
        if h.note:
            st["last"] = np.floor(st["last"]) + 1.0
        st["nib"] += (st["last"] - st["nib"]) * (1 - np.exp(-beats / 0.25))
        side = int(st["nib"]) % 4 + (0 if v > 0.5 else 4)
        edge, up = pen[side]
        path = st["along"][:, edge] if up else 1 - st["along"][:, edge]
        tip = st["bold"][:, edge] * np.clip(1.5 - np.abs(path - st["nib"] % 1.0) / 0.09, 0, 1) * h.shine
        if storm:
            tip = tip * 0.8
    rgb += c["ink"] * (tip * max(alive, 0.3) * s.hero_light)[:, None]
    f.light("swap", c["cream"], 0.2 + 0.8 * st["pulse"])
