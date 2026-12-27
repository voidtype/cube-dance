"""The line drawing of a cube that can't decide which face is in front. In the quiet parts a pen draws it two
edges at a time, and on the snare the pair swaps depth: solid cream in front, dashed plum behind, the way hidden lines
are drawn. At the drop one whole face claims the front, a thick solid cream square with the opposite one dashed, and
everything else black. Then it's a different face, and another, snapping round like a jammed switch. The second drop
tumbles face over face. After that single corners argue, and it turns into the impossible cube, half of each square in
front. In the last drop the hidden lines win: magenta is solid, cream is dashed, and two opposite faces keep swapping."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Contradictions", "artist": "Alix Perez", "bpm": 172, "seconds": 344}
SWATCHES = {"cream": "#ffd894", "plum": "#a01880", "hot": "#ff20b0", "ink": "#ffffff"}
KNOBS = {"front": Knob(1.0, 0, 1.4), "behind": Knob(1.0, 0, 2.0)}
PADS = {"swap": Pad("fire", "cream")}
# Which face is in front, as (axis, side), and the beats of four bars on which the jammed switch goes over
CLAIMS = ((2, 1), (0, -1), (1, 1), (0, 1), (2, -1), (1, -1), (0, 1), (2, 1), (1, 1), (0, -1), (1, -1))
JAM = (0, 4, 7, 8, 12, 14)
TUMBLE = ((2, 1), (1, 1), (2, -1), (1, -1), (0, 1), (1, 1), (0, -1), (1, -1))


def setup(cube):
    half = float(np.abs(cube.corner_xyz).max())
    xyz = np.asarray(cube.xyz)
    bold, dash, stroke, along, edges = [], [], [], [], []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for a in (-1, 1):
            for b in (-1, 1):
                off = np.linalg.norm(xyz[:, others] - np.array([a, b]) * half, axis=1)
                mine = off < 0.45  # this edge with the corner pieces at its ends
                middle = mine & (np.abs(xyz[:, axis]) < half * 0.6)
                outer = mine & (off < off[middle].min() + 0.04)
                part = np.floor((xyz[:, axis] / half + 1) * 7 + 0.25) % 2 == 0
                bold.append(mine)
                dash.append(outer & part)
                stroke.append(mine & part)
                along.append(np.clip(xyz[:, axis] / half * 0.5 + 0.5, 0, 1))
                signs = {others[0]: a, others[1]: b}
                edges.append((axis, signs))
    # The same edge on the opposite square, for each way of facing
    twin = np.array([[edges.index((x, {k: -v if k == axis else v for k, v in signs.items()})) for x, signs in edges]
                     for axis in range(3)])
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
    pack = lambda masks: np.array(masks, np.float32).T.copy()
    return {"hero": Hero("lead", 330, 700), "score": Score(), "pens": pens, "twin": twin, "bold": pack(bold), "dash": pack(dash),
            "stroke": pack(stroke), "along": pack(along), "side": np.asarray(cube.corner_xyz) > 0, "drawn": 0.0, "front": True,
            "rest": 9.0, "turn": 0, "claim": None, "nib": 0.0, "pulse": 0.0, "last": 0.0}


def chapter(f, s):
    """Which drop this is, and whether it's the last. The deck knows even if the DJ starts in the middle."""
    if f.track and f.track.phrases and f.track.elapsed is not None:
        song = f.track.phrases
        starts = [q.time for i, q in enumerate(song) if q.kind == "chorus" and not (i and song[i - 1].kind == "chorus")]
        n = sum(t < f.track.elapsed + 0.5 for t in starts)
        return max(1, n), n > 1 and n == len(starts)
    return max(1, s.drops), s.drops > 2


def paint(rgb, colour, mask, edges, amount):
    """Some of the twelve edges, through one of the masks."""
    rgb += colour * (np.minimum(mask[:, edges].sum(axis=1), 1.0) * amount)[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(drawn=0.0, rest=9.0, front=True, claim=None)
    alive = min(1.0, 3 * f.energy + 0.12)
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and f.energy > 0.25)
    storm = s.drops > 0 and (s.storm > 0.45 or chorus)
    scene = s.scene % 4 if storm else -1
    part, final = chapter(f, s)
    st["rest"] += beats
    st["pulse"] *= np.exp(-beats / 0.6)
    swap = f.pad["swap"].pressed or ear.snap and st["rest"] > (0.8 if storm else 1.5)
    if swap:
        st["rest"], st["pulse"] = 0.0, 1.0
        st["front"] = not st["front"]
        st["turn"] += 1
    # What's in front is solid cream and what's behind is dashed plum, until the last drop turns that over
    near, far = (c["hot"], c["cream"]) if final and storm else (c["cream"], c["plum"])
    bright = k["front"] * alive * (0.72 + 0.10 * ear.rumble + 0.28 * st["pulse"])
    faint = k["behind"] * alive * 0.70
    face = None

    if scene in (0, 1):
        # --- one face at a time, and it never stays that way ---
        now = max(0, int(s.since))
        if final:
            n = now // 4 if scene == 0 else st["turn"]
            axis = (2, 0, 1)[now // 16 % 3]
            face = axis, 1 if n % 2 == 0 else -1
        elif scene == 1:                      # the snare decides
            axis = (2, 0, 1)[st["turn"] // 2 % 3]
            face = axis, 1 if st["front"] else -1
        elif part % 2 == 0:
            n = now // 2
            face = TUMBLE[n % len(TUMBLE)]
        else:
            n = now // 16 * len(JAM) + sum(now % 16 >= x for x in JAM) - 1
            face = CLAIMS[n % len(CLAIMS)]
        if face != st["claim"]:
            st["claim"], st["pulse"] = face, 1.0
        ring = st["pens"][face[0]]
        this, other = (ring[:4], ring[4:8]) if face[1] > 0 else (ring[4:8], ring[:4])
        paint(rgb, near, st["bold"], [e for e, _ in this], bright * 1.1)
        paint(rgb, far, st["stroke" if final else "dash"], [e for e, _ in other], faint * (0.8 if final else 1.1))
    elif scene == 2:
        # --- only the corners argue, two of four at a time, over one dashed square ---
        axis = (2, 0, 1)[int(s.since) // 16 % 3]
        ring = st["pens"][axis]
        this = ring[4:8] if st["front"] else ring[:4]
        paint(rgb, far, st["dash"], [e for e, _ in this], faint)
        for i, where in enumerate(f.cube.corner):
            at = st["side"][i]
            if at[axis] == st["front"]:
                odd = (int(at.sum()) + st["turn"]) % 2 == 0
                rgb[where] += near * (1.0 if odd else 0.12) * bright * 1.2
        face = axis, -1 if st["front"] else 1
    elif scene == 3:
        # --- the impossible one: two sides of this square are in front, and two of that ---
        ring = [e for e, _ in st["pens"][2]]
        mixed = [ring[0], ring[1], ring[6], ring[7]], [ring[4], ring[5], ring[2], ring[3]]
        a, b = mixed if st["front"] else mixed[::-1]
        paint(rgb, near, st["bold"], a, bright)
        paint(rgb, far, st["dash"], b, faint)
    else:
        # --- the pen: the edge it's on and the one before, in front or behind ---
        st["claim"] = None
        st["drawn"] = (st["drawn"] + beats / 7 * min(1.0, 4 * f.energy)) % 24
        whole, tip_at = int(st["drawn"]), st["drawn"] % 1.0
        pen = st["pens"][(2, 0)[whole // 12]]
        axis = (2, 0)[whole // 12]
        edge, up = pen[whole % 12]
        before = pen[whole % 12 - 1][0] if whole % 12 else None
        hidden = not st["front"]
        if hidden:
            edge = st["twin"][axis][edge]
            before = None if before is None else st["twin"][axis][before]
        colour, mask = (c["hot"] * 0.5 + c["plum"] * 0.7, st["stroke"]) if hidden else (c["cream"], st["bold"])
        path = st["along"][:, edge] if up else 1 - st["along"][:, edge]
        level = alive * (0.55 + 0.25 * st["pulse"])
        rgb += colour * (mask[:, edge] * (path < tip_at) * level)[:, None]
        if before is not None:
            rgb += colour * (mask[:, before] * (1 - 0.5 * tip_at) * level)[:, None]
        rgb *= s.light
        tip = st["bold"][:, edge] * np.clip(1.5 - np.abs(path - tip_at) / 0.05, 0, 1) * (0.5 + 0.5 * h.shine)
        rgb += c["ink"] * (tip * max(alive, 0.3) * s.hero_light)[:, None]
    if storm:
        rgb *= s.light
        # --- the melody goes round the square in front, a side a note ---
        if h.note:
            st["last"] = np.floor(st["last"]) + 1.0
        st["nib"] += (st["last"] - st["nib"]) * (1 - np.exp(-beats / 0.25))
        if face is not None:
            edge, up = st["pens"][face[0]][int(st["nib"]) % 4 + (0 if face[1] > 0 else 4)]
            path = st["along"][:, edge] if up else 1 - st["along"][:, edge]
            tip = st["bold"][:, edge] * np.clip(1.5 - np.abs(path - st["nib"] % 1.0) / 0.09, 0, 1) * h.shine
            rgb += c["ink"] * (tip * 0.8 * alive * s.hero_light)[:, None]
    f.light("swap", c["cream"], 0.2 + 0.8 * st["pulse"])
