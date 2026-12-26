"""An anglerfish in black water. A thin stalk runs along one top edge and bends down a post, and on
its end hangs one soft peach lamp: it bobs with the bass and swells on every clear note, and each note
runs down the stalk as a bead. A timid silver dot creeps over the floor and up the post towards it,
a step on every snare, and bolts home at the end of the phrase. Teeth are only ever seen where the lamp
happens to shine on them, first a few by the corner.
The drop lights what was behind the lamp all along: rows of bone teeth on a top and a bottom edge, with
long needles down the two posts between them, and on every snare they shut, the needles sliding past
each other. The second drop has a second mouth facing the first, and they bite in turn.
But the drums are loud long before that, so the jaws always work while they play: the snare shuts them, each kick sends
a ring of the lamp's own light out through the water, and the bass makes the gums glow and the black water stream by."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tempted", "artist": "Break", "bpm": 172.0, "seconds": 133}
SWATCHES = {"lamp": "#ff8a45", "silver": "#c4dcff", "bone": "#ffeccb", "gum": "#a00a26", "stalk": "#0c6a78"}
KNOBS = {"lamp": Knob(1.0, 0.3, 1.5), "teeth": Knob(1.0, 0.0, 1.3)}
PADS = {"bite": Pad("fire", "bone"), "swim on": Pad("fire", "lamp")}
AXIS = (4, 2, 1)
# Where the lamp hangs and where its stalk starts: always on the front top edge, from one end or the other
TOPS, BROWS = (7, 3, 7, 3), (3, 7, 3, 7)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    big = np.abs(p) > 0.95
    # Needles on the posts: the upper ones on half of the strips, the lower ones on the rest, so they pass
    post = big[:, 0] & big[:, 2]
    outer = np.minimum(np.abs(x), np.abs(z)) > 1.2
    down = np.clip((1.35 - y) / 2.7, 0, 1)
    depth = np.where(y > 0, 1.35 - y, 1.35 + y) / 0.38  # 0 at the gum and 1 at the point
    rail = depth < 1.05
    faces = []
    for k in range(4):  # +x, +z, -x, -z
        a, b, way = ((0, 2, 1), (2, 0, 1), (0, 2, -1), (2, 0, -1))[k]
        idx = np.flatnonzero(p[:, a] * way > 0.95)
        s, up = p[idx, b], y[idx] > 0
        at = np.abs((s / 0.45 + np.where(up, 0.0, 0.5)) % 1.0 - 0.5) * 2
        tooth = np.clip(((1.02 - 0.86 * depth[idx]) - at) * 6, 0, 1) * rail[idx]
        gum = (depth[idx] < 0.3) * rail[idx] * (at > 0.9 - 0.8 * depth[idx])
        needle = post[idx] & ~rail[idx]
        faces.append((idx, tooth.astype(np.float32), gum.astype(np.float32), needle, outer[idx], down[idx].astype(np.float32)))
    side = np.flatnonzero(big[:, 0] & big[:, 1] & (np.abs(z) < 0.95))
    return {"side": side, "stream": z[side] + 0.3 * np.sign(y[side]), "side_lane": Place(cube).lane[side], "rings": [], "bass": 0.0, "flow": 0.0,
            "hero": Hero("voice", 300, 900), "score": Score(), "at": Place(cube), "p": p, "faces": faces,
            "outer": np.sort(np.abs(p), axis=1)[:, 1] > 1.2,
            "home": 0, "lamp": np.array([1.2, 0.8, 1.2]), "bob": 0.0, "swell": 0.0, "beads": [], "q": 0.3, "shy": 0.0,
            "shut": np.zeros(2), "turn": 0, "seen": 0.0, "beat": 0.0, "trail": [], "bold": 0.16}


def _near(p, at):
    d = p - np.asarray(at, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def render(f, rgb):
    st, c, p = f.state, f.colour, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda n: 1 - np.exp(-beats / n)
    if f.discontinuity:
        st["beads"], st["trail"], st["q"], st["shy"] = [], [], 0.3, 0.0
        st["shut"][:] = 0
        st["rings"] = []
    storm = s.storm if s.since < 900 else 0.0
    old = st["beat"]
    st["beat"] += beats

    # --- the lamp swims on to the next corner every eight bars -----------------------------
    if int(old // 32) != int(st["beat"] // 32) or f.pad["swim on"].pressed:
        st["home"] = (st["home"] + 1) % 4
        st["q"], st["shy"] = min(st["q"], 0.4), 1.0
    if s.drop:
        st["shut"][:] = 1.0
        st["q"], st["trail"] = 0.0, []
    corner = np.asarray(f.cube.corner_xyz[TOPS[st["home"]]])
    brow = np.asarray(f.cube.corner_xyz[BROWS[st["home"]]])
    st["bob"] += (ear.thump - st["bob"]) * ease(0.35)
    sway = np.sin(st["beat"] * np.pi / 8)
    want = np.array([corner[0] * 0.92, 0.55 + 0.28 * sway - 0.24 * st["bob"], corner[2] * 0.92])
    st["lamp"] += (want - st["lamp"]) * ease(1.6)
    lamp = st["lamp"]
    if h.note:
        st["swell"] = 1.0
        st["beads"] = st["beads"][-4:] + [0.0]
    st["swell"] *= np.exp(-beats / 0.6)
    glow = 0.62 + 0.25 * h.level + 0.35 * st["swell"]
    d = _near(p, lamp)
    shine = np.exp(-np.square(d / (0.50 + 0.20 * st["swell"]))) * glow

    # --- teeth: a glimpse in the lamplight, a few more once the beat is there, all at the drop ---
    if ear.snap or f.pad["bite"].pressed:
        st["turn"] += 1
        if s.drops >= 2 and storm > 0.5:
            st["shut"][st["turn"] % 2] = 1.0
        else:
            st["shut"][:] = 1.0
    st["shut"] *= np.exp(-beats / 0.75)
    # The light finds more of them with every bar of beat
    st["bold"] = 0.16 if s.calm > 8 else min(0.55, st["bold"] + 0.017 * beats * (s.drive > 0.6))
    st["seen"] += (max(st["bold"] * (s.drive > 0.6), 1.0 * (storm > 0.55)) - st["seen"]) * (1.0 if s.drop else ease(1.5))
    seen = st["seen"]
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / (0.06 if ear.rumble > st["bass"] else 0.25)))
    go = s.drive * min(1.0, 3 * f.energy)
    # The front one always. The one behind is only there while the drums are: in the second drop as bright as the first
    mouths = [1] + ([3] if go > 0.25 else [])
    hush = 1 - 0.25 * h.shine
    for m, k in enumerate(mouths):
        idx, tooth, gum, needle, outer, down = st["faces"][k]
        much = s.light if m == 0 else s.light * go * (1.0 if s.drops >= 2 and storm > 0.5 else 0.8 if storm > 0.5 else 0.6 * seen)
        shut = float(st["shut"][m % 2])
        if m:  # that one is only seen as it bites
            much *= min(1.0, 0.10 + 1.5 * shut)
        reach = np.clip((0.35 + 3.3 * seen - d[idx]) * 5, 0, 1) if m == 0 and seen < 0.95 else 1.0
        light = np.clip(shine[idx] * 0.75, 0, 0.6) + min(1.0, 0.35 + seen) * (seen > 0.03) * reach * (0.24 + 0.90 * shut) * much * hush
        rgb[idx] += c["bone"] * (tooth * light * f.knob["teeth"])[:, None]
        rgb[idx] += c["gum"] * (gum * reach * (0.55 * seen + 1.0 * st["bass"] * go) * much)[:, None]
        if seen > 0.05:
            long = 0.20 + (0.18 + 0.34 * min(1.0, seen * 1.2)) * shut
            way = np.where(outer, down, 1 - down)
            tip = np.clip((long - way) * 26, 0, 1) * needle * (0.35 + 0.65 * np.clip(way / max(long, 0.1), 0, 1) ** 2)
            rgb[idx] += c["bone"] * (tip * reach * min(1.0, 0.35 + seen) * (0.4 + 0.75 * shut) * much * f.knob["teeth"])[:, None]

    # --- the water: it streams by as fast as the bass is loud, and each kick rings out of the lamp ---
    if go > 0.1:
        st["flow"] += beats * (0.35 + 0.35 * storm)
        i = st["side"]
        streak = (st["stream"] - st["flow"] + st["side_lane"]) % 0.9 < 0.12 + 0.5 * st["bass"]
        rgb[i] += c["stalk"] * (streak * (0.35 + 0.8 * st["bass"]) * go * s.light)[:, None]
        if ear.kick:
            st["rings"] = st["rings"][-1:] + [[0.0, d]]
        for a, far in st["rings"]:
            behind = 0.45 + 2.3 * a - far
            ring = np.clip(behind * 13, 0, 1) * np.clip(1 - behind / 0.42, 0, 1) * np.clip(1.6 - a, 0, 1)
            on = np.flatnonzero(ring)
            rgb[on] += c["lamp"] * (ring[on] * (0.70 + 0.25 * storm) * go * s.light)[:, None]
    st["rings"] = [[a + beats, far] for a, far in st["rings"] if a < 1.6]

    # --- the timid silver dot ------------------------------------------------------------
    if st["shy"] > 0.02:  # bolts home
        st["q"] += (0.15 - st["q"]) * ease(0.7)
        st["shy"] *= np.exp(-beats / 0.8)
    else:
        st["shy"] = 0.0
        goal = 0.3 + 2.15 * (st["beat"] % 32) / 29
        if ear.snap or f.energy < 0.05 or ear.kick and s.drive < 0.5:
            st["q_to"] = goal
        st["q"] += (st.get("q_to", goal) - st["q"]) * ease(0.35)
        if st["beat"] % 32 > 29.5:
            st["shy"] = 1.0
    here = TOPS[st["home"]] & 5
    stops = [here ^ 5, here ^ 1, here, here | 2]
    q = float(np.clip(st["q"], 0, 2.6))
    a = min(int(q), 2)
    dot = np.asarray(f.cube.corner_xyz[stops[a]]) * (1 - (q - a)) + np.asarray(f.cube.corner_xyz[stops[a + 1]]) * (q - a)
    st["trail"] = (st["trail"] + [dot])[-14:]
    ghost = _near(p, st["trail"][0])
    body = _near(p, dot)
    timid = (1 - 0.75 * storm) * s.light
    idx = np.flatnonzero((body < 0.3) | (ghost < 0.24))
    spot = np.clip(1.8 - ghost[idx] / 0.13, 0, 1) * 0.3 + np.clip(2.4 - body[idx] / 0.125, 0, 1) * (0.9 + 0.3 * ear.crack)
    rgb[idx] += c["silver"] * (spot * timid)[:, None]
    f.light("bite", c["bone"], 0.2 + 0.8 * float(st["shut"].max()))

    # --- the stalk, its beads, and the lamp on top ------------------------------------------
    axis = int(np.argmax(np.abs(corner - brow)))
    along = (p[:, axis] - brow[axis]) / (corner[axis] - brow[axis])
    other = 2 - axis
    edge = st["outer"] & (p[:, other] * corner[other] > 0)
    top = edge & (p[:, 1] > 1.2)
    hang = st["outer"] & (p[:, axis] * corner[axis] > 1.2) & (p[:, other] * corner[other] > 1.2) & (p[:, 1] > lamp[1])
    way = np.where(hang & ~top, 1 + (1.3 - p[:, 1]) / 2.6, along)
    line = (top | hang).astype(np.float32)
    lit = 0.5 + 0.2 * h.level
    beads = np.zeros(len(p), np.float32)
    for i, b in enumerate(st["beads"]):
        st["beads"][i] = b + beats * 1.1
        beads += np.clip(1.5 - np.abs(way - b) * 16, 0, 1) * (b < 1.3)
    st["beads"] = [b for b in st["beads"] if b < 1.4]
    light = f.knob["lamp"] * s.hero_light
    idx = np.flatnonzero(line)
    rgb[idx] += (c["stalk"] * lit + c["lamp"] * beads[idx, None]) * light
    idx = np.flatnonzero(d < 1.0)
    core = np.clip((0.36 + 0.12 * st["swell"] - d[idx]) * 9, 0, 1)
    rgb[idx] *= (1 - 0.95 * core * light)[:, None]
    rgb[idx] += c["lamp"] * ((core * (0.72 + 0.28 * st["swell"]) + 0.22 * shine[idx]) * light)[:, None]
