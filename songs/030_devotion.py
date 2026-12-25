"""A dark chapel. Candles stand along the floor of the cube and the song lights them one at a time.
Above them the four sides are stained glass windows, cut into jewel panes with black lead between, and
every syllable of the voice lights the next pair of panes, up both jambs to the point of the arch, white
hot and then its own colour. The glass keeps glowing, so a window is slowly sung into being.

Ideas: DEVOTION is patience, one pane per breath. The FLAME is the only warm thing, small and low. The
SUN is what the glass was waiting for: coloured light thrown through the frame. The ROSE is the vision.

Breakdown: the candles alone, breathing, under one slow shaft of moonlight. Before the drop they go out
until a single one is left. Drop: fire runs out from that candle and every pane it passes catches,
leaving the sun to throw a pointed window across the cube. Eight bars on, the four windows blaze in turn,
even panes on the kick and odd ones on the snare. The second drop is the rose window: four ruby petals
burst open white hot, four more on the next beat, all wheeling, until the glass breaks and big shards
wander off along the frame. After that the chapel has changed: moonlight turns through it, and what the
voice sings up one window is answered in the window opposite, from the point of the arch down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, turned

API = 1
SONG = {"title": "Devotion (feat. Cameron Hayes)", "artist": "Dimension;Cameron Hayes", "bpm": 174, "seconds": 190}
SWATCHES = {"ruby": "#ff0522", "cobalt": "#0a2cff", "emerald": "#00c853", "amber": "#ff9000",
            "violet": "#8a10ff", "flame": "#ff5a08", "wick": "#ffe2a0", "moon": "#5a7dff"}
KNOBS = {"voice": Knob(1.0, 0, 1.5), "candles": Knob(1.0, 0, 1.5), "glass": Knob(1.0, 0.2, 1.4)}
PADS = {"sun": Pad("hold", "amber"), "rose": Pad("hold", "ruby")}
CUT = 7          # panes along an edge, a whole corner piece is one
STEPS = 9        # pairs of panes from the sill to the point of the arch
JEWELS = ("ruby", "cobalt", "amber", "emerald", "violet")
# Each side of the chapel has its own glass, so you can tell which window is lit
GLASS = np.array([[1, 0, 1, 2], [0, 2, 4, 0], [3, 1, 2, 3], [4, 1, 0, 4]])


def setup(cube):
    at, p = Place(cube), cube.xyz01
    cell = np.clip((p * CUT).astype(int), 0, CUT - 1)
    part = p * CUT - cell
    middle = (cell > 0) & (cell < CUT - 1)      # only the way along an edge is cut into panes
    lead = (middle & ((part < 0.13) | (part > 0.87))).any(axis=1)
    pane = cell @ np.array([1, CUT, CUT * CUT])
    odd = cell.sum(axis=1) % 2
    windows = []
    for axis, side, other in ((2, 1, 0), (0, 1, 2), (2, 0, 0), (0, 0, 2)):
        on = p[:, axis] > 0.86 if side else p[:, axis] < 0.14
        # up both jambs, then in along the top. The sill belongs to the candles.
        in_ = 1 - 2 * np.abs(p[:, other] - 0.5)
        step = np.where(cell[:, 1] == CUT - 1, CUT - 1 + np.minimum(cell[:, other], CUT - 1 - cell[:, other]), cell[:, 1])
        sill = (cell[:, 1] == 0) & (in_ > 0.28)
        idx = np.flatnonzero(on & ~sill)
        windows.append((idx, step[idx] % (STEPS + 1), odd[idx]))
    # Candles: a tall one up each post, two votives on every side of the floor
    candles = []
    for c in cube.corner_xyz[cube.corner_xyz[:, 1] < 0][[3, 0, 1, 2]]:
        away = np.hypot(cube.xyz[:, 0] - c[0], cube.xyz[:, 2] - c[2])
        idx = np.flatnonzero((away < 0.17) & (p[:, 1] < 0.5))
        candles.append((idx, p[idx, 1], np.zeros(len(idx)), 0.30))
    half = float(np.abs(cube.corner_xyz).max())
    for a in (-0.32, 0.32):
        for x, z in ((a, 1), (1, a), (-a, -1), (-1, -a)):
            off = np.linalg.norm(cube.xyz - np.array([x, -1, z]) * half, axis=1)
            idx = np.flatnonzero(off < 0.22)
            candles.append((idx, off[idx] * 0.0 + 0.02, off[idx], 0.12))
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "lead": lead, "clear": (~lead).astype(np.float32),
            "pane": pane, "odd": odd, "windows": windows, "candles": candles, "shards": Walkers(cube, 14),
            "xyz": np.asarray(cube.xyz), "from": np.linalg.norm(cube.xyz - cube.corner_xyz[cube.corner_xyz[:, 1] < 0][3], axis=1) / 2.6,
            "sung": np.zeros((4, STEPS + 1)), "hot": np.zeros((4, STEPS + 1)), "step": 0, "win": 0,
            "even": 0.0, "odds": 0.0, "blaze": 0, "beats": 0.0, "turn": 0.0, "lit": np.zeros(12), "moon": 0.0}


def jewel(c, kinds):
    return np.stack([c[k] for k in JEWELS])[kinds]


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, go = s.ear, dt / s.span
    if f.discontinuity:
        st["sung"][:] = st["hot"][:] = 0
        st["lit"][:] = 0
        st["even"] = st["odds"] = 0.0
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["beats"] += go
    st["turn"] += way * go * (0.35 + 0.65 * s.drive)
    storm, calm = s.storm, 1 - s.drive
    clear = st["clear"]

    # --- the glass in the drop ----------------------------------------------------------
    st["even"] = 1.0 if ear.kick else st["even"] * np.exp(-go / 0.9)
    st["odds"] = 1.0 if ear.snap else st["odds"] * np.exp(-go / 0.9)
    if s.drop:       # what was sung so far is what burns
        st["sung"][:] = st["hot"][:] = 0
        st["even"] = st["odds"] = 1.0
    if ear.beat and ear.beats % 4 == 0 or s.drop:
        st["blaze"] = (st["blaze"] + 1) % 4
    show = (1, 0)[s.scene % 2] if s.drops < 2 else (2, 3, 1)[s.scene % 3]
    if s.drops > 1 and 12 < s.since < 32:  # that chorus may be short, so the glass breaks early
        show = 3
    show = 1 if f.pad["sun"].held else 2 if f.pad["rose"].held else show
    waiting = 1.0 if s.drops else np.clip((storm - 0.4) / 0.3, 0, 1)  # no sun before its time
    big = max(storm * waiting, float(f.pad["sun"].held or f.pad["rose"].held)) * k["glass"]
    if big > 0.02:
        glass = np.zeros_like(rgb)
        beat = max(st["even"], st["odds"])
        if show == 0:    # one window at a time, chequered by kick and snare
            for turn, much in ((0, 1.6), (2, 0.55)):
                w = (st["blaze"] + turn) % 4
                idx, step, odd = st["windows"][w]
                pulse = np.where(odd == 0, st["even"], st["odds"])
                glass[idx] = jewel(c, GLASS[w][step % 4]) * (clear[idx] * much * (0.22 + 0.95 * pulse))[:, None]
        elif show == 1:  # the sun throws a pointed window through the frame
            p = turned(st["xyz"], 0.10 * st["turn"], 0.55 + 0.25 * np.sin(0.07 * st["turn"]), 0.0)
            u, v = p[:, 0], p[:, 1]
            arch = (np.abs(u) < 1.05 * np.sqrt(np.clip((1.45 - v) / 1.3, 0, 1))) & (v > -1.5)
            col, row = np.floor(u / 0.36 + 2).astype(int), np.floor((v + 1.5) / 0.42).astype(int)
            bars = (np.abs(u / 0.36 - np.round(u / 0.36)) > 0.09) & (np.abs((v + 1.5) / 0.42 % 1 - 0.5) < 0.43)
            pulse = np.where((col + row) % 2 == 0, st["even"], st["odds"])
            glass = jewel(c, (2 * row + col + s.scene) % 5) * (arch * bars * (0.42 + 0.95 * pulse))[:, None]
        elif show == 2:  # the rose: eight petals wheeling about a tilted axle
            p = turned(st["xyz"], 0.06 * st["turn"], 0.9, 0.0)
            r, spin = np.hypot(p[:, 0], p[:, 2]), np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)
            outer = r > 1.42
            a = (spin + np.where(outer, -1, 1) * st["turn"] / 48) * 8
            petal, near = np.floor(a).astype(int) % 8, np.abs(a % 1 - 0.5)
            young = max(0.0, 1 - s.since / 4)     # it bursts open wide, then draws in to its leading
            shape = (near < 0.27 + 0.15 * young) & (np.abs(r - 1.42) > 0.05)
            if s.since < 1 and s.drops > 1:       # four petals on the drop, the other four a beat on
                shape &= petal % 2 == 0
            pulse = np.where(petal % 2 == 0, st["even"], st["odds"])
            kind = np.where(outer, np.array([0, 4] * 4)[petal], np.array([2, 1] * 4)[petal])
            glass = jewel(c, kind) * (shape * (0.40 + 1.0 * pulse))[:, None]
            if young > 0 and s.drops > 1:         # white hot along the middle of each petal
                core = shape & (near < 0.05 + 0.20 * young)
                glass += (0.6 * c["ruby"] + c["wick"]) * (core * 1.5 * young)[:, None]
        else:            # the glass breaks, and the pieces wander off
            st["shards"].move(way * go * (0.10 + 0.5 * beat))
            much = st["shards"].light(0.60)
            much = (much > 0.25) * (0.55 + 0.6 * beat)
            glass = much.astype(np.float32) @ jewel(c, np.arange(14) % 5)
            glass *= clear[:, None]
        if s.since < 5 and show != 2:  # fire runs out from the last candle, and what it passes catches
            front = 0.80 + 1.10 * (s.since / 3.5) ** 0.9
            gone = front - st["from"]
            glass *= (gone > 0)[:, None]
            edge = np.clip(gone / 0.05, 0, 1) * np.clip(1.25 - gone / 0.75, 0, 1)
            glass += (c["flame"] + (c["wick"] - c["flame"]) * (edge**3)[:, None]) * (edge * 1.8)[:, None]
        rgb += glass * big

    # --- the moon, in a breakdown ---------------------------------------------------------
    want = alive * max(s.calm > 6, 0.8 * (s.drops > 1 and s.since > 20)) * max(0.0, 1 - 1.6 * storm)
    st["moon"] += (want - st["moon"]) * (1 - np.exp(-go / (5 if want > st["moon"] else 1)))
    if st["moon"] > 0.01:
        p = turned(st["xyz"], 0.9 + 0.09 * st["turn"], 0.0, 0.75)
        shaft = np.clip((0.26 - np.abs(p[:, 0])) / 0.05, 0, 1) * (g.up > 0.2)
        rgb += c["moon"] * (shaft * clear * st["moon"] * (0.32 + 0.12 * np.sin(0.4 * st["beats"])))[:, None]

    # --- a glint along the leading for the snare, while the song is still bare ----------------
    bare = s.drive * (1 - storm) * alive
    if bare > 0.02:
        idx, step, _ = st["windows"][st["win"]]
        rgb[idx] += c["wick"] * (st["lead"][idx] * st["odds"] * bare * 1.0)[:, None]

    rgb *= (1 - 0.45 * h.shine * min(1, k["voice"])) * s.light

    # --- candles: one more every bar, and only one left in the dark before the drop ------------
    many = 12 if s.drops or calm > 0.5 and s.opened > 40 else 1 + s.opened // 4
    st["lit"] += ((np.arange(12) < many) - st["lit"]) * (1 - np.exp(-go / 0.5))
    for i, (idx, y, off, tall) in enumerate(st["candles"]):
        breath = 0.80 + 0.12 * np.sin(1.9 * st["beats"] + 2.4 * i) + 0.08 * np.sin(4.7 * st["beats"] + 5 * i)
        top = tall * breath * (0.75 + 0.45 * ear.thump * s.drive + 0.35 * calm)
        if i < 4:
            body = np.clip((top - y) / 0.03, 0, 1)
            core = np.clip(1 - y / (0.55 * top), 0, 1)
        else:
            body = np.clip((top * 1.4 - off) / 0.03, 0, 1)
            core = np.clip(1 - off / 0.07, 0, 1)
        glow = st["lit"][i] * alive * k["candles"] * breath * (1 - 0.75 * storm)
        glow *= max(s.light, 0.9 * s.hero_light) if i == 0 else s.light
        rgb[idx] += (c["flame"] * 0.75 + (c["wick"] - c["flame"] * 0.75) * core[:, None]) * (body * glow)[:, None]

    # --- the voice: each syllable lights the next pair of panes ------------------------------
    if h.note:
        w, n = st["win"], st["step"]
        st["sung"][w, n] = st["hot"][w, n] = 1.0
        st["step"] += 1
        if st["step"] > STEPS:
            st["step"], st["win"] = 0, (w + 1) % 4
            st["sung"][st["win"]] = 0
    last = (st["step"] - 1) % (STEPS + 1)
    fresh = st["win"] if st["step"] else (st["win"] - 1) % 4
    fade = np.exp(-go / 0.7)
    held = st["hot"][fresh, last]
    st["hot"] *= fade
    if h.on:
        st["hot"][fresh, last] = max(held * np.exp(-go / 6), st["hot"][fresh, last])
    st["sung"][np.arange(4) != fresh] *= np.exp(-go / 4)  # an old window goes dark behind the new one
    st["sung"] *= np.exp(-go / (7 if storm < 0.5 else 0.7))
    for w, (idx, step, _) in enumerate(st["windows"]):
        if st["sung"][w].max() < 0.05:
            continue
        hot, stay = st["hot"][w][step], st["sung"][w][step]
        tone = jewel(c, GLASS[w][step % 4])
        light = tone * (stay * 0.55 * alive)[:, None] + (0.35 * tone + 0.75 * c["wick"]) * (hot * 1.2)[:, None]
        light *= (clear[idx] * k["voice"] * s.hero_light)[:, None]
        rgb[idx] = np.maximum(rgb[idx], light)
        if s.drops > 1 and s.since > 20:   # the window across the chapel answers, upside down, by moonlight
            idx, step, _ = st["windows"][(w + 2) % 4]
            step = STEPS - step
            much = np.maximum(0.40 * alive * st["sung"][w][step], 1.1 * st["hot"][w][step])
            tone = np.where((step % 2 == 0)[:, None], c["moon"], c["violet"])
            rgb[idx] = np.maximum(rgb[idx], tone * (much * clear[idx] * k["voice"] * s.hero_light)[:, None])
    f.light("sun", c["amber"], 0.3 + 0.7 * storm)
    f.light("rose", c["ruby"], 0.3 + 0.7 * storm)
