"""A Regency ballroom by candlelight. Two dancers, one in claret and gold and one in pearl silk, glide
slow figure-eights along the frame with ribbons behind them, and touch hands where they cross. Every note
of the tune lights candles round the ceiling, with their reflection in the polished floor.

Bow: at the end of each phrase the room dims and two tall sheets, one for each partner, fold towards
each other from the floor and rise again. Breakdown: only the dancers and the last warm candles.
Drop: the chandelier falls from the ceiling to the floor, and the two gowns open: a pair of skirts, seen only
where the frame cuts their pleated hems, turning about each other and flaring on the snare. Later the
set lines up as two rows of pilasters that advance and retire, then a quadrille of four.
Second drop: the candles are blown out to moonlit blue, and the gowns are shadows cut from lit columns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "Mr Majestic", "artist": "Calibre;High Contrast", "bpm": 173, "seconds": 321}
SWATCHES = {"flame": "#FFE0A0", "gold": "#FF9614", "wax": "#8A3602", "claret": "#C00828",
            "pearl": "#B4D2FF", "moon": "#1E46C8"}
KNOBS = {"candles": Knob(1.0, 0.0, 1.5), "ribbon": Knob(1.7, 0.5, 3.5), "gowns": Knob(1.0, 0.0, 1.5)}
PADS = {"bow": Pad("fire", "claret"), "twirl": Pad("fire", "pearl")}

EIGHT = (0, 4, 5, 1, 0, 2, 6, 4)  # once round the floor, once round a wall, through the same corner
ROUND = 24                        # candles round the ceiling


def setup(cube):
    at = Place(cube)
    p = cube.xyz / 1.3
    # Distance round the square, 0-4, so candles are evenly spaced along each rail
    x, z = p[:, 0], p[:, 2]
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 3, 1))
    along = np.choose(side, [(1 - x) / 2, (1 - z) / 2, (1 + x) / 2, (1 + z) / 2])
    lap = (side + np.clip(along, 0, 0.999)) * ROUND / 4
    return {"hero": Hero("voice", 330, 1150), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "candle": lap.astype(int) % ROUND, "wick": np.abs(lap % 1 - 0.5) * 2,
            "ceiling": np.flatnonzero((p[:, 1] > 0.86)), "floor": np.flatnonzero(p[:, 1] < -0.86),
            "lit": np.zeros(ROUND), "hot": np.zeros(ROUND), "place": 0, "walk": 0.0, "turn": 0.0,
            "bow": 9.0, "scene": 0, "flare": 0.0, "row": 0.0}


def dancer(f, rgb, walk, flip, body, silk, length, gain):
    """One partner: a solid body and a satin ribbon, on the figure-eight seen in a mirror (flip)."""
    step = walk % 1
    head = np.floor(walk) + step * step * (3 - 2 * step)  # glide, then settle at the corner
    for back in range(int(length) + 2):
        leg = int(np.floor(head)) - back
        idx, along = f.cube.route(EIGHT[leg % 8] ^ flip, EIGHT[(leg + 1) % 8] ^ flip)
        gone = head - leg - along
        torso = (gone > -0.03) & (gone < 0.17 * f.size)
        tail = np.clip(1 - gone / length, 0, 1) * (gone >= 0.17)
        satin = 0.25 + 0.75 * ((gone * 7) % 1 < 0.55)
        rgb[idx] = np.maximum(rgb[idx], gain * (torso[:, None] * body * 1.2 + (tail**1.3 * satin)[:, None] * silk))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["lit"][:] = st["hot"][:] = 0
        st["bow"], st["scene"] = 9.0, s.scene
    second = s.drops >= 2
    busy = s.drive
    storm = max(s.storm, 0.85 * busy if busy > 0.7 and s.opened > 48 else 0.0)  # the beat fills the room in a verse too
    scene = s.scene % 4 if storm > 0.6 else -1
    if not s.drops and scene >= 0:
        scene = 1 + s.scene % 2  # the lines and the quadrille first. The gowns wait for the drop
    way = -1 if f.reverse else 1

    # The bow, six beats long, at the end of a phrase
    if f.pad["bow"].pressed or (s.scene != st["scene"] and s.since > 8 and f.energy > 0.05):
        st["bow"] = 0.0
    st["scene"] = s.scene
    st["bow"] = 9.0 if s.drop else st["bow"] + beats
    lean = np.sin(np.pi * np.clip(st["bow"] / 6, 0, 1))
    polite = float(np.clip(lean * 2.5, 0, 1))

    if ear.snap and busy > 0.5 or f.pad["twirl"].pressed:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.8)
    st["turn"] += way * beats * (0.10 + 0.25 * st["flare"])
    st["walk"] += beats / (2.0 if storm > 0.6 else 4.0) * (1 - 0.85 * polite)
    walk = st["walk"]

    man, lady = (c["moon"], c["pearl"]) if second and storm > 0.5 else (c["claret"], c["pearl"])
    warm = c["moon"] if second and storm > 0.5 else c["gold"]

    # --- the figures of the drop -----------------------------------------------------------
    show = storm * k["gowns"] * (1 - polite)
    if show > 0.05 and scene in (0, 3):
        a = st["turn"] * 0.9
        for i, tint in enumerate((c["gold"], c["pearl"] if not second else c["claret"])):
            turn = a + np.pi * i
            to = (0.75 * np.cos(turn), 1.5, 0.75 * np.sin(turn))
            p = turned(st["xyz"], at=to)
            p[:, 1] *= -1  # the waist is up high and the skirt opens to the floor
            d = cone(p, 0.42 + 0.28 * st["flare"])
            fold = np.sin(9 * np.arctan2(p[:, 2], p[:, 0]) + 6 * st["turn"]) > -0.1
            if second:  # a shadow in the shape of a gown, in a room of lit columns
                column = (g.post & (g.x * g.z * (1 - 2 * i) > 0)) * (0.35 + 0.4 * ear.thump)
                rgb += (column * (1 - inside(d, 0.03)) * show)[:, None] * c["moon"]
                rgb += (skin(d, 0.13) * show * 1.1)[:, None] * tint
            else:
                rgb += (np.maximum(skin(d, 0.17), 0.55 * inside(d) * fold) * show)[:, None] * tint
    elif show > 0.05 and scene == 1:  # two lines advance and retire
        st["row"] += beats / 8
        reach = 0.95 * np.cos(np.pi * st["row"])
        for i, tint in enumerate((man, lady)):
            line = np.abs(g.x - (1 - 2 * i) * reach) < 0.10 + 0.05 * ear.thump
            gate = (g.up * 6 + 2 * i * 0.5) % 1 < 0.62
            rgb += (line * gate * show)[:, None] * tint * 1.1

    # --- the dancers ----------------------------------------------------------------------
    seen = float(np.clip(f.energy * 5, 0.35, 1)) * (0.75 if storm > 0.6 else 1.0)
    length = k["ribbon"] * (1.25 if busy < 0.5 else 0.8)
    dancer(f, rgb, walk, 0, c["gold"], man, length, seen)
    dancer(f, rgb, walk, 4, c["flame"] if second else c["pearl"], lady * 0.8, length, seen)
    if scene == 2:  # the quadrille
        dancer(f, rgb, walk + 4, 3, c["gold"], man, length, seen)
        dancer(f, rgb, walk + 4, 7, c["pearl"], lady * 0.8, length, seen)
    # They touch hands in the middle of the rails that both are crossing
    leg = int(np.floor(walk)) % 8
    if EIGHT[leg] ^ EIGHT[(leg + 1) % 8] == 4:
        idx, along = f.cube.route(EIGHT[leg], EIGHT[(leg + 1) % 8])
        touch = np.clip(1 - abs(walk % 1 - 0.5) * 5, 0, 1)
        rgb[idx] += (touch * (np.abs(along - 0.5) < 0.05 + 0.15 * touch))[:, None] * c["flame"]

    # --- the bow --------------------------------------------------------------------------
    if polite > 0.01:
        rgb *= 1 - 0.85 * polite
        tip = 1.15 * lean
        for i, tint in enumerate((c["gold"], c["pearl"])):
            hinge = 1.0 - 2 * i
            deep = (g.z - hinge) * -hinge  # metres in from this partner's own wall
            off = deep * np.cos(tip) - (g.y + 1) * np.sin(tip)
            rgb += (np.clip(2 - np.abs(off) / 0.07, 0, 1) * polite * (0.35 + 0.65 * f.energy))[:, None] * tint

    # --- the chandelier comes down --------------------------------------------------------
    if s.since < 5:
        fall = min(1.0, (s.since / 2) ** 2)
        high = 1 - 2 * fall
        gem = st["wick"] < 0.62
        rgb *= min(1.0, 0.15 + s.since / 4)
        if s.since < 2.1:
            rgb += ((np.abs(g.y - high) < 0.16) * np.where(g.post, 1.0, gem))[:, None] * c["flame"]
            chain = g.post & (g.y > high) & ((g.y * 6) % 1 < 0.5)
            rgb += (chain * 0.7)[:, None] * warm
        else:  # it lands, and the crystals bounce up the posts
            up = np.abs(np.sin((s.since - 2) * np.pi / 1.5)) * (5 - s.since) / 3 * 1.3
            bead = np.abs(g.y + 1 - up * (0.5 + 0.8 * g.lane)) < 0.09
            rgb += (bead * (5 - s.since) / 3)[:, None] * c["flame"]

    # Everything makes way for the tune
    rgb *= (1 - 0.35 * h.shine * min(1.0, k["candles"])) * s.light

    # --- the candles: the tune ------------------------------------------------------------
    lit, hot = st["lit"], st["hot"]
    lit *= np.exp(-beats / (3.0 if busy < 0.5 else 1.6))
    hot *= np.exp(-beats / 0.6)
    if h.note:  # one on each wall, stepping on by a wide or a narrow step as the tune rises or falls
        st["place"] += way * (1 if h.pitch < 0.45 else 2)
        now = (st["place"] + np.arange(4) * ROUND // 4) % ROUND
        lit[now] = hot[now] = 1.0
    newest = (st["place"] + np.arange(4) * ROUND // 4) % ROUND
    if h.on:
        hot[newest] = np.maximum(hot[newest], 0.8 * h.level)
        lit[newest] = np.maximum(lit[newest], h.level)
    gain = k["candles"] * s.hero_light
    for idx, much in ((st["ceiling"], 1.0), (st["floor"], 0.32)):
        who = st["candle"][idx]
        burn = lit[who] * (0.88 + 0.12 * np.sin(5 * f.t + who * 2.4))
        shape = np.clip((0.55 + 0.4 * hot[who] - st["wick"][idx]) * 9, 0, 1)
        tone = (warm + (c["flame"] - warm) * hot[who][:, None]) * (0.75 + 0.6 * hot[who][:, None])
        rgb[idx] = rgb[idx] * (1 - 0.8 * shape * burn)[:, None] + tone * (shape * burn * much * gain)[:, None]
    f.light("bow", c["claret"], 0.3 + 0.7 * polite)
    f.light("twirl", c["pearl"], 0.3 + 0.7 * st["flare"])
