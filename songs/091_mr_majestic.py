"""A Regency ballroom by candlelight. Two dancers, one in claret and gold and one in pearl silk, glide
slow figure-eights along the frame with ribbons behind them, and touch hands where they cross. Every note
of the tune lights a candle round the ceiling and drips a hot bead of wax down a post: one at a time at first, two in a verse, four in the drop.

Intro: she dances alone. He joins her. Verse: a row of pilasters advances and retires, then a second,
then a quadrille of four round a turning star of joined hands. Bow: at the end of each phrase the room dims and two tall sheets fold together.
Drop: the chandelier blazes overhead, falls and smashes on the floor, and the two gowns open: a gold skirt
and a pearl one, seen only where the frame cuts their pleats, and claret where they brush together.
Breakdown: she's alone again, and a thin blade of moonlight turns through the dark room.
Second drop: a window bursts open. Its slanted panes of moonlight slide across the floor and blow the
candles out, and the gowns are shadows cut from lit columns. Later the rows cross, burning where they
meet, and for the last figures the candles are lit again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, slab, turned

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
            "bow": 9.0, "scene": 0, "flare": 0.0, "row": 0.0, "waltz": 0.0, "hush": 0.0,
            "wax": np.full(4, 9.0), "drip": 0, "star": 0.0}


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
        satin = (gone * 6) % 1 < 0.25 + 0.6 * tail  # hard folds, thinner towards the end
        rgb[idx] = np.maximum(rgb[idx], gain * (torso[:, None] * body * 1.2 + ((0.25 + 0.75 * tail) * (tail > 0) * satin)[:, None] * silk))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["lit"][:] = st["hot"][:] = 0
        st["wax"][:] = 9.0
        st["bow"], st["scene"] = 9.0, s.scene
    second = s.drops >= 2
    busy = s.drive
    storm = max(s.storm, 0.85 * busy if busy > 0.7 and s.opened > (0 if s.drops else 72) else 0.0)  # the beat fills the room in a verse too
    late = second and s.scene >= 4
    scene = s.scene % 4 if storm > 0.6 else -1
    if not s.drops and scene >= 0:
        scene = 1 + s.scene % 2  # the lines and the quadrille first. The gowns wait for the drop
    # How long there's been music. She dances alone for the first 64 beats
    st["hush"] = 0.0 if f.energy > 0.05 else st["hush"] + beats
    st["waltz"] = 0.0 if st["hush"] > 16 else st["waltz"] + beats
    alone = not s.drops and st["waltz"] < 64 and storm < 0.5
    rest = s.drops and s.calm > 2 and storm < 0.6  # a breakdown between the drops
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
    st["whirl"] = 1.0 if f.pad["twirl"].pressed else st.get("whirl", 0.0) * np.exp(-beats / 1.5)
    st["flare"] *= np.exp(-beats / 0.8)
    st["turn"] += way * beats * (0.10 + 0.25 * st["flare"])
    st["walk"] += beats / (2.0 if storm > 0.6 else 4.0) * (1 - 0.85 * polite)
    walk = st["walk"]

    night = second and storm > 0.5 and s.scene < 6  # then the candles are lit again
    man, lady = c["moon"] if night else c["claret"], c["pearl"]
    warm = c["moon"] if night else c["gold"]

    # --- the figures of the drop -----------------------------------------------------------
    show = storm * k["gowns"] * (1 - polite) * (1.0 if s.drops else 0.7)
    if show > 0.05 and scene in (0, 3):
        a = st["turn"] * 0.9
        skirts = []
        for i, tint in enumerate((c["claret"] if night else c["gold"], c["pearl"])):
            turn = a + np.pi * i
            to = (0.75 * np.cos(turn), 1.5, 0.75 * np.sin(turn))
            p = turned(st["xyz"], at=to)
            p[:, 1] *= -1  # the waist is up high and the skirt opens to the floor
            d = cone(p, 0.42 + 0.28 * st["flare"])
            skirts.append(d)
            if night:  # a shadow in the shape of a gown, in a room of lit columns
                column = (g.post & (g.x * g.z * (1 - 2 * i) > 0)) * (0.35 + 0.5 * ear.thump)
                rgb += (column * (d > 0.03) * show)[:, None] * c["moon"]
                rgb += (skin(d, 0.13) * show * 1.1)[:, None] * tint
            else:
                fold = np.sin(9 * np.arctan2(p[:, 2], p[:, 0]) + 6 * st["turn"]) > 0.25
                rgb += (np.maximum(skin(d, 0.15), 0.8 * inside(d) * fold) * show)[:, None] * tint
        # Where the silks brush together
        both = inside(np.maximum(*skirts)) * show
        rgb *= 1 - both[:, None]
        rgb += (both * (0.45 + 0.55 * max(ear.thump, st["flare"])))[:, None] * (c["pearl"] if night else c["claret"])
    elif show > 0.05 and scene == 1:  # rows of pilasters advance and retire
        st["row"] += beats / 8
        reach = 0.95 * np.cos(np.pi * st["row"])
        rows = []
        for i, tint in enumerate((man, lady)):
            where = g.z if late and i else g.x  # at the end they cross instead
            rows.append(np.abs(where - (1 - 2 * i) * reach) < 0.10 + 0.05 * ear.thump)
            if i and not s.drops and s.opened < 150:
                break  # the gentlemen first
            gate = (g.up * 6 + i) % 1 < 0.62
            rgb += (rows[i] * gate * show)[:, None] * tint * 1.1
        if late:
            rgb[rows[0] & rows[1]] = c["flame"] * show

    elif show > 0.05 and scene == 2:  # the quadrille's star: four arms from the middle, turning back every eight beats
        st["star"] += beats / 16 * np.pi * (1 if ear.beats // 8 % 2 else -1)
        for i, tint in enumerate((man, lady)):
            a = st["star"] * (1 - 2 * i if late else 1) + i * np.pi / 2  # at the end the pairs turn against each other
            off = np.abs(g.x * np.cos(a) + g.z * np.sin(a))
            rgb[off < 0.075 + 0.05 * ear.thump] = tint * show * 1.1

    # --- moonlight in the empty room ------------------------------------------------------
    if rest:
        p = turned(st["xyz"], yaw=0.6 + 0.12 * st["walk"], roll=0.95)
        beam = (slab(p, 0.055) < 0) * min(1.0, (s.calm - 2) / 6) * (1 - polite)
        rgb += (beam * (0.55 + 0.45 * h.level))[:, None] * c["moon"] * 1.2

    # --- the dancers ----------------------------------------------------------------------
    seen = float(np.clip(f.energy * 5, 0.35, 1)) * ((0.9 if s.drops else 0.65) if storm > 0.6 else 1.0)
    length = k["ribbon"] * (1.25 if busy < 0.5 else 0.8) * (1 + 1.5 * st["whirl"])
    dancer(f, rgb, walk, 4, c["flame"] if night else c["pearl"], lady * 0.8, length, seen)
    if not (alone or rest):
        dancer(f, rgb, walk, 0, c["gold"], man, length, seen)
    if scene == 2:  # the quadrille
        dancer(f, rgb, walk + 4, 3, c["gold"], man, length, seen)
        dancer(f, rgb, walk + 4, 7, c["pearl"], lady * 0.8, length, seen)
    # They touch hands in the middle of the rails that both are crossing
    leg = int(np.floor(walk)) % 8
    if EIGHT[leg] ^ EIGHT[(leg + 1) % 8] == 4 and not (alone or rest):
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

    # --- the drops ------------------------------------------------------------------------
    if s.since < 5 and s.drops % 2:  # the chandelier blazes for a beat, falls and smashes
        rgb *= min(1.0, max(0.0, s.since - 1.75) / 1.5)
        gem = (g.y * 7) % 1 < 0.55
        if s.since < 1:
            hang = g.post & gem & (g.y > 0.25 - 0.25 * g.lane)
            rgb[(g.y > 0.80) | hang] = c["flame"] * 1.1
        elif s.since < 1.75:
            high = 1 - 2 * ((s.since - 1) / 0.75) ** 2
            rgb[np.abs(g.y - high) < 0.2] = c["flame"]
            rgb[g.post & (g.y > high + 0.2) & gem] = warm * 0.8
        else:  # it lands, and the crystals bounce up the posts
            left = (5 - s.since) / 3.25
            if s.since < 2.5:
                rgb[g.y < -0.80] = c["flame"]
            up = np.abs(np.sin((s.since - 1.75) * np.pi / 1.6)) * left * 1.5
            rgb[np.abs(g.y + 0.95 - up * (0.4 + 0.9 * g.lane)) < 0.10] = c["flame"] * min(1.0, 1.5 * left)
    elif s.since < 5:  # a window bursts open and its panes slide across the room
        rgb *= min(1.0, max(0.0, s.since - 1.5) / 2)
        slide = max(0.0, s.since - 1) / 4
        deep = 1.15 - (0.9 * g.z + 0.35 * g.x) - 2.6 * slide * slide * (3 - 2 * slide)
        pane = (deep > -0.1) & (deep < 1.0) & (np.abs(g.y - 0.1) > 0.07) & (np.abs(g.x + 0.1) > 0.07)
        pane &= np.abs(deep - 0.55) > 0.05
        rgb[pane] = c["pearl"] * 1.1 if s.since < 1 else c["pearl"] * (1 - slide) + c["moon"] * slide

    # Everything makes way for the tune
    rgb *= (1 - 0.35 * h.shine * min(1.0, k["candles"])) * s.light

    # --- the candles: the tune ------------------------------------------------------------
    lit, hot = st["lit"], st["hot"]
    lit *= np.exp(-beats / (3.0 if busy < 0.5 else 1.6))
    hot *= np.exp(-beats / 0.6)
    walls = np.arange(4) * 6 if s.drops and storm > 0.6 else np.array([0, 12] if storm > 0.6 else [0])
    if h.note:  # one wall, two or all four, stepping on by a wide or a narrow step as the tune rises or falls
        st["place"] += way * (1 if h.pitch < 0.45 else 2)
        now = (st["place"] + walls) % ROUND
        lit[now] = hot[now] = 1.0
    newest = (st["place"] + walls) % ROUND
    if h.on:
        hot[newest] = np.maximum(hot[newest], 0.8 * h.level)
        lit[newest] = np.maximum(lit[newest], h.level)
    gain = k["candles"] * s.hero_light
    # A bead of wax for each note, down one post after another. The drop has no time for it
    st["wax"] += beats / 2.5
    if h.note:
        st["drip"] = (st["drip"] + way) % 4
        st["wax"][st["drip"]] = 0.0
    if not (s.drops and storm > 0.6):
        fell = st["wax"][g.quarter]
        bead = g.post & (np.abs(g.y - 0.85 + 1.8 * fell * fell) < 0.09 + 0.12 * fell) & (fell < 1)
        rgb[bead] = c["flame"] * min(gain, 1.2)
    for idx, much in ((st["ceiling"], 1.0), (st["floor"], 0.32 * (storm < 0.6))):
        who = st["candle"][idx]
        burn = np.clip(1.3 * lit[who] - 0.3, 0, 1) * (0.88 + 0.12 * np.sin(5 * f.t + who * 2.4))
        if not much:
            continue
        shape = np.clip((0.55 + 0.4 * hot[who] - st["wick"][idx]) * 9, 0, 1)
        tone = (warm + (c["flame"] - warm) * hot[who][:, None]) * (0.75 + 0.6 * hot[who][:, None])
        rgb[idx] = rgb[idx] * (1 - 0.8 * shape * burn)[:, None] + tone * (shape * burn * much * gain)[:, None]
    f.light("bow", c["claret"], 0.3 + 0.7 * polite)
    f.light("twirl", c["pearl"], 0.3 + 0.7 * st["flare"])
