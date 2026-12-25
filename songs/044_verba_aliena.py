"""Verba Aliena, foreign words: a language nobody reads, written on the six pages of a cube.

THE HAND. Each note or syllable writes one stroke of a glyph round the rim of one face, a white
nib with acid-green ink behind it. Everything else is dark.
THE FOLD. A finished glyph is lifted off its face as a page hinged on one edge: a hard sheet that
swings through the cube, seen only where the frame cuts it, and lies down next door as a mirrored
indigo print. Old words pile up as a palimpsest.
THE BOOK. Before the drop all the ink runs back into one upright and goes out. On the drop that
upright is a spine, and two vermilion pages slam open from it. Then whole words are stamped and
tumble from face to face, on the beat; eight bars on, the glyphs become holes cut out of the seal.
THE ANSWER. Afterwards a second hand replies on another face, in the red it learned at the drop.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "03 - Verba Aliena", "artist": "", "bpm": 120, "seconds": 163}
SWATCHES = {"nib": "#fbfff0", "ink": "#a8ff12", "print": "#3512ff", "seal": "#ff2410"}
KNOBS = {"ink": Knob(1.0, 0.2, 1.4), "memory": Knob(1.0, 0.2, 2.0)}
PADS = {"fold": Pad("fire", "nib"), "open": Pad("fire", "seal")}
SPINE = (0, 4)  # the two pages of the book, +x and +z


def _rim(u, v):
    """Where a point is round the rim of a square page, 0 to 4."""
    m = np.maximum(np.maximum(np.abs(u), np.abs(v)), 1e-6)
    u, v = u / m, v / m
    return np.select([v >= 0.9999, u >= 0.9999, v <= -0.9999],
                     [(u + 1) / 2, 1 + (1 - v) / 2, 2 + (1 - u) / 2], 3 + (v + 1) / 2).astype(np.float32) % 4


def setup(cube):
    q = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    way = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    face = [(q @ n) > 0.93 for n in way]
    folds = {}
    for a in range(6):
        for b in range(6):
            if a // 2 == b // 2:
                continue
            on_a, on_b = 1 - q @ way[b], 1 - q @ way[a]  # from the hinge along each page, 0 to 2
            reach = np.maximum(on_a, on_b)
            along = q @ np.cross(way[a], way[b])
            folds[a, b] = (np.arctan2(on_b, on_a), _rim(1 - reach, along), np.maximum(reach, 0.12))
    # Twelve letters of four or five strokes, bent round corners, with gaps between
    rng, letters = cube.rng, []
    for _ in range(12):
        size = rng.permutation([1.15, 0.75, 0.5, 0.2, 0.55][: int(rng.integers(4, 6))])
        gap = (4 - size.sum()) * rng.dirichlet(np.full(len(size), 4.0))
        start = (np.cumsum(size + gap) - size + rng.random() * 4) % 4
        turn = rng.random(len(size)) < 0.5
        letters.append([(float(size[i]), float(start[i]), bool(turn[i])) for i in rng.permutation(len(size))])
    whole = {(k, w): _glyph(rim, letter)[0] for k, (_, rim, _) in folds.items() for w, letter in enumerate(letters)}
    face = [np.flatnonzero(on) for on in face]
    spine = np.hypot(q[:, 0] - 1, q[:, 2] - 1) / 2.83
    return {"hero": Hero("voice", 280, 900), "score": Score(fade=False), "face": face, "folds": folds,
            "letters": letters, "whole": whole, "spine": spine, "hands": _hands(), "wet": np.zeros((2, cube.n), np.float32),
            "dry": np.zeros(cube.n, np.float32), "clock": 0.0, "count": 0, "turn": 0, "open": 9.0,
            "press": 0.0, "idle": 0.0}


def _hands():
    return [{"at": 4, "was": 1, "word": 0, "done": 0, "stroke": 1.0, "fold": None, "wait": 0.0, "to": 2},
            {"at": 1, "was": 4, "word": 5, "done": 0, "stroke": 1.0, "fold": None, "wait": 0.0, "to": 2}]


def _glyph(rim, letter, count=9, last=1.0):
    """The first strokes of a letter, and the nib on the one being written."""
    body, nib = np.zeros(len(rim), np.float32), None
    for i, (size, start, back) in enumerate(letter[:count]):
        gone = (start + size - rim if back else rim - start) % 4
        newest = i == min(count, len(letter)) - 1
        tip = size * (last if newest else 1.0)
        body = np.maximum(body, gone < tip)
        if newest and last < 1:
            nib = np.abs(gone - tip) < 0.075
    return body, nib


def _add(rgb, tone, light):
    """Add light only where there is any, since most of the cube is dark."""
    on = np.flatnonzero(light)
    rgb[on] += tone * light[on][:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["wet"][:] = 0
        st["dry"][:] = 0
        st.update(hands=_hands(), open=9.0, press=0.0, clock=0.0)
    wet, dry, hands, letters = st["wet"], st["dry"], st["hands"], st["letters"]
    alive = min(1.0, 4 * f.energy)
    raging = s.drops > 0 and s.storm > 0.5
    scene = s.scene % 3 if raging else 0

    # One tick a beat, carried on through gaps in the kick
    st["clock"] += beats
    tick = s.ear.beat or st["clock"] > 1.25 and f.energy > 0.15
    if tick:
        st["clock"], st["count"] = 0.0, st["count"] + 1
    st["press"] = 1.0 if s.ear.beat else st["press"] * np.exp(-beats / 0.35)
    wet *= np.exp(-beats / (10.0 if not raging else 3.0))
    dry *= np.exp(-beats / ((8.0 if not raging else 3.0) * f.knob["memory"]))

    def choose(hand):
        """Which face the page will turn to. Known early, as the word is written to suit."""
        a = hand["at"]
        ways = [b for b in range(6) if b // 2 != a // 2 and b != hand["was"]
                and all(b != o["at"] and (not o["fold"] or b != o["fold"][0]) for o in hands if o is not hand)]
        # Mostly the four upright faces, where the crowd can see
        odds = np.array([0.25 if b in (2, 3) else 1.0 for b in ways])
        hand["to"] = int(f.cube.rng.choice(ways, p=odds / odds.sum()))

    def leave(hand, quick):
        """Lift the page off this face and send it next door."""
        hand["fold"] = [hand["to"], 0.0, quick]
        wet[hands.index(hand)][st["face"][hand["at"]]] = 0.0

    # --- the drop: the book slams open from its spine ----------------------------
    if s.drop or f.pad["open"].pressed:
        wet[:] = 0
        dry[:] = 0
        st["open"] = 0.0
        for hand, at in zip(hands, SPINE):
            hand.update(at=at, was=at ^ 1, done=9, stroke=1.0, fold=None, wait=0.0)
        for hand in hands:
            choose(hand)
    opening = st["open"] < 1
    if opening:
        st["open"] = min(1.0, st["open"] + beats / 0.9)
        angle, rim, reach = st["folds"][SPINE]
        swing = np.pi / 4 * (1 - st["open"] ** 2)
        for i, to in enumerate((swing, np.pi / 2 - swing)):
            sheet = np.abs(angle - to) * reach < 0.10
            trail = (angle > to if i == 0 else angle < to) & (np.abs(angle - np.pi / 4) < abs(to - np.pi / 4))
            _add(rgb, c["seal"], 0.4 * trail)
            _add(rgb, c["nib"], 1.0 * sheet)
        _add(rgb, c["nib"], 1.0 * (st["spine"] < 0.05))
        if st["open"] >= 1:
            for i, hand in enumerate(hands):
                on = st["face"][hand["at"]]
                wet[i][on] = st["whole"][(hand["at"], hand["to"]), hand["word"]][on]

    # --- the hands -----------------------------------------------------------------
    two = raging and scene != 1 or not raging and (s.drops > 0 or s.opened >= 64)
    if h.note and not raging:
        st["turn"] += 1
    for i, hand in enumerate(hands):
        if i and not two and not hand["fold"]:
            continue
        letter = letters[hand["word"]]
        hand["wait"] += beats
        tone = c["seal"] if raging and (scene != 2 or i) or i and s.drops else c["ink"]
        if hand["fold"]:
            b, gone, quick = hand["fold"]
            hand["fold"][1] = gone = gone + beats / quick
            angle, rim, reach = st["folds"][hand["at"], b]
            on, word = st["face"][b], st["whole"][(hand["at"], b), hand["word"]]
            if gone >= 1:  # it lies down as a mirrored print
                dry[on] = np.maximum(dry[on] * 0.3, word[on])
                hand.update(was=hand["at"], at=b, fold=None, word=(hand["word"] + 5) % 12, done=0, stroke=1.0, wait=0.0)
                choose(hand)
                if raging:  # and the next word is stamped straight on top
                    hand["done"] = 9
                    new = st["whole"][(hand["at"], hand["to"]), hand["word"]][on]
                    wet[i][on] = 1 - new if scene == 1 else new
            else:
                to = np.pi / 2 * gone * gone * (3 - 2 * gone)
                sheet = np.abs(angle - to) * reach < 0.10
                # the ink still on the page, hanging just behind it
                hang = (angle < to) & ((to - angle) * reach < (0.55 if raging else 0.30))
                # In mid air the whole page shows. Near a face there's only the word on it.
                bare = np.clip(4 * np.sin(np.pi * gone) - 1.6, 0, 1)
                _add(rgb, tone, hang * word * (0.8 * alive))
                _add(rgb, c["nib"], sheet * (bare + (1 - bare) * word) * alive)
        elif raging:
            # Two beats a word, the hands taking turns
            if tick and not opening and hand["wait"] > 0.6 and (st["count"] + i) % 2 == 0:
                leave(hand, 0.75)
        else:
            # A word left hanging is picked up again on the beat
            stuck = tick and hand["wait"] > 2.6 and s.drive > 0.4
            if (h.note or stuck) and (stuck or not two or st["turn"] % 2 == i) and hand["stroke"] > 0.4:
                if hand["done"] >= len(letter):
                    leave(hand, 2.0)
                else:
                    hand["done"] += 1
                    hand["stroke"], hand["wait"] = 0.0, 0.0
            elif hand["done"] >= len(letter) and tick and hand["wait"] > 1.5 or f.pad["fold"].pressed and hand["done"]:
                leave(hand, 2.0)
            if hand["done"] and not hand["fold"]:
                hand["stroke"] = min(1.0, hand["stroke"] + beats / 0.7)
                on = st["face"][hand["at"]]
                rim = st["folds"][hand["at"], hand["to"]][1][on]
                body, nib = _glyph(rim, letter, hand["done"], hand["stroke"])
                fresh = _glyph(rim, letter[hand["done"] - 1: hand["done"]], 1, hand["stroke"])[0] \
                    if hand["done"] <= len(letter) else 0 * body
                wet[i][on] = np.maximum(wet[i][on], body * 0.75)
                # The note you hear now is the stroke that burns
                rgb[on] += c["nib"] * (fresh * 0.55 * h.shine * alive)[:, None]
                if nib is not None:
                    rgb[on] += c["nib"] * (nib * 1.0)[:, None]

    # --- the ink on the pages ----------------------------------------------------------
    level = f.knob["ink"] * alive * (0.62 + 0.38 * st["press"])
    old = dry * (1 - np.clip(wet.max(axis=0), 0, 1))
    old[old < 0.06] = 0
    _add(rgb, c["print"], old * (0.85 * alive * (0.7 + 0.3 * s.ear.rumble)))
    for i in range(2):
        tone = c["seal"] if raging and (scene != 2 or i) or i and s.drops else c["ink"]
        _add(rgb, tone, wet[i] * (wet[i] > 0.02) * level)

    # --- before a drop every word runs back into the spine --------------------------------
    if s.togo < 8 and s.since > 8:
        left = np.clip((s.togo - 0.75) / 7, 0, 1)
        front = st["spine"] - 1.05 * left
        rgb *= (front < 0)[:, None]
        rgb += c["nib"] * ((np.abs(front) < 0.025) * (left > 0.02) * alive * 0.9)[:, None]
    np.minimum(rgb, 1.0, out=rgb)
    f.light("open", c["seal"], 0.2 + 0.8 * s.storm)
