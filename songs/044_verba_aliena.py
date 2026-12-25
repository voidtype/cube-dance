"""Verba Aliena, foreign words: a language nobody reads, written on the six pages of a cube.

THE HAND. Each note or syllable writes one stroke of a glyph round the rim of one face, a white
nib with acid-green ink behind it. Everything else is dark.
THE FOLD. A finished glyph is lifted off its face as a page hinged on one edge: a hard sheet that
swings through the cube, seen only where the frame cuts it, and lies down next door as a mirrored
indigo print. Old words pile up as a palimpsest.
THE BOOK. Before the drop all the ink runs back into one upright and goes out. On the drop that
upright is a spine and two pages slam open from it, a white word on red paper on each,
and on the next beat word and paper trade colours. The chorus turns a leaf every four bars: words stamped from face
to face; two leaves swinging through each other, white where they cross; red and green hands
arguing between two solid posts, the spine and the one across from it, that trade the beat;
then the leaves again with a line of green script ruled across them. If it goes on, the
words become gaps and the leaves green and indigo. In the verse the edge a page will turn on
is ruled in indigo. Each syllable is written on top in white.
THE READER. Afterwards the old words lie in the dark, and a tilted lens turns through the cube
and finds them, red inside it. Then a second hand replies, in the red it learned at the drop.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "03 - Verba Aliena", "artist": "", "bpm": 120, "seconds": 163}
SWATCHES = {"nib": "#fbfff0", "ink": "#a8ff12", "print": "#3512ff", "seal": "#ff2410"}
KNOBS = {"ink": Knob(1.0, 0.2, 1.4), "memory": Knob(1.0, 0.2, 2.0)}
PADS = {"fold": Pad("fire", "nib"), "open": Pad("fire", "seal")}
SPINES = ((0, 4), (1, 4))  # the two pages of the book. The next drop opens it from another upright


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
    spine = [np.hypot(q[:, 0] - way[a][0], q[:, 2] - way[b][2]) / 2.83 for a, b in SPINES]
    across = [np.flatnonzero(np.hypot(q[:, 0] + way[a][0], q[:, 2] + way[b][2]) / 2.83 < 0.09) for a, b in SPINES]
    hinge = {k: np.flatnonzero(reach < 0.2) for k, (_, _, reach) in folds.items()}
    return {"hero": Hero("voice", 280, 900), "score": Score(fade=False), "face": face, "folds": folds,
            "letters": letters, "whole": whole, "spine": spine, "across": across, "hinge": hinge, "hands": _hands(), "q": q, "wet": np.zeros((2, cube.n), np.float32),
            "dry": np.zeros(cube.n, np.float32), "clock": 0.0, "count": 0, "turn": 0, "open": 9.0,
            "press": 0.0, "book": 0, "after": 999.0, "raging": False, "loud": 0.0, "lens": 0.0,
            "say": 0, "said": 9.0, "line": None,
            "flip": 9.0, "leafed": False}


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
        st.update(hands=_hands(), open=9.0, press=0.0, clock=0.0, after=999.0, line=None, flip=9.0, leafed=False)
    wet, dry, hands, letters = st["wet"], st["dry"], st["hands"], st["letters"]
    alive = min(1.0, 4 * f.energy)
    # The drums leave halfway through this chorus but it only gets louder, so once open the book
    # stays open for as long as the song is at full voice
    st["loud"] += (f.energy - st["loud"]) * (1 - np.exp(-beats / 3))
    raging = s.drops > 0 and (s.storm > (0.75 if st["raging"] else 0.8) or st["raging"] and st["loud"] > 0.93)
    st["raging"] = raging
    leaf = int(s.since // 16) % 4 if raging else 0  # stamps, leaves, argument, leaves and script
    leaves = raging and leaf % 2 == 1
    words = raging and not leaves
    late = raging and s.since >= 64  # second time through: the words are gaps, the leaves lose their red
    st["after"] = 0.0 if raging else min(999.0, st["after"] + beats)
    reading = s.drops > 0 and not raging and st["after"] < 52
    first = s.drops == 0 and s.opened < 32  # nothing but the hand

    # One tick a beat, carried on through gaps in the kick
    st["clock"] += beats
    tick = s.ear.beat or st["clock"] > 1.25 and f.energy > 0.15
    if tick:
        st["clock"], st["count"] = 0.0, st["count"] + 1
    st["press"] = 1.0 if s.ear.beat else st["press"] * np.exp(-beats / 0.35)
    wet *= np.exp(-beats / (1.2 if leaves else 2.5 if late else 5.0 if raging or first else 10.0))
    dry *= np.exp(-beats / ((1.5 if leaves else 3.0 if raging else 30.0 if reading else 8.0) * f.knob["memory"]))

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
        st["open"], st["line"] = 0.0, None
        st["book"] = max(0, s.drops - 1) % 2
        for hand, at in zip(hands, SPINES[st["book"]]):
            hand.update(at=at, was=at ^ 1, done=9, stroke=1.0, fold=None, wait=0.0)
        for hand in hands:
            choose(hand)
    pages, spine = SPINES[st["book"]], st["spine"][st["book"]]
    angle, _, reach = st["folds"][pages]
    opening = st["open"] < 2
    if opening:
        st["open"] += beats
        wide = 1 - (1 - min(1.0, 0.3 + st["open"] / 0.35)) ** 3
        swing = np.pi / 4 * (1 - wide)
        trade = st["open"] >= 1  # on the second beat word and paper swap colours
        fade = 1.0 if (st["open"] % 1) < 0.8 else 0.4
        if wide < 1:
            for i, to in enumerate((swing, np.pi / 2 - swing)):
                _add(rgb, c["nib"], 1.0 * (np.abs(angle - to) * reach < 0.16))
                behind = (angle - to if i == 0 else to - angle) * reach
                _add(rgb, c["seal"], 1.0 * ((behind > 0.16) & (behind < 0.6)))
        else:
            for i, hand in enumerate(hands):
                on = st["face"][hand["at"]]
                word = st["whole"][(hand["at"], hand["to"]), hand["word"]][on][:, None] > 0
                rgb[on] = np.where(word != trade, c["nib"], c["seal"]) * fade
        _add(rgb, c["nib"], 1.0 * (spine < 0.09))
        if st["open"] >= 2:
            for i, hand in enumerate(hands):
                on = st["face"][hand["at"]]
                wet[i][on] = st["whole"][(hand["at"], hand["to"]), hand["word"]][on]

    # After the leaves the words come back whole, not one at a time out of the dark
    if words and st["leafed"] and not opening:
        for i, hand in enumerate(hands):
            on = st["face"][hand["at"]]
            new = st["whole"][(hand["at"], hand["to"]), hand["word"]][on]
            hand.update(done=9, stroke=1.0, fold=None, wait=0.0)
            wet[i][on] = 1 - new if late else new
    st["leafed"] = leaves
    # Under the words two posts of the book stand solid and trade the beat
    if words and not opening:
        even = st["count"] % 2
        post = 0.45 + 0.55 * st["press"]
        rgb[spine < 0.09] += c["seal"] * ((post if even else 0.45) * alive)
        rgb[st["across"][st["book"]]] += c["ink" if leaf == 2 or late else "print"] * ((0.6 if even else post) * alive)

    # --- the leaves: two pages swing through each other, a beat each way -------------------
    if leaves:
        go = min(1.0, st["clock"] / 0.85)
        go = go * go * (3 - 2 * go)
        to = np.pi / 2 * (go if st["count"] % 2 else 1 - go)
        one = np.abs(angle - to) * reach < 0.17
        two = np.abs(np.pi / 2 - angle - to) * reach < 0.17
        other = c["print"] if leaf == 1 or late else c["ink"]
        _add(rgb, c["ink"] if late else c["seal"], 0.7 * (one & ~two) * alive)
        _add(rgb, other, 0.7 * (two & ~one) * alive)
        _add(rgb, c["nib"], 1.0 * (one & two) * alive)
        _add(rgb, c["seal"], (spine < 0.07) * (0.25 + 0.75 * st["press"]) * alive)
        if leaf == 3:  # a line of script ruled across, stepping down the page on the beat
            row = 0.75 - 0.5 * ((st["count"] + min(1.0, st["clock"] / 0.3)) % 4)
            script = np.abs(st["q"][:, 1] + 0.25 * st["q"][:, 0] - row) < 0.13
            rgb[script & (one | two)] = c["nib"] * alive
            _add(rgb, c["ink"], 0.9 * (script & ~(one | two)) * alive)

    # --- the hands -----------------------------------------------------------------
    two = raging or not reading and (s.drops > 0 or s.opened >= 64)
    if h.note and not raging:
        st["turn"] += 1
    for i, hand in enumerate(hands):
        if i and not two and not hand["fold"]:
            continue
        letter = letters[hand["word"]]
        hand["wait"] += beats
        tone = c["seal"] if raging and (leaf != 2 or i) or i and s.drops else c["ink"]
        if not raging and not first:  # the edge this page will turn on, ruled before it goes
            over = hand["fold"][0] if hand["fold"] else hand["to"]
            rgb[st["hinge"][hand["at"], over]] += c["print"] * (0.75 * alive)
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
                    wet[i][on] = 1 - new if late else new
            else:
                to = np.pi / 2 * gone * gone * (3 - 2 * gone)
                sheet = np.abs(angle - to) * reach < 0.10
                # the ink still on the page, hanging just behind it
                hang = (angle < to) & ((to - angle) * reach < (0.55 if raging else 0.30))
                # In mid air the whole page shows. Near a face there's only the word on it.
                bare = np.clip(4 * np.sin(np.pi * gone) - 1.6, 0, 1)
                if first or s.togo < 28:  # quiet: only the word crosses, without its paper
                    _add(rgb, tone, (np.abs(angle - to) * reach < 0.06) * word * (0.7 * alive))
                else:
                    _add(rgb, tone, hang * word * (0.8 * alive))
                    _add(rgb, c["nib"], sheet * (bare + (1 - bare) * word) * alive)
        elif raging:
            # Two beats a word, the hands taking turns
            turn = tick and not leaves and hand["wait"] > 0.6 and (st["count"] + i) % 2 == 0
            if not opening and (turn or f.pad["fold"].pressed):
                leave(hand, 0.75)
        else:
            # A word left hanging is picked up again on the beat
            stuck = tick and hand["wait"] > (2.6 if s.drive > 0.4 else 5.0) and f.energy > 0.15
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

    # --- the reader: a tilted lens turns through the dark and finds the old words ------------
    seen = 1.0
    if reading:
        st["lens"] += beats * 2 * np.pi / 24
        a = st["lens"]
        way = np.array([0.55 * np.cos(a), 0.75, 0.55 * np.sin(a)], np.float32)
        lens = np.abs(st["q"] @ way - 0.55 * np.sin(a * 0.75)) - 0.42
        seen = inside(lens)
        _add(rgb, c["nib"], skin(lens, 0.09) * (0.7 * alive))

    # --- the ink on the pages ----------------------------------------------------------
    level = f.knob["ink"] * alive * (0.62 + 0.38 * st["press"])
    old = dry * (1 - np.clip(wet.max(axis=0), 0, 1))
    old[old < 0.06] = 0
    old *= alive * (0.7 + 0.3 * s.ear.rumble)
    if reading:
        _add(rgb, c["seal"], old * seen)
        _add(rgb, c["print"], old * (1 - seen) * 0.12)
    else:
        _add(rgb, c["print"], old * (0.4 if first else 0.85))
    for i in range(2):
        tone = c["seal"] if raging and (leaf != 2 or i) or i and s.drops else c["ink"]
        _add(rgb, tone, wet[i] * (wet[i] > 0.02) * level * (0.2 + 0.8 * seen))

    # --- in the chorus each syllable is still written, in white, over everything -----------------
    if raging and not opening:
        st["said"] += beats
        if h.note:
            st["say"] += 1
            hand = hands[st["say"] % 2]
            at = hand["fold"][0] if hand["fold"] else hand["at"]
            to = next(b for b in (4, 0, 5, 1) if b // 2 != at // 2)
            st["line"], st["said"] = (at, to, letters[hand["word"]][st["say"] % 3]), 0.0
        if st["line"] and h.shine > 0.05:
            at, to, stroke = st["line"]
            on = st["face"][at]
            body, _ = _glyph(st["folds"][at, to][1][on], [stroke], 1, min(1.0, st["said"] / 0.4))
            glow = (body * min(1.0, 1.3 * h.shine) * alive)[:, None]
            rgb[on] = rgb[on] * (1 - glow) + c["nib"] * glow

    # --- before a drop every word runs back into the spine --------------------------------
    if s.togo < 8 and s.since > 8:
        left = np.clip((s.togo - 0.75) / 7, 0, 1)
        front = st["spine"][s.drops % 2] - 1.05 * left
        rgb *= (front < 0)[:, None]
        rgb += c["nib"] * ((np.abs(front) < 0.025) * (left > 0.02) * alive * 0.9)[:, None]
    # --- the fold pad throws a page across the cube at once, whatever else is going on ----------
    if f.pad["fold"].pressed:
        st["flip"] = 0.0
    if st["flip"] < 1:
        a, b = (pages[0] ^ 1, pages[1] ^ 1) if leaves else pages
        angle, _, reach = st["folds"][a, b]
        to = np.pi / 2 * st["flip"]
        off = (to - angle) * reach
        page = np.abs(off) < 0.14
        if not opening:  # everything else goes back into the dark while it crosses
            rgb *= 0.1
        rgb[(off >= 0.14) & (off < 0.5)] = c["ink"] * 0.9
        rgb[page] = c["nib"]
        st["flip"] += beats
    np.minimum(rgb, 1.0, out=rgb)
    f.light("open", c["seal"], 0.2 + 0.8 * s.storm)
