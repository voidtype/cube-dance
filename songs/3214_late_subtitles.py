"""A foreign film with the subtitles running late. Peach and teal talk along the upper edges: whoever is
speaking opens with the voice and sends soft ripples at the other, which die before they get there.
Underneath, crisp white dashes type themselves along the bottom front edge, a beat behind. Every so
often the line is plainly wrong: it starts from the wrong end, stops, is rubbed out and typed again.

The drop is when they stop talking. The white goes blank, the two colours lean across the top rail
and meet, and each sung note is a cream glow at the place where they touch, running out through both
of them. Then they cross like two sheets, pass through each other as two lenses, and plait down the
posts. When the beat goes they talk again, and the subtitles come sooner each time.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, inside, slab, turned

API = 1
SONG = {"title": "Foreign Language - Flight Facilities Extended Mix", "artist": "Flight Facilities, Jess",
        "bpm": 124, "seconds": 359}
SWATCHES = {"peach": "#ff7a45", "teal": "#00b8a4", "cream": "#ffe0b8", "white": "#f4f8ff"}
KNOBS = {"late": Knob(1.0, 0, 3), "ripples": Knob(1.0, 0, 1.5)}
PADS = {"wrong": Pad("fire", "white")}

LEFT, RIGHT = .05, .95  # margins of the subtitle, as parts of the edge


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    wide = np.maximum(np.abs(x), np.abs(z))
    px, pz = x / wide, z / wide
    # Round the top in edges: 0 at the front left post, 1 at the front right, on round the back to 4
    ring = np.select([pz > .999, px > .999, pz < -.999], [(px + 1) / 2, 1 + (1 - pz) / 2, 2 + (1 - px) / 2],
                     3 + (pz + 1) / 2).astype(np.float32)
    text, along = cube.route(1, 5)
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube), "xyz": cube.xyz, "y": y,
            "ring": ring, "upper": np.flatnonzero(y > -.1), "top": y > .9, "post": np.asarray(cube.posts),
            "text": text, "along": along.astype(np.float32), "line": (y[text] < -1.1).astype(int),
            "size": rng.uniform(.05, .19, 64), "words": [], "queue": [], "cursor": LEFT, "row": 0, "typed": 0,
            "title": 0, "rub": 0.0, "mode": "right", "idle": 0.0, "who": 0, "quiet": 0.0, "paused": False, "turn": 0.0,
            "open": np.zeros(2), "ripple": [], "kiss": [], "time": 0.0, "bump": 0.0}


def clear(st):
    st["words"].clear(), st["queue"].clear()
    st.update(cursor=LEFT, row=0, mode="right", rub=0.0)


def apart(a, b):
    """How far a is past b round the top, -2 to 2 edges."""
    return (a - b + 2) % 4 - 2


def subtitle(st, beats, note, late, wrong):
    """Type a word for each note heard ``late`` beats ago."""
    st["idle"] += beats
    st["queue"] = [q + beats for q in st["queue"]]
    if note:
        st["queue"] = st["queue"][-6:] + [0.0]
    if wrong:
        clear(st)
        st["mode"] = "wrong"
    if st["mode"] == "rub":  # rubbed out, a word at a time
        st["rub"] += beats
        if st["rub"] > .3:
            st["rub"] = 0.0
            if st["words"]:
                st["words"].pop()
            else:
                clear(st)
    elif st["queue"] and st["queue"][0] >= late:
        st["queue"].pop(0)
        size = st["size"][st["typed"] % 64]
        st["typed"] += 1
        st["idle"] = 0.0
        if st["cursor"] + size > RIGHT:
            st["cursor"] = LEFT
            st["row"] += 1
            if st["row"] > 1:  # both lines full: the next subtitle
                clear(st)
                st["title"] += 1
                st["mode"] = "wrong" if st["title"] % 4 == 2 else "right"
        st["words"].append([st["cursor"], st["cursor"] + size, st["row"], 0.0])
        st["cursor"] += size + .035
        if st["mode"] == "wrong" and len(st["words"]) >= 5:
            st["mode"], st["rub"] = "rub", -1.2  # a beat of embarrassment first
            for word in st["words"]:
                word.append(True)
    if st["idle"] > 7 and st["words"]:
        clear(st)
    for word in st["words"]:
        word[3] += beats


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        clear(st)
        st["ripple"].clear(), st["kiss"].clear()
    st["time"] += beats * (-1 if f.reverse else 1)
    now, y, ring = st["time"], st["y"], st["ring"]
    alive = .3 + .7 * min(1.0, 3 * f.energy)
    together = s.since < 20 or s.drops and s.storm > .45
    st["bump"] = 1.0 if ear.kick else st["bump"] * np.exp(-beats / .5)
    if s.drop:
        clear(st)
        st["ripple"].clear()
        st["kiss"] = [0.0]

    if not together:
        # --- two people talking. One stops, the other answers
        st["quiet"] = 0.0 if h.on else st["quiet"] + beats
        st["turn"] += beats
        if st["turn"] > 6 and h.note and st["paused"] or st["turn"] > 16:
            st["who"], st["turn"] = 1 - st["who"], 0.0
        st["paused"] = st["quiet"] > .6
        goal = np.full(2, .10)
        goal[st["who"]] = .22 + .70 * h.level
        st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / np.where(goal > st["open"], .12, .5)))
        if h.note:
            st["ripple"] = st["ripple"][-4:] + [[0.0, st["who"]]]
        up = st["upper"]
        ru, yu = ring[up], y[up]
        spots = (-.12 + .30 * np.sin(TAU * now / 32), 1.12 + .30 * np.sin(TAU * now / 27 + 2))
        for i, (name, spot) in enumerate(zip(("peach", "teal"), spots)):
            wide = st["open"][i]
            off = np.abs(apart(ru, spot))
            hang = 1.0 - .95 * wide * (1 - off * off / (.05 + wide * wide))  # rounder than the edge it hangs from
            shape = np.clip(1 - off / (.10 + wide), 0, 1) ** .7 * np.clip((yu - hang) / .12 + .3, 0, 1)
            shape = shape * np.where(yu > .9, 1, .8)
            rgb[up] += c[name] * (shape * (.45 + .65 * wide) * alive * s.hero_light)[:, None]
        for r in st["ripple"]:  # said, but it doesn't get across
            r[0] += beats
            way = 1 if r[1] == 0 else -1
            gone = apart(ru, spots[r[1]]) * way - .25 - .16 * r[0]
            band = np.clip(1.5 - np.abs(gone) / .035, 0, 1) * (yu > .9) * max(0.0, 1 - r[0] / 2.4)
            rgb[up] += c["peach" if r[1] == 0 else "teal"] * (band * .9 * k["ripples"] * s.light)[:, None]
        st["ripple"] = [r for r in st["ripple"] if r[0] < 2.4]

        # --- the subtitles, late. Crisp, white, and in no hurry
        subtitle(st, beats, h.note or ear.snap and h.level > .3, k["late"] / (1 + .5 * s.drops), f.pad["wrong"].pressed)
        text, line = st["text"], st["line"]
        backwards = st["mode"] == "wrong" or st["words"] and len(st["words"][0]) > 4
        at = 1 - st["along"] if backwards else st["along"]
        ink = np.zeros(len(text), np.float32)
        for word in st["words"]:
            end = word[0] + (word[1] - word[0]) * min(1.0, word[3] / .3)
            ink = np.maximum(ink, (at >= word[0]) & (at < end) & (line == word[2]))
        if st["words"] and st["mode"] != "rub" and now % 1 < .5:  # the cursor
            ink = np.maximum(ink, .6 * ((at >= st["cursor"]) & (at < st["cursor"] + .02) & (line == st["row"])))
        rgb[text] += c["white"] * (ink * 1.1 * alive * s.hero_light)[:, None]
        return

    # --- nothing needs translating
    st["quiet"], st["turn"] = 0.0, 0.0
    if h.note:
        st["kiss"] = st["kiss"][-3:] + [0.0]
    st["kiss"] = [q + beats for q in st["kiss"] if q < 4]
    scene = (s.scene + max(0, s.drops - 1)) % 4 if s.since > 32 else 0
    push = .72 + .28 * st["bump"]
    peach, teal = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
    meet = .5 + .16 * np.sin(TAU * now / 16) + (s.drops - 1) % 4  # each time on the next side round
    off = apart(ring, meet)
    if scene == 0:  # they lean across and meet on the top rail
        reach = 1.25 * min(1.0, .4 + s.since * .6)
        lean = np.clip(1.0 - 1.9 * np.clip((np.abs(off) - .33) / .5, 0, 1), -1.0, 1) - .35 * st["bump"]
        body = (np.abs(off) < reach) * (st["top"] | st["post"] & (y > lean) & (np.abs(off) < .95))
        peach, teal = body * (off < 0), body * (off >= 0)
    elif scene == 1:  # two sheets crossing
        a = .55 + .35 * np.sin(TAU * now / 16)
        turn = TAU * now / 64
        peach = inside(slab(turned(st["xyz"], turn, 0, a), .17 + .10 * st["bump"]))
        teal = inside(slab(turned(st["xyz"], turn, 0, -a), .17 + .10 * st["bump"]))
    elif scene == 2:  # two lenses going round opposite ways, through each other
        for sign, out in ((1, peach), (-1, teal)):
            away = np.abs(apart(ring, meet + sign * now / 8))
            out += np.clip((.48 - away - .24 * np.abs(y - .25 * sign * np.sin(TAU * now / 8))) / .05, 0, 1)
    else:  # plaited down the posts
        for half, out in ((0, peach), (.5, teal)):
            out += ((y * .55 + ring * .5 - now / 8 + half) % 1 < .27 + .06 * st["bump"]) * st["post"]
        lid = (np.abs(off) < .5) & st["top"]
        peach += lid * (off < 0)
        teal += lid * (off >= 0)
    glow = push * alive * s.light
    both = np.minimum(peach, teal)
    rgb += c["peach"] * ((peach - .8 * both) * glow)[:, None] + c["teal"] * ((teal - .8 * both) * glow)[:, None]
    rgb += c["cream"] * (both * glow * 1.2)[:, None]

    # --- where they touch, it's sung
    touch = np.clip(1.5 - np.abs(off) / (.03 + .13 * h.level), 0, 1) * st["top"]
    lit = np.flatnonzero(np.maximum(peach, teal) > .3)
    said, far = np.zeros(len(lit), np.float32), np.abs(off[lit]) + .25 * (.95 - y[lit]).clip(0)
    for age in st["kiss"]:  # and this time it gets all the way across
        said += np.clip(1.5 - np.abs(far - .42 * age) / .05, 0, 1) * np.exp(-age / 1.6)
    rgb += c["cream"] * (touch * (.45 + .75 * h.level) * alive * s.hero_light)[:, None]
    rgb[lit] += c["cream"] * (np.minimum(said, 1) * k["ripples"] * .8 * alive * s.hero_light)[:, None]
