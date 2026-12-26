"""A Neapolitan card table seen from above. Square cards slap down flat through the frame, coin gold, cup red,
sword blue, club green, each one cutting the ones under it, with a hard bright rim where the frame meets its edge.

A kick slaps a card down: a hollow square closes in from outside and lands solid. A snare throws a tilted blue sword
across the pile. The bass drums on the table's edge, the bottom rail. Chords flick the rim of the top card white.
In the quiet one card is left, sliding slowly round the table. The drop is the first card back again: big, gold and
square in the middle of the front, slammed so hard that the whole pile jumps up the posts and falls back.
Every eight bars the deal changes: a scattered pile, left hand against right, a fan opening, four hands at once.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import colour

API = 1
SONG = {"title": "LA PRIMA", "artist": "KINGH/SHY FX", "bpm": 172.0, "seconds": 164}
SWATCHES = {"coin": "#ffb000", "cup": "#ff1022", "sword": "#1246ff", "club": "#00b840", "rim": "#fff2d8",
            "felt": "#006b3a"}
SUITS = ("coin", "cup", "club")
ORDER = ("coin", "cup", "sword", "club")
# Places round the front of the table, in the order a dealer reaches them
SEATS = ((-.95, -.6), (.95, .55), (0, .95), (.95, -.7), (-.95, .5), (0, -.95), (.8, .95), (-.8, -.95))
MOST = 6


def setup(cube):
    p = Place(cube)
    # The table is upright and faces the crowd. Cards are as deep as the cube's near half; only the slam goes right through
    depth = np.where(p.z > .8, 1.0, np.where(p.z < -.1, 0, .7)).astype(np.float32)
    # Black, white, then every suit and every suit's rim, to paint by number
    suits = np.stack([colour(SWATCHES[k]) for k in ORDER])
    white = colour(SWATCHES["rim"])
    paint = np.concatenate((np.zeros((1, 3)), white[None], suits, .55 * white + .45 * suits)).astype(np.float32)
    return {"hero": Hero("stab"), "score": Score(), "at": p, "depth": depth, "paint": paint, "x": p.x.astype(np.float32), "y": p.y.astype(np.float32),
            "through": np.where(p.z < -.1, .5, 0).astype(np.float32), "cards": [], "dealt": 0,
            "lift": 0.0, "speed": 0.0, "shake": 0.0, "slide": 0.0, "flick": 0.0, "wait": 0.0, "gold": 9.0}


def deal(st, x, y, size, tilt, suit, weight=1.0):
    st["cards"].append({"x": x, "y": y, "r": size, "a": tilt, "suit": suit, "age": 0.0, "w": weight, "gone": 0.0})
    st["dealt"] += 1
    st["wait"] = 0.0
    del st["cards"][:-MOST]


def render(f, rgb):
    st, c = f.state, f.colour
    h, p = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cards"].clear()
        st.update(lift=0.0, speed=0.0, gold=9.0)
    busy = s.drive > .45
    n, scene = st["dealt"], s.scene % 4
    st["wait"] += beats
    st["gold"] += beats
    way = -1 if f.reverse else 1

    # --- who plays a card ------------------------------------------------------------
    if s.drop:
        st["gold"] = 0.0
        st["speed"] = 5.2
        # Something must be on the table to jump
        while len(st["cards"]) < 5:
            x, y = SEATS[len(st["cards"])]
            deal(st, x, y, .42, .2 * (-1) ** st["dealt"], SUITS[st["dealt"] % 3])
            st["cards"][-1]["age"] = 1.0
        deal(st, 0.0, -.62, .8 if s.drops % 2 else .95, 0.0 if s.drops % 2 else np.pi / 4, "coin", 1.35)
    elif busy and ear.kick and st["wait"] > .4:
        suit = SUITS[n % 3]
        if scene == 0:
            x, y = SEATS[n % 8]
            deal(st, x, y, .46, .35 * np.sin(2.4 * n), suit)
        elif scene == 1:                                    # left hand, right hand, climbing
            side = 1 if n % 2 else -1
            deal(st, side * .95, -.75 + .5 * (n // 2 % 4), .44, side * .18, suit)
        elif scene == 2:                                    # a fan held at the bottom of the table
            turn = (n % 7 - 3) / 3 * 1.45
            deal(st, 1.12 * np.sin(turn), -.95 + 1.55 * np.cos(turn), .42, -turn, suit)
        else:                                               # four hands: a card and its partner opposite
            x, y = SEATS[n % 8]
            deal(st, x, y, .4, .25, suit)
            deal(st, -x, -y, .4, .25, suit)
        st["speed"] = max(st["speed"], 1.1)
    elif busy and ear.snap and st["wait"] > .4:
        side = 1 if n % 2 else -1
        deal(st, side * .55, .55 if n % 4 < 2 else -.35, .52, np.pi / 4 + .1 * side, "sword")
        st["shake"] = side
    elif not busy and h.note and st["wait"] > 1.9:
        x, y = SEATS[n * 3 % 8]
        deal(st, x, y, .5, .2 * np.sin(n), SUITS[n % 3], .8)

    # --- the table ---------------------------------------------------------------------
    st["speed"] -= 7.5 * beats
    st["lift"] += st["speed"] * beats
    if st["lift"] < 0:
        st["lift"], st["speed"] = 0.0, 0.0
    st["shake"] *= np.exp(-beats / .35)
    st["slide"] += way * beats * .05 * (1 - s.drive)
    st["flick"] = 1.0 if h.note else st["flick"] * np.exp(-beats / .5)
    keep = (MOST if st["gold"] < 4 else 4) if busy else 2
    alive = min(1.0, 4 * f.energy)

    px, py = st["x"], st["y"]
    ink, glow = np.zeros(p.n, np.int8), np.zeros(p.n, np.float32)
    count = len(st["cards"])
    for i, card in enumerate(st["cards"]):
        card["age"] += beats
        if count - i > keep:
            card["gone"] += beats
        fade = np.clip(1 - card["gone"] / 2, 0, 1)
        if fade <= 0:
            continue
        age, top = card["age"], i == count - 1
        fall = np.clip(1 - age / .22, 0, 1)               # it closes in from outside, then lands
        big = card["r"] * (1 + 1.3 * fall * fall)
        hop = 0.0 if top else st["lift"] * (1 + .22 * (i % 3))
        spin = card["a"] + (0 if top else st["lift"] * .5 * (-1) ** i) + .1 * st["shake"] * (-1) ** i
        cx, cy = card["x"], card["y"] + hop
        if not busy:                                      # the quiet: cards slide round the table
            a, b = np.cos(st["slide"] * 6), np.sin(st["slide"] * 6)
            cx, cy = cx * a - cy * b, cx * b + cy * a
        ca, sa = np.cos(spin), np.sin(spin)
        near = np.flatnonzero((np.abs(px - cx) < 1.5 * big) & (np.abs(py - cy) < 1.5 * big))
        dx, dy = px[near] - float(cx), py[near] - float(cy)
        u, v = dx * float(ca) + dy * float(sa), dy * float(ca) - dx * float(sa)
        gap = np.maximum(np.abs(u), np.abs(v)) - float(big)
        on = gap < 0
        near, u, v, gap = near[on], u[on], v[on], gap[on]
        rim = gap > -.075
        suit = ORDER.index(card["suit"])
        if fall > 0.35:
            ink[near[rim]], glow[near[rim]] = 1, .9 * card["w"]   # still in the air: only its outline
            continue
        hit = np.exp(-max(0.0, age - .15) / .55)
        body = (.30 + .95 * hit) * card["w"] * fade
        # Hard pips, so that a card isn't a plain block: bars on a sword, a hole in a coin
        if card["suit"] == "sword":
            mark = np.abs((u / big * 2.5) % 1.0 - .5) < .13
        elif card["suit"] == "coin":
            mark = np.abs(np.hypot(u, v) / big - .62) < .09
        else:
            mark = np.abs(np.abs(v) / big - .45) < .08
        ink[near] = 2 + suit                               # the new card hides what's under it
        shine = (.45 + .5 * hit + .7 * st["flick"] * top) * fade * card["w"]
        ink[near[rim]] = 6 + suit
        glow[near] = np.where(rim, min(1.3, shine), np.where(mark, .05, 1.0) * body)
    deep = st["depth"] + st["through"] * np.clip(1.5 - st["gold"] / 4, 0, 1)
    rgb += st["paint"][ink] * (glow * deep * alive)[:, None]

    # The bass drums its fingers on the edge of the table
    edge = (p.y < -.88) & (np.abs(p.x) < .12 + .95 * ear.rumble) & (glow < .05)
    rgb += c["felt"] * (edge * st["depth"] * alive * (.25 + 1.1 * ear.rumble) * max(.25, s.drive))[:, None]
    rgb *= s.light

    # The first card, slammed: a shock of gold runs up both front posts ahead of the pile
    if st["gold"] < 2.5:
        reach = -1 + 2.3 * st["gold"]
        crest = np.clip(1 - np.abs(p.y - reach) / .16, 0, 1) * p.post
        rgb += c["coin"] * (crest * st["depth"] * 1.4 * s.hero_light)[:, None]
