"""A silver dollar walked across four mahogany knuckles, by somebody who cheats.

The knuckles are four fat ridges on the front top edge. On every beat the coin tips end over end
onto the next one, slides under the thumb (down the post, along the floor, up the other side) and
comes round again. A scratch flicks it back a knuckle with a glint. After a while there's a brass one
going the other way, and a second hand round the side. The drop is the fist: every ridge rushes into the near top corner and
shuts there, it opens empty, and the money pours out of the far bottom corner instead. Later the
trick goes all round the top of the cube, and one huge coin is tossed through the middle of it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Tricka Technology (feat. T.C. Izlam)", "artist": "A.Skillz/Krafty Kuts/T.C. Izlam",
        "bpm": 101.85, "seconds": 294}
SWATCHES = {"wood": "#8a2a0c", "lamp": "#ff6a1c", "silver": "#c9dcff", "glint": "#ffffff", "brass": "#ffd400"}
KNOBS = {"silver": Knob(1.0, 0.2, 1.5), "wood": Knob(0.8, 0.0, 1.4)}
PADS = {"scratch": Pad("fire", "silver"), "fist": Pad("fire", "wood")}


def lap(p, q):
    """Once round a square, 0 to 4: along the top, down the right, back along the bottom, up."""
    m = np.maximum(np.maximum(np.abs(p), np.abs(q)), 1e-3)
    a, b = p / m, q / m
    top, right, low = b >= np.abs(a), a >= np.abs(b), -b >= np.abs(a)
    return np.where(top, (a + 1) / 2, np.where(right, 1 + (1 - b) / 2, np.where(low, 2 + (1 - a) / 2, 3 + (b + 1) / 2)))


def setup(cube):
    x, y, z = cube.xyz.T
    front = np.flatnonzero(z > 0.95)
    side = np.flatnonzero(x > 0.95)
    crown = np.flatnonzero(y > 0.95)
    far = np.stack([np.abs(cube.xyz - c).sum(axis=1) / 2.6 for c in cube.corner_xyz]).astype(np.float32)
    return {
        "hero": Hero("stab", 500, 2000), "score": Score(),
        "front": front, "hand": (lap(x[front], y[front]) * 4 % 16).astype(np.float32),  # in knuckles
        "side": side, "other": (lap(-z[side], y[side]) * 4 % 16).astype(np.float32),
        "crown": crown, "table": (lap(x[crown], z[crown]) * 4 % 16).astype(np.float32),
        "far": far, "strip": np.concatenate([np.full(r.stop - r.start, i % 3) for i, r in enumerate(cube.runs)]),
        "step": 0, "pos": 0.0, "walk": 0.0, "press": np.zeros(16, np.float32),
        "jerk": 0.0, "glint": 0.0, "last": 9.0, "pour": 0.0, "fist": 99.0, "spin": 0.0, "turn": 0.0, "second": 0.0,
    }


def coin(place, at, reach=0.46):
    """A coin on a row of knuckles 1 apart. Whole numbers lie flat, halves stand on edge."""
    k, e = np.floor(at), at % 1.0
    middle = k + 0.5 + (1 - np.cos(np.pi * e)) / 2
    half = 0.10 + (reach - 0.10) * abs(np.cos(np.pi * e))
    gap = np.abs((place - middle + 8) % 16 - 8)
    return np.clip((half - gap) * 14 + 0.5, 0, 1), 1 - abs(np.cos(np.pi * e))


def under_thumb(n):
    """Beats of the trick to a place round the hand: four slow knuckles, then three quick sides."""
    n = n % 8
    return n if n < 4 else 4 + 3 * (n - 4)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(jerk=0.0, glint=0.0, fist=99.0, pos=float(st["step"]))

    # --- hands and ears ---------------------------------------------------------
    st["last"] += beats
    if (h.note and st["last"] > 0.9) or f.pad["scratch"].pressed:
        st["jerk"], st["glint"], st["last"] = 1.0, 1.0, 0.0
    st["jerk"] *= np.exp(-beats / 0.22)
    st["glint"] *= np.exp(-beats / 0.35)
    if ear.beat:
        st["press"][st["step"] % 16] = 1.0
        st["step"] += 1
    st["pos"] += (st["step"] - st["pos"]) * (1 - np.exp(-beats / 0.17))
    st["press"] *= np.exp(-beats / 0.6)
    if s.drop or f.pad["fist"].pressed:
        st["fist"] = 0.0
    st["fist"] = min(99.0, st["fist"] + beats)
    fist, pos = st["fist"], st["pos"] - st["jerk"]
    big = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    small = 1 - big
    if fist < 32:
        big, small = 1.0, 0.0
    # A second coin, and nobody saw it arrive
    st["second"] += ((s.opened > 28 or s.drops > 0) - st["second"]) * (1 - np.exp(-beats / 0.5))

    # --- the trick, small: one hand, on the front of the cube -------------------
    if small > 0.02:
        landed = np.zeros(16, np.float32)
        for n in range(4):
            landed[n] = st["press"][n::8].max()
        for idx, at, way, tone, much in ((st["front"], st["hand"], 1, "silver", 1.0),
                                         (st["side"], st["other"], -1, "brass", st["second"]),
                                         (st["front"], st["hand"], -1, "brass", st["second"])):
            if much < 0.02:
                continue
            if tone == "silver" or idx is st["side"]:  # each hand has its own ridges
                knuckle = np.minimum(at.astype(int), 15)
                pressed = landed[knuckle] if way > 0 else landed[(3 - knuckle) % 16]
                ridge = (at < 4) * (np.abs(at % 1 - 0.5) < 0.37)
                glow = ridge * (0.50 + 0.30 * ear.rumble + 0.6 * pressed)
                warm = c["wood"] + (c["lamp"] - c["wood"]) * (0.7 * pressed)[:, None]
                rgb[idx] += warm * (glow * small * much * k["wood"] * alive)[:, None]
            here = under_thumb(pos if way > 0 else 3 - pos)
            shape, edge = coin(at, here)
            shine = (0.9 + 0.5 * edge + 0.6 * st["glint"]) if here < 4 else 0.6
            on = (shape * small * much * shine * s.hero_light * k["silver"] * alive)[:, None]
            rgb[idx] = rgb[idx] * (1 - np.minimum(on, 1)) + (c[tone] + (c["glint"] - c[tone]) * st["glint"]) * on

    if big > 0.02:
        scene = s.scene % 4 if s.drops < 2 else (0, 2, 1, 3)[s.scene % 4]
        pour_from = ((0,), (4, 1), (0, 6), (2, 4))[max(0, s.drops - 1) % 4]
        # The money runs on, and a scratch drags it back
        st["pour"] += beats * (0.55 + 0.45 * ear.rumble)
        run = st["pour"] - 0.45 * st["jerk"]

        if scene in (0, 3):  # it pours out of a corner nobody was looking at
            if scene == 3:
                pour_from = (7, 0)
            for j, corner in enumerate(pour_from):
                gd = st["far"][corner]
                lane = gd * 2.6 - run * 2.6 + 0.33 * st["strip"]
                n = np.floor(lane)
                tip = np.abs(np.cos(np.pi * (0.5 * gd + 0.37 * n)))  # each coin is seen at its own angle
                piece = np.abs(lane - n - 0.5) < 0.15 + 0.24 * tip
                reach = np.clip((fist - 0.25) * 1.3 - gd, 0, 0.2) * 5
                thin = np.clip(1.9 - gd, 0.0, 1.0) if len(pour_from) == 1 else np.clip(1.5 - gd, 0, 1)
                lit = piece * reach * thin * (0.55 + 0.45 * ear.thump + 0.5 * st["glint"]) * big
                rgb += c["silver" if j == 0 else "brass"] * (lit * k["silver"])[:, None]
                spout = (gd < 0.17) * reach * big * (0.5 + 0.5 * ear.thump)
                rgb += c["glint"] * spout[:, None]
        if scene == 1:  # sixteen knuckles, two coins, opposite ways round the top
            idx, at = st["crown"], st["table"]
            ridge = np.abs(at % 1 - 0.5) < 0.37
            hot = st["press"][np.minimum(at.astype(int), 15)]
            rgb[idx] += (c["wood"] * (0.55 + 0.35 * ear.rumble) + c["lamp"] * (0.6 * hot)[:, None]) * (ridge * big * k["wood"])[:, None]
            for way, tone in ((1, "silver"), (-1, "brass")):
                for half in (0, 8):
                    shape, edge = coin(at, way * pos + half + (way < 0), 0.62)
                    on = (shape * big * (0.9 + 0.4 * edge + 0.4 * st["glint"]) * k["silver"])[:, None]
                    rgb[idx] = rgb[idx] * (1 - np.minimum(on, 1)) + c[tone] * on
            # and now and then one slips off the table and drops down a post
            for j, foot in enumerate((1, 5, 4, 0)):
                fall = (pos + j * 2) % 8
                if fall < 1.3:
                    gd = st["far"][foot]
                    rgb += c["silver"] * ((np.abs(1 - gd - fall) < 0.09) * (st["far"][foot ^ 2] < 1.15) * big)[:, None]
        if scene == 2:  # heads or tails: one coin as wide as the cube
            toss = (s.since if s.since < 900 else st["pour"]) % 8 / 8
            st["spin"] += beats * (0.32 + 0.5 * ear.crack)
            st["turn"] += beats * 0.05
            p = turned(f.cube.xyz, yaw=6.283 * st["turn"], pitch=np.pi * (st["spin"] - 0.25 * st["jerk"]), at=(0, -1.0 + 6.4 * toss * (1 - toss), 0))
            thick = np.abs(p[:, 1])
            face = np.clip((0.19 - thick) * 16, 0, 1)
            rim = np.hypot(p[:, 0], p[:, 2])
            tone = np.where((p[:, 1] > 0)[:, None], c["silver"], c["brass"])
            rgb += tone * (face * (rim < 1.95) * big * (0.9 + 0.5 * st["glint"]) * k["silver"])[:, None]
            idx, at = st["front"], st["hand"]  # the hand waits for it
            rgb[idx] += c["wood"] * ((at < 4) * (np.abs(at % 1 - 0.5) < 0.37) * 0.6 * big * k["wood"])[:, None]

    rgb *= s.light

    # --- the fist ---------------------------------------------------------------
    if fist < 3.2:
        corner = (7, 3, 7, 3)[max(0, s.drops - 1) % 4]
        gd = st["far"][corner]
        shut = min(1.0, fist / 0.45)
        if fist < 1.5:  # four ridges a side rush in and pack solid
            size = 1.0 - 0.45 * shut
            gaps = (gd / size * 4 % 1 < 0.70 + 0.35 * shut) * (gd < size)
            rgb += (c["wood"] + (c["lamp"] - c["wood"]) * (0.35 + 0.5 * (1 - shut))) * (gaps * 1.15)[:, None]
        else:  # it opens, and there's nothing in it
            out = (fist - 1.5) / 1.7
            ring = (np.abs(gd - 0.15 - 0.85 * out) < 0.07) * (1 - out)
            rgb += c["lamp"] * ring[:, None]
    np.minimum(rgb, 1.0, out=rgb)
