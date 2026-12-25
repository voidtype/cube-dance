"""A masquerade. Each side of the cube can be a masked face: two eyes in its corners, a mouth on the opposite rail.

Faces.    Four guests, each with a colour and a cut of eye: gold almonds, crimson diamonds, jade
          rounds, violet slits. The voice is the hero: whoever has the floor opens a mouth on every
          syllable, while the others look sideways at them. A new breath passes the word on.
Intro.    Black. One pair of eyes opens and glances on the beat, then the guest across the room.
Dissolve. In the breakdown the faces crumble into gold dust, and one mouth goes on singing.
Drop 1.   The mask comes off: the whole cube wears tilted gold and crimson
          bands, and an edge slides them off to show the faces underneath.
          Then they swap partners, eyes stepping one way round and mouths the other, so nobody
          keeps their own smile. Later scenes hide and reveal them behind a turning mask.
Drop 2.   The heads roll. Each face tumbles a quarter turn at a time, eyes over mouth, against its
          neighbour. Later the room thins out and two tumbling guests face each other across a dark room.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "SHELLS, Boris Brejcha - Be OK (Extended Mix)", "artist": "", "bpm": 125, "seconds": 180}
SWATCHES = {"gold": "#ffa81c", "crimson": "#ff0a2e", "jade": "#00e59a", "violet": "#7a22ff",
            "ivory": "#ffe9c4"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "faces": Knob(1.0, 0.1, 1.3), "dust": Knob(0.8, 0, 1.2)}
PADS = {"unmask": Pad("fire", "gold"), "wink": Pad("fire", "ivory"), "dissolve": Pad("hold", "violet")}
GUESTS = ("gold", "crimson", "jade", "violet")
CORNER = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)  # round a face from its bottom left


def setup(cube):
    at = Place(cube)
    # Round the four sides: whole numbers in the middle of each, halves at the posts
    flat = np.where(np.abs(at.x) >= np.abs(at.z), np.where(at.x > 0, at.z / 2, 2 - at.z / 2),
                    np.where(at.z > 0, 1 - at.x / 2, 3 + at.x / 2))
    big = np.maximum(np.abs(at.x), np.abs(at.z))
    wall = np.flatnonzero(big > 0.91)
    return {"hero": Hero("voice", 300, 900), "score": Score(), "at": at, "whole": (flat % 4).astype(np.float32),
            "wall": wall, "ring": (flat % 4)[wall].astype(np.float32), "height": at.y[wall].astype(np.float32), "xyz": np.asarray(cube.xyz, np.float32),
            "open": np.zeros(4), "gaze": np.zeros(4), "say": np.zeros(4), "wide": 0.5,
            "talk": 0, "words": 0, "eyes": 0.0, "eyes_to": 0, "roll": np.zeros(4), "roll_to": np.zeros(4),
            "wink": np.zeros(4), "dust": 0.0, "fall": 0.0, "blade": 9.0, "turn": 0.0, "look": 0, "blink": 0.0}


def on_square(q, inset):
    """A point on the rim of a face. 0 is the middle of the bottom, 1 the right side, 2 the top."""
    k = (q + 0.5) % 4
    i = int(k)
    return inset * (CORNER[i] + (CORNER[(i + 1) % 4] - CORNER[i]) * (k - i))


def window(st, j, shift):
    """The lights on the side where guest j is now, and where they are on it (-1 to 1)."""
    u = 2 * ((st["ring"] - j - shift + 2) % 4 - 2)
    near = np.flatnonzero(np.abs(u) < 1.06)
    return st["wall"][near], u[near], st["height"][near]


def eyes(st, j, shift, roll, lid, gaze, size=1.0):
    """Two eyes of guest j, moved round the cube by shift and tumbled by roll quarter turns."""
    idx, u, v = window(st, j, shift)
    turn = roll * np.pi / 2
    tx, ty = np.cos(turn), np.sin(turn)
    out = np.zeros(len(u), np.float32)
    for side in (1.5, 2.5):
        cx, cy = on_square(side + roll, 0.80)
        dx, dy = u - cx - tx * gaze * 0.20, v - cy - ty * gaze * 0.20
        a, b = (dx * tx + dy * ty) / size, (dy * tx - dx * ty) / size
        lean = (1 if side < 2 else -1)
        if j == 0:  # almond, tilted up at the outside
            d = (np.abs(a) / 0.40) ** 1.5 + np.abs(b - 0.35 * lean * a) / (0.26 * lid + 1e-3)
        elif j == 1:
            d = np.abs(a) / 0.36 + np.abs(b) / (0.40 * lid + 1e-3)
        elif j == 2:
            d = np.hypot(a / 0.29, b / (0.29 * lid + 1e-3))
        else:
            d = np.maximum(np.abs(a) / 0.40, np.abs(b - 0.08) / (0.15 * lid + 1e-3))
        out = np.maximum(out, np.clip((1 - d) * 5, 0, 1))
    return idx, out * min(1.0, lid * 4)


def mouth(st, j, shift, roll, width, smile=0.0):
    """A stroke along the rim opposite the eyes. A smile runs up past the corners."""
    idx, u, v = window(st, j, shift)
    rim = np.maximum(np.maximum(np.abs(u), np.abs(v)), 1e-3)
    un, vn = u / rim, v / rim
    q = np.where(np.abs(v) >= np.abs(u), np.where(v < 0, un / 2, 2 - un / 2), np.where(u > 0, 1 + vn / 2, 3 - vn / 2))
    away = np.abs((q - roll + 2) % 4 - 2)
    half = 0.40 * width + 0.33 * smile
    return idx, np.clip((half - away) * 22, 0, 1) * (rim > 0.89)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["blade"], st["dust"] = 9.0, 0.0
        st["say"][:] = 0
        st["wink"][:] = 0

    def ease(now, to, slow):  # slow in beats
        return now + (to - now) * (1 - np.exp(-beats / slow))

    dancing = s.storm > 0.5
    second = s.drops >= 2
    scene = s.scene % 3
    waltz = dancing and not second and scene != 1
    tumble = dancing and second and scene != 1
    hiding = dancing and scene == 1

    # --- who has the floor -----------------------------------------------------
    quiet = s.calm > 6 or f.pad["dissolve"].held
    if h.note:
        st["words"] += 1
        if st["words"] >= (9 if quiet else 5):  # a breath's worth, then someone else
            st["words"] = 0
            st["talk"] = (st["talk"] + (2 if s.scene % 2 == 0 else 1)) % 4
        st["say"][st["talk"]] = 1.0
        st["wide"] = 1.0 - 0.75 * float(np.clip(h.pitch, 0, 1))  # high is a small o, low a broad ah
    st["say"] *= np.exp(-beats / 0.7)
    talk = st["talk"]
    if h.on:
        st["say"][talk] = max(st["say"][talk], 0.75 * h.level)

    # --- on the beat: glances, swaps and tumbles ----------------------------------
    if ear.beat:
        st["look"] += 1
        n = st["look"]
        if waltz and n % 2 == 0:
            st["eyes_to"] += way
        if tumble:
            who = [n % 4, (n + 2) % 4] if scene == 0 else [n % 4]
            for j in who:
                st["roll_to"][j] += 1 if j % 2 else -1
        if n % 8 == 5:
            st["wink"][(n // 8) % 4] = 1.0
    if ear.snap and dancing:
        st["blink"] = 1.0
    if f.pad["wink"].pressed:
        st["wink"][:] = 1.0
    if not waltz and abs(st["eyes"] - st["eyes_to"]) < 0.02:
        st["eyes_to"] = 4 * round(st["eyes_to"] / 4)
    if not tumble:
        st["roll_to"] = 4 * np.round(st["roll_to"] / 4)
    st["eyes"] = ease(st["eyes"], st["eyes_to"], 0.28)
    st["roll"] = ease(st["roll"], st["roll_to"], 0.22)
    st["wink"] *= np.exp(-beats / 0.35)
    st["blink"] *= np.exp(-beats / 0.2)

    # --- who is in the room ------------------------------------------------------
    n = st["look"]
    act = min(3, s.opened // 16)
    there = np.zeros(4)
    if quiet:
        there[talk] = 1.0
        if s.drops:  # after the first unmasking somebody listens from across the room
            there[(talk + 2) % 4] = 0.7
    elif waltz or hiding:
        there[:] = 1.0
    elif tumble:
        pair = (n // 8) % 2
        there[[pair, pair + 2]] = 1.0
        if scene == 0:
            there[:] = 1.0
    elif act == 0:
        there[0] = 1.0
    elif act == 1:
        there[[0, 2]] = 1.0
    else:
        a = (n // 8) % 4
        there[[a, (a + (2 if act == 2 else 1)) % 4]] = 1.0
        there[talk] = 1.0
    for j in range(4):
        st["open"][j] = ease(st["open"][j], there[j], 0.35 if there[j] else 0.6)
        turn = (talk - j + 2) % 4 - 2
        look = np.sign(turn) if abs(turn) == 1 else (-1, 0, 1, 0)[(n // 2 + j) % 4]
        st["gaze"][j] = ease(st["gaze"][j], look, 0.12)

    # --- dust: what's left when a face dissolves ------------------------------------
    st["dust"] = ease(st["dust"], float(quiet), 3.0 if quiet else 0.4)
    dust = st["dust"]
    st["fall"] += beats * way * 0.10
    keep = g.grain > 0.72 * dust

    # --- the mask that comes off ----------------------------------------------------
    st["blade"] += beats
    if s.drop or f.pad["unmask"].pressed:
        st["blade"] = 0.0
        st["eyes_to"] = 4 * round(st["eyes_to"] / 4)
    seen = np.ones(g.n, np.float32)
    off = st["blade"]
    if off < 4.5:
        lean = -0.7 if second else 0.7
        p = turned(st["xyz"], yaw=0.6, roll=lean)[:, 1] * (-1 if second else 1)
        front = -1.75 + 4.0 * min(1.0, off / 4) ** 1.2
        seen = np.where(p < front, 1.0, 0.0)
        # Ahead of the edge the whole cube wears the mask: broad crimson and gold bands
        band = ((p - front) / 0.62) % 2
        on = (p > front) * (0.75 + 0.25 * ear.thump)
        rgb += c["gold"] * (on * (band < 0.62))[:, None] + c["crimson"] * (on * (band > 1) * (band < 1.5))[:, None]
    elif hiding:
        st["turn"] += beats * way * (np.pi / 8)
        p = turned(st["xyz"], yaw=st["turn"], roll=0.45 if not second else -0.45)
        seen = np.where(p[:, 0] > 0.15, 0.0, 1.0)  # it hides whoever is under it
        rgb += c["gold"] * (skin(p[:, 0] - 0.15, 0.16) * (0.7 + 0.3 * ear.thump))[:, None]
        lace = (p[:, 0] > 0.15) & (np.abs((p[:, 1] / 0.62) % 1 - 0.5) < 0.16)
        rgb += c["crimson"] * (lace * 0.8)[:, None]

    # --- the guests -----------------------------------------------------------------
    calm_talk = h.shine * (0.25 if dancing else 0.5)
    voice = np.zeros_like(rgb)
    pulse = 0.75 + 0.25 * ear.thump * s.drive
    for j, name in enumerate(GUESTS):
        here = st["open"][j]
        if here < 0.02 and st["say"][j] < 0.02:
            continue
        lid = here * (1 - 0.92 * st["wink"][j]) * (1 - 0.6 * st["blink"]) * (0.8 + 0.35 * ear.thump * s.drive)
        lid *= 1 - 0.55 * dust
        speaking = j == talk
        roll = st["roll"][j]
        at, e = eyes(st, j, st["eyes"], roll, lid, st["gaze"][j], 1.25 if dancing else 1.12)
        rgb[at] += c[name] * (e * seen[at] * keep[at] * k["faces"] * alive * pulse * (1 if speaking else 1 - calm_talk))[:, None]
        # Nobody keeps their own smile: mouths go round the other way
        lips = 0.22 + (0.55 if dancing else 0.0)
        smile = 0.9 * ear.thump * dancing
        if dancing or act >= 1 and not quiet:
            at, m = mouth(st, j, -st["eyes"], roll, lips, smile)
            rgb[at] += c[name] * (m * seen[at] * here * k["faces"] * alive * (0.95 if dancing else 0.65)
                              * (1 - calm_talk))[:, None]
        say = st["say"][j]
        if say > 0.03:
            at, m = mouth(st, j, -st["eyes"], roll, 0.25 + (0.4 + 0.6 * st["wide"]) * say, 0.5 * st["wide"] * say)
            voice[at] += (c["ivory"] * 0.6 + c[name] * 0.4) * (m * min(1.0, 1.4 * say))[:, None]

    if dust > 0.02:
        # Motes rise off the face in short dashes, and hang there
        lift = (g.up * 1.2 - st["fall"] * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
        mote = (lift < 0.05) * (0.5 + 0.5 * np.sin(6.28 * (g.lane * 3 + st["fall"] * 2)))
        rgb += c["gold"] * (mote * dust * k["dust"] * alive * 0.9)[:, None]
        near = np.abs((st["whole"] - talk + 2) % 4 - 2) < 0.54
        spark = (g.grain * 9 + st["fall"] * 3) % 1 < 0.10
        rgb += c[GUESTS[talk]] * (spark * near * g.corner * dust * k["dust"] * alive * 0.7)[:, None]

    rgb *= s.light
    rgb += voice * (k["voice"] * alive * s.hero_light)
    np.minimum(rgb, 1.0, out=rgb)
