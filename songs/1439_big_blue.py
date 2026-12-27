"""A blue whale going by, too big to fit in the frame. At first there's only black water, and then an edge of
cobalt light that bends round something: the light is outside it and the animal is the darkness, a slow flank
sliding through the cube from one side to the other. Each clear note is its song, a thin turquoise ring that
runs down that dark body from the head to the tail. While the drums play each kick shoves the light outwards and
each snare is a breath: white spray bursting open along the roof from a blowhole that swims with it. In the breakdown it stops beside us and one calm gold eye,
the size of a dinner plate, opens round a corner, looks about, and blinks.
At the drop the tail comes last: one huge flat blade, white along its edge and with its tips trailing, that
sweeps from the roof to the floor and drags all the blue down after it, then hauls it up again, a stroke
every bar, with the snare throwing spray up and down the posts from wherever the blade is. In the second drop a calf swims beside its mother, a small pale tail beating against the big one."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Big Blue", "artist": "Brookes Brothers", "bpm": 174.0, "seconds": 294}
SWATCHES = {"cobalt": "#0a35ff", "foam": "#d2efff", "song": "#12dcc8", "eye": "#ffb43c"}
KNOBS = {"blue": Knob(1.0, 0.3, 1.4), "song": Knob(1.0, 0.0, 1.4)}
PADS = {"tail": Pad("fire", "foam"), "eye": Pad("hold", "eye")}
LONG, HIGH, WIDE = 3.4, 1.20, 2.40  # half the whale, in metres
BINS, REACH = 128, 2.1


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    eye = []
    for k in (7, 3):  # the two roof corners the crowd sees
        d = p - np.asarray(cube.corner_xyz[k], np.float32)
        idx = np.flatnonzero(np.linalg.norm(d, axis=1) < 0.95)
        eye.append((idx, d[idx]))
    return {"hero": Hero("lead", 370, 1500), "score": Score(), "at": at, "p": p, "eyes": eye,
            "strand": (0.35 + 0.65 * (at.lane > 0.45)).astype(np.float32), "bins": np.linspace(-REACH, REACH, BINS),
            "swim": 0.0, "pass": 0, "rings": [], "wake": np.zeros((2, BINS)), "stroke": 0.0, "level": np.array([REACH, -REACH]),
            "open": 0.0, "blink": 9.0, "look": np.zeros(2), "look_to": np.zeros(2), "tail": 0.0, "act": 0, "gone": 999.0, "whale": 0.0,
            "breath": 9.0, "struck": 0.0}


def render(f, rgb):
    st, c, p, at = f.state, f.colour, f.state["p"], f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda n: 1 - np.exp(-beats / n)
    if f.discontinuity:
        st["rings"], st["act"], st["gone"], st["tail"] = [], 0, 999.0, 0.0
        st["wake"][:] = 0
    st["gone"] += beats
    if s.drop and (st["gone"] > 100 or not st["act"]):
        st["act"], st["gone"] = st["act"] + 1, 0.0
    storm = s.storm if s.since < 900 else 0.0
    blue = f.knob["blue"]

    # --- which part of it is going by ---------------------------------------------------------
    resting = s.calm > 14 and storm < 0.4 and f.energy > 0.04 or f.pad["eye"].held
    flank = storm > 0.5 and s.scene % 3 == 1  # it rolls past again in the middle of a drop
    tail = (storm > 0.5 and not flank) or f.pad["tail"].pressed
    st["tail"] += (tail - st["tail"]) * (1.0 if s.drop or f.pad["tail"].pressed else ease(1.5))
    st["whale"] += ((not tail) - st["whale"]) * (1.0 if s.drop else ease(3.0))
    st["swim"] += beats / (32 if flank else 64 - 32 * s.drive) * (0.12 if resting and 0.42 < st["swim"] < 0.6 else 1.0)
    if st["swim"] >= 1:
        st["swim"], st["pass"] = 0.0, st["pass"] + 1
    if s.drop:
        st["stroke"], st["wake"][:], st["swim"] = 0.05, 0.0, 0.0
        st["level"][:] = REACH, -REACH

    st["breath"] += beats
    if ear.snap and s.drive > 0.4:
        st["breath"], st["struck"] = 0.0, float(st["level"][0])
    puff = float(np.exp(-st["breath"] * 1.7)) * s.drive if st["breath"] < 3 else 0.0
    shove = ear.thump * s.drive

    # --- the flank: a darkness with cobalt light bending round it ---------------------------------
    if st["whale"] > 0.02:
        ahead, side = (at.x * 1.35 if st["pass"] % 2 == 0 else at.x * -1.35), at.z * 1.35
        nose = 0.1 + st["swim"] * (2 * LONG - 0.2)  # where the head is. Some of it is always in the frame
        body = (ahead - nose + LONG) / LONG  # 1 at the head, 0 amidships, -1 at the tail
        girth = np.sqrt(np.clip(1 - body * body, 0, 1))
        tip = 0.18 * np.sin(st["swim"] * 19)
        off = np.hypot((p[:, 1] + 0.10 - tip * body) / HIGH, side / WIDE) - girth
        reach = np.abs(body) < 1.12
        near = float(np.clip(min(st["swim"], 1 - st["swim"]) * 24, 0, 1))  # it comes out of the dark, and goes
        k = near * st["whale"]
        idx = np.flatnonzero(reach & (off > -0.02) & (off < 0.27 + 0.2 * shove))
        o = off[idx]
        glow = np.where(o < 0, 0.0, np.clip(1.35 * np.exp(-o * (5.0 - 2.2 * shove)) - 0.35, 0, 1))
        lip = np.clip(1.4 - np.abs(o - 0.03 - 0.18 * shove) / 0.06, 0, 1)
        rgb[idx] += (c["cobalt"] * (glow * (0.85 + 0.45 * shove))[:, None] + c["foam"] * (lip * 0.35)[:, None]) * (k * blue * (0.75 + 0.35 * ear.rumble))
        if h.note and len(st["rings"]) < 3 and (not st["rings"] or st["rings"][-1][0] < 0.7):
            st["rings"].append([1.0, h.pitch])
        for ring in st["rings"]:
            ring[0] -= beats * 0.17
            idx = np.flatnonzero((np.abs(body - ring[0]) < 0.042) & (off < 0.25))
            band = np.clip(1.5 - np.abs(body[idx] - ring[0]) / 0.028, 0, 1)
            rgb[idx] += c["song"] * (band * k * f.knob["song"] * s.hero_light)[:, None]
        if puff > 0.03:  # it breathes out: spray opens along the roof from the blowhole
            hole = np.clip(nose - 0.35 * LONG, -1.1, 1.1)
            wide = 0.2 + 0.95 * (1 - np.exp(-st["breath"] * 2.5))
            idx = np.flatnonzero((np.abs(ahead - hole) < wide) & (p[:, 1] > 0.95))
            rgb[idx] += c["foam"] * (puff * k)
        st["rings"] = [r for r in st["rings"] if r[0] > -1]

    # --- the tail: one flat blade, and the water it pulls along -------------------------------------
    st["stroke"] = (st["stroke"] + beats / 4) % 1.0
    if st["tail"] > 0.02:
        turn = s.scene % 6 >= 2
        span_, along = (at.x, at.z) if turn else (at.z, at.x)
        calf = st["act"] >= 2
        for one in range(2 if calf else 1):
            phase = (st["stroke"] + 0.5 * one) % 1.0
            # Down hard, then up
            go = phase / 0.42 if phase < 0.42 else 1 - (phase - 0.42) / 0.58
            go = go * go * (3 - 2 * go)
            was, now = st["level"][one], 1.27 - 2.54 * go
            st["level"][one] = now
            bins, wake = st["bins"], st["wake"][one]
            # What's lit falls after the blade and fades
            pull = np.clip((now - was), -0.4, 0.4) * 0.45
            wake[:] = np.interp(bins - pull, bins, wake) * np.exp(-beats / 2.2)
            wake[(bins >= min(was, now) - 0.02) & (bins <= max(was, now) + 0.02)] = 1.0
            if one:  # the calf keeps to one side of her
                here = along > 0.45
                level = p[:, 1] - 0.22 * np.square(span_)
                size, k = 0.10, st["tail"]
            else:
                here = along < 0.45 if calf else np.ones(at.n, bool)
                level = p[:, 1] - 0.55 * np.square(span_) * (1 if phase < 0.42 else -1) * np.sin(np.pi * go)
                size, k = 0.21 + 0.09 * ear.thump, st["tail"]
            tow = np.interp(level, bins, wake).astype(np.float32) * here * st["strand"]
            idx = np.flatnonzero(tow > 0.03)
            rgb[idx] += (c["song"] if one else c["cobalt"]) * (np.minimum(tow[idx], 1) ** 1.3 * (0.95 + 0.3 * ear.rumble) * k * blue)[:, None]
            gap = np.abs(level - now)
            idx = np.flatnonzero((gap < size) & here)
            blade = np.clip((size - gap[idx]) * 30, 0, 1) * k
            rgb[idx] *= (1 - 0.8 * blade)[:, None]
            rgb[idx] += c["foam"] * (blade * (0.72 + 0.28 * ear.crack))[:, None]
        if puff > 0.03:  # spray thrown both ways from where the blade was
            fly = np.abs(np.abs(p[:, 1] - st["struck"]) - 0.25 - 1.6 * st["breath"])
            idx = np.flatnonzero((fly < 0.17) & at.post)
            rgb[idx] += c["foam"] * (0.9 * puff * st["tail"])
        # Its song still carries, a ring of light round the fluke's own depth
        if h.shine > 0.05:
            sing = np.clip(1.5 - np.abs(np.abs(at.y) * 1.35 - 0.35 - 0.8 * h.pitch) / 0.05, 0, 1) * at.post
            rgb += c["song"] * (sing * h.level * h.shine * st["tail"] * f.knob["song"] * 0.9)[:, None]
    rgb *= s.light

    # --- the eye --------------------------------------------------------------------------------
    st["open"] += (float(resting) - st["open"]) * ease(3.0 if resting else 0.8)
    st["blink"] += beats
    if st["open"] > 0.02:
        if st["blink"] > 15 and (h.note or st["blink"] > 22):
            st["blink"] = 0.0
        if h.note:
            st["look_to"] = f.cube.rng.uniform(-0.13, 0.13, 2)
        st["look"] += (st["look_to"] - st["look"]) * ease(0.8)
        lid = st["open"] * (1 - np.exp(-np.square((st["blink"] - 0.6) / 0.35)))
        idx, d = st["eyes"][st["pass"] % 2]
        far = np.sqrt(np.square(d).sum(axis=1))
        pupil = np.sqrt(np.square(d - np.float32([st["look"][0], st["look"][1], -st["look"][0]])).sum(axis=1))
        seen = np.clip((0.90 * lid - np.abs(d[:, 1])) * 14, 0, 1)
        iris = np.clip((0.80 - far) * 12, 0, 1) * np.clip((pupil - 0.36) * 12, 0, 1)
        rim = np.clip(1.5 - np.abs(far - 0.86) / 0.04, 0, 1)
        rgb[idx] *= (1 - np.clip((0.95 - far) * 20, 0, 1) * st["open"])[:, None]
        rgb[idx] += (c["eye"] * (iris * (0.55 + 0.45 * h.level))[:, None] + c["foam"] * (rim * 0.5)[:, None]) * (seen * s.hero_light)[:, None]
    f.light("tail", c["foam"], 0.2 + 0.8 * storm)
