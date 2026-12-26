"""Turtle hatchlings. A pit in one front floor corner boils, and every syllable throws two more tiny
khaki dots out of it. They scramble along the frame for the sea on the far side in fits and starts, on
the kicks, leaving wet tracks in the sand. On the snare a gull's hard shadow cuts across and they freeze.
Before a drop the sea draws right back. Then the first wave takes them all in, and the scuttle turns into
a glide: long shining wakes round the front of the frame in blue-green water, one stroke of the flippers
to a kick. The next wave is a tide from the floor, the last closes from both sides. Between them there's
a new nest in the other corner.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Life - K Lab Remix", "artist": "Opiuo/Gift Of Gab/Syreneiscreamy", "bpm": 175.99, "seconds": 212}
SWATCHES = {"khaki": "#d8b04a", "track": "#8a4a12", "egg": "#fff3cf", "sea": "#00b8a0", "deep": "#0058b0", "foam": "#d8fff6"}
KNOBS = {"scuttle": Knob(1.0, 0.3, 2.0), "tide": Knob(1.0, 0.3, 1.6)}
BINS = 160  # to an edge
# Ways from the nest in corner 1 (front, floor, left) to the sea at the right. Most keep to the front.
WAYS = ([1, 5], [1, 3, 7], [1, 5, 7], [1, 0, 4, 5], [1, 0, 2, 6, 7], [1, 3, 2, 6])
MANY = (5, 6, 4, 3, 3, 3)
LOOPS = ([1, 5, 7, 3, 1], [5, 7, 3, 1, 5], [5, 4, 6, 7, 3, 2, 0, 1, 5])  # where they swim


def lay(cube, corners):
    """The lights along a way through the corners, and which bin of its strip each one shows."""
    idx, pos = [], []
    for k, (a, b) in enumerate(zip(corners, corners[1:])):
        i, along = cube.route(a, b)
        idx.append(i)
        pos.append(k + along)
    return np.concatenate(idx), np.minimum((np.concatenate(pos) * BINS).astype(int), BINS * (len(corners) - 1) - 1)


def setup(cube):
    rng = cube.rng
    xyz = np.asarray(cube.xyz, np.float32)
    nests = [[lay(cube, [c ^ flip for c in w]) for w in WAYS] for flip in (0, 4)]
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": Place(cube), "xyz": xyz, "nests": nests,
            "loops": [lay(cube, w) for w in LOOPS], "ruler": [np.arange(BINS * (len(w) - 1), dtype=np.float32) / BINS for w in WAYS + LOOPS],
            "pos": [rng.random(n) * (len(w) - 1) for n, w in zip(MANY, WAYS)], "new": [np.zeros(n) for n in MANY],
            "own": [rng.random(n) for n in MANY], "wet": np.zeros(cube.n, np.float32), "side": 0, "swim": 0.0, "stroke": 0.0,
            "kick": 0.0, "snap": 0.0, "gull": 9.0, "gulls": 0, "wave": 9.0, "sea": 0.6, "swell": 0.0, "pit": 0, "next": 0,
            "bubbles": [], "count": 0}


def render(f, rgb):
    m, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, dt, up = s.ear, f.dt, s.drive
    beats = dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        m["bubbles"].clear()
        m["wet"][:] = 0
        m["wave"] = m["gull"] = 9.0
    alive = min(1.0, 4 * f.energy)
    under = s.storm > 0.7  # in the water
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-dt / (0.5 * s.span))
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-dt / (0.6 * s.span))
    kick, snap = float(m["kick"]), float(m["snap"])
    if s.drop:
        m["wave"] = 0.0
    m["wave"] += beats / 3
    if not under and s.drops:
        m["side"] = s.drops % 2
    toward = -1.0 if m["side"] else 1.0  # which side the sea is on
    m["swell"] += beats * (0.10 + 0.30 * ear.rumble * up)

    # --- the water: how far it has come up the beach ---
    way = (s.drops - 1) % 3 if s.drops else 0
    reach = (at.x * toward, -at.y, np.abs(at.x))[way] if under else at.x * toward  # 1 is where it comes from
    if under:
        goal = -1.5
    elif s.togo < 10:
        goal = 1.25  # the sea draws back before the wave
    else:
        goal = 0.80 - 0.42 * ear.rumble * up * f.knob["tide"]
    m["sea"] = 1.2 - 2.7 * min(1.0, m["wave"]) if m["wave"] < 1 else m["sea"] + (goal - m["sea"]) * (1 - np.exp(-dt / (0.18 if up > 0.4 else 0.7)))
    line = float(m["sea"])
    wet = reach > line
    roll = (at.y * 1.5 + 0.7 * at.x * toward - 0.8 * at.z - m["swell"]) % 1.0 if not (under and s.scene % 3 == 1) else (at.around * 2 + 0.55 * at.y - 0.6 * m["swell"]) % 1.0
    night = under and s.scene % 3 == 2
    band = (roll < (0.26 + 0.14 * kick)).astype(np.float32) * (0.35 if night else 1)
    rgb += c["deep"] * (wet * band * alive * (0.42 + 0.34 * ear.rumble + 0.2 * kick))[:, None]
    rgb += c["sea"] * (wet * (roll < 0.07 + 0.06 * kick) * alive * (0.30 if night else 0.75))[:, None]
    foam = np.clip((0.10 + 0.07 * kick + 0.12 * (m["wave"] < 1) - np.abs(reach - line)) * 14, 0, 1)
    rgb += c["foam"] * (foam * alive * (1.1 if m["wave"] < 1.2 else 0.55 + 0.4 * kick))[:, None]
    if under and s.since > 4:  # and the next waves of the set, one every two bars
        crest = 1.4 - 2.8 * ((s.since % 8) / 5)
        rgb += c["foam"] * (np.clip((0.12 - np.abs(reach - crest)) * 14, 0, 1) * (0.35 if night else 0.8))[:, None]

    khaki, white = np.zeros(at.n, np.float32), np.zeros(at.n, np.float32)
    if not under:
        # --- the beach ---
        frozen = m["gull"] < 1.0
        if ear.snap and m["gull"] > 1.5 and up > 0.4:
            m["gull"], m["gulls"] = 0.0, m["gulls"] + 1
        m["gull"] += beats / 2
        pace = beats * f.knob["scuttle"] * (0.05 + (0.10 + 0.42 * kick) * up) * (0.15 if frozen else 1)
        if h.note:
            for _ in range(2):  # each syllable hatches two
                k = m["next"] = (m["next"] + 1) % len(WAYS)
                far = int(m["pos"][k].argmax())
                m["pos"][k][far], m["new"][k][far] = 0.0, 1.0
        nest = m["nests"][m["side"]]
        for k, (idx, cell) in enumerate(nest):
            ruler, pos, own = m["ruler"][k], m["pos"][k], m["own"][k]
            dash = 0.35 + 1.3 * (np.sin(7 * own * 6 + 0.9 * ear.beats + 17 * own) > -0.2)  # fits and starts
            pos += pace * dash
            end = len(ruler) / BINS
            gone = pos > end - 0.02
            pos[gone] = 0.0 if up > 0.4 else end + 1  # when it's loud the nest never runs dry
            m["new"][k] *= np.exp(-dt / (1.6 * s.span))
            flap = 0.045 * (1 if (m["count"] // 4) % 2 else -1)
            gap = np.abs(ruler[:, None] - pos)
            legs = np.abs(ruler[:, None] - pos - flap * (0 if frozen else 1))
            shape = np.maximum(np.clip(3.4 - gap * 110, 0, 1), 0.7 * np.clip(2.0 - legs * 90, 0, 1))
            khaki[idx] = np.maximum(khaki[idx], shape.max(1).astype(np.float32)[cell])
            fresh = (np.clip(4.0 - gap * 90, 0, 1) * m["new"][k]).max(1)
            white[idx] = np.maximum(white[idx], fresh.astype(np.float32)[cell])
        m["count"] += 1
        m["wet"] *= float(np.exp(-beats / (0.55 + 1.5 * (1 - up))))
        np.maximum(m["wet"], khaki * 0.9, out=m["wet"])
        rgb += c["track"] * (m["wet"] * ~wet * alive * (0.55 + 0.25 * kick))[:, None]
        # The pit boils
        home = f.cube.corner_xyz[1 ^ (4 if m["side"] else 0)]
        near = ball(m["xyz"] - home, 0.36 + (0.26 * kick + 0.12 * snap) * up + 0.15 * h.shine)
        m["pit"] += int(ear.beat or h.note)
        clods = np.sin(23 * m["xyz"][:, 0] + 2.4 * m["pit"]) * np.sin(21 * m["xyz"][:, 1] - 1.7 * m["pit"]) + np.sin(19 * m["xyz"][:, 2] + m["pit"]) > 0
        pit = (near < 0).astype(np.float32)
        rgb += c["track"] * (pit * 0.9 * alive)[:, None] + c["khaki"] * (pit * clods * (0.35 + 0.6 * kick) * alive)[:, None]
        rgb += c["khaki"] * (skin(near, 0.07) * kick * up)[:, None]
        # The gull: its shadow puts out whatever it covers, between pale hard wing edges
        if m["gull"] < 1.0:
            go = 1.9 - 3.8 * float(m["gull"])
            go *= 1 if m["gulls"] % 2 else -1
            wing = np.abs(at.y - 0.35 * go * (1 if m["gulls"] % 4 < 2 else -1) - 0.55 * np.abs(at.x - go) + 0.25) - 0.42
            span = np.maximum(wing, np.abs(at.x - go) - 0.95)
            rgb *= (span > 0)[:, None]
            rgb += c["foam"] * (np.clip((0.09 - np.abs(span)) * 20, 0, 1) * (at.z > -0.5) * 0.9 * up)[:, None]
    else:
        # --- the glide ---
        m["swim"] += beats * (0.16 + 0.55 * kick) * f.knob["scuttle"]
        rgb *= (1 - 0.35 * kick) if not night else 1
        for k, (idx, cell) in enumerate(m["loops"]):
            ruler = m["ruler"][len(WAYS) + k]
            size = len(ruler) / BINS
            turn = -1.0 if k == 1 else 1.0
            school = (2, 2, 3)[k]
            behind = (turn * (m["swim"] * (1.0, 0.7, 1.25)[k] - ruler)) % (size / school)
            shell = np.clip(3.0 - np.abs(behind - 0.10) * 50, 0, 1)
            fins = np.clip(2.0 - np.abs(behind - 0.10 - 0.13 * (1 - kick)) * 55, 0, 1) * 0.7
            wake = np.clip(1 - (behind - 0.1) / (0.55 + 0.25 * kick), 0, 1) * (behind > 0.1)
            body = np.maximum(shell, fins).astype(np.float32)[cell]
            white[idx] = np.maximum(white[idx], body)
            khaki[idx] = np.maximum(khaki[idx], (wake * wake).astype(np.float32)[cell])
        if (ear.snap or h.note) and len(m["bubbles"]) < 4:
            who = m["loops"][0]
            spot = who[0][np.abs(who[1] / BINS - (m["swim"] + len(m["bubbles"])) % 4).argmin()]
            m["bubbles"].append([0.0, m["xyz"][spot], 1.0 if ear.snap else 0.55])
        for b in m["bubbles"]:
            b[0] += beats
            rgb += c["foam"] * (skin(ball(m["xyz"] - b[1], 0.15 + 0.85 * float(b[0])), 0.12) * b[2] * max(0.0, 1 - b[0] / 1.6))[:, None]
        m["bubbles"] = [b for b in m["bubbles"] if b[0] < 1.6]
        m["wet"][:] = 0
    rgb *= s.light

    # The turtles, last, over everything
    show = float(s.hero_light) * alive
    rgb *= (1 - 0.9 * np.maximum(khaki * (not under), white) * show)[:, None]
    if under:
        rgb += c["sea"] * (khaki * (1.0 if night else 0.75) * show)[:, None] + c["egg"] * (white * (0.95 + 0.25 * kick) * show)[:, None]
    else:
        rgb += c["khaki"] * (khaki * (0.85 + 0.25 * kick) * show)[:, None] + c["egg"] * (white * 1.1 * show)[:, None]
