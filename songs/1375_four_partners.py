"""A little bit of everyone, and he dances with them all.

A dancer in a white hat, one bright dot, struts round the front of the frame. At each corner a different
partner waits, coral, gold, jade and violet. She spins him once and ties her ribbon on, and it winds round
the edge he leaves by like a stripe round a maypole. The singer's words light the partners in turn, and the
trumpets blow a flare out of their corners. In the chorus they all pull: the ribbons unwind over the whole
frame, whirling, changing hands every bar, while he spins through them with a double on the far side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mambo No. 5 (a Little Bit of...)", "artist": "Lou Bega", "bpm": 174.07, "seconds": 220}
SWATCHES = {"coral": "#ff3040", "gold": "#ffb000", "jade": "#00d870", "violet": "#9020ff", "hat": "#fffaf0"}
GIRLS = ("coral", "gold", "jade", "violet")
FRONT, BACK = (1, 3, 7, 5), (0, 2, 6, 4)  # corners in the order he meets them


def setup(cube):
    def edge(a, b):
        i, along = cube.route(a, b)
        p = cube.xyz[i]
        axis = (4, 2, 1).index(a ^ b)
        q = [k for k in range(3) if k != axis]
        mid = 1.15 * np.sign(cube.corner_xyz[a][q])
        lean = np.arctan2(p[:, q[1]] - mid[1], p[:, q[0]] - mid[0]) / (2 * np.pi)
        return np.asarray(i), along.astype(np.float32), lean.astype(np.float32)
    gap = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[list(FRONT + BACK)][None], axis=2).astype(np.float32)
    return {"hero": Hero("stab", 350, 2000), "voice": Hero("voice", 200, 1000), "score": Score(), "at": Place(cube),
            "front": [edge(FRONT[k], FRONT[(k + 1) % 4]) for k in range(4)],
            "back": [edge(BACK[k], BACK[(k + 1) % 4]) for k in range(4)],
            "link": [edge(FRONT[k], BACK[k]) for k in range(4)], "gap": gap,
            "walk": 0.0, "n": 0, "wind": 0.0, "spin": np.zeros(4), "sing": np.zeros(4), "who": 0, "blow": 0.0, "stamp": 0.0, "side": 0, "clap": 0.0}


def ribbon(along, lean, turn, wide=0.4, turns=2.5):
    """A stripe wound round an edge, with hard sides."""
    return np.clip((wide / 2 - np.abs((along * turns + lean - turn) % 1.0 - 0.5)) / 0.04, 0, 1)


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    voice.hear(a, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    tones = np.array([c[g] for g in GIRLS])
    if ear.beat:
        st["n"] += 1
    if s.drop:
        st["n"], st["walk"] = 0, 0.0
    p = a.beat if a.bpm else 0.0
    step = ((st["n"] % 2) + p) / 2  # he steps on every second beat of this quick count
    storm = s.storm > 0.6
    scene = s.scene % 3 if storm else -1

    # --- his feet: a quick step, then a hold
    was = int(st["walk"])
    pace = 0.5 if storm else 0.25 if s.drive > 0.5 else 0.14  # edges a beat
    st["walk"] += beats * pace * (0.35 + 1.3 * (step < 0.5))
    walk = st["walk"]
    lap, along_now = int(walk) % 4, walk % 1.0
    st["spin"] *= np.exp(-beats / 1.1)
    if int(walk) != was:
        st["spin"][lap] = 1.0  # she has him: once round
    st["wind"] += beats * (0.42 if storm else 0.10 + 0.12 * s.drive)
    st["sing"] *= np.exp(-beats / 0.9)
    if voice.note:
        st["who"] = (st["who"] + 1) % 4
        st["sing"][st["who"]] = 1.0
    st["blow"] = max(st["blow"] * np.exp(-beats / 0.8), h.level if h.note else 0.0)
    st["stamp"] *= np.exp(-beats / 0.7)
    st["clap"] *= np.exp(-beats / 0.6)
    if ear.kick and st["stamp"] < 0.4:
        st["stamp"], st["side"] = 1.0, st["side"] ^ 1
    if ear.snap and st["clap"] < 0.35:
        st["clap"] = 1.0

    hold = 1.0 if storm else float(np.clip(s.togo / 12, 0.4, 1)) * (0.5 + 0.35 * s.drive)
    # --- the ribbons
    if storm:
        swap = st["n"] // 8  # they change hands every bar
        width = 0.36 + 0.16 * st["stamp"]
        for ring, much in (("front", 1.0), ("back", 0.6), ("link", 0.7)):
            for k, (i, along, lean) in enumerate(st[ring]):
                if scene == 1:  # the posts pull, then the rails
                    on = 1.0 if (k + st["n"] // 2) % 2 == 0 else 0.25
                elif scene == 2:  # one partner at a time leads, across from the last
                    on = 1.0 if (k - (0, 2, 1, 3)[st["n"] // 2 % 4]) % 4 < 2 else 0.25
                else:
                    on = 1.0
                way = 1 if (k + s.drops) % 2 else -1
                lit = ribbon(along, lean, way * st["wind"] * 2, width, 2.0 + scene)
                rgb[i] += tones[(k + swap) % 4] * (lit * on * much * (0.75 + 0.3 * st["stamp"]) * alive)[:, None]
    else:
        for ring, much, late in (("front", 1.0, 0.0), ("back", 0.55, 0.5)):
            for k, (i, along, lean) in enumerate(st[ring]):
                behind = (walk - late - k - along) % 4  # edges since he went by
                tied = np.where(walk - late - k - along >= 0, 1.0 - 0.17 * behind, 0.0)
                lit = ribbon(along, lean, st["wind"], 0.46 + 0.14 * st["stamp"] * s.drive)
                rgb[i] += tones[k] * (lit * tied * much * hold * alive)[:, None]

    # --- the partners at the four front corners
    g = st["gap"]
    feet = st["stamp"] * s.drive
    for k in range(4):
        low = k in (0, 3)
        beat = feet * (k == (0, 3)[st["side"]]) if low else st["clap"] * s.drive * 0.8
        size = 0.34 + 0.30 * st["spin"][k] + 0.22 * beat + 0.16 * st["sing"][k]
        lit = np.clip((size - g[:, k]) / 0.05, 0, 1) * min(1.0, 0.30 + 0.7 * max(st["spin"][k], beat, st["sing"][k]))
        rgb *= (1 - 0.7 * (lit > 0.3))[:, None]
        rgb += tones[k] * (lit * alive * max(hold, 0.45))[:, None]
        # The trumpets blow out along the edges
        if st["blow"] > 0.05:
            reach = 0.45 + 0.75 * (1 - st["blow"])
            ring = np.clip(1.3 - np.abs(g[:, k] - reach) / 0.10, 0, 1) * st["blow"]
            rgb += (0.5 * tones[k] + 0.5 * c["gold"]) * (ring * alive * hold)[:, None]
    rgb *= s.light

    # --- him
    spots = [("front", lap, along_now, 1.0)]
    if storm:
        spots += [("front", (lap + 2) % 4, along_now, 0.9), ("back", 3 - lap, 1 - along_now, 0.7)]
    for ring, k, where, much in spots:
        i, along, _ = st[ring][k]
        body = np.clip((0.085 - np.abs(along - where)) / 0.015, 0, 1)
        rgb[i] *= (1 - 0.9 * np.clip((0.13 - np.abs(along - where)) / 0.02, 0, 1))[:, None]  # room round him
        rgb[i] += c["hat"] * (body * much * alive * s.hero_light)[:, None]
