"""The Maracana on a Sunday. The cube is the stadium: its rails are the terraces, its corners the floodlights
and each end is a goal.

The voice is the star. Every syllable, someone on the terrace pulls a striped green and gold scarf taut: it
snaps open from the middle, white-hot, next to the one before. High notes go to the upper tier, and after a
breath the opposite stand answers. The intro turns on the floodlights one by one over a dark pitch. In the verses
a white ball is passed from corner to corner, with a touch on each drum, or two stands hop in turn. A chorus is a
goal: the ball flies into a top corner of a stark white goalmouth and drags the net out behind it on a slant, then
drops down the post. Then the crowd's wave goes round in blocks, with empty seats between. The next goal is at the
other end, with a gold wave and a green one that meet and lock. The third nets in blue and unfurls the flag: a gold
diamond rocking in one end, the blue globe rolling round the other, and darkness between them.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Mas, Que Nada!", "artist": "Jorge Ben Jor", "bpm": 171.64, "seconds": 181}
SWATCHES = {"grass": "#00b428", "gold": "#ffbe00", "chalk": "#fff4d8", "globe": "#0a28ff"}
KNOBS = {"scarves": Knob(1.0, 0, 1.5), "crowd": Knob(0.8, 0, 1.2)}
PADS = {"goal": Pad("fire", "chalk"), "flag": Pad("hold", "gold")}
SEATS = 12  # scarves round one tier, three on each side


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    # Once round the ground: 0 to 4, a whole number at each corner
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    along = np.choose(side, [x, -z, -x, z])
    lap = (side + (along + 1) / 2) % 4
    seat = np.floor(lap * 3).astype(int) % SEATS
    level = np.abs(g.y) > 0.8
    return {
        "hero": Hero("voice", 300, 1000), "score": Score(fade=False), "at": g, "xyz": cube.xyz.astype(np.float32),
        "lap": lap, "seat": np.where(level, seat + SEATS * (g.y > 0), 2 * SEATS), "u": np.abs(lap * 3 % 1 - 0.5) * 2,
        "stripe": (np.floor(np.abs(lap * 3 % 1 - 0.5) * 5 + 0.5).astype(int) % 2).astype(bool),
        "block": (np.floor(lap * 6).astype(int) % 2).astype(bool),
        "floods": [g.gaps[:, i] < 0.17 for i, c in enumerate(cube.corner_xyz) if c[1] > 0],
        "corner": np.asarray(cube.corner_xyz),
        "age": np.full(2 * SEATS + 1, 99.0), "glow": np.zeros(2 * SEATS + 1), "place": 1, "quiet": 0.0,
        "goals": 0, "scored": 99.0, "phrase": None, "wave": 0.0, "from": 0, "to": 4, "pass": 0.0, "touch": 0.0,
        "trail": np.zeros(cube.n, np.float32), "hop": 0.0, "hops": 0, "spin": 0.0,
    }


def dot(xyz, at, size):
    return inside(np.sqrt(np.square(xyz - at.astype(np.float32)).sum(1)) - size, 0.04)


def render(f, rgb):
    v, c, xyz = f.state, f.colour, f.state["xyz"]
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    beats, ear = f.dt / s.span, s.ear
    if f.discontinuity:
        v["age"][:], v["glow"][:], v["trail"][:] = 99.0, 0, 0
        v.update(scored=99.0, goals=0, phrase=None)
    alive = min(1.0, 4 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else s.storm > 0.6
    v["scored"] += beats
    v["hop"] *= np.exp(-beats / 0.8)
    v["touch"] *= np.exp(-beats / 0.7)
    if ear.beat:
        v["hop"], v["hops"] = 1.0, v["hops"] + 1

    # --- a goal as each chorus starts, even when one follows another -------------
    again = False
    if song:
        key = song.phrase.time
        again = v["phrase"] is not None and key != v["phrase"] and chorus
        v["phrase"] = key
        if v["scored"] > 24:  # joined late: the scoreboard already shows the earlier goals
            v["goals"] = sum(p.kind == "chorus" and p.time < key for p in song.phrases) + (chorus and not again and not s.drop)
    if (s.drop or again and v["scored"] > 24 or f.pad["goal"].pressed) and alive > 0.3:
        v["goals"] += 1
        v["scored"] = 0.0
        v["wave"] = 0.5 if v["goals"] % 2 else 2.5
        v["trail"][:] = 0
    goal = v["scored"]
    shot = 99.0
    if song and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None and goal > 16:
        shot = song.next_phrase_in / s.span
    end = 1 if (v["goals"] - (shot > 4)) % 4 in (0, 3) else -1  # which goal, or the one the next ball flies to
    act = s.scene
    dim = 1 - 0.45 * h.shine  # the ground makes room for the voice

    def paint(mask, colour, much=1.0):
        np.maximum(rgb, mask[:, None] * (colour * much), out=rgb)

    if f.pad["flag"].held:
        flag(v, c, xyz, s, beats, paint, f.knob["crowd"])
    elif shot < 4:
        # Everyone holds their breath and the ball flies the length of the pitch, over the bar's height
        to = 1 - shot / 4
        z = -end * 1.3
        for x in (-1.3, 1.3):
            at = np.array([x, -1.3 + 2.6 * (end > 0), -z + 2 * z * to])
            paint(dot(xyz, at, 0.2), c["chalk"])
            paint(dot(xyz, at - [0, 0, np.sign(z) * 0.35], 0.22), c["gold"], 0.4)
    elif goal < 12:
        net(v, c, g, xyz, goal, end, c["globe"] if v["goals"] % 3 == 0 else c["grass"], paint)
    elif chorus:
        kind = (v["goals"] - 1) % 3
        if v["goals"] and kind == 2:
            flag(v, c, xyz, s, beats, paint, f.knob["crowd"] * dim)
        else:
            wave(v, c, g, beats, kind == 1, paint, f.knob["crowd"] * dim)
    elif song.phrase.kind == "intro" if song else not s.drops and s.opened < 64:
        lights_on(v, c, s, beats, paint, dim * alive)
        if s.opened >= 24:
            ball(v, c, xyz, ear, beats, paint, 0.9 * dim * alive)
    elif act % 2:
        stands(v, c, g, paint, f.knob["crowd"] * dim)
    else:
        ball(v, c, xyz, ear, beats, paint, dim)
    rgb *= alive

    # --- the voice: scarves -------------------------------------------------------
    v["age"] += beats
    if h.note:
        if v["quiet"] > 1.5:
            v["place"] += SEATS // 2 - 1  # after a breath the far stand answers
        v["place"] = (v["place"] + 1) % SEATS
        i = v["place"] + SEATS * (h.pitch > 0.4)
        v["age"][i], v["glow"][i] = 0.0, 1.0
    v["quiet"] = 0.0 if h.on else v["quiet"] + beats
    v["glow"] *= np.exp(-beats / (5.0 if h.on else 2.5))
    v["glow"][-1] = 0
    glow, age = v["glow"][v["seat"]], v["age"][v["seat"]]
    open_ = np.clip(age / 0.35, 0.25, 1) * 0.92
    scarf = (v["u"] < open_) & (glow > 0.12)
    hot = np.exp(-age / 0.7)[:, None]
    dye = np.where(v["stripe"][:, None], c["grass"], c["gold"])
    look = (dye + (c["chalk"] - dye) * hot) * (np.clip(glow * 1.3, 0, 1) * f.knob["scarves"])[:, None]
    rgb[scarf] = look[scarf] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)


def lights_on(v, c, s, beats, paint, much):
    """A floodlight for every eight beats heard, each with a flicker as it warms."""
    for i, k in enumerate((0, 3, 1, 2)):
        warm = np.clip((s.opened - 6 * i) / 4, 0, 1)
        if warm > 0:
            paint(v["floods"][k], c["globe"] * 0.6 + c["chalk"] * 0.4 * warm, much * (0.35 + 0.35 * warm))


def ball(v, c, xyz, ear, beats, paint, much):
    """Passed along the frame: struck hard, slowing into the next player's feet."""
    v["pass"] += beats / 4
    if v["pass"] >= 1:
        v["pass"] %= 1
        old, v["from"] = v["from"], v["to"]
        # keep it moving forward: never back to who passed it
        turn = [v["from"] ^ b for b in (4, 1, 2) if v["from"] ^ b != old]
        v["to"], v["touch"] = turn[v["hops"] % 2], 1.0
    a, b = v["corner"][v["from"]], v["corner"][v["to"]]
    at = a + (b - a) * (1 - (1 - min(1, v["pass"] * 1.25)) ** 2)
    light = dot(xyz, at, 0.27 + 0.06 * v["hop"])
    v["trail"] *= np.exp(-beats / 4)
    np.maximum(v["trail"], light, out=v["trail"])
    paint(v["trail"] * (v["trail"] > 0.12), c["grass"], much)
    if v["touch"] > 0.1:
        paint(dot(xyz, a, 0.6), c["gold"], v["touch"] * much)
    paint(light, c["chalk"], much)


def stands(v, c, g, paint, much):
    """Opposite stands hop in turn, two beats each, arms up from the lower rail."""
    turn = v["hops"] // 2 % 2
    who = (np.abs(g.x) if turn else np.abs(g.z)) > 0.88
    sign = (g.x if turn else g.z) * (1 if v["hops"] // 4 % 2 else -1) > 0
    high = g.up < 0.2 + 0.5 * v["hop"]
    crowd = who & sign & high
    paint(crowd & v["block"], c["gold"], much)
    paint(crowd & ~v["block"], c["grass"], much)


def wave(v, c, g, beats, two, paint, much):
    """The crowd's wave: blocks of seats rise, throw their arms up and sit, with empty seats between them.

    One lap in sixteen beats. When there are two, gold and green run at each other and lock together."""
    v["wave"] = (v["wave"] + beats / 4) % 4
    for i, at in enumerate([v["wave"], 1 - v["wave"]] if two else [v["wave"]]):
        off = np.abs((v["lap"] - at + 2) % 4 - 2)
        tall = (1.25 + 0.15 * v["hop"]) * np.clip(1 - (off / 0.62) ** 2, 0, 1)
        up = (g.up < tall) & (tall > 0.08) & (v["block"] == (i == 0))
        paint(up, c["grass"] if i else c["gold"], much)
        paint(up & (g.up > tall - 0.14), c["chalk"], much)


def net(v, c, g, xyz, goal, end, dark, paint):
    """Two posts and a bar in white. The ball is in the top corner, dragging the net out behind it on a slant."""
    depth = 1 - g.z * end  # 0 in the goal line, 2 at the far end
    left = 1 if v["goals"] // 2 % 2 else -1  # which top corner it went in
    mouth = (depth < 0.07) & (g.up > 0.1) & ((np.abs(g.x) > 0.9) | (g.up > 0.9))
    fly = 1.9 * np.exp(-goal / 5) * np.abs(np.cos(np.pi * goal / 4 - np.pi / 2 * np.exp(-goal * 3)))
    # The cloth hangs from the far post's foot, so it's a slanted sheet and not a flat one
    pull = np.clip(1 - 0.22 * (1 - g.x * left) - 0.2 * (1 - g.y), 0, 1)
    reach = fly * pull
    mesh = (depth < reach) & (depth > 0.28)  # clear of the posts
    cord = (depth * 3 - goal * 0.5) % 1
    fade = np.clip((12 - goal) / 2, 0, 1)
    paint(mesh & (cord < 0.36), c["gold"])
    paint(mesh & (cord > 0.5) & (cord < 0.8), dark)
    paint((np.abs(depth - reach) < 0.07) & (reach > 0.15), c["chalk"])
    paint(mouth, c["chalk"], fade * (0.45 + 0.55 * v["hop"]))
    # and the ball itself, held in the cloth until it drops down the post
    fall = np.clip((goal - 4) / 4, 0, 1) ** 2
    at = np.array([1.3 * left, 1.3 - 2.6 * fall, 1.3 * end * (1 - fly * (goal < 4))])
    paint(dot(xyz, at, 0.34), c["chalk"], fade)


def flag(v, c, xyz, s, beats, paint, much):
    """A gold diamond stands in one end, rocking in the wind with a hard green hem. At the other end, in the dark,
    the blue globe rolls round the frame. Every sixteen beats they change ends."""
    v["spin"] += beats / 16
    t = v["spin"]
    side = 1 if int(t) % 2 else -1
    p = turned(xyz, roll=0.35 * np.sin(np.pi * t * 2))
    here = xyz[:, 2] * side > 0.25
    d = np.abs(p[:, 0]) + np.abs(p[:, 1]) - (1.62 + 0.2 * np.sin(np.pi * t * 4) + 0.12 * v["hop"])
    paint(here & (d < 0), c["gold"], much)
    paint(here & (d > 0.09) & (d < 0.3), c["grass"], much)
    lap = t * 4 % 4  # one edge of the far end every four beats
    k, u = int(lap), 1.3 * (2 * (lap % 1) - 1)
    x, y = ((u, 1.3), (1.3, -u), (-u, -1.3), (-1.3, u))[k]
    gap = np.sqrt(np.square(xyz - np.array([x, y, -1.3 * side], np.float32)).sum(1))
    paint(gap < 0.8, c["globe"], much)
    paint(np.abs(gap - 0.42 - 0.1 * v["hop"]) < 0.05, c["chalk"], much)  # the band across the globe
