"""The Maracana on a Sunday. The cube is the stadium: its rails are the terraces, its corners the floodlights
and each end is a goal.

The voice is the star. Every syllable, someone on the terrace pulls a striped green and gold scarf taut: it
snaps open from the middle, white-hot, next to the one before. High notes go to the upper tier, and after a
breath the opposite stand answers. The intro turns on the floodlights one by one over a dark pitch. In the verses
a white ball is passed from corner to corner, with a touch on each drum, or two stands hop in turn. Later verses add a
gold ball that mirrors it across the ground. Whoever strikes the ball lights a whole post of the ground in gold, and
the post across from it in green, and both run down like a clock until the next touch. A chorus is a
goal: the ball flies into a top corner of a stark white goalmouth and drags the net out behind it on a slant, then
drops down the post. Then the crowd's wave goes round in blocks, with empty seats between, and the floodlights swing
gold and green beams over the stands, white where they cross. The next goal is at the other end, with a gold wave and a
green one that meet and lock. The bridge is an empty ground: one blue beam searching the dark. The third goal is the
flag itself, thrown open the length of the pitch with the blue globe bursting out of the net, white where it cuts the
gold. The last one goes in at both ends at once, and all four floodlights sweep the ground.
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
    # The floodlights on top, the first two in opposite corners, and where every light is as seen from each
    top = [np.asarray(q, np.float32) for q in cube.corner_xyz if q[1] > 0]
    lamps = sorted(top, key=lambda q: (q[0] * q[2] < 0, q[0]))
    rays = [cube.xyz.astype(np.float32) - q for q in lamps]
    return {
        "hero": Hero("voice", 300, 1000), "score": Score(fade=False), "at": g, "xyz": cube.xyz.astype(np.float32),
        "lap": lap, "seat": np.where(level, seat + SEATS * (g.y > 0), 2 * SEATS), "u": np.abs(lap * 3 % 1 - 0.5) * 2,
        "stripe": (np.floor(np.abs(lap * 3 % 1 - 0.5) * 5 + 0.5).astype(int) % 2).astype(bool),
        "mown": (np.floor((cube.xyz.sum(1) + 4) * 3.1).astype(int) % 2).astype(bool),
        "block": (np.floor(lap * 6).astype(int) % 2).astype(bool),
        "floods": [g.gaps[:, i] < 0.17 for i, c in enumerate(cube.corner_xyz) if c[1] > 0],
        "lamps": lamps, "rays": rays, "far": [np.square(q).sum(1) for q in rays], "sweep": 0.0,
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
    end = 1 if (v["goals"] - (shot > 4)) % 2 == 0 else -1  # which goal, or the one the next ball flies to
    act = s.scene
    v["sweep"] += beats / 16
    dim = 1 - 0.3 * h.shine  # the ground makes room for the voice
    crowd = min(1.0, f.knob["crowd"] * 1.25) * dim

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
        if v["goals"] % 5 == 3:
            unfurl(v, c, g, xyz, goal, end, paint)
        else:
            net(v, c, g, xyz, goal, end, c["grass"], paint)
            if v["goals"] % 5 == 0:  # the last one goes in at both ends
                net(v, c, g, xyz, goal, -end, c["globe"], paint)
    elif chorus:
        # What the ground does after each goal, eight bars at a time
        plan = (("wave", "beams", "stands", "wave"), ("duel", "beams"), ("flag",), ("duel", "wave"), ("all",))
        plan = plan[(max(1, v["goals"]) - 1) % 5]
        kind = plan[int(goal // 32) % len(plan) if goal < 999 else act % len(plan)]
        if kind == "flag":
            flag(v, c, xyz, s, beats, paint, crowd)
        elif kind == "stands":
            stands(v, c, g, paint, crowd, 0.55)
        elif kind in ("beams", "all"):
            beams(v, c, 4 if kind == "all" else 2, paint, crowd)
        else:
            wave(v, c, g, beats, kind == "duel", paint, crowd)
    elif song.phrase.kind == "intro" if song else not s.drops and s.opened < 64:
        lights_on(v, c, s, beats, paint, dim * alive)
        if s.opened >= 24:
            ball(v, c, xyz, ear, beats, paint, 0.9 * dim * alive)
    elif song.phrase.kind == "bridge" if song else act % 3 == 2:
        search(v, c, paint, dim)
    elif act % 2:
        stands(v, c, g, paint, crowd, 0.35)
    else:
        ball(v, c, xyz, ear, beats, paint, dim)
        clock(v, c, g, paint, dim)
    rgb *= alive
    hush = 0.15 if shot < 1 else 1.0  # nobody sings as the ball goes in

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
    look = (dye + (c["chalk"] - dye) * hot) * (np.clip(glow * 2, 0, 1) * f.knob["scarves"])[:, None]
    rgb[scarf] = look[scarf] * (s.hero_light * hush)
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
    # The way it came is mown into the grass in hard stripes that drop out one after another
    paint((v["trail"] > 0.15) & v["mown"], c["grass"], much)
    if v["touch"] > 0.1:
        paint(dot(xyz, a, 0.6), c["gold"], v["touch"] * much)
    if v["goals"] >= 2:  # later verses: a gold ball answers from the opposite corner of the ground
        paint(dot(xyz, -at, 0.34 + 0.12 * v["hop"]), c["gold"], much)
    paint(light, c["chalk"], much)


def clock(v, c, g, paint, much):
    """The post the ball was struck from stands in gold and the one across the ground in green, each with a white tip.

    They run down over the four beats of the pass: the time left to the next touch."""
    a = np.sign(v["corner"][v["from"]])
    high = 1.05 - 0.7 * min(1, v["pass"])
    for way, colour in ((1, c["gold"]), (-1, c["grass"])):
        post = (g.x * a[0] * way > 0.7) & (g.z * a[2] * way > 0.7) & (g.up < high)
        paint(post, colour, much)
        paint(post & (g.up > high - 0.09), c["chalk"], much)


def stands(v, c, g, paint, much, seated):
    """Opposite stands hop in turn, two beats each, arms up from the lower rail."""
    turn = v["hops"] // 2 % 2
    who = (np.abs(g.x) if turn else np.abs(g.z)) > 0.88
    sign = (g.x if turn else g.z) * (1 if v["hops"] // 4 % 2 else -1) > 0
    high = g.up < seated + 0.5 * v["hop"]
    crowd = who & (sign & high | ~sign & (g.up < 0.3))  # the stand across the ground stays in its seats
    paint(crowd & v["block"], c["gold"], much)
    paint(crowd & ~v["block"], c["grass"], much)


def beam(v, k, lap, spread):
    """What floodlight k lights when it points at a place on the edge of the pitch, lap 0 to 4 round it."""
    side, u = int(lap % 4) % 4, 1.3 * (2 * (lap % 1) - 1)
    x, z = ((u, 1.3), (1.3, -u), (-u, -1.3), (-1.3, u))[side]
    aim = np.array([x, -1.3, z], np.float32) - v["lamps"][k]
    aim /= np.sqrt(np.square(aim).sum())
    out = v["rays"][k] @ aim
    wide = 0.06 + spread * np.maximum(out, 0)
    return (out > 0.3) & (v["far"][k] - out * out < wide * wide)


def beams(v, c, count, paint, much):
    """The floodlights swing hard beams over the ground, one lap in sixteen beats, white where two of them cross."""
    spread = 0.24 + 0.08 * v["hop"]
    lit = np.zeros(len(v["trail"]), int)
    for k in range(count):
        lap = v["sweep"] * 4 * (-1 if k % 2 else 1) + (0, 1, 2, 3)[k]
        on = beam(v, k, lap, spread)
        lit += on
        paint(on, c[("gold", "grass", "globe", "gold")[k]], much)
        paint(v["floods"][k], c["chalk"], much * (0.4 + 0.6 * v["hop"]) * (count == 2 and k < 2))
    paint(lit > 1, c["chalk"], much)


def search(v, c, paint, much):
    """The empty ground: one lamp's blue beam goes slowly along the seats, with a hot core."""
    lap = v["sweep"] * 2
    paint(beam(v, 0, lap, 0.2), c["globe"], much)
    paint(beam(v, 0, lap, 0.07), c["chalk"], much)


def unfurl(v, c, g, xyz, goal, end, paint):
    """The flag, thrown open from the goalmouth the length of the pitch, and the globe rolling out through it."""
    depth = 1 - g.z * end
    reach = 2.2 * (1 - np.exp(-goal * 5))
    size = 1.3 + 0.45 * np.exp(-goal / 4) + 0.12 * v["hop"]
    d = np.abs(xyz[:, 0]) + np.abs(xyz[:, 1]) - size
    gold = (d < 0) & (depth < reach)
    paint(gold, c["gold"])
    paint((d > 0.09) & (d < 0.24) & (depth < reach), c["grass"])
    left = 1 if v["goals"] // 2 % 2 else -1
    far = np.clip(goal / 12, 0, 1)
    at = np.array([1.3 * left, 1.3, 1.3 * end * (1 - 2 * far)], np.float32)
    gap = np.sqrt(np.square(xyz - at).sum(1)) - (0.75 + 0.15 * v["hop"])
    globe = gap < 0
    paint(globe & ~gold, c["globe"])
    paint(globe & gold | (np.abs(gap) < 0.05), c["chalk"])
    mouth = (depth < 0.07) & (g.up > 0.1) & ((np.abs(g.x) > 0.9) | (g.up > 0.9))
    if goal < 3:
        paint(mouth & ~globe, c["chalk"], 1 - goal / 3)


def wave(v, c, g, beats, two, paint, much):
    """The crowd's wave: blocks of seats rise, throw their arms up and sit, with empty seats between them.

    One lap in sixteen beats, tall and gold, with a lower green one always on the far side of the ground. In a duel
    gold and green run at each other and lock together."""
    v["wave"] = (v["wave"] + beats / 4) % 4
    for i, at in enumerate([v["wave"], 1 - v["wave"] if two else v["wave"] + 2]):
        off = np.abs((v["lap"] - at + 2) % 4 - 2)
        tall = (1.25 + 0.15 * v["hop"]) * (1 if two or not i else 0.65) * np.clip(1 - (off / 0.75) ** 2, 0, 1)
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
    burst = np.exp(-goal / 1.5)  # the cords are thickest, and the ball biggest, as it hits
    paint(mesh & (cord < 0.36 + 0.12 * burst), c["gold"])
    paint(mesh & (cord > 0.5) & (cord < 0.8 + 0.18 * burst), dark)
    paint((np.abs(depth - reach) < 0.07) & (reach > 0.15), c["chalk"])
    paint(mouth, c["chalk"], fade * (0.45 + 0.55 * v["hop"]))
    # and the ball itself, held in the cloth until it drops down the post
    fall = np.clip((goal - 4) / 4, 0, 1) ** 2
    at = np.array([1.3 * left, 1.3 - 2.6 * fall, 1.3 * end * (1 - fly * (goal < 4))])
    paint(dot(xyz, at, 0.34 + 0.5 * burst), c["chalk"], fade)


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
