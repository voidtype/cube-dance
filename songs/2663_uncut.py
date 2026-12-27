"""Riya opens an uncut book. A bone knife takes another handspan of the fold with
each phrase. Candlelight leaks through the slit and paper dust drops away.
The first leaf falls completely open, two gilt clasps spring apart on the kick
and the snares turn sheets. A right-bound volume follows, then a centre spread."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Open Page", "artist": "Lenzman, Riya", "bpm": 171.0, "seconds": 344}
SWATCHES = {"oak": "#7e3819", "leather": "#881825", "honey": "#e58b26",
            "paper": "#ffe2a2", "bone": "#fffbe9", "dust": "#e7b67a"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    front = (z > .8) & (abs(z - .5) >= np.minimum(abs(x - .5), abs(y - .5)))
    edge = np.flatnonzero(cube.rails & front)
    sides = np.flatnonzero(cube.rails & ~front & (abs(x - .5) > abs(z - .5)))
    posts = [np.flatnonzero(cube.posts & (z > .5) & ((x > .5) == right)) for right in (False, True)]
    ends = np.flatnonzero(cube.corners & (z > .5))
    return dict(score=Score(), voice=Hero("voice", 278, 935), posts=posts, sides=sides, edge=edge, ends=ends,
                x=x, y=y, z=z, lane=g.lane.astype(np.float32), grain=g.grain, diagonal=cube.diagonals,
                aim=.13, knife=.13, cut=9., page=0, clasp=9., flick=9., dust=[], beat=0.,
                leaf=0, bass=0., open=0., turn=0, side=0, rng=cube.rng)


def print_on(rgb, ix, color, weight):
    lit = np.flatnonzero(weight > .004)
    if lit.size:
        idx = ix[lit]
        v = weight[lit].astype(np.float32)
        for a in range(3):
            rgb[idx, a] += color[a] * v


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["voice"]
    s = q["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(aim=.13, knife=.13, cut=9., page=0, clasp=9., flick=9., dust=[], beat=0.,
                 leaf=0, bass=0., open=0., turn=0, side=0)
    q["beat"] += db
    q["cut"] += db
    q["clasp"] = 0. if e.kick else q["clasp"] + db
    q["flick"] = 0. if e.snap else q["flick"] + db
    q["leaf"] += e.snap
    q["bass"] += (e.rumble - q["bass"]) * (1 - np.exp(-db * 7))
    if s.drop:
        # A seek into a later volume should still open it the right way.
        prev, count = False, 0
        for phrase in getattr(f.track, "phrases", ()):
            if phrase.time > f.track.elapsed + .25 * s.span:
                break
            now = phrase.kind == "chorus"
            count += now and not prev
            prev = now
        q["turn"] = max(s.drops, count)
        q.update(aim=1., knife=1., open=0., cut=0., page=0)
    turn = q["turn"]
    section = s.scene % 4
    pair = (int(s.since) if s.drops else e.beats) // 8
    if s.since < 1.4:
        q["aim"] = 1.
    elif q["aim"] >= 1 and q["cut"] > .55:
        q["page"] += 1
        q.update(aim=.105, knife=.085, cut=0.)
    elif h.note and q["cut"] > .64:
        q["aim"] = min(1., q["aim"] + .09 + .115 * h.pitch)
        q["cut"] = 0.
        q["dust"] = q["dust"][-4:] + [[q["knife"], 0., q["side"], q["rng"].random()]]
    if s.togo < 8:
        q["aim"] = max(q["aim"], .60 + .395 * (1 - max(0., s.togo) / 8))
    q["knife"] += (q["aim"] - q["knife"]) * (1 - np.exp(-db * 6))
    if s.drop or q["knife"] < .11:
        q["side"] = int((turn == 2) ^ bool(q["page"] % 2 and s.storm > .55))
    src = q["side"]
    knife, bass, k, sn = q["knife"], q["bass"], q["clasp"], q["flick"]
    alive = min(1., .26 + 2.6 * f.energy)
    release = s.since < 8
    go = max(s.drive, s.storm * .87)
    if f.track and f.track.phrase and f.track.phrase.kind in ("intro", "down", "outro"):
        go *= .32
    q["open"] += (go - q["open"]) * (1 - np.exp(-db * 1.3))
    energy = q["open"]
    dim = .22 + .78 * min(1., max(0., s.togo / 8))
    # Bass separates the signatures. Stacks of leather and gilt appear in depth.
    ids = q["sides"]
    x, y, z, lane = (q[name][ids] for name in ("x", "y", "z", "lane"))
    near = (x > .5) == src
    spread = (.10 + .17 * energy + .27 * bass + .12 * release)
    fold = 1 - z + .16 * lane - .10 * (y > .5)
    open_side = near | ((energy > .45) & ((y > .5) == bool(pair % 2)))
    stack = (fold < spread) & open_side
    ridges = np.cos(33 * fold - pair * np.pi + 2.3 * bass)
    print_on(rgb, ids, c["oak"], stack * (ridges > -.22) * (.48 + .41 * energy))
    print_on(rgb, ids, c["honey"], stack * (ridges > .42) * (.29 + .42 * bass))
    print_on(rgb, ids, c["paper"], (abs(fold - spread) < .054) * open_side * energy * .53)

    # The two ends of a turning sheet cross the rails at different times.
    # In the third volume, the fore-edges move away from the centre together.
    edge = q["edge"]
    x, y, lane = (q[name][edge] for name in ("x", "y", "lane"))
    u = 1 - x if src else x
    if turn >= 3 and (release or section == 2):
        u = abs(2 * x - 1)
    skew = (y - .5) * (1 if q["leaf"] % 2 else -1)
    reach = .078 + .34 * knife + .21 * bass + .055 * np.sin(.53 * q["beat"])
    gutter = u + .19 * lane + .13 * skew
    print_on(rgb, edge, c["leather"], (gutter < reach) * (.65 + .34 * go))
    print_on(rgb, edge, c["honey"], (abs(gutter - reach) < .056) * (.4 + .36 * energy))
    if sn < 1.8:
        flap = u if section in (0, 2) else 1 - u
        if pair % 2:
            flap = np.where(y > .5, flap, 1 - flap)
        curl = flap - (.95 * sn - .13) + .35 * skew + .17 * lane
        print_on(rgb, edge, c["paper"], np.clip((.215 - abs(curl)) * 10, 0, 1) * go * .77)
    if release:
        fall = min(1.3, .18 + s.since * 1.82)
        sheet = u + .12 * skew + .12 * lane
        border = np.abs(sheet - fall)
        clean = (sheet < fall) & ((s.since < 2.5) | (lane < .44) | (u < .27 + .3 * bass))
        rgb[edge[clean]] *= .08
        print_on(rgb, edge, c["paper"], clean * (.86 - .27 * min(1., s.since / 4)))
        print_on(rgb, edge, c["bone"], (border < .055) * .76)

    # Brass clasps spring apart on both uprights. The fore-edge catches the falling page.
    for j, post in enumerate(q["posts"]):
        y, lane = q["y"][post], q["lane"][post]
        if j == src:
            slit = y - knife
            # A dark channel makes the edge of the knife distinct from the parchment.
            channel = abs(slit + .052 * lane) > .132 + .076 * h.level
            fold = (np.cos(31 * y + lane * 4) > -.55) | release
            print_on(rgb, post, c["oak"], (slit > .04) * channel * fold * .62)
            print_on(rgb, post, c["paper"], (slit < -.04) * channel * fold * (.29 + .25 * lane))
            print_on(rgb, post, c["honey"], (slit > 0) * channel * (lane < .52) * (.43 + .29 * h.level))
        else:
            binding = np.abs(y - .5)
            print_on(rgb, post, c["leather"], (binding > .42 - .18 * bass) * (.18 + .67 * energy))
            print_on(rgb, post, c["honey"], (abs(binding - .32 + .18 * bass) < .045) * (.22 + .52 * energy))
            if release:
                print_on(rgb, post, c["paper"], (binding < .48) * min(1., s.since * 1.6) * (.57 if s.since < 3 else .23))
        if k < 1.4:
            lift = abs(y - .5) - .59 * k + .065 * lane
            print_on(rgb, post, c["honey"], (abs(lift) < .14) * go * .72)
            print_on(rgb, post, c["bone"], (abs(lift) < .055) * go * .46)
    ends = q["ends"]
    hinge = (q["x"][ends] > .5) == src
    corner = q["diagonal"][ends]
    print_on(rgb, ends, c["oak"], hinge * .74)
    print_on(rgb, ends, c["honey"], (corner == (pair % 2)) * (hinge | release) * (.3 + .45 * bass))
    if release:
        print_on(rgb, ends, c["paper"], (~corner) * .56)
    rgb *= dim * s.light * alive * (1.06 if release else .87)

    # Fine edge and blade, then loose flecks shed from the last few cuts.
    post = q["posts"][src]
    width = .068 + .063 * h.level
    tip = q["y"][post] - knife + .052 * q["lane"][post]
    glow = (.42 + .58 * dim) * s.hero_light * alive
    print_on(rgb, post, c["bone"], (abs(tip) < width) * glow * (1.06 + .4 * h.level))
    print_on(rgb, post, c["dust"], (abs(tip + width + .045) < .025) * glow)
    print_on(rgb, ends, c["bone"], hinge * (q["y"][ends] > .5) * (knife > .88) * glow)
    for w in q["dust"]:
        w[1] += db
        p = q["posts"][w[2]]
        fall = w[0] - .067 * w[1] ** 1.5 + .12 * (q["lane"][p] - w[3])
        cloud = (abs(q["y"][p] - fall) < .075) & (q["grain"][p] > .72)
        print_on(rgb, p, c["dust"], cloud * (1 - w[1] / 5) * glow)
    q["dust"] = [w for w in q["dust"] if w[1] < 5]
