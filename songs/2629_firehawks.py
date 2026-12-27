"""A grass fire breaks against a creek. The high call sends a fork-tailed shadow
through violet smoke, one coal swinging behind it. Twice the crossing fails.
Three hawks drop fire together on the far bank. Bass tears open the char, kicks
throw straw up in sheets and snares blow the tops off. The second fire jumps back
against the wind, burning down from the crown as well as up from the stubble."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Burn It Down", "artist": "Audio", "bpm": 176.0, "seconds": 399}
SWATCHES = {"sedge": "#ff5403", "straw": "#ffcc32", "coal": "#e60d02",
            "smoke": "#9052ce", "spark": "#fff3ad"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    foot = np.flatnonzero((cube.rails | cube.corners) & (y < .5))
    stem = np.flatnonzero(cube.posts)
    crown = np.flatnonzero((cube.rails | cube.corners) & (y > .5))
    lane = g.lane.astype(np.float32)
    # A path from the left bank, over the front lintel and down to the right.
    paths = []
    for a, b, end in ((1, 3, 7), (0, 2, 6), (1, 3, 2)):
        parts, lengths = [], []
        for i, (j, k) in enumerate(((a, b), (b, end), (end, end ^ 2))):
            ix, u = cube.route(j, k)
            choose = cube.edges[ix] | (u < .5) | (i == 2)
            parts.append(ix[choose])
            lengths.append(u[choose] + i)
        ix = np.concatenate(parts)
        paths.append((ix, np.concatenate(lengths).astype(np.float32), lane[ix]))
    return dict(score=Score(), call=Hero("lead", 450, 910), growl=Hero("bass", 45, 215),
                foot=foot, stem=stem, crown=crown, x=x, y=y, z=z, lane=lane,
                paths=paths, wind=0., flight=10., hot=0., kick=9., snap=9.,
                blows=0, clock=0., burn=0., talon=0., high=.4)


def ink(rgb, idx, tone, v):
    p = np.flatnonzero(v > .01)
    if p.size:
        a, m = idx[p], v[p].astype(np.float32)
        for j in range(3):
            rgb[a, j] += m * tone[j]


def render(f, rgb):
    q, c = f.state, f.colour
    h, bass = q["call"], q["growl"]
    s = q["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    bass.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        q.update(wind=0., flight=10., hot=0., kick=9., snap=9., blows=0, clock=0., burn=0., talon=0.)
    q["clock"] += db
    q["kick"] = 0 if e.kick else q["kick"] + db
    q["snap"] = 0 if e.snap else q["snap"] + db
    q["blows"] += e.snap
    q["flight"] += db
    q["talon"] *= np.exp(-db * 3.2)
    if h.note:
        q["talon"], q["high"] = 1., h.pitch
        if q["flight"] > 7:
            q["flight"] = 0.
    if s.drop:
        q["flight"] = 0.
    second = s.drops >= 2 or bool(f.track and f.track.phrase and f.track.phrase.name == "Chorus 2")
    peak = s.since < 8
    block = int(s.since // 8) if s.drops else e.beats // 8
    act = (s.scene + 2 * second) % 4
    live = min(1., .27 + f.energy * 2.3)
    drive = max(s.drive, .95 * s.storm)
    if f.track and f.track.phrase and f.track.phrase.kind in ("intro", "outro", "down"):
        drive *= .11
    heat = .52 * e.rumble + .48 * bass.level
    q["hot"] += (heat - q["hot"]) * (1 - np.exp(-db * 8))
    q["burn"] += (drive - q["burn"]) * (1 - np.exp(-db * (5 if drive > q["burn"] else .7)))
    go, low = q["burn"], q["hot"]
    reverse = -1 if second else 1
    q["wind"] += db * (.32 + .69 * go + .47 * bass.pitch) * (-1 if act == 1 else 1)
    wind, k, sn = q["wind"], q["kick"], q["snap"]
    # Save the unburnt bank. The crack in the centre stays black even at full tilt.
    floor = q["foot"]
    x = (q["x"][floor] - .5) * reverse
    z, lane = q["z"][floor], q["lane"][floor]
    creek = abs(x) > .052 + .025 * np.sin(4 * wind + lane * 6)
    fire = creek & ((x < 0) | (s.storm > .58) | peak) & (z > .91 - .29 * go)
    rag = np.sin(30 * x + 6 * z - wind * 2 + 4 * lane) + .5 * np.sin(63 * z + wind)
    ink(rgb, floor, c["sedge"], fire * (rag > .19 - .23 * low) * (.5 + .38 * low))
    ink(rgb, floor, c["straw"], fire * (rag > .61) * (.26 + .33 * low))
    if k < 1.25:
        heel = abs(x) + (1 - z) * .61
        ink(rgb, floor, c["spark"], creek * (abs(heel - k) < .113) * go * .46 * (z > .35))

    # Each strip is an individual blade. A bank of them folds in the wind.
    posts = q["stem"]
    y, x, z, r = (q[name][posts] for name in ("y", "x", "z", "lane"))
    far = (x - .5) * reverse > 0
    lead = far if (block // 2) % 2 == 0 else ~far
    if peak:
        lead = far
    sway = .5 + .5 * np.sin(5 * r + wind * 1.7 + 3 * x + 1.4 * z)
    tip = (.13 + .38 * low + .3 * sway + .21 * bass.pitch) * (.32 + .68 * go)
    tip *= np.where(lead, 1., .54).astype(np.float32)
    if s.storm < .5 and not peak:
        tip *= np.where(far, .12, 1.).astype(np.float32)
    if peak:
        tip = np.where(far, .94 + .13 * sway, tip + .12).astype(np.float32)
    a = 1 - y if second and (act == 2 or block % 4 == 1) else y
    if act == 3:
        a = np.where(lead, y, 1 - y)
    blade = tip - a
    crack = np.sin(23 * y + 8 * r - wind * 1.8) + .46 * np.sin(49 * y + wind)
    front = (.71 + .29 * z) * ((z > .5) | ((r < .38) & (go > .58)))
    ink(rgb, posts, c["coal"], (crack > .85 - .35 * low) * (a < tip + .26) * front * (.48 + .5 * low))
    ink(rgb, posts, c["sedge"], (blade > 0) * (blade < .19 + .14 * low) * front * (.52 + .27 * go))
    ink(rgb, posts, c["straw"], (abs(blade) < .081 + .038 * peak) * (tip > .13) * front * (.80 * go + .24))
    if k < 1.2:
        jet = (1.48 * k - y - .16 * r)
        ink(rgb, posts, c["spark"], np.clip(1 - abs(jet) / .18, 0, 1) * go * front * .68)
    # Smoke on the lintel. The backbeat rips a fan of embers out of alternate corners.
    roof = q["crown"]
    x, z, r = (q[name][roof] for name in ("x", "z", "lane"))
    w = x if q["blows"] % 2 else 1 - x
    smoke = np.sin(9 * x + .49 * wind + 3 * r + 4 * z)
    ink(rgb, roof, c["smoke"], (smoke > .68) * (z > .65) * (.24 + .27 * h.shine) * (.3 + .7 * z))
    if sn < 1.7:
        fan = abs(w + (1 - z) * .55 + .21 * r - 1.19 * sn)
        ink(rgb, roof, c["straw"], np.clip((.238 - fan) * 6, 0, 1) * go * (.46 + .23 * z) * (z > .44))
    if peak or (act == 1 and go > .6):
        ink(rgb, roof, c["coal"], (smoke < -.73) * (z > .58) * (.45 + .49 * low))
    rgb *= live * s.light * (.28 + .72 * min(1., max(0., s.togo / 8))) * (1.02 if peak else .81)

    # Two false crossings before release. One glowing twig swings below a black cutout.
    age = q["flight"]
    if 24 < s.togo <= 32 or 8 < s.togo <= 16:
        age = (32 if s.togo > 24 else 16) - s.togo
    if peak:
        age = 4.4 + 1.5 * s.since if s.since < 2.4 else q["flight"]
    for j, (idx, along, branch) in enumerate(q["paths"]):
        if j and not peak:
            break
        t = age - .38 * j
        if not 0 <= t < 7:
            continue
        head = .04 + .42 * t + .09 * np.sin(3 * t) + .11 * q["high"]
        u = (3 - along if second else along) - head
        gap = u + .14 * (branch - .5) * np.cos(5 * t)
        rgb[idx[abs(gap) < .33]] *= .46 if peak else .055
        rim = (abs(gap) > .25) & (abs(gap) < .37)
        fork = (gap < -.34) & (gap > -.62) & (branch > .52)
        ink(rgb, idx, c["smoke"], (rim | fork) * live * s.hero_light * (.78 + .35 * h.level))
        twig = abs(u + .12 + .08 * np.sin(t * 4.5))
        strength = live * s.hero_light * min(1., 7 - t)
        ink(rgb, idx, c["sedge"], (twig < .086) * strength)
        ink(rgb, idx, c["spark"], (twig < .042 + .044 * q["talon"]) * strength * (.88 + .26 * h.level))
