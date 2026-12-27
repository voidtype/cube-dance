"""A remora hanging on under a leviathan. The chopped voice knocks the little zinc
fish back along the front lintel, its tail buckles and the comb grips again.
The great fish breathes in slits of blue. At the drop plum water strips off its
flanks, drawing the tail out to a filament. On the return it rolls and dives,
carrying the little sucker under the opposite shoulder."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Holdin On", "artist": "Flume", "bpm": 180.0, "seconds": 154}
SWATCHES = {"plum": "#ad107e", "wake": "#ed53cd", "hide": "#372093",
            "gill": "#386bf5", "zinc": "#8daabe", "disc": "#e5fffb"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # Unwrap the front face, with room for the sucker to turn over either shoulder.
    arch = np.flatnonzero((cube.posts | (cube.rails & (y > .5) & (z > .91) & (abs(x - .5) < .39))
                            | (cube.corners & (y > .5))) & (z > .83))
    along = np.where(cube.posts, np.where(x < .5, y - 1, 2 - y),
                     np.where(cube.corners, (x > .5).astype(np.float32), x))[arch]
    # The other strips run from the prow to the trailing edge, bowing around the posts.
    stream = np.flatnonzero(cube.rails & ~np.isin(np.arange(cube.n), arch))
    path = np.where(abs(x - .5) < abs(z - .5), x, np.where(x > .5, 2 - z, z - 1))[stream]
    posts = np.flatnonzero(cube.posts)
    keel = np.flatnonzero((cube.rails | cube.corners) & (y < .5) & (z > .36))
    arc = np.where(cube.corners, .5, np.where(z > .9, abs(x - .5), 1.5 - z))[keel]
    return dict(score=Score(), voice=Hero("voice", 280, 995), arch=arch, along=along,
                stream=stream, path=path, posts=posts, keel=keel, arc=arc,
                rib=cube.diagonals[arch], corner=cube.corners[arch],
                lane=g.lane.astype(np.float32), x=x, y=y, z=z,
                drift=0., kick=9., slap=9., slip=0., anchor=.62, tug=9., tone=.4,
                roll=0., breath=0., chop=0, fin=0, turn=False)


def shine(rgb, ids, col, amp):
    seen = np.flatnonzero(amp > .006)
    if seen.size:
        j, w = ids[seen], amp[seen].astype(np.float32)
        for i in range(3):
            rgb[j, i] += w * col[i]


def render(f, rgb):
    q, c = f.state, f.colour
    v = q["voice"]
    s = q["score"].follow(f, v)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(drift=0., kick=9., slap=9., slip=0., anchor=.62, tug=9., tone=.4,
                 roll=0., breath=0., chop=0, fin=0, turn=False)
    if s.drop:
        q["turn"] = s.drops > 1 or bool(f.track and any(
            p.kind == "down" and p.time < f.track.elapsed for p in getattr(f.track, "phrases", ())))
    back = q["turn"]
    q["kick"] = 0. if e.kick else q["kick"] + db
    q["slap"] = 0. if e.snap else q["slap"] + db
    q["fin"] += e.snap
    q["tug"] += db
    q["slip"] *= np.exp(-db * (1.8 if not v.on else .47))
    if v.note:
        q["chop"] += 1
        q["tug"], q["tone"] = 0., v.pitch
        q["slip"] = min(.35, q["slip"] + .135 + .075 * v.pitch)
    q["breath"] += (e.rumble - q["breath"]) * (1 - np.exp(-db * 5.5))
    bass, k, sn = q["breath"], q["kick"], q["slap"]
    burst = max(0., 1 - s.since / 10)
    alive = min(1., .34 + 2.8 * f.energy)
    go = max(.82 * s.storm, s.drive)
    block = (int(s.since) if s.drops else e.beats) // 8
    act = (s.scene + 2 * back) % 4
    flow = (1 if back else -1) * (.11 + go * .28 + .15 * bass + .48 * burst)
    q["drift"] += db * flow
    q["roll"] += db * np.pi / (4 if act == 1 else 8)
    tilt = np.sin(q["roll"])
    # Slipstreams in staggered lanes. Long ribbons become thin broken spray when it rolls.
    idx, u = q["stream"], q["path"]
    strip = q["lane"][idx]
    wave = u * (1.25 if act in (0, 3) else 2.1) + .53 * strip
    wave -= q["drift"] * (.85 + .3 * strip)
    crest = wave - np.floor(wave)
    duty = .085 + .09 * go + .082 * s.storm
    show = (q["z"][idx] > .24) | (strip < .31)
    shine(rgb, idx, c["plum"], (crest < duty) * show * (.48 + .52 * go))
    shine(rgb, idx, c["wake"], (crest < .055 + .055 * burst) * show * (.39 + .55 * s.storm))
    if block % 2 or burst:
        shine(rgb, idx, c["hide"], (abs(crest - .57) < .074) * show * (.52 + .32 * bass))

    # Kick flexes the keel from the midpoint out, bending round the two low corners.
    keel, arc = q["keel"], q["arc"]
    if k < 1.8:
        wave = arc - k * .87
        shine(rgb, keel, c["gill"], np.clip((.31 - abs(wave)) * 8, 0, 1) * go)
        shine(rgb, keel, c["zinc"], (abs(wave) < .063) * .58 * go)
    # The flank swells with the sub. A snare flips three gill plates open in succession.
    p = q["posts"]
    x, y, z, r = (q[key][p] for key in ("x", "y", "z", "lane"))
    eye = (x > .5) == bool((block // 2) % 2)
    side = np.where(eye, 1., .57).astype(np.float32)
    front = (z > .5) | ((r > .58) & (s.storm > .55))
    depth = (1 - y if act != 2 else y) + .085 * r + (x - .5) * (.24 * tilt)
    opening = .12 + .49 * bass + .15 * burst
    flank = depth - opening
    # Black seams between the plates stay visible through the fast water.
    split = np.cos(33 * depth + .7 * r + 2.5 * bass) > -.45
    shine(rgb, p, c["hide"], (flank < 0) * split * front * side * (.5 + .46 * go))
    shine(rgb, p, c["plum"], (abs(flank) < .155) * split * front * (.43 + .52 * go))
    shine(rgb, p, c["wake"], (abs(flank) < .045) * front * (.21 + .6 * bass))
    if sn < 1.7:
        depth = y if q["fin"] % 2 else 1 - y
        gap = sn * .98 - depth - .08 * r
        gills = (abs(gap) < .065) | (abs(gap - .21) < .058) | (abs(gap - .42) < .047)
        shine(rgb, p, c["gill"], gills * go * (.46 + .54 * z))
        shine(rgb, p, c["zinc"], gills * (gap < .08) * go * .59)
    # In the burst, displaced water shears down (then up) both front pillars.
    if s.storm > .45:
        surge = y + .73 * q["drift"] + .32 * r + .22 * x
        shine(rgb, p, c["wake"], (surge - np.floor(surge) < .13 + .1 * burst) * front * s.storm * .69)
    dim = .23 + .77 * min(1., max(0., s.togo / 8))
    rgb *= alive * dim * s.light * (.95 + .28 * burst - .2 * v.shine)

    # A fixed head with a spring behind it. Each syllable releases one tooth of the comb.
    idx = q["arch"]
    lane = q["lane"][idx]
    target = .634 + .095 * tilt + .091 * q["tone"] - .77 * q["slip"]
    if burst:
        target = .72 + .79 * np.sin(s.since * np.pi / 5) ** 2 - .35 * q["slip"]
    q["anchor"] += (target - q["anchor"]) * (1 - np.exp(-db * (12 if q["tug"] < .2 else 4.4)))
    d = q["anchor"] - (1 - q["along"] if back else q["along"])
    flick = np.exp(-q["tug"] * 1.75)
    bend = np.sin(d * 17 - q["tug"] * 6) * (.04 + .23 * flick + .07 * v.level)
    size = .26 + .13 * v.level + .84 * burst
    tail = (d > .081) & (d < size + bend * (lane - .5))
    thin = abs(lane - .5 - bend) < .45 - .29 * burst
    pad = (d > -.099) & (d < .072)
    teeth = np.cos(138 * d + .65 * (q["chop"] % 2)) > -.25
    teeth = np.where(q["corner"], q["rib"], teeth)
    # One strand of the tail stays taut from nose to wake, even on the turn.
    thin |= (lane > .34) & (lane < .58)
    rgb[idx[(tail & thin) | pad]] *= .07
    strength = s.hero_light * alive * (.65 + .35 * dim)
    shine(rgb, idx, c["zinc"], tail * thin * strength * (.56 + .51 * v.shine))
    shine(rgb, idx, c["plum"], tail * (d > size - .09) * strength)
    shine(rgb, idx, c["disc"], pad * teeth * strength * (1.04 + .45 * flick))
    shine(rgb, idx, c["gill"], (abs(d + .116) < .021) * strength)
