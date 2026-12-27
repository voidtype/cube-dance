"""Le voyage de Pénélope as a water ballet seen through the side of the pool.
Two pairs of rose legs unfold from a jade meniscus. Each lead note points a new toe,
the bass lifts the water and the drum strokes send reflections across the tiles.
The pool empties above the line before the refrain. Eight legs rise together, curl
over the rim and scissor in a slow screw, then fold under the glass again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Le voyage de Pénélope", "artist": "Air", "bpm": 129.77, "seconds": 190}
SWATCHES = {"jade": "#00c595", "deep": "#006e79", "milk": "#baffdd",
            "rose": "#ff659a", "blush": "#ffb0b4", "toe": "#fff2db"}


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Each pair uses the two sides of a post. Beyond the toe the leg folds onto the roof.
    roof = cube.rails & (y > 0)
    legs = np.flatnonzero(cube.posts | (cube.corners & (y > 0)) | roof)
    high = np.where(roof, 1 + np.maximum(0, 1 - np.minimum(abs(x), abs(z))),
                    np.where(cube.corners, 1, y))[legs]
    outside = np.where(roof, abs(x) > abs(z), abs(x) > .91)[legs]
    pair = p.quarter[legs]
    lane = 2 * pair + outside.astype(int)
    tiles = np.flatnonzero(cube.rails & (y < 0) | (cube.corners & (y < 0)))
    # Distance round the floor from the middle of the front edge, folded at the back.
    path = np.where(abs(x) < abs(z), np.where(z > 0, abs(x), 4 - abs(x)), 2 - z)[tiles]
    return dict(hero=Hero("lead", 265, 610), score=Score(fade=False),
                legs=legs, high=high, pair=pair, lane=lane, tiles=tiles, path=path,
                side=np.sign(x[tiles]), ripples=p.lane[tiles].astype(np.float32),
                time=0., kick=9., snap=9., step=0, pitch=.45, bass=0., reach=np.zeros(8))


def put(rgb, idx, ink, amount):
    on = np.flatnonzero(amount > .005)
    if on.size:
        at, v = idx[on], amount[on].astype(np.float32)
        for j in range(3):
            rgb[at, j] += ink[j] * v


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(time=0., kick=9., snap=9., step=0, pitch=.45, bass=0.)
        st["reach"].fill(0)
    st["time"] += db
    st["kick"] = 0. if e.kick else st["kick"] + db
    st["snap"] = 0. if e.snap else st["snap"] + db
    st["bass"] += (e.rumble - st["bass"]) * (1 - np.exp(-db * 6))
    b = st["bass"]
    if h.note:
        st["step"] += 1
        st["pitch"] = h.pitch
    t, k, snap = st["time"], st["kick"], st["snap"]
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro", "outro")
    first = s.since < 8
    chorus = max(s.storm, float(first))
    life = min(1., .24 + 2.4 * f.energy)
    go = max(s.drive, .85 * chorus) * life
    if quiet:
        go *= .16
        chorus = 0.
    open_up = min(1., max(0., (s.togo - .25) / 7.75)) if s.since > 12 else 1.
    section = s.scene % 4
    phase = (s.since if s.drops else t) * np.pi / 4
    if s.drops >= 2:
        phase = -phase
    # The surface breathes as one, with a second thin band underneath.
    idx, y, lane = st["legs"], st["high"], st["lane"]
    water = -.09 + .19 * b + .038 * np.sin(.47 * t)
    d = y - water
    put(rgb, idx, c["jade"], ((d < .034) & (d > -.11 - .13 * b)) * (.43 + .43 * b))
    put(rgb, idx, c["milk"], (abs(d) < .032) * (.49 + .32 * e.thump))


    # Stripes of refracted light rock from side to side. The kick splits the nearest one.
    floor, u = st["tiles"], st["path"]
    offset = .25 * np.sin(.39 * t) * st["side"] + .19 * st["ripples"]
    bands = np.cos((u + offset) * np.pi * (2 if section != 2 else 3) - .6 * phase)
    shade = (.48 + .47 * go) * (u < (1.65 + .65 * chorus))
    put(rgb, floor, c["jade"], (bands > .87 - .18 * b) * shade * (.55 + .33 * b))
    put(rgb, floor, c["deep"], (bands < -.91) * shade * (u < 1))
    if k < 1.6:
        wake = 3.2 * k - u
        put(rgb, floor, c["milk"], np.clip(1 - abs(wake) / .44, 0, 1) * go)
        put(rgb, idx, c["jade"], (abs(d + .91 - 1.65 * k) < .19) * (d < 0) * go)
    # On the snare two arcs break away from the surface and meet on the overhead beams.
    if snap < 1.5:
        arc = abs(y - 1.68 * snap)
        put(rgb, idx, c["blush"], np.clip((.22 - arc) * 7, 0, 1) * go * open_up * (.9 - .36 * (st["pair"] >= 2)))
    rgb *= (.33 + .67 * open_up) * (1 - .23 * h.shine) * life * (1.36 if first else 1)

    # Mirrored kicks, then a canon, then a split with the opposite pair answering.
    n = np.arange(8)
    couple = n // 2
    turn = (1, -1, 1, -1)[section]
    bias = (np.array([0, 1, 3, 2]) if section & 1 else np.array([0, 0, 2, 2]))[couple]
    angle = turn * phase - bias * np.pi / 2 + np.pi * (n % 2)
    if e.beats // 8 % 2:
        angle += (couple % 2) * np.pi
    split = np.sin(angle)
    reach = .34 + .25 * split + .22 * go + .16 * chorus + .15 * b
    solo = (0, 3, 1, 2)[st["step"] % 4]
    point = (n == solo) | ((n == (solo ^ 3)) & (chorus > .62))
    reach += point * (.18 + .52 * st["pitch"]) * (.5 + .5 * h.shine)
    reach *= np.where(couple < 2, 1, .10 + .32 * go + .31 * chorus)
    if quiet:
        reach *= np.where(couple == solo // 2, .95, .16)
    if s.since < 4:
        reach = 1.56 + .27 * np.sin(angle) - .35 * np.sin(s.since * np.pi / 4)
    dip = max(0., np.cos(phase / 2)) ** 12 if not first else 0.
    reach *= (1 - .91 * dip) * open_up
    st["reach"] += (reach - st["reach"]) * (1 - np.exp(-db * (14 if s.since < .6 else 6)))
    length = st["reach"].astype(np.float32)[lane]
    gap = length - d
    knee = abs(d - .51 * length)
    shape = (d > .10) & (gap > 0) & (knee > .065)
    focus = np.where(st["pair"] < 2, 1., .46 * ((lane % 2 == e.beats // 8 % 2) | first)).astype(np.float32)
    strength = focus * (.57 + .24 * go + .18 * chorus) * life
    put(rgb, idx, c["rose"], shape * strength)
    put(rgb, idx, c["blush"], shape * (gap < .42 * length) * strength * .42)
    put(rgb, idx, c["toe"], (abs(gap) < .09) * (d > .1) * strength *
        (.55 + point[lane] * (.42 + .75 * h.level)))
    # An upside-down echo stays below the water, broken by narrow dark seams.
    echo = (lane % 2 == 0) & (d < -.29) & (-d < .23 + .72 * length) & (np.sin(28 * d + phase) > -.1)
    put(rgb, idx, c["jade"], echo * strength * .56)
