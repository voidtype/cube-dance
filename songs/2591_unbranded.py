"""Pairs of horns, a double red brand and dust the colour of tea. One clean
cream flank keeps edging out of line whenever the melody lifts. On the drop
it clears the fence, the brands come loose one at a time, and sky pours
through the gap. The returning herd parts and jumps both ways at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Maverick Souls", "artist": "Fred V & Grafix", "bpm": 174.02, "seconds": 248}
SWATCHES = {"horn": "#ffe599", "flank": "#fffae5", "brand": "#d42127",
            "tea": "#c36a25", "sky": "#00b2ae", "haze": "#5ef4cb"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    # A grazing line folded round the low rails. Y offsets the tips
    # between the four strips of a beam, so the horns hook upwards.
    low = np.flatnonzero(y < -.81)
    trail = np.arctan2(x[low], z[low]) * (2 / np.pi)
    top = np.flatnonzero(y > .81)
    sky = np.arctan2(x[top], z[top]) * (2 / np.pi)
    # Unfold the front into two jumping lanes: half sill, full post,
    # half lintel. No seam through either of the two front corners.
    face = np.flatnonzero(z > .81)
    q = np.arctan2(abs(x[face]), -y[face]) * (2 / np.pi)
    hoof = np.hypot(1 - abs(x), y + 1) + .63 * (1 - z)
    return dict(hero=Hero("lead", 340, 1210), score=Score(), low=low, top=top,
                trail=trail, hook=(y[low] + 1) * 1.2, sky=sky,
                face=face, q=q, side=np.sign(x[face]), rear=(.6 + .4 * z[low]),
                horizon=(.62 + .38 * z[top]), foot=hoof, grain=g.grain,
                cattle=0., air=0., bass=0., jump=0., home=1, mark=0, note=9.,
                crack=9., route=0., dust=[], hoof=1, x=x)


def stripe(d, width):
    return np.clip((width - abs(d)) * 64 + .5, 0, 1)


def paint(rgb, where, color, amount):
    for k in range(3):
        rgb[where, k] += color[k] * amount


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead", 340, 1210), dust=[], note=9., jump=0., mark=0,
                 cattle=0., air=0., bass=0., crack=9., route=0., home=1, hoof=1)
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if s.drop:
        w.update(mark=e.beats, jump=.49, route=.49, home=1 if s.drops % 2 else -1)
    n = e.beats - w["mark"]
    bar, scene = n // 8 % 4, n // 32 % 4
    burst = max(0., min(1., (11 - s.since) / 3))
    live = min(1., f.energy * 4.4)
    run = max(s.drive, burst, .7 * e.drive)
    free = max(burst, run * (.29 + .71 * s.storm)) if s.drops else .12 * run
    w["bass"] += (e.rumble - w["bass"]) * (1 - np.exp(-dt * 7))
    bass = w["bass"]
    w["note"] += dt
    if h.note:
        w["note"] = 0.
        w["jump"] = min(1., .24 + h.pitch)
        if w["route"] < .47 and s.since > 4:
            w["home"] = 1 if h.pitch > .43 else -1
    w["crack"] = 0 if e.snap else w["crack"] + dt
    if e.kick or s.drop:
        w["hoof"] *= -1
        w["dust"] = (w["dust"] + [[0., w["hoof"], run]])[-3:]
    w["air"] += dt * (.058 + .095 * run)
    w["cattle"] += dt * (.058 + .09 * bass + .11 * run + .125 * e.thump) * (-1 if scene == 2 else 1)
    # The same pair of strokes on each animal. As the first one jumps,
    # the marks on the others peel off and slide away under the rail.
    path = w["trail"]
    if scene == 1 or (s.drops >= 2 and bar % 2):
        path = abs(path)
    position = path - w["cattle"]
    animal = np.floor(position + .5)
    d = position - animal
    leave = np.clip((s.since - (animal % 4) * 1.75) * .8, 0, 1) if s.drops else 0.
    if s.calm > 5 or scene == 3:
        leave = 0.
    girth = .135 + .078 * bass
    brand = stripe(abs(d + leave * .32) - .082, .041) * (1 - leave)
    sweep = abs(d) - girth - .074 - w["hook"] * .43
    tip = stripe(sweep, .048)
    coat = stripe(d, girth) * (1 - brand)
    paint(rgb, w["low"], c["horn"], tip * w["rear"] * (.53 + .43 * bass))
    paint(rgb, w["low"], c["tea"], coat * w["rear"] * (.39 + .41 * bass))
    paint(rgb, w["low"], c["brand"], brand * w["rear"] * 1.16)
    # Each kick throws an asymmetric fan of dust from the two front feet.
    for puff in w["dust"]:
        age, side, force = puff
        radius = .19 + 1.47 * age
        spread = w["foot"] - radius * (1 + .26 * side * w["x"])
        plume = stripe(spread, .21 + .13 * age) * (.27 + .72 * (w["grain"] > .36 + age * .21))
        rgb += (plume * (.26 + .74 * force) * max(0., 1 - .91 * age))[:, None] * c["tea"]
        puff[0] += dt
    w["dust"] = [p for p in w["dust"] if p[0] < 1.4]
    # The horizon starts as a thin slot and tears open on the backbeat.
    horizon = w["sky"]
    sway = .51 * np.sin(w["air"] + bar * .64)
    opening = stripe(horizon - sway, .145 + .48 * free + .27 * burst)
    paint(rgb, w["top"], c["sky"], opening * w["horizon"] * (.48 + .42 * free))
    if w["crack"] < 1.15:
        wind = abs(horizon + .19 * sway) - w["crack"] * 1.52
        cut = stripe(wind, .119 + .076 * run)
        paint(rgb, w["top"], c["haze"], cut * w["horizon"] * (.29 + .64 * run))
    # A spreading gap of sky on the posts. Each pair takes off one stride
    # apart, then lands as the other rises. The bass stretches the stride.
    side, q, ids = w["side"], w["q"], w["face"]
    # The marks on the near flanks rise above the rail, one pair per side.
    # The first peels off after two beats, the other waits for the answer.
    peel = np.clip((s.since - 4 + 2 * side) * .55, 0, 1) if s.drops and s.calm < 5 else 0.
    shoulder = .73 + .085 * np.sin(w["cattle"] * 6.28 + side) + .13 * bass
    irons = stripe(abs(q - shoulder - peel * .53) - .086, .037)
    paint(rgb, ids, c["brand"], irons * (1 - peel) * 1.1)
    if free > .13:
        stride = (w["cattle"] * (.64 if scene == 1 else .49) + side * (.25 if bar < 2 else 0.)) % 1
        leap = np.sin(np.pi * stride)
        lift = .49 + (.62 + .47 * bass) * leap
        sky = stripe(q - lift, .11 + .09 * bass + .08 * burst)
        paint(rgb, ids, c["sky"], sky * free * .82)
        paint(rgb, ids, c["horn"], stripe(abs(q - lift) - .245, .047) * free * .77)
    hold = .3 + .7 * min(1., max(s.togo / 8, 0.))
    rgb *= s.light * hold * (1 - .19 * h.shine)
    # The unbranded animal. It noses up to the fence but can only
    # clear it when the drums return. Pitch sets the apex, not speed.
    lift = w["jump"] * np.exp(-max(0., w["note"] - .18) * 1.05)
    goal = .31 + .16 * np.sin(1.73 * w["air"]) + .23 * lift + free * (.29 + .84 * lift)
    if s.since < 3:
        w["route"] = .49 + 1.22 * np.sin(np.pi * s.since / 3)
    else:
        w["route"] += (goal - w["route"]) * (1 - np.exp(-dt * 7))
    dist = q - w["route"]
    twin = (s.drops >= 2 and free > .5) or (scene == 1 and bar % 2 and run > .6)
    shown = (1. if twin else (side == w["home"])) * s.hero_light * (.52 + .48 * hold)
    size = .116 + .057 * h.shine + .095 * burst
    cream = stripe(dist, size)
    horns = stripe(abs(dist) - size - .105, .046)
    flank = (.68 + .44 * h.level + .22 * np.exp(-w["note"] * 4) + .23 * burst)
    rgb[ids] *= (1 - .92 * stripe(dist, size + .09) * shown)[:, None]
    paint(rgb, ids, c["flank"], cream * shown * flank)
    paint(rgb, ids, c["horn"], horns * shown)
    rgb *= live
