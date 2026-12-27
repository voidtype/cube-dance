"""Icarus is a flying fish. A silver nose and two translucent fins leap out
of the bass swell and reach higher on each phrase of the synth. The sun hangs
at the end of the glide. On contact the fins ignite and fold into a long
backwards dive. After the second ascent a reflection leaps up to meet it."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Icarus - Fred V & Grafix Remix", "artist": "Madeon, Fred V, Grafix", "bpm": 174, "seconds": 310}
SWATCHES = {"sea": "#122dff", "crest": "#04b9ff", "glass": "#13f6bf",
            "silver": "#dbffff", "sun": "#fff09a", "wax": "#ff6107"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # Distance unfolded along the three front beams. Separate the two
    # skins of the truss so a wing can open independently on each.
    sky = np.zeros(cube.n, bool)
    sky[cube.paths[3]] = True
    face = np.flatnonzero(sky | ((z > 0) & (cube.corners | cube.posts)))
    u = np.where(sky, 1.5 + x * .5, np.where(x > 0, 2.5 - y * .5, .5 + y * .5))
    wing = np.where(z > .9, 1., -1.).astype(np.float32)
    sea = np.flatnonzero((cube.rails | cube.corners) & (y < 0))
    post = np.flatnonzero(cube.posts)
    sun = []
    for sign in (1, -1):
        gap = .5 * np.sqrt((x - sign)**2 + (1 - y)**2 + (1 - z)**2)
        close = np.flatnonzero(gap < 1.3)
        sun.append((close, gap[close], cube.diagonals[close], z[close]))
    return dict(score=Score(), synth=Hero("lead", 385, 925), time=0., kick=8., snap=8.,
                flight=0., high=.4, new=8., side=0, sun=sun, face=face,
                u=u[face], wing=wing[face], sea=sea, front=z[sea] > 0,
                water=np.minimum(abs(x[sea]), abs(z[sea])), slant=x[sea] + z[sea] * .51,
                grain=cube.rng.random(len(sea)).astype(np.float32), post=post,
                up=(y[post] + 1) * .5, near=z[post] > 0, bank=x[post] > 0)


def light(rgb, where, tone, value):
    for j in range(3):
        rgb[where, j] += tone[j] * value


def render(f, rgb):
    t, c = f.state, f.colour
    h = t["synth"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        t.update(time=0., kick=8., snap=8., flight=0., high=.4, new=8., side=0)
    t["time"] += dt
    t["kick"] = 0. if e.kick else t["kick"] + dt
    t["snap"] = 0. if e.snap else t["snap"] + dt
    t["new"] = 0. if h.note else t["new"] + dt
    if h.note:
        t["high"] = h.pitch
    clock = t["time"]
    alive = min(1., 3.7 * f.energy)
    flare = min(1., max(0., (12 - s.since) * .25))
    drive = max(s.drive, flare)
    fast = s.storm > .6
    pair = s.drops >= 2
    # Quiet attempts are parabolas on a single post. While the drums run
    # the fish carries over the lintel. A note opens its fins mid-flight.
    if s.drop:
        t["flight"], t["side"] = 0., (s.drops - 1) % 2
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro", "down", "outro")
    if quiet and not flare:
        drive *= .44
        fast = False
    speed = (1 + .64 * drive + .36 * h.shine) / (12 if s.scene % 3 != 2 else 8)
    t["flight"] += dt * speed
    if t["flight"] >= 1:
        t["flight"] %= 1.
        t["side"] ^= 1
    r = t["flight"]
    mirror = t["side"]
    hot = s.since < 8
    if hot:
        mirror = (s.drops - 1) % 2
        # A long stall, crumple and accelerating fall, then a splash.
        r = min(1., max(0., (s.since - 1.4) / 5.9))
        nose = 2 + r * r
        t["flight"] = 0.
        t["side"] = 1 - mirror
        direction = 1
    elif fast or (not quiet and s.scene % 2 and drive > .65):
        nose = 3 * r + .14 * np.sin(2 * np.pi * r)
        direction = 1
    else:
        reach = .55 + .42 * t["high"] + .52 * e.lift + .33 * (e.beats // 8 % 3) + .32 * drive
        nose = .09 + reach * 4 * r * (1 - r)
        direction = 1 if r < .5 else -1
    # The bass folds a sheet of cobalt across the water. A kick throws
    # paired breakers up the posts and leaves drops on the shore.
    sea, w = t["sea"], t["water"]
    tide = .5 + .5 * np.sin(2.6 * t["slant"] + clock * .85)
    depth = .09 + .36 * e.rumble + .12 * tide + .09 * flare
    wave = abs(w - .52 - .32 * np.sin(.77 * clock)) if s.scene % 2 else 1 - w
    near = np.where(t["front"], 1., .055)
    light(rgb, sea, c["sea"], (wave < depth) * near * (.49 + .44 * e.rumble))
    foam = abs(wave - depth) < .06
    light(rgb, sea, c["crest"], foam * near * (.6 + .31 * e.air))
    surge = t["up"] - .04 - (.76 + .18 * drive) * (1 - np.exp(-t["kick"] * 1.75))
    crest = np.clip(1 - abs(surge) * 6.7, 0, 1) * max(0., 1 - t["kick"] * .73)
    light(rgb, t["post"], c["crest"], crest * (.33 + .72 * drive) * (t["near"] | ((drive > .65) & (t["bank"] == mirror))))
    splash = max(0., 1 - abs(s.since - 7.4) * .8)
    light(rgb, sea, c["silver"], (t["grain"] > .77) * (splash + e.thump * drive * .28))
    # The solar disc and a detached arc. Snares sling a ring out of the disc.
    for j, (where, d, xlace, z) in enumerate(t["sun"]):
        if j != mirror:
            continue
        main = 1.
        radius = .156 + .039 * np.sin(clock * .51) + .052 * h.shine + .086 * flare
        rim = abs(d - radius)
        disc = ((d < radius) & ~xlace) | (rim < .033)
        light(rgb, where, c["wax"], disc * main * (.64 + .28 * drive))
        light(rgb, where, c["sun"], ((d < radius * .57) | (rim < .021)) * main * .84)
        ring = abs(d - radius - .085 - .84 * t["snap"])
        light(rgb, where, c["glass"], (ring < .079) * main * max(0., .83 - .68 * t["snap"]) * (.5 + .5 * drive))
        if hot:
            # Sunlight fans back down both side beams when the wings burn.
            feather = (z < .75) & (np.sin(d * 34 - s.since * 4) > .15)
            light(rgb, where, c["wax"], feather * (.85 - .4 * r))
    rgb *= alive * s.light * min(1., .26 + max(0., s.togo) * .098) * (1 - .21 * h.level)
    # The head stays intact. A forked tail stretches out behind the note.
    attack = np.exp(-t["new"] * 3)
    u = 3 - t["u"] if mirror else t["u"]
    span = .17 + .23 * h.level + .14 * attack + .12 * drive
    if hot:
        span = .77 - .61 * r + .07 * np.sin(s.since * 4)
    for twin in range(2 if pair and fast and (hot or int(s.since // 16) % 2 == 0) else 1):
        trail = (nose - (3 - u if twin else u)) * direction
        tip = abs(trail) < .078 + .055 * attack
        out = trail - .07 - t["wing"] * (.045 + .054 * np.sin(clock * 3.2))
        fins = (out > 0) & (out < span) & (abs(out - span * .68) > .038)
        if twin:
            fins &= (t["wing"] > 0) & (out < .32)
        if hot:
            fins &= (np.sin(out * 24 - t["wing"] * 1.5 + 2.7 * s.since) > -.58)
        tone = c["wax"] if hot else c["glass"]
        power = s.hero_light * alive * (.61 if twin else 1.) * min(1., .40 + max(0., s.togo) * .13)
        light(rgb, t["face"], tone, fins * power * (.67 + .32 * h.shine))
        light(rgb, t["face"], c["silver"], (tip | (abs(out - span) < .028)) * power * (.84 + .27 * attack))
