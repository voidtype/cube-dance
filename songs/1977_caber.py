"""McFunk at the Highland Games. A peat log balances over two red palms, the brass
binding sliding with the reed and the butt staggering with the low notes. On the
break it hangs by one end. The heave sends two opposite ends cartwheeling across
the front, spilling chalk on the clap and planting at twelve. The next throw
splits in depth, the far pair of ends turning against the near ones."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "McFunk", "artist": "Culprate, Torqux", "bpm": 125.0, "seconds": 283}
SWATCHES = {"peat": "#ad390e", "oak": "#fa6814", "brass": "#ffbf08",
            "palm": "#ff2918", "chalk": "#84ffde", "sun": "#fff1a2"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # One unit is a quarter turn about the centre of the audience's view.
    clock = (np.arctan2(x, y) * (2 / np.pi)).astype(np.float32)
    rim = np.maximum(abs(x), abs(y))
    # Distances from the front top and bottom centre, around the lintel and sill.
    path = abs(x) + 1 - abs(y) + 0.72 * (1 - z)
    return dict(score=Score(), reed=Hero("lead", 290, 565), low=Hero("bass", 48, 245),
                g=g, clock=clock, rim=rim, path=path,
                face=np.where(z > .67, 1., np.where(z < -.68, .46, .7)).astype(np.float32),
                grain=(.64 + .27 * (g.lane > .44) + .09 * g.grain).astype(np.float32),
                count=0, time=0., foot=0, lift=9., dust=9., grip=0., roll=0.,
                swing=0., ring=.4, strike=9., tilt=0., target=0.)


def paint(rgb, colour, level):
    for k in range(3):
        rgb[:, k] += level * colour[k]


def render(f, rgb):
    d, c = f.state, f.colour
    h, low, g = d["reed"], d["low"], d["g"]
    s = d["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    low.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        d.update(count=0, time=0., foot=0, lift=9., dust=9., strike=9.,
                 grip=0., swing=0., tilt=0., target=0., roll=0.)
    if s.drop:
        d.update(count=0, time=0., roll=0., foot=0)
    elif e.beat:
        d["count"] += 1
    d["time"] += dt
    n, t = d["count"], d["time"]
    answer, pair, act = n // 8 % 2, n // 16 % 2, s.scene % 4
    big = max(s.drive, s.storm)
    live = min(1., 4 * f.energy)
    throw = s.since < 8
    double = s.drops >= 2
    d["lift"] = 0. if e.kick or s.drop else d["lift"] + dt
    d["dust"] = 0. if e.snap else d["dust"] + dt
    d["strike"] += dt
    if h.note:
        d["ring"], d["strike"] = h.pitch, 0.
    if e.kick:
        d["foot"] += 1
    if low.note or e.kick:
        d["target"] = (1 if d["foot"] % 2 else -1) * (.09 + .25 * low.pitch)
    d["grip"] += (low.level - d["grip"]) * (1 - np.exp(-dt * 9))
    d["tilt"] += (d["target"] - d["tilt"]) * (1 - np.exp(-dt * 6))
    d["swing"] += dt * (.36 + 1.75 * d["grip"])
    wob = d["tilt"] + .13 * np.sin(d["swing"])
    x, y, z, face = g.x, g.y, g.z, d["face"]
    bass = d["grip"]
    kick = max(0., 1 - d["lift"] / .86)
    note = max(h.level, max(0., 1 - d["strike"] * 2.8))
    hush = min(1., .19 + .102 * max(0., s.togo)) if not throw else 1.
    power = (1.18 if throw else .64 + .28 * big) * live * hush
    # The heave is ballistic. The end with the brass collar lands first, then
    # the shaft rocks past vertical and settles. Later throws start on kicks.
    flight = s.storm > .65 and s.drops > 0
    if throw:
        u = min(1., s.since / (3.6 if double else 3.))
        d["roll"] = (6 if double else 2) * (u * (.55 + .45 * u))
        if u == 1:
            v = s.since - (3.6 if double else 3.)
            d["roll"] += .34 * np.sin(5 * v) * np.exp(-v * 1.3)
    elif flight:
        pace = (.38, .68, .25, .5)[act]
        d["roll"] += (-1 if pair else 1) * dt * pace * (.46 + bass + 1.25 * kick)
    else:
        d["roll"] = 0.
    if flight or throw:
        turn = d["roll"] + (.12 if throw else .42) * wob
        if double and (throw or act != 2):
            turn = np.where(z > 0, turn, -turn + .18)
        off = d["clock"] - turn
        along = off - 2 * np.floor(.5 * (off + 1))
        crown = np.cos(off * np.pi * .5) > 0
        wide = .255 + .12 * bass + .155 * throw + .045 * answer
        show = (z > -.08) | (z < -.72) | (pair == 1)
        shaft = (abs(along) < wide) & show
        collar = along / wide
    else:
        # The upright is carried on a shoulder. The tip leans before the foot
        # catches up. Near the end of the run-up the shoulder changes.
        side = 1 if (pair ^ (act % 2)) else -1
        bow = side * x - .91 + wob * (.64 * y + .32)
        shaft = (abs(bow) < .20 + .12 * bass) & (z > .44 - .37 * big)
        collar = y - .31 * kick - .19 * wob
        crown = (y > -.45) & (side * x > 0)
        if big > .48 and (s.opened > 8 or s.drops):
            # A short counterweight kicks up on the opposite shoulder.
            other = (side * x < -.76) & (z > .69) & (abs(y + .63 - .52 * bass - .61 * kick) < .29 + .11 * answer)
            shaft |= other
    band = abs(collar - (.64 * d["ring"] - .21))
    bind = (band < .17 + .08 * note) & shaft & crown
    ends = (abs(collar) > .75) & shaft
    body = shaft & ~bind & ((band > .28) | ~crown)
    paint(rgb, c["peat"], body * d["grain"] * face * (.93 * power))
    paint(rgb, c["oak"], ends * face * power * (.48 + .45 * bass))
    paint(rgb, c["brass"], bind * face * power)
    # A stomp closes the palms under the weight, then pushes them apart.
    # They wrap round both lower corners and climb the posts on the rebound.
    palm = abs(d["path"] - (.38 + .9 * (1 - kick)**2 + .27 * wob))
    hands = (palm < .21 + .19 * bass + .09 * throw) & (y < 0) & (z > -.85)
    strong = np.where((x > 0) == bool(d["foot"] % 2), 1., .54)
    paint(rgb, c["palm"], hands * strong * power * (.58 + .78 * kick))
    toe = (y < -.78) & (abs(z - .04) < .13 + .35 * bass)
    paint(rgb, c["oak"], toe * power * (.25 + .7 * big))
    # The clap knocks loose two hard arcs of chalk. Hats strike the ferrules.
    dust = d["dust"]
    if dust < .96:
        arc = abs(d["path"] - (.06 + 2.58 * dust - .65 * dust**2))
        flecks = (arc < .24) & (y > 0) & (g.grain > .15 + .43 * dust)
        paint(rgb, c["chalk"], flecks * power * (1 - dust) * (.48 + .54 * big))
    if big > .35:
        hat = max(0., 1 - abs(f.audio.beat - .53) * 5) * min(1., 3 * e.air)
        pins = (abs(z - (.28 if answer else -.27)) < .16) & (y > .75)
        paint(rgb, c["chalk"], pins * hat * power)
    if throw:
        # A yard line of turf torn up by the impact, with a second at the far end.
        scorch = abs(abs(x) + .6 * (1 - z) - (s.since % 2) * 1.12)
        paint(rgb, c["brass"], (scorch < .29) * (abs(y) > .8) * face * .78 * live)
    rgb *= s.light * (1 - .18 * note)
    paint(rgb, c["sun"], bind * face * (note * s.hero_light * live * (.42 + .58 * hush)))
