"""The rent squeeze. Each syllable moves the one hot flat in a pair of cobalt tower blocks.
Kicks jack up the street, bass concertinas the storeys and claps blow the roof off.
At the drop orange windows spill into the bus lanes. The voice gets the flats to itself
in the break, until the returning low end hangs the whole city from the sky."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Big City Life - Odd Mob Remix", "artist": "Luude/Mattafix/Odd Mob", "bpm": 140, "seconds": 142}
SWATCHES = {"glass": "#1241ff", "sign": "#00bde5", "rent": "#ff4204",
            "room": "#ffcf62", "cab": "#ff1360"}


def setup(cube):
    a = Place(cube)
    x, y, z = cube.xyz.T
    p = np.flatnonzero(a.post)
    street = np.flatnonzero(cube.rails & (np.abs(z) >= 0.99) & (np.abs(x) < 1.001))
    lanes = np.flatnonzero(cube.rails & ~np.isin(np.arange(cube.n), street))
    joints = np.flatnonzero(a.corner)
    return dict(score=Score(), voice=Hero("voice", 490, 1430), sub=Hero("bass", 48, 180),
                blocks=(p, y[p], x[p] > 0, z[p] > 0),
                roads=(street, x[street], y[street] > 0, z[street] > 0),
                lanes=(lanes, z[lanes], y[lanes] > 0, x[lanes] > 0),
                joints=(joints, y[joints] > 0, z[joints] > 0, x[joints] > 0, cube.diagonals[joints]),
                k=9., clap=9., side=False, note=0., floor=0., n=0, phrase=0,
                late=False, rested=False, rush=99., pulse=0., bass=0., phase=0.)


def ink(rgb, idx, colour, w):
    j = np.flatnonzero(w > .008)
    if j.size:
        ix, power = idx[j], w[j].astype(np.float32)
        for k in range(3):
            rgb[ix, k] += colour[k] * power


def render(f, rgb):
    t, c = f.state, f.colour
    h, b = t["voice"], t["sub"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    b.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        t.update(k=9., clap=9., note=0., n=0, phrase=0, late=False, rested=False,
                 rush=99., pulse=0., bass=0., phase=0.)
    t["phase"] += dt
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    quiet = kind in ("intro", "up", "down")
    t["rested"] |= bool(s.drops and (s.calm > 12 or kind == "down"))
    t["rush"] += dt
    if s.drop or (t["rested"] and not quiet and e.drive > .65 and (e.beat or e.kick)):
        t.update(late=bool(t["rested"] or s.drops > 1), rested=False, rush=0., phrase=e.beats)
    n = e.beats - t["phrase"]
    flip, answer, act = n // 8 % 2, n // 16 % 2, n // 32 % 3
    open_up = min(1., max(0., (12 - t["rush"]) / 4))
    go = max(s.drive, open_up, .82 * e.drive if s.opened > 8 else 0.)
    if quiet:
        go *= .52 if kind != "down" else .31
    late = t["late"] or kind == "outro"
    t["k"] = 0. if e.kick or s.drop else t["k"] + dt
    t["clap"] = 0. if e.snap else t["clap"] + dt
    t["pulse"] = 1. if b.note else t["pulse"] * np.exp(-dt * 3)
    t["bass"] += (max(e.rumble, b.level) - t["bass"]) * (1 - np.exp(-dt * 8))
    squeeze = min(1., .65 * t["bass"] + .5 * t["pulse"]) * go
    if h.note:
        t["n"] += 1
        t["side"] = bool((t["n"] + flip) % 2)
        t["floor"] = (round(5 * h.pitch) - 2.5) * .255
    t["note"] = 1. if h.note or h.on else t["note"] * np.exp(-dt * 2.8)
    alive = min(1., 4 * f.energy)
    kick = np.exp(-3.8 * t["k"])
    clap = np.exp(-3.3 * t["clap"])

    # Six floors. The upper and lower windows telescope towards the occupied one.
    p, y, right, front = t["blocks"]
    bearing = (right == bool(flip)) if answer else 1.
    centre = .22 * np.sin(t["phase"] * .44) * (1 - go) + (.21 * (right * 2 - 1) if act == 1 else 0.)
    stride = .332 - .108 * squeeze * (.55 + .45 * bearing)
    u = (y - centre) / stride + 3
    window = np.abs(u - np.floor(u) - .5)
    lit = (window < .157 + .079 * go) & (u >= 0) & (u < 6)
    on = (.35 + .35 * go + .22 * open_up) * np.where(front, 1., .03 + .29 * go)
    ink(rgb, p, c["glass"], lit * on * (front | (right == bool(flip))))
    # The kick drives a red foundation through the blue windows, leaving a dark gap.
    v = y if late else -y
    sill = v - (.92 - .36 * squeeze - .91 * kick * (.6 + .4 * bearing))
    ram = go * (front | (open_up > .5)) * (1. if not quiet else .18 + .82 * kick)
    ink(rgb, p, c["cab"], (sill > 0) * (sill < .43) * ram * (.45 + .48 * kick))
    ink(rgb, p, c["rent"], (np.abs(sill) < .07) * ram)

    # Lamp pairs meet in the street. The clap pushes the opposite pair out from centre.
    r, x, top, near = t["roads"]
    sky = top != late
    d = np.abs(x)
    off = abs(f.audio.beat - .5)
    hat = max(0., 1 - 5 * off) * min(1., e.air * 2.5)
    taxi = d if flip else 1 - d
    axle = .12 + .8 * min(1., t["k"] * 1.55)
    rush = (taxi < axle) & (taxi > axle - .37)
    glow = np.where(near, 1., .07 + .45 * open_up) * go * (1. if not quiet else .12 + .88 * max(kick, clap))
    ink(rgb, r, c["cab"], ~sky * rush * glow * (.6 + .4 * kick))
    ink(rgb, r, c["room"], ~sky * (np.abs(taxi - axle) < .075) * glow)
    split = np.abs(d - min(.94, .09 + 1.8 * t["clap"]))
    ink(rgb, r, c["sign"], sky * (split < .11 + .26 * clap) * glow * (.16 + .86 * clap))
    # A run of roof signs. In the break the lettering leans with the voice.
    track = x + .15 * np.sin(t["phase"] * .65) + .14 * h.level
    letters = (np.abs((track * (3 if answer else 2)) % 1 - .5) < .177)
    ink(rgb, r, c["rent"], letters * near * sky * (kind != "down") * (.42 + .42 * h.level + .21 * hat))
    ink(rgb, r, c["glass"], ~sky * near * (np.abs(x - .64 * np.sin(t["phase"] * .47)) < .35) * (1 - go) * .62)

    # At rush hour, staggered rows of bus windows spill around the corners.
    l, z, top, right = t["lanes"]
    lane = z * (1 - 2 * (right ^ bool(answer))) if act != 2 else np.abs(z)
    pane = ((lane * (2 if act != 1 else 3) + t["phase"] * (.5 + .25 * go) + .5 * top) % 1)
    ink(rgb, l, c["rent"], (pane < .33 + .13 * open_up) * (.04 + .55 * go + .23 * open_up) * ((top != late) | (open_up > .3)) * (right == bool(flip) if quiet else 1.))
    ink(rgb, l, c["room"], (pane < .14) * hat * go)
    j, top, front, right, cross = t["joints"]
    active = (front & ((right == bool(flip)) | (go > .6))) | ((right == bool(flip)) & (open_up > .5))
    ink(rgb, j, c["sign"], (top != late) * active * (cross == bool(answer or quiet)) * (.32 + .65 * clap + .22 * open_up))
    ink(rgb, j, c["cab"], (top == late) * active * (cross | (kick > .48)) * (not quiet or kick > .35) * (.25 + .54 * kick + .18 * go))
    ink(rgb, j, c["room"], (top != late) * cross * front * hat)
    hold = .42 + .58 * min(1., max(0., s.togo / 8))
    rgb *= alive * s.light * hold * (1 - .2 * h.level) * (.91 + .26 * open_up)

    # An entire apartment, including a hot sill and lintel, follows each syllable.
    p, y, right, front = t["blocks"]
    main = right == t["side"]
    level = np.where(main | (act == 2), t["floor"], -t["floor"])
    dist = np.abs(y - level)
    extent = .16 + .13 * h.level + .07 * open_up
    bright = (.24 + .78 * t["note"] + .26 * h.level) * np.where(main, 1., .36 + .4 * go)
    bright *= front * alive * s.hero_light * (.52 + .48 * hold)
    rgb[p[main & front & (dist < extent)]] *= .16
    ink(rgb, p, c["rent"], (dist < extent) * bright)
    ink(rgb, p, c["room"], (np.abs(dist - extent) < .06) * bright)
