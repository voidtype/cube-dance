"""Two green braces type themselves down the screen. The growl carves out a smaller
pair inside the first, each new syllable moving the cursor one stack level deeper.
The kick pushes the arguments in from below, the snare deletes a line overhead.
At run time the brackets crash into the void and come back white. Later calls
alternate axes, fork into the depth of the frame and finally run backwards."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Void Main Void", "artist": "Emperor, Mefjus", "bpm": 172.0, "seconds": 417}
SWATCHES = {"prompt": "#57ff11", "type": "#00e55c", "stack": "#00837b",
            "error": "#ff2461", "return": "#ecfff3"}


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    # Fold each of the 12 beams about its missing centre. Keep the corner
    # lacing separate so a return can turn the bend without filling the joint.
    axis = np.abs(cube.xyz).argmin(1)
    depth = axis == 2
    face = ~depth & (z > 0)

    u = np.minimum(np.minimum(abs(x), abs(y)), abs(z)) * 1.30
    vert = axis == 1
    # Offset the waist of each curly brace onto the outer chord.
    outer = abs(x) > .88
    pen = np.where(vert, outer == ((abs(y) < .15) | (abs(y) > .63)), abs(y) > .88)
    pen &= face & ~p.corner
    brace = pen & (vert | (abs(x) > .43))
    hook = p.corner & (z > 0) & ~cube.diagonals & (z > .92)
    post = p.post & (z > 0)
    # Reserve the audience-facing chords for the text. Only the return
    # can address the back square, and then just its outside rails.
    display = np.where(depth, abs(x) > .94, z > .95)
    echo = (z < -.95) & ~depth
    return dict(hero=Hero("bass", 56, 270), score=Score(), t=0., level=0, tap=9.,
                k=9., sn=9., sub=0., count=0, offset=0, u=u, vert=vert, depth=depth, display=display, echo=echo,
                front=face, beam=~p.corner, post=post, brace=brace, hook=hook,
                y=y, x=x, lower=(y < 0), diag=cube.diagonals & (z > .99),
                half=(x*y > 0))


def paint(rgb, colour, mask, gain):
    if gain > .008:
        rgb[mask] += colour * gain


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["hero"]
    s = d["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        d.update(t=0., level=0, tap=9., k=9., sn=9., sub=0., count=0, offset=0)
    d["t"] += db
    if s.drop:
        d.update(offset=e.beats, count=0, level=0)
    d["k"] = 0. if e.kick or s.drop else d["k"] + db
    d["sn"] = 0. if e.snap else d["sn"] + db
    d["tap"] += db
    if h.note:
        d["count"] += 1
        d["level"] = (0, 1, 2, 3, 2, 1)[d["count"] % 6]
        d["tap"] = 0.
    d["sub"] += (e.rumble - d["sub"]) * (1 - np.exp(-db * 9))
    bass = min(1., d["sub"])
    n = e.beats - d["offset"]
    flip, split = n//8 % 2, n//16 % 2
    mode = (s.scene + max(0, s.drops-1)) % 4
    slam = min(1., max(0., (10-s.since)/2))
    entry = 1. if s.drops else np.clip((d["t"]-9)/16, 0, 1)
    drive = max(s.drive*entry, slam)
    run = max(s.storm*entry, .66 * drive, slam)
    t = d["t"]
    u, vert, beam = d["u"], d["vert"], d["beam"]
    y, x = d["y"], d["x"]
    front, low = d["front"], d["lower"]
    alive = .24 + .76 * min(1., 3*f.energy)
    # Print one complete brace, then the other. During a pause only the
    # prompt and the last level on the stack remain.
    typed = np.clip((t if not s.drops else 16) / 5 - (x > 0), 0, 1)
    cursor = 1.1 - 2.2 * typed
    shown = (y > cursor) & (d["brace"] | d["hook"])
    if drive > .5 and not slam:
        shown &= (vert | d["hook"]) & ((d["half"] == flip) | (bass > .72))
    paint(rgb, c["type"], shown, (.53 - .23*drive) * alive)
    if t < 10 and not s.drops:
        paint(rgb, c["prompt"], d["post"] & (abs(y-cursor) < .12), 1.)
    # Inner stack frames close over the void, one indent for each bass attack.
    reach = .89 - .15*d["level"] + .07*np.sin(t*.8)
    shoulder = np.abs(u-reach)
    frame = shoulder < .055 + .084*bass
    paint(rgb, c["stack"], frame & beam & ~front & d["display"] & (d["half"] == flip), (.4 + .66*bass)*drive)
    paint(rgb, c["prompt"], frame & beam & front & d["display"], (.44 + .39*h.level)*entry)
    if run > .13:
        # Stack overflow. On the second execution, the vertical pair runs
        # half a cycle late. The third divides each branch into two children.
        period = (2., 1., 2., 1.)[mode] if not split else (1., 2., 1., 2.)[mode]
        clock = (s.since if s.drops else t) / period
        phase = clock + (vert if mode == 1 else d["half"] if mode == 3 else d["depth"]) * (.5 if mode else .18)
        phase = phase - np.floor(phase)
        if mode == 3:
            phase = 1 - phase
        pos = abs(phase*2 - 1)
        gap = np.abs(u-pos)
        width = .051 + .043*drive + .058*slam
        if mode == 2 or split:
            gap = np.minimum(gap, np.abs(u-pos*.46)*1.7)
        active = beam & (d["display"] | (d["echo"] & (slam > 0)))
        back = (phase >= .5) != (mode == 3)
        stroke = (gap < width) & active & (u > .045)
        paint(rgb, c["type"], stroke & ~back, run*.93)
        paint(rgb, c["return"], stroke & back & (gap < width*.69), run*.84)
        paint(rgb, c["stack"], stroke & back & (gap >= width*.69), run)
        paint(rgb, c["prompt"], d["diag"] & (d["half"] == flip), min(1., 2.2*e.air)*drive)
    # Hammer the lower brackets, then strike through the high line in red.
    k, sn = d["k"], d["sn"]
    if k < .9:
        hammer = low & (np.abs(u-(1.17-1.58*k)) < .25)
        paint(rgb, c["prompt"], hammer & ((beam & d["display"]) | d["hook"]), (1-k)*(.26+.93*drive)*entry)
    if sn < .88:
        delete = (~low & ~vert) | (vert & (y > .42))
        erase = (abs(x - (1.32-3.25*sn)*(1-2*flip)) < .64) | (d["depth"] & (u < .45))
        paint(rgb, c["error"], delete & erase & ((beam & d["display"]) | d["hook"]), (1-sn)*(.41+.71*drive)*entry)
    if slam:
        paint(rgb, c["return"], d["diag"], slam*(.47+.51*e.thump))
    hold = .38 + .62 * np.clip(s.togo/8, 0, 1)
    rgb *= s.light * hold * alive * (1.-.23*h.level)
    # Solid caret at the active call, a smaller mirror for its return address.
    mark = .79 - .195*d["level"] - .09*h.pitch
    left = (x < 0) != bool((d["count"] + flip) % 2)
    key = d["post"] & d["display"] & (abs(u-mark) < .075+.106*h.level) & (y > cursor)
    bright = max(h.level, np.exp(-d["tap"]*3))
    paint(rgb, c["return"], key & left, (1.3*bright+.16)*s.hero_light*alive)
    paint(rgb, c["prompt"], key & ~left, (.38+.66*bright)*s.hero_light*alive)
