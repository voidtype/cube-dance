"""Shredder. A slab of cheddar slides down a box grater on the kick. The growl
bites chunks out of it, opening rows of blue steel mouths. Snare hits fling
curls off the top and they pile up below. In the break only the knife edges
and the last heel are left. At the drop the box flips to the spikes, four
slabs rasp against each other and one finger gets nicked. The second drop
puts the grater on its side, then the last splits the block down the middle."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Pad, Knob

API = 1
SONG = {"title": "Shredder", "artist": "Optiv, BTK", "bpm": 174.0, "seconds": 320}
SWATCHES = {"steel": "#389fc7", "edge": "#bdefff", "cheddar": "#ffb300",
            "curl": "#fff397", "nick": "#ff0011"}
KNOBS = {"stroke": Knob(1, .3, 1.35), "bite": Knob(1, .5, 1.55)}
PADS = {"grate": Pad("fire", "cheddar"), "nick": Pad("fire", "nick")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Four uprights and four crossbars, each with its own row of cutters.
    axes = []
    for along, across in ((y, x), (x, y)):
        i = np.flatnonzero((abs(z) > .76) & (abs(across) > .77))
        axes.append((i, along[i], np.sign(across[i]), z[i] > 0, g.lane[i].astype('f')))
    rails = np.flatnonzero(cube.rails)
    return dict(hero=Hero("bass", 86, 360), score=Score(), axes=axes,
                rail=rails, u=np.where(abs(x)<abs(z), x, z)[rails],
                front=z[rails]>.7, bottom=y[rails]<0, grain=g.grain, near=g.near,
                arm=g.arm, cross=cube.diagonals, cut=9., slap=9., rasp=9.,
                blood=9., hand=7, clock=0., strokes=0, bites=0, turn=0, act=0)


def paint(rgb, idx, colour, light):
    j = np.flatnonzero(light > .01)
    k, amount = idx[j], light[j].astype('f')
    for channel in range(3):
        rgb[k, channel] += amount * colour[channel]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(cut=9., slap=9., rasp=9., blood=9., strokes=0, bites=0,
                 turn=0, act=0, clock=0., hero=Hero("bass", 86, 360))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    v["clock"] += db
    t = v["clock"]
    for key in ("cut", "slap", "rasp", "blood"):
        v[key] += db
    if s.drop:
        v.update(strokes=0, bites=0, turn=e.beats, act=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["act"] = max(s.drops, sum(p.kind == "chorus" and
                (not j or phrases[j-1].kind != "chorus") for j,p in enumerate(phrases)
                if p.time <= (f.track.elapsed or 0)+.25*s.span))
    if e.kick or s.drop or f.pad["grate"].pressed:
        v.update(cut=0., strokes=v["strokes"]+1)
    if e.snap or s.drop:
        v["slap"] = 0.
    if h.note:
        v.update(rasp=0., bites=v["bites"]+1)
    if s.drop or f.pad["nick"].pressed:
        v.update(blood=0., hand=3 if v["hand"]==7 else 7)
    n = e.beats-v["turn"]
    burst = min(1., max(0., (10-s.since)/2))
    power = max(s.drive, burst)
    bass = min(1., .66*e.rumble+.6*h.level)
    bite = np.exp(-v["rasp"]/.36)
    wear = (v["bites"]%16)/16
    thrown = s.drops and s.storm > .52
    across = bool(thrown and (s.scene+v["act"]-1)%3==1)
    split = (v["act"]>=3 and s.scene%2==0) or n//16%2
    step = min(1., v["cut"]/.69)
    distance = (1-(1-step)**2)*max(0., min(1., (1.67-v["cut"])/.88))
    mid = .58 - 1.13*distance*f.knob["stroke"] + .06*np.sin(2*t)
    width = (.21+.18*(1-wear)+.08*burst)*f.knob["bite"]
    # The sharpened lip is on the leading side of each tooth. Bass opens
    # the throat, pitch shifts the row and each attack lifts one whole rank.
    for axis, (i, u, side, front, lane) in enumerate(v["axes"]):
        main = axis == across
        way = np.where(front, 1., -1.).astype('f')
        if split:
            way *= side
        if n//8%2:
            way *= -1
        row = u*way*(3.7 if n//32%2 else 2.75) + .19*lane
        row += (.14+.45*h.pitch)*power + .19*bite + .13*np.sin(t*.7)
        pos = row-np.floor(row)
        mouth = (.115+.14*bass+.04*burst)*f.knob["bite"]
        tooth = (pos<mouth)*(.33+.40*power+.22*bite)
        glint = (pos<.072)*(.26+.39*e.air+.09*burst)
        strength = np.where(front, 1., .04+.23*power).astype('f')
        if not main:
            strength *= .55+.24*power
            strength[~front] *= .25
        gap = u*way - mid
        if not main:
            gap = u*way + mid
            if v["act"]>=3:
                gap = abs(u) - (.48 + .36*distance)
                width *= .52
        solid = (abs(gap)<width) & (front | bool(thrown)) & (main | (burst>.1))
        paint(rgb,i,c["steel"],tooth*strength*~solid)
        paint(rgb,i,c["edge"],glint*strength*~solid)
        # Leave a fresh scalloped edge and two curled splinters in the wake.
        if main or burst:
            force = strength*(1. if main else .88*burst)
            block = solid & ((gap>-.72*width) | (pos>.25+.4*bite))
            paint(rgb,i,c["cheddar"],block*force*(.64+.19*bass))
            paint(rgb,i,c["curl"],(abs(gap+.78*width)<.068)*force*(.4+.27*bite))
            chips = (abs(gap-width-.14-.08*lane)<.048) | (abs(gap-width-.32)<.036)
            paint(rgb,i,c["curl"],chips*front*force*(.30+.38*power))

    # A snare peels two ribbons from the ends, curling inwards on the roof
    # and unrolling along the depth rails. The heap grows until a fresh slab.
    i, u = v["rail"], v["u"]
    q = abs(u) if not n//8%2 else 1-abs(u)
    lag = 1.54*v["slap"]-q
    ribbon = ((lag>-.1)&(lag<.17)) | ((lag>.24)&(lag<.36))
    paint(rgb,i,c["curl"],ribbon*(~v["bottom"] | ~v["front"])*(.16+.32*power)*max(0.,1-v["slap"]*.75))
    heap = np.sin(18*u+2.6*np.sin(6*u+.4*t)+v["grain"][i]*1.9)
    paint(rgb,i,c["cheddar"],v["bottom"]*(heap>.76-.43*wear)*(.2+.33*bass)*(.42+.58*power))
    if burst or thrown:
        # On the spike side even the corner lacing cuts.
        dust = (v["grain"] < .19+.17*e.air) & (v["arm"] < .27+.6*e.crack)
        spikes = v["cross"] & ((v["near"]%2==1) | (burst>.25))
        dust &= (v["near"]%2==1) | (burst>.1)
        rgb[dust] += c["cheddar"]*(.29+.29*burst)
        rgb[spikes] += c["edge"]*(.2+.18*bass)
    rgb *= s.light*(.24+.76*min(1., max(0., s.togo/8)))
    # The red cut spreads along three edges, then bleeds down one post.
    a = v["blood"]
    if a < 6:
        i, y, side, front, _ = v["axes"][0]
        cut = (v["near"]==v["hand"]) & (v["arm"]<.24+.38*min(1.,a*3)-.09*a)
        rgb[cut] = c["nick"]*min(1.,6-a)
        drop = (side==(1 if v["hand"]==7 else -1)) & front & (abs(y-1+.074*a*a)<.14)
        rgb[i[drop]] = c["nick"]
    rgb *= min(1., .19+3*f.energy)
