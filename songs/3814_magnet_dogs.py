"""Two magnetic toys on a silver tabletop. A white terrier advances in little skips,
a cut-out black one backs away, and the voice tugs their pink collars. The kick
stamps two paws, the bass bends their legs, claps throw the tails apart.
When white walks away black snaps to it. They tumble nose to nose round the
front and on the second drop their reflection tries to pull them apart again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "You Gonna Want Me (I Know)", "artist": "Tiga, MEDUZA", "bpm": 128.0, "seconds": 192}
SWATCHES = {"fur": "#fffaf8", "silver": "#a2a9ba", "collar": "#ff0061", "tag": "#ff93bd"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T / 2.6
    # Signed arclength from the middle of the table. Keep the entire joint
    # together as the nose goes round a bend.
    path = np.where(abs(y) > abs(x), np.where(y < 0, x, 2-x),
                    np.sign(x)*(1+y))
    path[g.corner] = (np.sign(x)*np.where(y > 0, 1.5, .5))[g.corner]
    rim = np.flatnonzero((abs(z) > .39) | g.corner)
    legs = np.flatnonzero(g.post)
    ends = np.flatnonzero(cube.rails & (abs(z) < .39) & (abs(x) > .39))
    roof = np.flatnonzero(cube.rails & (y > 0) & (abs(z) > .39))
    paws = np.flatnonzero(g.corner & (y < 0) & (z > 0))
    return dict(paws=(paws, x[paws]>0, cube.diagonals[paws]), score=Score(), hero=Hero("voice", 305, 730),
                rim=(rim, path[rim], z[rim] > 0),
                legs=(legs, y[legs], x[legs] > 0, z[legs] > 0),
                ends=(ends, .5-z[ends], y[ends] > 0, x[ends] > 0),
                roof=(roof, abs(x[roof]), z[roof] > 0),
                clock=0., snap=8., kick=8., syllable=0, tug=0., outset=0)


def band(d, w):
    return np.clip(1 + (w - abs(d))*95, 0, 1)


def ink(rgb, i, colour, gain):
    for k in range(3):
        rgb[i,k] += colour[k]*gain


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        v.update(clock=0., kick=8., snap=8., syllable=0, tug=0., outset=0)
    if s.drop:
        v.update(clock=0., outset=e.beats, syllable=0)
    v["clock"] += dt
    n = e.beats - v["outset"]
    p = f.audio.beat
    block = n//8
    reverse = (block//2 + s.drops) % 2
    side = (n%2 == 0) ^ bool(reverse)
    rush = max(0., min(1., (12-s.since)/4))
    go = max(s.drive, rush)
    live = min(1., 3.5*f.energy)
    v["kick"] = 0. if e.kick else v["kick"]+dt
    if e.snap and (p < .36 or p > .88 or go < .4):
        v["snap"] = 0.
    else:
        v["snap"] += dt
    if h.note:
        v["syllable"] += 1
        v["tug"] = 1.
    v["tug"] *= np.exp(-dt/.36)
    tug = v["tug"]
    # Two prints, heel then toe, skipping sideways on successive kicks.
    i, u, high, right = v["ends"]
    k = v["kick"]
    stride = .24 + .37*min(1., k*1.65)
    if block%2:
        stride = 1-stride
    foot = u - np.where(right == side, stride, 1-stride)
    pads = band(foot, .103) + band(foot-.17, .036)
    ink(rgb, i, c["silver"], (~high)*pads*go*(.35+.65*np.exp(-k*2.6)))
    # Keep the footfall visible above the table, even from dead centre.
    i, right, cross = v["paws"]
    hit = np.exp(-k*4.3)*go
    ink(rgb,i,c["tag"],hit*np.where((right == side) ^ cross, 1., .23))
    i, u, high, right = v["ends"]
    hat = max(0., 1-abs(p-.56)*5)*min(1., e.air*2.8)
    ink(rgb, i, c["tag"], high*band(u-.27-.43*p, .125)*hat)
    # The backbeat forks at the top seam.
    i, u, front = v["roof"]
    clap = v["snap"]
    ink(rgb, i, c["fur"], band(u-.04-.91*clap,.125)*(.36+.52*front)*go)
    # A low-mid answer on the 'and', doubled on the last sixteenth of a bar.
    i, y, right, front = v["legs"]
    answer = max(0., 1-abs(p-.57)*5, (1-abs(p-.84)*7) if n%4==3 else 0.)
    bass = min(1., e.rumble*1.3)
    bend = (.17+.11*bass)*np.where(right == side, 1., -1.)
    if s.scene%2:
        bend *= np.where(front, -1., 1.)
    gap = y - bend*(1-1.55*answer)
    leg = band(gap,.09+.075*bass+.035*rush)
    ink(rgb,i,c["collar"],leg*go*(.44+.46*bass)*(.65+.35*front))
    ink(rgb,i,c["silver"],band(gap+.225,.049)*go*(.24+.37*e.thump))

    # The two silhouettes share one centre of attraction. In the quiet
    # passage the nearest approach keeps failing by the width of a collar.
    i, u, front = v["rim"]
    t = v["clock"]
    stuck = s.drops and s.storm > .58 and s.since < 96
    if stuck:
        t = max(0., s.since-.62)
        spin = (.48*t + .083*np.sin(np.pi*t*2)) if not s.scene%2 else 1.18*np.sin(np.pi*t/4)
        pivot = (-1 if reverse else 1)*spin
        space = .275 + .7*max(0., 1-s.since/.62)**2 + .045*e.thump
        if s.drops > 1:
            pivot = np.where(front, pivot, 2-pivot)
            space += .37*answer*(block%2)
    else:
        try_again = (.5+.5*np.cos(np.pi*t/(2 if go>.5 else 4)))
        space = .31 + (.19+.28*go)*try_again + .14*tug
        pivot = (.34+.52*(block%2))*np.sin(np.pi*t/8) * (1 if reverse else -1)
        if s.togo < 4:
            pivot *= s.togo/4
            space = .30+.55*(1-s.togo/4)**2
    copy = np.where(front, 1., (.54+.21*rush)*go)
    rgb *= s.light
    d0 = u-pivot
    arc = d0-4*np.rint(d0*.25)
    white = np.zeros_like(u)
    pink = np.zeros_like(u)
    for dog in (-1,1):
        d = dog*arc-space
        # White has a solid coat, black has just its muzzle and outlines.
        collar = -.103-.048*tug
        body = band(d,.24) * (1-band(d-collar,.066))
        if dog == 1:
            body *= 1-band(d-.044,.113)
        nose = band(d+.255,.025)
        tail = band(d-.329-.06*np.sin(6.28*t),.04)
        power = (.73 if dog == -1 else .91)*(.76+.24*go)
        light = (body*power + nose + tail*.65)*copy*s.light
        if dog < 0:
            white += light
        else:
            ink(rgb,i,c["silver"],light)
        sing = v["syllable"]%2 == (dog==1)
        pink += band(d-collar,.06+.068*tug*sing)
        if sing:
            white += band(d-collar+.012,.014+.024*h.level)*copy*(tug+h.level)*s.hero_light
    ink(rgb,i,c["fur"],white)
    ink(rgb,i,c["collar"],pink*copy*s.hero_light)
    rgb *= live*(.32+.68*min(1.,max(0.,s.togo/9)))*(1+.22*rush)
