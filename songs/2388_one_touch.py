"""J.A.W.S in a tight midfield triangle. Three claret shirts slide round a square pitch.
Each chopped note passes a white ball. The blue marker lunges on the clap at the last
place the ball was. In the break they play short passes, then stretch to the corners.
At the drop a diagonal splits the pitch from one flag to the opposite one, two white
arcs meeting there. Next time the move comes back down both wings in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "J.A.W.S", "artist": "Lxury", "bpm": 124.0, "seconds": 361}
SWATCHES = {"shirt": "#cb0038", "trim": "#ff3058", "blue": "#1744ff",
            "sock": "#429aff", "chalk": "#fffde5"}
KNOBS = {"stride": Knob(1., .5, 1.45), "pass speed": Knob(1., .6, 1.8)}
PADS = {"cross": Pad("fire", "chalk"), "switch wings": Pad("toggle", "blue")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    side = cube.rails & (abs(x) > abs(z))
    front = np.flatnonzero(~side & (z > 0))
    back = np.flatnonzero(~side & (z < 0) & (cube.diagonals | (z < -.966)))
    # Project radially onto a square. Zero is the bottom left flag.
    m = np.maximum(abs(x), abs(y))
    a, b = x / m, y / m
    u = np.where(abs(x) > abs(y), np.where(x > 0, 1.5+.5*b, 3.5-.5*b),
                 np.where(y > 0, 2.5-.5*a, .5+.5*a))
    return dict(hero=Hero("lead", 315, 760), score=Score(), faces=[(i, u[i]) for i in (front, back)],
                wing=np.flatnonzero(side), yard=(1-z[side])*.5, left=x[side]<0, top=y[side]>0,
                play=0., turn=0., clock=0., kick=9., snap=9., cross=99., marker=3.,
                passer=0, ball=0., start=0., flight=9., target=0., first=0, flip=1)


def delta(d):
    return d - 4*np.rint(d*.25)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,760), play=0., turn=0., clock=0., kick=9., snap=9.,
                 cross=99., marker=3., passer=0, ball=0., start=0., flight=9., target=0., first=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["clock"] += dt
    if s.drop or f.pad["cross"].pressed:
        v.update(cross=0., first=e.beats, turn=0., play=0., flip=1 if s.drops%2 else -1)
    else:
        v["cross"] += dt
    n = e.beats-v["first"]
    act = (s.scene+s.drops)%3
    way = (-1 if (n//8 % 2) ^ f.pad["switch wings"].active else 1)*v["flip"]
    big = max(0., min(1., (10-v["cross"])/2))
    run = max(s.drive, big)
    stretch = min(1., .42+.58*run+.58*e.lift)
    k, tackle = v["kick"], v["snap"]
    if e.beat and n%4 == 0:
        v["turn"] += way*(.5 if act == 0 else 1.)*run
    v["play"] += (v["turn"]-v["play"])*(1-np.exp(-dt/.45))
    shift = v["play"] + .18*np.sin(v["clock"]*(.36+.36*run))
    shift += way*(.09+.09*(act==2))*e.thump*run
    # The two wider players exchange sides every four bars.
    pivot = (1 if n//16%2 else -1)
    players = (0., stretch, -stretch)
    if e.snap:
        v["marker"] = v["start"]
    if h.note or s.drop:
        v["passer"] = (v["passer"]+way*pivot)%3
        v.update(start=v["ball"], target=players[v["passer"]], flight=0.)
    else:
        v["flight"] += dt*f.knob["pass speed"]
    distance = delta(v["target"]-v["start"])
    travel = min(1., v["flight"]/(.24+.13*abs(distance)))
    v["ball"] = delta(v["start"]+distance*travel)
    mark = v["marker"] + way*(.42-.65*min(1., tackle*2.6))
    width = (.138+.052*run+.074*e.rumble+.046*big)*f.knob["stride"]
    gain = .52+.25*run+.23*big
    # Kick sends two runs down the touchlines. Bass stretches the trailing stripes.
    i, z = v["wing"], v["yard"]
    flank = v["left"] ^ v["top"] if act != 1 else v["top"]
    z = z if pivot > 0 else 1-z
    trail = min(1.4, k*1.65)-z
    burst = np.clip((.21+.25*e.rumble-trail)*7,0,1)*(trail>-.09)*max(0.,1-k)
    runout = np.abs(z-.46-.24*np.sin(2*v["clock"])) < .04+.11*e.rumble
    a = np.where(flank,1.,.07+big*.56)
    rgb[i] += c["trim"]*(run*a*(burst+.42*runout))[:,None]
    block = abs(z-.92+min(1.,tackle*1.6))<.16
    rgb[i] += c["blue"]*(run*(1.2-a*.7)*block*max(0.,1-tackle))[:,None]
    # Half a pitch behind, a quieter replay appears as the drums open up.
    for rear, (i,u) in enumerate(v["faces"]):
        scale = (.22+.24*s.storm+.16*big)*run if rear else 1.
        if scale < .06:
            continue
        q = (2-u if rear and act==2 else u)-shift-2*rear
        gap = np.minimum.reduce([abs(delta(q-p)) for p in players])
        shirt = np.clip((width-gap)*44,0,1)
        seam = (gap<width*.6) & (gap>width*.45)
        blue = abs(delta(q-mark))
        chaser = np.clip((.13+.085*run+.155*e.crack-blue)*30,0,1)
        body = (1-.88*chaser)*shirt*gain
        col = c["shirt"]*body[:,None]+c["trim"]*(seam*body)[:,None]
        col += c["blue"]*(chaser*(.48+.45*run))[:,None]
        col += c["sock"]*(chaser*e.crack*(blue<.16))[:,None]
        if rear and not big:
            col *= ((gap<.15) | (blue<.16))[:,None]
        if v["cross"] < 8:
            # Cut a diagonal through the corner lacing, then let the chalk
            # line race both ways round the frame. Later drops rebound.
            t = v["cross"]
            origin = 0 if v["flip"]==1 else 1
            r = abs(delta(u-origin))
            sweep = 2*min(1.,t/1.45)
            if s.drops>=2 and t>1.45:
                sweep = 2*abs(1-((t-1.45)%2))
            band = abs(r-sweep)<.23
            flags = ((r<.28)|(r>1.72)) & f.cube.diagonals[i]
            col += c["chalk"]*(flags*.83 + band*(.86 if t<1.45 or s.drops>=2 else .22))[:,None]
        if not rear:
            d = delta(q-v["ball"])
            head = abs(d)<.073+.048*h.level+.03*big
            wake = np.clip(1-abs(d)/.50,0,1)*(d*distance<0)*np.exp(-v["flight"]/.55)
            col *= (abs(d)>.129+.048*h.level+.03*big)[:,None]
            col += c["chalk"]*(head*(.82+.52*h.level)+wake*.32*(abs(d)>.21))[:,None]
        for channel in range(3):
            rgb[i,channel] += col[:,channel]*scale
    rgb *= s.light*(.29+.71*min(1.,max(0.,s.togo/9)))*min(1.,.24+3*f.energy)
