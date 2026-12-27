"""Dagen H. Twin headlamps climb the left side of the street and long red
reflections run down the right. Each sung syllable lifts the cloth on one
yellow road sign. Brakes on, the queues stand still, then pass through one
another on the cross streets. At five all four signs rip open and traffic
takes off on the right. Later the flyover carries a second, opposing stream.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Got My Mind Made Up", "artist": "Lenzman", "bpm": 172.0, "seconds": 294}
SWATCHES = {"rain": "#1467ff", "lamp": "#d5f6ff", "stop": "#ff1322",
            "sign": "#ffbd03"}
KNOBS = {"traffic": Knob(1, .45, 1.65), "streak": Knob(1, .45, 1.6)}
PADS = {"change lanes": Pad("fire", "sign"), "brake": Pad("hold", "stop")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Two U-shaped half streets. Each turns twice between the centre
    # of the bottom beam and the centre of the top beam.
    road = cube.posts | cube.corners | (cube.rails & (abs(z) > abs(x)))
    u = np.where(cube.posts, 2+y, np.where(cube.corners, 2+np.sign(y),
                                         np.where(y < 0, abs(x), 4-abs(x))))
    r = np.flatnonzero(road)
    d = np.flatnonzero(~road)
    p = np.flatnonzero(cube.posts)
    cross = np.flatnonzero(road & ~cube.posts)
    return dict(score=Score(), hero=Hero("voice", 305, 840), x=x, y=y, z=z,
                r=r, u=u[r], d=d, cross=cross, p=p, side=np.sign(x),
                rim=abs(x[p])>.90, phase=0., kick=9., snare=9., speed=0.,
                turn=0, manual=99., hit=9., target=-1, height=0., start=0, clock=0.)


def paint(rgb, i, tone, v):
    j = np.flatnonzero(v > .015)
    rgb[i[j]] += tone * v[j,None]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice", 305, 840), kick=9., snare=9., hit=9., turn=0,
                 phase=0., manual=99., start=0, speed=0.)
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    w["clock"] += dt
    w["manual"] += dt
    if f.pad["change lanes"].pressed:
        w["turn"] ^= 1
        w["manual"] = 0.
    if s.drop:
        w["start"] = e.beats
    n = e.beats-w["start"]
    act = (s.scene+s.drops) % 4
    t = min(w["manual"], s.since)
    open_road = np.clip((11-t)/3, 0, 1)
    go = max(s.drive, open_road)
    # After the changeover only the upper deck changes direction again.
    right = (s.drops > 0) ^ bool(w["turn"])
    up = 1 if right else -1
    flyover = s.drops >= 2 and s.storm > .5
    brake = f.pad["brake"].held or s.togo < 8 or (s.calm > 5 and s.opened >= 8)
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["snare"] = 0. if e.snap else w["snare"]+dt
    w["hit"] += dt
    if h.note:
        w.update(target=-w["target"], hit=0., height=1.18*h.pitch-.59)
    pace = 0. if brake else (.15+.38*go+.28*e.thump+.12*s.storm)*f.knob["traffic"]
    w["speed"] += (pace-w["speed"])*(1-np.exp(-dt/(.13 if brake else .32)))
    w["phase"] += w["speed"]*dt
    phase = w["phase"]
    x, y, z = w["x"], w["y"], w["z"]
    i = w["r"]
    front = z[i] > 0
    direction = up*w["side"][i]*np.where(~front & flyover, -1, 1)
    # Cars are long enough for the brake lamps to follow a bend after
    # the headlights have turned it. Bass lengthens the stripe on wet tar.
    gap = 2.32 if act == 0 or go < .3 else (1.91, 1.78, 2.14)[act-1]
    skew = (.43 if n//8%2 else .06)*(direction<0)
    lag = (phase-direction*w["u"]+skew+.61*(~front)) % gap
    light = np.where(front, .95, .14+.15*go)
    width = (.24+.24*e.rumble+.07*go)*f.knob["streak"]
    stream = np.clip(1-lag/(width+.17),0,1)
    ahead = direction > 0
    lamps = (lag < .145) | ((lag > .225) & (lag < .325))
    slow = .65+.14*np.cos(3*w["clock"]) if brake else 1.
    crossing = np.clip((6-s.togo)/5,0,1)
    street = light*slow*(1-crossing)*np.where(front | (w["u"]>1.1) | flyover,1.,0.)
    paint(rgb,i,c["rain"],stream*street*(.48+.33*go)*np.where(ahead,1.,.13))
    paint(rgb,i,c["lamp"],lamps*ahead*street*(.63+.33*e.thump))
    paint(rgb,i,c["stop"],(~ahead | brake)*street*((lag < width)*.65+.36*lamps))
    # A kick drives puddles towards the crowd, a snare snaps the two
    # barriers across the overhead lanes, alternating their hinges.
    i = w["d"]
    floor = y[i]<0
    k, a = w["kick"], w["snare"]
    splash = abs(z[i]+.83-2.36*min(.79,k)) < .34+.18*e.rumble
    paint(rgb,i,c["rain"],floor*splash*go*max(0,1-k*.93))
    hinge = np.sign(x[i]) if n//16%2 else 1.
    gate = abs(z[i]*hinge-.83+2.8*min(.61,a)) < .44
    paint(rgb,i,c["lamp"],~floor*gate*go*.78*max(0,1-a))
    dash = (abs(np.sin(6*z[i]+phase))>.89) & floor
    paint(rgb,i,c["rain"],dash*(.12+.42*go+.22*e.air))
    # A kick skids along the near kerb, a clap opens the overhead barrier.
    i = w["cross"]
    skid = abs(abs(x[i])-.83*min(1,k*2))<.23
    chop = abs(x[i]-(-1)**(n//2)*(.82-2.9*min(.56,a)))<.28
    paint(rgb,i,c["rain"],skid*(y[i]<0)*(z[i]>0)*go*max(0,1-1.6*k))
    paint(rgb,i,c["lamp"],chop*(y[i]>0)*(z[i]>0)*go*max(0,1-1.7*a))
    # Cars cross on opposite halves of the double road. The red queue
    # yields a beat to the white one.
    if s.togo < 7:
        i = w["cross"]
        for sign, tone in ((1,"lamp"),(-1,"stop")):
            q = np.clip((7-s.togo-(sign<0))/4.6,0,1)
            shift = x[i]*up*sign-(2*q*q*(3-2*q)-1)
            paint(rgb,i,c[tone],(abs(shift)<.31)*(.48+.39*(y[i]*sign>0)))
    rgb *= s.light*(.27+.73*min(1,max(0,s.togo/8)))*(1-.22*h.shine)

    # Uncover the arrowhead before the shaft. The outer rods meet a
    # little later than the inner pair, giving a chevron seen obliquely.
    i = w["p"]
    side = w["side"][i]
    face = z[i]>0
    arrow = up*side*np.where(~face & flyover,-1,1)
    pos = arrow*y[i]
    tip = .68-.20*w["rim"]-.23*(1-e.thump)
    shaft = (pos>-.75) & (pos<tip-.22) & ~w["rim"]
    head = abs(pos-tip)<.155
    show = np.where(face,1.,.60)
    if open_road:
        rgb[i] *= (1-.92*open_road)
        head |= (abs(pos-tip+.48)<.125)
    if right or open_road:
        strength = np.maximum(open_road,(.26+.56*go)*(side==(-1)**(n//4))*face)
        paint(rgb,i,c["sign"],show*(head+.81*shaft)*strength*s.light*min(1,s.togo/7))
    # The sample pops out of the black covers, jumping from sign to
    # sign with a higher or lower tip for every new syllable.
    v = max(h.level, np.exp(-w["hit"]/.49))
    mark = y[i]-w["height"]+.19*arrow*w["rim"]
    uncover = face & (side==w["target"]) & (abs(mark)<.14+.22*v)
    paint(rgb,i,c["sign"],uncover*(.41+.75*v)*s.hero_light)
    paint(rgb,i,c["lamp"],uncover*(abs(mark)<.09)*v*s.hero_light)
    rgb *= .24+.76*min(1.,f.energy*3.6)
