"""Optimum Trajectory. A putting green tipped up towards the crowd. The low growl
warps the contour map and picks a line through the grass, one less guess with
each bass attack. The cream ball pulls uphill at the drop, stalls, then rolls
back across the front into the black cup. It rattles and shoots up the pin.
The return nine has two balls crossing and the flag changes hands on a snare.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Optimum Trajectory", "artist": "Mefjus, Rido", "bpm": 172.0, "seconds": 334}
SWATCHES = {"moss": "#008542", "green": "#54ed08", "chalk": "#fff4bf",
            "flag": "#ff4810", "lime": "#d5ff30"}
KNOBS = {"slope": Knob(1., .4, 1.3), "roll": Knob(1., .65, 1.65)}
PADS = {"putt": Pad("fire", "chalk"), "crosswind": Pad("hold", "flag")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Fold the two banks upright, from the tee round the front to the pin.
    face = np.flatnonzero((z > .76) & (y < .78))
    u = np.where(cube.posts, np.sign(x)*(1+g.up*2), x)
    u = np.where(g.corner, np.sign(x)*(1+g.up*.5), u)
    grass = np.flatnonzero((y < -.79) | cube.posts)
    roof = np.flatnonzero((y > .79) & ~cube.posts)
    return dict(g=g, x=x, y=y, z=z, grass=grass, roof=roof, face=face, u=u[face],
                blade=(g.lane[grass]*12).astype(int), score=Score(), hero=Hero("bass",55,236),
                age=99., kick=99., snap=99., step=0, b=0., time=0., bank=.0,
                hole=1, flag=1, round=0, double=False, start=0, lines=12, stroke=0, hit=0.)


def ink(rgb, i, colour, power):
    j = np.flatnonzero(power > .012)
    if j.size:
        rgb[i[j]] += colour * power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,236), age=99., kick=99., snap=99., lines=12,
                 start=0, hit=0., b=0., time=0., stroke=0, round=0, hole=1, double=False)
    h, g = v["hero"], v["g"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["age"] += dt*f.knob["roll"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flag"] *= -1
    if s.drop:
        v.update(start=e.beats, stroke=0, round=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["round"] = sum(p.kind == "chorus" and (not j or phrases[j-1].kind != "chorus")
                             for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n = e.beats-v["start"]
    act = (s.scene + s.drops) % 4
    play = s.drops and s.drive > .5 and e.beat and n%8 == 0 and v["age"]>5.8
    if s.drop or f.pad["putt"].pressed or play:
        v.update(age=0., hole=1 if (v["stroke"]+v["round"])%2 else -1,
                 double=bool(s.drops and (v["round"]%2 == 0) ^ (n//16%2 == 1)))
        v["stroke"] += 1
    if h.note:
        v["lines"] = max(1,v["lines"]-1) if s.togo<32 else 1+(v["lines"]+8)%12
        v["step"] += 1
    v["hit"] = 1. if h.note else v["hit"]*np.exp(-dt/.46)
    v["b"] += (max(h.level,e.rumble)-v["b"])*(1-np.exp(-dt/.13))
    v["bank"] += ((h.pitch-.42)*1.6-v["bank"])*(1-np.exp(-dt/.23))
    t, a, b, hit = v["time"], v["age"], v["b"], v["hit"]
    lift = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, lift)
    read = min(1., max(0., s.togo/9))
    alive = min(1., .19+3*f.energy)
    # Survey lines bend up and out of the green. Kick gouges a travelling
    # divot, leaving a dark wake and a brilliant leading edge.
    i = v["grass"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    ground = y < -.79
    tilt = (.24*np.sin(.46*t)+.36*v["bank"])*f.knob["slope"]
    if f.pad["crosswind"].held:
        tilt += .42*np.sin(3*t)
    hill = np.where(ground, x + z*(.67+tilt)+.27*x*z, 1.41*y+tilt*x+.52*z)
    bend = hill*(1.33+.34*(act==3))+.42*np.sin(3*hill+.84*t)+.58*b
    if act == 2:
        bend = abs(bend)*1.3
    contour = abs(bend-np.rint(bend))
    depth = np.where(z>.72,1.,.38*(z>-.74)+.24*(z<=-.74)*lift)
    radius = np.hypot(x+.68*v["hole"],z-.95)+.94*(y+1)
    chop = radius - 4.1*v["kick"]
    cut = np.clip(1.25-abs(chop)*3.1,0,1)
    blades = (v["blade"]+v["step"])%12
    paths = (blades < min(4,v["lines"],int(12*read))) & ground & (contour>.28)
    field = (.31+.69*go)*depth*(1-.85*cut)
    ink(rgb,i,c["moss"], (paths | (contour<.19))*field*.88)
    ink(rgb,i,c["green"], (contour<.054+.083*b+.035*lift)*field*(.71+.43*b))
    ink(rgb,i,c["lime"], cut*(.31+.69*go)*depth)
    # The snare snaps the swallowtail out across the header, then folds it.
    i = v["roof"]
    x,z = v["x"][i],v["z"][i]
    d = 1-x*v["flag"] + .94*(1-z)
    reach = .49+.21*np.sin(2*t)+1.64*max(0.,1-v["snap"])+.48*lift
    notch = (g.lane[i]>.52)*.25
    ink(rgb,i,c["flag"], (d<reach-notch)*(.35+.63*go))
    ink(rgb,i,c["chalk"], (abs(d-reach+notch)<.085)*(.2+.8*e.crack))
    # Bass strokes: each growl repositions the comb of possible lines.
    teeth = np.abs(np.sin(d*(5+act)+v["step"]*1.4)) < .32+.24*b
    ink(rgb,i,c["green"], teeth*(z>-.18)*(d>reach+.17)*(.19+.62*hit+.2*lift)*go)
    if lift:
        ink(rgb,i,c["lime"], (abs(d-(a*2.3)%4)<.45)*lift*.85)
    rgb *= s.light*(.16+.84*read)*(1-.24*hit)
    # On an unfolded bank, negative travel is the wrong way. The slope
    # slows the ball to a stop and accelerates it through the bottom bend.
    i = v["face"]
    for hand in ([1,-1] if v["double"] and a<7.8 else [1]):
        u = v["u"]*hand*v["hole"]
        pin = u-1
        tee = -1-.13*hit
        summit = (1.26 if act in (1,3) else .84)*f.knob["slope"]
        if a<1.6:
            pos = -1-summit*(1-(1-a/1.6)**2)
        elif a<4.4:
            pos = -1-summit+(2+summit)*((a-1.6)/2.8)**2
        elif a<5.3:
            pos = 1-.23*abs(np.sin((a-4.4)*11))*(5.3-a)
        else:
            pos = tee
        jet = max(0.,min(1., (a-4.65)*1.7, (7.75-a)*.65))
        live = a<5.3 or a>7.75
        dist = abs(u-pos)
        edge = abs(pin)
        trace = (abs(u)<.85) & (g.lane[i]<.29) & (np.cos(17*u-3*t)>.0)
        ink(rgb,i,c["chalk"],trace*(.48+.34*hit)*s.hero_light)
        rim = (edge<.37)&(edge>.13)
        rgb[i[edge<.13]] *= .03
        ink(rgb,i,c["flag"],rim*(.53+.46*b)*s.hero_light)
        if jet:
            ink(rgb,i,c["lime"],(pin>0)*(pin<jet*1.78)*s.hero_light)
            ink(rgb,i,c["chalk"],(abs(pin-jet*1.68)<.19)*s.hero_light)
        if live:
            trail = (u-pos)*(1 if a<1.6 else -1)
            if a<4.4:
                rgb[i[dist<.38]] *= .09
                ink(rgb,i,c["lime"],np.clip(1-trail/.88,0,1)*(trail>0)*s.hero_light)
            ball = dist<.16+.1*hit+.06*b
            rgb[i[ball]] = c["chalk"]*(.8+.45*hit+.33*lift)*s.hero_light
    rgb *= alive
