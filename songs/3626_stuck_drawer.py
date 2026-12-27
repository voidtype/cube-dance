"""Work the jammed bottom drawer. The brass pulls take turns on the wobble,
the kick braces a foot against the plinth and the clap knocks a gap in the lid.
One pull comes loose in the build. The drawer shoots out along its runners,
flinging striped socks up the posts and over the clothesline. Next time they
tumble back down in pairs, then the whole chest turns into a spin dryer."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Work It", "artist": "Jack Beats", "bpm": 125.0, "seconds": 313}
SWATCHES = {"wood": "#00968e", "brass": "#ffad24", "shine": "#fff3a2",
            "toe": "#ff5704", "heel": "#ff076a", "cuff": "#baff16"}
KNOBS = {"tug": Knob(1., .3, 1.55), "tumble": Knob(1., .35, 2.)}
PADS = {"yank": Pad("fire", "shine"), "laundry": Pad("toggle", "heel")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # One piece of cloth runs up a post then bends over the top to the next.
    post = np.flatnonzero(cube.posts)
    top = np.flatnonzero(cube.rails & (y>0))
    base = np.flatnonzero(cube.rails & (y<0))
    corner = np.flatnonzero(cube.corners)
    across = np.abs(x)<np.abs(z)
    u = np.where(across,x,z)
    hem = np.where(across, x*np.sign(z), -z*np.sign(x))
    return dict(hero=Hero("bass",65,245), score=Score(), a=a, post=post, top=top,
                base=base, corner=corner, along=u, across=across, hem=hem,
                front=np.where(z>.7,1.,0.).astype(np.float32),
                t=0., count=0, pull=0., hand=1, kick=9., slap=9., roll=0.,
                teeth=0., bang=99., low=0., snap=1, start=0)


def paint(rgb,i,colour,value):
    idx = np.flatnonzero(value>.008)
    rgb[i[idx]] += value[idx,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,245), t=0., pull=0., kick=9., slap=9., roll=0.,
                 bang=99., start=0, low=0., count=0)
    h,a = v["hero"],v["a"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,roll=0.,count=0)
    v["t"] += b
    v["bang"] = 0. if s.drop or f.pad["yank"].pressed else v["bang"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["snap"] *= -1
    if h.note or f.pad["yank"].pressed or s.drop:
        v["count"] += 1
        v["hand"] *= -1
        v["pull"] = 1.
    else:
        v["pull"] *= np.exp(-b/.46)
    v["low"] += (h.level-v["low"])*(1-np.exp(-b/.09))
    n = e.beats-v["start"]
    act,flip = (n//32+s.drops)%3,n//8%2
    bang,low = v["bang"], v["low"]
    open_ = max(0.,min(1.,10-bang))
    go = max(s.drive,open_)
    laundry = max(open_,float(f.pad["laundry"].active),
                  min(1.,s.storm*1.3) if s.drops and s.calm<5 else 0.)
    v["roll"] += b*f.knob["tumble"]*(.25+.32*low+.14*go)
    v["teeth"] += b*(1+3*low)
    k,sl = v["kick"],v["slap"]
    tug = f.knob["tug"]*v["pull"]
    brace = 1-min(1., max(0.,s.togo/12))
    punch = max(0.,1-k*1.6)
    air = min(1.,4*e.air)*max(0.,1-4*abs(f.audio.beat-.52))
    moving = .34+.56*go+.1*low
    # Painted drawer fronts with a deliberate black reveal above each.
    i = v["post"]
    y = a.y[i]
    side = np.sign(a.x[i])
    skew = side*v["hand"]
    lift = (.09+.17*tug)*skew*(1+.48*brace)
    wob = .07*low*np.sin(6*v["teeth"]+side)
    u = (y+.89-lift*(y<-.27)-wob+.06*punch)*1.73
    panel = np.abs(u-np.rint(u)-.12)
    weight = v["front"][i]*(max(0.,1-1.55*laundry))
    drawer = (panel<.22)*(u>-.20)*(u<2.47)
    paint(rgb,i,c["wood"],drawer*weight*(.35+.48*low+.32*punch))
    paint(rgb,i,c["brass"],(panel<.063)*(u>.5)*(u<2.4)*weight*moving)
    # A loose knob rattles up a side and falls back before the release.
    aim = -.58+lift+.37*low+wob+.73*brace**2*(side>0)
    if (act==2 or n//16%2) and go>.5:
        aim += .62*(skew>0)
    gap = np.abs(y-aim)
    shine = (.36+.64*(skew>0))*(.54+.6*tug+.36*h.level)
    paint(rgb,i,c["brass"],(gap<.17+.075*tug)*shine*v["front"][i])
    paint(rgb,i,c["shine"],(gap<.082)*shine*(a.z[i]>0))
    # Both runners are visible in perspective. Pull one, lose a little on the other.
    i = v["base"]
    u = v["along"][i]
    edge = v["across"][i]
    x = a.x[i]
    hand = np.sign(x)*v["hand"]
    reach = -.47+.54*low+.36*hand*tug
    if bang<1.4:
        reach = min(.86,-.91+2.9*bang)
    elif laundry>.5:
        reach = .59*np.sin(3.14*v["roll"]+hand)
    track = np.abs(u-reach)
    foot = np.abs(np.abs(u)-(.15+.52*punch+.12*flip))
    paint(rgb,i,c["wood"],(~edge)*(track<.31)*moving)
    paint(rgb,i,c["brass"],(~edge)*(track<.16+.08*low)*(.55+.46*tug+.25*open_))
    paint(rgb,i,c["wood"],edge*(foot<.23+.08*brace)*v["front"][i]*(.48+.55*go))
    paint(rgb,i,c["shine"],edge*(foot<.17)*punch*v["front"][i])
    # Lid boards scissor on the clap. Hats chatter in the gaps.
    i = v["top"]
    u = v["hem"][i]
    d = np.abs(u-v["snap"]*(1.54*min(sl,.9)-.65))
    lid = (a.z[i]>.72) | ((~v["across"][i]) & (a.x[i]*v["snap"]>0))
    if n//16%2:
        d = np.abs(np.abs(u)-.76*min(1.,sl*2))
    paint(rgb,i,c["wood"],lid*(d<.30)*(.38+.62*go)*(max(0.,1-1.6*laundry)))
    paint(rgb,i,c["brass"],lid*(d<.22)*max(0.,1-sl)*(.5+.5*go))
    paint(rgb,i,c["shine"],(np.cos(u*27+flip*3)>.55)*air*lid*.72)
    i = v["corner"]
    near = (a.x[i]*v["hand"]>0) ^ (a.y[i]>0)
    paint(rgb,i,c["wood"],near*((a.y[i]<0) | (n//16%2==1))*(.30+.61*go)*v["front"][i]*(max(0.,1-1.6*laundry)))
    paint(rgb,i,c["brass"],(~near)*(a.y[i]>0)*f.cube.diagonals[i]*(.16+.7*e.crack)*v["front"][i])
    # The socks have a solid toe, a heel patch, and two lime stripes.
    if laundry>.02:
        for i,roof in ((v["post"],False),(v["top"],True)):
            pos = v["hem"][i] if roof else a.y[i]
            q = a.quarter[i]
            pair = (q+flip)%2
            if bang<2 and not roof:
                centre = -1.+1.18*bang-.28*pair
                if s.drops==2:
                    centre *= -1
            else:
                rate = (1.55,2.15,3.1)[act]
                phase = rate*v["roll"]+q*1.57*(1+flip)
                centre = .55*np.sin(phase)+.16*e.crack
                if not roof and s.drops==1:
                    centre = .45+.27*np.sin(phase)
            t = (pos-centre)*np.where(pair,1.,-1.)
            shade = ((a.z[i]>.68) | ((~v["across"][i]) & roof) | ((a.x[i]*v["hand"]>0) & (bang<3)))*laundry
            paint(rgb,i,c["toe"],(t>-.45)*(t<-.17)*shade)
            paint(rgb,i,c["heel"],(t>=-.17)*(t<.26)*shade)
            paint(rgb,i,c["cuff"],((np.abs(t-.32)<.059)|(np.abs(t-.49)<.05))*shade)
        i = v["corner"]
        paint(rgb,i,c["heel"],(a.y[i]>0)*(a.z[i]>0)*laundry*(.52+.45*low))
    rgb *= s.light*(1-.78*brace**2)*min(1.,.16+3*f.energy)
