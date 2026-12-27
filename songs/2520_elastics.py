"""Playground elastics. Violet trainers with cream toe caps jump in, out,
side, side, ON at each vocal cut. The tangerine loop climbs from ankles
to neck, plucked into opposing V's by the break. A short run-up, the big
jump, and all four knots tighten into X's. Next time it's double
Dutch, one band going up while the other is coming down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Girls", "artist":"The Prodigy", "bpm":124.7, "seconds":248}
SWATCHES = {"gum":"#ff5800","latex":"#ff9c12","bruise":"#4a03c9","shoe":"#a036ff","toe":"#fff3cf"}
KNOBS = {"stretch":Knob(1,.3,1.5),"bounce":Knob(1,.2,1.6)}
PADS = {"leap":Pad("fire","toe"),"double":Pad("toggle","shoe")}
# Offset of the pair, then half the distance between the shoes
FEET = ((0.,.16),(0.,.62),(-.39,.23),(.39,.23),(0.,.43))


def setup(cube):
    g = Place(cube)
    depth = np.abs(g.z)<np.abs(g.x)
    return dict(g=g, score=Score(), hero=Hero("voice",298,1040),
                ends=np.flatnonzero(g.corner), posts=np.flatnonzero(g.post),
                rope=np.flatnonzero(cube.rails & depth),
                shoe=np.flatnonzero(cube.rails & ~depth & (g.z>0)),
                spare=np.flatnonzero(cube.rails & ~depth & (g.z<0)),
                outer=(np.abs(g.x)+np.abs(g.z)>1.79), t=0., n=0, call=0, note=8.,
                kick=9., snap=9., side=1, low=0., center=0., width=.21,
                leap=90., round=0, tier=-.64, last=None, wait=0., pitch=.4)


def paint(rgb,i,tone,v):
    j = np.flatnonzero(v>.01)
    rgb[i[j]] += v[j,None]*tone


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",298,1040),t=0.,n=0,call=0,note=8.,kick=9.,snap=9.,
                 side=1,low=0.,center=0.,width=.21,leap=90.,round=0,tier=-.64,last=None,wait=0.,pitch=.4)
    g,h = a["g"],a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    a["t"] += dt
    a["leap"] += dt
    a["note"] += dt
    a["wait"] = max(0.,a["wait"]-dt)
    if e.beat:
        a["n"] += 1
    # The deck calls the heavy entries Verse 3 and Verse 4. Repeated
    # Verse 3 markers are new rounds, even with no intervening break.
    track = f.track if f.track and f.track.phrase else None
    run = 1.
    if track:
        entry = track.phrase
        big = ("Verse 3","Verse 4","Bridge")
        if track.next_phrase and track.next_phrase.name in big and track.next_phrase_in is not None:
            run = min(1.,max(0.,track.next_phrase_in/s.span/7))
        if entry.time!=a["last"]:
            a["last"] = entry.time
            if entry.name in big:
                a["wait"] = 1.4
    mark = (a["wait"]>0 and (e.beat or e.kick or h.note)) if track else e.drop
    if s.drop or f.pad["leap"].pressed or (mark and a["leap"]>12):
        a.update(leap=0., n=0, round=a["round"]+1, wait=0., call=4)
    t,n,b = a["t"],a["n"],a["leap"]
    slam = max(0.,min(1.,(12-b)/3))
    go = max(s.drive,slam)
    mirror = 1-2*(n//8%2)
    twist = (n//16+a["round"])%2
    double = f.pad["double"].active or (a["round"]>0 and twist==0 and go>.4)
    tier = (-.63,-.24,.15,.54)[(n//32+a["round"])%4]
    if track and track.phrase.kind in ("intro","outro"):
        tier = -.63
    if run<1:
        tier = .61
    a["tier"] += (tier-a["tier"])*(1-np.exp(-dt/1.5))
    a["kick"] = 0. if e.kick else a["kick"]+dt
    a["snap"] = 0. if e.snap else a["snap"]+dt
    if e.snap:
        a["side"] *= -1
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-dt/.15))
    low = a["low"]
    if h.note or (h.on and a["note"]>.32 and abs(h.pitch-a["pitch"])>.21):
        a.update(note=0., call=(a["call"]+1)%5, pitch=h.pitch)
    pos,width = FEET[a["call"]]
    a["center"] += (pos*mirror-a["center"])*(1-np.exp(-dt/.06))
    a["width"] += (width-a["width"])*(1-np.exp(-dt/.06))
    # The kick plants the heel, the snare lets go. Damped vibration
    # crosses the two strands at different heights on either front post.
    k,r = a["kick"],a["snap"]
    heel = np.cos(k*7.3)*np.exp(-k/.48)
    snap = np.sin(r*8.4+.45)*np.exp(-r/.54)
    spring = f.knob["bounce"]
    plunge = np.exp(-b/2.1)*np.cos(4.9*b)
    i = a["posts"]
    side = np.sign(g.x[i])*mirror
    face = g.z[i]>0
    half = np.where(a["outer"][i],1.,-1.)
    spread = (.14+.31*low+.17*e.crack)*f.knob["stretch"]
    pull = side*(.21*snap*a["side"]+.14*a["center"])*spring
    base = a["tier"]*(1-slam)+.18*np.sin(.8*t)*slam
    mid = base+pull-(.27*heel+.61*plunge)*spring
    offset = np.where(twist,side,1.)*half
    target = .73*np.sin((mid+spread*offset)*1.53)
    d = np.abs(g.y[i]-target)
    power = np.where(face,1.,.54*go)
    thick = .106+.059*go+.06*low
    paint(rgb,i,c["gum"],(d<thick)*power*(.68+.25*go))
    paint(rgb,i,c["latex"],(d<.038)*power*(.43+.51*e.thump))
    echo = np.abs(g.y[i]+target)
    paint(rgb,i,c["bruise"],(echo<thick)*(d>thick)*face*power*(.39+.38*go+.23*double))
    if double:
        paint(rgb,i,c["shoe"], (echo<.073)*(d>thick)*power*.95)
    # Each knot actually uses the crossed lacing in the truss. The second
    # pair catches when the first lets go.
    i = a["ends"]
    select = ((g.x[i]*g.y[i])>0)==(a["side"]>0)
    caught = f.cube.diagonals[i] & (select | (slam>.1))
    weight = np.where(g.z[i]>0,1.,.6*slam)
    paint(rgb,i,c["latex"],caught*weight*(.45+.49*go))
    paint(rgb,i,c["shoe"],(~f.cube.diagonals[i])*(~select)*(slam<.5)*weight*(.24+.58*e.crack+.16*slam))
    # Waves go out from the shoes along the sides. A loud bass note pulls
    # a second bight back. Hats light only the narrow edge of the fold.
    i = a["rope"]
    length = (1-g.z[i])/2
    high = g.y[i]>0
    pluck = np.abs(length-.15-.65*(1-np.exp(-k*2.3)))
    back = np.abs(length-.77+.53*low+.12*np.sign(g.x[i])*snap)
    # The far end only answers on the return stroke.
    heavy = np.where(high, .68*e.crack,.36+.51*go)
    heavy *= ((g.x[i]*mirror>0) | (slam>.1) | (g.z[i]>.14))
    paint(rgb,i,c["gum"],(pluck<.083+.043*go)*heavy)
    paint(rgb,i,c["bruise"],(back<.069+.032*low)*(.74*go)*(g.x[i]*mirror<0))
    paint(rgb,i,c["toe"],(back<.025)*min(.66,e.air*1.5))
    i = a["spare"]
    diamond = np.abs(np.abs(g.x[i])-.22-.51*e.crack)
    paint(rgb,i,c["shoe"],(diamond<.08+.06*low)*(.57*go)*(g.y[i]*mirror>0))
    rgb *= (.58+.21*go+.21*slam)*(.16+.84*run)*s.light
    # Trainers take the high rail in flight. Their ghost stays below.
    i = a["shoe"]
    top = g.y[i]>0
    flight = (b<1.1 or (h.on and a["pitch"]>.53) or (twist and a["call"]==4))
    live = top==flight
    toe = np.abs(g.x[i]-a["center"])-a["width"]
    toe = np.where(live,toe,np.abs(g.x[i]+a["center"])-.83+a["width"])
    attack = np.exp(-a["note"]/.39)
    foot = (toe>-.145-.055*attack)&(toe<.126)
    band = np.abs(toe+.034)
    ink = np.where(live,1.,.52*go)
    paint(rgb,i,c["shoe"],foot*ink*(.72+.4*attack))
    paint(rgb,i,c["toe"],(toe>.052)*foot*ink*live*(.59+.5*attack))
    paint(rgb,i,c["toe"],(band<.024)*live*(.33+.65*h.level))
    # A taut crossbar between the two feet, severed when they step out.
    paint(rgb,i,c["gum"],(toe<-.19)*(.38+.48*low)*((~live)|(slam>.1))*(go>.3))
    rgb *= s.hero_light*(.53+.47*run)*(.16+.84*min(1.,3*f.energy))
