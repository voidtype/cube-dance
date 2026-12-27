"""Warrior. A striped boxer crab sidesteps along the sill, bracing its feet
on kicks and jabbing a frilly anemone at every call. A slate jaw follows
overhead. The first haymaker balloons round the front from one fist, then
the sting knocks the jaw backwards. Next round both fists close like tongs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Warrior Ft. Mad Hed City", "artist": "BARELY ALIVE/Mad Hed City", "bpm": 174.0, "seconds": 184}
SWATCHES = {"shell":"#da073e", "stripe":"#ffb587", "puff":"#eaffd9",
            "venom":"#8cff00", "jaw":"#42679b", "reef":"#073e54"}
KNOBS = {"reach":Knob(1.,.4,1.45), "frill":Knob(1.,.6,1.6)}
PADS = {"left jab":Pad("fire","puff"), "right jab":Pad("fire","venom")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero((z>.78) & (cube.posts | cube.corners | (np.abs(x)<np.abs(z))))
    # Distance in edges round either half of the front, starting between the feet.
    X,Y = x[face],y[face]
    r = np.maximum(abs(X),abs(Y))
    u = np.where(abs(X)>abs(Y), 1+.5*Y/r, np.where(Y>0,2-.5*abs(X)/r,.5*abs(X)/r))
    sides = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(score=Score(), voice=Hero("voice",320,980), growl=Hero("bass",75,255),
                face=face, u=u, hand=np.sign(X),
                fists=[(face[m],u[m],(r[m]>.955).astype(np.float32)*2.3)
                       for m in (X<0,X>=0)],
                sides=sides, depth=(1-z[sides])*.5, high=y[sides]>0, sign=np.sign(x[sides]),
                jaw=np.flatnonzero(cube.posts & (z<0)), y=y, x=x,
                age=np.full(2,9.), force=np.zeros(2), swing=0, clock=0., dodge=0., kick=9.,
                side=1, pitch=.4, wait=9., round=0, start=0, bass=0.)


def put(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    leds, amount = i[j], a[j].astype(np.float32)
    for channel in range(3):
        rgb[leds,channel] += tone[channel]*amount


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",320,980), growl=Hero("bass",75,255), age=np.full(2,9.),
                 clock=0., dodge=0., kick=9., wait=9., round=0,start=0,bass=0.)
    h,g = v["voice"],v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, round=s.drops)
        if f.track and f.track.phrase:
            v["round"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["start"]
    double = v["round"]>0 and v["round"]%2==0
    act = (s.scene+int(double))%4
    t = v["clock"] = v["clock"]+b
    launch = min(1.,max(0.,(10-s.since)/2))
    go = max(launch,s.drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["bass"] += (g.level-v["bass"])*(1-np.exp(-b/.16))
    low = v["bass"]
    v["wait"] += b
    v["age"] += b
    if e.kick:
        v["side"] = -v["side"] if n//8%2 else (1 if n%4<2 else -1)
    foot = max(0.,1-v["kick"]/.83)
    target = v["side"]*(.07+.13*low)*go + .11*np.sin(t*.54)*(1-go)
    v["dodge"] += (target-v["dodge"])*(1-np.exp(-b/.23))
    shift = v["dodge"]
    # Jab, cross, double jab. The growling bass takes the mic off the
    # singer in the heavy sections. A snare is always an uppercut.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["wait"]>.33) or (g.note and go>.5) or e.snap:
        v["swing"] += 1
        k = (0,1,0,0,1,0,1,1)[v["swing"]%8] ^ (n//8%2)
        v["age"][k] = 0.
        v["force"][k] = 1. if e.snap else .55+.42*(g.pitch if go>.5 else h.pitch)
        v.update(wait=0., pitch=h.pitch)
    if s.drop:
        v["age"][:] = 0.
        v["force"][:] = 1.
    for j,pad in enumerate(("left jab","right jab")):
        if f.pad[pad].pressed:
            v["age"][j],v["force"][j] = 0.,1.24

    i,u,hand = v["face"],v["u"],v["hand"]
    # Shell and eight bent legs. On each kick both feet spread and the
    # shoulder stripes climb one rung higher up the two front posts.
    off = abs(u*hand-shift)
    shell = off < .18+.1*low
    stripe = np.cos(41*off-1.8*foot)>.21
    legs = (off>.38)&(off<.55+.23*foot)&(np.cos(63*off+5*foot*hand)>.08)
    put(rgb,i,c["shell"],shell*(.58+.53*foot)+legs*(.55+.44*go))
    put(rgb,i,c["stripe"],(shell&stripe)*.74)
    put(rgb,i,c["puff"],(abs(off-.145)<.026)*(.6+.4*h.level))
    # A shadow with teeth sweeps across the ceiling then recoils down
    # the depth rails. Its mouth opens in proportion to the bass.
    evade = min(1., max(0.,(s.since-.64)/1.6))*launch
    nose = (2-u)*hand-.34*np.sin(.62*t+act)*(1-launch)
    bite = (abs(nose)<.185+.21*low+.12*e.lift)&(u>1.41)
    teeth = (np.cos(35*nose)>.25)
    put(rgb,i,c["jaw"],bite*(.54+.28*go)*np.where(teeth,.34,1.)*(1-.9*evade))
    put(rgb,i,c["puff"],bite*teeth*(.17+.37*low)*(1-evade))

    j,d,high = v["sides"],v["depth"],v["high"]
    lunge = .65-.54*low if not launch else .1+.7*evade
    gap = abs(d-lunge-.09*v["sign"]*np.sin(.9*t))
    put(rgb,j,c["jaw"],high*(gap<.115+.055*go)*(.54+.46*go))
    put(rgb,j,c["venom"],high*(gap<.08)*evade)
    reef = (~high)&(d<.26+.17*go)&(np.sin(30*d+3*foot)>-.25)
    put(rgb,j,c["reef"],reef*(.54+.45*low))
    put(rgb,j,c["shell"],(~high)*(abs(d-.68*foot)<.095)*go)
    if go>.3 and (launch or n//8%2):
        j = v["jaw"]
        fin = abs(v["y"][j]-.55*np.sin(.62*t+v["x"][j]*1.2))<.13+.21*low
        put(rgb,j,c["jaw"],fin*go*(.42+.45*low))

    # Each puff travels round the corner into the opponent's space.
    # The little green sting keeps flying while the fist comes home.
    for k,side in enumerate((-1,1)):
        idx,path,lane = v["fists"][k]
        age = v["age"][k]
        punch = min(1.,age*4.7)*max(0.,1-(age-.22)/.69)
        ready = .86+.1*side*np.sin(t*1.6)+.12*foot+.06*(n//16%2)
        reach = min(1.86, ready+punch*v["force"][k]*.78*f.knob["reach"]+shift*side)
        if act==2 and go>.6:
            reach += .13*side*np.sin(3*t)
        if launch:
            reach = reach*(1-launch)+launch*(1.24+.35*np.sin(2.8*s.since+side*(0 if double else 1.3))+.22*punch)
        arm = (path>.52) & (path<reach-.23) & (np.cos(path*34-5*punch)>.18)
        put(rgb,idx,c["shell"],arm*(.55+.45*go))
        delta = abs(path-reach)
        rip = np.cos(48*delta+lane+3*t+side)
        size = (.109+.031*go+.036*h.level+.066*launch)*f.knob["frill"]
        puff = (delta < size*(1+.34*rip))
        rgb[idx[puff]] *= .06
        core = (delta<.45*size) & (punch>.21 or launch>.1)
        put(rgb,idx,c["puff"],(puff & ~core)*(.49+.16*punch+.14*h.level))
        put(rgb,idx,c["venom"],(puff & core)*(.68+.27*punch))
        if age<.93:
            sting = abs(path-ready-.25-age*1.48)<.071+.051*go
            rgb[idx[sting]] *= .22
            put(rgb,idx,c["venom"],sting*min(1.,(1-age)*4))
    # First round, one expanding anemone bites right round the front.
    # On the rematch the two halves squeeze the jaw from opposite sides.
    if s.since<3.2:
        a = s.since
        r = abs(u*hand-1.23)
        r = abs(u-1.18) if double else np.minimum(r,4-r)
        edge = (.04+1.24*min(a,.8)) if double else (.42+1.97*min(a,.8))
        width = max(.08,(.39 if double else .66)-.17*a)
        skin = abs(r-edge+.06*np.sin(u*36+7*a))
        green = skin<width
        rgb[i[green]] *= .12
        put(rgb,i,c["venom"],green*min(1.,3.2-a)*1.2)
        put(rgb,i,c["puff"],(skin<.085)*min(1.,3.2-a)*.55)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*min(1.,.18+3*f.energy)
