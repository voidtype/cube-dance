"""Paperchase. A green banknote turns edge-on and tumbles just out of
reach of white fingers. The tune flips it, the kick feeds the counting
machine, the snare snaps the fingers. At the drop they catch it and tear
it in two. First from the lintel, then the till, finally both at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Paperchase (feat Danny Byrd)", "artist": "Brookes Brothers", "bpm": 174.0, "seconds": 352}
SWATCHES = {"bill": "#43ff36", "ink": "#009646", "money": "#87ff4c", "glove": "#fffaff"}
KNOBS = {"flutter": Knob(1., .4, 2.), "bundle": Knob(1., .55, 1.45)}
PADS = {"tear": Pad("fire","glove"), "counterfeit": Pad("toggle","bill")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # A folded strip of paper can be followed around the front four
    # rails. The two top returns lead away from the audience.
    front = np.flatnonzero(z>.79)
    u = np.where(abs(y)>abs(x),np.where(y>0,x,4-x),
                 np.where(x>0,2-y,6+y))
    return dict(hero=Hero("lead",305,1290), score=Score(), front=front,
                u=u[front], x=x, y=y, z=z, lace=cube.diagonals,
                top=np.flatnonzero(cube.rails & (y>0) & (abs(x)>abs(z))),
                posts=np.flatnonzero(cube.posts), till=np.flatnonzero(cube.rails & (y<0) & (z>-.28)),
                corner=np.flatnonzero(cube.corners & (z>0)),
                flat=np.where(abs(x)<abs(z),x,z), count=0, low=0., age=4., pitch=.5,
                push=0., slide=0., turn=0., kick=4., snap=4., grab=1, start=0, tear=50., origin=0., trip=0)


def pay(rgb,i,tone,value):
    j = np.flatnonzero(value>.006)
    w = value[j].astype(np.float32)
    p = i[j]
    for k in range(3):
        rgb[p,k] += w*tone[k]


def paper(v,rgb,c,at,way,width,light,turn,ripped):
    # An engraved band, black watermark and pale serial at the leading
    # edge. The torn end has a ragged profile across parallel strips.
    i,u = v["front"],v["u"]
    d = ((u-at+4)%8-4)*way
    face = np.cos(turn)
    half = width*(.48+.52*abs(face) if ripped else .33+.67*abs(face))
    if ripped:
        d = d+.06*np.sin(v["z"][i]*68)*(d<0)
    paper = abs(d)<half
    shade = abs(d)<half+(.18 if ripped else .12)
    rgb[i[shade]] *= .075
    tone = c["bill"] if face>=0 else c["money"]
    pay(rgb,i,tone,paper*light)
    line = (abs(d-.37*half)<.075*half)|(abs(d+.55*half)<.12*half)
    rgb[i[paper & line]] *= .08
    pay(rgb,i,c["glove"], (paper & (d>.77*half))*light*.83)
    if ripped:
        pay(rgb,i,c["glove"], (paper & (d<-.76*half))*light*.74)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,1290), kick=4., snap=4., tear=50., start=0,
                 push=0., slide=0., turn=0., age=4., count=0, low=0., trip=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for name in ("age","kick","snap","tear"):
        v[name] += dt
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v.update(snap=0.,grab=-v["grab"])
    if h.note or (h.on and v["age"]>.23 and abs(h.pitch-v["pitch"])>.17):
        v.update(age=0., pitch=h.pitch, count=v["count"]+1)
        v["push"] += np.pi*(.82+.36*h.pitch)
    if s.drop:
        # Count chorus entries on the deck so cueing straight to a later
        # tear still selects the right pair of rails.
        v["trip"] = s.drops
        if f.track and f.track.phrase and f.track.phrases:
            v["trip"] = max(s.drops, sum(
                p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases)
                if p.time <= (f.track.elapsed or 0.)+.25*s.span))
    if s.drop or f.pad["tear"].pressed:
        v.update(tear=0.,start=e.beats,origin=4. if v["trip"]==2 else 0.,
                 turn=0., push=0., slide=0.)
    n = e.beats-v["start"]
    mirror = n//8%2
    act = (s.scene+s.drops)%4
    t = v["tear"]
    slam = min(1., max(0., (10-t)/2))
    go = max(s.drive, slam)
    k,snap = v["kick"],v["snap"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.095))
    low = v["low"]
    flip = v["push"]*(1-np.exp(-dt/.18))
    v["push"] -= flip
    v["turn"] += flip+dt*(.30+.88*go)*f.knob["flutter"]
    v["slide"] += dt*(.31+.58*go+.39*low)+.16*flip
    # Numbered stacks of notes bulge up from the till with the bass.
    # On alternate phrases bundles come out through the roof instead.
    i = v["posts"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    high = y if not mirror else y*np.sign(x)
    if act==3:
        high = -high
    hgt = .27+.31*go+.76*low+.24*slam
    coin = (high+1)*(3.5+1.5*(n//16%2))
    bars = (coin%1<.48+.15*low)&(high+1<hgt)
    weight = np.where(z>0,1.,.36*slam)*(.25+.75*go)
    pay(rgb,i,c["ink"],bars*weight)
    pay(rgb,i,c["money"], (abs(high+1-hgt)<.066)*weight)
    # The feed roller throws a banded bundle down the frame on each kick.
    if k<1.13:
        d = high-.75+1.65*min(1.,k*1.19)
        feed = (abs(d)<.27)&(abs(d+.09)>.036)
        force = np.where(z>0,1.,.48)*(.23+.77*go)*min(1.,(1.13-k)*3.4)
        pay(rgb,i,c["bill"], feed*force)
        pay(rgb,i,c["glove"], (abs(d-.12)<.04)*force)
    # The till slams shut from both ends. The bass pulls the drawer
    # back open, leaving a black slot with two green lips.
    i = v["till"]
    u = v["flat"][i]
    gap = abs(u)-.48*low
    face = np.where(v["z"][i]>.72,1.,.55)
    pay(rgb,i,c["ink"], ((gap>0)&(gap<.32))*face*(.32+.65*go))
    lip = abs(abs(u)-.78*max(0.,1-2.1*snap))
    pay(rgb,i,c["money"], (lip<.18)*face*max(0.,1-snap)*go)
    # Fanned bundles on the top returns turn edge-on to the hats.
    i = v["top"]
    fanned = v["z"][i]*(2+mirror) + .32*np.sin(v["turn"])
    slits = abs(fanned-np.rint(fanned))<.09+.12*e.air
    pay(rgb,i,c["bill"],slits*(.18+.67*go)*(.51+.49*e.air))
    if slam:
        # A strip of loose change flies back down both return rails.
        strip = abs(v["z"][i]-.76*np.cos(2.3*t))
        pay(rgb,i,c["ink"], (strip<.36)*slam)
        pay(rgb,i,c["money"], (strip<.085)*slam*.8)
    # A snare catches one corner between finger and thumb. At the tear
    # all four catch the cash, then open in diagonal pairs.
    i = v["corner"]
    pair = v["x"][i]*v["y"][i]*v["grab"]>0
    thumb = v["lace"][i] if not mirror else ~v["lace"][i]
    pay(rgb,i,c["glove"], (pair & thumb)*max(0.,1-snap)*(.28+.48*go))
    pay(rgb,i,c["bill"], (~thumb)*slam*(.54+.23*low))
    build = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.22*h.shine)*(1-.10*slam)
    # The white bracket reaches for a note that keeps slipping through.
    i,u = v["front"],v["u"]
    flick = max(h.level, np.exp(-v["age"]/.37))
    shine = s.hero_light*(.68+.39*flick)*(.44+.56*build)
    torn = t<10 or (s.drops and s.storm>.6 and n//8%2==1)
    if torn:
        # Split from rest, accelerate away and meet on the far edge.
        fly = t if t<10 else (t%8)
        opening = .38+1.08*fly+.22*np.sin(3*fly)
        origin = v["origin"] if t<10 else (2. if act%2 else 0.)
        for way in (-1,1):
            at = origin+way*opening
            paper(v,rgb,c,at,way,.54*f.knob["bundle"],shine,
                  v["turn"]*.65*way,True)
            if (v["trip"]>=3 and slam) or f.pad["counterfeit"].active:
                paper(v,rgb,c,at+4,way,.34,shine*.92,v["turn"]*.53,True)
        fingers = abs((u-origin+4)%8-4)
        pinch = .10+.36*min(1.,fly*1.6)
        pay(rgb,i,c["glove"], (abs(fingers-pinch)<.082)*shine*max(0.,1-fly*.55))
    else:
        pos = 1.32*np.sin(v["slide"])
        way = 1 if np.cos(v["slide"])>=0 else -1
        if act==2:
            pos *= 1.35
        width = (.57+.19*flick)*f.knob["bundle"]
        paper(v,rgb,c,pos,way,width,shine,v["turn"],False)
        hand = pos-way*(width+.37-.30*e.crack)
        d = ((u-hand+4)%8-4)*way
        shape = (abs(d)<.095)|((d<-.17)&(d>-.34))
        pay(rgb,i,c["glove"], shape*shine*(.64+.36*e.crack))
        if f.pad["counterfeit"].active or (go>.6 and n//16%2):
            paper(v,rgb,c,4-pos,-way,.49,.79*shine,-v["turn"],False)
    rgb *= min(1.,.14+3.4*f.energy)
