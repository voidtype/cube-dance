"""Orphan. A cuckoo in a basket of blue eggs. Every phrase the pink hatchling
grows, tipping an egg over the lip. A little biscuit-coloured parent dives
down to its two orange bills at each call. Then the chick is suddenly huge.
The gape splits the roof and the wings unfold down both front posts. Next
time it dives head first, then banks and scissors its wings in opposite time."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Orphan", "artist": "Savant", "bpm": 128.01, "seconds": 329}
SWATCHES = {"reed":"#66b925", "shell":"#15bfff", "down":"#ff196c",
            "bill":"#ff6400", "crumb":"#ffe4a0", "quill":"#b40848"}
KNOBS = {"gape":Knob(1., .45, 1.7), "wingspan":Knob(1., .55, 1.4)}
PADS = {"feed":Pad("fire", "crumb"), "dive":Pad("toggle", "down")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Lay a continuous measuring tape up each side of the nest.
    front = (z>.78)
    upright = (np.abs(y)<np.abs(x)) & front
    rim = np.where(upright, 2+y, np.where(y<0, abs(x), 4-abs(x)))
    # The wing has a leading edge on the post and primaries on the side rails.
    side = (np.abs(z)<np.abs(x)) & cube.rails
    wing = np.flatnonzero(cube.posts | cube.corners | side)
    foot = np.flatnonzero((cube.rails | cube.corners) & (y<0))
    return dict(score=Score(), hero=Hero("lead",410,1140), x=x,y=y,z=z,
                wing=wing, side=side[wing], diag=cube.diagonals[wing],
                floor=foot, straw=np.where(side,z,x)[foot],
                face=np.flatnonzero(front), rim=rim[front], time=0., origin=0,
                peck=8., pitch=.5, call=9., beat=9., clap=9., turn=1, hatch=0.)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(peck=8., call=9., beat=9., clap=9., hatch=0., time=0., origin=0,
                 hero=Hero("lead",410,1140))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats, hatch=5.)
    v["time"] += b
    t = v["time"]
    n = e.beats-v["origin"]
    verse,flight = int(t/32),s.drops
    if f.track and f.track.phrase:
        heard = [p.kind for p in f.track.phrases if p.time <= (f.track.elapsed or 0)]
        verse = max(0,len(heard)-1)
        flight = max(flight,sum(k=="chorus" and (not j or heard[j-1]!="chorus")
                                for j,k in enumerate(heard)))
    act = (s.scene+flight)%4
    v["hatch"] = max(v["hatch"],min(5.,max(verse,t/32)))
    v["peck"] += b
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["call"]>.29):
        v.update(call=0.,pitch=h.pitch)
        if v["peck"]>1.6:
            v["peck"]=0.
            v["parent"]=v["turn"]
    if f.pad["feed"].pressed:
        v["peck"]=0.
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    k,cl = v["beat"],v["clap"]
    cry = max(h.level*.68, np.exp(-v["call"]/.31))
    launch = max(0.,min(1.,(10-s.since)/2))
    drive = max(s.drive,launch)
    fly = bool(s.drops and (s.storm>.56 or launch))
    young = 1. if fly or flight else min(1.,.23+.16*v["hatch"])
    inverted = f.pad["dive"].active ^ (fly and ((flight==2) ^ (act==3 and n%16>=8)))
    sign = -1 if inverted else 1
    power = .35+.65*min(1.,3.5*f.energy)
    build = min(1.,max(.18,s.togo/8))
    x,y,z = v["x"],v["y"],v["z"]

    # Bent reeds plaited in two directions. A kick throws the rim apart.
    i,u = v["floor"],v["straw"]
    root = .21*np.sin(t*.42)
    weave = np.sin(16*u+np.sign(i%2-.5)*.35+2.8*e.rumble+root*4)
    nest = (weave>-.22)*(z[i]>.48 if not fly else z[i]<.74)
    paint(rgb,i,c["reed"],nest*(.33+.37*e.rumble)*(1-.68*fly))
    if k<1.1:
        shell = abs(abs(u-root)-(.11+1.22*k))
        paint(rgb,i,c["shell"],(shell<.18)*(.28+.72*drive)*min(1.,(1.1-k)*3))
    # Wing stroke. Bass sweeps the joints through an arc, snare flicks
    # the detached tips back. On the last flight the wings beat in canon.
    i = v["wing"]
    a = np.sign(x[i])
    y1 = y[i]*sign
    delay = (.54*(a>0) if act==2 else .22*a) if flight<3 else .56*a
    stroke = np.sin((t*(.5 if n//16%2 else 1)+delay)*np.pi)
    lift = .29*stroke*drive+.38*(e.rumble-.45)
    if fly and s.since<2:
        lift = .8-1.2*min(1.,s.since)
    bank = a*(.29*np.sin(t*.8) if act==0 or flight>=3 else 0.)
    reach = (.19+.19*drive+.10*e.rumble+.23*launch)*young*f.knob["wingspan"]
    d = y1-lift-bank
    ribs = (np.cos((d+.12*e.thump)*13) > -.41) | (abs(d)<.19)
    cover = (abs(d)<reach)*ribs*~v["side"]
    weight = np.where(z[i]>.65,1.,.38 if fly else .03)
    paint(rgb,i,c["down"],cover*weight*(.23+.64*drive+.28*launch))
    # Shoulder tufts and three flights on the upper and lower spars.
    distal = (1-z[i])*.5
    vane = (np.cos(19*distal-2.4*lift-2.6*e.rumble) > -.19)
    long = (.12+.38*drive+.21*launch)*young
    upper = (y1>0) if n//8%2==0 else (y1<0)
    sel = upper | (a==v["turn"]) | (launch>.1)
    paint(rgb,i,c["quill"] if not fly else c["down"],
          vane*sel*(distal<long)*v["side"]*(.23+.62*drive))
    crest = (y1>.76) & v["diag"] & (z[i]>0)
    paint(rgb,i,c["down"],(young>.55)*crest*(.24+.6*drive+.35*launch))
    if cl<.9:
        tip = np.where(v["side"],distal, .49-.45*y1)
        flick = abs(tip-1.18*cl)<.19
        paint(rgb,i,c["crumb"],young*flick*(.22+.68*drive)*weight*(1-cl)*sel)
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,3*e.air)
    paint(rgb,i,c["shell"],v["diag"]*hat*(y1<0)*(.25+.64*drive))
    rgb *= s.light*build*(1-.22*cry)

    i = v["face"]
    a = np.sign(x[i])
    r = v["rim"] if sign>0 else 4-v["rim"]
    hatch = v["hatch"]
    throat = 4-r if fly else r
    if not fly:
        # Outermost first. Each egg climbs the post, falls back and cracks.
        for j in range(4):
            age = np.clip((hatch-1-j)*8,0,1)
            if age>=1:
                continue
            pos = (1.28-.44*(j//2)) + 1.21*4*age*(1-age)
            egg = abs(r-pos)<.135
            paint(rgb,i,c["shell"],egg*(a==(1 if j%2 else -1))*(1-age)*s.light)
        bulk = .18+.26*hatch+.16*e.rumble
        fluff = (r<bulk)*(np.cos(12*r+.5*t)>-.52)
        paint(rgb,i,c["down"],fluff*min(1.,hatch)*s.light*build*.85)
    # Two halves of the orange bill open around a genuinely black mouth.
    gap = (.05+.45*cry**1.6+.12*v["pitch"])*f.knob["gape"]
    jaw = throat-gap
    size = .19+.12*cry+.12*launch
    rgb[i[throat<gap+size]] = 0
    glow = s.hero_light*(.45+.55*build)
    paint(rgb,i,c["bill"],((jaw>=0)&(jaw<size))*glow*(.74+.55*cry))
    paint(rgb,i,c["crumb"],(abs(jaw-.04)<.052)*cry*glow)
    if fly:
        eye = abs(jaw-size-.14)<.061
        paint(rgb,i,c["shell"],eye*glow)
    if v["peck"]<1.55:
        away = abs(v["peck"]-.78)/.78
        parent = abs(throat-(gap+size+.11+away*2.82))
        paint(rgb,i,c["crumb"],(parent<.155)*(a==v.get("parent",1))*glow*1.25)
    rgb *= power
