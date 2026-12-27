"""Stress. A tensile test, two specimens in scarlet jaws. The kick jerks the
grips apart, the bass bites down through the teeth and the high strings cut a
white nick into the metal. In the lull only a thin ligament holds.
At failure the broken ends fly round the corners and hammer back against
their stops. The second test tears the crossbars, the third tears on a bias.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Stress", "artist": "Justice", "bpm": 126.98, "seconds": 298}
SWATCHES = {"steel": "#ce251a", "jaw": "#ff0700", "cut": "#ffdcd2", "hot": "#ff5732"}
KNOBS = {"strain": Knob(1, .4, 1.5), "teeth": Knob(4, 2, 8)}
PADS = {"tear": Pad("fire", "cut"), "sideways": Pad("toggle", "jaw")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Two paths per face. The last half of each arm turns at the stop.
    face = np.flatnonzero(cube.corners | cube.posts | (cube.rails & (abs(z) > .76) & (abs(x) < .77)))
    paths = []
    for a,b in ((y,x),(x,y)):
        u,v = a[face],b[face]
        along = np.where(abs(v) >= .76, u, np.sign(u)*(1.+(.77-abs(v))))
        paths.append((along, np.sign(v), abs(v) > .9))
    rail = np.flatnonzero(cube.rails & (abs(z)<.765))
    return dict(score=Score(), hero=Hero("lead", 780, 1140), paths=paths, face=face,
                front=z[face]>0, outer=abs(z[face])>.9, diag=cube.diagonals[face],
                rail=rail, depth=(1-z[rail])*.5, bank=np.sign(x[rail]*y[rail]),
                clock=0., pull=9., crack=9., tear=99., start=0, note=9., pitch=.5,
                tooth=0, hand=1, load=0., count=0, shiver=0.)


def paint(rgb, ix, tone, a):
    k = np.flatnonzero(a>.01)
    rgb[ix[k]] += a[k,None]*tone


def render(f, rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",780,1140), pull=9., crack=9., tear=99.,
                 start=0, note=9., load=0., count=0, clock=0., shiver=0.)
    h=w["hero"]
    s=w["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    w["clock"]+=b
    w["tear"]+=b
    if s.drop or f.pad["tear"].pressed:
        w.update(tear=0., start=e.beats, count=w["count"]+1)
        if s.drop and f.track and f.track.phrase:
            w["count"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n=e.beats-w["start"]
    age=w["tear"]
    release=min(1.,max(0.,(11-age)/3))
    go=max(s.drive,release)
    side=w["count"]%3==2 if age<16 else (n//32)%3==1
    side ^= f.pad["sideways"].active
    w["pull"]=0. if e.kick or s.drop else w["pull"]+b
    w["crack"]=0. if e.snap else w["crack"]+b
    if e.snap:
        w["hand"]*=-1
    w["note"]+=b
    if h.note or (h.on and abs(w["pitch"]-h.pitch)>.13 and w["note"]>.24):
        w.update(note=0., pitch=h.pitch, tooth=w["tooth"]+1)
    w["load"]+=(min(1.,e.rumble)-w["load"])*(1-np.exp(-b/.13))
    w["shiver"]+=b*(1.8+3*h.pitch)
    load=w["load"]
    k,snap=w["pull"],w["crack"]
    jerk=np.exp(-k*3.6)*np.cos(k*6)
    voice=max(h.level,np.exp(-w["note"]*4))
    i=w["face"]
    u,v,out=w["paths"][int(side)]
    front=w["front"]
    # The two samples slip against one another, then line up in the build.
    slip=(1-e.lift)*(.07+.12*(n//16%2))*np.sin(.76*w["clock"])
    bias=v if n//8%2 else 1
    fault=slip*v + (.37*(w["pitch"]-.5)+.028*np.sin(6.28*w["shiver"])*voice)*bias
    if w["count"]%3==0 and age<10:
        fault=.25*v
    d=abs(u-fault)
    spring=.22*f.knob["strain"]*jerk
    reach=.30+.13*load+.15*e.lift+spring
    # At rupture the cut itself becomes two moving ends. Each heavy blow
    # reopens the break, with a shorter recoil on the far side.
    kickback=max(0.,1-np.exp(-age*3.4)*np.cos(age*3.6))
    gap=release*kickback*(.66+.41*jerk+.18*np.sin(2.7*age+v*(age>3)))
    if age<11:
        reach=reach+gap+.12*release
    q=d-reach
    depth=np.where(front,1.,.39*go*(.5+.5*(n>=16 or w["count"]>0))*(out | w["diag"]))
    jaw=(q>0)&(q<.15+.12*load+.125*release)
    teeth=(q>-.20)&(q<-.032)&(np.cos(q*22*f.knob["teeth"])>.0)
    # In the quiet the centre is down to one chord. Bass adds metal
    # from both ends, leaving a black kerf round the singing scratch.
    web=(d>gap+.14)&(q<-.21)&(out | (q>-.26-.14*load)) & front
    if n//32%3==2:
        web &= (np.sin(u*24+v*w["clock"]*3) > -.24) | w["outer"]
    hard=.45+.45*go+.27*release
    paint(rgb,i,c["steel"],web*(.32+.51*load+.27*release)*depth)
    paint(rgb,i,c["jaw"],(jaw | teeth)*hard*depth)
    paint(rgb,i,c["hot"],(jaw & (q<.055))*depth*(.36+.48*e.thump))
    # The snare propagates a split from one diagonal stop to its partner.
    spread=abs(abs(u)-1.02)
    shear=(abs(spread-snap*1.65)<.21)&(np.sign(u)*v==w["hand"])
    paint(rgb,i,c["hot"],shear*max(0.,1-snap)*go*depth)
    bolts=w["diag"] if n//8%2 else (~w["diag"] & (abs(u)>.77) & (abs(u)<=1))
    paint(rgb,i,c["jaw"],bolts*depth*(.27+.56*load+.26*release)*(front | w["diag"]))
    # Hydraulic lines. Bass engages the racks, hats catch the tops of
    # the teeth and a backbeat travels the other way like a pressure wave.
    j,r=w["rail"],w["depth"]
    bank=w["bank"]==w["hand"]
    rack=(np.cos((r-.09*jerk)*6.28*f.knob["teeth"])> .23) & (r<.28+.56*load)
    paint(rgb,j,c["jaw"],rack*(.34+.49*load)*go)
    paint(rgb,j,c["hot"],(abs(r-1.4*snap)<.16)*bank*go*.85)
    paint(rgb,j,c["cut"],(abs(r-.22)<.055)*min(1.,e.air*2)*go*.68)
    rgb*=s.light*(1-.26*voice)*(1+.12*release)
    # White metal at the fresh edge. It jumps to the other sample on
    # each string attack. A held note keeps sawing at the same spot.
    cut=abs(d-gap)
    live=(v==(-1 if w["tooth"]%2 else 1)) | (release>.2)
    width=.05+.093*voice+.062*release
    paint(rgb,i,c["hot"],(cut<width+.037)*front*(.46+.48*voice+.25*release)*s.hero_light)
    paint(rgb,i,c["cut"],(cut<width)*live*front*(.31+.70*voice+.27*release)*s.hero_light)
    # Keep the heavy corner lacing red as the broken ends pass it.
    # The pale edge stays on one pair of straight chords at a time.
    rgb[:,1] = np.minimum(rgb[:,1], np.where(f.cube.corners,.17,.46))
    rgb[:,2] = np.minimum(rgb[:,2], np.where(f.cube.corners,.12,.41))
    rgb*=min(1.,.18+3*f.energy)*(.22+.78*min(1.,max(0.,s.togo/8)))
