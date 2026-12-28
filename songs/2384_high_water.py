"""Reality at high water. White barnacles crowd the foot of the frame.
A singing wave breaks over them one by one. A kick parts their beaks, the
bass fans out their bronze feet and the backbeat makes them snatch at the foam.
At high tide they all open and sweep up the posts in unison. They close on
the ebb, leaving a single drifting pearl. Next tide the roof feeds too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Reality", "artist": "Lost Frequencies, Janieck Devy", "bpm": 122.0, "seconds": 159}
SWATCHES = {"pool": "#006f62", "tide": "#06e6ae", "chalk": "#fff6db",
            "bronze": "#d8671c", "sun": "#ffc46b", "foam": "#adffef"}
KNOBS = {"depth": Knob(0., -.35, .35), "fronds": Knob(1., .45, 1.45)}
PADS = {"flood": Pad("fire", "tide"), "feed": Pad("hold", "sun")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    a = np.flatnonzero(cube.corners)
    # Each tuft grows along four rods. Its outer hairs trail the middle pair.
    lane = np.sign(x[i])*(np.where(abs(x[i])>.9,.52,-.52)+np.where(abs(z[i])>.9,.32,-.32))
    along = np.where(abs(z[j])>.76,x[j],z[j])
    shell = np.round(along*3)
    # A continuous horseshoe for foam, from top left round the base to top right.
    shore = np.flatnonzero((z>.76) & (cube.posts | cube.bottom))
    xx, yy = x[shore],y[shore]
    path = np.where(yy < -abs(xx), xx, np.sign(xx)*(2+yy))
    return dict(score=Score(), hero=Hero("voice",260,930),
                post=i, y=y[i], x=x[i], front=z[i]>0, hair=lane.astype(np.float32),
                rail=j, along=along, high=y[j]>0, main=z[j]>.76, rear=z[j]<-.76,
                layer=abs(y[j])>.9, ridge=shell, lip=abs(along-shell/3),
                corner=a, top=y[a]>0, near=z[a]>0, side=x[a]>0, lace=cube.diagonals[a],
                shore=shore, path=path, seed=cube.rng.random(len(shore)).astype(np.float32),
                t=0., age=50., kick=9., clap=9., note=9., pitch=.5, call=0, wind=0.,
                drop=0, start=0, pool=0., pearl=0., wake=[])


def dye(rgb, i, amount, colour):
    j = np.flatnonzero(amount>.011)
    rgb[i[j]] += amount[j,None]*colour


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",260,930), t=0., age=50., kick=9., clap=9.,
                 note=9., call=0, wind=0., drop=0, start=0, pool=0., pearl=0., wake=[])
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["flood"].pressed:
        v.update(age=0., start=e.beats, drop=v["drop"]+1)
        if s.drop and f.track and f.track.phrase:
            v["drop"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    else:
        v["age"] += dt
    v["t"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.32):
        v.update(note=0., pitch=h.pitch, call=v["call"]+1)
        v["wake"] = v["wake"][-2:]+[[v["pearl"],0.]]
    t,age,k,clap = v["t"],v["age"],v["kick"],v["clap"]
    n = e.beats-v["start"]
    flood = np.clip((10-age)/2,0.,1.)
    second = v["drop"]>=2
    go = max(s.drive,.51*e.drive,flood)
    feed = max(float(f.pad["feed"].held),flood,go*s.storm)
    v["pool"] += (.10+.36*go+.29*feed-v["pool"])*(1-np.exp(-dt/1.5))
    v["wind"] += dt*(.31+.65*e.rumble+.84*go)
    # The tide runs up one side while it ebbs on the other. The first
    # two beats after the flood level all four crests.
    i,y,x = v["post"],v["y"],v["x"]
    hair,front = v["hair"],v["front"]
    lean = np.sin(t*.51)*x
    if n//8%2:
        lean = np.cos(.77*t+v["hair"]*.47)
    wave = .24*lean+.09*np.sin(3*hair+t*.84)
    sea = -.84+1.35*v["pool"]+wave+.18*e.rumble+f.knob["depth"]
    sea = sea*(1-flood)+flood*(.55+.14*lean)
    deep = sea-y
    light = np.where(front,1.,.36*(hair>0))
    # A green underside, with a moving gap between it and the breaking lip.
    dye(rgb,i,(deep>.14)*(deep<.35+.14*e.rumble)*light*.76,c["pool"])
    dye(rgb,i,(abs(deep)<.088+.038*e.thump)*light*(.52+.34*go),c["tide"])
    # A hinged rake. The tips spread on the bass and curl hard back
    # on a snare. The outer rods describe a shorter arc than the middle.
    recoil = np.sin(min(1.,clap*1.8)*np.pi)
    unfurl = .5+.5*np.sin(v["wind"]+.74*x+hair*.5)
    reach = .18+.34*go+(.24+.53*go)*unfurl+.36*e.thump-.38*recoil
    if s.scene%2:
        reach += .22*np.sin(2.6*t+3*x)
    reach = reach*(1-feed)+feed*(1.43+.45*unfurl-.55*recoil)
    if age<1.2:
        reach = 1.97-.48*age
    reach = np.maximum(.14,reach*f.knob["fronds"]-.32*abs(hair)*(.4+e.rumble))
    upward = y+.80
    split = second and feed>.45
    if split:
        upward = np.where((x>0)==bool(n//8%2),.8-y,upward)
    ratio = upward/reach
    fan = (ratio>=0)&(ratio<1.)
    stem = (hair>.6) & (ratio<.51)
    barb = np.sin(19*ratio+1.15*hair+1.54*e.rumble)>.32
    feeding = front | ((abs(hair)<.4) & (flood>.4))
    power = light*feeding*(.32+.48*go+.18*feed)
    dye(rgb,i,fan*(stem | barb)*power,c["bronze"])
    dye(rgb,i,fan*(ratio>.89)*power,c["sun"])
    if clap<.7:
        dye(rgb,i,(abs(ratio-1+1.42*clap)<.135)*power,c["chalk"])

    # Chalk cones in two layers. The distance between both halves is
    # a delayed kick, so the lids open from the middle out to the sides.
    j = v["rail"]
    lid = v["lip"]
    lag = k-.087*abs(v["ridge"])-.13*(~v["main"])
    lift = np.clip(1-abs(lag-.19)*2.25,0,1)
    gape = np.maximum(feed*.73,lift*go)
    above = v["high"]
    colony = (~above) | (above & split & (v["layer"] | v["main"]))
    lip = abs(lid-.022-.084*gape)
    width = np.where(v["layer"],.034,.026)
    density = np.where(v["main"],1.,np.where(v["rear"],0.,.41*(v["ridge"]>=0)))
    awake = .64+.36*np.sin(t*.44+v["ridge"]*1.62)
    dye(rgb,j,colony*(lip<width)*density*(.21+.28*awake+.18*gape),c["chalk"])
    dye(rgb,j,colony*(lid<.043)*density*gape,c["tide"])
    if feed>.36 and not split:
        comb = abs(lid-.16+.09*recoil)<.043
        dye(rgb,j,comb*above*density*feed*v["layer"],c["bronze"])
    # Seawater through the lacing and a shell opening at each corner.
    a = v["corner"]
    living = ~v["top"] | (v["top"] & (feed>.55))
    near = v["near"]
    rake = v["side"]==bool(n%2)
    dye(rgb,a,living*v["lace"]*near*(.35+.44*e.thump),c["tide"])
    dye(rgb,a,living*(~v["lace"])*rake*near*(.25+.44*go)*np.where(near,1.,.41),c["pool"])
    if flood:
        dye(rgb,a,living*(~v["lace"])*near*flood*.66,c["sun"])
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.17*h.shine)

    # Each syllable releases a pearl. Two broken foam rings run away
    # from the old position while the new note climbs to its own height.
    target = (1 if v["call"]%2 else -1)*(.48+2.02*v["pitch"])
    if v["note"]>2:
        target = 1.77*np.sin(.38*t)
    v["pearl"] += (target-v["pearl"])*(1-np.exp(-dt/.18))
    m,p = v["shore"],v["path"]
    for ripple in v["wake"]:
        ripple[1] += dt
        r = ripple[1]
        cloud = abs(abs(p-ripple[0])-1.42*r)<.13
        dye(rgb,m,cloud*(v["seed"]>.32)*np.exp(-r/.9)*s.hero_light,c["tide"])
    v["wake"] = [a for a in v["wake"] if a[1]<2.1]
    rgb[m] *= np.clip((abs(p-v["pearl"])-.26)*6,0,1)[:,None]
    voice = max(h.level,np.exp(-v["note"]/.43))
    d = abs(p-v["pearl"])
    dye(rgb,m,(d<.27+.16*voice)*(.44+.62*voice)*s.hero_light,c["tide"])
    dye(rgb,m,(d<.14+.07*voice)*(.8+.62*voice)*s.hero_light,c["foam"])
    rgb *= min(1.,.22+3*f.energy)
