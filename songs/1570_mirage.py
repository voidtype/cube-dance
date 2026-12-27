"""Horizon. A notch in a white line over a copper salt flat, reflected upside down
in impossible blue water. Each clear note pulls the two bright edges of the notch
apart, the lower image shivering behind. At the drop the speck is suddenly as tall
as the crowd face. Its wake races out of the back and the two sides gallop past us.
The next rider splits in two, then the third one rides with the water overhead.
In the long breaks between runs only the thin horizon and its echo survive."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Horizon", "artist":"Skrillex, Noisia, Thys & Sleepnet", "bpm":172.0, "seconds":323}
SWATCHES = {"sun":"#fff3cd", "salt":"#ffa33e", "dust":"#ee490c", "water":"#0082df", "glint":"#89faff"}
KNOBS = {"Heat":Knob(1,.1,2.2), "Stride":Knob(1,.4,1.8)}
PADS = {"Charge":Pad("fire","sun"), "Double":Pad("toggle","glint")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    cross = cube.rails & (abs(z)>abs(x))
    edges = []
    for mask in (cross, cube.posts, cube.rails & ~cross, cube.corners):
        i = np.flatnonzero(mask)
        edges.append((i,x[i],y[i],z[i],g.grain[i]))
    return dict(score=Score(), hero=Hero("lead",365,1110), edges=edges, time=0.,
                beat=0, run=99., hoof=9., whip=9., hoofside=1, note=9., aim=0.,
                pos=0., echo=0., speed=0., stride=0., low=0., passno=0)


def draw(rgb,i,c,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(run=99.,hoof=9.,whip=9.,note=9.,beat=0,passno=0,hero=Hero("lead",365,1110))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    for key in ("run","hoof","whip","note"):
        v[key] += b
    if s.drop:
        v.update(beat=e.beats,passno=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["passno"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    if s.drop or f.pad["Charge"].pressed:
        v.update(run=0.,hoof=0.,whip=0.)
    n = e.beats-v["beat"]
    split = (v["passno"]==2 or f.pad["Double"].active or (s.scene%3==2 and n%32>=16))
    invert = (v["passno"]>=3) ^ (s.scene%3==1 and n%32>=16)
    run = v["run"]
    burst = min(1.,max(0.,(11-run)/3))
    approach = 1. if s.drops else min(1.,.18+s.opened/64)
    go = max(burst,s.drive*approach)
    if e.kick:
        v["hoof"],v["hoofside"] = 0.,-v["hoofside"]
    if e.snap:
        v["whip"] = 0.
    if h.note:
        v["aim"],v["note"] = (h.pitch-.5)*1.05,0.
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    v["speed"] += (go-v["speed"])*(1-np.exp(-b/.8))
    v["stride"] += b*(.085+v["speed"]*(.62+.53*low))*f.knob["Stride"]
    stride = v["stride"]
    hit = max(np.exp(-v["note"]/.47),h.level*.68)
    v["pos"] += (v["aim"]+.14*np.sin(stride)-v["pos"])*(1-np.exp(-b/.22))
    v["echo"] += (v["pos"]-v["echo"])*(1-np.exp(-b/.54))
    alive = min(1.,.24+f.energy*3.6)
    sun,water = c["salt"],c["water"]
    # Split the sky from the water. The bass squeezes the horizon,
    # the kick throws spray upwards, a snare tears the sky down.
    i,x,y,z,_ = v["edges"][1]
    u = -y if invert else y
    side = np.sign(x)*v["hoofside"]
    tilt = .28*np.sin(stride*.69)*(1 if n//8%2 else np.sign(x))
    horizon = tilt+.13*np.sin(t*.36+z)+.22*(low-.5)
    off = u-horizon
    near = np.where(z>0,1.,.28*go+.05*burst)
    width = .126+.08*go+.17*low+.10*burst
    d = abs(off)
    rim = np.clip((width-d)*32,0,1)
    draw(rgb,i,sun,rim*(off>=0)*near*(.38+.52*go))
    draw(rgb,i,water,rim*(off<0)*near*(.52+.46*go))
    draw(rgb,i,c["sun"],(d<.042)*near*(.58+.38*hit))
    leap = v["hoof"]*1.92-.82-.27*(side<0)
    crest = np.clip(1-abs(u-leap)/.31,0,1)
    cut = np.clip(1-abs(u-.88+v["whip"]*1.94-.22*x)/.32,0,1)
    draw(rgb,i,c["glint"],crest*go*near*1.18)
    draw(rgb,i,c["sun"],cut*near*(.22+.64*go))
    # Hoofprints in perspective, tighter towards the far end. The
    # reflection races backwards for eight beats then catches up.
    i,x,y,z,_ = v["edges"][2]
    wet = (y>0) if invert else (y<0)
    road = 2.36*z-.57*z*z+.21*np.sign(x)
    q = road-stride*np.where(wet & (n//8%2==1),-1.,1.)
    q -= .36*e.thump*np.sign(x)
    d = abs(q-np.rint(q))
    # The rippled tracks remain after the rider has passed, so the
    # long quiet passages retain depth even without a kick.
    prints = (d<.104+.056*low+.02*burst)*(.23+.22*go+.27*low+.27*burst)
    draw(rgb,i,c["dust"],prints*~wet)
    draw(rgb,i,water,prints*wet)
    if run<4:
        zfront = -1.18+2.7*(run%2)/2
        wake = np.clip(1-abs(z-zfront)/.53,0,1)
        draw(rgb,i,c["glint"] if split else c["sun"],wake)
    # Laced corners are billows of dust, peeled open in alternating pairs.
    i,x,y,z,grain = v["edges"][3]
    wet = y>0 if invert else y<0
    bank = (x*v["hoofside"]>0)^wet
    fog = (grain<.28+.27*low+.17*burst)*np.where(z>0,1.,.09*burst)
    billow = fog*go*(.32+.42*low+.34*burst)*np.where(bank,1.,.85*burst)
    draw(rgb,i,c["dust"],billow*~wet)
    draw(rgb,i,c["water"],billow*wet)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*alive*(1+.25*burst)
    # A negative silhouette on the two long front beams. The two
    # flanking blades of light are struck separately on every lead note.
    i,x,y,z,grain = v["edges"][0]
    wet = y>0 if invert else y<0
    tremor = f.knob["Heat"]*(.035+.043*hit)*np.sin(14*x+3.3*t+7*y)
    centre = np.where(wet,v["echo"]+tremor,v["pos"])
    radius = .055+.096*hit+.1*low+.16*burst+.07*min(1.,t/96)
    gap = abs(x-centre)-radius
    if split:
        gap = abs(abs(x-.35*centre)-.41-.1*np.cos(stride))-.52*radius
    outline = np.clip((.095+.12*hit+.09*burst-gap)*24,0,1)
    line = (gap>0)*np.where(z>0,1.,np.where((y>1.0) & (z<-1.),.52,.045))
    ripple = np.sin(18*x+4*t+7*y+2*low)>.12
    body = line*(.34+.29*go+.18*burst)*np.where(wet & ~ripple,.22,1.)
    exposure = alive*s.hero_light*(.36+.64*min(1.,s.togo/5))
    draw(rgb,i,sun,body*~wet*exposure)
    draw(rgb,i,water,body*wet*exposure)
    blade = outline*line*(.52+.85*hit+.45*burst)*exposure
    draw(rgb,i,c["sun"],blade*~wet)
    draw(rgb,i,c["glint"],blade*wet)
