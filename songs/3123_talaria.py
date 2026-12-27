"""Fly Away. Mercury runs on the front sill, gold toe, heel, three pale flight feathers.
The kick trades feet and pushes a teal footprint out behind him. The snare fans his
ankles and each sung note gilds one plume. Both sandals spring to the roof at the
drop, run along it upside down, then bank and tumble. The short return splits them
floor and ceiling. On the last flight they pass each other up and down the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fly Away", "artist": "Nu:Tone", "bpm": 174.0, "seconds": 296}
SWATCHES = {"gold":"#ffac10", "sole":"#ff5e06", "quill":"#fff6c1",
            "wind":"#00e5cf", "road":"#0079b8"}
KNOBS = {"plumage":Knob(1., .65, 1.45), "stride":Knob(1., .45, 1.6)}
PADS = {"leap":Pad("fire","gold"), "glide":Pad("hold","wind")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll each front half from the middle of the floor, up a leg and back over the roof.
    u = y + np.sign(y)*np.maximum(0., np.abs(y)-np.abs(x))
    front = np.flatnonzero(z>.79)
    wind = np.flatnonzero(cube.rails & (np.abs(z)<np.abs(x)))
    rear = np.flatnonzero(z<-.8)
    return dict(score=Score(), hero=Hero("voice",310,1070),
                face=(front,u[front],np.sign(x[front])),
                track=(wind,z[wind],np.sign(x[wind]),np.sign(y[wind])),
                sky=(rear,u[rear],np.sign(x[rear])),
                clock=0., foot=1, kick=9., snap=9., plume=0, call=9., manual=99.,
                flight=0., pace=0., start=0, act=0, bass=0.)


def ink(rgb,i,tone,light):
    j = np.flatnonzero(light>.01)
    dest = i[j]
    a = light[j].astype(np.float32)
    for channel in range(3):
        rgb[dest,channel] += tone[channel]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snap=9.,call=9.,manual=99.,flight=0.,act=0,start=0,bass=0.,
                 hero=Hero("voice",310,1070))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                           for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] += b
    if h.note:
        v.update(plume=(v["plume"]+1+int(h.pitch>.54))%3,call=0.)
    if e.kick:
        v["foot"] *= -1
    v["manual"] = 0. if f.pad["leap"].pressed else v["manual"]+b
    age = min(s.since,v["manual"])
    flight = age<8 or f.pad["glide"].held or (v["act"] and s.drive>.48 and s.calm<2)
    v["flight"] += (float(flight)-v["flight"])*(1-np.exp(-b/(.45 if flight else 2.)))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    low = v["bass"]
    launch = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,launch)
    n = e.beats-v["start"]
    t = v["clock"]
    soar = v["flight"]
    v["pace"] += b*(.14+drive*(.48+.7*low))*f.knob["stride"]
    foot,k = v["foot"],v["kick"]
    fan = np.exp(-v["snap"]/.53)
    hit = np.exp(-k/.58)
    sing = max(h.level,np.exp(-v["call"]/.62))
    wind = .26+.74*drive
    power = min(1.,.25+3*f.energy)
    dim = .23+.77*max(0.,min(1.,s.togo/8))
    # Track recedes through the frame. Shoe prints have a detached heel.
    i,z,x,y = v["track"]
    up = (y>0)
    trail = (.5*z + v["pace"] + .45*(x>0) + .25*up)%1
    print_ = ((trail<.23+.16*low) | ((trail>.5)&(trail<.62)))
    road = np.where(up, .09+.74*soar, .66-.25*soar)
    ink(rgb,i,c["road"],print_*road*(.52+.48*wind))
    behind = z-1.08+2.45*k
    push = (x==foot) | (launch>.1) | ((n//8)%2==1)
    imprint = np.clip(1.-np.abs(behind)/(.5+.32*low),0,1)*push
    ink(rgb,i,c["wind"],imprint*wind*(.4+.6*(up==(soar>.5))))
    # A pair of detached blue shadows are left below as he jumps.
    i,u,x = v["sky"]
    height = -.95+.53*low+soar*(.87+.36*np.cos(1.55*t+x))+.32*hit*(x==foot)
    d = u-height
    shadow = ((d>-.54)&(d<.16)) | (np.abs(d-.44)<.12)
    ink(rgb,i,c["road"],shadow*(.12+.39*drive+.16*soar))
    ink(rgb,i,c["wind"],(np.abs(d-1.25+1.35*v["snap"])<.27)*fan*wind)
    rgb *= s.light*dim*(1-.25*sing)

    i,u,x = v["face"]
    # A planted foot rolls off the toe, the other draws its knee up.
    stride = f.knob["stride"]
    lift = (x!=foot)*(.17+.36*hit)*drive*stride
    land = -.97 + lift + .08*np.sin(t*.8+x)
    a = v["act"]
    bank = np.sin(.79*t)*x
    sky = .87-.18*bank-.23*(x==foot)*hit
    if a==2 or s.scene%3==1:
        sky = x*(.69+.21*np.cos(1.57*t))*(-1 if n//8%2 else 1)
    elif a>=3 or s.scene%3==2:
        sky = .91*np.cos(.785*t+x*(1.4 if n//16%2 else .84))
    if age<4:
        # The last pair leap from opposite ends, changing places in the air.
        start = -x if a>=3 else -1.
        finish = x if a>1 else 1.
        p = min(1.,age/2.35)
        ankle = .94*(start+(finish-start)*(1-(1-p)**2))+.12*np.sin(np.pi*p)*x
    else:
        ankle = land + soar*(sky-land)
    if f.pad["glide"].held:
        ankle = .61*bank
    # The soles always point outwards. Fan three separate, tapered plumes towards the centre.
    d = (u-ankle)*np.where(ankle>0,-1.,1.)
    sole = ((d>-.56)&(d<-.32)) | ((d>-.22)&(d<.11))
    strength = .54+.26*hit*(x==foot)+.22*launch
    # The unattained sky. Two loose quills float apart on the voice, then underfoot in flight.
    loose = u*np.where(ankle>0,-1.,1.)
    mark = loose - (1.52+.25*np.sin(t*.49)+.14*x*np.cos(t*.7)-.18*sing)
    ink(rgb,i,c["road"], ((np.abs(mark)<.18)|(np.abs(mark+.33)<.065))*(.46+.37*low))
    ink(rgb,i,c["wind"], (np.abs(mark)<.065)*sing*.73)
    ink(rgb,i,c["sole"],sole*strength)
    ink(rgb,i,c["gold"],(np.abs(d+.11)<.19)*(.66+.33*hit))
    stretch = (.84+.3*fan+.19*soar+.07*np.sin(2.4*t+x))*f.knob["plumage"]
    feather = (d-.16)/stretch
    for j in range(3):
        edge = feather-j*.29
        on = (edge>=0)&(edge<.215-.024*j)
        hot = (j==v["plume"])*sing
        tint = c["gold"] if j==0 else c["wind"]
        light = (.48+.19*fan+.25*launch+.13*drive)*(1-.29*hot)
        ink(rgb,i,tint,on*light)
        ink(rgb,i,c["quill"],on*(hot+.25*fan+.15*launch))
    if launch:
        # A long downstroke of flight feathers where the ankles were.
        wake = (np.abs(u)<.94)&(np.cos(13*u+4*age+x)>.09)&(~sole)&(d<.13)
        ink(rgb,i,c["wind"],wake*.76*launch)
    if dim<1 or s.hero_light<.999:
        rgb[i] *= s.hero_light*(.47+.53*dim)
    rgb *= power
