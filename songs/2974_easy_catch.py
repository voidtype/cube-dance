"""Two hands toss a coral frisbee in the late afternoon. The tune tips its bright lip
and puts spin on it. The shadow is always a little late and every clap curls fingers
round a catch. The first trick is a return throw under the knees, then two discs
pass overhead and a third hooks round the side, in and out of the low sun."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Loving You Is Easy", "artist": "Camo & Krooked", "bpm": 128.0, "seconds": 232}
SWATCHES = {"disc":"#ff2540", "rim":"#fff2b9", "shade":"#00c6b6", "sea":"#007c85",
            "sun":"#ff9b0c", "palm":"#ff7045"}
KNOBS = {"loft":Knob(1.,.45,1.5), "spin":Knob(1.,.2,2.2)}
PADS = {"flick":Pad("fire","disc"), "double":Pad("hold","shade")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    top = abs(x)<abs(y)
    side = (abs(z)<np.minimum(abs(x),abs(y))) & cube.rails
    i = np.flatnonzero(~side)
    # Unfold an arch from hand to hand, one above and one below the waist.
    u,v = x[i],y[i]
    radius = np.maximum(abs(u),abs(v))
    arch = np.where(top[i],u/radius,np.sign(u)*(2-v/radius))
    under = np.where(top[i],u/radius,np.sign(u)*(2+v/radius))
    j = np.flatnonzero(side)
    return dict(hero=Hero("lead",320,680),score=Score(),i=i,j=j,
                arch=np.where(top[i] & (v<0),8.,arch),under=np.where(top[i] & (v>0),8.,under),x=u,y=v,front=z[i]>0,slant=1-radius,
                depth=z[j],high=y[j]>0,right=x[j]>0,
                clock=0.,flight=1.,way=1,launch=0.,arm=0.,pitch=.5,
                spin=0.,note=9.,catch=9.,kick=9.,trick=0.,start=0,
                throws=0,shadow=0.,low=0.,act=0,below=False,hook=False)


def add(rgb,i,c,w):
    a = np.flatnonzero(w>.01)
    rgb[i[a]] += c*w[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,680),clock=0.,flight=1.,way=1,launch=0.,arm=0.,pitch=.5,
                 spin=0.,note=9.,catch=9.,kick=9.,trick=0.,start=0,throws=0,shadow=0.,low=0.,
                 act=0,below=False,hook=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["note"] += b
    v["catch"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.2))
    if s.drop:
        v.update(start=e.beats,act=s.drops,throws=0,trick=1.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                           for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = v["act"]
    bloom = np.clip((11-s.since)/3,0.,1.)
    go = max(bloom,s.drive)
    want = float(s.storm>.66 and s.drops>0 and s.calm<4)
    v["trick"] += (want-v["trick"])*(1-np.exp(-b/1.4))
    trick = max(bloom,v["trick"])
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.24):
        v.update(note=0.,pitch=h.pitch)
    accent = np.exp(-v["note"]/.38)
    v["spin"] += b*(.52+.5*h.level+.85*accent)*f.knob["spin"]
    # A throw takes just under two beats. Coast into a waiting hand if the clap is late.
    v["flight"] += b*(.23+.25*go+.07*trick)
    if e.snap:
        v["catch"] = 0.
        if v["flight"]>.68:
            v["flight"] = 1.
    if (s.drop or f.pad["flick"].pressed or
            (v["flight"]>=1 and (e.snap or h.note or e.beat or v["flight"]>1.4))):
        v["throws"] += 1
        v.update(way=-v["way"],flight=0.,launch=v["arm"],catch=0.,
                 below=bool(trick>.5 and (v["throws"]+act+n//8)%3==0),
                 hook=bool((v["throws"]+n//16)%5==0 or (s.drop and act%2)))
        v["arm"] = .32*(2*v["pitch"]-1)*f.knob["loft"]
    t = min(1.,v["flight"])
    pos = v["way"]*((4-v["arm"]-v["launch"])*(1-(1-t)**1.45)-2+v["launch"])
    if v["below"]:
        pos += v["way"]*2*((v["arm"]+v["launch"])*t-v["launch"])
    v["shadow"] += (np.clip(pos,-1.,1.)-v["shadow"])*(1-np.exp(-b/.32))
    i,j = v["i"],v["j"]
    x,y,front = v["x"],v["y"],v["front"]
    k,low = v["kick"],v["low"]
    # A low gold sun floats past one shoulder. Bass broadens the path across
    # the water. A kick parts the reflection, curling it up the two posts.
    tilt = .24*np.sin(v["clock"]*.22)
    shore = np.sign(x)==(1 if (s.scene+act)%2 else -1)
    sun = np.hypot(.91-abs(x),y-.44-tilt)
    add(rgb,i,c["sun"],(sun<.21+.12*low)*shore*front*.79*(.68+.32*go))
    offset = v["under"]-v["shadow"]
    shade = np.clip((.29+.49*low+.18*trick-abs(offset))*12,0,1)
    add(rgb,i,c["sea"],shade*(.48+.45*low)*front)
    ripple = abs(abs(offset)-(.16+min(k,1.1)*1.68))
    add(rgb,i,c["shade"],(ripple<.26)*front*np.maximum(0.,1-k*.88)*go)
    add(rgb,i,c["shade"],(abs(offset)<.25)*front*(.52+.48*low))

    # The side throw bends away behind the far hand and back. Loose blades
    # of shade on the ground turn to face the disc on each bass accent.
    z,high = v["depth"],v["high"]
    out = 1-1.8*np.sin(np.pi*t)
    side = v["right"]==(v["way"]>0)
    leg = np.abs(z-out)
    grass = np.abs(z-.42*np.sin(v["clock"]*.95+v["right"]*2)-.12)
    add(rgb,j,c["sea"],(~high)*(grass<.16+.32*low)*(.36+.61*go))
    add(rgb,j,c["sun"],high*(~side)*(abs(z-.34-tilt)<.22+.17*low)*(.32+.49*go))
    add(rgb,j,c["shade"],(~high)*(abs(z-.91+1.72*k)<.27)*max(0.,1-k*.68)*go)
    if v["hook"] or trick>.3:
        add(rgb,j,c["disc"],side*(high==v['below'])*(leg<.30+.15*bloom)*(.7+.23*accent))
        add(rgb,j,c["rim"],side*(high==v['below'])*(leg<.12)*(.5+.36*accent))

    # Thumb and fingers close on the clap, the open palm remains as a target.
    a = v["catch"]
    hand = (x*v["way"]>0)
    reach = abs(y-np.where(hand,v["arm"],v["launch"]))
    fingers = abs(reach-.12-.48*min(1.,a*1.7))<.105+.06*go
    add(rgb,i,c["palm"],front*(abs(x)>.74)*(reach<.15+.095*low)*(.42+.21*hand))
    add(rgb,i,c["sun"],fingers*(abs(x)>.74)*front*max(0.,1-a*.89))
    rgb *= s.light*(.26+.74*np.clip(s.togo/8,0,1))*(1-.21*h.shine)

    # The lip of each disc tips across the parallel strips as it spins.
    # Split the return into two arcs on alternate choruses.
    second = max(trick,float(f.pad["double"].held))
    for m in range(3):
        strength = (1.,second,second*(act%2==0 or n//8%2==1))[m]
        if strength<.06:
            continue
        down = v["below"] if m==0 else not v["below"] if m==1 else (n//16%2==1)
        rail = v["under"] if down else v["arch"]
        centre = (pos,-pos,1.84*np.cos(np.pi*t)*v["way"])[m]
        wave = np.sin(2*np.pi*v["spin"]+m*2)
        d = abs(rail-centre+v["slant"]*(wave+.8*(v["pitch"]-.5)))
        width = (.265+.11*accent+.13*bloom+.068*h.level)*(1 if m!=2 else 1.24)
        show = (~front if m==2 else front)*strength*s.hero_light
        body = np.clip((width-d)*28,0,1)*show
        lip = (abs(d-width+.094)<.048+.025*accent)*show
        paint = c["disc"] if m!=1 else c["shade"]
        rgb[i] *= (1-.89*np.clip((width+.07-d)*22,0,1)*show)[:,None]
        add(rgb,i,paint,body*(.89+.18*accent))
        add(rgb,i,c["rim"],lip*(.55+.39*accent))
    rgb *= min(1.,.21+3*f.energy)
