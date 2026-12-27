"""Insomnia in the sleeper. A mauve bunk won't hold still, even when the rails go quiet.
White station lights slide over it in perspective. The wheels clack, the ceiling jumps
and the low end heaves the mattress up. The tunnel mouth closes to a seam.
Each lead attack punches open a blue blade of city through the blind. The far window
answers in reverse, then the upper and lower bunks get their own interlocking shutters."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Insomnia", "artist": "Faithless, Rollo Armstrong, Sister Bliss", "bpm": 127.01, "seconds": 527}
SWATCHES = {"velvet":"#9221fd", "night":"#3618cb", "city":"#0025ff", "neon":"#2c6aff", "lamp":"#f4eaff"}
KNOBS = {"speed": Knob(1.,.2,2.), "blind": Knob(1.,.4,1.6)}
PADS = {"station": Pad("fire","lamp"), "upper bunk": Pad("toggle","velvet")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    i=np.flatnonzero(cube.posts)
    a=np.flatnonzero(~cube.posts)
    # Depth bends a stripe at the end of the carriage. Opposite windows
    # are a little out of register, with the dark glass towards the rear.
    u=x[a]+.83*(1-z[a])*np.sign(x[a])*(np.abs(x[a])>.74)
    u=np.where(z[a]<-.74,3.48-x[a],u)
    return dict(score=Score(), hero=Hero("lead",275,1020), post=i, rail=a,
                y=y[i], side=np.sign(x[i]), back=z[i]<0, u=u.astype(np.float32),
                top=y[a]>0, front=z[a]>.73, outer=np.abs(y[a])>.94,
                depth=(.155+.845*(z[a]>.63)).astype(np.float32),
                prev=np.zeros(180), floor=.001, clock=0., roll=0., k=9., snap=9.,
                strike=9., note=0, start=0, station=9., low=0., pitch=.4, echoes=[])


def attack(f,v,h):
    # Keep attacks within a sustained bright sound, including repeated pitches.
    # Compare positive spectral flux with the local floor, rejecting flat clicks.
    w=f.audio.wave
    if w is None or len(w)<64:
        return h.note
    mono=np.asarray(w).mean(axis=1)
    part=np.abs(np.fft.rfft(mono*np.hanning(len(mono)),1024)[64:244])/len(mono)
    rise=np.maximum(part-v["prev"],0).mean()
    v["prev"]=part
    hit=rise>max(.00018,v["floor"]*2.15) and part.max()>4.1*part.mean()
    v["floor"]+=(rise-v["floor"])*(1-np.exp(-f.dt/.34))
    return h.note or (hit and h.level>.24) or (h.on and abs(h.pitch-v["pitch"])>.19 and v["strike"]>.32)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,1020),clock=0.,roll=0.,k=9.,snap=9.,
                 strike=9.,note=0,start=0,station=9.,low=0.,echoes=[],floor=.001)
        v["prev"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,roll=0.,note=0,echoes=[])
    n=e.beats-v["start"]
    act=(s.scene+max(s.drops-1,0))%4
    mirror=n//8%2
    upper=(n//16%2==1)^f.pad["upper bunk"].active
    v["clock"]+=b
    t=v["clock"]
    v["k"]=0. if e.kick or s.drop else v["k"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["station"]=0. if f.pad["station"].pressed else v["station"]+b
    v["strike"]+=b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.17))
    low,k,snap=v["low"],v["k"],v["snap"]
    burst=np.clip((11-s.since)/3,0,1)
    go=max(s.drive,burst)
    city=max(burst,s.storm*go)
    open_=min(1.,max(.16,s.togo/8))
    alive=min(1.,.24+f.energy*3)
    gain=s.light*open_*alive
    way=-1 if act in (1,3) else 1
    v["roll"]+=way*b*(.085+.27*go+.23*city)*f.knob["speed"]
    phase=v["roll"]
    hit=attack(f,v,h)
    if s.drop or (hit and v["strike"]>.145):
        v.update(strike=0.,note=v["note"]+1,pitch=h.pitch)
        slot=int(np.clip(round(h.pitch*5),0,5))
        # Lift a different slat on a repeated note.
        if v["echoes"] and v["echoes"][-1][1]==slot:
            slot=(slot+(1 if mirror else -1))%6
        v["echoes"]=v["echoes"][-2:]+[[0.,slot,1 if v["note"]%2 else -1]]

    def paint(idx,tone,amount):
        j=np.flatnonzero(amount>.012)
        if len(j):
            ix,amp=idx[j],amount[j].astype(np.float32)
            for a,col in enumerate(c[tone]):
                rgb[ix,a]+=amp*col

    # One moving bunk, a pale piping along the edge. Bass opens its pleats.
    i=v["post"]
    y,side,back=v["y"],v["side"],v["back"]
    level=(.28 if upper else -.28)*go+.12*np.sin(.64*t)+.13*side*np.cos(.43*t)
    level+=go*((.32*low-.12)*(-1 if upper else 1)+side*e.crack*.13)
    d=y-level
    if act==2 or s.drops>=3:
        d=np.abs(y)-.42+.4*level
    cloth=(abs(d)<.098+.152*low)*np.where(back,.19,1.)
    paint(i,"velvet",cloth*(.45+.32*low)*gain)
    paint(i,"lamp",(abs(d-.06)<.032)*(~back)*gain*(.45+.24*e.thump))
    # Pools of station light climb over the window and disappear.
    train=v["station"] if v["station"]<3 else (t*.38)%5
    skew=side*(.4 if mirror else -.4)+back*.62
    sh=abs(y+1.9-1.32*train+skew)
    paint(i,"lamp",(sh<.099)*np.where(back,.3,1.)*gain*(.34+.33*(v["station"]<3)))
    rail=v["rail"]
    top,u,front=v["top"],v["u"],v["front"]
    def slot(u,w):
        return abs(u-np.rint(u))<w
    # View out of the window. Telegraph poles separate into banks of
    # smaller windows as the train comes out of the tunnel.
    pitch=(.91,1.32,1.79,1.12)[act]
    pos=u*pitch-phase+top*(.22+.19*np.sin(.23*t))
    slats=slot(pos,.064+.022*go)
    trim=v["depth"]*gain
    paint(rail,"night",slats*trim*(.85-.73*city))
    paint(rail,"lamp",slats*trim*v["outer"]*(.26+.21*e.air)*(1-city))
    # Paired sleepers jump towards the viewer on a kick. A clap pulls
    # the overhead cord from one end, then the other.
    tie=slot((u if not upper else abs(u-.34))*(1.55 if mirror else 2.05)+.38*min(1,k*2.3),.096)
    paint(rail,"velvet",tie*~top*trim*go*(1-.61*city)*(.36+.64*max(0.,1-1.6*k)))
    tug=abs((u if mirror else -u)+.89-min(1.,snap*1.55)*1.96)
    paint(rail,"neon",(tug<.245)*top*front*max(0.,1-snap)*go*gain)
    off=max(0.,1-5*abs(f.audio.beat-.51))*min(1.,3*e.air)
    paint(rail,"lamp",top*slot(3.6*pos,.087)*trim*off*.68)
    if city>.05:
        step=v["note"]%4
        aperture=slot(u*(1.5+.5*upper)+.25*step+top*.5,.132*f.knob["blind"])
        paint(rail,"city",aperture*city*trim*(.68+.23*low))
        # Daylight at the tunnel exit splits from the middle of both rails.
        gap=abs(abs(u)-.12-.92*(s.since%2))
        paint(rail,"neon",(gap<.142)*burst*trim*.81*(~aperture))
    # Lead notes open a blade instantly. Its afterimage slips towards
    # the sill. In the second window every other blade is reflected.
    for j,event in enumerate(reversed(v["echoes"])):
        age,slot_no,hand=event
        event[0]+=b
        if age>1.15:
            continue
        at=(slot_no-2.5)*.244
        if act in (1,3) or s.drops>1:
            at=at*side*hand
        dist=abs(y-at+.26*age*age)
        blade=(dist<(.094+.126*city)*f.knob["blind"])
        gleam=max(np.exp(-age/.38),.58*h.level if not j and h.on else 0.)
        strength=s.hero_light*alive*gleam*np.where(back,.125*city,np.where(side==hand,1.,.72))
        paint(i,"city",blade*strength*1.18)
        if not j:
            paint(i,"lamp",(dist<.042)*strength)
            beam=abs(u-hand*(.16+.54*v["pitch"]))
            paint(rail,"neon",(beam<.154)*front*(top==bool(mirror))*gleam*(.72+.28*city)*alive*s.hero_light)
