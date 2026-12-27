"""It's Not Right But It's Okay. The voice pulls the shutters apart,
then at each clap another shirt flies out, sleeves tumbling independently.
Kicks splash through the wet heap. On the drop a strapped leather case
splits halfway to the pavement, spilling a whole load of clothes. The next
case lands upside down. The shutters close on one warm bedroom light."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It's Not Right But It's Okay", "artist": "Mr. Belt & Wezol", "bpm": 128.0, "seconds": 152}
SWATCHES = {"lilac":"#bb5fff","navy":"#382acf","mustard":"#ffb008","rain":"#657bff",
            "leather":"#c34812","lamp":"#ffdf84","clasp":"#fff1ce"}
KNOBS = {"breeze":Knob(1,.35,1.75),"sleeves":Knob(1,.5,1.5)}
PADS = {"toss":Pad("fire","lilac"),"case":Pad("fire","leather")}
CLOTH = ("lilac","mustard","navy","lilac","navy","mustard")


def setup(cube):
    g=Place(cube)
    x,y,z=cube.xyz.T.astype(np.float32)
    fronts=[]
    for sign in (-1,1):
        # A shirt leaves the sill, crests the corner, drops along the jamb.
        mask=(z>.96)&(sign*x>0)
        i=np.flatnonzero(mask&(cube.posts|((y>0)&(cube.corners|(g.edge==10)))))
        along=np.where(cube.posts,2.35-y,np.where(cube.corners,1.17+.5*(abs(x)-y),abs(x)))
        outer=np.where(cube.posts,abs(x)>1.15,y>1.15)
        wing=np.where(outer,1.,-1.)*np.where(z>1.15,1.,.52)
        fronts.append((i,along[i],wing[i].astype(np.float32),g.corner[i]))
    floor=np.flatnonzero((g.edge==1)&cube.rails | (cube.corners&(z>0)&(y<0)))
    bank=np.flatnonzero(cube.rails & (abs(x)>.99))
    rain=np.flatnonzero(cube.posts&(z<0))
    return dict(score=Score(),hero=Hero("voice",270,710),fronts=fronts,
                sill=np.flatnonzero((g.edge==10)&cube.rails),floor=floor,bank=bank,rain=rain,
                x=x,y=y,z=z,lane=g.lane.astype(np.float32),rear=np.flatnonzero((g.edge==5)&cube.rails),
                t=0.,case=99.,kick=99.,note=99.,shirts=[],pile=[],count=0,turn=0,bass=0.,
                voice=0.,side=1,begin=0,pitch=.5,window=0.)


def light(rgb,i,c,a):
    j=np.flatnonzero(a>.01)
    rgb[i[j]]+=c*a[j,None]


def throw(v,side,along,pace,colour):
    v["shirts"]=v["shirts"][-6:]+[[side,along,pace,colour,0.]]


def render(f,rgb):
    v,c,k=f.state,f.colour,f.knob
    if f.discontinuity:
        v.update(hero=Hero("voice",270,710),t=0.,case=99.,kick=99.,note=99.,shirts=[],pile=[],
                 count=0,turn=0,bass=0.,voice=0.,begin=0,window=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["t"]+=b
    v["note"]+=b
    if h.note:
        v.update(note=0.,pitch=h.pitch,side=-v["side"])
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.1))
    v["voice"]+=(h.level-v["voice"])*(1-np.exp(-b/.15))
    if s.drop or f.pad["case"].pressed:
        v.update(case=0.,turn=v["turn"]+1,begin=e.beats,shirts=[],pile=[])
        if s.drop and f.track and getattr(f.track,"phrases",None):
            p=f.track.phrases
            v["turn"]=sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                          for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.2*s.span) or s.drops
    old=v["case"]
    v["case"]+=b
    age,t,kick,low=v["case"],v["t"],v["kick"],v["bass"]
    second=v["turn"]%2==0 and v["turn"]>0
    n=e.beats-v["begin"]
    full=min(1.,max(0.,(10-age)/2))
    go=max(s.drive,full,.52*low)
    voice=max(v["voice"],np.exp(-v["note"]/.51))
    # One by one in the verse. On the second chorus the replies cross the first throw.
    if (e.snap and age>1.24) or f.pad["toss"].pressed:
        v["count"]+=1
        q=v["count"]
        side=(q+n//8)%2
        if s.scene%2:
            side=int(v["pitch"]>.43)
        throw(v,side,.12,.76+.36*go+.17*(q%3),CLOTH[q%6])
        if (second or n//16%2) and q%3==0 and go>.65:
            throw(v,1-side,.06,.9,CLOTH[(q+2)%6])
    if old<1.04<=age:
        for j in range(6):
            throw(v,j%2,1.83+.22*(j//2),.62+.48*(j//2),CLOTH[(j+int(second))%6])
    # Rain on the two back posts and long wet window ledges, faster in the chorus.
    i=v["rain"]
    streak=(v["y"][i]*1.27+t*(1.14+.35*v["lane"][i])+v["lane"][i]*6)%1
    light(rgb,i,c["rain"],np.clip(1-streak/(.12+.14*go),0,1)*(.38+.43*e.air))
    i=v["bank"]
    z=v["z"][i]
    floor=v["y"][i]<0
    puddle=abs(z-.95+2.73*kick)
    light(rgb,i,c["rain"],floor*(puddle<.34+.17*low)*go)
    awning=abs(z-.61+.31*np.sin(t*1.58+v["x"][i]))
    light(rgb,i,c["navy"],(~floor)*(awning<.28+.23*voice)*(.49+.44*go))
    # The pile remembers which colours landed where. The bass bunches the fabric.
    i=v["floor"]
    x=v["x"][i]
    for j,(pos,tone,at) in enumerate(v["pile"]):
        life=max(0.,1-(t-at)/15)
        d=abs(x-pos*(1-.19*low)-.13*np.sin(t*2+j))
        row=(v["y"][i]>-1.16)==bool(j%2)
        rag=(d<(.19+.19*low+.08*life)) & (row|(d<.14))
        rgb[i[rag]]=c[tone]*(.29+.49*life)
    v["pile"]=[item for item in v["pile"] if t-item[2]<15]
    shut=max(0.,min(1.,(age-2.1)*2,(9.3-age)*2))
    # A kick stamps into the heap. Each droplet describes an arc on the next post.
    ripple=abs(abs(x)-1.38*min(1.,kick*1.7))
    light(rgb,i,c["rain"],(ripple<.20+.12*low)*go*max(0.,1-kick))
    for side,(i,u,wing,corner) in enumerate(v["fronts"]):
        splash=3.32-.91*np.sin(np.pi*min(1.,kick*1.52))*(.73+.27*wing)
        light(rgb,i,c["rain"],(abs(u-splash)<.13)*go*(kick<.65))
        # A double curtain gathers into pleats, leaving a warm lamp at centre.
        target=.18+.64*voice+.13*v["pitch"]
        target=target*(1-shut)+.12*shut
        if side==0:
            v["window"]+=(target-v["window"])*(1-np.exp(-b/.10))
        gap=v["window"]+.12*v["side"]*(side*2-1)*voice
        pleat=(u>gap)&(u<1.37+.46*low)&(wing<0)
        light(rgb,i,c["lilac"],pleat*(.36+.39*voice)*(1-.96*shut))
        light(rgb,i,c["navy"],(u>gap+.13)*(u<1.32)*(wing>0)*.64*(1-.96*shut))
        light(rgb,i,c["lamp"],(abs(u-gap)<.072)*(.48+.46*voice)*(1-shut))
    # Raglan sleeves go end over end. The split at the neck stays dark.
    live=[]
    for shirt in v["shirts"]:
        side,pos,pace,tone,elapsed=shirt
        elapsed+=b
        pos+=b*pace*(.91+.35*min(1.,pos/2))*k["breeze"]
        if pos>3.55:
            v["pile"]=v["pile"][-5:]+[((1 if side else -1)*(.96-.34*(v["count"]%3)),tone,t)]
            continue
        live.append([side,pos,pace,tone,elapsed])
        i,u,wing,corner=v["fronts"][side]
        flap=np.sin(elapsed*6.8+side*2)
        gap=u-pos
        sleeve=abs(gap-.46*flap*wing*k["sleeves"])<.166
        torso=(gap>-.24)&(gap<.28)&(abs(gap+.125)>.058)
        cloth=torso | sleeve
        rgb[i[cloth]]=c[tone]*(.79+.19*go)
        cuff=(abs(gap-.46*flap*wing*k["sleeves"])<.048)&~torso
        light(rgb,i,c["clasp"],cuff*.71)
    v["shirts"]=live
    if age<2.9:
        # Case appears across the lintel, drops, then breaks into two halves.
        pivot=.48+1.56*min(1.,age/1.04)**2
        split=max(0.,age-1.04)
        for side,(i,u,wing,corner) in enumerate(v["fronts"]):
            tilt=(side*2-1)*(.22 if second else 0.)
            d=u-pivot-tilt
            half=abs(d)-split*(1.32 if second else .93)
            block=(half<.79)&(half>-.77/(1+14*split))
            if split>.07:
                block &= (d*(1-2*side)*(1-2*int(second))>0)
            rgb[i[block]]=c["leather"]*(.91+.09*wing[block,None])
            light(rgb,i,c["lamp"],block*(abs(abs(half)-.49)<.105)*.86)
            light(rgb,i,c["clasp"],block*(abs(half)<.135)*.92)
    if full:
        i=v["bank"]
        bits=((z+(1 if second else -1)*age*1.37+v["lane"][i]*.21)%1.31)
        light(rgb,i,c["mustard"],(bits<.27)*full*.83)
        light(rgb,i,c["lilac"],(bits>.98)*full*.89)
    rgb*=s.light*(.26+.74*max(0.,min(1.,s.togo/8)))*(1+.22*full)
    i=v["sill"]
    lamp=abs(v["x"][i])<(.11+.32*voice if age>9.3 else .17)
    light(rgb,i,c["lamp"],lamp*(v["y"][i]>1.16)*(.82 if shut else .55+.49*voice)*s.hero_light)
    if s.togo<4 and s.since>10:
        # Leave the light on right until the latch clicks.
        bulb=(abs(v["x"][i])<.14)&(v["y"][i]>1.16)
        light(rgb,i,c["lamp"],bulb*.54*max(0.,1-s.togo/4))
    rgb*=min(1.,.14+3.8*f.energy)
