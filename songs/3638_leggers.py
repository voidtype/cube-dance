"""Long Dark Tunnel. A singing brass lamp hangs off the bow of a narrowboat.
Boots press against the tunnel walls alternately, heel and toe leaving ochre
prints in the soot. A fleck of daylight above the lamp opens on the drop.
The first portal lifts over the crew, the second splits like lock gates and
the last sends green daylight skipping across the canal under their feet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Long Dark Tunnel - Bootleg Mix","artist":"Joe Wheeler","bpm":128.0,"seconds":305}
SWATCHES={"brick":"#b6410a","boot":"#ffa11c","lamp":"#ffe39a","weed":"#009458",
          "sun":"#adffda","sky":"#12ff88"}
KNOBS={"stride":Knob(1,.5,1.35),"current":Knob(1,.25,2)}
PADS={"gate":Pad("fire","sun"),"whistle":Pad("hold","lamp")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Unroll the soffit and both walls from the keystone down.
    vault=np.flatnonzero((z>.78)&((y>.78)|(abs(x)>.78)))
    u,v=x[vault],y[vault]
    d=np.where(abs(u)<v,abs(u),1.88-v)
    water=np.flatnonzero((y<-.78)&(z>-.79))
    w=np.where(abs(x[water])<z[water],abs(x[water]),1.88-z[water])
    ribs=np.flatnonzero((y>.78)&(abs(x)>.78)&(z<=.78))
    posts=np.flatnonzero(cube.posts&(z<0))
    return dict(h=Hero("voice",326,1020),score=Score(),vault=vault,u=u,d=d,water=water,w=w,
                ribs=ribs,z=z[ribs],posts=posts,y=y[posts],side=x[posts],
                imprint=[],drops=[],t=0.,row=0.,kick=8.,voice=8.,gate=99.,turn=1,
                mode=0,start=0,call=1,tune=.5,tilt=0.,low=.0)


def paint(rgb,i,col,p):
    j=np.flatnonzero(p>.01)
    rgb[i[j]]+=col*p[j,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(imprint=[],drops=[],gate=99.,kick=8.,voice=8.,h=Hero("voice",326,1020),start=0)
    h=a["h"]
    s=a["score"].follow(f,h)
    e,db=s.ear,f.dt/s.span
    a["t"]+=db
    a["gate"]+=db
    a["voice"]+=db
    a["kick"]+=db
    if s.drop or f.pad["gate"].pressed:
        n=s.drops
        if s.drop and f.track and f.track.phrase:
            pp=f.track.phrases
            n=sum(p.kind=="chorus" and (j==0 or pp[j-1].kind!="chorus")
                  for j,p in enumerate(pp) if p.time<=(f.track.elapsed or 0)+.4*s.span)
        a.update(gate=0.,start=e.beats,mode=(max(1,n)-1)%3)
    age=a["gate"]
    burst=min(1.,max(0.,(11-age)/3))
    day=max(burst,min(1.,max(0.,(s.storm-.42)*2.6)))
    go=max(s.drive,burst)
    beat=e.beats-a["start"]
    act=(beat//32+a["mode"])%3
    swap=beat//8%2
    tandem=beat//16%2
    t=a["t"]
    a["low"]+=(e.rumble-a["low"])*(1-np.exp(-db/.14))
    low=a["low"]
    a["row"]+=db*(.10+.21*go+.32*low)*f.knob["current"]
    run=a["row"]
    if h.note or f.pad["whistle"].pressed:
        a.update(voice=0.,tune=h.pitch,call=-a["call"])
    song=max(h.level*.84,np.exp(-a["voice"]/.47),float(f.pad["whistle"].held))
    a["tilt"]+=(a["call"]*.49*a["tune"]-a["tilt"])*(1-np.exp(-db/.22))
    if e.kick or s.drop:
        a["kick"]=0.
        a["turn"]*=-1
        high=(beat%4<2)^bool(swap)
        for side in ([-1,1] if day>.5 and tandem else [a["turn"]]):
            a["imprint"].append([0.,side,1.36+.40*high+.25*(side>0)*tandem])
    if e.snap:
        a["drops"].append([0.,a["turn"]])
    i,d,u=a["vault"],a["d"],a["u"]
    # A low vaulted roof. The lamp catches one wet rim on each brick.
    joint=(d*2.56+.29*np.sign(u)+.42*run)%1
    brick=(joint<.58)*(d<1.04+.37*go)
    shade=.62+.38*np.cos(4*d-2*t)
    paint(rgb,i,c["brick"],brick*(.31+.48*go)*shade*(1-.92*day))
    paint(rgb,i,c["boot"],brick*(joint<.17)*(.28+.4*e.air)*(1-day))
    # The outline of the exit runs from the pinhole to the two feet.
    # Turn inside out, then split into a train of green arches.
    if day>.03:
        if age<2:
            path=(d if act==0 else abs(d-1.52)*1.9 if act==1 else 2.9-d)
            travel=age*1.65
            light=np.clip((travel+.67-path)*5,0,1)
            lip=np.abs(path-travel-.36)<.22
        else:
            path=(d if act==0 else d*np.sign(u) if act==1 else abs(d-1.52))
            travel=run*(1 if not swap else -1)
            q=(path*.64-travel*.64)%1
            light=(q<.40+.15*low)
            lip=q<.112
        paint(rgb,i,c["sky"],light*day*(.6+.33*burst))
        paint(rgb,i,c["sun"],lip*day)
        # Daylight overtakes the boat on the overhead rails.
        z=a["z"]
        wave=(z*.91-run)%1
        paint(rgb,a["ribs"],c["sky"],(wave<.34+.21*burst)*day*.79)
        paint(rgb,a["ribs"],c["sun"],(wave<.11)*day*(.64+.3*e.air))
    else:
        z=a["z"]
        paint(rgb,a["ribs"],c["brick"],((z*2-run)%1<.28)*(.28+.54*go))
    # Snare shakes loose water, falling faster as it gets lower.
    for drip in a["drops"]:
        drip[0]+=db
        p,side=drip
        drop=d-.65-2.26*p*p
        hit=(u*side>0)|(day>.6)
        paint(rgb,i,c["sun"],hit*(abs(drop)<.145+.16*p)*(.54+.39*go))
    a["drops"]=[q for q in a["drops"] if q[0]<1.08]
    # Sole, separation, heel. Each foot pushes the masonry backwards.
    for mark in a["imprint"][-6:]:
        mark[0]+=db
        p,side,at=mark
        reach=at+f.knob["stride"]*(.59*p-.31*min(1.,p*4))
        delta=d-reach
        sole=((delta>-.31)&(delta<.07))|((delta>.18)&(delta<.36))
        foot=sole&(u*side>0)
        fade=min(1.,max(0.,(2.36-p)/1.8))
        border=(abs(delta-.02)<.43)&(u*side>0)
        rgb[i[border]]*=1-.98*fade
        paint(rgb,i,c["boot"],foot*fade*(.64+.42*go))
        paint(rgb,i,c["lamp"],foot*(delta<-.20)*fade)
        if p<1.85:
            echo=1.8-a["y"]-reach+.32
            paint(rgb,a["posts"],c["brick"],(abs(echo)<.32)*(a["side"]*side>0)*fade*go)
    a["imprint"]=[q for q in a["imprint"][-6:] if q[0]<2.36]
    # The bass draws a widening wake on both sides of the bow.
    j,w=a["water"],a["w"]
    wake=(1.42*w-run*1.6+.09*np.sin(11*w-t))%1
    paint(rgb,j,c["weed"],(wake<.20+.37*low)*(.47+.48*go))
    paint(rgb,j,c["sky"],(wake<.11+.14*low)*(.23+.61*day+.26*low))
    splash=abs(w-2.72*a["kick"])<.31
    paint(rgb,j,c["sun"],splash*(.26+.58*go))
    rgb*=s.light*(.21+.79*max(0.,min(1.,s.togo/8)))
    # Each vocal attack swings the lamp on its hook and throws a
    # reflection onto the facing keystone, long before we reach daylight.
    x=f.cube.xyz[j,0]/1.3
    glass=abs(x-a["tilt"]-.07*np.sin(t*1.55))
    bright=s.hero_light
    paint(rgb,j,c["boot"],(glass<.17+.17*song)*.85*bright)
    paint(rgb,j,c["lamp"],(glass<.068+.11*song)*(.63+.49*song)*bright)
    beam=abs(u+a["tilt"])
    paint(rgb,i,c["boot"],(d<.82)*(d>.13)*(beam<.06+.25*song)*(.35+.68*song)*bright)
    paint(rgb,i,c["sun"],(d<.049+.27*burst)*bright)
    rgb*=min(1.,.17+3*f.energy)
