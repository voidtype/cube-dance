"""Luminary. A night cactus hooks over the left post and trembles at the
end of its stem. The lead lights a filament inside the bud. Kick pushes sap
up its ribs, bass flexes the spines, snare flicks pollen out of the throat.
At the drop three whorls of ivory petals peel apart into indigo darkness.
The next time two opposing flowers reach for each other across the front.
The lamps go out and the old petals hang down, blushing pink."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Luminary", "artist": "KOAN Sound", "bpm": 170.0, "seconds": 304}
SWATCHES = {"night":"#3511dc", "rib":"#31965b", "sap":"#abef70",
            "ivory":"#fff9e9","lamp":"#ffbd37","blush":"#ff458b"}
KNOBS = {"Petals": Knob(1.,.55,1.45), "Pollen": Knob(1.,.25,1.8)}
PADS = {"Flower": Pad("fire","ivory"), "Wilt": Pad("hold","blush")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz.astype('f')/1.3).T
    shoots=[]
    for j in (3,5,7,1):
        # Three arms of a flower. Separate runs unfurl at different rates.
        d=g.gaps[:,j].astype('f')
        i=np.flatnonzero(d<.81)
        axis=np.argmax(abs(cube.xyz[i]-cube.corner_xyz[j]),axis=1)
        layer=(g.run[i]+axis)%3
        shoots.append((i,d[i],layer,axis,g.grain[i]))
    p=np.flatnonzero(cube.posts)
    r=np.flatnonzero(cube.rails)
    return dict(layers=np.arange(3,dtype='f'),corners=np.arange(8,dtype='f'),hero=Hero("lead",313,690),score=Score(),shoots=shoots,
                p=p,up=(y[p]+1)*.5,left=x[p]<0,front=z[p]>0,skin=g.lane[p].astype('f'),
                r=r,arm=g.arm[r].astype('f'),near=g.near[r],spark=g.grain[r],
                t=0., pulse=8., flick=8., note=9., tone=.5, low=0.,sway=0.,
                count=0, root=0, season=0, bloom=0., age=900., manual=0.)


def paint(rgb,i,col,a):
    j=np.flatnonzero(a>.015)
    if len(j):
        dest=i[j]
        value=a[j].astype('f',copy=False)
        for channel in range(3):
            rgb[dest,channel]+=value*col[channel]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",313,690), pulse=9.,flick=8.,note=9.,root=0,
                 bloom=0.,season=0,age=900.,manual=0.,low=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    v["age"]+=b
    v["manual"]=max(0.,v["manual"]-b)
    if s.drop or f.pad["Flower"].pressed:
        v.update(age=0.,root=e.beats,season=max(1,s.drops))
        if f.track and f.track.phrase:
            seq=f.track.phrases
            v["season"]=max(v["season"],sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                            for i,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.12))
        if f.pad["Flower"].pressed:
            v["manual"]=16.
    n=e.beats-v["root"]
    second=v["season"]>=2
    age=v["age"]
    burst=min(1.,max(0.,(12-age)/3))
    full=max(burst,s.drive)
    closing=bool(f.track and f.track.phrase and f.track.phrase.kind=="outro")
    wilt=f.pad["Wilt"].held or closing
    flower=(v["season"] and s.storm>.64 and s.calm<6) or burst or v["manual"]
    target=1. if flower and not wilt else 0.
    v["bloom"]+=(target-v["bloom"])*(1-np.exp(-b/(.23 if target else 3.)))
    bloom=v["bloom"]
    v["pulse"]=0. if e.kick or s.drop else v["pulse"]+b
    v["flick"]=0. if e.snap else v["flick"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.16))
    low=v["low"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["tone"])>.19 and v["note"]>.27):
        v.update(note=0.,tone=h.pitch,count=v["count"]+1)
    tone=v["tone"]
    flare=max(h.level*.76,np.exp(-v["note"]/.48))
    v["sway"]+=b*(.24+.61*low)
    # Sap climbs in waves. Keep the left stalk alive even in the break,
    # then unfold its opposite as a second bud swells on the lower rail.
    i,y=v["p"],v["up"]
    fold=(n//16%2==1)
    rear=~v["front"]
    other=~v["left"]
    start=min(1.,.33+s.opened/42) if not v["season"] else 1.
    power=np.where(other,.12+.60*full,1.)*np.where(rear,.17*full,1.)
    power=power.astype('f')*start
    u=np.where(other & (fold or not second),1-y,y)
    spine=(5+n//8%3)*u+.08*np.sin(3*v["sway"]+v["skin"]*4)
    thorn=(abs(spine-np.rint(spine))<.078+.11*low)
    stem=(v["skin"]<.38) & (u<.93-.23*wilt)
    paint(rgb,i,c["rib"],np.maximum(stem*.83,thorn*(.45+.60*low))*power*(1-.52*bloom))
    rise=v["pulse"]*1.43
    if n//8%2:
        rise=.5+.5*rise
        u=.5+abs(u-.5)
    d=u-rise+.08
    paint(rgb,i,c["sap"],np.clip((.185-abs(d))*10,0,1)*power*(.32+.82*full))
    # Indigo shadows between the spines lengthen with the sub. A snare
    # runs from the corners to the centres through the gaps.
    i,r,j=v["r"],v["arm"],v["near"]
    tooth=r*(2.1+.6*(s.scene%3))+.28*np.sin(v["sway"]+1.6*v["corners"])[j]
    teeth=abs(tooth-np.rint(tooth))<.070+.089*low
    shade=np.where(j%2,1.,.31).astype('f')*(1-.73*bloom)
    paint(rgb,i,c["night"],teeth*shade*(.38+.44*full+.21*low))
    snap=v["flick"]
    if snap<1.25:
        plume=abs(r-1.18*snap)<.107+.069*low
        paint(rgb,i,c["blush"],plume*(j%2)*full*max(0.,1-snap*.74))
    # Each flower opens from a tight shivering bud into three curling
    # layers. In the second flowering the top pair trade places with
    # the bottom pair, keeping a diagonal open at every handover.
    act=s.scene%3
    order=(2,3) if second else (0,1)
    if act==1 or fold:
        order=order[::-1]
    if act==2 and n//8%2:
        order=(3,2) if second else (1,0)
    for rank,k in enumerate(order):
        i,d,layer,axis,grain=v["shoots"][k]
        strength=1.
        if rank:
            strength=max(.42*full,bloom*(1. if second else .68))
            if not second and age<4:
                strength*=min(1.,age/4)
            if strength<.12:
                continue
        # The two buds exchange the lead. At the opening all
        # three layers spring back in succession and overshoot the rim.
        delay=rank*(.09 if second else 2.8)
        a=np.maximum(0.,age-delay-.32*v["layers"])
        unfold=(1-np.exp(-a*3.7))*(1+.31*np.sin(4*a)*np.exp(-a))
        breathe=.076*np.sin(v["sway"]+1.8*v["layers"]+rank*1.5)[axis]
        reach=(.35+.13*low+.095*burst+.085*e.thump+breathe-.085*v["layers"][layer])
        if act==2 and not burst:
            reach*=.64+.36*(axis==(v["count"]+rank)%3)
        shiver=.016*np.sin(17*t+v["layers"]*2)[layer]*flare
        tip=.134+shiver+unfold[layer]*bloom*reach*f.knob["Petals"]
        if wilt:
            tip=.12+.17*(axis==1)
        width=.038+.036*bloom+.035*burst
        petal=np.clip((width-abs(d-tip))*40,0,1)
        vein=(d<tip)*(d>.135)*(layer==0)*bloom
        tint=c["blush"] if wilt else c["ivory"] if bloom>.4 else c["rib"]
        paint(rgb,i,tint,(petal+.32*vein)*strength*(.5+.44*bloom+.19*e.crack))
        # A bright stamen chooses one arm for each note. It extends past
        # the white petals on sustained high notes.
        pick=axis==((v["count"]+rank)%3)
        point=.13+(.18+.31*tone)*flare
        thread=pick*(d<point)*(d>.08)
        lamp=np.clip((.105+.086*flare+.025*burst-d)*30,0,1)
        light=np.maximum(lamp*(.34+.63*flare+.31*burst),thread*flare)
        paint(rgb,i,c["lamp"],light*strength*(.46 if wilt else 1.))
        paint(rgb,i,c["ivory"],pick*(abs(d-point)<.05)*flare*strength)
        if snap<1.55:
            fleck=(grain>.79)*(abs(d-.11-.51*snap)<.14*f.knob["Pollen"])
            paint(rgb,i,c["lamp"],fleck*strength*full*(1-snap*.55))
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*min(1.,.13+3*f.energy)
