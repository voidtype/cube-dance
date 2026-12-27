"""Endorphins. A bent chain of rose and mandarin beads tries one teal
receptor after another, turning over on each syllable. The bass flexes the
jaws and the break knocks the molecule loose until it fits. On the drop
a swarm plugs the sockets from the floor up and warmth spills into the roof.
The second rush comes from both ends, with two chains spinning on opposite sides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Endorphins (Ft. Alex Clare) (Sub Focus vs Fred V & Grafix Remix)", "artist": "Sub Focus", "bpm": 174.0, "seconds": 199}
SWATCHES = {"teal":"#008e91", "aqua":"#02f8ce", "rose":"#ff0051",
            "mandarin":"#ff6100", "heat":"#ffb271", "pin":"#ffedef"}
KNOBS = {"bond":Knob(1.,.64,1.52), "affinity":Knob(1.,.48,1.62)}
PADS = {"bind":Pad("fire","heat"), "split":Pad("hold","rose")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    p=np.flatnonzero(cube.posts)
    face=np.flatnonzero((z>.775)&(cube.posts|cube.corners|(abs(x)<.82)))
    # Arc length on the face, starting at the upper left. The three beads
    # rotate through different depths on the three strands of each truss.
    path=np.where(cube.posts,np.where(x>0,3-y,7+y),np.where(y>0,1+x,5-x))
    path=np.where(cube.corners,np.where(y>0,1+np.sign(x),5-np.sign(x)),path)
    lane=np.where(cube.posts,abs(x),abs(y))
    tilt=((lane[face]-.92)*.9+(z[face]-.91)*.73).astype('f')
    index=np.clip(np.rint(y[p]/.55),-1,1)
    front=z[p]>0
    return dict(score=Score(),hero=Hero("voice",370,1110),x=x,y=y,z=z,p=p,face=face,
                path=path[face],tilt=tilt,rail=np.where(abs(x)<abs(z),x,z),
                depth=np.where(z>.76,1.,.41).astype('f'),
                top=np.flatnonzero(~cube.posts&(y>0)&(z>-.44)),
                base=np.flatnonzero(~cube.posts&(y<0)&(z>-.35)),
                index=index,offset=y[p]-.55*index,front=front,
                places=np.array([2.45,3.,3.55,6.45,7.,7.55]),
                grains=cube.rng.random(cube.n).astype('f'),angle=0.,t=0.,age=9.,
                foot=9.,snap=9.,bass=0.,pos=1.,from_pos=1.,to=1.,duration=3.,
                flight=4.,notes=0,spin=0.,side=-1,release=99.,bound=9.,site=0,locked=0,act=0)


def add(rgb,i,shade,amount):
    j=np.flatnonzero(amount>.008)
    rgb[i[j]]+=shade*amount[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",370,1110),angle=0.,t=0.,age=9.,foot=9.,
                 snap=9.,bass=0.,pos=1.,from_pos=1.,to=1.,duration=3.,
                 flight=4.,notes=0,spin=0.,side=-1,release=99.,bound=9.,site=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for name in ("age","flight","release","bound","t"):
        v[name]+=b
    if s.drop:
        v.update(release=0.,act=s.drops)
        if f.track and f.track.phrase:
            v["act"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    v["foot"]=0. if e.kick or s.drop else v["foot"]+b
    v["snap"]=0. if e.snap or s.drop else v["snap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.2))
    a,k,snap,t,low=v["release"],v["foot"],v["snap"],v["t"],v["bass"]
    rush=min(1.,max(0.,(12-a)/4))
    go=max(s.drive,rush)
    double=(v["act"]>=2 and a<32) or f.pad["split"].held
    scene=s.scene%3
    alive=min(1.,.36+3.7*f.energy)
    # Pitch chooses a pocket. A failed fit turns the chain over and throws
    # it round the nearest corner. On a matching syllable it docks for two beats.
    if h.note:
        v["notes"]+=1
        v["age"]=0.
        v["spin"]+=np.pi
    fwd=v["flight"]/v["duration"]
    if fwd>=1 and (v["bound"]>.78 or s.drop) and (h.note or e.snap or fwd>1.45 or s.drop):
        v["side"]*=-1
        row=int(np.clip(round(2*h.pitch),0,2))
        if v["side"]>0:
            row=2-row
        site=row+(3 if v["side"]<0 else 0)
        delta=(v["places"][site]-v["pos"]+4)%8-4
        if scene==1 and e.beats//8%2:
            delta-=np.sign(delta)*8
        v.update(site=site,flight=0.,from_pos=v["pos"],to=v["pos"]+delta,
                 duration=(3.6-2.03*go)*(.68 if rush else 1.))
        fwd=0.
    u=min(1.,fwd)
    v["pos"]=(v["from_pos"]+(v["to"]-v["from_pos"])*(.5-.5*np.cos(np.pi*u)))%8
    if (fwd<1 and (v["flight"]+b)>=v["duration"] and v["notes"]%4==2) or f.pad["bind"].pressed:
        v["bound"]=0.
        v["locked"]=v["site"]
    v["angle"]+=b*(1.2+1.8*go)+(v["spin"]*(1-np.exp(-b/.26)))
    v["spin"]*=np.exp(-b/.26)
    bind=max(0.,1-v["bound"]/(2*f.knob["affinity"]))
    note=max(np.exp(-v["age"]/.5),h.level*.77)
    # Matched pairs of receptor jaws, each with a black notch. The rear
    # row wakes only under bass pressure. The kick squeezes the bottom pair.
    i=v["p"]
    side=v["x"][i]>0
    idx=v["index"]
    gap=v["offset"]-.045*np.sin(t*1.2+idx*2+side*2.5)
    width=.072+.076*low+.044*e.thump*(idx<0)
    jaw=abs(abs(gap)-width)<.041+.014*go
    near=np.where(v["front"],1.,.43*go*(idx==0)).astype('f')
    flash=abs(idx-(1-v["locked"] if v["locked"]<3 else v["locked"]-4))<.1
    fit=flash&(side==(v["locked"]<3))&v["front"]
    flood=(idx+1)*1.05+.36*(~side)+.32*(~v["front"])
    if double:
        flood=1.6*(1-abs(idx))+.42*(~side)
    hot=np.maximum(fit*bind,np.clip((a+.14-flood)*4,0,1)*rush)
    add(rgb,i,c["teal"],jaw*near*(.62+.31*go)*(1-.95*hot))
    # A brief avalanche, then individually latched orange kernels.
    swarm=(v["grains"][i]+.45*t)%1
    flying=(abs(gap)<.204)&(swarm<.35)&(a<3.7)
    add(rgb,i,c["rose"],flying*near*.82)
    add(rgb,i,c["mandarin"],hot*(abs(gap)<.097)*(v["front"] | (idx!=0))*(.62+.32*note))
    add(rgb,i,c["heat"],hot*jaw*near*.49)
    thrust=abs(v["y"][i]+.91-2.2*k)<.17
    add(rgb,i,c["aqua"],thrust*near*max(0.,1-k)*go)
    if a<11:
        crest=abs(v["y"][i]+1-(a%4)*.76)
        add(rgb,i,c["rose"],(crest<.28)*near*rush*.86)
    # Bass draws lobes together on the bottom struts. Kicks scatter the
    # bonded pairs along the side rails before they snap back into place.
    i=v["base"]
    r=v["rail"][i]
    gap=abs(r)-(.65-.41*low+.12*np.sin(t*.43))
    if scene==2:
        gap=abs(r+.25*np.sin(t*.82))-.45
    sockets=abs(gap)<.123+.045*go
    add(rgb,i,c["teal"],sockets*v["depth"][i]*(.69+.27*go))
    wave=abs(abs(r)-1.56*k)
    add(rgb,i,c["mandarin"],(wave<.25)*max(0.,1-k)*go*v["depth"][i])
    # On a snare, split the pair at the crown and shed the two fragments.
    i=v["top"]
    d=v["rail"][i]
    curl=.29*np.sin(t*.55)*(1 if e.beats//8%2 else -1)
    crack=abs(abs(d-curl)-1.36*snap)
    add(rgb,i,c["rose"],(crack<.22)*go*max(0.,1-snap)*v["depth"][i])
    pore=abs(abs(d+curl)-.56)
    add(rgb,i,c["teal"],(pore<.135)*v["depth"][i]*.76)
    if a<12:
        pulse=abs(abs(d)-1+(a%4-2.05)*.82)
        add(rgb,i,c["mandarin"],(pulse<.41)*rush)
        add(rgb,i,c["heat"],(pulse<.14)*rush)
    rgb*=s.light*min(1.,.19+.105*max(0.,s.togo))*(.76+.19*go+.28*rush)
    # Project a tumbling trimer onto the front rim. The unequal satellites
    # exchange places around a bright nucleus, which swells on the vocal.
    i=v["face"]
    for which in range(2 if double else 1):
        centre=v["pos"] if not which else (v["pos"]+4+.55*np.sin(.8*t))%8
        phase=v["angle"]*(1-2*which)+which*1.4
        rel=(v["path"]-centre+4)%8-4
        dist=rel+v["tilt"]*np.sin(phase)
        reach=f.knob["bond"]*(.38+.13*note)
        left=reach*np.cos(phase)
        right=reach*np.cos(phase+2.36)
        bead=abs(dist)<.138+.105*note
        am=abs(dist-left)<.13
        pink=abs(dist-right)<.096
        line=(dist>min(left,right,0))&(dist<max(left,right,0))
        rgb[i[line|am|pink|bead]]*=.04
        shine=alive*s.hero_light
        add(rgb,i,c["rose"],(line*.21+pink*.71)*shine)
        add(rgb,i,c["mandarin"],am*.92*shine)
        add(rgb,i,c["rose"],bead*shine)
        add(rgb,i,c["pin"],(abs(dist)<.046+.084*note)*shine*(.48+.55*note))
