"""Killing the Light. Four black barn doors close one click at a time
on a straw followspot. The singer finds the last open slit. After the pinch
each snare throws a single flap wide. Two opposing doors fight at the
next drop, then the lamp comes apart like a four-bladed folding fan."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Killing the Light - June Miller Remix", "artist": "Black Sun Empire, Inne Eysermans, June Miller", "bpm": 172.0, "seconds": 280}
SWATCHES = {"filament":"#fff4bc","straw":"#ffce60","burn":"#8224ff","glass":"#ccacff","iris":"#4312ec"}
KNOBS = {"shutter":Knob(1,.45,1.33),"throw":Knob(1,.3,1.7)}
PADS = {"flap":Pad("fire","filament"),"crosslight":Pad("toggle","burn")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    ax,ay=abs(x),abs(y)
    side=cube.rails & (abs(z)<ax)
    face=(z>0)&~side
    i=np.flatnonzero(face)
    j=np.flatnonzero(side)
    k=np.flatnonzero(~face&~side)
    # Top, right, bottom, left. Split the hinge diagonally at each corner.
    order=np.where(ax>ay,np.where(x>0,1,3),np.where(y>0,0,2))
    along=np.choose(order,[x,-y,-x,y])
    out=np.maximum(ax,ay)
    return dict(score=Score(),hero=Hero("voice",300,990),i=i,j=j,k=k,
                door=order[i],u=along[i],outer=out[i]>.94,lip=(z[i]>.94),
                d=(1-z[j])*.5,beam=((x[j]>0).astype(int)+(y[j]<0)*2),
                mirror=order[k],ref=along[k],t=0.,start=0,show=0,
                click=0,flap=0,slam=9.,kick=9.,song=9.,pitch=.5,voice=0,
                doors=np.ones(4),bass=0.)


def put(rgb,i,col,a):
    j=np.flatnonzero(a>.015)
    rgb[i[j]]+=col*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,990),click=0,flap=0,start=0,show=0,t=0.,slam=9.,kick=9.,song=9.)
        v["doors"][:]=1
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,show=s.drops,click=0,flap=0)
        if f.track and f.track.phrase:
            v["show"]=sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                          for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    n=e.beats-v["start"]
    v["t"]+=b
    t=v["t"]
    v["song"]+=b
    v["slam"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["bass"]+=(min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.15))
    low=v["bass"]
    big=max(0.,min(1.,(12-s.since)/4))
    go=max(s.drive,big)
    broken=s.drops>0 and (big or s.drive>.45 and s.storm>.42)
    version=(v["show"]-1+s.scene)%3
    if e.snap or s.drop or f.pad["flap"].pressed:
        v["click"]+=1
        v["slam"]=0.
        v["flap"]=(v["flap"]+(1 if n//8%2==0 else -1))%4
    jolt=np.exp(-v["slam"]/.6)
    flap=v["flap"]
    pinch=max(0.,min(1.,1-s.togo/16))
    # Aperture measured in half-edges. The top and bottom shut first.
    if not broken:
        order=(0,2,3,1) if n//16%2==0 else (1,3,2,0)
        count=v["click"]%24
        close=np.clip((count-np.array(order)*4)/8,0,1)
        target=(1-.86*close)*(1-.9*pinch)
        if s.drops:
            target=.26*target+.16
        target[flap]+=jolt*.24
    else:
        phase=(np.arange(4)-flap)%4
        if version==0:
            target=np.array([1.04,.12,.36,.16])[phase]
        elif version==1:
            target=np.array([.93,.09,.86,.07])[phase]
        else:
            target=np.array([.96,.65,.32,.13])[phase]
        target=target*(.77+.25*low+.14*jolt)
    if f.pad["crosslight"].active:
        target[(flap+2)%4]=1.
    if f.pad["flap"].pressed:
        target[flap]=1.2
    if s.drop:
        v["doors"][:]=target
    v["doors"]+=(target-v["doors"])*(1-np.exp(-b/.18))
    widths=np.clip(v["doors"]*f.knob["shutter"],.05,1.1)
    if h.note:
        # Repeated notes trade between the two largest openings.
        best=widths.copy()
        best[v["voice"]]*=.37
        v.update(voice=int(best.argmax()),pitch=h.pitch,song=0.)
    if widths[v["voice"]]<.24 and max(widths)>.4:
        v["voice"]=int(widths.argmax())
    i,j,k=v["i"],v["j"],v["k"]
    u,door=v["u"],v["door"]
    w=widths[door]
    hinge=np.where(door%2==0,1.,-1.)*(-1 if n//8%2 else 1)
    centre=hinge*(1-w)*(.65*np.sin(.56*t) if not broken else .85)
    # Black metal eats into the beam. Violet is the narrow burnt edge.
    fan=broken and version==2
    if fan:
        # Three parallel cuts, their spacing opening with the sub.
        centre=(door%2*2-1)*.2*np.cos(1.45*t)
        edge=abs(u-centre)
        spread=.35+.26*low
        dist=np.minimum(edge,abs(edge-spread))-(.045+.16*w)
    else:
        dist=abs(u-centre)-w
    rim=(abs(dist)<(.054 if fan else .078+.068*low))
    outer=v["outer"]
    glass=(dist<-.035)&(outer|v["lip"])
    hot=(door==flap)
    if broken:
        glass &= (hot|outer)
    power=.36+.18*go+.17*big
    put(rgb,i,c["straw"],glass*(power+.19*jolt*hot))
    put(rgb,i,c["burn"],rim*(.65+.4*go))
    put(rgb,i,c["iris"],(dist<-.08)*~outer*(.23+.43*low)*go)
    # Kick forces both lower hinges up. Bass widens the spill in the
    # depth of the housing, the snare drives a blade out of one corner.
    drive=v["kick"]
    raised=np.where(door==1,-u,u)
    lift=abs(raised+.92-2.64*drive)
    put(rgb,i,c["burn"],(door%2==1)*(lift<.33)*(1-.45*outer)*(.48+.65*go))
    d,beam=v["d"],v["beam"]
    pair=beam%2==(n//8)%2
    reach=f.knob["throw"]*(.08+.38*low+.14*big)
    put(rgb,j,c["iris"],(d<reach)*pair*(.38+.51*go))
    put(rgb,j,c["burn"],(abs(d-reach)<.089)*(~pair)*(.33+.64*go))
    sweep=abs(d-v["slam"]*1.6)
    put(rgb,j,c["glass"],(sweep<.19)*(beam==flap)*(.54+.38*go))
    if broken:
        reflected=(v["mirror"]-flap)%4
        blade=abs(v["ref"]-.56*np.sin(t*1.6))<.42
        put(rgb,k,c["burn"],blade*((reflected==2)|((reflected==0)&(big>.5)))*(.62+.36*big))
        put(rgb,i,c["filament"],hot*(dist<-.16)*v["lip"]*(.44+.39*jolt))
    rgb*=s.light*(1-.86*pinch)
    # Singer rides the last straw line. Pitch places the white blade in
    # its slit and every new syllable strikes a second, shorter glint.
    note=max(h.level,np.exp(-v["song"]/.48))
    which=door==v["voice"]
    line=abs(u-centre-(v["pitch"]-.5)*1.36*w)
    if fan:
        line=abs(u-centre-round(2*v["pitch"]-1)*spread)
    voice=(line<.14+.34*note)&which&(dist<.02)
    rgb[i[voice]]*=.1
    put(rgb,i,c["filament"],voice*(.68+.55*note)*s.hero_light)
    put(rgb,i,c["glass"],(door==(v["voice"]+2)%4)*(line<.27)*(dist<0)*np.exp(-v["song"]/.42)*s.hero_light)
    rgb*=min(1.,.24+3*f.energy)
