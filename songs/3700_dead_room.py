"""The dead room. Wedges of crimson acoustic foam eat the test notes one by
one. Each kick closes the floor, the bass compresses the side walls and
the clap knocks the ceiling loose. In a break a single beam tests the dark.
At overload the wedges turn inside out and throw a white-red pulse back.
The returns split into pairs, then four, and then fold across the diagonal.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"LRAD","artist":"Minilab","bpm":127.0,"seconds":480}
SWATCHES = {"felt":"#ab0015", "cone":"#ff1406", "ping":"#ffd4c6"}
KNOBS = {"pitch":Knob(1.,.65,1.6), "compression":Knob(1.,.25,1.7)}
PADS = {"return":Pad("fire","ping"), "invert":Pad("toggle","cone")}


def setup(cube):
    x,y,z=(cube.xyz/1.30).astype(np.float32).T
    # Unfold the lining on the crowd side. Each wall is two units long.
    wall=abs(x)>abs(y)
    pos=np.where(wall,np.where(x>0,3-y,7+y),np.where(y>0,1+x,5-x))
    face=np.flatnonzero(z>.74)
    side=np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    behind=np.flatnonzero((z<-.74)&cube.posts)
    return dict(hero=Hero("lead",277,515), score=Score(), bass=Hero("bass",48,190),
                i=face, d=pos[face], wall=wall[face], x=x[face], y=y[face],
                depth=np.clip((1.01-z[face])*6,0,1), corner=cube.corners[face],
                side=side, z=z[side], sign=np.sign(x[side]*y[side]),
                back=behind, rear=y[behind], due=False, test=0, last=.5, note=99.,
                clock=0., kick=9., clap=9., aim=1., beam=1.,  load=0.,
                step=0, travel=0., start=0, bounce=99., order=0, clapdir=1)


def emit(rgb, i, ink, light):
    j=np.flatnonzero(light>.009)
    rgb[i[j]]+=ink*light[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",277,515),bass=Hero("bass",48,190),last=.5,note=99.,
                 due=False,clock=0.,kick=9.,clap=9.,aim=1.,beam=1.,load=0.,step=0,
                 travel=0.,start=0,bounce=99.,order=0,test=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    sub=v["bass"].hear(f.audio,e,f.dt,s.span)
    for key in ("clock","kick","clap","note","bounce"):
        v[key]+=b
    # A chorus can open with just the upper part of the sound. Catch
    # the phrase boundary even when the sub waits until the next kick.
    entrance=bool(v["due"] and f.track and f.track.phrase and
                  f.track.phrase.kind=="chorus" and f.energy>.09)
    v["due"]=s.togo<1.5
    land=(entrance or s.drop) and v["bounce"]>2
    if e.kick or land:
        v["kick"]=0.
    if e.snap:
        v.update(clap=0.,clapdir=-v["clapdir"])
    if land or f.pad["return"].pressed:
        v.update(bounce=0.,start=e.beats,order=s.drops)
        if land and f.track and f.track.phrase:
            v["order"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    t,k,q,r=v["clock"],v["kick"],v["clap"],v["bounce"]
    over=np.clip((11-r)*.5,0.,1.)
    n=e.beats-v["start"]
    mode=(n//32+max(0,v["order"]-1))%5
    reverse=n//8%2
    duplex=n//16%2
    invert=(r<16) != f.pad["invert"].active
    drive=max(s.drive,over)
    ready=np.clip(s.togo/9,.0,1.)
    amp=(.26+.53*drive+.28*over)*(.21+.79*ready)
    # Sub transients index the absorbers. A differently pitched note tests
    # another wall, and repeats return along the opposite side of the room.
    if sub.note:
        v["step"]+=(-1 if reverse else 1)*(.38+.47*sub.pitch)
    if h.note or (h.on and abs(h.pitch-v["last"])>.15 and v["note"]>.26) or land:
        v["test"]+=1
        port=(0,2,1,3) if mode%2==0 else (1,0,3,2)
        v.update(aim=2*port[v["test"]%4]+.41+1.18*h.pitch,last=h.pitch,note=0.)
    v["load"]+=(sub.level-v["load"])*(1-np.exp(-b/.096))
    v["travel"]+=(v["step"]-v["travel"])*(1-np.exp(-b/.115))
    v["beam"]+=((v["aim"]-v["beam"]+4)%8-4)*(1-np.exp(-b/.06))
    low=v["load"]
    i,d,x,y,wall=v["i"],v["d"],v["x"],v["y"],v["wall"]
    # Foam is thickest on the inner strips. The strips on the outer
    # skin see only a sharp tip. Invert swaps the tip and the trough.
    u=np.where(wall,y,x)
    crush=f.knob["compression"]*(.22*low+.16*e.thump)
    if mode==0:
        coord=u*np.where(wall,np.sign(x),1.)
    elif mode==1:
        coord=abs(u)-.36
    elif mode==2:
        coord=u+np.sign(x*y)*.18*np.sin(t*1.57)
    elif mode==3:
        coord=d-4
    else:
        coord=abs(x+y)-.82
    freq=(1.52+.52*duplex+crush)*f.knob["pitch"]
    fold=coord*freq+v["travel"]*.43+.15*np.sin(t*.72)
    if invert:
        fold+=.5
    gap=abs(fold-np.rint(fold))
    cut=.071+.16*(1-v["depth"] if invert else v["depth"])+.038*low
    wedge=(gap<cut)&(~v["corner"])
    active=np.where(wall,1.,.77)
    if s.calm>5 and r>16:
        active*=np.where(wall,.25,1.)
    emit(rgb,i,c["cone"] if invert else c["felt"],wedge*amp*active)
    emit(rgb,i,c["cone"],(gap<.066)*amp*(.28+.6*low))
    # Kick closes the anechoic floor hard towards the centre. A clap
    # shears the roof in one stroke and exposes the misaligned corner.
    piston=abs(x) if not reverse else .84-abs(x)
    strike=abs(piston-.79+min(.84,1.48*k))
    emit(rgb,i,c["cone"],(strike<.27)*(y<-.75)*amp*min(1.,max(0.,(1-k)*3)))
    cutx=x*v["clapdir"] if not duplex else 2*abs(x)-1
    shear=abs(cutx+.82-2.18*q)
    emit(rgb,i,c["ping"],(shear<.34)*(y>.74)*amp*.83)
    # Ragged bass block travels through the pair of side returns. Offbeat
    # hats chip little gaps out of the forward edge of the block.
    j,z=v["side"],v["z"]
    slot=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat=max(0.,1-abs(slot-.51)*5)*min(1.,2.5*e.air)
    tip=.17+.41*np.sin(v["travel"]+v["sign"]*(1.36+.75*reverse))
    zed=z-tip
    panel=(zed<.05)&(zed>-.11-.36*low)
    emit(rgb,j,c["cone"],panel*amp*(.39+.48*low))
    emit(rgb,j,c["ping"],(abs(zed-.14)<.09)*hat*amp)
    if r<1:
        # Impact at the four joints, before the first reflection.
        emit(rgb,i,c["ping"],v["corner"]*np.exp(-r/.38)*.88)
    if over:
        # The sound returns to the source in pulses, front to back.
        end=abs(v["rear"]-.67*np.cos(np.pi*r))
        emit(rgb,v["back"],c["cone"],(end<.35)*.76*over)
        emit(rgb,j,c["cone"],(abs(z-.66*np.cos(3.14*r))<.26)*over)
    rgb*=max(s.light,over)
    # Tone and its reflection. The lossy lining used to swallow it.
    # After overload the reflected spot grows until it can split again.
    copies=(1,2,4,2,4)[mode] if drive>.45 else 1
    if over:
        copies=max(2,copies)
    period=8./copies
    head=v["beam"]+(.82*min(1.,v["note"]*2) if invert else 0.)
    distance=abs((d-head+period*.5)%period-period*.5)
    pulse=max(h.level,np.exp(-v["note"]/.46))
    edge=(.23+.224*pulse+.33*over)/(copies**.55)
    test=max(s.hero_light,over)*(.33+.67*ready)*(.63+.44*pulse)
    emit(rgb,i,c["cone"],(distance<edge*1.5)*test)
    emit(rgb,i,c["ping"],(distance<edge*.69)*test)
    rgb*=min(1.,.16+3.6*f.energy)
