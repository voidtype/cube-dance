"""Caked. Six blocks of fluorescent pigment packed hard on a bass bin.
The sub bows the slab, each squeal prises another crack apart and the clap
blows a fan of dust through it. At the drop the pieces fly into the roof,
bounce independently and pack themselves together upside down. The next
round fires them alternately from ceiling and floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Caked","artist":"Harvard Bass","bpm":128.0,"seconds":255}
SWATCHES={"pan":"#be002e","rouge":"#ff005a","dust":"#ff57bf","glint":"#ffe1eb"}
KNOBS={"Bounce":Knob(1,.5,1.4),"Cracks":Knob(1,.35,1.65)}
PADS={"Eject":Pad("fire","rouge"),"Invert":Pad("toggle","dust")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    post=np.flatnonzero(cube.posts)
    rim=cube.rails & (abs(x)<abs(z))
    rail=np.flatnonzero(rim)
    depth=np.flatnonzero(cube.rails & ~rim)
    joints=np.flatnonzero(cube.corners)
    # The six pieces are unequal. Each crack stays attached to its piece.
    borders=np.array([-.84,-.61,-.26,-.055,.31,.55,.84],np.float32)
    part=np.clip(np.searchsorted(borders,x[rail])-1,0,5)
    small=(x[rail]-borders[part])/(borders[part+1]-borders[part])
    return dict(hero=Hero("lead",1240,1540),score=Score(),x=x,y=y,z=z,
                post=post,rail=rail,depth=depth,joints=joints,diag=cube.diagonals,
                part=part,small=small,grain=cube.rng.random(cube.n).astype(np.float32),
                lining=np.where(abs(z)>.91,1.,-1.).astype(np.float32),
                clock=0.,age=999.,start=0,hit=9.,slap=9.,tap=9.,side=1,seq=0,
                fault=np.zeros(6,np.float32),note=2,bass=0.,pitch=.45,tilt=0.)


def paint(rgb,i,tone,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]]+=tone*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",1240,1540),age=999.,start=0,hit=9.,slap=9.,
                 tap=9.,side=1,seq=0,bass=0.,tilt=0.,clock=0.)
        v["fault"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    v["age"]+=b
    if s.drop or f.pad["Eject"].pressed:
        v.update(age=0.,start=e.beats,side=1)
        v["fault"][:]=1.
    age=v["age"]
    n=e.beats-v["start"]
    if e.kick or age==0:
        v["hit"]=0.
        v["side"]*=-1
    else:
        v["hit"]+=b
    v["slap"]=0. if e.snap or s.drop else v["slap"]+b
    v["tap"]+=b
    v["fault"]*=np.exp(-b/2.6)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.28 and v["tap"]>.27):
        v["seq"]+=1
        index=int(np.clip(h.pitch*6,0,5))
        if index==v["note"]:
            index=(index+(1 if n//8%2 else 5))%6
        v.update(note=index,tap=0.,pitch=h.pitch)
        v["fault"][index]=1.
    burst=max(0.,min(1.,(13-age)/4))
    go=max(s.drive,burst)
    act=(n//32)%4
    flip=((age>=8 and age<999 and n//16%2==0) or (age>=999 and act==2))
    flip=bool(flip) ^ f.pad["Invert"].active
    sign=-1 if flip else 1
    side=v["side"]
    k,clap=v["hit"],v["slap"]
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.11))
    bass=v["bass"]
    v["tilt"]+=(side*bass-v["tilt"])*(1-np.exp(-b/.22))
    hit=max(0.,1-k/.82)
    # An elastic membrane under the pan displaces the six blocks in
    # opposite directions on inner and outer strips. Bass opens their gaps.
    j=v["rail"]
    x,y,z=v["x"][j],v["y"][j]*sign,v["z"][j]
    front=z>0
    active=y<0
    if age<8:
        active=(y<0) if age<1.06 else (y>0)
    if act==3 and go>.55:
        active=(x*side*y>0)
    part=v["part"]
    crack=v["fault"][part]
    centre=v["small"]-.5-.16*hit*np.sign(x)-.095*v["tilt"]*v["lining"][j]
    seam=abs(centre)
    half=np.clip(.40-(.15*crack+.076*bass)*f.knob["Cracks"],.12,.46)
    solid=seam<half
    power=np.where(front,1.,.11)*(.51+.36*go+.24*burst)
    paint(rgb,j,c["rouge"],solid*active*power)
    paint(rgb,j,c["dust"],(seam<half*.55)*active*power*(.28+.46*hit))
    # The opposite rim catches the spray. The clap throws two fans
    # outwards from the centre, then leaves the grains hanging in the air.
    spread=abs(abs(x)-min(.93,clap*1.34))
    cloud=np.maximum(0.,1-clap/1.14)*(spread<.28)*(v["grain"][j]<.77)
    paint(rgb,j,c["dust"],cloud*~active*power)
    hats=e.air*max(0.,1-abs(f.audio.beat-.5)*4.6)
    paint(rgb,j,c["glint"],(seam<.11)*~active*front*hats*.67)
    # Six chunks in flight. Stagger their launch and cap their first arc
    # at the roof. Each subsequent bounce travels a little less far.
    i=v["post"]
    up=.5+.5*v["y"][i]*sign
    right=v["x"][i]>0
    near=v["z"][i]>0
    lane=v["lining"][i]
    bright=np.where(near,1.,.11+.15*burst)
    fired=age<8
    for piece in range(3):
        leading=right==(side>0)
        if not fired and (piece>0 and go<.38 or piece==2 and age>=999 and act in (0,2)):
            continue
        if fired:
            t=np.maximum(0.,age-.21*piece-.085*right)
            flight=np.minimum(t/1.03,1.)
            rebound=np.maximum(0.,t-1.03)
            height=1-(1-flight)**2-.81*abs(np.sin(rebound*(1.48+.34*piece)))*np.exp(-rebound/3.2)
            origin=up
        else:
            t=np.clip((k-.072*piece)/(.76+.09*piece),0,1)
            lift=4*t*(1-t)
            if n//8%2:
                lift=lift*np.where(leading,1.,.36)
            height=.15+.14*piece+lift*(.19+.25*bass)*go*f.knob["Bounce"]
            if act==1:
                height=.17+.25*piece+.13*v["tilt"]*np.sign(v["x"][i])+.16*lift
            if act==2:
                height=.14+.19*piece+.13*np.sin(v["clock"]*2+piece*2)+.12*lift
            origin=np.where(right,1-up,up) if act==3 else up
        gap=abs(origin-height+.024*lane*side)
        size=(.047+.016*bass+.032*burst)*(.65+.35*go)
        weight=bright*(.38+.45*go+.16*burst)
        paint(rgb,i,c["rouge"],(gap<size)*weight)
        paint(rgb,i,c["dust"],(gap<size*.56)*weight*(.39+.52*hit))
        dust=(gap<size+.09)&(v["grain"][i]>.86)
        paint(rgb,i,c["dust"],dust*weight*(.23+.67*e.crack))
    # Hinges at the corners snap up under the weight. Behind them the
    # speaker surround compresses in two long dark red cushions.
    i=v["joints"]
    active_corner=(v["y"][i]*sign<0) ^ (1.06<age<8)
    active_corner&=v["z"][i]>0
    paint(rgb,i,c["pan"],active_corner*go*(.59+.51*bass))
    paint(rgb,i,c["dust"],(~active_corner & (v["z"][i]>0) & v["diag"][i])*go*(.09+.48*e.crack+.42*burst))
    i=v["depth"]
    depth=v["z"][i]
    cushion=abs(depth-.37*v["tilt"])<.12+.31*bass
    paint(rgb,i,c["pan"],cushion*(v["y"][i]*sign<0)*go*.79)
    paint(rgb,i,c["rouge"],(abs(depth-.83+1.7*k)<.16)*(depth>0)*go*.73)
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/10)))*(1-.2*h.shine)
    # The squeal cuts clear through the cake, and the loose piece
    # strikes the opposite side. Only the freshest cut shows white.
    a=max(np.exp(-v["tap"]/.37),h.level)
    line=(part==v["note"])&front
    # A stripe of bare pan beside the lit fracture keeps the lead visible.
    rgb[j[front & (abs(part-v["note"])==1) & active]]*=1-.86*a
    paint(rgb,j,c["dust"],line*active*s.hero_light*(.36+.55*a))
    paint(rgb,j,c["glint"],line*(seam<.39)*active*s.hero_light*a)
    paint(rgb,j,c["dust"],line*~active*s.hero_light*(.34+.55*a))
    rgb*=min(1.,.22+3*f.energy)
