"""Battle For Middle You. Two folded arms on one padded armrest. The brass
pokes a pale cuff forward and the sub decides how much upholstery it wins.
A clap jerks one elbow upright. In the break the two nod off, still stealing
inches. At the drop both slam down, spring apart and the scarlet cushion
pops out. Then the fight starts up again on the opposite rail."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Battle For Middle You", "artist":"Julio Bashmore", "bpm":125.98, "seconds":368}
SWATCHES = {"left":"#ffab04","right":"#00c5a5","pad":"#ff0923","linen":"#fff0ae","mint":"#abffec"}
KNOBS = {"reach":Knob(1,.55,1.45),"spring":Knob(1,.4,1.5)}
PADS = {"shove":Pad("fire","pad"),"swap":Pad("toggle","right")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Unroll both right angles from the centre of each cushion.
    face=np.flatnonzero(z>.78)
    across=abs(y[face])>abs(x[face])
    left=(x[face]<0).astype(int)
    bend=np.where(across,abs(x[face]),1.)
    arms=[]
    for end in (1,-1):
        dist=np.where(across,np.where(y[face]*end>0,bend,4-bend),2-y[face]*end)
        arms.append(dist.astype(np.float32))
    return dict(score=Score(),hero=Hero("lead",297,517), face=face,arms=arms, left=left,
                edge=across, seam=(z[face]>.92), x=x,y=y,z=z,
                depth=np.flatnonzero(cube.rails & (abs(z)<abs(x))),
                hinges=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                rear=np.flatnonzero(cube.posts & (z<0)), beat=0.,kick=9.,clap=9.,poke=9.,
                slam=99.,lead=0,tone=.4,push=0.,target=0.,low=0.,foot=0,hit=0,stage=0,origin=0)


def dye(rgb,index,tone,a):
    j=np.flatnonzero(a>.008)
    rgb[index[j]]+=a[j,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",297,517),kick=9.,clap=9.,poke=9.,slam=99.,lead=0,push=0.,
                 target=0.,low=0.,foot=0,hit=0,stage=0,origin=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["beat"]+=b
    if s.drop or f.pad["shove"].pressed:
        v.update(slam=0.,stage=v["stage"]+1,origin=e.beats,push=0.,target=0.)
        if s.drop and f.track and f.track.phrase:
            v["stage"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    else:
        v["slam"]+=b
    age,t=v["slam"],v["beat"]
    n=e.beats-v["origin"]
    volley=n//8%2
    end=(n//16+v["stage"])%2
    trick=(s.scene+v["stage"])%3
    big=np.clip((10-age)/2,0,1)
    go=max(big,s.drive)
    polite=not v["stage"] or s.calm>4
    reserve=.53 if polite else 1.
    if polite:
        go*=.63
    v["poke"]+=b
    if h.note or (h.on and abs(h.pitch-v["tone"])>.15 and v["poke"]>.25):
        v.update(poke=0.,tone=h.pitch,lead=1-v["lead"])
    v["kick"]=0 if e.kick or s.drop else v["kick"]+b
    v["clap"]=0 if e.snap else v["clap"]+b
    if e.kick:
        v["foot"]+=1
    if e.snap:
        v["hit"]=1-v["hit"]
    k,a=v["kick"],v["clap"]
    note=max(np.exp(-v["poke"]/.41),h.level*.75)
    # The bass can steal an inch between kicks. A new shove changes
    # the boundary, which then settles just behind the low hit.
    low=max(e.rumble,f.audio.bass)
    if low>v["low"]+.085 or e.kick:
        attacker=(v["foot"]+volley)%2 if trick!=2 else v["lead"]
        v["target"]=(1-2*attacker)*(.08+.35*low)
    v["low"]+=(low-v["low"])*(1-np.exp(-b/.14))
    v["push"]+=(v["target"]-v["push"])*(1-np.exp(-b/.105))
    line=v["push"]*(.45+.55*go)+.13*np.sin(t*.77)*(1-go)
    line+=.13*note*(1-2*v["lead"])*f.knob["reach"]
    line=np.clip(line,-.56,.56)
    # Bow the cushion, then throw both arms back. Later a kick picks
    # just one elbow up while its neighbour slides onto the bare seat.
    bounce=0.
    if age<8:
        phase=age%(2 if v["stage"] in (2,4) else 4)
        bounce=np.sin(np.pi*np.clip((phase-.28)/1.78,0,1))**2
    elif go>.4:
        bounce=.32*e.thump if trick==0 else .16*e.crack
    bounce*=f.knob["spring"]
    swap=f.pad["swap"].active
    colours=[c["left"],c["right"]]
    cuffs=[c["linen"],c["mint"]]
    if swap:
        colours.reverse()
        cuffs.reverse()
    i=v["face"]
    dist=v["arms"][end]
    left=v["left"]
    # A continuous signed ruler across the two arms. A winner can
    # travel over the centre line onto the other side.
    ruler=dist*(1-2*left)
    quiet=np.clip(s.calm/6,0,1)*(1-big)
    flash=[]
    for j,sign in enumerate((-1,1)):
        jab=note*(j==v["lead"])
        flinch=(j==v["hit"])*max(0,1-a/.72)
        snore=.27*quiet*(1+np.sin(.47*t+j*2.7))
        pad=.10+.08*quiet
        gap=pad+snore+.46*flinch+.93*bounce
        if age<.28:
            gap=.035
        point=line+sign*max(.025,gap-.16*jab*f.knob["reach"])
        back=(ruler-point)*sign
        length=1.06+.48*go+.37*big+.34*jab+.31*e.thump+.22*low
        if polite:
            length=.84+.22*low+.28*jab+.20*e.thump+.12*volley
        sleeve=(back>.235)&(back<length)
        # Two seams on the sleeve and a broad bright cuff with a black buttonhole.
        fold=(abs(back-.52)<.055)|(abs(back-.73)<.032)
        cloth=sleeve & ~fold
        shade=(.52+.26*go+.20*big+.14*e.thump)*np.where(v["seam"],1.,.64)
        dye(rgb,i,colours[j],cloth*shade)
        cuff=(back>=0)&(back<.20+.13*jab)&~((back>.07)&(back<.12)&v["seam"])
        flash.append((cuff,jab))
        # The recoil is caught on the opposite rail as two fists.
        d=v["arms"][1-end]
        hand=(left==1-j)&(abs(d-(.76-.52*min(1,k*1.65)))<.18+.11*big)
        dye(rgb,i,colours[j],hand*max(.08,1-k)*(.5+.62*go)*reserve*(not polite or j==v["foot"]%2))
    # Scarlet padding shows through the widening gap. On a clap the
    # loose end whips up and lands on the other cushion.
    seam=abs(ruler-line)
    red=seam<min(.89,.075+.055*quiet+.12*e.crack+.78*bounce)
    dye(rgb,i,c["pad"],red*(.61+.42*big+.31*e.crack))
    other=v["arms"][1-end]
    loose=other<.14+(.22 if polite else .6)*min(1,1.55*a)
    dye(rgb,i,c["pad"],loose*max(0,1-a)*(.53+.47*go)*reserve)
    # Rear edges only see the chair springs responding to the weight.
    i=v["rear"]
    y=v["y"][i]
    spring=np.abs(y-(.55-.88*low)*(1-2*end))
    dye(rgb,i,c["pad"],(spring<.08+.16*big)*go*.59)
    i=v["depth"]
    z=v["z"][i]
    near=v["y"][i]*(1-2*end)>0
    side=v["x"][i]>0
    shove=abs(z-(.85-2.4*k))<.3
    hats=max(0,1-abs(f.audio.beat-.5)*6)*min(1.,e.air*4)
    for j in (0,1):
        same=side==j
        dye(rgb,i,colours[j],same*shove*(near|bool(volley))*max(0,1-k)*go)
        dye(rgb,i,cuffs[j],same*(np.cos(z*14)>.4)*~near*hats*.56)
    i=v["hinges"]
    hinge=(v["y"][i]*(1-2*end)<0)&v["diag"][i]
    dye(rgb,i,c["pad"],hinge*(.24+.58*low+.22*big)*reserve)
    # On the rebound the springs kick out of the corners, exposing
    # red coils where the folded arms have just been.
    i=v["depth"]
    ripple=np.abs(v["z"][i]-.77+1.22*bounce)
    dye(rgb,i,c["pad"],near*(ripple<.36)*min(1.,2*bounce)*big)
    rgb*=s.light*(.18+.82*np.clip(s.togo/8,0,1))*(1-.18*note)
    for j,(cuff,jab) in enumerate(flash):
        dye(rgb,v["face"],cuffs[j],cuff*(.57+.56*jab+.31*big)*s.hero_light)
    rgb*=min(1.,.12+4*f.energy)
