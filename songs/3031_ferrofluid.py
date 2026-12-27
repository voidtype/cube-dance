"""Black Magic. A moving silver reflection gives away the unseen magnet
under a pool of black ink. The MC draws a sharp crown out of the front lip,
one tooth at a time. On the drop the whole pool leaps to the roof and the
snare reverses the field. Green venom leaks through the gap between the tips.
Later one side falls as the other rises, then the two crowns interlock."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Black Magic","artist":"Grafix/Dynamite MC","bpm":174.0,"seconds":248}
SWATCHES = {"ink":"#42109a","field":"#881aff","toxin":"#64ff05","edge":"#d3ffeb"}
KNOBS = {"pull":Knob(1.,.47,1.4),"teeth":Knob(1.,.55,1.5)}
PADS = {"invert":Pad("toggle","field"),"levitate":Pad("fire","toxin")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    p=np.flatnonzero(cube.posts)
    r=np.flatnonzero(cube.rails)
    j=np.flatnonzero(cube.corners)
    # Distance along the lip of the dish, and across each truss.
    u=np.where(abs(x)<abs(z),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    rim=np.maximum(abs(x),abs(z))+abs(y)
    return dict(score=Score(), hero=Hero("voice",270,815),p=p,r=r,j=j,
                left=np.sign(x[p]), up=cube.xyz01[p,1], rear=z[p]<0,
                rod=((abs(x[p])+abs(z[p])-1.76)*3.8).clip(0,1),
                u=u[r], lane=((rim[r]-1.76)*3.8).clip(0,1),
                roof=y[r]>0, face=z[r]>.78, diag=cube.diagonals[j],
                above=y[j]>0, front=z[j]>0, right=x[j]>0,
                t=0.,beat=0, snap=9.,kick=9., word=9., leap=99., sign=1,
                aim=0., hand=0., lift=.0, count=0, scene=0, low=.0)


def tint(rgb,i,col,mask):
    j=np.flatnonzero(mask>.01)
    rgb[i[j]]+=col*mask[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,beat=0,snap=9.,kick=9.,word=9.,leap=99.,sign=1,aim=0.,
                 hand=0.,lift=.0,count=0,scene=0,low=.0,hero=Hero("voice",270,815))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    for key in ("snap","kick","leap","word"):
        v[key]+=b
    if h.note:
        v["word"]=0.
        v["count"]+=1
        v["aim"]=(.33+.53*h.pitch)*(-1 if v["count"]%2 else 1)
    if e.snap:
        v["sign"]*=-1
        v["snap"]=0.
    if e.kick: v["kick"]=0.
    if s.drop or f.pad["levitate"].pressed:
        v.update(leap=0.,beat=e.beats,kick=0.,sign=-1)
        if s.drop:
            v["scene"]=s.drops
            if f.track and f.track.phrase:
                v["scene"]=sum(a.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                for k,a in enumerate(f.track.phrases) if a.time<=(f.track.elapsed or 0)+.1) or s.drops
    t,age=v["t"],v["leap"]
    n=e.beats-v["beat"]
    act=(s.scene+v["scene"]-1)%3
    mirror=n//8%2
    surge=min(1.,max(0.,(10-age)/2))
    drive=max(s.drive,surge)
    field=max(surge,s.storm*drive if v["scene"] else 0.)
    up=age<1.25 or (field>.46 and v["sign"]<0)
    up ^= f.pad["invert"].active
    v["hand"]+=(v["aim"]-v["hand"])*(1-np.exp(-b/.29))
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.16))
    syllable=max(h.level,np.exp(-v["word"]/.44))
    v["lift"]+=(syllable-v["lift"])*(1-np.exp(-b/.23))
    voice,low=v["lift"],v["low"]
    magnet=.76*v["hand"]+.19*np.sin(.41*t)
    k,a=v["kick"],v["snap"]
    kick=max(0.,1-k/1.15)
    crack=max(0.,1-a/1.25)
    thin=max(.16,min(1.,s.togo/8))
    # Bass changes the depth of the liquid. A kick sends two menisci
    # out from the magnet, taking the reflection with them.
    i,u=v["r"],v["u"]
    dist=abs(u-magnet)
    dist=np.minimum(dist,8-dist)
    near=v["face"]
    pool=v["roof"]==up
    if act==1 and field>.55:
        pool ^= (u>0)&(u<4)
    cut=dist*(1.8 if n//16%2 else 1.34)*f.knob["teeth"]+.11*low
    tooth=abs(cut-np.rint(cut))
    skin=(tooth<.16+.15*low+.065*surge-.13*v["lane"])
    lip=(near | (dist<1.08+.87*drive+.61*surge))
    tint(rgb,i,c["ink"],pool*lip*(skin | (v["lane"]>.79))*(.8+.43*low))
    tint(rgb,i,c["field"],pool*skin*lip*(.41+.47*low+.35*surge))
    tint(rgb,i,c["field"],(~pool)*(tooth<.076)*field*lip*(.62+.33*low))
    crest=abs(dist-2.6*min(1.,k))
    tint(rgb,i,c["toxin"] if field>.53 else c["field"],(crest<.33)*pool*kick*(.43+.67*drive))
    tint(rgb,i,c["edge"],(dist<.12+.09*syllable)*pool*(.66+.37*syllable))
    # Snare flips the liquid. It leaves a thin comb on the bare rail.
    tint(rgb,i,c["toxin"],(~pool)*(tooth>.34)*crack*(.12+.8*field)*near)
    # Four split spires. Each gets narrower across the rods as it rises.
    i,side,y=v["p"],v["left"],v["up"]
    rear=v["rear"]
    reverse=np.full(len(i),up)
    if field>.45:
        if act==1: reverse ^= side>0
        if act==2: reverse ^= rear
        if mirror: reverse ^= rear
    d=np.where(reverse,1-y,y)
    lean=side*magnet
    wave=np.sin(t*.86+side*1.57+rear*2.1)
    height=.10+.10*drive+.16*low+.21*voice+.19*lean+.09*wave+.13*kick+.13*surge
    height=np.clip(height*f.knob["pull"],.11,.87)
    if age<1.2:
        height=.85-.56*min(1.,age/1.2)+.08*lean
    depth=height-d
    weight=np.where(rear,.25*field,.79+.21*surge)
    ridge=(depth>0)&(v["rod"]<.28+1.12*depth)
    tint(rgb,i,c["ink"],ridge*weight*1.22)
    tint(rgb,i,c["field"],ridge*(depth<.23+.15*low)*weight)
    tint(rgb,i,c["field"],(abs(d-k*.91)<.088)*drive*kick*1.08*(~rear))
    # Poison line and a second, inverted row of teeth. On the last
    # drop it advances in opposition, leaving a slit of real black.
    second=(1-height)*(.38+.23*crack+.22*(act==2))
    fang=(d>1-second)&(v["rod"]>.58)
    tint(rgb,i,c["toxin"],fang*weight*field*(.69+.31*crack))
    tint(rgb,i,c["toxin"],(abs(depth+.123)<.04)*weight*field)
    tint(rgb,i,c["toxin"],(abs(d-1+a*.98)<.083)*crack*field*(~rear))
    if age<1.25:
        tint(rgb,i,c["toxin"],(abs(y-min(1.,age))<.18)*1.06)
    j=v["j"]
    anchor=(v["above"]==up)
    if act==1 and field>.45: anchor^=v["right"]
    tint(rgb,j,c["field"],anchor*(v["diag"]|v["front"])*(v["front"]|(surge>.4))*(.36+.53*drive+.17*low))
    tint(rgb,j,c["toxin"],(~anchor)*v["diag"]*(.63*field+.36*crack*field)*v["front"])
    rgb*=thin*s.light*(.78+.22*surge)
    # The MC leaves a narrow sliver of light at the moving tip.
    tip=(abs(depth)<.038+.036*syllable) & ~rear
    rgb[i[tip]]=c["edge"]*(.34+.64*syllable)*s.hero_light*(.5+.5*thin)
    rgb*=min(1.,.17+f.energy*3)
