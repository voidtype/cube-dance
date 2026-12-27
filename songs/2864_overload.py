"""A sand ceramic resistor holds back the city's cobalt current. A bass growl
loads the feed, a kick rams it into the brown, black, red and gold rings.
Each thin whistle leaks a pilot arc through the top. Then four bands blow,
one per beat, and a snare can split the discharge across the roof.
Successive overloads reverse polarity, connect both resistors, then arc
between them. In the quiet the ceramic cools and its bands return."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"The Resistance","artist":"Spor","bpm":173.0,"seconds":377}
SWATCHES = {"sand":"#ffb568","brown":"#842600","red":"#ff1703","gold":"#ffbf00",
            "current":"#0839ff","arc":"#00aaff","spark":"#c7efff"}
KNOBS = {"voltage":Knob(1,.45,1.55), "fork":Knob(1,.15,2)}
PADS = {"blow":Pad("fire","red"), "short":Pad("hold","arc")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    p=np.flatnonzero(cube.posts & (z>0))
    r=np.flatnonzero(cube.rails & (y>0) & (z>-.79))
    base=np.flatnonzero(cube.rails & (y<0) & (z>-.79))
    # Two trees sharing a crossbar. Electrical distance from each top terminal.
    trees=[]
    for hand in (-1,1):
        dist=np.where(abs(x[r])<.8,1-hand*x[r],1-z[r]+2*(hand*x[r]<0))
        trees.append(dist.astype(np.float32))
    return dict(score=Score(),hero=Hero("lead",330,1080),bass=Hero("bass",45,237),
                x=x,y=y,z=z,p=p,top=r,base=base,trees=trees,lane=g.lane.astype(np.float32)-.5,
                trim=np.flatnonzero(cube.corners & (z>0)),grain=g.grain,diag=cube.diagonals,
                kick=9.,snap=9.,note=9.,time=0.,age=99.,phase=0.,load=0.,hot=0.,last=0.,
                pitch=.5,stage=0,start=0,branch=0,blown=np.zeros(4),strike=0.)


def put(rgb,i,c,power):
    j=np.flatnonzero(power>.008)
    if j.size:
        a=power[j].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[i[j],ch]+=c[ch]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,1080),bass=Hero("bass",45,237),kick=9.,snap=9.,note=9.,
                 time=0.,age=99.,phase=0.,load=0.,hot=0.,stage=0,start=0,branch=0,strike=0.,last=0.)
        v["blown"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    bass=v["bass"].hear(f.audio,e,f.dt,s.span)
    v["age"]+=b
    v["time"]+=b
    song=f.track
    section=song.phrase.kind if song and song.phrase else ""
    drop=s.drop and (section in ("","chorus") or s.togo<1)
    if drop or f.pad["blow"].pressed:
        v.update(age=0.,start=e.beats,stage=v["stage"]+1,hot=1.,branch=0)
        if drop and song and song.phrase:
            v["stage"]=max(1,sum(p.kind=="chorus" and (not j or song.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(song.phrases) if p.time<=(song.elapsed or 0)+s.span*.6))
        v["blown"][:]=0
    age=v["age"]
    stage=v["stage"]
    n=e.beats-v["start"]
    mode=(n//32+max(0,stage-1))%4
    swap=1-2*(n//8%2)
    burst=np.clip((12-age)/3,0,1)
    go=max(s.drive,burst)
    if section in ("intro","down","outro") and not burst:
        go*=.36
    if section=="chorus":
        go=max(.8,go)
    t=v["time"]
    v["kick"]=0. if e.kick or drop else v["kick"]+b
    v["snap"]=0. if e.snap or drop else v["snap"]+b
    if e.snap:
        v["branch"]=1-v["branch"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.28):
        v.update(note=0.,pitch=h.pitch)
    v["strike"]=1. if bass.note else v["strike"]*np.exp(-b/.45)
    k,a=v["kick"],v["snap"]
    voltage=f.knob["voltage"]
    v["load"]+=(min(1.,.52*e.rumble+.63*bass.level)-v["load"])*(1-np.exp(-b/.21))
    low=min(1.,v["load"]*voltage)
    v["phase"]+=b*(.22+.69*low+go*.43)
    reverse=stage in (2,4)
    hand=1 if reverse else -1
    if age>12 and mode in (1,3):
        hand*=swap
    twin=(stage>=3 and age<12) or f.pad["short"].held
    tension=np.clip(1-s.togo/24,0,1)
    v["hot"]+=(max(tension,.61*go*low)-v["hot"])*(1-np.exp(-b/2))
    x,y,z=v["x"],v["y"],v["z"]
    # Kick drives two loads outwards to the terminals, then up one post.
    i=v["base"]
    along=np.where(abs(x[i])<.8,abs(x[i]),2-z[i])
    if mode==2:
        along=np.where(z[i]>.8,1+x[i]*swap,2-z[i])
    surge=1.92*k+.25-along
    wire=np.clip(1.32-surge/.74,0,1)*(surge>=0)*(k<1.8)
    step=abs(np.sin(5*along-2.8*v["phase"]+.56*v["lane"][i]))
    bed=(step<.22+.34*low)*(z[i]>.29)
    put(rgb,i,c["current"],bed*(.48+.48*low))
    put(rgb,i,c["arc"],wire*(.24+.83*go))
    put(rgb,i,c["spark"],(abs(surge)<.075)*go)
    # Four painted rings. On the return the spark goes down, then folds in from both ends.
    i=v["p"]
    yy=y[i]
    active=(x[i]*hand>0) | twin
    index=np.clip(((yy+.58)/.29).astype(int),0,3)
    local=yy+.435-.29*index
    order=(0,1,2,3) if not reverse else (3,2,1,0)
    if stage==4:
        order=(0,3,2,1)
    if age<4:
        for j in range(min(4,int(age)+1)):
            v["blown"][order[j]]=1
    elif age>9:
        v["blown"][:]=np.maximum(0.,v["blown"]-b*.32)
    intact=1-v["blown"][index]
    ceramic=(abs(yy)<.57)*active*intact
    rings=abs(local)<.077
    hot=v["hot"]
    put(rgb,i,c["sand"],ceramic*(~rings)*(.52+.33*low)*(1-.6*hot))
    for j,key in ((0,"brown"),(2,"red"),(3,"gold")):
        put(rgb,i,c[key],ceramic*rings*(index==j)*(.91-.53*hot))
    put(rgb,i,c["red"],ceramic*hot*(.24+.71*rings)*(~rings | (index!=1)))
    if age<4:
        exploding=order[int(age)]
        radius=abs(yy-(-.435+.29*exploding))
        ring=abs(radius-.54*(age%1))
        put(rgb,i,c["red"],(ring<.20)*active)
        # One scar per spent band, lasting until the last ceramic ring parts.
        put(rgb,i,c["red"],(abs(local)<.048)*active*(1-intact)*.75)
        put(rgb,i,c["spark"],(ring<.082)*active)
    # Opposite post is the feed meter. Turns into broken live wire under load.
    cuts=yy+.13*v["lane"][i]
    meter=cuts if mode!=3 else abs(cuts)*2-.73
    level=-.45+.94*low+.26*v["strike"]
    charge=(meter<level)*(abs(np.sin(9*meter-v["phase"]))<.71)
    loose=(~active) | (intact<.5) | (yy<-.56)
    bolt=abs(cuts+.74-1.61*k)
    put(rgb,i,c["current"],loose*charge*(.56+.55*go))
    put(rgb,i,c["arc"],loose*(bolt<.27)*go)
    put(rgb,i,c["spark"],loose*(abs(meter-level)<.077)*(.35+.62*low))
    # A snare opens another branch. Neighbouring rods split by different amounts.
    i=v["top"]
    d=v["trees"][v["branch"] if stage>=3 else int(hand>0)]
    if mode==2 or twin:
        d=np.minimum(*v["trees"])
    fork=d+.38*v["lane"][i]*f.knob["fork"]
    head=2.68*a+.46
    tail=head-fork
    arc=np.clip(1.25-tail/.87,0,1)*(tail>0)
    put(rgb,i,c["current"],arc*(.28+.73*go))
    put(rgb,i,c["spark"],(abs(tail)<.084)*go)
    if burst:
        split=abs(np.sin(3.8*fork-2.6*age))
        put(rgb,i,c["arc"],(split<.48)*burst)
    i=v["trim"]
    live=(x[i]*hand>0) ^ (y[i]>0)
    put(rgb,i,c["current"],live*(.45+.55*low))
    put(rgb,i,c["spark"],v["diag"][i]*(~live)*e.air*go*(a<.62))
    rgb*=s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    # Pilot discharge. Each new pitch jumps farther along the open circuit.
    i=v["top"]
    gap=abs(fork-(.23+1.46*v["pitch"]+.14*np.sin(t*1.1)))
    punch=max(h.level,np.exp(-v["note"]/.38))
    put(rgb,i,c["arc"],(gap<.16+.21*punch)*(.44+.52*punch)*s.hero_light)
    put(rgb,i,c["spark"],(gap<.092+.11*punch)*(.48+.71*punch)*s.hero_light)
    rgb*=min(1.,.12+3.5*f.energy)
    # Keep the envelope steady through rapid fills without smearing moving edges.
    level=float(rgb.sum())/len(rgb)
    v["last"]+=(level-v["last"])*(1-np.exp(-b/.32))
    if level>.03 and age>1:
        rgb*=np.clip(.32+.68*v["last"]/level,.65,1.25)
