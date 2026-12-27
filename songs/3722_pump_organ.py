"""A chapel harmonium big enough to dance in. The two pedals walk the
floor and pump the plum bellows. Gospel syllables hold down butter keys,
leaving the last chord hanging in the air in the break. Full organ at
the drop, with four gold stops pulled right out to the audience. The
second time a whole lower manual answers the upper one upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Pushing On","artist":"Oliver Dollar, Jimi Jules","bpm":122.0,"seconds":419}
SWATCHES={"reed":"#9b27ff","plum":"#5b09ad","felt":"#ee2184","brass":"#ffa51a","ivory":"#fff5ad"}
KNOBS={"wind":Knob(1,.55,1.36),"sustain":Knob(1,.32,2.6)}
PADS={"stops":Pad("hold","brass"),"chord":Pad("fire","ivory")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    face=z>.77
    side=abs(z)<abs(x)
    keys=np.flatnonzero(cube.rails & ~side & face)
    u=(x[keys]+.81)*5.5
    # Separate key faces with gaps. A single strip at the back is the felt.
    return dict(hero=Hero("voice",350,1190),score=Score(),post=np.flatnonzero(cube.posts),
                pedals=np.flatnonzero(cube.rails & side),stops=np.flatnonzero(cube.corners & face),
                keys=keys,key=np.clip(np.floor(u).astype(int),0,8),cut=abs(u-np.floor(u)-.5),
                x=x,y=y,z=z,diag=cube.diagonals,side=np.sign(x),front=face,
                outer=abs(x)+abs(z)>1.86, cloth=abs(y)> .943,
                chord=np.zeros(9,np.float32),answer=np.zeros(9,np.float32),echo=[],
                t=0.,foot=-1, hit=9.,slap=9.,breath=0.,hand=4,age=9.,pitch=.5,
                at=0,change=0, reed=0.,accent=1, pump=0.)


def light(rgb,i,tone,level):
    lit=np.flatnonzero(level>.012)
    if len(lit):
        rgb[i[lit]]+=tone*level[lit,None].astype(np.float32)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",350,1190),hit=9.,slap=9.,age=9.,echo=[],breath=0.,
                 at=0,change=0,t=0.,pump=0.,reed=0.)
        v["chord"].fill(0)
        v["answer"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    if s.drop:
        v.update(at=e.beats,foot=1,echo=[],pump=0.)
    n=e.beats-v["at"]
    act=(s.scene+s.drops)%4
    left=n//8%2
    together=n//16%2
    second=s.drops>=2
    openall=max(0.,min(1.,(12-s.since)/3),float(f.pad["stops"].held))
    drive=max(s.drive,openall)
    if e.kick or s.drop:
        v.update(foot=-v["foot"],hit=0.)
    else:
        v["hit"]+=b
    if e.snap:
        v.update(slap=0.,accent=-v["accent"])
    else:
        v["slap"]+=b
    hit,slap=v["hit"],v["slap"]
    thrust=np.exp(-hit/.46)
    low=min(1.,max(e.rumble,f.audio.bass))
    v["breath"]+=(low-v["breath"])*(1-np.exp(-b/.19))
    v["pump"]+=(v["foot"]*thrust-v["pump"])*(1-np.exp(-b/.085))
    v["reed"]+=(h.level-v["reed"])*(1-np.exp(-b/.17))
    bass=v["breath"]
    wind=f.knob["wind"]
    t=v["t"]

    # Low note opens the folds. Near and far pairs breathe against each other.
    i=v["post"]
    side,front,y=v["side"][i],v["front"][i],v["y"][i]
    shoulder=np.where(front,side,-side)
    squeeze=v["pump"]*(shoulder if not together else np.sign(v["z"][i]))
    extent=.69+wind*(.25*drive+.41*bass+.45*openall-.36*squeeze)
    extent=np.clip(extent,.35,1.74)
    # Change the fixed end of the bellows, then pull from the middle.
    anchor=(1-2*left)*(side if act==2 else 1)
    d=.81-anchor*y if act!=3 and not (second and openall>.25) else 2*abs(y)
    span=d/extent
    count=4+int(second)+int(act==1)
    fold=span*count+.11*np.where(v["outer"][i],-1,1)
    crease=fold-np.floor(fold)
    active=(span<1) & (span>=0) & (front | (side==v['foot']) | (openall>.2))
    weight=np.where(front,1.,.18+.34*drive)*( .39+.43*drive+.31*openall)
    violet=active & (crease<.49)
    light(rgb,i,c["reed"],violet*weight*(.58+.42*crease/.55))
    light(rgb,i,c["felt"],(crease<.14)*active*weight*(.33+.66*bass))
    lip=(abs(d-extent)<.071) & front
    light(rgb,i,c["brass"],lip*(.44+.49*thrust))
    # Air expelled by the clap crosses the folds in the opposite direction.
    if slap<.79:
        air=(abs(span-1+slap*1.46)<.156) & (front | (side==v["accent"]))
        light(rgb,i,c["ivory"],air*(.95-slap)*(.45+.55*drive))

    # Long treadles pivot from behind. A felt heel stays down while
    # the far toe lifts. On the chorus the stops slide out overhead.
    i=v["pedals"]
    z,up,side=v["z"][i],v["y"][i]>0,v["side"][i]
    down=side==v["foot"]
    lever=np.where(down, .23+.92*thrust,.16+.47*bass)
    pedal=(~up) & (z>.79-lever)
    light(rgb,i,c["felt"],pedal*(.32+.47*drive+.23*down))
    light(rgb,i,c["brass"],(~up & (abs(z-.79+lever)<.112))*(.52+.43*drive))
    draw=.13+.36*v["reed"]+.85*openall+.29*e.crack
    stop=up & (z>.81-draw) & ((side==v["accent"]) | (openall>.2) | (s.storm>.65))
    light(rgb,i,c["brass"],stop*(.48+.4*openall))
    i=v["stops"]
    up,side,lace=v["y"][i]>0,v["side"][i],v["diag"][i]
    pull=((side==v["accent"]) & up) | ((side==v["foot"]) & ~up)
    if second and openall>.2:
        pull=~up | (side==v["foot"])
    light(rgb,i,c["brass"],(~lace & pull)*(.38+.51*drive))
    light(rgb,i,c["ivory"],lace*np.maximum(openall,.88*e.crack*(side==v["accent"])))
    rgb*=s.light*(1-.24*h.shine)

    # A syllable has a key of its own, even on repeated notes. The lower
    # manual takes a delayed impression, inverted on the second chorus.
    sustain=f.knob["sustain"]
    v["age"]+=b
    v["chord"]*=np.exp(-b/(.86*sustain))
    v["answer"]*=np.exp(-b/(.67*sustain))
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["age"]>.28):
        key=int(round(h.pitch*8))
        if key==v["hand"]:
            key=(key+(2 if not left else -2))%9
        v.update(age=0.,hand=key,pitch=h.pitch,change=v["change"]+1)
        v["chord"][key]=1.
        v["echo"].append([.5 if second else 1.,8-key if second else key])
    if h.on:
        v["chord"][v["hand"]]=max(v["chord"][v["hand"]],h.level*.94)
    for note in v["echo"]:
        note[0]-=b
        if note[0]<=0:
            v["answer"][note[1]]=1.
    v["echo"]=[q for q in v["echo"] if q[0]>0][-8:]
    if s.drop or f.pad["chord"].pressed:
        v["chord"][[0,2,4,7]]=1.
        v["answer"][[1,3,6,8]]=1.
    i=v["keys"]
    key,cut,up=v["key"],v["cut"],v["y"][i]>0
    ivory=(cut<.325)
    voice=v['chord'][key]+.55*v['chord'][(key+1)%9]*(v['age']<.37)
    reply=v["answer"][key]*(1 if second else .64)*max(drive,openall)
    pedal=(key<4 if v["foot"]==-1 else key>4)*thrust
    keylight=np.where(up,voice,np.maximum(reply,pedal*.86))
    rest=ivory & v["cloth"][i] & (up | (openall>.25))
    light(rgb,i,c["plum"],rest*(.64+.32*drive))
    light(rgb,i,c["felt"],(~up & ivory)*(.29+.55*bass)*(abs(key-4)<1+3*bass))
    light(rgb,i,c["brass"],ivory*(.14+.39*openall)*up*(rest | (openall>.2)))
    light(rgb,i,c["ivory"],(cut<.44)*keylight*1.3)
    rgb[i]*=s.hero_light
    rgb*=min(1.,.12+3*f.energy)*(.25+.75*min(1.,max(0.,s.togo/8)))
