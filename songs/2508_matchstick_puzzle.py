"""Twelve matches for Light My Fire. The organ lifts one by its red head,
rolls it over and sets it against the next. A box becomes a stair, a pair
of wings and a folded ladder. Each chorus strikes a different joint. Yellow
runs down the sticks in order and blackens the wood behind it. On the
return two flames race to meet. The last chord leaves the heads smouldering."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Light My Fire", "artist": "The Doors", "bpm": 124.93, "seconds": 430}
SWATCHES = {"wood":"#aa74e6", "head":"#e10035", "sulphur":"#ffbb00",
            "flame":"#fff68b", "ash":"#5f2aa5"}
KNOBS = {"length":Knob(1.,.50,1.14), "burn":Knob(1.,.52,1.55)}
PADS = {"strike":Pad("fire","sulphur"), "turn":Pad("fire","wood")}
# Each path starts on the audience's side. A number is a corner and each
# consecutive pair is a real match. A turn can only pivot on a common joint.
FIGURES = ((1,3,7,5,1,0,2,3), (5,1,3,2,6,7,3), (3,7,5,4,0,1,5),
           (7,3,1,0,4,5,7,6,2), (1,5,7,6,4,0,2,3,7), (3,1,5,4,6,7,3,2))
EDGES = ((1,3),(3,7),(7,5),(5,1),(0,2),(2,6),(6,4),(4,0),(1,0),(3,2),(7,6),(5,4))


def setup(cube):
    edge=np.zeros(cube.n,int)
    pos=np.zeros(cube.n,np.float32)
    lane=np.zeros(cube.n,bool)
    outside=np.zeros(cube.n,bool)
    # Lay a stick on two neighbouring chords. The other chords are the
    # underside exposed when it rolls over.
    for k,(a,b) in enumerate(EDGES):
        j,p=cube.route(a,b)
        take=~cube.corners[j]
        i=j[take]
        edge[i]=k
        pos[i]=np.clip((p[take]-.115)/.77,0,1)
        axis=2 if k<8 else 0
        outside[i]=abs(cube.xyz[i,1 if a^b!=2 else 0])>1.15
        lane[i]=abs(cube.xyz[i,axis])>1.15
    paths=[]
    for fig in FIGURES:
        order=np.full(12,99,int)
        flip=np.zeros(12,bool)
        for m,(a,b) in enumerate(zip(fig,fig[1:])):
            forward=(a,b) in EDGES
            k=EDGES.index((a,b) if forward else (b,a))
            order[k],flip[k]=m,not forward
        paths.append((order,flip,len(fig)-1))
    i=np.flatnonzero(~cube.corners)
    j=np.flatnonzero(cube.corners)
    near=((cube.xyz[j,0]>0)*4+(cube.xyz[j,1]>0)*2+(cube.xyz[j,2]>0))
    return dict(score=Score(),hero=Hero("lead",297,620), paths=paths,
                i=i,edge=edge[i],pos=pos[i],lane=lane[i],outside=outside[i],j=j,near=near,
                diagonal=cube.diagonals[j],grain=cube.rng.random(len(i)).astype(np.float32),
                reach=np.zeros(12),roll=np.zeros(12),joints=np.zeros(8),flip=np.zeros(12,bool),
                count=0,note=9.,pitch=.42,move=0,grip=0,clock=0.,kick=9.,snap=9.,
                low=0.,fire=99.,figure=0,round=0,paired=False)


def mark(rgb,i,a,c):
    q=np.flatnonzero(a>.01)
    if q.size:
        rgb[i[q]]+=a[q,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",297,620),count=0,note=9.,move=0,clock=0.,kick=9.,
                 snap=9.,low=0.,fire=99.,figure=0,round=0,paired=False)
        for name in ("reach","roll","joints","flip"):
            v[name][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    v["clock"]+=b
    v["note"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.23))
    if s.drop or f.pad["strike"].pressed:
        v["round"]+=1
        v["figure"]=(2*v["round"]-1)%len(FIGURES)
        v.update(fire=0.,count=0,paired=v["round"]%2==0)
        v["flip"][:]=False
        v["reach"][:]=0
        v["joints"][:]=.94
    else:
        v["fire"]+=b
        if e.beat:
            v["count"]+=1
            if v["count"]%16==0:
                v["figure"]=(v["figure"]+1+(s.scene%2))%len(FIGURES)
    n,d,t=v["count"],v["fire"],v["clock"]
    order,reverse,length=v["paths"][v["figure"]]
    blaze=min(1.,max(0.,(12-d)/3))
    drive=max(s.drive,blaze)
    strong=max(drive,min(1.,1.2*e.voice))
    bass=v["low"]
    chorus=s.storm>.63 and s.drops>0
    # A note moves one match. Through a held organ line a change of
    # pitch counts as a new attack even when there was no silence.
    note=h.note or (h.on and abs(h.pitch-v["pitch"])>.124 and v["note"]>.29)
    v["roll"]*=np.exp(-b/.60)
    v["joints"]*=np.exp(-b/.81)
    if note or f.pad["turn"].pressed:
        v["move"]+=1
        pick=(int(h.pitch*4)+v["move"]//3+n//8)%4
        if pick==v["grip"]:
            pick=(pick+1)%4
        v.update(grip=pick,note=0.,pitch=h.pitch)
        v["roll"][pick]=1.
        v["flip"][pick]=not v["flip"][pick]
        v["joints"][EDGES[pick][int(reverse[pick]^v["flip"][pick])]]=1.
    # Loose matches withdraw and tuck under the next figure, one per beat.
    goal=(order<length)*1.
    if s.calm>5 and not blaze:
        goal*=(order<3+n//4%3)
    if n//8%2 and not blaze:
        goal[8+(v["move"]//4)%4]=1.
    v["reach"]+=(goal-v["reach"])*(1-np.exp(-b/np.where(goal>v["reach"],.36,1.05)))
    if d<.5:
        v["reach"][:]=goal
    i,k=v["i"],v["edge"]
    flip=reverse^(v["flip"] & (d>9))
    u=np.where(flip[k],1-v["pos"],v["pos"])
    roll=v["roll"][k]
    # The lifted match telescopes into the gripping hand and reappears
    # on its other face, with the red head on the opposite end.
    shaft=np.minimum(1.,v["reach"][k]+roll)
    reach=np.minimum(1.,shaft*f.knob["length"]*(1-.64*np.sin(np.pi*roll)))
    show=(u<reach)&(u>.04)
    front=k<4
    weight=np.where(front,1.,np.where(k>=8,.65,.38)).astype(np.float32)
    face=v["lane"]^(roll>.5)
    wood=show & face & (u>.21) & v["outside"]
    head=(u<.175)*(u>.025)*(shaft>.18)*face
    level=(.34+.22*strong+.07*chorus)*weight
    mark(rgb,i,wood*level,c["wood"])
    mark(rgb,i,head*weight*(.60+.32*strong),c["head"])
    # Bass sweeps the grain along the underside of the wood. A heel
    # strikes along the two lower rails. The snare snaps a stick in half.
    grain=(u<.18+.35*bass)&(u>.18)&(~face)&show&v["outside"]
    mark(rgb,i,grain*weight*(.20+.39*bass)*strong,c["ash"])
    heel=abs(v["pos"]-.5)
    step=(k==3)|(k==8)|(k==11)
    kick,slap=v["kick"],v["snap"]
    mark(rgb,i,step*(abs(heel-min(.52,.89*kick))<.118)*max(0.,1-kick)*drive,c["sulphur"])
    split=(k==1)|(k==9)|(k==10)
    mark(rgb,i,split*(abs(heel-.48+min(.48,.83*slap))<.095)*max(0.,1-slap)*strong,c["flame"])
    # A spark runs the actual path, stick by stick. Each new round
    # changes the joint where it catches. Later the race is double-ended.
    j,near=v["j"],v["near"]
    joint=v["joints"][near]
    if blaze:
        along=order[k]+u
        valid=order[k]<length
        if v["paired"]:
            along=np.minimum(along,length-along)
        span=length*(.5 if v["paired"] else 1.)
        burn=(d*f.knob["burn"]/4)%1
        distance=burn*span+.65-along
        if int(d*f.knob["burn"]/4)%2:
            distance=burn*span+.65-(span-along)
        hot=valid*(abs(distance-.27)<.40)
        char=valid*(distance>.66)
        rgb[i]*=(1-.97*char*blaze-.80*hot*blaze*(~char))[:,None]
        mark(rgb,i,hot*blaze*(.71+.29*v["grain"]),c["flame"])
        mark(rgb,i,valid*(distance>0)*(distance<1.95)*blaze*.89,c["sulphur"])
        mark(rgb,i,valid*(distance<0)*(~face)*v["outside"]*blaze*.49,c["sulphur"])
        route=FIGURES[v["figure"]]
        at=min(length,int(burn*span+.65))
        if int(d*f.knob["burn"]/4)%2:
            at=length-at
        v["joints"][route[at]]=1.
        if v["paired"]:
            v["joints"][route[length-at]]=1.
        joint=v["joints"][near]
    bright=joint*np.where(v["diagonal"],1.,.71*(joint>.68))*np.where(near%2,1.,.6)
    mark(rgb,j,bright,c["sulphur"] if blaze else c["head"])
    # Crossed splinters appear at the two ends of the struck match.
    tips=(near==1+4*(n//8%2))|(near==3+4*(1-n//8%2))
    mark(rgb,j,tips*v["diagonal"]*(.22+.46*e.thump+.21*e.air)*drive,c["head"])
    rgb*=s.light*(.21+.79*min(1.,s.togo/8))
    # One dominant organ key against the dark. Its narrow yellow end
    # follows the pitch, then hovers above the head during a held chord.
    pick=v["grip"]
    solo=(k==pick)
    gleam=max(h.level,np.exp(-v["note"]/.50))
    at=.14+.68*v["pitch"]*(1-roll)
    mark(rgb,i,solo*(abs(u-at)<.12+.10*gleam)*(.41+.82*gleam)*s.hero_light,c["flame"])
    mark(rgb,i,solo*show*(~face)*v["outside"]*(.26+.64*gleam)*s.hero_light,c["sulphur"])
    rgb*=min(1.,.19+3*f.energy)
