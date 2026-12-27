"""Power Drive. A cheetah in profile on the lintel, black tear marks behind its eye.
Hear the synth in the concertina of the spine. Kick plants the hind feet, clap
throws the forefeet, hats show the claws. There are two moments of flight in
each stride. It crouches in the break. When it runs the corners on the drop,
the tail goes wide down the side roads. Later its shadow overtakes it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Power Drive","artist":"Pryda","bpm":126.0,"seconds":533}
SWATCHES = {"coat":"#ffcb00","shade":"#bd6200","eye":"#fffbbb","grass":"#a1c700"}
KNOBS = {"stride":Knob(1.,.6,1.44), "tail":Knob(1.,.4,1.7)}
PADS = {"pounce":Pad("fire","eye"),"turn":Pad("toggle","coat")}


def setup(cube):
    at=Place(cube)
    x,y,z=(cube.xyz/1.30).T
    side=np.maximum(np.abs(x),np.abs(y))
    # One unit per edge, starting at the left end of the lintel.
    u=x/side
    w=y/side
    d=np.where(np.abs(x)>np.abs(y),np.where(x>0,1.5-.5*w,3.5+.5*w),
               np.where(y>0,.5+.5*u,2.5-.5*u))
    links=np.flatnonzero(np.abs(z)<.73)
    faces=np.flatnonzero(np.abs(z)>=.73)
    return dict(score=Score(),hero=Hero("lead",330,1380), links=links,faces=faces,
                z=z[links], junction=(np.rint(d[links]).astype(int)%4),
                p=d[faces].astype(np.float32),front=z[faces]>0,
                outer=side[faces]>.91, lane=at.lane[faces].astype(np.float32),
                lash=np.full(4,9.,np.float32), last=9., note=0., pitch=.5,
                step=0., clock=0., kick=9., snap=9., flip=1, run=0., age=99.,
                drop=0,start=0,head=.8,weight=0.,spring=0.,bass=0.)


def add(rgb,i,c,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]]+=c*a[j,None].astype(np.float32)


def wrap(x):
    return x-4*np.rint(x*.25)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,1380),last=9.,kick=9.,snap=9.,note=0.,
                 step=0.,age=99.,drop=0,start=0,head=.8,run=0.,spring=0.,weight=0.)
        v["lash"].fill(9.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,head=.94)
        if f.track and f.track.phrases:
            v["drop"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    n=e.beats-v["start"]
    act=(s.scene+max(0,v["drop"]-1))%4
    v["age"]=0. if s.drop or f.pad["pounce"].pressed else v["age"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"]*=-1
    k,a,age=v["kick"],v["snap"],v["age"]
    v["clock"]+=b
    t=v["clock"]
    phase=float(f.audio.beat%1) if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    burst=min(1.,max(0.,(11-age)/3))
    v["weight"]+=(s.drive-v["weight"])*(1-np.exp(-b/.65))
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.19))
    bass=v["bass"]
    go=max(burst,v["weight"])
    build=min(1.,max(0.,(16-s.togo)/14))
    # Distinct notes, including a pitch change without silence. The backbone
    # snaps out at once and the haunch catches up with a small delay.
    v["last"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["last"]>.21):
        v.update(last=0.,pitch=h.pitch,note=1.,step=v["step"]+1)
    v["note"]*=np.exp(-b/.30)
    strike=v["note"]
    v["spring"]+=(strike-v["spring"])*(1-np.exp(-b/.14))
    gait=float(.5-.5*np.cos(2*np.pi*phase))
    stretch=max(gait*go,.27*h.level,.92*strike)
    # Four races. A fenced sprint, long bounds, stop and turn, then a
    # double gallop. The next eight beats trade leading feet.
    chase=max(burst,min(1.,s.storm*1.38) if s.drops else 0.)
    if not s.drops and s.opened>32:
        chase=.34*go
    chase*=1-build
    v["run"]+=(chase-v["run"])*(1-np.exp(-b/.36))
    run=max(burst,v["run"])
    way=(-1 if f.pad["turn"].active else 1)*(-1 if v["drop"] in (2,4) else 1)
    if (act==2 and n//8%2) or (act==1 and n//16%2):
        way*=-1
    pace=(.49,.34,.61,.78)[act]*(.67+.58*bass+.32*gait)
    old=v["head"]
    if run>.45:
        head=(old+b*way*pace)%4
    else:
        # Haunches dig in on the lintel. Lean around one post, then the other.
        pivot=.5+.64*np.sin(.27*t)*(go*.78+.18) if s.opened>16 else .5
        target=pivot+way*(.24+.22*stretch-.21*build)
        head=(old+wrap(target-old)*(1-np.exp(-b/.28)))%4
    v["head"]=head
    v["lash"]+=b
    if int(old)!=int(head) and run>.35:
        v["lash"][int(np.rint(head))%4]=0.
    if s.drop:
        v["lash"][[0,1]]=0.
    if e.snap:
        v["lash"][(0 if v["flip"]==1 else 1) if run<.5 else int(np.rint(head-way))%4]=0.
    # Two faces, one path. Only the far shadow is allowed to get ahead.
    i,p,front=v["faces"],v["p"],v["front"]
    outer,lane=v["outer"],v["lane"]
    length=(.38+.24*bass+.43*stretch+.31*burst)*(1-.46*build)*f.knob["stride"]
    delay=(.42+.15*np.sin(t)) if act!=3 else .8*np.cos(t*np.pi/4)
    behind=wrap((np.float32(head)-p)*way-(~front)*np.float32(delay))
    bow=.15*(1-stretch)*(lane-.5)
    body=behind+bow
    along=body/length
    coat=(along>.13)&(along<1.)
    spot=np.sin(38*along+lane*4.6+v["step"]%3)
    # Only a narrow shadow survives behind the runner.
    shade=np.where(front,1.,.35*go*outer*(run>.46)).astype(np.float32)
    pawlight=front.astype(np.float32)
    # Two staggered rows of rosettes. Flex reveals a solid ridge on the outside.
    spine=coat&(outer|(spot<.10+.34*stretch))
    belly=coat&~outer&(spot<-.32)
    add(rgb,i,c["coat"],spine*shade*(.52+.28*go+.25*burst))
    add(rgb,i,c["shade"],belly*shade)
    # The snare kicks the tail in the opposite direction, banded at its end.
    tail=(body-length)/f.knob["tail"]
    lash=(tail>0)&(tail<.38+.31*e.crack+.16*burst)
    rings=(tail<.18)|(np.cos(36*tail+.9*lane)>.06)
    add(rgb,i,c["shade"],lash*rings*pawlight*(.68+.52*e.crack))
    add(rgb,i,c["coat"],lash*rings*outer*pawlight*(.34+.44*go))
    # Ground folds round with the cat. Fore and hind pairs cross underneath
    # when gathered, then reach past nose and tail at full extension.
    centre=2.5 if run<.48 else (head+2-way*.38)%4
    foot=wrap(p-centre)*way
    low=go*(.48+.52*bass)
    for pair,hit in ((1,a),(-1,k)):
        lead=pair if n//8%2 else -pair
        separation=.09+.57*stretch+.19*max(0.,1-hit*2)
        q=foot-pair*separation
        # One rod per side of the paw lifts while the next one plants.
        toes=np.abs(q-.087*lead*np.where(outer,np.float32(1),np.float32(-1)))
        pad=(toes<.079+.04*e.thump+.038*burst)
        airborne=np.sin(phase*4*np.pi+pair*.42)**2
        add(rgb,i,c["grass"],pad*pawlight*(.42+.38*low)*(1-.54*airborne))
        if hit<.9:
            stamp=(np.abs(q)<.185+.12*burst)*(1-hit/.9)
            add(rgb,i,c["coat"],stamp*pawlight*go*.67)
            add(rgb,i,c["eye"],pad*stamp*front*go*.44)
        hat=max(0.,1-abs(phase-.5)*6)*min(1.,3*e.air)
        add(rgb,i,c["eye"],(toes<.048)*front*hat)
    # The corner holds its tail for a beat after the body has passed.
    j,z=v["links"],v["z"]
    back=v["lash"][v["junction"]]
    q=.77-z-1.46*back
    add(rgb,j,c["coat"],(np.abs(q)<.36)*(.27+.73*go))
    add(rgb,j,c["eye"],(np.abs(q)<.09)*go)
    tracks=(np.abs(z-.73+1.82*k)<.26)&(v["junction"]>=2)
    add(rgb,j,c["grass"],tracks*go)
    rgb*=s.light*(1-.76*build)
    # Black tears cut through the coat, then one hard, bright eye.
    chin=(behind>-.075)&(behind<.184)&front
    mark=np.abs(behind-.054-lane*.044)
    rgb[i[chin]]=0
    add(rgb,i,c["coat"],chin*(mark>.034)*s.hero_light)
    add(rgb,i,c["eye"],chin*(behind<.009)*(.68+.47*strike)*s.hero_light)
    shoulder=np.abs(along-.22-.52*v["pitch"])
    add(rgb,i,c["eye"],(shoulder<.085+.10*v["spring"])*front*~chin*(strike+.38*h.level)*s.hero_light)
    rgb*=min(1.,.17+3.5*f.energy)
