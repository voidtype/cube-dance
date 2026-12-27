"""A tortoise waking up after winter. The door leaves a cold rim as a
wedge of sun slides under one foot. Guitar notes warm one shell plate
at a time. At the chorus the lid opens over a black eye with a pin of
sunlight in it. The neck reaches down the post towards a strawberry.
Each return takes another step, turning around, stretching further, then
taking bites. The little feet drum much faster than he actually walks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Awake", "artist": "Tycho", "bpm": 176.0, "seconds": 283}
SWATCHES = {"cold":"#78c9ff", "shell":"#b64508", "peel":"#ff7706",
            "sun":"#ffda64", "glint":"#fff9ce", "berry":"#ff0327", "leaf":"#77dc27"}
KNOBS = {"reach":Knob(1.,.6,1.18), "stride":Knob(1.,.3,1.7)}
PADS = {"blink":Pad("fire","glint"), "feed":Pad("fire","berry")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Each shell runs from the rear foot, over the back, to the head.
    # A different width on the middle rods gives the scutes six edges.
    beam=cube.rails & (abs(z)>abs(x))
    frame=cube.posts | cube.corners | (beam & (y>0))
    top=(beam & (y>0)) | (cube.corners & (y>0))
    lane=np.where(abs(z)>.92,1.,-1.).astype(np.float32)
    shells=[]
    for sign in (1,-1):
        side=x*sign
        u=np.where(top,1.5+.5*side,np.where(side<0,.5+.5*y,2.5-.5*y))
        i=np.flatnonzero(frame & (u>.28) & (u<2.08))
        shells.append((i,u[i],lane[i],np.where(z[i]>0,1.,.37).astype(np.float32),
                       np.flatnonzero((side>0)&(z>0)&(cube.posts|cube.corners))))
    return dict(hero=Hero("lead",335,910), score=Score(), shells=shells,
                x=x,y=y,z=z, lane=lane, floor=np.flatnonzero(cube.rails & (y<0)),
                feet=np.flatnonzero((cube.posts | cube.corners)&(y<-.27)),
                rim=np.flatnonzero((z>.75)&(lane>0)&~cube.diagonals),
                time=0., foot=0.,kick=9.,snap=9.,blink=9.,feed=9.,heat=0.,
                scute=np.zeros(8,np.float32), note=0, reach=.0, step=0, bass=0., turn=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,910),time=0.,foot=0.,kick=9.,snap=9.,blink=9.,
                 heat=0.,feed=9.,note=0,reach=0.,step=0,bass=0.,turn=0)
        v["scute"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["blink"]+=b
    v["feed"]+=b
    if e.kick:
        v["step"]+=1
    if s.drop:
        v["turn"]=s.drops
        if f.track and f.track.phrase:
            seq=f.track.phrases
            v["turn"]=max(1,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                          for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+s.span*.3))
        v["blink"]=9.
        v["feed"]=0.
    if f.pad["feed"].pressed:
        v["feed"]=0.
    if f.pad["blink"].pressed or (e.snap and v["blink"]>14 and s.since>7):
        v["blink"]=0.
    fan=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,fan)
    alive=min(1.,.22+3.5*f.energy)
    t=v["time"]
    v["heat"]=min(1.,v["heat"]+b*(.004+.011*go)+.045*h.note)
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.33))
    bass=v["bass"]
    warm=max(fan,v["heat"]*(.34+.66*go))
    turn=v["turn"]
    left=turn in (2,4,5,7) if turn<=7 else turn%2==0
    sign=-1 if left else 1
    x,y,z=v["x"]*sign,v["y"],v["z"]
    v["foot"]+=b*f.knob["stride"]*(.026+.15*go)
    rock=np.sin(v["foot"])
    awake=turn>0 and s.calm<10 and s.togo>4
    reach=(.44+.16*bass+.085*rock+.16*(turn>=3)) if awake else .045+.1*h.level
    if fan:
        reach=(.72 if left else .61)+.08*min(1.,turn/4)
        if turn>=5:
            reach=.82-.26*max(0.,np.sin(s.since*np.pi/2))
    v["reach"]+=(reach-v["reach"])*(1-np.exp(-b/(.64 if fan else 2.6)))
    neck=min(.81,v["reach"]*f.knob["reach"])
    i,u,lane,front,head=v["shells"][int(left)]
    v["scute"]*=np.exp(-b/1.4)
    if h.note:
        v["note"]+=1
        k=int(np.clip(round(h.pitch*5)+v["note"]%3,0,7))
        v["scute"][k]=1.
    # Frost retreats up the door as the sun comes in.
    if warm<.85:
        j=v["rim"]
        rgb[j[y[j]>-1+2.22*warm]]+=c["cold"]*(.41*(1-warm)*s.light)
    # Eight outlined plates. Bass arches the dome and changes the spaces
    # between them. A snare rolls a band of light from tail to neck.
    bend=.075*rock+.065*bass*np.sin((u-.28)*3.49)
    a=(u-.28+bend)*4.44
    cell=np.floor(a).astype(int)%8
    edge=abs(a-np.floor(a)-.5)+.066*lane
    pulse=v["scute"][cell]
    hot=(cell<8*warm)
    plate=(edge<.255+.058*bass+.065*fan)
    # Only the rim of the far shell catches the light.
    plate &= (front>.5) | ((lane>0)&(cell%2==e.beats//8%2))
    border=plate & (edge>.19+.06*bass)
    roll=np.maximum(0.,1-abs(u-.25-v["snap"]*1.25)/.29)
    shadow=np.where(front<1.,.13+.87*go,1.)
    scale=front*shadow*(.35+.32*warm+.28*fan)
    amber=plate*scale
    gold=(border*(.14+.41*hot)+roll*plate*.85)*scale
    fade=s.light*(.29+.71*min(1.,max(0.,s.togo/8)))
    gleam=pulse*plate*front*s.hero_light*.92
    for ch in range(3):
        base=c["shell"][ch]
        panel=amber*(base+(c["peel"][ch]-base)*hot)+gold*c["sun"][ch]
        rgb[i,ch]+=panel*fade+gleam*c["glint"][ch]
    # A slow triangle of sunlight advances over the floor and rocks with
    # the bass. Each kick strides one diagonal pair forward, then the other.
    j=v["floor"]
    d=x[j]-.48*z[j]
    sun=-1.25+1.54*v["heat"]+.39*rock+.34*bass
    band=(sun-d)
    rgb[j[(band>0)&(band<.24+.39*bass)&(z[j]>-.27)]]+=c["peel"]*((.39+.4*go)*fade)
    rgb[j[(abs(band)<.08)&(z[j]>-.27)]]+=c["sun"]*((.6+.35*fan)*fade)
    j=v["feet"]
    side=(x[j]*z[j]>0)==bool(v["step"]%2)
    foot=np.where(side,v["kick"],v["snap"])
    toe=abs(y[j]+.89-.41*np.sin(np.minimum(1.,foot)*np.pi))
    rgb[j[(toe<.105+.12*bass)&(foot<1.32)&((z[j]>0)|side)]]+=c["peel"]*((.22+.77*go)*fade)
    claw=(toe<.07)&(z[j]>0)&(foot<1.)
    rgb[j[claw]]+=c["sun"]*((1-foot[claw])*go*fade)[:,None]
    # Reaching head. An eyelid closes from both sides over a dark pupil.
    j=head
    down=(1-y[j])*.5
    eye=down-neck
    lid=max(0.,1-abs(v["blink"]-.36)*2.8) if awake else 1.
    skin=(eye<.112)&(down>.06)
    ring=abs(eye)<.094
    shade=.52+.19*np.cos(36*down+rock)+.22*fan
    colour=c["peel"]*shade[:,None]+c["sun"]*(ring*.77)[:,None]
    colour[abs(eye)<.062*(1-lid)]=0.
    colour[(abs(eye+.026)<.02)&(v["lane"][j]>0)&(lid<.5)]=c["glint"]*1.5
    rgb[j[skin]]=colour[skin]*s.hero_light
    # The strawberry rolls towards the nose. On later returns it loses
    # a bite each time the head comes down.
    j=v["floor"]
    where=.62-.89*np.exp(-v["feed"]*.55)-.09*rock
    if turn>=5 and fan:
        where=.68-1.26*max(0.,1-v["feed"]/3)**2
    size=.145+.045*h.level
    if turn>=3 and v["feed"]>8:
        size*=.54+.46*(1-(e.beats%16)/16)
    fruit=(x[j]-where)
    berry=(abs(fruit)<size)&(z[j]>.74)
    leaf=(fruit>size)&(fruit<size+.082)&(z[j]>.74)
    if turn or v["feed"]<8:
        rgb[j[berry]]=c["berry"]*s.hero_light
        rgb[j[leaf]]=c["leaf"]*s.hero_light
    rgb*=alive
