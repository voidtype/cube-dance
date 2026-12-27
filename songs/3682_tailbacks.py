"""Fog on a motorway. Paired red brake lights race across the floor into a
stationary queue. Each synth jab catches another bumper. A bass shudder
passes from car to car and a clap sends skid marks across the fog.
The lorry arrives with its lamps high up. The queue buckles up one post,
then the other, then both together, finally right over the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Karambolage - Oxia Remix", "artist": "Marc Romboy", "bpm": 125.01, "seconds": 435}
SWATCHES = {"brake": "#ff1007", "fog": "#bc8886", "truck": "#ff570c", "glass": "#ffe1cc", "tail": "#aa0410"}
KNOBS = {"speed": Knob(1.,.55,1.65), "spacing": Knob(1.,.79,1.22)}
PADS = {"shunt": Pad("fire","glass"), "lorry": Pad("hold","truck")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    across=cube.rails & (abs(x)<abs(z))
    front=(z>0)&(across|cube.posts|cube.corners)
    i=np.flatnonzero(front)
    # A continuous road, in beam lengths. First bend at 1, second at 2.
    paths=[]
    for sign in (1,-1):
        X,Y=x[i]*sign,y[i]
        scale=np.maximum(abs(X),abs(Y))
        a,b=X/scale,Y/scale
        d=np.where(-b>=abs(a),.5+.5*a,np.where(a>=abs(b),1.5+.5*b,
                   np.where(b>=abs(a),2.5-.5*a,-.5-.5*b)))
        paths.append(d.astype(np.float32))
    j=np.flatnonzero(~front&~cube.corners)
    mist=(x[j]*.9+y[j]*1.3+z[j]*1.6).astype(np.float32)
    return dict(score=Score(),hero=Hero("lead",295,495),face=i,paths=paths,px=x[i],py=y[i],
                facet=z[i]>.9,j=j,mist=mist,grain=cube.rng.random(j.size).astype(np.float32),
                lower=y[j]<0,depth=z[j],t=0.,snap=9.,kick=9.,pitch=.4,age=9.,hit=0,
                turn=0,start=0,shove=9.,flip=1,low=0.,stack=0.,traffic=0.)


def add(buf,tone,light):
    for channel,colour in zip(buf,tone):
        channel += colour*light


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,495),t=0.,snap=9.,kick=9.,pitch=.4,age=9.,hit=0,
                 turn=0,start=0,shove=9.,flip=1,low=0.,stack=0.,traffic=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(turn=s.drops,start=e.beats,t=0.,stack=0.,traffic=0.)
        if f.track and f.track.phrase:
            v["turn"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span)
    n=e.beats-v["start"]
    turn=v["turn"]
    act=(s.scene+turn)%4
    swap=n//8%2
    crowded=n//16%2
    v["t"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flip"]*=-1
    v["shove"]=0. if s.drop or f.pad["shunt"].pressed or (e.kick and v["shove"]>1.45) else v["shove"]+dt
    v["age"]+=dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.23 and v["age"]>.31) or f.pad["shunt"].pressed:
        v.update(hit=v["hit"]+1,age=0.,pitch=h.pitch)
    t,k,q=v["t"],v["kick"],v["snap"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-dt/.095))
    low=min(1.,v["low"])
    truck=max(float(f.pad["lorry"].held),min(1.,max(0.,(10-s.since)*.5)))
    go=max(s.drive,truck)
    steady=s.storm>.59 and turn>0
    target=max(truck,.83 if steady else .24*go*(1+crowded))
    if f.pad["shunt"].pressed:
        v["stack"]=1.
    v["stack"]+=(target-v["stack"])*(1-np.exp(-dt/(.32 if truck else 1.25)))
    stack=v["stack"]
    v["traffic"]+=dt*go*(.45+.72*low)*f.knob["speed"]
    # A bank with a ragged leading edge. On each kick a red reflection
    # overtakes it along the two verge strips. Hats pick out the cat's eyes.
    j,u=v["j"],v["mist"]
    fog=np.zeros((3,j.size),np.float32)
    bank=np.sin(3.9*u+.85*t)+.46*np.sin(7*u-1.6*t)+.43*v["grain"]
    veil=np.clip((bank-.69+.24*(1-go))*2.,0,1)
    add(fog,c["fog"],veil*(.22+.13*(1-go)+.10*truck)*(.64+.36*v["grain"]))
    trail=abs(v["depth"]-.86+2.4*k*f.knob["speed"])
    add(fog,c["brake"],(trail<.27+.25*low)*v["lower"]*go*max(0.,1.-k))
    markers=abs(3*u-np.rint(3*u))<.106
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    add(fog,c["glass"],markers*(~v["lower"])*go*hat*.65)

    rgb[j]=fog.T
    i=v["face"]
    road=np.zeros((3,i.size),np.float32)
    hero=np.zeros_like(v["px"])
    # One lane of cars. A compression wave moves from the newest arrival
    # to the oldest. The end stop lifts as the cab comes through.
    reverse=(turn in (2,4)) ^ bool(swap and not truck)
    both=turn>=3 and steady or act==2 and go>.65 and crowded
    for lane in range(1+int(both)):
        d=v["paths"][int(reverse)^lane]
        head=.89+stack*(1.62 if turn==4 and lane==0 else 1.02)
        if both and lane:
            head=min(1.96,head)
        step=(.304-.038*crowded)*f.knob["spacing"]
        behind=(head-d)/step
        car=np.rint(behind)
        wave=v["shove"]*5-(np.floor(head/step)-car)
        impact=np.clip(1-abs(wave-.45),0,1)
        shift=.31*impact+.093*low*np.sin(6*car+8*t)
        local=(behind-car)+shift
        # Dark space between the two lamps is preserved at each bend.
        pair=abs(abs(local)-.199)
        mask=(car>=0)&(car<=(head-(.39 if both else .14))/step)
        lamps=np.clip((.093+.031*low+.011*truck-pair)*34,0,1)*mask
        chassis=(abs(local)<.36)*(abs(local)>.115)*mask*v["facet"]
        add(road,c["tail"],chassis*(.26+.25*go))
        add(road,c["brake"],lamps*(.66+.25*go+.19*impact))
        add(road,c["truck"],lamps*impact*.76)
        # The fast pair pulling up from the left. Brake late, rebound
        # a fraction, stop just clear of the tail in front.
        brake=min(1.,k*f.knob["speed"]*1.45)
        at=-.78+(.93+.18*stack)*(1-(1-brake)**2)-.069*e.thump
        arriving=abs(abs(d-at)-.068)
        add(road,c["brake"],(arriving<.047)*go*max(0.,min(1.,1.8-k)))
        add(road,c["tail"],((d<at-.12)&(d>at-.42))*go*e.thump)
        which=(v["hit"]+lane)%max(1,int((head-.35)/step)+1)
        hot=(car==which)&mask
        hero=np.maximum(hero,hot*(abs(local)<.355)*max(h.level*.81,1.-1.12*v["age"]))

    # Twin high eyes and their vertical shafts reveal the dark cab.
    # In quiet air the headlights are a soft double image in the fog.
    x,y=v["px"],v["py"]
    high=(y>.75)
    gap=abs(abs(x)-(.46+.11*low+.12*np.sin(t*.72)))
    light=np.clip((.16+.09*truck-gap)*22,0,1)*high
    add(road,c["truck"],light*(.32+.29*go+.43*truck))
    add(road,c["glass"],light*(gap<.105)*(.22+.56*truck))
    skid=x*v["flip"] if act!=3 else 2*abs(x)-1
    streak=abs(skid+.94-min(1.,q*1.72)*1.9)
    add(road,c["fog"],high*(streak<.44)*go*max(0.,.93-q))
    shaft=(abs(x)>.74)&(y>.76-1.42*truck-.52*e.crack)&v["facet"]
    cut=abs(y*2.7+v["traffic"]-np.rint(y*2.7+v["traffic"]))<.32
    add(road,c["truck"],shaft*cut*(.15+.5*truck+.35*e.crack)*np.where((x>0)^reverse,.29,1.))
    # Each note catches a bumper. Warm reflections pulse through the
    # opposite fog bank at the note's height, even when the queue is still.
    shine=abs(y-(v["pitch"]*1.19-.47))
    mirror=(abs(x)>.74)&(x*v["flip"]<0)&(shine<.25+.17*h.shine)
    add(road,c["fog"],mirror*(.19+.50*h.level))
    rgb[i]=road.T
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.13*h.shine)
    lit=np.flatnonzero(hero>.01)
    rgb[i[lit]]+=c["glass"]*(hero[lit,None]*s.hero_light*.89)
    rgb*=min(.94,.21+3*f.energy)
    np.minimum(rgb,1.,out=rgb)
