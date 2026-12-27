"""A four-chamber glass heart. A silver impulse forks from the notch on
Fiora's syllables and the two sides fill, one ruby, one cobalt. In the
build the valves pinch shut. At the drop blood is pumped through the
whole cube. On the next pass the two circuits exchange colours halfway
round, and on the last both beats of the heart go out in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Heartbeat Loud", "artist": "Andy C, Fiora", "bpm": 174.0, "seconds": 179}
SWATCHES = {"artery":"#ff0033","vein":"#193dff","nerve":"#eadbff","plasma":"#ab46ff"}
KNOBS = {"volume": Knob(1,.55,1.38), "flow": Knob(1,.55,1.65)}
PADS = {"squeeze": Pad("fire","artery"), "transfuse": Pad("toggle","vein")}


def setup(cube):
    p=cube.xyz.astype(np.float32)/1.3
    x,y,z=p.T
    # Four round glass bulbs. Distance is measured from a point just
    # inside each joint so the crossed wires form the wall of the bulb.
    home=np.stack((.91*np.sign(x),.91*np.sign(y),np.full_like(x,.91)),axis=1)
    d=np.linalg.norm(p-home,axis=1)
    chamber=np.flatnonzero(d<.97)
    side=(abs(x)>abs(z))&cube.rails
    circuit=np.flatnonzero(side | (z<0)&cube.posts)
    # A path behind each pair of chambers, floor to roof via the back.
    u=np.where(cube.posts,3+y,np.where(y<0,1-z,5+z))
    front=np.flatnonzero((z>.8)&(~side | cube.corners))
    path=np.where(cube.posts,2-y,np.where(y>0,abs(x),4-abs(x)))
    path=np.where(cube.corners,np.where(y>0,1.,3.),path)
    return dict(score=Score(),h=Hero("voice",315,820),x=x,y=y,z=z,bulbs=chamber,d=d[chamber],
                route=circuit,u=u[circuit],front=front,path=path[front],
                posts=np.flatnonzero(cube.posts & (z>0)),pulse=9.,echo=9.,fire=9.,
                low=0.,age=99.,bolts=[],turn=0,base=0,time=0.,pitch=.45,call=0)


def light(rgb,i,tone,a):
    j=np.flatnonzero(a>.007)
    rgb[i[j]]+=tone*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",315,820),pulse=9.,echo=9.,fire=9.,low=0.,
                 age=99.,bolts=[],turn=0,base=0,time=0.,call=0)
    h=v["h"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    if s.drop:
        v.update(turn=s.drops,base=e.beats,bolts=[])
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["turn"]=max(1,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.16))
    v["age"]=0. if s.drop else v["age"]+b
    squeeze=f.pad["squeeze"].pressed or s.drop
    v["pulse"]=0. if e.kick or squeeze else v["pulse"]+b
    v["echo"]=0. if e.snap or squeeze else v["echo"]+b
    v["fire"]+=b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.17 and v["fire"]>.32) or squeeze:
        v.update(fire=0.,pitch=h.pitch,call=v["call"]+1)
        v["bolts"]=v["bolts"][-2:]+[[0.,h.pitch,(-1)**v["call"]]]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.19))
    low,age,t=v["low"],v["age"],v["time"]
    count=e.beats-v["base"]
    rush=max(0.,min(1.,(12-age)/3))
    go=max(s.drive,rush)
    beat,back=v["pulse"],v["echo"]
    lub,dub=np.exp(-beat/.45),np.exp(-back/.53)
    second=v["turn"]==2
    twin=v["turn"]>=3
    swap=f.pad["transfuse"].active ^ (count//16%2==1 and s.storm>.6)
    red,blue=(c["vein"],c["artery"]) if swap else (c["artery"],c["vein"])
    x,y,z=v["x"],v["y"],v["z"]
    # Systole empties each chamber. The dark slit between the core and
    # its glass wall travels outwards as the bass fills it again.
    i,d=v["bulbs"],v["d"]
    upper,left=y[i]>0,x[i]<0
    push=np.where(upper,lub,dub)
    if count//8%2:
        push=np.where(left,push,.42*push+.58*np.where(upper,dub,lub))
    capacity=(.20+.09*go+.19*low+.15*rush)*f.knob["volume"]
    breath=.055*np.sin(1.54*t+x[i]*1.4+y[i])
    radius=np.clip(capacity*(1-.58*push)+breath,.18,.85)
    core=np.clip((radius-d)*22,0,1)
    wall=abs(d-radius-.13)<.032+.02*go
    shell=.36+.26*go+.26*push+.24*rush
    mass=(core*shell+wall*(.47+.34*go))
    # Clear panes between the diagonals except under pressure.
    mass*=np.where(f.cube.corners[i]&~f.cube.diagonals[i],.04+.42*push+.42*rush,1.)
    mass*=np.where((z[i]<.8)&~f.cube.corners[i],rush,1.)
    light(rgb,i,red,mass*left)
    light(rgb,i,blue,mass*~left)
    light(rgb,i,c["plasma"],wall*push*.81)
    # Kick drives a slug down each front post, snare drives the return
    # up from below. Compression at the valve leaves a violet collar.
    i=v["posts"]
    for a,way in ((beat,1),(back,-1)):
        if a>1.24:
            continue
        off=y[i]*way-.84+1.85*a
        band=np.clip((.25+.1*rush-abs(off))*9,0,1)*min(1.,(1.24-a)*3)*(.25+.75*go)
        light(rgb,i,red,band*((x[i]*way)<0))
        light(rgb,i,blue,band*((x[i]*way)>0))
        light(rgb,i,c["nerve"],band*(abs(off)<.065)*.69)
    light(rgb,i,c["plasma"],(abs(y[i])<.035+.08*low)*(.32+.6*e.air)*go)
    # Once the valves open the pressure wave rolls behind the heart.
    # The first downbeat launches two solid fronts from the floor.
    i,u=v["route"],v["u"]
    if second or s.scene%3==1:
        u=np.where(x[i]<0,u,6-u)
    if age<3:
        dist=u-age*2.4
        surge=np.clip((1.54-abs(dist))*5,0,1)
    else:
        surge=0.
    pump=(age if v["turn"] else t)*f.knob["flow"]
    cycle=2. if twin or s.scene%3==2 else 3.
    phase=(u-pump*1.49+(x[i]>0)*(.75 if count//8%2 else 0))%cycle
    blood=(phase<cycle*(.085+.135*low+.1*rush))*(.09+.42*go+.27*s.storm)
    flow=np.maximum(surge,blood)*go*(1. if v["turn"] else .14)
    crossover=(x[i]<0)^((u>3)&second)
    light(rgb,i,red,flow*crossover)
    light(rgb,i,blue,flow*~crossover)
    light(rgb,i,c["nerve"],(phase<.095)*flow*(.38+.52*e.air))
    rgb*=s.light*(.15+.85*min(1.,s.togo/8))*(1-.23*h.shine)
    # The singer's impulse forks across the front. Its two heads arrive
    # together on a sustained high note and separate on the lower ones.
    i,p=v["front"],v["path"]
    for bolt in v["bolts"]:
        a,pitch,hand=bolt
        bolt[0]+=b
        gap=p-a*(2.4+pitch)+(.50*(1-pitch))*(hand*x[i]<0)
        trail=np.clip(1+gap/.49,0,1)*(gap<0)*max(0.,1-a*.45)
        tip=(abs(gap)<.126+.06*pitch)
        if s.storm<.58:
            tip &= (hand*x[i]>0)
            trail *= (hand*x[i]>0)
        light(rgb,i,c["plasma"],trail*.61*s.hero_light)
        light(rgb,i,c["nerve"],tip*np.where(f.cube.corners[i],.52,1.)*s.hero_light)
    v["bolts"]=[q for q in v["bolts"] if q[0]<2.1]
    node=(p<.09+.26*h.level)
    light(rgb,i,c["nerve"],node*(.43+.62*h.shine)*s.hero_light)
    rgb*=min(1.,f.energy*3.7)
