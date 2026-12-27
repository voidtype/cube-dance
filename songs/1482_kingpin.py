"""A swing bridge seen in plan across the front square. A steel pin through
the middle, an orange girder and three queues of headlights for the three
voices. Each syllable pushes one queue against the gate. Kicks shove the deck
round, the snare drops a barrier, the bass widens the road. At the drop the
bridge overruns the stop and sweeps the cars off. It comes back with a second
deck turning against it and finally spins loose of its mooring."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kingpin - Calyx & Teebee Remix",
        "artist": "Friction & Skream feat. Scrufizzer, P Money & Riko Dan, Friction, Skream, Scrufizzer, P Money, Riko Dan",
        "bpm": 172.02, "seconds": 288}
SWATCHES = {"road":"#ff5000","rust":"#a92000","go":"#b0ff10","stop":"#f50802",
            "head":"#fff9bd","steel":"#8e91ac"}
PI=np.pi


def setup(cube):
    a=Place(cube)
    x,y,z=a.x,a.y,a.z
    rim=np.flatnonzero(z>.78)
    other=np.flatnonzero(z<-.78)
    span=np.flatnonzero(np.abs(z)<=.78)
    # Three approaches meet the moving stop line on the perimeter. Use
    # arc angle so a headlight pair can turn a corner without a jump.
    angle=np.arctan2(y[rim],x[rim])
    route=np.arctan2(y[span],x[span])
    return dict(a=a,score=Score(),hero=Hero("voice",295,865),bass=Hero("bass",48,215),
                rim=rim,other=other,span=span,angle=angle,route=route,
                steel=(np.abs(x[rim])<.13)&(np.abs(y[rim])>.78),
                t=0.,turn=0.,push=0.,base=0,phase=0.,kick=9.,snap=9.,gate=1,
                low=0.,shift=0.,voice=0,queue=np.zeros(3),count=np.zeros(3,int),
                beep=np.full(3,9.),throw=0.,sweep=0.)


def light(rgb,i,tone,w):
    j=np.flatnonzero(w>.008)
    if j.size:
        ids=i[j]
        gain=w[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[ids,channel]+=tone[channel]*gain


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,865),bass=Hero("bass",48,215),turn=0.,
                 base=0,push=0.,kick=9.,snap=9.,low=0.,shift=0.,throw=0.,sweep=0.)
        v["queue"][:]=v["count"][:]=0
        v["beep"][:]=9.
    h,b,a=v["hero"],v["bass"],v["a"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(base=e.beats,turn=.77,push=0.,throw=1.,sweep=0.,phase=0.)
        v["count"][:]=3
    v["t"]+=dt
    n=e.beats-v["base"]
    way=1 if (n//8+s.drops)%2 else -1
    double=n//16%2
    gear=(s.scene+s.drops)%3
    fly=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,fly)
    loose=s.drops>=3
    pair=s.drops>=2 and (s.since<16 or double)
    alive=min(1.,.21+f.energy*3.1)
    v["phase"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    k,w=v["kick"],v["snap"]
    if e.snap:
        v["gate"]*=-1
    v["low"]+=(b.level-v["low"])*(1-np.exp(-dt/.12))
    low=min(1.,v["low"]*1.4)
    if b.note:
        v["shift"]+=way*(.32+.49*b.pitch)
    v["beep"]+=dt
    if h.note:
        lane=min(2,int(3.45*h.pitch))
        if lane==v["voice"] and v["beep"][lane]<.7:
            lane=(lane+1)%3
        v["voice"]=lane
        v["count"][lane]=1+v["count"][lane]%3
        v["beep"][lane]=0.
    v["queue"]+=(v["count"]-v["queue"])*(1-np.exp(-dt/.19))
    # Before opening, the bridge swings between detents. A kick takes up
    # the slack and the gear engages. After release it carries through.
    if e.kick:
        v["push"]+=way*(.18+.28*go)
    step=v["push"]*(1-np.exp(-dt/.19))
    v["push"]-=step
    free=s.drops and (go>.42 or s.calm<5)
    if free:
        pace=(.28,.43,.53)[gear]+.15*low+.23*fly
        v["turn"]+=way*dt*pace+step
    else:
        stop=(n//4%2)*PI/2+.19*np.sin(v["t"]*.56)
        error=(stop-v["turn"]+PI/2)%PI-PI/2
        v["turn"]+=error*(1-np.exp(-dt/.58))+step
    turn=v["turn"]
    v["sweep"]+=dt*(1.14+.48*go)
    v["throw"]=max(0.,v["throw"]-dt*.29)
    # A moving pivot on the last release. Its caps are visible at the
    # centre of both horizontal trusses.
    eccentric=.39*np.sin(v["sweep"]*.74) if loose else 0.
    width=.20+.16*low+.07*go+.12*fly
    i=v["rim"]
    x,y=a.x[i],a.y[i]
    distance=x*np.sin(turn)-y*np.cos(turn)-eccentric
    across=np.abs(distance)
    body=across<width
    curb=(across>width-.095)&(across<width)
    stripe=np.sin(distance*19+v["shift"]*4+np.sign(x)*2.6)
    shade=np.where(stripe>-.5,1.,.58)
    light(rgb,i,c["road"],body*shade*(.73+.22*go+.21*fly))
    light(rgb,i,c["head"],curb*(.43+.27*low))
    # Steel axle caps have a black slot that turns as the motor kicks.
    pin=v["steel"] if not loose else (np.abs(x-eccentric)<.13)&(np.abs(y)>.78)
    light(rgb,i,c["steel"],pin*(.42+.44*e.thump))
    # The edge of the deck sweeps a fan through the depth beams whenever
    # its tip takes a corner. Kick sends a shock from the bearing to the rim.
    j=v["span"]
    z=a.z[j]
    angle=v["route"]
    corner=np.abs(np.sin(angle-turn+.26*(1-z)*way))
    heavy=corner<.18+.20*low+.15*fly
    light(rgb,j,c["road"],heavy*(z>-.24)*(.28+.42*go+.23*fly))
    shock=np.abs(z+.81-2.52*k)
    light(rgb,j,c["go"],(shock<.18)*go*.77)
    drive=np.abs(across-1.52*k)
    light(rgb,i,c["road"],(drive<.13)*go*.88)
    light(rgb,i,c["head"],(drive<.055)*go*.66)
    # The counterweight is seen through the first bridge. Second release
    # brings a second road onto the face at right angles, then shears it off.
    j=v["other"]
    counter=-turn if pair else turn+.28*way
    gap=np.abs(a.x[j]*np.sin(counter)-a.y[j]*np.cos(counter))
    light(rgb,j,c["rust"],(gap<width*.52)*(.21+.43*go))
    if pair:
        opposite=np.abs(x*np.cos(turn+v["phase"]*.47)+y*np.sin(turn+v["phase"]*.47))
        light(rgb,i,c["go"],(opposite<.13+.08*low)*(~body)*(.51+.4*fly))
    # The stop arm slams across one whole approach and rebounds in stripes.
    barrier=np.abs(np.sin(v["angle"]-turn-.86*v["gate"]+.69*way*min(1.,w*2)))
    red=(barrier<.34)&(np.sin(v["angle"]*24)>-.32)
    light(rgb,i,c["stop"],red*max(0.,1-w)*(.48+.62*go))
    light(rgb,i,c["head"],(barrier<.071)*max(0.,1-w*1.5)*go)
    if fly:
        plough=np.abs(np.sin(v["angle"]-turn+way*(.43+v["throw"])))
        light(rgb,i,c["go"],(plough<.14)*fly*.83)
        light(rgb,j,c["road"],(gap<.31)*fly*.59)
    rgb*=s.light*(.18+.82*min(1.,s.togo/8))*(.77+.17*go+.23*fly)
    # Three queues. A short note pairs two headlamps. Long lines stack
    # up to three cars and a horn lights the length of that approach.
    for lane in range(3):
        age=v["beep"][lane]
        honk=max(np.exp(-age/.45),h.level if lane==v["voice"] else 0.)
        stop=turn+way*(.67+lane*2*PI/3+v["throw"]*.92)
        if not free:
            stop=(.04,1.58,3.18)[lane]+.16*np.sin(v["t"]*.65+lane)
        u=(way*(v["angle"]-stop)+.16*honk+.08)%(2*PI)-.08
        reach=.245+.234*v["queue"][lane]
        car=(u>=0)&(u<reach)&(~body)
        local=u/.245-np.floor(u/.245)
        head=car & (np.abs(np.abs(local-.45)-.235)<.125)
        rgb[i[car]]*=.46 if honk>.36 else .81
        light(rgb,i,c["go"],car*(.07+.43*honk)*s.hero_light*min(1.,.25+s.togo/8))
        light(rgb,i,c["head"],head*(.34+.73*honk)*s.hero_light*min(1.,.25+s.togo/8))
    # Keep the petrol-green signals distinct from the passing lamps.
    # A low ceiling on green avoids relighting a whole corner when the
    # red stop arm, the road and a queue all coincide.
    np.minimum(rgb,.74+.15*fly,out=rgb)
    np.minimum(rgb[:,1],.46+.065*fly,out=rgb[:,1])
    np.minimum(rgb[:,2],.44+.075*fly,out=rgb[:,2])
    rgb*=alive
