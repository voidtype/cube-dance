"""Lotus Flower. One silver bead rolls from petal to petal, following the
falsetto. Bass curls the violet lips, a clap flicks droplets off the rim and
a kick sends a ripple up through the roots. The flower turns over at the
bridge, the bead still hanging on. In the last chorus the inner whorl opens
out in porcelain, leaving a bright bead at the end of every petal."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Lotus Flower", "artist":"Radiohead", "bpm":128.01, "seconds":300}
SWATCHES = {"plum":"#5f09d0","petal":"#b52af6","milk":"#f9daff","dew":"#e1fcff","pool":"#2846c6"}
KNOBS = {"curl":Knob(1,.6,1.45),"glide":Knob(1,.45,1.75)}
PADS = {"unfold":Pad("fire","milk"),"invert":Pad("toggle","plum")}
TAU=2*np.pi


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    rim=np.flatnonzero(z>.77)
    # One turn around a square water lily, measured from twelve o'clock.
    # Let the inner and outer rods of each truss carry different petals.
    angle=np.arctan2(x[rim],y[rim])/TAU
    radius=np.maximum(abs(x[rim]),abs(y[rim]))
    depth=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    return dict(score=Score(),hero=Hero("voice",290,860),rim=rim,angle=angle,
                fold=(radius-.91)*.35+.25*(1-z[rim]),
                depth=depth,x=x,y=y,z=z, grain=cube.rng.random(cube.n).astype(np.float32),
                roots=np.flatnonzero((y<-.77)&~cube.posts),rear=np.flatnonzero(cube.posts & (z<0)),
                t=0.,tilt=0.,spin=0.,pitch=.5,goal=0.,pos=0.,
                speed=0.,note=9.,beat=9.,clap=9.,bloom=99.,hand=1.,fling=0.,bass=0.)


def draw(rgb,i,tone,amount):
    j=np.flatnonzero(amount>.006)
    rgb[i[j]]+=amount[j,None]*tone


def wrap(d):
    return d-np.rint(d)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,860),pos=0.,speed=0.,goal=0.,note=9.,beat=9.,clap=9.,
                 bloom=99.,tilt=0.,bass=0.,fling=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    v["bloom"]=0. if s.drop or f.pad["unfold"].pressed else v["bloom"]+b
    age=v["bloom"]
    open_=min(1.,max(0.,(19-age)/4))
    v["beat"]=0. if e.kick else v["beat"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["fling"]=v["pos"]+v["spin"]
        v["hand"]*=-1
    k,a=v["beat"],v["clap"]
    bridge=bool(f.track and f.track.phrase and "bridge" in f.track.phrase.kind.lower())
    v["tilt"]+=(float(bridge ^ f.pad["invert"].active)-v["tilt"])*(1-np.exp(-b/2.4))
    go=max(s.drive,open_)
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.18))
    bass=v["bass"]
    act=s.scene%5
    # Five ways the leaf yields to the bass. In the bridge the bowl
    # tips right over and the drop rolls around the underside.
    rock=(.024,.072,.043,.095,.06)[act]*np.sin(t*(.41+.1*(e.beats//8%2)))
    drift=.038*np.sin(.13*t)+.023*np.sin(.91*t)*bass
    if act==2 or bridge:
        drift+=.11*np.sin(.22*t)
    v["spin"]=.5*v["tilt"]+rock+drift+.125*open_*(1-np.cos(min(age,16)*np.pi/4))
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.32):
        # The hollows are a quarter turn apart. A repeated pitch rocks
        # the bead to the other lip instead of leaving it stationary.
        place=round(h.pitch*3)*.25
        delta=wrap(place-v["goal"])
        if abs(delta)<.11:
            delta=.125*v["hand"]
        v.update(pitch=h.pitch,note=0.,goal=v["goal"]+delta)
    step=min(.16,b*f.knob["glide"])
    v["speed"]+=(v["goal"]-v["pos"])*step*26
    v["speed"]*=np.exp(-step*6.4)
    v["pos"]+=v["speed"]*step
    voice=max(h.level,np.exp(-v["note"]/.48))
    # Bass rolls the pointed tips over. A narrow, brighter return on the
    # inside of each petal moves against the outside, like a folded edge.
    i=v["rim"]
    u=v["angle"]
    roll=u-v["spin"]
    skew=v["fold"]*f.knob["curl"]*(.32+.5*bass)
    lean=.24*np.sin(TAU*roll*2+.4*t)*(e.beats//16%2)
    petals=4 if act not in (1,4) else 3 if act==1 else 5
    if open_:
        petals=4
        lean=0.
    lobe=np.abs(wrap(petals*(roll+skew)+lean))
    width=.126+.049*go+.048*bass+.038*e.thump+.015*open_
    tip=np.clip((width-lobe)*24,0,1)
    inside=np.clip((.061-abs(lobe-width+.061))*36,0,1)
    bowl=(.52+.33*go+.12*bass)
    draw(rgb,i,c["plum"],tip*bowl*(1-.62*inside))
    draw(rgb,i,c["petal"],inside*bowl)
    # A kick travels from six o'clock to both shoulders, distorted by
    # the bass. The reflections on the floor travel in the other direction.
    wave=abs(wrap(u-.5-.5*v["tilt"]))
    water=abs(wave-.56*k)
    draw(rgb,i,c["pool"],(water<.059)*(.45+.52*go)*max(0,1-k*.78))
    i=v["roots"]
    d=np.where(abs(v["x"][i])>abs(v["z"][i]),v["z"][i],v["x"][i])
    rip=abs(wrap(d*(1.44+.35*bass)+.48*t+.17*np.sin(t*.87)))
    draw(rgb,i,c["pool"],(rip<.101+.047*bass)*(.32+.39*go+.19*e.thump)*(.14+.86*(v["z"][i]>0)))
    # Exposed roots bend together, then split on the accented low notes.
    i=v["rear"]
    y=v["y"][i]
    bend=.56*np.sin(.72*t)*np.sign(v["x"][i])*(.38+.62*go)
    draw(rgb,i,c["plum"],(abs(y+.45-bend-.68*bass)<.09+.13*bass)*go*.49)
    i=v["depth"]
    d=v["z"][i]
    splash=(abs(d-.94+2.25*a)<.26)*max(0,1-a)
    draw(rgb,i,c["petal"],splash*(.38+.53*go))
    hat=min(1.,4*e.air)*max(0,1-abs(f.audio.beat-.5)*5)
    draw(rgb,i,c["dew"],(v["grain"][i]>.88)*(d>0)*hat*.74)
    i=v["rim"]
    if a<1.12:
        split=abs(wrap(u-v["fling"]))
        drops=abs(split-.37*a)
        draw(rgb,i,c["milk"],(drops<.025)*(1-a/1.12)*(.43+.5*go))
    # The tightly folded centre opens in the gaps of the outer whorl.
    if open_:
        second=abs(wrap(4*(roll-skew)-.5+.27*np.exp(-age*1.25)))
        leaf=np.clip((.14-second)*28,0,1)
        draw(rgb,i,c["milk"],leaf*open_*.72)
        draw(rgb,i,c["dew"],(lobe<.061)*open_)
        i=v["depth"]
        fold=abs(wrap(d*.94+.24*age))
        draw(rgb,i,c["petal"],(fold<.17)*open_*.82)
    rgb*=s.light*(.2+.8*np.clip(s.togo/8,0,1))*(1-.18*voice)
    # A clear, dark meniscus separates the travelling drop from the
    # flower, with the glint on the high side even as the leaf turns.
    i=v["rim"]
    bead=wrap(u-v["pos"]-v["spin"])
    size=.026+.014*voice+.013*min(1.,abs(v["speed"]))
    r=abs(bead)/size
    rgb[i[r<1.46]]*=.055
    draw(rgb,i,c["pool"],(r<1)*.94*s.hero_light)
    draw(rgb,i,c["dew"],(r<.74)*(.70+.42*voice)*s.hero_light)
    draw(rgb,i,c["dew"],(abs(bead+.86*size)<.0045)*s.hero_light)
    rgb*=min(1.,.15+3*f.energy)
