"""A star does its best to dance away from a supermassive black hole.
Each fuzz guitar attack yanks a new tongue of gas out of the gold core.
The falsetto pulls the other end into a pink orbit, the kick buckles it
and the snare spits a jet out through the roof. In the bridge the star
almost gets free. On the last chorus it comes unstitched, goes round
three times and disappears tail last. Only hot fragments orbit afterwards.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Supermassive Black Hole","artist":"Muse","bpm":120.0,"seconds":209}
SWATCHES = {"core":"#fff3b7","gas":"#ffad17","plasma":"#ff006b","rim":"#bb005d"}
KNOBS = {"gravity":Knob(1.,.45,1.65), "star":Knob(1.,.52,1.32)}
PADS = {"slurp":Pad("fire","gas"), "escape":Pad("hold","core")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Distance in edge lengths, clockwise around the front. The inner
    # strings lag the outside as the stream is drawn round a bend.
    radius=np.maximum(abs(x),abs(y))
    u,w=x/radius,y/radius
    orbit=np.where(w>=abs(u),1+u,np.where(u>=abs(w),3-w,
                   np.where(w<=-abs(u),5-u,7+w)))*.5
    front=np.flatnonzero(z>.74)
    returns=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    depth=np.clip((1-z[front])*5.8,0,1)
    return dict(hero=Hero("stab",126,616), vocal=Hero("voice",366,893),score=Score(),
                front=front, path=orbit[front], depth=depth, lane=radius[front]>.9,
                rail=returns, z=z[returns], high=y[returns]>0, right=x[returns]>0,
                corner=np.rint(orbit[returns]), seed=cube.rng.random(len(front)).astype(np.float32),
                t=0., head=.25, speed=0., pull=0., voice=.0, tear=9., kick=9., jet=9.,
                slurp=99., start=0., side=1, way=1, last=.5, cut=0, debris=False)


def add(rgb,i,tone,strength):
    j=np.flatnonzero(strength>.008)
    lit=i[j]
    values=strength[j].astype(np.float32)
    for channel in range(3):
        rgb[lit,channel]+=values*tone[channel]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,head=.25,speed=0.,pull=0.,voice=0.,tear=9.,kick=9.,jet=9.,
                 slurp=99.,start=0.,side=1,way=1,last=.5,cut=0,debris=False,
                 hero=Hero("stab",126,616),vocal=Hero("voice",366,893))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    falsetto=v["vocal"].hear(f.audio,e,f.dt,s.span)
    for key in ("t","tear","kick","jet","slurp"):
        v[key]+=b
    if e.kick:
        v["kick"]=0.
    if e.snap:
        v.update(jet=0.,side=-v["side"])
    if s.drop or f.pad["slurp"].pressed:
        v.update(slurp=0.,start=v["head"],kick=0.,tear=0.,debris=s.drop)
    t,k,q,a=v["t"],v["kick"],v["jet"],v["slurp"]
    act=s.scene%4
    turn=e.beats//8%2
    tug=f.knob["gravity"]
    release=f.pad["escape"].held
    if h.note or (h.on and v["tear"]>.23 and abs(h.pitch-v["last"])>.127):
        v.update(tear=0.,cut=v["cut"]+1,last=h.pitch)
        v["speed"]+=.23+.29*h.pitch
    v["voice"]+=(falsetto.level-v["voice"])*(1-np.exp(-b/.27))
    voice=v["voice"]
    snap=np.exp(-v["tear"]/.38)
    force=min(1.,max(0.,(11-a)/2))
    go=max(s.drive,force)
    # The tighter the orbit, the more the core advances on each downstroke.
    build=max(0.,min(1.,1-s.togo/10))
    target=tug*(.23+.32*go+.38*voice+.19*e.rumble+.37*build)
    if release:
        target=.05
    v["pull"]+=(target-v["pull"])*(1-np.exp(-b/.52))
    pull=v["pull"]
    lurch=v["speed"]*(1-np.exp(-b/.142))
    v["speed"]-=lurch
    if a<7:
        # Exactly three accelerating turns. The last light in is the tail.
        v["head"]=v["start"]+12*(.43+.57*a/7)*a/7
    elif a<10:
        v["head"]=v["start"]+12
    else:
        v["way"]=(-1 if act in (1,3) else 1)
        sway=.16*np.sin(t*1.57)+.19*np.cos(t*.78)
        drift=(.094+.17*go+sway*(.48 if turn else 1.))
        v["head"]+=v["way"]*(b*drift+lurch*(.31+.68*pull))
    way=1 if a<10 else v["way"]
    head=v["head"]%4
    dim=(.23+.77*(1-build))*s.light
    power=.46+.31*go+.26*force
    # At each corner the gas also falls in along the depth of the cube.
    # Heavy kick bends both lower arms. A clap throws off the upper jet.
    i,z=v["rail"],v["z"]
    passing=abs((v["corner"]-head+2)%4-2)
    low=~v["high"]
    kick=abs(z-.78+1.91*min(1.,k))
    swell=.11+.23*e.rumble
    jet=abs(z+.8-2.65*q)
    open_side=(v["right"]==(v["side"]>0))
    add(rgb,i,c["plasma"],low*(kick<swell)*max(0.,1-k)*go)
    add(rgb,i,c["gas"],v["high"]*(jet<.33)*(.36+.64*open_side)*(.39+.61*go))
    accrete=np.clip((.64-passing)*2.6,0,1)
    add(rgb,i,c["rim"],accrete*(z>.56-.86*e.rumble-.46*force)*power)
    add(rgb,i,c["core"],(jet<.14)*v["high"]*open_side*.73)
    # The hole remains pitch black immediately ahead. On the far side,
    # a pair of caustics bend away from the hole with the bass line.
    i,o,depth=v["front"],v["path"],v["depth"]
    delta=(way*(head-o)+2)%4-2
    lag=(delta+.19*depth*pull)%4
    lens=abs(abs(delta)-1.48+.47*e.rumble+.26*e.thump)
    horizon=abs(delta+(.51+.19*pull))
    arcs=(lens<.11+.072*go)*(horizon>.31)
    add(rgb,i,c["plasma"],arcs*(.37+.48*go+.13*voice))
    # Falsetto pulls a second image out of the opposite side of the lens.
    echo=abs((o+head+.54*np.sin(t*.52)+2)%4-2)
    add(rgb,i,c["gas"],(echo<.10+.18*voice)*(horizon>.26)*(.19+.61*voice))
    # Hot inner thread, broken fringe of ionised gas farther out.
    length=.44+1.42*pull+.28*snap
    if a<10:
        length=3.38*min(1.,(10-a)/3)
    fragments=v["debris"] and a>=10 and not release
    if fragments:
        length=2.55
    behind=lag/max(.02,length)
    strands=v["lane"] | (v["seed"]<.22+.28*voice)
    if fragments:
        strands &= np.cos(11*lag-t*1.8)>.06
    mask=(behind<1)&strands&(horizon>.24)
    add(rgb,i,c["plasma"],mask*power*(1-.67*behind))
    add(rgb,i,c["gas"],mask*np.clip(.61-1.34*behind,0,1)*power)
    if a<10:
        add(rgb,i,c["plasma"],mask*(depth<.23)*(1.12-.55*behind))
    # Kick sends a density wave from the core along the luminous strand.
    front=abs(lag-2.55*k)
    add(rgb,i,c["gas"],(front<.21)*(horizon>.24)*go*max(0.,1-k*.86))
    rgb*=dim
    # The round photosphere stretches into a sharp, asymmetric lip.
    # The last chorus leaves just small hot knots on guitar transients.
    radius=(.274+.19*(1-min(1.,pull))+.09*e.thump)*f.knob["star"]
    if a<10:
        radius*=max(0.,1-a/6)
    if fragments:
        radius=.10+.17*snap
    dist=np.sqrt((delta*np.where(delta<0,1.28,.9))**2+(.18*depth)**2)
    ball=np.clip((radius-dist)*17,0,1)
    tip=.28+.59*snap+.19*h.pitch
    lip=(lag<tip)*(horizon>.25)*snap
    if 7<a<10:
        lip*=min(1.,(10-a)/3)
    shine=s.hero_light*(1-.59*build)
    add(rgb,i,c["gas"],ball*shine)
    add(rgb,i,c["core"],(ball*np.clip(1.17-2.9*dist,0,1)+lip*.54)*shine)
    # The hole occludes even the bright lens when it passes in front.
    rgb[i[horizon<.315+.068*voice]]=0.
    rgb*=min(1.,.16+3.7*f.energy)
