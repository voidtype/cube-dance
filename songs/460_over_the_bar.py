"""Take Me Higher. A lemon seat rocks under two silver chains. Each sung attack
lifts it higher and pulls two ivory handgrips down the links. The shadow stretches
across the floor as the kick pushes off. On the drop the seat vaults the bar,
winding the chains round the roof. Then two seats fly past each other, and on
the last run one takes the whole front while its twin swings behind it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Take Me Higher","artist":"Rova","bpm":176.0,"seconds":179}
SWATCHES = {"seat":"#ffdf00","grip":"#fffbd3","chain":"#aabaff",
            "shadow":"#5117df","hinge":"#3842cf"}
KNOBS = {"swing":Knob(1.,.4,1.55),"links":Knob(1.,.5,1.55)}
PADS = {"vault":Pad("fire","seat"),"twin":Pad("toggle","chain")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Signed arc length in edge units, zero at the middle of the floor.
    w = np.maximum(abs(x),abs(y))+.0001
    u = np.where(abs(x)>abs(y),np.sign(x)*(1+y/w*.5),
                 np.where(y<0,x/w*.5,np.sign(x)*2-x/w*.5)).astype('f')
    faces = []
    for sign in (1,-1):
        i = np.flatnonzero((z*sign>.76) & (cube.posts | cube.corners | (abs(x)<.81)))
        faces.append((i,u[i],(abs(x[i])+abs(y[i])-1.78)*.38))
    depth = np.flatnonzero(cube.rails & (abs(x)>.81) & (abs(z)<.82))
    floor = np.flatnonzero((y<-.8)&(z>.78))
    return dict(score=Score(),hero=Hero("voice",330,1040), faces=faces,
                depth=depth, high=y[depth]>0, side=np.sign(x[depth]), d=(1-z[depth])/2,
                floor=floor, x=x[floor], angle=0., push=0., note=9., toss=99.,
                kick=9., clap=9., lift=.14, origin=0, lap=0, t=0., pitch=.5)


def paint(rgb,i,col,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]] += col*a[j,None]


def wrap(u):
    return u-4*np.rint(.25*u)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1040), angle=0.,push=0.,lift=.14,note=9.,
                 kick=9.,clap=9.,toss=99.,origin=0,lap=0,t=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    for k in ("kick","clap","note","toss"):
        v[k]+=b
    if e.kick: v["kick"]=0.
    if e.snap: v["clap"]=0.
    if h.note:
        v.update(note=0.,pitch=h.pitch,push=min(1.,v["push"]+.42))
    if s.drop:
        v.update(origin=e.beats,lap=s.drops,kick=0.,clap=0.,angle=0.)
        if f.track and f.track.phrase:
            v["lap"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    if s.drop or f.pad["vault"].pressed:
        v["toss"]=0.
    age=v["toss"]
    flight=max(0.,min(1.,(10-age)*.5))
    drive=max(s.drive,flight)
    n=e.beats-v["origin"]
    lap=v["lap"]
    twist=(n//8)%2
    act=(s.scene+lap)%3
    twin=f.pad["twin"].active or (lap==2 and drive>.45) or (n//16%2 and s.storm>.68)
    way=-1 if lap==2 else 1
    v["push"]*=np.exp(-b/2.7)
    v["lift"]+=(min(1.55,.13+.44*drive+.45*e.lift+.32*v["push"]+.22*h.level)-v["lift"])*(1-np.exp(-b/.8))
    v["angle"]+=b*np.pi*(.22+.25*drive+.065*e.rumble)
    swing=min(1.76,v["lift"]*f.knob["swing"])*np.sin(v["angle"])
    if age<8:
        # Four beats to clear the bar, two backflips on the third chorus.
        swing=age*(1. if lap>=3 else .5)
    elif s.storm>.65 and act==2:
        swing=v["angle"]*.66
    seat=way*swing
    voice=max(h.level,np.exp(-v["note"]/.52))
    k,snap=v["kick"],v["clap"]
    kick=max(0.,1-k/1.1)
    slap=max(0.,1-snap/1.35)
    low=e.rumble
    build=min(1.,max(0.,s.togo/8))
    power=(.36+.38*drive+.23*flight)*(.24+.76*build)*s.light
    # The projected shadow slides and splits where the shoes push off.
    x=v["x"]
    shade=abs(x-.55*np.sin(seat*1.57))
    paint(rgb,v["floor"],c["shadow"],(shade<.39+.6*low)*power*.89)
    paint(rgb,v["floor"],c["hinge"],(abs(shade-1.2*min(k,1))<.18)*kick*drive)
    # Overhead axle recoils on the snare. The bass pulls the two skids
    # towards us, and the kick shoots yellow soles back along them.
    i,d,side,high=v["depth"],v["d"],v["side"],v["high"]
    axle=abs(d-.24-.12*side*np.sin(v["angle"])-.33*slap)
    pad=abs(d-.72+.42*low+.11*side*(1-2*twist))
    paint(rgb,i,c["hinge"],high*(axle<.09+.14*flight)*power)
    paint(rgb,i,c["chain"],high*(abs(d-.92*min(snap,1))<.19)*slap*drive)
    paint(rgb,i,c["shadow"],(~high)*(pad<.08+.11*low)*power)
    paint(rgb,i,c["seat"],(~high)*(abs(d-k)<.14)*kick*drive)
    if flight:
        paint(rgb,i,c["seat"],high*(abs(d-.5-.33*np.sin(age*3.14+side))<.20)*flight)
    rgb*=s.light*(.32+.68*build)
    for back,(i,u,rod) in enumerate(v["faces"]):
        if back and not (flight or twin or (act==0 and drive>.6)): continue
        centre=seat if not back else -seat+.26*np.sin(v["angle"]*.5)
        if back and lap>=3: centre+=2
        strength=power*(.32 if back else 1.)
        # The links feed over the pivot as the seat rises. A snare sends
        # a shiver down both chains. The inside and outside rods alternate.
        dist=abs(wrap(u-centre))
        feed=dist-.27
        reach=.69+.21*low+.32*flight+.17*slap
        if twin: reach=.64
        q=(feed+.09*np.sin(v["angle"])+rod*(1-2*twist))*6.6
        link=(abs(q-np.rint(q))<(.185+.045*low)*f.knob["links"])
        chain=(feed>.02)&(feed<reach)
        paint(rgb,i,c["chain"],chain*link*strength*(.46+.22*slap))
        paint(rgb,i,c["hinge"],chain*(~link)*strength*(.22+.2*low)*(rod>.028))
        paint(rgb,i,c["chain"],chain*(abs(feed-reach+snap*1.18)<.115)*slap*strength)
        if back and not (twin or flight or act==0): continue
        if twin: dist=np.minimum(dist,2-dist)
        half=.20+.068*voice+.09*flight
        light=(.83+.31*voice+.22*flight)*(.24 if back else 1.)*s.hero_light*(.48+.52*build)
        board=dist<half
        rgb[i[board]]=c["seat"]*light
        paint(rgb,i,c["grip"],(abs(dist-half-.04)<.035)*light)
        if not back:
            grip=abs(dist-half-.12-(.51+.32*v["pitch"])*min(1.,v["note"]))
            paint(rgb,i,c["grip"],(grip<.084)*voice*light)
    rgb*=min(1.,.14+3*f.energy)
