"""Too Close. A steel iron travels across peach silk stretched over the top
rail. The singer lifts folds that flatten ahead of the iron. The kick tugs
the cloth, the snare spits steam and the bass heats the sole. At the drop
it stops dead. A coal-black hole eats down the fabric, leaving a burning
rim. The second burn starts from both sides and the two rims meet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Too Close", "artist": "Wilkinson, Detour City", "bpm": 174.0, "seconds": 217}
SWATCHES = {"silk": "#ff714e", "satin": "#ffe3c5", "sole": "#ff1630",
            "steel": "#4678ae", "ash": "#9b2408", "fire": "#ff4903"}
KNOBS = {"heat": Knob(1,.4,1.6), "pleat": Knob(1.,.5,1.7)}
PADS = {"scorch": Pad("fire","fire"), "steam": Pad("hold","steel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Cloth draped over the two shoulders of the cube. Its length across
    # the top continues down both sides. Keep the front selvedge continuous.
    face = np.flatnonzero((z>.72) & ((y>.76)|cube.posts|cube.corners))
    u = np.where(cube.posts | (y<0), np.sign(x)*(2-y), x)
    u[cube.corners] = np.sign(x[cube.corners])*np.where(y[cube.corners]>0,1.,3.)
    outside = (abs(x)> .94) | (y>.94)
    hem = np.flatnonzero(cube.rails & (y<0))
    wing = np.flatnonzero(cube.rails & (y>0) & (abs(z)<.72))
    rear = np.flatnonzero((z<-.72) & (cube.posts | ((y>0)&cube.rails)))
    return dict(score=Score(), vocal=Hero("voice",335,1010), face=face,u=u[face],
                out=outside[face], diag=cube.diagonals[face], inner=np.where(abs(u[face])<1.,y[face]<.93,z[face]<.93),
                hem=hem,x=np.where(abs(x)<abs(z),x,z)[hem],near=z[hem]>.72,back=z[hem]<-.72,
                wing=wing,z=z[wing],right=x[wing]>0,rear=rear,r=u[rear],
                travel=0.,t=0.,hit=9.,steam=9.,burn=99.,edge=1.,low=0.,folds=[],
                where=.6,way=1.,pitch=.5,age=9.,begin=0,count=0,turn=0)


def paint(rgb,led,a,tone):
    k = np.flatnonzero(a>.012)
    rgb[led[k]] += a[k,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(vocal=Hero("voice",335,1010),folds=[],hit=9.,steam=9.,burn=99.,
                 low=0.,travel=0.,t=0.,count=0,age=9.,begin=0,turn=0)
    h = v["vocal"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["hit"] = 0. if e.kick else v["hit"]+b
    if e.snap:
        v["turn"] += 1
    v["steam"] = 0. if e.snap else v["steam"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    if s.drop:
        v["begin"] = e.beats
        v["count"] = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["count"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                             for k,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)) or s.drops
    if s.drop or f.pad["scorch"].pressed:
        v["burn"] = 0.
        v["where"] = .84 if v["where"]>=0 else -.84
        v["edge"] = np.sign(v["where"])
    else:
        v["burn"] += b
    age,kick,snap,t,low = v["burn"],v["hit"],v["steam"],v["t"],v["low"]
    n = e.beats-v["begin"]
    act = (s.scene+v["count"])%4
    twin = v["count"]>0 and v["count"]%2==0
    heat = f.knob["heat"]
    blaze = min(1.,max(0.,(13-age)/4))
    go = max(s.drive,blaze)
    # The heel travels first on alternating passes. Turn round with a
    # small pause. In the last eight beats pin the iron over one shoulder.
    if age>7+min(4,v["count"]):
        v["travel"] += b*(.17+.25*go+.075*low)*(1.35 if act==2 else 1.)
        motion = np.sin(v["travel"])
        v["way"] = 1 if np.cos(v["travel"])>0 else -1
        goal = (.98+.11*min(3,v["count"]))*motion
        if s.togo<8:
            goal = .84*np.sign(v["where"] or 1.)
        v["where"] += (goal-v["where"])*(1-np.exp(-b/.30))
    pos,way = v["where"],v["way"]
    i,u = v["face"],v["u"]
    behind = (pos-u)*way
    # A ripple in the cloth is caught and smoothed by the sole.
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["age"]>.33):
        v["age"],v["pitch"] = 0.,h.pitch
        side = -1 if v["turn"]%2 else 1
        v["folds"] = v["folds"][-3:]+[[0.,side,.55+1.14*h.pitch]]
    fold = np.zeros_like(u)
    for w in v["folds"]:
        w[0] += b
        d = abs(w[1]*u-(w[2]+(1.06 if act in (0,2) else -.84)*w[0]))
        stripe = np.clip((.19*f.knob["pleat"]-d)*17,0,1)
        fold = np.maximum(fold,stripe*max(0.,1-w[0]/2.1))
    satin = (abs(u)<1.24+.48*h.shine+.19*np.sin(1.6*t+u*3))
    flat = (behind>0)&(behind<1.28)
    cloth = satin & (v["out"] | flat) & (abs(behind)>.67)
    paint(rgb,i,cloth*(.35+.28*h.level),c["silk"])
    paint(rgb,i,fold*(1-.84*flat)*(.86+.47*h.level),c["satin"])
    # The pleats run away in depth from the singer's side.
    j,z = v["wing"],v["z"]
    pleat = np.cos((8+act*2)*z+2.6*t+2.1*v["right"]+2*low)
    paint(rgb,j,(pleat>.32)*(.34+.46*h.shine)*(v["right"]==(pos>0)),c["silk"])
    # Bass opens and shuts the folds on both posts. Steam jets from
    # the two sides cross over the shoulders after the backbeat.
    a = abs(u)
    crease = np.cos((a-1)*9-4.9*low+1.7*v["inner"]+1.1*(u>0)*(n//8%2))
    lit = (u>0)==(n//8%2==0)
    paint(rgb,i,(a>1.38)*(crease>.38)*(lit | (act==2))*(.31+.68*low),c["sole"])
    steam = min(1.,max(0.,1.36-snap))
    if f.pad["steam"].held:
        snap,steam = t%1,1.
    puff = np.abs(a-(2.68-1.89*snap))
    paint(rgb,i,(puff<.18)*steam*(.54+.46*go),c["steel"])
    paint(rgb,j,(abs(z-(.74-1.6*snap))<.23)*steam,c["satin"])
    # The lower hem whips out from the kick and buckles in the middle.
    j,x = v["hem"],v["x"]
    d = abs(x-.31*np.sin(t*.57)) if act in (1,3) else abs(x)
    wave = abs(d-(.94-1.18*kick))
    thread = (np.cos(11*d+5.2*low)>.42)&v["near"]
    paint(rgb,j,thread*(.52+.48*low),c["ash"])
    paint(rgb,j,(wave<.27)*(v["near"] | (~v["back"] & (n//16%2==1)))*(.28+.72*go),c["sole"])
    paint(rgb,j,(wave<.105)*v["near"]*go,c["silk"])
    j,r = v["rear"],v["r"]
    paint(rgb,j,(abs(abs(r)-(.53+2.3*kick))<.34)*(r*way>0)*go*.58,c["sole"])
    # The wedge has a blunt steel heel, a short inclined nose and a
    # narrow red-hot underside that widens with the bass.
    toe = -.45+.22*v["inner"]+.14*v["diag"]
    wedge = (behind>toe)&(behind<.56)
    foot = wedge & (v["inner"] | (behind<toe+.12+.23*low))
    rgb[i[wedge]] *= .07
    paint(rgb,i,(wedge&~foot)*(.85+.22*h.level),c["steel"])
    paint(rgb,i,foot*(.82+.4*low)*heat,c["sole"])
    # The burn propagates through the cloth. Cut out the charred middle
    # completely. The glowing rim travels over the folds and around the hem.
    if blaze>0:
        centre = v["edge"]*.84
        distance = abs((a if twin else u)-centre)
        radius = .31+(2.06 if twin else 3.30)*(1-np.exp(-age/4.7))
        rim = distance-radius+.052*np.sin(25*u+3*t)+.09*v["inner"]
        rgb[i[rim<0]] *= 1-blaze
        paint(rgb,i,(abs(rim)<.54)*blaze*heat,c["ash"])
        paint(rgb,i,(abs(rim)<.30)*blaze*heat,c["fire"])
        paint(rgb,i,(abs(rim)<.094)*blaze,c["satin"])
        # Steam continues through the hole in little bursts from the torn edge.
        curl = (rim<-.29) & (rim>-.91) & (abs(rim+.28+snap*.64)<.114)
        paint(rgb,i,curl*steam*blaze,c["silk"])
        paint(rgb,v["wing"],(np.cos(9*z+3*t)>.03)*blaze,c["fire"])
        paint(rgb,v["hem"],(np.cos(7*x-2*t)>.15)*~v["back"]*blaze,c["fire"])
        paint(rgb,v["rear"],(abs(abs(r)-radius)<.42)*blaze,c["sole"])
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*min(1.,.14+3.5*f.energy)
