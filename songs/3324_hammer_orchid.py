"""I Need Your Love. An amber wasp courts a maroon hammer orchid. Each vocal
attack sends him darting closer, wings open, until the hinge takes his weight.
At the drop the flower flips him over the corner into a brilliantly yellow
pollen pad. He shakes out a trail of gold, then falls for the next one. The
second drop springs two traps, and the last sets off all four in succession."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"I Need Your Love (feat. Ellie Goulding)", "artist":"Calvin Harris, Ellie Goulding",
        "bpm":125.04, "seconds":234}
SWATCHES = {"lip":"#f00354", "wine":"#850037", "stem":"#0cb377",
            "wasp":"#ff6900", "pollen":"#ffdf21", "wing":"#fff5ba"}
KNOBS = {"flutter":Knob(1.,.3,1.8), "dust":Knob(1.,.3,1.65)}
PADS = {"spring":Pad("fire","pollen"), "swarm":Pad("hold","wasp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero((z>.72) & (cube.corners | cube.posts | (abs(x)<abs(z))))
    j = np.flatnonzero(z<=.72)
    # Unit intervals are consecutive edges of the front, from top left.
    a,b = x[i],y[i]
    m = np.maximum(abs(a),abs(b))
    u = np.where(abs(a)>abs(b),np.where(a>0,1.5-.5*b/m,3.5+.5*b/m),
                 np.where(b>0,.5+.5*a/m,2.5-.5*a/m)).astype(np.float32)
    near = np.rint(u).astype(int)%4
    return dict(hero=Hero("voice",315,910),score=Score(),i=i,j=j,u=u,near=near,
                arm=u-np.rint(u),outer=(m>.91)&(z[i]>.91),
                grain=cube.rng.random(len(i)).astype(np.float32),lace=cube.diagonals[i],
                path=np.where(cube.posts[j],y[j],np.where(abs(x[j])<abs(z[j]),x[j],z[j])),
                back=z[j]<-.73,high=y[j]>0,post=cube.posts[j],side=x[j]>0,
                clock=0.,spring=99.,note=9.,kick=9.,snap=9.,wing=0.,dart=0.,angle=0.,
                insect=3.4,seat=0,bass=0.,start=0,visit=0,age=0.,
                dust=np.zeros(len(i),np.float32),pitch=.5)


def wrap(d):
    return d-4*np.rint(d*.25)


def patch(d,w):
    return np.clip(.5+(w-np.abs(d))*42,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["dust"].fill(0)
        v.update(hero=Hero("voice",315,910),clock=0.,spring=99.,note=9.,kick=9.,snap=9.,
                 wing=0.,dart=0.,angle=0.,insect=3.4,seat=0,bass=0.,start=0,
                 visit=0,age=0.,pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["spring"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    if h.note or (h.on and v["note"]>.31 and abs(v["pitch"]-h.pitch)>.23):
        v.update(note=0.,pitch=h.pitch)
        v["dart"] += (.18+.26*h.pitch)*(-1 if f.reverse else 1)
    if s.drop:
        v.update(start=e.beats,visit=s.drops)
        if f.track and f.track.phrase:
            v["visit"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases)
                             if p.time<=(f.track.elapsed or 0)+.25*s.span)
    n = e.beats-v["start"]
    visit = v["visit"]
    act = (s.scene+visit)%3
    # A fresh lure after every impact. In a build the last one waits.
    if v["age"]>4 and v["spring"]>3.8 and s.togo>10 and (e.beat or h.note):
        v["seat"] = (v["seat"]+(1 if act!=2 else -1))%4
        v["age"] = 0.
    auto = visit and s.storm>.54 and s.drive>.45 and v["spring"]>7.4 and v["age"]>3.1 and e.kick and s.togo>12
    if s.drop or f.pad["spring"].pressed or auto:
        v["spring"],v["age"] = 0.,0.
    t,k,jump = v["clock"],v["kick"],v["spring"]
    hit = float(np.exp(-k/.42))
    voice = float(max(h.level,np.exp(-v["note"]/.33)))
    build = min(1.,max(0.,s.togo/9))
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(burst,s.drive)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.15))
    bass = float(v["bass"])
    v["wing"] += b*f.knob["flutter"]*(1+go+voice)*np.pi
    kick = min(1.2,k*1.15)
    way = 1 if n//8%2 else -1
    # Curling leaves on the depth rails. A kick sends sap up the stems.
    i = v["j"]
    d = v["path"]
    active = (~v["back"] | v["post"]) & ((v["side"]==(way>0)) | (burst>.5))
    curl = np.cos(8*d+way*t*1.1+v["high"]*2)
    leaves = (curl>.68)*active*(.25+.55*go)*(.62+.38*bass)
    shoot = patch(d+1-2*kick,.18+.09*go)*v["post"]*max(0.,1-k*.74)
    bud = patch(d-.47*np.sin(t*.81),.14+.12*bass)*(~v["post"])*v["high"]*active
    for ch in range(3):
        rgb[i,ch] = (c["stem"][ch]*(leaves+shoot)+c["lip"][ch]*bud*(.25+.58*go)
                     +c["pollen"][ch]*shoot*.46)

    i,u,at = v["i"],v["u"],v["near"]
    seat = v["seat"]
    arm = v["arm"]
    # Hinges turn in opposite directions at the two ends of each post.
    side = np.array([-1,1,-1,1],np.float32)
    sign = side[seat]
    swing = min(1.,jump/.72)
    stroke = float(.5-.5*np.cos(np.pi*swing))*min(1.,max(0.,(3.75-jump)/1.5))
    second = visit>=2 or f.pad["swarm"].held
    multi = (visit>=3 and jump<5) or f.pad["swarm"].held
    delay = (np.arange(4)-seat)%4
    local = np.maximum(0.,jump-delay*.56) if multi else np.full(4,jump)
    fold = .5-.5*np.cos(np.pi*np.minimum(1.,local/.72))
    fold *= np.clip((3.75-local)/1.5,0,1)
    focus = (delay==0) | ((delay==2)&second) | multi
    fold *= focus
    waiting = delay==(1 if act!=2 else 3)
    live = np.where(focus,1.,np.where(waiting,.12+.48*go,.065+.42*burst)).astype(np.float32)
    wind = .06*np.sin(t*(.84+.3*go)+np.arange(4)*1.7)
    centres = (side*((.32+wind)*(1-2*fold))).astype(np.float32)
    a = arm-centres[at]
    power = live[at]
    # One clean stem and a fleshy lip with a freckled underside.
    stalk = (arm*side[at]>0)&v["outer"]&(power>.18)
    sap = patch(abs(arm)-(.5-.56*kick),.095)*max(0.,1-k)*go
    green = (stalk*(.42+.38*power)+sap*(arm*side[at]>0)*(.24+.68*power))
    size = .088+.047*bass+.03*hit+.035*burst
    lip = patch(a,size)*power*(.7+.3*v["grain"])
    dark = patch(a+.054*side[at],size*1.23)*power*(1-lip)
    # Clap splits the pollen sacs. The kick drives a second, longer
    # cloud down both neighbouring rails when the hammer hits.
    shock = patch(abs(arm)-v["snap"]*.93,.087)*max(0.,1-v["snap"]*1.4)
    pad = (arm*side[at]<0)&(abs(arm)<.16+.10*bass)&v["lace"]
    yellow = pad*(.21+.56*go)*power+shock*(.19+.38*go)*power*(arm*side[at]<0)
    age = local.astype(np.float32)[at]
    grain = v["grain"]
    dust = v["dust"]
    dust *= np.exp(-b/.72)
    if jump<6:
        cloud = patch(abs(arm)-.24-(age-.64)*(.17+.38*grain),.18)
        cloud *= (age>.32)*(age<2.2)*focus[at]*(grain>.47)
        np.maximum(dust,cloud,out=dust)
    yellow += dust*f.knob["dust"]*.93
    # A single wasp. Note attacks push him round the front, then he
    # spirals in and rides the lip all the way over the corner.
    move = v["dart"]*(1-np.exp(-b/.14))
    v["dart"] -= move
    v["angle"] += move+b*(.09+.19*go)
    approach = max(1-build,min(.92,max(0.,(v["age"]-1)/3)))
    target = seat+centres[seat]
    free = v["angle"]+.23*np.sin(t*1.57)
    dest = free+wrap(target-free)*approach
    if jump<1.1:
        dest = seat+sign*.32*(1-2*stroke)
    elif jump<3.3:
        dest = seat-sign*(.32+.38*(jump-1.1)+.13*np.sin(jump*9))
    v["insect"] += wrap(dest-v["insect"])*(1-np.exp(-b/(.068 if jump<1.1 else .16)))
    gap = abs(wrap(u-float(v["insect"])))
    if second and (jump<4 or n//16%2 or f.pad["swarm"].held):
        gap = np.minimum(gap,2-gap)
    wings = float(.181+.079*np.sin(v["wing"])**2)
    stripe = patch(gap,.115+.024*voice)*(abs(gap-.067)>.022)
    ivory = patch(gap-wings,.026+.028*voice)*(.52+.43*voice)
    if jump<4:
        np.maximum(dust,(gap<.11)*(grain>.36)*.9,out=dust)
    rgb *= s.light*(.14+.86*build)
    world = s.light*(.21+.79*build)*(1-.24*voice)*np.clip((gap-wings-.054)*18,0,1)
    star = s.hero_light*(.52+.48*build)
    for ch in range(3):
        rgb[i,ch] = ((green*c["stem"][ch]+lip*c["lip"][ch]+dark*c["wine"][ch]+yellow*c["pollen"][ch])*world
                     +(stripe*1.22*c["wasp"][ch]+ivory*c["wing"][ch])*star)
    rgb *= min(1.,.16+3*f.energy)
