"""Sleep Paralysis. A cold room outlined in one dead straight line. Five
fingertips try to move to the high synth, barely leaving the front corner.
The clap exposes a missing post, closer each time. The kick drives the roof
down and the sub presses from underneath. On the drop they trap a violet
slit between them. One finger escapes. Later the room buckles diagonally,
then closes sideways, with the hand pulling against the opposite wall.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Sleep Paralysis","artist":"Sidewalks and Skeletons","bpm":125.0,"seconds":206}
SWATCHES = {"ash":"#6a849f","bruise":"#4106ba","slit":"#a512ff","cold":"#b8d5ff","nerve":"#f8f5ff"}
KNOBS = {"Weight":Knob(1,.5,1.45),"Strain":Knob(1,.3,2)}
PADS = {"Crush":Pad("fire","slit"),"Escape":Pad("hold","nerve")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # The outside chord of each beam, including the turns on the corner pieces.
    rim = np.flatnonzero((abs(cube.xyz)>1.26).sum(axis=1)>=2)
    face = np.flatnonzero(z>.75)
    posts = np.flatnonzero(cube.posts | (cube.corners & ~cube.diagonals))
    rails = np.flatnonzero(cube.rails)
    # One curled hand spanning the turn from front rail to front post.
    hand = np.where(abs(x)>abs(y),y+1,abs(x)-1)
    return dict(score=Score(),hero=Hero("lead",345,1130),rim=rim,face=face,hand=hand[face],
                x=x,y=y,z=z,posts=posts,rails=rails,depth=np.where(z>.72,1.,.45).astype(np.float32),
                line=np.where(abs(x)<abs(z),x,z).astype(np.float32),
                near=g.near,lace=np.flatnonzero(cube.diagonals),clock=0.,k=9.,a=9.,low=0.,
                trapped=99.,steps=0,start=0,age=9.,pitch=.4,jerk=np.zeros(5),side=-1)


def put(rgb,i,tone,b):
    j = np.flatnonzero(b>.015)
    if j.size:
        ix,amt = i[j],b[j].astype(np.float32)
        for ch in range(3):
            rgb[ix,ch] += tone[ch]*amt


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",345,1130),trapped=99.,k=9.,a=9.,steps=0,start=0,age=9.,attack=0)
        v["jerk"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    t = v["clock"]
    v["trapped"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["a"] = 0. if e.snap else v["a"]+dt
    if e.snap:
        v["steps"] += 1
    if s.drop or f.pad["Crush"].pressed:
        v.update(trapped=0.,start=e.beats,steps=0,side=1 if s.drops%2==0 else -1)
        v["jerk"][2] = 1.
    q = v["trapped"]
    pin = min(1.,max(0.,(12-q)/3))
    go = max(pin,s.drive)
    if not s.drops and s.togo<33 and not pin:
        go *= .085
    k,a = v["k"],v["a"]
    n = e.beats-v["start"]
    lean = 1-2*(n//8%2)
    if s.drop:
        v["attack"] = s.drops
        if f.track and f.track.phrase:
            v["attack"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
        v["side"] = 1 if v["attack"]%2==0 else -1
    act = (s.scene+max(0,v.get("attack",0)-1))%3
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.12))
    bass = v["low"]
    # A single absent upright. Move the occlusion only in the instant
    # of a clap, when the other uprights show their inner outlines.
    shadow = (0,4,5,1)[min(3,v["steps"]//2)] if not s.drops or s.togo<16 else (0,5,4,1)[v["steps"]%4]
    i = v["rim"]
    mask = (v["near"][i]&5)!=shadow
    put(rgb,i,c["ash"],mask*(.30+.075*go)*np.where(v["z"][i]>.7,1.,.29)*(1-.86*pin))
    i = v["lace"]
    put(rgb,i,c["cold"],(v["near"][i]&5!=shadow)*v["depth"][i]*max(0.,1-a*2)*(.36+.52*go))
    x,y,z = v["x"],v["y"],v["z"]
    # The roof comes down first on the kick. On the second attack the
    # two ends miss their stops and on the third the walls turn inward.
    i = v["posts"]
    row = y[i]
    depth = v["depth"][i]
    side = np.sign(x[i])
    weight = f.knob["Weight"]
    center = -.23-.22*np.sin(.39*t)*lean
    if act==1:
        center = -.12+.42*side*np.sin(t*1.57)*lean
    if act==2:
        center = .24*side*lean
    descent = min(1.,k*3.)
    force = min(1.,max(0.,1.35-k))
    crush = max(pin*min(1.,q*1.9),descent*force*.74)*weight
    top = .78-(.78-center)*min(.98,crush)
    bottom = -.82+(.76+center)*min(1.,(.28+.81*bass+.36*pin)*weight)
    dent = .13*np.exp(-a*4)*lean*side
    top = top+dent
    d = row-top
    b = bottom-row
    exposed = ((v["near"][i]&5)!=shadow)|bool(pin)
    ink = depth*exposed*(.13+.87*go)
    put(rgb,i,c["bruise"],(d>0)*(d<.23+.16*force)*ink)
    put(rgb,i,c["cold"],(abs(d)<.055+.046*force)*ink*(.38+.56*force))
    put(rgb,i,c["slit"],(b>0)*(b<.115+.31*bass)*ink*(.52+.48*bass))
    if a<.82:
        slice_ = abs(row-(.76-1.87*a)*lean*side)<.14
        put(rgb,i,c["cold"],slice_*ink*(1-a)*.68)
    if pin:
        slit = abs(row-center)
        put(rgb,i,c["slit"],(slit<.19)*pin*depth)
        put(rgb,i,c["nerve"],(slit<.033)*pin*depth)
    # The ends of the bed fold into the same narrow opening. Alternate
    # the direction of the pressure every sixteen beats.
    i = v["rails"]
    u = v["line"][i]
    r = abs(u-.23*np.sin(t*.79)*np.sign(y[i])) if n//16%2 else abs(u)
    inside = .76-.65*min(1.,k*2.5) if k<1 else .11
    seam = abs(r-inside)
    floor = y[i]<0
    active = v["depth"][i]*go*np.where((z[i]>.7)|(x[i]*lean>0),1.,.32)
    put(rgb,i,c["bruise"],floor*(abs(r-(.12+.52*bass))<.15)*active*.88)
    put(rgb,i,c["cold"],(~floor)*(seam<.14)*active*force*.69)
    put(rgb,i,c["slit"],floor*(seam<.115)*active*force)
    if pin:
        aperture = abs(u-(.53*np.sin(q*1.57)*np.sign(y[i]) if act==2 else 0.))
        edge = abs(aperture-(.06+.64*np.exp(-q*3)+.28*e.thump))
        put(rgb,i,c["slit"],(edge<.165)*v["depth"][i]*pin*.97)
        put(rgb,i,c["cold"],(edge<.046)*v["depth"][i]*pin*.6)
    rgb *= s.light*(.18+.82*max(0.,min(1.,s.togo/8)))*(1-.18*h.shine)
    # Five separate fingers, one per pitch interval. A short white knuckle
    # and a much longer purple tendon. One finally pulls free of the corner.
    v["age"] += dt
    v["jerk"] *= np.exp(-dt/.53)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["age"]>.23):
        v["age"],v["pitch"] = 0.,h.pitch
        v["jerk"][min(4,int(h.pitch*5))] = 1.
    i = v["face"]
    hand = v["hand"]
    here = (x[i]*v["side"]>0)&(y[i]<.78)
    free = 1. if f.pad["Escape"].held else pin*min(1.,q*1.6)
    for j,muscle in enumerate(v["jerk"]):
        strain = muscle*f.knob["Strain"]
        at = -.74+.144*j+.024*np.sin(t*13+j)*(.28+strain)
        at += .16*strain
        if j==4:
            at += free*(1.01+.39*np.sin(t*1.57))
        gap = at-hand
        put(rgb,i,c["slit"],here*(gap>0)*(gap<.32+.16*strain)*muscle*.73*s.hero_light)
        put(rgb,i,c["nerve"],here*(abs(gap)<.03+.048*strain)*(.73+.48*muscle)*s.hero_light)
    rgb *= min(1.,.28+f.energy*4)
