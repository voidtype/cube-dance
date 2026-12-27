"""Song 2. One leg asleep inside a heavy boot. Two stick taps put two
pinpricks in it. The first shout sends paired yellow needles out through
the knee, and the heel smashes down. Next time both boots stamp and the
needles stab inwards. At the last shout they trade blows diagonally,
then the blood drains away and the pins stay behind."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Song 2", "artist": "Blur", "bpm": 129.85, "seconds": 121}
SWATCHES = {"putty":"#a59092", "pin":"#fffdd9", "blood":"#ff2305",
            "nerve":"#efff00", "bruise":"#8e0019"}
KNOBS = {"sole": Knob(1.,.42,1.55), "sting": Knob(1.,.35,1.6)}
PADS = {"stamp": Pad("fire","blood"), "pierce": Pad("fire","nerve")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    posts = np.flatnonzero(cube.posts)
    soles = np.flatnonzero(cube.rails & (y<0))
    sticks = np.flatnonzero(cube.rails & (y>0))
    lace = np.flatnonzero(cube.corners)
    # Two routes out of a knee, along either end of its post and then across.
    # Use the shorter one. Slightly different lengths on parallel strands.
    dist = []
    for side in (-1,1):
        d = abs(x-side)+abs(z-1)+abs(y)
        d += .25*((abs(x)>.9) ^ (abs(z)>.9))+.12*(abs(y)>.9)
        dist.append(d.astype(np.float32))
    dist.append(np.minimum(*dist))
    return dict(score=Score(),hero=Hero("voice",460,1080),posts=posts,soles=soles,
                sticks=sticks,lace=lace,dist=dist,x=x,y=y,z=z,
                u=np.where(abs(x)<abs(z),x,z),front=np.where(z>.70,1.,.065).astype(np.float32),
                diag=cube.diagonals,stamp=9.,snap=9.,tap=0,shout=0.,bass=0.,
                time=0.,boot=0,side=0,start=0,round=0,pins=[],volley=[],weight=0.)


def add(rgb,i,c,w):
    j = np.flatnonzero(w>.014)
    rgb[i[j]] += c*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",460,1080),pins=[],volley=[],stamp=9.,snap=9.,
                 shout=0.,bass=0.,start=0,round=0,weight=0.,tap=0,boot=0,side=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop:
        v.update(start=e.beats,round=s.drops,weight=1.,boot=0,volley=[])
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["round"] = max(1,sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                                    for i,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.1*s.span))
    n = e.beats-v["start"]
    act = v["round"]
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    loud = phrase in ("chorus","bridge","outro") if phrase else s.storm>.58
    awake = max(float(s.since<8), float(loud)*min(1.,s.drive+.48),.08*s.drive)
    v["weight"] += (awake-v["weight"])*(1-np.exp(-b/.65))
    w = v["weight"]
    go = max(s.drive,.75*e.drive,w)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.105))
    bass = v["bass"]
    v["stamp"] += b
    v["snap"] += b
    if e.kick or s.drop or f.pad["stamp"].pressed:
        v.update(stamp=0.,boot=1-v["boot"])
    if e.snap:
        v.update(snap=0.,tap=1-v["tap"])
        v["pins"] = v["pins"][-3:]+[[0.,(.29 if v["tap"] else -.29)+.12*np.sin(t)]]
    # A rising shout and its answer are independent of the drum transients.
    if h.note or s.drop or f.pad["pierce"].pressed:
        v.update(shout=1.,side=1-v["side"])
        source = 0 if act<2 else v["side"]
        v["volley"] = v["volley"][-1:]+[[0.,source,f.pad["pierce"].pressed]]
    v["shout"] = max(v["shout"]*np.exp(-b/.39),.73*h.level)
    k,snap = v["stamp"],v["snap"]
    # Heel lifts, stamps hard, recoils. The second boot comes alive in the chorus.
    i = v["posts"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    lead = x<0 if act<2 or n//8%2==0 else x>0
    recoil = .6*min(1.,k*3.2)*np.exp(-k*2.3)
    ankle = -.88+recoil+.17*np.sin(t*.86)
    top = .23+.56*bass+.09*np.sin(t*1.8)
    gap = abs(y-ankle)
    shin = (y>ankle)&(y<top)
    depth = np.where(z>0,1.,.055+.025*w)
    # A second, lower pulse at the back gives the stamp some depth.
    if w>.45:
        add(rgb,i,c["blood"],(z<0)*(abs(y+.65-1.1*min(k,1.))<.19)*w*max(0.,.57-.61*k))
    add(rgb,i,c["putty"],shin*lead*depth*(.43+.24*e.thump)*(1-w))
    # Blood races up the veins in two jagged columns. Bass spreads them apart.
    pump = abs(y-.42*np.sign(x)*np.sin(t*1.57)-.16*(abs(x)>.9))
    vein = abs(pump-.51*bass)<.09+.038*w
    add(rgb,i,c["blood"],vein*depth*(.07+.93*w)*(.58+.42*go))
    add(rgb,i,c["bruise"],shin*(~vein)*(abs(x)>.9)*depth*w*.55)
    add(rgb,i,c["blood"],(gap<.12+.15*e.thump)*depth*(.27+.73*go)*(lead| (w>.43)))
    for pin in v["pins"]:
        pin[0] += b
        loc = pin[1]+.20*np.sin(t*1.9+pin[0])
        add(rgb,i,c["pin"],(abs(y-loc)<.052)*lead*(z>0)*max(0.,1-pin[0]/3.))
    v["pins"] = [p for p in v["pins"] if p[0]<3.]

    # Two drumsticks scissor from the ends of the lintel on the snare.
    i = v["sticks"]
    u = v["u"][i]
    d = u*(1-2*v["tap"])+.81-1.55*min(1.,snap*1.7)
    near = v["front"][i]
    add(rgb,i,c["putty"],(abs(d)<.385)*near*max(0.,1-snap)*1.3)
    add(rgb,i,c["pin"],(abs(d)<.096)*near*max(0.,1-1.2*snap))
    teeth = (abs(u*3.1-np.rint(u*3.1))<.155)
    add(rgb,i,c["blood"],teeth*near*(.085+.88*w)*(.4+.6*e.crack))

    # The sole unrolls from heel to toe. Every second kick leaves a reverse tread.
    i = v["soles"]
    u = v["u"][i]*(1-2*v["boot"])
    near = v["front"][i]
    toe = -1.+min(2.,k*5.8)+.46
    print_ = (u<toe)&(u>toe-1.85*f.knob["sole"])
    tread = abs(u*3.45-np.rint(u*3.45))<.255
    add(rgb,i,c["blood"],print_*near*(tread | (k<.32))*max(.2*w,1-k)*1.3)
    add(rgb,i,c["nerve"],(abs(u-toe)<.135)*near*(.5+.5*w))
    add(rgb,i,c["bruise"],tread*near*(.18+.48*bass*w))
    i = v["lace"]
    heel = v["y"][i]<0
    pair = (v["x"][i]>0)==bool(v["boot"])
    if act>=3 and n//8%2:
        pair = pair ^ heel
    active = (pair | (s.since<2)) & (v["z"][i]>0)
    add(rgb,i,c["blood"],active*np.where(heel,.23+.77*e.thump,.25+.73*e.crack)*(.15+.85*w))
    add(rgb,i,c["nerve"],(~pair)*v["diag"][i]*v["front"][i]*w*v["shout"])
    rgb *= s.light*(.12+.88*min(1.,max(0.,s.togo/8)))*(1-.25*v["shout"]*w)

    # Two sharp points per shout with long yellow shafts. In round two they
    # stab back into the leg. The last round fires from both knees at once.
    for dart in v["volley"]:
        age,source,manual = dart
        dart[0] += b
        reach = .32+3.9*age
        if act==2 and n//8%2==0:
            reach = 3.16-2.68*age
        dist = v["dist"][source]
        if act>=3 and n//16%2==0 or s.since<1.5:
            dist = v["dist"][2]
        trail = (reach-dist)*(-1 if act==2 and n//8%2==0 else 1)
        tip = abs(abs(trail-.325)-.325)
        strength = max(0.,min(1.,(1.33-age)*2))*(1. if manual else .06+.94*w)
        width = .176*f.knob["sting"]
        j = np.flatnonzero(tip<width)
        glow = strength*s.hero_light*v["front"][j]*.92
        needle = np.minimum(1.,(width-tip[j])*11)
        rgb[j] += (needle*glow)[:,None]*c["nerve"]
        pin = tip[j]<.045
        rgb[j[pin]] += glow[pin,None]*c["pin"]
    v["volley"] = [q for q in v["volley"] if q[0]<1.33]
    rgb *= min(1.,.17+3.2*f.energy)
