"""A preserved thing behind thick glass. Knuckles magnified in sulphur
float up and down the jar. Every burr of bass adds a joint to the hand.
At the drop the cap unscrews and the fluid drains, revealing fingers
long enough to reach around the outside. Next time they prise it open
from underneath and two sets of knuckles close over the same edge."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"08. Black Sun Empire & Noisia - Hideous", "artist":"", "bpm":174.0, "seconds":293}
SWATCHES = {"sulphur":"#e7d00e","bile":"#9ba900","bruise":"#a02294",
            "tissue":"#ff68ac","bone":"#fff2d9"}
KNOBS = {"joints":Knob(1,.6,1.6), "lens":Knob(1,.5,1.55)}
PADS = {"unseal":Pad("fire","sulphur"), "clench":Pad("hold","bone")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Fingers are folded over a lip. Inside the corner they fork, one
    # along the face and another receding down the side of the jar.
    face = z>.72
    i = np.flatnonzero(face | (cube.rails & (abs(x)>.8) & (z>-.6)))
    side = np.abs(z[i])<np.abs(x[i])
    along = np.where(cube.posts[i],0,np.where(side,1-z[i],1-abs(x[i])))
    edges = []
    for top in (False,True):
        j = np.flatnonzero(cube.rails & ((y>0)==top))
        u = np.where(abs(x[j])>abs(z[j]),np.sign(x[j])*(2-z[j]),
                     np.where(z[j]>0,x[j],4-x[j]))
        edges.append((j,u.astype('f'),np.where(z[j]>.65,1.,.46).astype('f')))
    return dict(score=Score(), growl=Hero("bass",55,238), ends=edges,
                i=i, y=y[i], sign=np.sign(x[i]), z=z[i], fork=along.astype('f'),
                front=face[i], lace=cube.diagonals[i], lane=cube.rng.random(cube.n)[i].astype("f"),
                open=99., time=0., flip=1, curl=0., want=0., joint=0, claw=9.,
                kick=9., crack=9., turn=0., start=0, second=False, free=0.)


def paint(rgb,idx,tone,power):
    j = np.flatnonzero(power>.015)
    where,light = idx[j],power[j]
    for channel in range(3):
        rgb[where,channel] += tone[channel]*light


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(open=99.,kick=9.,crack=9.,claw=9.,free=0.,curl=0.,want=0.,
                 growl=Hero("bass",55,238),start=0,second=False)
    h = v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    for key in ("kick","crack","claw","open"):
        v[key] += b
    if s.drop:
        v.update(start=e.beats,second=s.drops%2==0)
        if f.track and f.track.phrase:
            k = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                    for n,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.2)
            if k:
                v["second"] = k%2==0
    if s.drop or f.pad["unseal"].pressed:
        v.update(open=0.,free=1.,joint=0,flip=1)
    n = e.beats-v["start"]
    act = (s.scene+2*v["second"])%4
    elapsed = v["open"]
    burst = min(1.,max(0.,(11-elapsed)/3))
    go = max(burst,s.drive)
    v["free"] += ((float(s.drops>0 and s.calm<5 or elapsed<12))-v["free"])*(1-np.exp(-b/3))
    free = v["free"]
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap or s.drop:
        v["crack"] = 0.
        v["flip"] *= -1
    if h.note or s.drop or f.pad["clench"].pressed:
        v["joint"] = (v["joint"]+1)%5
        v["claw"] = 0.
        v["want"] = (h.pitch-.4)*.75 + .14*(-1)**v["joint"]
    v["curl"] += (v["want"]-v["curl"])*(1-np.exp(-b/.18))
    v["turn"] += b*(.24+.94*go*h.level)
    grip = max(float(f.pad["clench"].held),np.exp(-v["claw"]/.36),.52*h.level)
    hit,snap = v["kick"],v["crack"]
    i,y,x,z = v["i"],v["y"],v["sign"],v["z"]
    # The meniscus tilts. Fluid trapped against the glass leaves little
    # round bubbles and, as the seal goes, long streaks on alternate strips.
    level = .21+.41*np.sin(.33*t)+.14*np.sin(t*.79)*x
    if elapsed<9:
        level = 1.12-2.45*min(1.,elapsed/4)**1.55+.16*x
    depth = level-y
    wet = (1-free) if elapsed>=9 else 1.
    film = np.clip(depth*9,0,1)*np.clip((.69-depth)*4,0,1)
    speck = v["lane"]
    cloud = film*(.24+.17*np.sin(7*y+3*x+t*.7))*(speck>.21)
    bubbles = (speck>.93)*(depth>.08)*np.square(np.cos(7*y-.95*t+20*speck))
    paint(rgb,i,c["bile"], (cloud+bubbles*.66)*wet)
    paint(rgb,i,c["sulphur"], (abs(depth)<.082)*(.47+.27*e.thump)*wet)
    # Concentric dents from the kick in the bottom, a torn screw
    # thread spinning round the lid on snares.
    for top,(j,u,bright) in enumerate(v["ends"]):
        if top:
            thread = (u*(1.5 if n//8%2 else 2)+v["turn"]*.47+min(elapsed,5)*1.6)
            teeth = (abs(thread-np.rint(thread))<.14)
            lid = np.abs(u-.69*v["flip"]+4)
            rip = abs(lid-4-2.8*min(1.,snap))<.39
            mark = teeth*(.24+.29*e.air+.28*burst)+rip*max(0.,1-snap)*.65
            paint(rgb,j,c["sulphur"]*(1-free)+c["bruise"]*free,mark*bright*(.52+.48*go))
        else:
            r = abs(u+.37*v["flip"])
            ring = abs(r-.18-2.35*hit)<.32+.16*burst
            pool = np.cos(6*r+2.1*v["turn"])>.36
            mark = pool*(.24+.39*e.rumble)*(.45+.55*go)+ring*max(0.,1-hit*.74)*.78
            paint(rgb,j,c["sulphur"] if free<.5 else c["bruise"],mark*bright)
            paint(rgb,j,c["tissue"],ring*bright*max(0.,1-hit)*go*.59)

    # Bent lengths measured from either rim. Different focal lengths
    # magnify the joints on the near glass and compress the ones behind it.
    orient = -1 if act in (1,2) else 1
    if n//16%2:
        orient *= x
    d = 1-y*orient + v["fork"]*np.sign(-y*orient)
    if act==3 and free>.4:
        d = np.minimum(d,2-d)
    lead = (x==v["flip"])
    large = .22*np.sin(t*.44+x)+v["curl"]*x
    bend = d+large+.23*(1-go)*np.sin(1.45*d+v["turn"])
    reach = .62+.71*free+.58*e.rumble+.38*grip+.19*lead
    if elapsed<5:
        reach += .89*min(1.,elapsed*.74)
    if act==3 and free>.4:
        reach *= .56
    # One by one the distal joints push past the lip. Bone, dark gap,
    # thin coloured cartilage, then another larger bone.
    # Bulbous first joint and rapidly shrinking fingertips. The first
    # opening tears the lid sideways instead of simply lifting it.
    if s.drops and not v["second"] and elapsed<8 and act==0:
        bend += .17*x*np.sin(elapsed*2.3)
    tooth = (bend+.16*lead)*f.knob["joints"]*(1.54-.56*free+.46*abs(bend))
    count = np.rint(tooth)
    gap = abs(tooth-count)
    active = (count==v["joint"]-1) | (lead & (count==v["joint"]%3))
    lens = (.125+.075*lead+.048*burst+.102*grip*active+.048*(count==0))*f.knob["lens"]
    show = np.clip((reach-bend)*12,0,1)*np.clip((bend+.56)*7,0,1)
    show *= np.where(v["front"],1.,(.12+.46*free)*(z>-.62))
    tendon = (gap>lens+.10)&(gap<lens+.21)&(~v["lace"])
    paint(rgb,i,c["bruise"],tendon*show*(.57+.41*go))
    rgb *= s.light*(.17+.83*np.clip(s.togo/8,0,1))
    joint = np.clip((lens-gap)*19+.5,0,1)*show
    bone = (.27+.20*free+.50*active*grip+.11*burst)
    paint(rgb,i,c["tissue"],joint*(.34+.23*go)*s.hero_light)
    paint(rgb,i,c["bone"],joint*(gap<lens*.64)*bone*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
