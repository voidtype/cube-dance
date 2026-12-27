"""A strawberry shake for Work. The chant jerks a chrome handle along the roof
and plunges the spindle into a ribbed beaker. Bass winds a pink head up the sides.
It settles to a few bubbles in the break. At the hook the beaker tips, ribbons
spill down the four uprights and land in a crown of cream. Each return changes
the pour, from a tilted lip to a double spill, a rocking cup and a thick cascade."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Work", "artist": "Kevin McKay, Denise Belfon, Pupa Nas T", "bpm": 128.0, "seconds": 217}
SWATCHES = {"berry": "#ff0067", "jam": "#be003e", "cream": "#ffe4be",
            "steel": "#4396ad", "chrome": "#bdfff9", "foam": "#ff7497"}
KNOBS = {"froth": Knob(1., .45, 1.55), "motor": Knob(1., .3, 1.8)}
PADS = {"tip cup": Pad("fire", "berry"), "whisk": Pad("hold", "chrome")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # The corner castings are part of the rim and the foot of the cup.
    i = np.flatnonzero(cube.posts)
    wall = (i, (.80-y[i])/1.6, np.sign(x[i]), z[i]>0,
            (abs(x[i])+abs(z[i])>1.84), np.arctan2(x[i],z[i])/(2*np.pi))
    rims = []
    for mask in (y>0, y<0):
        j = np.flatnonzero(mask & ~cube.posts & (z>-.75))
        face = abs(z[j]) >= abs(x[j])
        u = np.where(face,x[j],z[j])
        rims.append((j,u,face,z[j]>.75,np.sign(x[j]),cube.diagonals[j]))
    return dict(ribs=(np.cos(13*np.pi*wall[1])>.52) & wall[4] & wall[3], score=Score(), hero=Hero("voice", 430, 1280), wall=wall, rims=rims,
                stroke=9., slap=9., thud=9., tip=99., hand=-.35, aim=-.35,
                side=1, flip=1, fill=.26, spin=0., time=0., batch=0, start=0)


def paint(rgb, i, tone, value):
    j = np.flatnonzero(value>.012)
    rgb[i[j]] += value[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",430,1280),stroke=9.,slap=9.,thud=9.,tip=99.,
                 spin=0.,start=0,batch=0,fill=.26)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,batch=s.drops)
        if f.track and f.track.phrase:
            v["batch"] = sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    v["time"] += b
    v["tip"] = 0. if s.drop or f.pad["tip cup"].pressed else v["tip"]+b
    v["stroke"] += b
    v["thud"] = 0. if e.kick or s.drop else v["thud"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["flip"] *= -1
    if h.note:
        v["side"] *= -1
        v.update(stroke=0.,aim=v["side"]*(.19+.52*h.pitch))
    v["hand"] += (v["aim"]-v["hand"])*(1-np.exp(-b/.085))
    whisk = f.pad["whisk"].held
    work = max(np.exp(-v["stroke"]/.44),.8*h.level,float(whisk))
    tip = v["tip"]
    flood = max(0.,min(1.,(11-tip)/3))
    go = max(s.drive,flood)
    power = .26+.74*go
    low = min(1.,e.rumble)
    act = (v["batch"]-1+s.scene)%4
    t = v["time"]
    v["spin"] += b*(.13+.38*go+.27*work+.6*whisk)*f.knob["motor"]
    v["fill"] += (.24+.35*low+.19*go+.18*e.lift-v["fill"])*(1-np.exp(-b/.47))
    # The kick drives a rise from below. The blade tilts the foam on the
    # opposite wall a quarter turn later as it draws a hollow into the milk.
    i,d,side,front,outer,around = v["wall"]
    light = np.where(front,np.float32(1.),np.float32(.08+.30*go)*(side==(-1 if n//2%2 else 1)))
    spin = v["spin"]
    swirl = np.sin(2*np.pi*(around+spin))
    surface = 1-v["fill"] + (.085+.11*low)*swirl - .13*e.thump
    ribs = v["ribs"]
    paint(rgb,i,c["steel"],ribs*light*(.5+.28*e.air)*(1-.85*flood))
    depth = d-surface
    milk = np.clip((.096+.066*low-abs(depth-.11))*24,0,1)
    head = np.clip((.059*f.knob["froth"]-abs(depth))*45,0,1)
    paint(rgb,i,c["berry"],milk*light*(.54+.34*low)*(1-.92*flood))
    paint(rgb,i,c["foam"],head*light*(.68+.28*work)*(1-flood))
    # Plunger. The front post below the handle side takes the whole stroke.
    plunge = .08+.74*min(1.,v["stroke"]*3.6)**2
    if whisk:
        plunge = .42+.35*np.sin(spin*5)
    rod = front & (side==v["side"]) & ~outer
    paint(rgb,i,c["chrome"],rod*(d<plunge)*work*.78)
    paint(rgb,i,c["cream"],front*(side==v["side"])*(abs(d-plunge)<.075)*work)
    # The pour. A gravity front followed by folds with a curled cream lip.
    if flood or (s.storm>.6 and go>.5):
        lean = (.23*side if act==0 else .40*(~front) if act==1 else
                .28*side*np.cos(t*np.pi/2) if act==2 else .14*swirl)
        delay = .19+lean
        fall = np.maximum(0.,tip-delay)
        poured = np.clip((1.5*fall**2-d+.04)*14,0,1)
        folds = (1.54+.55*(act in (1,2)))*np.sqrt(np.maximum(.03,d+.12)) - spin + lean
        frac = folds-np.floor(folds)
        ribbon = np.clip((.18+.056*low-abs(frac-.43))*26,0,1)
        curl = np.clip((.063*f.knob["froth"]-abs(frac-.19))*28,0,1)
        strength = max(flood,.51*s.storm)*light*poured
        paint(rgb,i,c["berry"],ribbon*strength)
        paint(rgb,i,c["cream"],curl*strength*.8)
        paint(rgb,i,c["foam"],(abs(d-1.5*fall**2)<.115)*light)
    # The steel collar. A snare splits the foam outwards along the rim.
    j,u,face,near,x,cross = v["rims"][0]
    along = np.where(face,abs(u),2-u)
    edge = np.where(near,1.,np.float32(.34))
    paint(rgb,j,c["steel"], edge*((face & near & (abs(u)<.69) & (abs(u)>.27)) | cross)*(.52+.19*work))
    slap = v["slap"]
    crest = np.clip((.26-abs(along-2.9*slap))*14,0,1)
    paint(rgb,j,c["foam"],crest*edge*(.44+.56*(x==v["flip"]))*power)
    # Hat bubbles run up the sides of the lip and pop at opposite ends.
    bubbles = np.cos(21*u-5*spin+2*x)>.55
    paint(rgb,j,c["cream"],bubbles*~face*(u>0)*min(1.,e.air*2)*power*.7)
    if flood:
        paint(rgb,j,c["berry"],(~cross)*(abs(u)>.66)*near*flood)
    hold = min(1.,.16+.84*s.togo/8)
    rgb *= s.light*hold
    # Chrome grip jumps on the syllable. A dark notch breaks the handle in two.
    gap = abs(u-v["hand"])
    grip = near & face & (gap<.19+.10*work)
    paint(rgb,j,c["berry"],grip*(.8+.2*work)*s.hero_light)
    paint(rgb,j,c["chrome"],grip*(gap>.065)*(gap<.20)*(.4+.7*work)*s.hero_light)
    # Kick throws a crown off the foot. At the drop the first splash
    # spreads inward from both posts, later pours bounce back out.
    j,u,face,near,x,cross = v["rims"][1]
    radius = np.where(face,1-abs(u),1-u)
    lead = 1.87*v["thud"]
    if n//8%2:
        lead = 1.1-lead
    rim = np.clip((.28-abs(radius-lead))*13,0,1)
    echo = np.clip((.10-abs(radius-lead+.14))*26,0,1)
    scale = np.where(near,1.,np.float32(.46))*s.light*hold
    paint(rgb,j,c["berry"],rim*scale*power*(near | (x==v["flip"])))
    paint(rgb,j,c["cream"],echo*near*scale*power*.78)
    puddle = .08+.16*low+.34*flood+.1*np.sin(4*spin+x)
    paint(rgb,j,c["jam"],(radius<puddle)*~cross*near*scale*(.42+.48*e.thump))
    if flood:
        paint(rgb,j,c["foam"],(radius<puddle)*cross*near*scale*flood)
    rgb *= min(1.,.14+3*f.energy)
