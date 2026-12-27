"""Mixed Emotions. Comedy wears a gold grin along the top of the stage,
Tragedy hangs upside down in ink below. Each syllable pulls one mask by
a cheek. Kicks heave the blue chin up and snares slap the gold one down.
The drop makes them bite, with two rows of teeth locked around a writhing
seam. At the reprise the left half laughs while the right half sobs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mixed Emotions", "artist": "Netsky, Montell2099", "bpm": 172.0, "seconds": 267}
SWATCHES = {"comic": "#ffac00", "tragic": "#1f39ff", "ivory": "#fff4b5", "tear": "#57baff"}
KNOBS = {"grimace": Knob(1.,.1,1.6), "jaw": Knob(1.,.6,1.45)}
PADS = {"bite": Pad("fire","ivory"), "swap": Pad("toggle","tragic")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.78
    rail = cube.rails & front & (abs(x)<.81)
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(rail)
    k = np.flatnonzero(cube.corners & front)
    m = np.flatnonzero(cube.rails & ~rail & (abs(x)>.79))
    # The rails have separate rods. Lift the tips onto the outer rod
    # and drop the centre onto the inner one to draw the bend.
    return dict(hero=Hero("voice",290,810), score=Score(),
                posts=(i,y[i],np.sign(x[i]),front[i],abs(x[i])+abs(z[i])>1.87),
                lips=(j,x[j],np.sign(y[j]),abs(y[j])>.92,z[j]>.93),
                cheeks=(k,np.sign(x[k]),np.sign(y[k]),cube.diagonals[k]),
                ties=(m,1-z[m],np.sign(y[m]),np.sign(x[m])),
                clock=0., side=1, role=1, lean=0., sung=9., pitch=.5,
                kick=9., clap=9., lock=9., start=0, act=0, pull=0., low=0.)


def paint(rgb,i,tone,level):
    active = np.flatnonzero(level>.01)
    rgb[i[active]] += tone*level[active,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,810),kick=9.,clap=9.,lock=9.,start=0,act=0,
                 sung=9.,lean=0.,pull=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    if s.drop:
        v.update(start=e.beats,act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                 for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08))
    n = e.beats-v["start"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["lock"] = 0. if f.pad["bite"].pressed else v["lock"]+b
    v["sung"] += b
    if h.note or (h.on and v["sung"]>.30 and abs(v["pitch"]-h.pitch)>.19):
        v.update(sung=0.,pitch=h.pitch,side=-v["side"])
        v["role"] = (1 if h.pitch>.41 else -1) if n//8%2 else -v["role"]
    accent = max(np.exp(-v["sung"]/.53),h.level*.68)
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    slam = max(0.,min(1.,(11-s.since)/2),min(1.,(2-v["lock"])*2))
    # Raise the curtain on Comedy first. A late cue with a strong
    # bass comes straight in at full size.
    intro = f.track and f.track.phrase and f.track.phrase.kind=="intro"
    curtain = min(1.,.1+t/30) if intro and not v["act"] else 1.
    go = max(s.drive*curtain,slam)
    bite = max(slam,min(1.,max(0.,(s.storm-.51)*2.25)))
    # One mask argues for two bars, then the other. With the band gone
    # only the two expressions and a pair of moving eyes remain.
    second = v["act"]>0 and v["act"]%2==0
    split = (second != bool(n//16%2)) and bite>.35
    sign = -1 if f.pad["swap"].active else 1
    hand = 1 if n//8%2 else -1
    force = (e.thump-e.crack)*go
    v["pull"] += (.33*hand*(1-bite)-.23*accent*v["role"]+.35*force-v["pull"])*(1-np.exp(-b/.18))
    v["lean"] += (v["side"]*accent-v["lean"])*(1-np.exp(-b/.15))
    nod = np.sin(t*np.pi*(.25 if s.scene%2 else .5))
    tilt = (.12+.23*bite)*nod+.21*v["lean"]
    width = f.knob["jaw"]
    level = min(1.,.28+f.energy*3)
    build = .18+.82*min(1.,max(0.,s.togo/8))
    i,y,x,front,outer = v["posts"]
    sides = x if split else 1.
    y = y*sides*sign
    joint = np.clip(v["pull"] + x*tilt*f.knob["grimace"]+.08*np.sin(t*2.6+4*y)*bite,-.6,.6)
    space = (.33-.17*go+.06*np.sin(t*1.3))*(1-bite)
    depth = np.where(front,1.,(.10+.14*low+.14*bite)*go)
    for face,base,glint in ((1,"comic","ivory"),(-1,"tragic","tear")):
        main = face==v["role"]
        hit = e.crack if face==1 else e.thump
        # The opposing jaws are kept apart by a black gap. Their edges
        # interlock on different rails of the same post on the drop.
        d = face*(y-joint)-space
        tooth = (outer == (face>0)) ^ (np.sin(20*y+2.1*t)>0)
        rim = d+.095*bite*np.where(tooth,1.,-1.)
        size = (.18+.13*go+.17*low+.14*hit+.17*bite)*width
        solid = (rim>0)&(rim<size)
        eye = (d>.21)&(d<.33+.08*accent)&(outer | (bite<.5))
        mass = solid & ~eye & (front | outer | (bite>.7))
        paint(rgb,i,c[base],mass*depth*(.41+.23*go+.29*hit+.26*bite))
        paint(rgb,i,c[glint],(abs(rim)<.054+.044*hit)*depth*(.45+.45*hit+.25*bite))
        if main:
            pupil = (abs(d-.29)<.082) & (x==v["side"]) & front
            paint(rgb,i,c[glint],pupil*accent*1.13)

    # A sung cheek pulls a band from the corner into the seam.
    if v["sung"]<.85:
        u = min(1., v["sung"]/.67)
        lip = v["role"]*(.88*(1-u)) + u*joint
        side = front & (x==v["side"])
        line = np.clip((.18-abs(y-lip))*19,0,1)*side*accent
        paint(rgb,i,c["ivory" if v["role"]>0 else "tear"],line*1.23)

    # Comedy tugs its ribbons on the snare, Tragedy stamps on the kick.
    i,d,up,x = v["ties"]
    for face,base,age in ((1,"comic",v["clap"]),(-1,"tragic",v["kick"])):
        which = (up*sign*(x if split else 1))==face
        ties = np.clip((.43-abs(d-1.95*age))*12,0,1)*go
        knot = (d<.22+.73*low+.42*bite)&(np.cos(11*d+hand*3*t)>.04)
        paint(rgb,i,c[base],which*np.maximum(ties*.82,knot*(.28+.46*go+.24*bite)))
    rgb *= s.light*build*level

    # Each syllable catches a cheek and pulls a curved line of ivory
    # or blue enamel along the lip. A hiss opens the gaps in the teeth.
    i,x,up,high,out = v["lips"]
    cheek,xx,yy,diagonal = v["cheeks"]
    for face,base,glint in ((1,"comic","ivory"),(-1,"tragic","tear")):
        main = face==v["role"]
        hit = e.crack if face==1 else e.thump
        mouth = up*sign*(np.sign(x) if split else 1)==face
        end = yy*sign*(xx if split else 1)==face
        distance = abs(x-.17*v["lean"])
        bend = high==(distance>.36+.14*nod+.11*hit)
        teeth = np.cos(24*x+face*t*1.7)>.13+e.air*.38
        length = min(.84,.34+.2*go+.26*hit+.28*main*accent+.35*bite)
        lip = mouth & (distance<length) & (bend | (teeth & (bite>.3)))
        glow = (.64+.23*go+.19*hit+.2*bite) if main or go>.45 else .34
        paint(rgb,i,c[base],lip*glow*s.light*build)
        if bite:
            paint(rgb,i,c[glint],lip*teeth*out*bite*.8*s.light)
        catch = abs(x-v["side"]*(.78-1.55*min(1.,v["sung"])))<.21
        paint(rgb,i,c[glint],catch*mouth*main*accent*1.35*s.hero_light)
        near = xx==v["side"]
        wink = end & (diagonal == (near ^ main))
        paint(rgb,cheek,c[base],wink*(.31+.35*go+.32*hit+.21*bite)*s.light*build)
        paint(rgb,cheek,c[glint],end*near*main*accent*s.hero_light)
    rgb[i] *= level
    rgb[cheek] *= level
    if curtain<1.:
        for idx,vertical in ((i,up),(cheek,yy),(v["posts"][0],y)):
            rgb[idx] *= np.where(vertical>0,1.,curtain**1.7)[:,None]
