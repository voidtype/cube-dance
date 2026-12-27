"""Bundles of newsprint before sunrise. The kick slings a black parcel tied with
two white strings onto the kerb. Sour daylight leaks underneath. The rap stamps
a fresh black headline into the masthead and the snare rips the margin off.
The first drop cuts the strings and the pages fly up, blotting out the dawn.
Next they fold down the middle, then whirl edge on in the bass draught."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dawn of a Dark Day - Prolix Remix", "artist": "Black Sun Empire, Foreign Beggars, Prolix", "bpm": 172.0, "seconds": 336}
SWATCHES = {"dawn": "#e1ff00", "string": "#fffbe2", "paper": "#a4afbb",
            "slate": "#415470", "print": "#7b8aa2"}
KNOBS = {"wind": Knob(1., .35, 1.85), "fold": Knob(1., .2, 1.7)}
PADS = {"cut": Pad("fire", "string"), "extra": Pad("hold", "dawn")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Behind the leading edge the margins of the paper catch different rods.
    cross = cube.rails & (abs(z)<abs(x))
    road = np.where(cross,z,x)
    kerb = np.flatnonzero((y<0) & cube.rails)
    mast = np.flatnonzero((y>0) & cube.rails)
    plane = np.flatnonzero(cube.posts | cube.corners | (cross & (y>0)))
    i = plane
    return dict(score=Score(),hero=Hero("voice",290,1270), floor=kerb, top=mast, plane=i,
                p=x[i], q=y[i], r=z[i], edge=cube.diagonals[i],
                distance=road[kerb], face=z[kerb]>.79, outer=y[kerb]<-.96,
                along=road[mast], banner=z[mast]>.79, lip=y[mast]>.95,
                rear=np.where(z[i]>.68,1.,.46).astype(np.float32),
                margin=(abs(x[i])+abs(z[i])>1.93) | (y[i]>.99),
                slot=0, flip=1., hit=9., tear=9., cut=99., stamp=9., word=0,
                start=0, wind=0., t=0., pitch=.5, low=0., shock=0., edition=0)


def put(rgb, idx, colour, amount):
    take = np.flatnonzero(amount>.012)
    i = idx[take]
    a = amount[take].astype(np.float32,copy=False)
    for k in range(3):
        rgb[i,k] += a*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hit=9.,tear=9.,cut=99.,stamp=9.,wind=0.,start=0,t=0.,low=0.,shock=0.,
                 hero=Hero("voice",290,1270),edition=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(start=e.beats,edition=s.drops,wind=0.,slot=0)
        if f.track and f.track.phrase:
            v["edition"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip, two = n//8%2, n//16%2
    scene = (s.scene+max(0,v["edition"]-1))%4
    v["cut"] = 0. if s.drop or f.pad["cut"].pressed else v["cut"]+b
    cut = v["cut"]
    burst = min(1.,max(0.,(10-cut)/2))
    drive = max(s.drive,burst)
    loose = max(burst, min(1.,s.storm*1.15) if s.drops else 0.,
                .76*drive if s.drops or s.opened>48 else 0.)
    v["hit"] += b
    if e.kick or s.drop:
        v["hit"] = 0.
        v["slot"] = (v["slot"]+1)%4
    v["tear"] += b
    if e.snap or s.drop:
        v["tear"],v["flip"] = 0.,-v["flip"]
    v["stamp"] += b
    if h.note or f.pad["extra"].pressed:
        v["stamp"], v["pitch"] = 0.,h.pitch
        v["word"] = (v["word"]+1)%4
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["shock"] = max(e.thump,v["shock"]*np.exp(-b/.52))
    v["wind"] += b*(.13+.41*loose+.33*low+.36*v["shock"])*f.knob["wind"]
    air, kick, tear = v["wind"], v["hit"], v["tear"]
    # Paperboy throws from side to side. The parcel slides to a stop, with
    # the kerb left visible through the gap between this bundle and the last.
    i,u = v["floor"],v["distance"]
    target = (-.50,.13,.49,-.16)[v["slot"]]
    travel = max(0.,1-kick*1.7)**2
    gap = abs(u-(target+(.96*np.sign(target)-target)*travel))
    if two:
        gap = abs(abs(u)-(.41+.52*travel))
    width = .35+.14*v["shock"]
    bed = np.where(v["face"],1.,.53*drive*(v["outer"] | ((u*target>0)&(abs(u)<.52))))
    sun = (1-.97*loose)*(.46+.47*low)
    put(rgb,i,c["dawn"],bed*(gap>width)*sun*(v["outer"] | (gap<width+.16)))
    put(rgb,i,c["slate"],v["face"]*(gap>width)*(gap<width+.23)*(.29+.42*drive)*(~v["outer"]))
    bind = abs(gap-.48*width)<.046+.033*e.thump
    put(rgb,i,c["string"],bed*bind*(.52+.48*v["shock"])*(1-.86*burst))
    put(rgb,i,c["paper"],bed*(abs(gap-width)<.074)*(.29+.69*v["shock"]))
    # Loose sheets slide out from under the landing parcel, spine first.
    spine = abs(abs(u-target)-(.28+.89*min(1.,kick)))
    put(rgb,i,c["print"],(spine<.22)*loose*max(0.,1-kick*.69)*np.where(v["face"],1.,.61))
    put(rgb,i,c["string"],(spine<.056)*loose*max(0.,1-kick)*v["face"])
    # The bounce off the kerb and the snare tearing down from the lintel.
    i,x,y,z = v["plane"],v["p"],v["q"],v["r"]
    front = v["rear"]*((z>.68) | v["margin"] | (burst>.4) | ((x*(1-2*flip)>0) & (drive>.58)))
    bounce = y+1-min(1.6,kick*1.64)
    impact = (abs(bounce)<.19)*max(0.,1-kick/.95)
    put(rgb,i,c["dawn"],impact*front*(.36+.64*drive)*(1-.98*loose))
    rip = 1-y-2.25*tear+.12*x
    peeling = (abs(rip)<.21)*(x*v["flip"]>0)*max(0.,1-tear*.79)
    put(rgb,i,c["string"],peeling*front*(.41+.57*drive))
    # Each turn of the centre fold changes the slope of the real plane
    # cutting the truss. News columns and a blank margin ride up with it.
    fold = (.18+.54*low+.22*e.crack)*f.knob["fold"]
    tilt = fold*np.sin(1.25*air)
    skew = .29*np.cos(.76*air)
    if scene==0:
        paper = y+x*tilt+z*skew
    elif scene==1:
        paper = y*(1-1.9*flip*(x<0))+tilt*x+abs(z-.41)*skew
    elif scene==2:
        paper = y*np.cos(.55*air)+x*np.sin(.55*air)+z*tilt
    else:
        paper = abs(y+.15*np.cos(air))+x*skew-z*tilt
    phase = (paper*(1.16 if two else .91)-air)
    page = phase-np.floor(phase)
    size = .21+.135*low+.075*burst
    margin = (page<.063+.022*e.thump)
    column = (page>.10)&(page<size)&(abs(page-.196)>.023)
    depth = front*(.36+.40*loose+.12*burst)
    put(rgb,i,c["paper"],column*depth*(.41+.58*drive))
    put(rgb,i,c["string"],margin*depth*(.52+.25*drive))
    put(rgb,i,c["slate"],((page>.56)&(page<.66))*front*drive*.65*(z>.68)*v["margin"])
    # In the build the string draws tight in the corners. When cut, the
    # two ends lash away and the fingertips of the pages catch the light.
    put(rgb,i,c["print"],v["edge"]*(x*y*(1-2*flip)>0)*front*(.35+.39*drive)*(1-.67*loose))
    if cut<2.2:
        whip = np.clip(1.35-abs(y+1.02-1.28*cut+.23*x)*3.2,0,1)
        put(rgb,i,c["string"],whip*front*.93)
    # Snare rips open both ends of the masthead, leaving the centre free.
    i,d = v["top"],v["along"]
    face = v["banner"]
    edge = abs(d) if not flip else .5+.5*v["flip"]*d
    torn = abs(edge-min(1.,tear*1.24))<.24
    put(rgb,i,c["paper"],torn*np.where(face,.78,.44*v["lip"])*max(0.,1-tear)*(.34+.66*drive))
    put(rgb,i,c["slate"],(edge<.26+.33*low)*v["lip"]*(.42+.37*drive)*face)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # A new word is punched into the band on each syllable. Long vowels
    # pull it sideways, high ones leave more leading under the type.
    level = max(np.exp(-v["stamp"]/.52),h.level,float(f.pad["extra"].held))
    centre = (-.52,.12,-.13,.52)[v["word"]]*(1-2*two)
    line = d-centre-.15*(h.pitch-v["pitch"])
    typebar = abs(line)<(.32+.20*h.level+.20*burst)
    ink = abs(line*6-np.rint(line*6))<.14+.09*v["pitch"]
    bright = (.49+.53*level)*s.hero_light
    rgb[i[face & typebar]] *= .09
    put(rgb,i,c["dawn"] if loose<.5 or f.pad["extra"].held else c["string"],
        typebar*(~ink)*face*bright)
    put(rgb,i,c["paper"],typebar*ink*face*v["lip"]*bright*.29)
    rgb *= .18+.82*min(1.,3*f.energy)
