"""A deckchair on the terrace refuses to stay up. Three teak rails hinge
around brass X bolts. The lead pulls the end of a lemon-striped sling up a
notch, the kick knocks a foot out and the clap springs a catch. In the break
the loose cloth flutters. Four wrong folds on the drop, then someone sits
down. Next time the chair tips right over and opens upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Sunny Terasse", "artist":"Simon Herody", "bpm":120.32, "seconds":222}
SWATCHES = {"lemon":"#ffdc02", "linen":"#fffbd8", "teak":"#c5420c",
            "brass":"#ff8503", "rivet":"#00b7a4"}
KNOBS = {"slack":Knob(1,.1,1.7), "stripes":Knob(1,.6,1.6)}
PADS = {"collapse":Pad("fire","teak"), "sit":Pad("hold","lemon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll the front in edge lengths, clockwise from the left foot.
    front=np.flatnonzero((z>.74)&(cube.posts|cube.corners|(np.abs(x)<.78)))
    angle=np.arctan2(y[front],x[front])
    u=((angle*2/np.pi+1.5)%4).astype(np.float32)
    depth=np.flatnonzero(cube.rails & (np.abs(x)>.78))
    corner=(x>0).astype(int)
    corner=np.where(y<0,corner,3-corner)
    rear=np.flatnonzero(cube.posts & (z<0))
    return dict(hero=Hero("lead",313,730),score=Score(),front=front,u=u,
                outer=(z[front]>.87), cross=cube.diagonals[front],
                depth=depth,d=.5-.63*z[depth],joint=corner[depth],
                rear=rear,y=y[rear],right=x[rear]>0,
                time=0.,slip=0.,kick=9.,snap=9.,note=9.,start=0,fold=99.,
                seat=0.,pull=.5,catch=0,turn=0.,tilt=0.,pivot=0,drop=0)


def mark(rgb,i,tone,level):
    j=np.flatnonzero(level>.008)
    rgb[i[j]]+=tone*level[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",313,730),time=0.,kick=9.,snap=9.,note=9.,
                 fold=99.,seat=0.,pivot=0,start=0,drop=0,turn=0.,tilt=0.,slip=0.,pull=.5,catch=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("kick","snap","note","time","fold"):
        v[key]+=b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,turn=0.,pivot=0)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["drop"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                          for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.05)
    if s.drop or f.pad["collapse"].pressed:
        v["fold"]=0.
    n=e.beats-v["start"]
    act=(s.scene+v["drop"])%4
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v.update(snap=0.,catch=1-v["catch"])
    if h.note or (h.on and abs(v["pull"]-h.pitch)>.17 and v["note"]>.25):
        v.update(note=0.,pull=h.pitch)
        v["slip"]+=.5 if n//8%2 else -.5
    t,k,age=v["time"],v["kick"],v["fold"]
    slam=max(0.,min(1.,(10-age)/2))
    go=max(s.drive,slam)
    taut=max(0.,1.-s.togo/12)
    hit=np.exp(-v["note"]/.39)
    snap=np.exp(-v["snap"]/.36)
    boot=np.exp(-k/.43)
    # Which end got caught? One leg slips every second bar. At the
    # drop the sling makes a complete turn in four uneven movements.
    if age<4:
        pivot=(1,-1,2,0)[int(age)]
        if v["drop"]%2==0:
            pivot=(2,3,1,0)[int(age)]
        opened=(.26,.72,.34,.86)[int(age)]
    elif age<12 or f.pad["sit"].held:
        pivot=2 if v["drop"]%2==0 else 0
        opened=1.
    else:
        pivot=((0,1,0,-1),(1,1,2,0),(2,0,2,1),(-1,0,1,0))[act][n//8%4]
        beat=n%8+min(1.,f.audio.beat)
        opened=np.clip(min(beat/4,(8-beat)/1.65),0,1)*go
        opened=max(.18,opened)*(1-.74*taut)
    if pivot!=v["pivot"]:
        v["turn"]+=(pivot-v["pivot"]+2)%4-2
        v["pivot"]=pivot
    v["seat"]+=(opened-v["seat"])*(1-np.exp(-b/.19))
    seat=v["seat"]
    # On the first clack the bolts spring across both top corners.
    lock=max(0.,1.-age/1.3)
    # Slow, damped rotation through the corners, with a kick at the hinge.
    v["tilt"]+=(v["turn"]-v["tilt"])*(1-np.exp(-b/(.14 if age<4 else .34)))
    centre=v["tilt"]+.53+.18*boot*go+.11*np.sin(t*.71)*(1-go)
    bounce=max(0.,age-4)
    dip=(.21*np.sin(7*bounce)*np.exp(-bounce*.8)+.22*e.rumble+.19*f.pad["sit"].held)*seat
    i=v["front"]
    u=(v["u"]-centre+2)
    u-=4*np.floor(u/4)+2
    # A slack band between the bolts, with different sag on the two
    # parallel hems. The musician pulls the high end by the brass eye.
    stretch=.48+.43*seat+.11*go
    hem=np.where(v["outer"],1.,-.65)
    droop=f.knob["slack"]*(dip+.09*np.sin(t*1.64+3*u)*(1-go))
    left=-stretch+.36*droop
    right=stretch+.36*(v["pull"]-.5)+.13*hit-.41*droop
    frac=(u-left)/(right-left)
    stripe=frac*(5+act%2)*f.knob["stripes"]+v["slip"]+hem*droop*np.sin(np.pi*frac)
    stripe-=np.floor(stripe)
    cloth=(frac>0)&(frac<1)
    lit=.47+.22*go+.25*slam
    mark(rgb,i,c["lemon"],cloth*(stripe<.43+.055*slam)*lit)
    mark(rgb,i,c["linen"],cloth*(stripe>.6)*(stripe<.79)*lit*.78)
    # A scissor frame pivots away from the ends of the sling.
    for sign,edge in ((-1,left),(1,right)):
        dist=(u-edge)*sign
        loose=(sign>0)==bool(v["catch"])
        length=.35+.3*seat+.23*(snap if loose else boot)*go
        wood=(dist>.065)&(dist<length)&(v["outer"] if loose else ~v["outer"])
        mark(rgb,i,c["teak"],wood*(.49+.35*go+.24*slam))
        mark(rgb,i,c["brass"],(np.abs(dist-length)<.045)*(.31+.68*boot))
        mark(rgb,i,c["rivet"],v["cross"]*(np.abs(dist)<.31)*(.59+.4*snap))
    # The third strut scissors through the depth of the chair.
    i=v["depth"]
    d,j=v["d"],(v["joint"]-pivot)%4
    side=(j==(3 if v["catch"] else 2))
    extent=.17+.52*seat+.22*e.rumble
    rail=((j==0)&(d<extent)) | (side & (d<.22+.7*snap))
    mark(rgb,i,c["teak"],rail*(.32+.48*go+.19*slam))
    mark(rgb,i,c["brass"],(np.abs(d-extent)<.086)*(j==0)*(.6+.4*go))
    mark(rgb,i,c["rivet"],side*(np.abs(d-.84+min(1.,v["snap"]*1.5)*.78)<.155)*snap)
    i=v["rear"]
    foot=v["y"]*(1 if pivot%2 else -1)
    reach=.18+.6*e.rumble+.48*boot
    mark(rgb,i,c["teak"],(foot<-.77+reach)*(v["right"]==bool(n//8%2))*go*.64)
    if slam:
        mark(rgb,i,c["lemon"],(np.abs(foot-.56+.75*seat)<.25)*slam*.74)
    i=v["front"]
    hinges=np.abs(v["u"]-2.5)
    if lock:
        jaws=np.abs(hinges-.5+.44*(1-lock))
        mark(rgb,i,c["rivet"],(jaws<.17)*lock)
        mark(rgb,i,c["linen"],(jaws<.055)*lock)
    rgb*=s.light*(1-.72*taut)*(1-.29*hit)
    # The eye lands exactly on the new note and holds while the note does.
    i=v["front"]
    end=np.abs(u-right)
    # Leave black clearance so the turquoise buckle stands against the canvas.
    rgb[i]*=(1-.91*(end<.14+.095*hit))[:,None]
    eye=(end<.098+.09*hit)&(end>.022)
    mark(rgb,i,c["rivet"],eye*(.72+.5*h.level)*s.hero_light)
    mark(rgb,i,c["linen"],(end<.034)*max(hit,h.level)*s.hero_light)
    rgb*=min(1.,.16+3*f.energy)
