"""A firebox seen through a firebrick arch. The low end feeds the grate, a kick
rakes it outwards and the snare chips the lintel. A clear note picks out a
brick in ivory. In the lull the coals breathe under a broken arch. At the
drop its keystone gives way and the whole thing comes pouring down in two
streams. The second time the draught sucks the bricks up into the chimney."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Firebox", "artist":"BCee", "bpm":174.0, "seconds":321}
SWATCHES = {"clay":"#cf2314", "coal":"#ff4104", "fire":"#ff9006", "core":"#fff1ac"}
KNOBS = {"draught":Knob(1,.3,1.8), "mortar":Knob(.40,.12,.60)}
PADS = {"collapse":Pad("fire","fire"), "updraft":Pad("hold","core")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Measure down the arch from the keystone, in half-edge lengths.
    front = (z>.78) & ((y>.79) | (abs(x)>.79))
    arch = np.flatnonzero(front & (y>-.84))
    u = np.where(y>abs(x),abs(x),2-y)[arch]
    floor = np.flatnonzero((y<-.79) & (~cube.posts))
    floor_x = np.where(abs(x)<abs(z),x,z)[floor]
    flue = np.flatnonzero((z<.79) & (y>-.79))
    return dict(hero=Hero("lead",295,620),score=Score(),arch=arch,u=u,
                hand=np.sign(x[arch]), seam=(z[arch]<.91).astype(np.float32),
                floor=floor, fx=floor_x, fz=z[floor], flue=flue,
                chimney=np.where(y>abs(z),1-z,3-y)[flue], side=x[flue],
                chip=cube.rng.random(cube.n).astype(np.float32),
                clock=0.,kick=9.,snap=9.,note=9.,pitch=.5,brick=2,sign=1,
                fall=99., count=0, low=0.,wind=0.,start=0)


def paint(rgb,i,c,w):
    j = np.flatnonzero(w>.009)
    rgb[i[j]] += c*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,620),kick=9.,snap=9.,note=9.,fall=99.,
                 count=0,low=0.,start=0,wind=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    if s.drop or f.pad["collapse"].pressed:
        v.update(fall=0.,start=e.beats)
        v["count"]+=1
        if s.drop and f.track and f.track.phrase:
            phrases=f.track.phrases
            v["count"]=max(v["count"],sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                           for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    else:
        v["fall"]+=b
    fall=v["fall"]
    blast=max(0.,min(1.,(13-fall)/4))
    push=max(blast,s.drive)
    act=(s.scene+v["count"])%4
    n=e.beats-v["start"]
    up=(v["count"]%2==0 and v["count"]>0) or f.pad["updraft"].held
    t=v["clock"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.24))
    low=v["low"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap or s.drop else v["snap"]+b
    v["note"]+=b
    if h.note or (h.on and v["note"]>.33 and abs(h.pitch-v["pitch"])>.19):
        v.update(pitch=h.pitch,brick=1+round(6*(1-h.pitch)),sign=-v["sign"],note=0.)
    k,a=v["kick"],v["snap"]
    pressure=f.knob["draught"]*(1. if up else -1.)
    v["wind"]+=pressure*b*(blast*(.52+.46*low)+.12*push*(act==3)+.42*f.pad["updraft"].held)
    build=min(1.,max(0.,s.togo/8)) if fall>12 else 1.
    heat=(.42+.45*push+.31*blast)*(.34+.66*build)
    # The grate. Louvres slide apart under two gold shovel blades.
    i,d,z=v["floor"],v["fx"],v["fz"]
    depth=np.where(z>.77,1.,np.where(z<-.77,.34,.70))
    r=abs(d) if act!=2 else abs(d-.32*np.sin(t*1.57))
    rake=abs(r-1.6*k)
    grate=d*(3.5+.5*(n//16%2))+.32*e.thump*np.sign(d)+.24*np.sin(1.57*t+z*3)
    coal=np.abs(grate-np.rint(grate))<.20+.16*low
    paint(rgb,i,c["coal"],coal*(z>-.78)*depth*heat*(.78+.48*low))
    paint(rgb,i,c["fire"],(rake<.24)*depth*max(0.,1-.87*k)*(.55+.73*push))
    paint(rgb,i,c["core"],(rake<.075)*(z>.7)*max(0.,1-k))
    # Courses laid with staggered joints. During the fall they break loose
    # in order, from the centre out, leaving a hole in the crown.
    i,u,side=v["arch"],v["u"],v["hand"]
    drift=v["wind"]
    tilt=.14*np.sin(t*.43)*side*(act==1)
    piece=(u+drift+tilt)*3.05+.31*v["seam"]
    gap=f.knob["mortar"]
    brick=abs(piece-np.rint(piece))<.5-.5*gap
    fire=2.93-u
    lick=.23*np.sin(5*side+t*2.7)+.14*v["seam"]
    tongue=fire<(.35+1.36*low+.58*e.thump+lick)*(.55+.65*push)
    hole=(u<min(1.,fall*1.45)) & (fall<3) & (not up)
    # A banked fire leaves courses missing. Assemble them from the feet
    # as the drums establish themselves, unbuild them in a long lull.
    laying=min(1.,.16+s.opened/26) if not v["count"] else 1.
    laying=max(blast,min(laying,max(.21,1-s.calm/17)))
    recess=(u<2.85-2.65*laying-.35*side*np.sin(t*.53)) & (u>.23)
    arch=brick*(~hole)*(~recess)
    if up and blast:
        arch &= (u<1.4+(2.2*fall)%2.1)
    hot=.48+.33*np.cos(3.1*piece+.64*t)+.19*push
    paint(rgb,i,c["clay"],arch*heat*(.55+.69*hot))
    paint(rgb,i,c["fire"],arch*tongue*heat*(.54+.45*low))
    if blast:
        pour=(fire if up else u)
        band=abs(pour-(fall*1.45)%3.45)
        paint(rgb,i,c["fire"],arch*blast*.74)
        paint(rgb,i,c["core"],(band<.34)*blast*.93)
    # The snare cleaves the header, then sends fragments down one jamb.
    crack=abs(u-(.18+2.7*a))
    strike=(crack<.44)*max(0.,1-.71*a)*(.28+.79*push)
    paint(rgb,i,c["fire"],strike)
    paint(rgb,i,c["core"],strike*(v["chip"][i]>.61))
    # Hot gas curls over the lintel into two flues. Alternate the draw,
    # then run both banks together for the first eight beats of a collapse.
    i,d,x=v["flue"],v["chimney"],v["side"]
    lung=np.where(x*(1-2*(n//8%2))>0,1.,.44+.46*blast)
    reach=.98+1.32*push+1.4*blast+.47*low
    stream=d*(1.35+.42*(act==0))+.31*x-np.sign(pressure)*t*(.25+.46*push)
    whorl=abs(stream-np.rint(stream))<.095+.06*low
    paint(rgb,i,c["coal"],whorl*(d<reach)*heat*lung*(.44+.42*push))
    paint(rgb,i,c["fire"],(abs(d-a*3.4)<.32)*lung*max(0.,1-a)*push)
    paint(rgb,i,c["core"],(v["chip"][i]>.94)*(d<reach)*e.air*lung)
    rgb*=s.light*(.28+.72*build)*(1-.19*h.shine)
    # One brick held at white heat, followed by the answering one across
    # the arch. Keep it intact even when the mortar falls out.
    i=v["arch"]
    note=max(h.level,.92*np.exp(-v["note"]/.52))
    loc=v["brick"]/3.05
    chosen=abs(u-loc)<.185+.09*note
    answer=np.where(side==v["sign"],1.,.18+.68*blast)
    paint(rgb,i,c["core"],chosen*answer*(.33+.89*note)*s.hero_light)
    paint(rgb,i,c["fire"],(u<.17+.12*h.level)*(~hole)*s.hero_light*(.52+.45*note))
    rgb*=min(1.,f.energy*3.6)*(.99+.24*blast)
