"""Loïe Fuller's silk dance. The piano flicks alternating sleeves from a
black waist, pearl rolling over lilac, with a little peach light caught in
the hem. On the break the fabric slowly falls, suspended by the voice.
The first drop takes both sleeves overhead in twin spirals. The second
begins as a curtsey, then the returning break turns the wings inside out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wings [Nu:Logic Remix]", "artist": "Birdy", "bpm": 174.0, "seconds": 383}
SWATCHES = {"silk":"#fff3e6", "lilac":"#ad63ff", "shade":"#5321ab", "apricot":"#ff7832"}
KNOBS = {"billow":Knob(1,.6,1.5), "turns":Knob(1,.4,1.8)}
PADS = {"toss":Pad("fire","silk"), "inside out":Pad("toggle","lilac")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    ids=np.flatnonzero((z>-.54) | cube.diagonals)
    x,y,z=x[ids],y[ids],z[ids]
    # Arc length from toes to fingertips on each side of the front.
    # The four rows of each beam have slightly different lengths.
    w=np.abs(x)
    u=np.where(w>abs(y),2+y,2+np.sign(y)*(2-w))
    curl=(1-z)*.5
    return dict(score=Score(), piano=Hero("stab",350,1350), song=Hero("voice",315,945),
                u=u.astype("f"), x=x, y=y, z=z, side=(x>0).astype(int), arm=np.sign(x).astype("f"),
                pleat=(.18*np.sin(5*u+3*z)+.42*(w+abs(y)-1)).astype("f"),
                depth=curl, face=np.where(z>.70,1.,.33).astype("f"),
                ids=ids,
                lift=np.zeros(2,"f"), flick=np.zeros(2,"f"), hand=0, turn=0., float=0.,
                kick=9., snap=9., toss=99., low=0., strike=0., last=0, lean=0.,
                down=0., spring=99., second=False)


def lay(rgb,c,a):
    j=np.flatnonzero(a>.012)
    rgb[j]+=a[j,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(piano=Hero("stab",350,1350),song=Hero("voice",315,945),turn=0.,
                 kick=9.,snap=9.,toss=99.,low=0.,strike=0.,last=0,lean=0.,
                 down=0.,spring=99.,second=False)
        v["lift"][:]=v["flick"][:]=0
    h,p=v["song"],v["piano"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    p.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(last=e.beats,turn=0.,toss=0.,second=s.drops>=2)
        if f.track and f.track.phrase:
            v["second"]=sum(q.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,q in enumerate(f.track.phrases) if q.time<=f.track.elapsed)>1
    v["down"]=v["down"]+b if e.drive<.44 else max(0.,v["down"]-b*.5)
    # The long second chorus starts almost weightless. Wait for the
    # drums themselves before opening the inverted pair.
    if e.drop and s.drops and s.since>22 and v["spring"]>20:
        v.update(spring=0.,turn=0.,last=e.beats,toss=0.)
    if f.pad["toss"].pressed:
        v["toss"]=0.
    v["toss"]+=b
    v["spring"]+=b
    count=e.beats-v["last"]
    act=(count//32)%4
    answer=count//8%2
    pair=count//16%2
    second=v["second"] != f.pad["inside out"].active
    open_=min(1.,max(0.,(9-min(s.since,v["spring"]))/2))
    if v["second"] and s.since<12 and e.drive<.48:
        open_*=.62
    drive=max(open_,s.drive*min(1.,max(.08,1-v["down"]/5)))
    fly=bool(s.drops and drive>.48)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.20))
    low=v["low"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["strike"]*=np.exp(-b/.62)
    v["flick"]*=np.exp(-b/1.4)
    if p.note or h.note:
        v["hand"]^=1
        v["flick"][v["hand"]]=1.
    if h.note:
        v["strike"]=1.
    if v["toss"]<.22:
        v["flick"][:]=1.45
    v["lift"]+=(v["flick"]-v["lift"])*(1-np.exp(-b/.35))
    v["lean"]+=((h.pitch-.5)*h.shine-v["lean"])*(1-np.exp(-b/.8))
    v["float"]+=b*(.31+.44*drive)
    t=v["float"]
    v["turn"]+=b*f.knob["turns"]*(.26+.42*drive+.38*low+.35*open_)*(-1 if f.reverse else 1)
    turn=v["turn"]
    out=rgb
    rgb=np.zeros((len(v["ids"]),3),"f")
    side,u,z,y=v["side"],v["u"],v["z"],v["y"]
    arm=v["arm"]
    face=v["face"]
    # Roll a folded strip from centre floor to centre roof. Depth delays
    # its crest into a helix. The dark slit separates lining from silk.
    lag=v["depth"]*(1.48+.54*np.sin(.44*t))
    ripple=.14*np.sin(5*u-2.2*t+4*z)+v["pleat"]*.47
    pressed=v["lift"][side]
    if fly:
        phase=turn-lag
        if not open_:
            if act==1:
                phase=1.7+1.28*np.sin(turn*.84+arm*1.14)-lag
            elif act==2:
                phase=turn*(1-2*side)-lag
            elif act==3:
                phase=turn+.68*np.sin(turn*.6+arm)-lag*.48
            phase+=side*(.52*answer+.95*pair)
        if second:
            phase=4-phase
        gap=u+ripple-phase-.34*pressed
        gap-=4*np.rint(gap*.25)
        width=(.43+.20*low+.17*open_+.11*e.thump)*f.knob["billow"]
    else:
        crest=1.48+.87*np.sin(t+arm*(1.2-.94*e.lift))+1.43*pressed+.76*v["lean"]
        gap=u+ripple-crest+.54*lag
        width=(.34+.13*h.shine+.13*drive+.13*low)*f.knob["billow"]
    if second:
        gap=-gap
    gain=(.51+.34*drive+.37*open_)*face
    dist=abs(gap)
    body=np.clip((width-dist)*16,0,1)
    sheen=np.clip((.15-abs(gap-.09))*12,0,1)
    pleats=.68+.32*np.cos(8*gap+.8*np.sin(6*z+t))
    lay(rgb,c["lilac"],body*pleats*gain)
    lay(rgb,c["shade"],(abs(gap+width+.26)<.135)*gain)
    lay(rgb,c["apricot"],(abs(gap+width-.05)<.104)*gain)
    # Kick folds the train up from her feet. Snare tears the two tips
    # apart and the bass bows the lower hem round the depth beams.
    k,vv=v["kick"],v["snap"]
    if k<1.35:
        skirt=abs(u-(.26+1.31*k)-.30*v["depth"])
        lay(rgb,c["apricot"],(skirt<.34)*face*(1-k/1.4)*(.34+.78*drive))
    if vv<1.12:
        tip=abs(u-(3.87-1.47*vv)+.32*lag)
        lay(rgb,c["silk"],(tip<.27)*face*(1-vv/1.15)*(.35+.65*drive))
    hem=abs(z-(.76-1.30*low)-.16*np.sin(t+arm))
    lay(rgb,c["apricot"],(hem<.23)*(y<-.75)*(abs(v["x"])>.74)*(.25+.55*drive))
    # At the toss, send a second fold racing up behind the first.
    if v["toss"]<5:
        edge=abs(u-.88*v["toss"]+ripple-.12)
        lay(rgb,c["silk"],(edge<.33)*face*.72)
    dim=.18+.82*np.clip(s.togo/8,0,1)
    rgb*=s.light*dim
    # Voice catches the crest, individual attacks picking out one sleeve.
    spot=(side==v["hand"])*v["strike"]
    lay(rgb,c["silk"],sheen*face*(.47+.59*h.level+.68*spot)*s.hero_light*(.38+.62*dim))
    out[v["ids"]]+=rgb*min(1.,.15+3*f.energy)
