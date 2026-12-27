"""Shattered. The lead sends a red stunt double with two white stripes up
against the cobalt window. On the downbeat the double dives through. Pieces
of sugar glass spin off the front, fall and bounce with the drums. Between
takes the glazier fits a fresh pane. Take two comes through the skylight."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shattered (feat Nu:Tone)", "artist": "Etherwood", "bpm": 178.0, "seconds": 284}
SWATCHES = {"pane": "#093aff", "glass": "#01ddff", "glint": "#cefaff", "suit": "#ff1906"}
KNOBS = {"gravity": Knob(1,.42,1.65), "tumble": Knob(1,.35,1.8)}
PADS = {"smash": Pad("fire","glass"), "flip": Pad("fire","suit")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    size = np.maximum(abs(x),abs(y))
    u,v = x/size, y/size
    # Distance round the stunt window, starting at the top left.
    arc = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))
    side = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero(~side & (z>0))
    back = np.flatnonzero(~side & (z<0))
    aisle = np.flatnonzero(side)
    # Split each piece of glass into different sized teeth with sharp silver tips.
    # Precompute a broken strip, to slide down each half of the frame.
    table = np.zeros((3,2048),np.float32)
    for sheet in table:
        a = 0
        while a<2048:
            length = int(cube.rng.integers(16,83))
            d = np.arange(length)/length
            shard = (.55+.42*d)*(d<.67)+.4*((d>.84)&(d<.91))
            sheet[a:a+length] = shard[:2048-a]
            a += length
    return dict(score=Score(),hero=Hero("lead",305,860),arc=arc,front=front,back=back,
                aisle=aisle,x=x,y=y,z=z,outer=(z>.96)&(np.maximum(abs(x),abs(y))>.955),
                skew=x+.59*y+.55*z,table=table,clock=0.,broken=99.,fall=0.,
                jump=9.,snap=9.,kick=9.,bass=0.,flip=0.,roll=0.,pitch=.4,
                direction=1,step=0,second=False,start=0,manual=0.)


def add(rgb,i,col,v):
    lit = np.flatnonzero(v>.008)
    if lit.size:
        at = i[lit]
        amount = v[lit].astype(np.float32,copy=False)
        for k in range(3):
            rgb[at,k] += col[k]*amount


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",305,860),broken=99.,fall=0.,jump=9.,snap=9.,
                 kick=9.,bass=0.,flip=0.,roll=0.,step=0,second=False,start=0,manual=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    a["kick"] = 0 if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0 if e.snap or s.drop else a["snap"]+b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.14))
    a["jump"] += b
    a["broken"] += b
    a["manual"] = max(0.,a["manual"]-b)
    if s.drop or f.pad["smash"].pressed:
        if s.drop:
            a["second"] = s.drops>1 or bool(f.track and any(
                p.kind=="chorus" and p.time<(f.track.elapsed or 0)-8*s.span
                for p in f.track.phrases))
        else:
            a["manual"] = 8.
        a.update(start=e.beats,broken=0.,fall=0.,roll=1. if a["second"] else 3.,flip=0.)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.21 and a["jump"]>.36) or f.pad["flip"].pressed or s.drop:
        a.update(jump=0.,pitch=h.pitch,step=a["step"]+1)
        a["flip"] += .63+1.3*h.pitch
    t,k,sn = a["clock"],a["kick"],a["snap"]
    low = a["bass"]
    n = e.beats-a["start"]
    take = a["second"]
    act = (n//32+2*take)%4
    age = a["broken"]
    blast = min(1.,max(0.,(10-age)/2))
    smashed = max(blast,min(1.,a["manual"]),s.storm if s.drops else 0.)
    go = max(s.drive,blast)
    a["fall"] += b*f.knob["gravity"]*(.32+.94*go+.6*low)
    if e.snap and n//8%2:
        a["direction"] *= -1
    turn = a["flip"]*(1-np.exp(-b/.24))
    a["flip"] -= turn
    a["roll"] += a["direction"]*f.knob["tumble"]*(turn+b*(.12+.44*go))
    i,j,q = a["front"],a["back"],a["aisle"]
    arc = a["arc"][i]
    # In the quiet a single outer pane catches two long, sliding reflections.
    # As the drum comes in the rails behind it become the runway.
    if smashed<.99:
        reflection = abs(a["skew"][i]-.55-1.22*np.sin(.28*t))
        bevel = (np.cos(1.57*arc+.39*t) > -.50) | (s.togo<16)
        sheet = (.28+.19*low)*a["outer"][i]*(1-smashed)*bevel
        add(rgb,i,c["pane"],sheet)
        add(rgb,i,c["glass"],((reflection<.185)| (abs(reflection-.51)<.055))*(1-smashed)*.63)
        add(rgb,i,c["glint"],(reflection<.044)*(1-smashed)*(.31+.6*h.level))
    z,y,x = a["z"][q],a["y"][q],a["x"][q]
    foot = y>0 if take else y<0
    footfall = abs(z+.85-1.91*min(k,1.))
    add(rgb,q,c["suit"],(footfall<.32)*foot*go*max(0,1-k*.87))
    # The bass bows the glass. Each snare fires the broken edges back inwards.
    d = abs(arc-4)
    bow = abs(d-1.92-.58*np.sin(.51*t))
    add(rgb,i,c["pane"],(bow<.19+.38*low)*go*(.44+.3*low))
    snap = abs(abs(d-2)-1.97+2.42*sn)
    add(rgb,i,c["glint"],(snap<.16)*go*max(0,1-sn)*.87)
    add(rgb,q,c["glass"],(abs(z-.83+1.9*sn)<.27)*~foot*go*max(0,1-sn))
    # The kick catches the shards on the sill. Take two rebounds off the lintel.
    bounce = min(k,1.)
    rebound = abs((4-d if take else d)-4.6*bounce*(1-bounce))
    add(rgb,i,c["glass"],(rebound<.38)*max(0,1-k)*go)
    if smashed>.03:
        # At impact a jagged circle opens from the point of contact.
        origin = 1. if take else 3.
        radius = abs((arc-origin+4)%8-4)
        hole = abs(radius-2.1*min(2.,age))
        if age<2.4:
            add(rgb,i,c["glint"],np.clip(1.65-hole*2.85,0,1)*(.62+.24*e.thump))
        for layer,idx in enumerate((i,q,j)):
            if layer==0:
                fall = 4-d if not take else d
                side = np.sign(arc-4)
                path = fall+.67*side
                if act in (1,3):
                    path = (arc if act==1 else abs(d-2))+.08*a["skew"][idx]
            elif layer==1:
                path = z+.54*y+x*.27
            else:
                path = abs(a["arc"][j]-4)
            # Different drag on each side of the window. Slivers flip between
            # the blue edge, a turquoise face and one silver tip.
            drift = a["fall"]*(1.-.21*layer)
            tooth = a["table"][layer,((path-drift)*103).astype(int)%2048]
            lit = (.95,.71,.36)[layer]*smashed
            facing = .5+.5*np.sin(3.2*path-2*drift)
            on = (tooth>.62+.035*(1-blast)+.07*layer)
            if layer==2:
                on &= ((a["x"][idx]>0)==bool(n//4%2)) | (a["y"][idx]>.76)
            if layer==1:
                on &= (y>0) if (take ^ bool(n//8%2)) else (y<0)
            if layer==0 and age<2:
                on &= radius<1.05+age*2.6
            add(rgb,idx,c["glass"],on*tooth*lit*(.37+.62*facing))
            add(rgb,idx,c["glint"],(tooth>.786)*on*lit*.62)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))
    # The double crouches, then tumbles from the impact point. The twin
    # stripes on the suit stay together even round the corner pieces.
    leap = np.exp(-a["jump"]/.64)
    at = (1.1 if n//16%2 else 4.95)+.65*np.sin(.29*t)+1.31*a["pitch"]
    if smashed>.44:
        at = a["roll"]%8
    offset = ((arc-at+4)%8-4)*a["direction"]
    size = .41+.22*h.level+.18*leap+.16*blast
    suit = abs(offset)<size
    stripe = (abs(offset+.255)<.074)|(abs(offset+.01)<.066)
    shine = (.65+.24*h.level+.28*leap)*s.hero_light
    rgb[i[abs(offset)<size+.115]] *= .04
    add(rgb,i,c["suit"],suit*shine)
    add(rgb,i,c["glint"],stripe*shine)
    rgb *= min(1.,.25+f.energy*3)
