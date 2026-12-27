"""Wind-up teeth for All Talk. Little peppermint incisors on bubblegum gums
skip along the front sill. Each syllable clicks a tooth down. The posts heckle
in turn, then a third mouth answers from the roof. The springs freeze at the
build and a giant jaw falls down both posts, bites and sticks in a grin.
Later bites come from below, from both sides and finally in two halves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"All Talk", "artist":"IMANU", "bpm":172.0, "seconds":281}
SWATCHES = {"gum":"#ff218c", "root":"#b20741", "enamel":"#d9fff8", "spring":"#14e8cc"}
KNOBS = {"overbite":Knob(1,.45,1.5), "wind up":Knob(1,.3,2.)}
PADS = {"chomp":Pad("fire","enamel"), "lockjaw":Pad("hold","gum")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Each mouth has a gum on the outside chord, teeth on the inside.
    rail = np.flatnonzero(cube.rails & (z>.98))
    post = np.flatnonzero(cube.posts)
    key = np.flatnonzero(cube.rails & (abs(z)<.99))
    hinge = np.flatnonzero(cube.corners & (z>.98))
    return dict(score=Score(),hero=Hero("voice",325,1000),rail=rail,x=x[rail],
                high=y[rail]>0, outside=abs(y[rail])>1.15, face=z[rail]>1.15,
                post=post,y=y[post],right=x[post]>0,front=z[post]>0,cheek=abs(x[post])>1.15,
                key=key,z=z[key],side=np.sign(x[key]),roof=y[key]>0,
                hinge=hinge,wire=cube.diagonals[hinge],cross=x[hinge]*y[hinge]>0,
                turn=0., note=9., pitch=.5, word=0, slap=9., stomp=9., bite=99.,
                drop=0, start=0, lean=1, wind=0., low=0., jaw=0., speed=0.)


def paint(rgb,i,col,level):
    k = np.flatnonzero(level>.012)
    rgb[i[k]] += level[k,None].astype(np.float32)*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",325,1000),note=9.,slap=9.,stomp=9.,bite=99.,
                 turn=0.,word=0,drop=0,start=0,low=0.,jaw=0.,wind=0.,speed=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["bite"] += b
    if s.drop or f.pad["chomp"].pressed:
        v["bite"] = 0.
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    n = e.beats-v["start"]
    age,edition = v["bite"],v["drop"]
    grin = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,grin)
    act = (n//32+edition)%4
    mirror = n//8%2
    locked = f.pad["lockjaw"].held
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["stomp"] = 0. if e.kick else v["stomp"]+b
    if e.snap:
        v["lean"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.17 and v["note"]>.24):
        v.update(note=0.,pitch=h.pitch,word=v["word"]+1)
        v["speed"] += .33
    call = max(h.level*.72,np.exp(-v["note"]/.34))
    kick,snap = np.exp(-v["stomp"]/.41),np.exp(-v["slap"]/.45)
    wind = min(1.,max(0.,s.togo/8))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["speed"] *= np.exp(-b/.28)
    if not locked:
        v["turn"] += b*(.4+drive*.81+1.8*v["speed"])*f.knob["wind up"]*wind
        v["wind"] += b*(.42+2*low+1.6*e.lift)*f.knob["wind up"]
    v["jaw"] += ((1. if locked else max(kick,call))-v["jaw"])*(1-np.exp(-b/.09))
    jaw = v["jaw"]
    t = v["turn"]
    tooth,gum,root,spring = c["enamel"],c["gum"],c["root"],c["spring"]
    # A staggered row. On the kick the long teeth from the lower gum fit
    # the spaces between the short ones above.
    i,x,top = v["rail"],v["x"],v["high"]
    width = .54+.21*drive+.27*grin
    centre = (1-grin)*(.88-.54*width)*np.sin(t)*(1-2*top.astype(np.float32))
    dist = abs(x-centre)
    local = (x-centre)*(4.1 if act!=2 else 5.2)+.5*top+.16*jaw
    gap = abs(local-np.rint(local))
    mouth = (dist<width)
    high = min(1.,.12+.58*drive+.34*snap+.27*(s.opened>=24))
    gain = np.where(top,high,.83+.17*kick)
    enamel = mouth & ~v["outside"] & (gap<.245+.104*jaw)
    paint(rgb,i,gum,mouth*v["outside"]*gain*(.56+.27*jaw))
    paint(rgb,i,tooth,enamel*gain*(.58+.29*jaw+.2*grin))
    # One crowned tooth per new syllable. The first mouth keeps talking
    # even before the answer above has wound itself up.
    selected = (np.rint(local)==(v["word"]%5-2)) & (gap<.42)
    # Cut out the whole tooth before inlaying the mint cap.
    rgb[i[selected]] *= 1-.95*call
    paint(rgb,i,spring,selected*(~top | (drive>.6))*call)
    paint(rgb,i,tooth,selected*v["face"]*call*.22)

    # Two hinges, wound on alternating snares. The bass spins the key
    # backwards and forwards along the four side rails.
    i = v["hinge"]
    catch = v["cross"]==bool(v["lean"]>0)
    paint(rgb,i,root,~v["wire"]*(.25+.65*low)*drive)
    paint(rgb,i,spring,v["wire"]*catch*(.15+.86*snap)*drive)
    i,z = v["key"],v["z"]
    screw = z*v["side"]+.45*v["roof"]
    helix = np.cos(9*screw+v["wind"]*(1-2*mirror))
    paint(rgb,i,root,(helix>.49)*(z>-.35)*drive*(.38+.61*low))
    paint(rgb,i,spring,(helix>.86)*drive*(.23+.69*e.air))
    # Clattering jaws. A snare shoots the upper row down, the lower row
    # springs up on the kick. One side talks over the other after 16 beats.
    i,y,r = v["post"],v["y"],v["right"]
    lead = r==bool(v["lean"]>0)
    shift = .24*np.sin(t*.7)*(2*r.astype(np.float32)-1)
    if act==1:
        shift *= -1
    if n//16%2:
        shift += .24*(1-2*lead.astype(np.float32))
    separation = .76-(.24+.23*low)*drive
    upper = shift+separation-.36*snap-.2*jaw
    lower = shift-separation+.35*kick+.18*jaw
    if age<2.2:
        # The hinged jaw drops once, meets the other row, then bounces.
        u = min(1.,age/1.35)
        arc = 1-u*u if age<1.35 else .27*np.sin(np.pi*(age-1.35)/.85)
        upper,lower = .095+1.03*arc,-.095-.76*arc
        if edition==1:
            lower = -.12
        elif edition==2:
            upper = .12
        elif edition>=4:
            upper,lower = upper+.19*r,lower-.19*(~r)
    elif locked:
        upper,lower = .11,-.11
    reach = (.26+.12*drive+.085*grin)*f.knob["overbite"]
    d = np.minimum(abs(y-upper),abs(y-lower))
    weight = np.where(v["front"],.36+.46*drive+.18*lead,.31*drive*lead*(grin>.1 or snap>.22))
    teeth = (d<reach)&(abs(d*4.8-np.rint(d*4.8))<.32)
    paint(rgb,i,gum,(d<reach)*v["cheek"]*weight*(.63+.35*low))
    paint(rgb,i,tooth,teeth*~v["cheek"]*weight*(.42+.46*jaw+.32*grin))
    paint(rgb,i,spring,(abs(y-upper)<.12)*snap*drive)
    paint(rgb,i,gum,(abs(y-lower)<.19)*kick*drive)
    if age<2.2:
        # Solid mint cutting edges bracket the black space between jaws.
        edge = np.minimum(abs(y-upper),abs(y-lower))
        fang = v["front"] & (edge<.155)
        rgb[i[fang]] = spring*(1.15+.2*call)
        rgb[i[fang & (edge<.043)]] = tooth
    rgb *= (.26+.74*wind)*s.light*min(1.,.28+3*f.energy)*(1+.27*grin)
