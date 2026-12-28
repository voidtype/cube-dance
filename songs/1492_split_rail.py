"""Gettysburg. Three crooked ash rails, a blue line on the ridge and a butternut
line below. For the first bars both hold their ground. The kick marches the
lower rank in, the snare answers from the ridge, the sub pries the rails apart.
Each pitched cry strikes a pale notch into the front fence. At the drop the
rank gets through at just one joint. A black hole tears open, throwing split
wood up and down. The next breach is from above, the last one forks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title":"Gettysburg", "artist":"Ivy Lab", "bpm":172.0, "seconds":267}
SWATCHES = {"ash":"#a3afae", "blue":"#1262ff", "butternut":"#ce6116",
            "chip":"#ffe6a5", "sky":"#7abcff"}
KNOBS = {"rail gap":Knob(1,.65,1.45), "stride":Knob(1,.45,1.6)}
PADS = {"breach":Pad("fire","chip"), "swap ranks":Pad("toggle","blue")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    p = np.flatnonzero(a.post)
    # Opposite inclines on neighbouring spans. Keep the two visible
    # ends of each split timber slightly offset on the truss chords.
    rake = np.sign(x[p]*z[p])*(.10+.34*(abs(x[p])-abs(z[p])))
    r = np.flatnonzero(cube.rails)
    u = np.where(abs(x[r]) < abs(z[r]),x[r]*np.sign(z[r]),-z[r]*np.sign(x[r]))
    i = np.flatnonzero(a.corner)
    return dict(score=Score(), hero=Hero("lead",310,890), p=p, r=r, i=i,
                y=y[p], side=np.sign(x[p]), front=z[p]>0, rake=rake,
                split=a.lane[p].astype(np.float32), u=u, top=y[r]>0,
                weight=np.where(z[r]>.73,1.,np.where(z[r]<-.73,.06,.60)).astype(np.float32),
                knot=a.near[i], cross=cube.diagonals[i], grain=a.grain[i],
                clock=0., kick=9., snap=9., hit=9., crack=99., start=0, pitch=.5,
                low=0., hand=1, target=1, tears=0)


def put(rgb,i,tone,w):
    j = np.flatnonzero(w>.012)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,890),kick=9.,snap=9.,hit=9.,crack=99.,
                 start=0,clock=0.,low=0.,tears=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    if s.drop:
        v.update(start=e.beats,tears=s.drops)
        if f.track and f.track.phrase:
            v["tears"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    act = (n//32+v["tears"])%3
    flip = n//8%2
    reverse = (v["tears"]==2) ^ f.pad["swap ranks"].active
    if s.drop or f.pad["breach"].pressed:
        v.update(crack=0.,target=-1 if v["tears"]==2 else 1)
    elif e.snap and s.storm>.62 and v["crack"]>9 and n%8<3:
        v.update(crack=0.,target=-v["target"])
    else:
        v["crack"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["hit"]>.32):
        v.update(hand=-v["hand"],hit=0.,pitch=h.pitch)
    else:
        v["hit"] += b
    low,t = v["low"],v["clock"]
    age = v["crack"]
    charge = max(0.,min(1.,(10-s.since)/2))
    # The half-time drums persist after the first heavy sub has set
    # the listening level. Honour those hits through the long verses.
    groove = min(.84,.36*e.voice+.39*low+.32*max(e.thump,e.crack))
    go = max(charge,s.drive,groove if s.drops else .50*groove)
    rest = min(1.,s.togo/8)
    force = (.41+.39*go+.32*charge)*(.28+.72*rest)
    still = (s.calm>6 and go<.32) or (s.opened<8 and not s.drops)
    lower,upper = (c["blue"],c["butternut"]) if reverse else (c["butternut"],c["blue"])

    # Two ranks, broken into files. On strong kicks the gaps close first
    # in front, then down the sides. A snare cuts back across their path.
    r,u = v["r"],v["u"]
    stride = f.knob["stride"]
    motion = 0. if still else (.32*flip+.18*(n%4)+.24*low)*stride
    span = (2.,2.65,1.4)[act]
    file = np.abs((span*u+np.where(v["top"],motion,-motion))%1-.5)
    line = file < (.088+.034*go+.13*charge)
    if still:
        line &= (v["weight"]>.9) & ((u>0)==v["top"])
    elif not charge:
        line &= (v["weight"]>.9) | ((u>0)==bool(flip))
    k,j = v["kick"],v["snap"]
    foot = abs(abs(u)-(.74-.78*min(1,k*stride)))<.22
    volley = abs(u*(1-2*flip)+.73-1.65*min(1,j*1.3))<.39
    bottom = line*(.54+.51*low)+foot*max(0,1.2-k)*go
    ridge = line*(.60+.3*e.air)+volley*max(0,1.15-j)*go
    put(rgb,r,lower,bottom*~v["top"]*v["weight"]*force)
    put(rgb,r,upper,ridge*v["top"]*v["weight"]*force)
    put(rgb,r,c["sky"],v["top"]*volley*max(0,1-1.3*j)*force)
    # Crossed braces and isolated sparks, whole knots on the impact side.
    i,q = v["i"],v["knot"]
    cross = v["cross"] ^ bool(n//16%2)
    fronts = q%2==1
    high = q%4>=2
    brace = cross & fronts & ((((q>=4)==high) ^ bool(flip)) | (charge>.1))
    hot = (q>=4)==(v["target"]>0)
    chips = (v["grain"]>.989-.09*e.air) | (charge*hot*fronts>.5)
    wood = (brace*(.39+.48*low)+chips*.73)*force
    put(rgb,i,lower,wood*~high)
    put(rgb,i,upper,wood*high)

    # Three rails. Their ends buckle at different angles, then break
    # free of one another on the post nearest the advancing line.
    p,y = v["p"],v["y"]
    weight = np.where(v["front"],1.,.76 if s.drops and not charge else .19).astype(np.float32)
    g = y-v["rake"]*(1-2*(n//16%2))
    spacing = (.25+.21*low+.06*np.sin(.4*t))*f.knob["rail gap"]
    joint = np.minimum(abs(g),abs(abs(g)-spacing))
    rail = np.clip((.054+.031*go+.010*(1-go)-joint)*45,0,1)
    put(rgb,p,c["ash"],rail*weight*(.32+.21*go+.17*e.crack+.24*charge))
    for sign,elapsed,tone in ((-1,k,lower),(1,j,upper)):
        d = sign*y
        step = .77-.57*min(1.,elapsed*1.45*stride)
        rank = abs(d-step)<.093+.08*low
        put(rgb,p,tone,weight*rank*max(0,1.15-elapsed)*(.3+.7*go))
    rgb *= s.light*(.28+.72*rest)
    # One sharp notch per tone, pitch picks the timber.
    mark = (round(v["pitch"]*2)-1)*spacing
    hit = max(np.exp(-v["hit"]/.52),h.level*.8)
    pick = (v["side"]==v["hand"]) & v["front"]
    put(rgb,p,c["chip"],pick*(abs(g-mark)<.12+.11*hit)*(.32+hit)*s.hero_light)

    if age < 8:
        target = v["front"] & ((v["side"]==v["target"]) | ((v["tears"]>=3) & (age>1.6)))
        lead = -1 if reverse else 1
        advance = lead*g+.82-min(.82,age*.85)
        power = min(1.,(8-age)/2)*s.hero_light
        if age<1:
            put(rgb,p,lower,target*(abs(advance)<.38)*power*1.28)
        else:
            a = age-1
            hole = min(.48,.54*a)*power
            rgb[p[target & (abs(g)<hole)]] *= .03
            flight = hole+(.15+.49*v["split"])*((a*.65)%1)
            splinter = abs(abs(g)-flight)<.105
            put(rgb,p,c["chip"],target*splinter*power)
            put(rgb,p,c["sky"],target*(abs(abs(g)-hole)<.055)*power)
            # Sheared fragments jump from the broken post to the opposite
            # one in pairs. Black travels with them between the two chips.
            dist = 1-u*v["target"]*np.where(v["top"],1.,-1.)
            d = dist-2.5*((a/2)%1)
            near = v["weight"]>.9
            rgb[r[near & (abs(d)<.42)]] *= .10
            put(rgb,r,c["chip"],near*(abs(abs(d)-.19)<.089)*power)
    rgb *= min(1.,.16+3.5*f.energy)
