"""A grass rat works on the foot of one tall stalk in double bites.
A bass shadow flies overhead and the teeth stop. Each kick kicks up turf,
the snare scatters chaff. The last fibres give on the drop and the stalk
slaps down across the front, carried away by a plague of little eyes.
On its return two stems topple into one another and are carried upstairs.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Grass Rat", "artist": "Frequent", "bpm": 180.0, "seconds": 355}
SWATCHES = {"leaf":"#6ee600", "stem":"#00ad49", "owl":"#4073ff",
            "buff":"#ffb95d", "eyes":"#fff7bc"}
KNOBS = {"scurry": Knob(1, .28, 2.1), "sway": Knob(1, 0, 1.9)}
PADS = {"gnaw": Pad("fire","buff"), "timber": Pad("fire","leaf")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    front = (z>.76) & (cube.posts | cube.corners | (np.abs(x)<.8))
    i = np.flatnonzero(front)
    # Unwrap the outline. Zero is the root, one the tip on the left.
    path = np.where(np.abs(x)>np.abs(y),np.where(x<0,.5+y*.5,2.5-y*.5),
                    np.where(y>0,1.5+x*.5,3.5-x*.5))
    floor = np.flatnonzero((y<-.79) & ~cube.posts)
    roof = np.flatnonzero((y>.79) & ~cube.posts)
    p = np.flatnonzero(cube.posts)
    def bed(ids):
        u = np.where(np.abs(x[ids])<np.abs(z[ids]),x[ids],z[ids])
        return (ids,u,np.where(z[ids]>.75,1.,np.where(z[ids]>.08,.36,.08)).astype(np.float32))
    return dict(score=Score(), hero=Hero("bass",44,190), front=i, path=path[i],
                outside=(np.abs(x[i])+z[i]>1.91), floor=bed(floor), roof=bed(roof),
                p=p, up=.5+.5*y[p], back=z[p]<0, side=np.sign(x[p]),
                j=np.flatnonzero(cube.corners & (z>0) & cube.diagonals),
                fall=99., kick=9., snap=9., bite=4., pass_age=9., cut=0.,
                t=0., leg=0., way=1, start=0, crop=0, peck=0, weight=0.)


def paint(rgb, ids, c, a):
    lit = np.flatnonzero(a>.01)
    rgb[ids[lit]] += a[lit,None]*c


def eyes(u, rate, step):
    d = u*rate-step
    return np.abs(np.abs(d-np.rint(d))-.143)<.066


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",44,190), fall=99., kick=9., snap=9., bite=4.,
                 pass_age=9., cut=0., t=0., leg=0., start=0, crop=0, peck=0, weight=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["pass_age"] += b
    v["bite"] += b
    if h.note or (h.on and v["pass_age"]>1.2 and abs(v["weight"]-h.pitch)>.13):
        v.update(pass_age=0., way=-v["way"], weight=h.pitch)
    if s.drop or f.pad["timber"].pressed:
        v.update(fall=0., start=e.beats, cut=0., kick=0., crop=v["crop"]+1)
        if s.drop and f.track and f.track.phrase:
            v["crop"] = sum(q.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,q in enumerate(f.track.phrases) if q.time <= (f.track.elapsed or 0))
    age = v["fall"]
    v["fall"] += b
    n = e.beats-v["start"]
    cross, turn, scene = n//8%2, n//16%2, (n//32+v["crop"])%4
    double = v["crop"]%2==0 and v["crop"]>0
    rush = max(0.,min(1.,(12-age)/3))
    run = max(rush, s.storm if v["crop"] and s.drive>.4 else 0.)
    go = max(rush,s.drive)
    k, snap, owl = v["kick"], v["snap"], v["pass_age"]
    t = v["t"]
    v["leg"] += b*f.knob["scurry"]*(.27+.95*go+1.5*e.thump)*(-1 if turn else 1)
    step = v["leg"]
    low = min(1.,max(h.level,e.rumble))
    manual = f.pad["gnaw"].pressed
    if manual or (owl>.52 and v["bite"]>1.1 and (e.snap or e.beat or v["bite"]>2.8)):
        v.update(bite=0., peck=1-v["peck"], cut=min(.94,v["cut"]+.07))
    gnaw = max(0., 1-abs(v["bite"]-.11)*6, 1-abs(v["bite"]-.48)*6)
    if owl<.4 and not manual:
        gnaw *= .1
    # Grass tufts folded by running feet. The kick sends a ridge both ways.
    j, d, depth = v["floor"]
    wave = np.abs(np.abs(d)-min(1.,k*1.17))
    turf = np.sin(d*(13 if scene==1 else 9)+.9*np.sin(t+d*3)+.46*step)
    paint(rgb,j,c["stem"], (turf>.29)*depth*(.25+.58*go+.17*e.air))
    paint(rgb,j,c["leaf"], (wave<.23)*depth*max(0.,1-k*.78)*(.26+.74*go))
    # A low note spreads two indigo wings above the stalk. The centre
    # is cut out, with a buff leading feather on each wing.
    j,d,depth = v["roof"]
    centre = v["way"]*(-.64+1.28*min(1.,owl/1.45))
    dist = np.abs(d-centre)
    wing = .19+.44*low+.17*v["weight"]
    power = max(.48*low,1-owl*.66)*(.57+.43*go)
    paint(rgb,j,c["owl"], (dist<wing)*(dist>.18)*depth*power)
    paint(rgb,j,c["buff"], (np.abs(dist-wing)<.07)*depth*power)
    # The backbeat knocks pieces off the cut. They tumble in opposite
    # directions on the two posts, down again in the next eight.
    p, y, side = v["p"], v["up"], v["side"]
    offset = np.where((side>0) ^ bool(cross), y, 1-y)
    chaff = offset-.14-1.1*snap+.39*snap**2
    spray = (chaff<.08) & (chaff>-.28) & ((chaff*8)%1<.62)
    paint(rgb,p,c["buff"], spray*(~v["back"] | bool(cross))*max(0.,1-snap*.75)*(.37+.63*go))
    # Wild shoots on the far side register the bass under the owl.
    stems = (y<.14+.53*low) & v["back"] & ((y*5+side*.3+step*.13)%1<.63)
    paint(rgb,p,c["stem"], stems*go*.33)
    paint(rgb,v["j"],c["buff"],np.full(len(v["j"]),max(0.,1-snap*1.6)*go*.68))
    # Paired eyes race along the floor, then up all four sides.
    for row,(j,d,depth) in enumerate((v["floor"],v["roof"])):
        amount = max(run, (.48 if not row else .18)*go)
        count = 3 if scene in (0,2) else 4
        paint(rgb,j,c["eyes"],eyes(d,count,step*(1-2*row))*depth*amount)
    if run>.05:
        paint(rgb,p,c["eyes"],eyes(offset,5,step)*run*np.where(v["back"],.09,1.))
    dim = .18+.82*min(1.,max(0.,s.togo/8))
    rgb *= dim*s.light
    # Lay the stem around its foot as it falls. The leading end whips
    # past the far corner, springs back and the rats take the weight.
    i, u = v["front"], v["path"]
    fallen = age<13 or run>.49
    cut = max(v["cut"],e.lift)
    sway = f.knob["sway"]*(.07+.18*cut)*np.sin(1.4*t)
    for bank in range(2 if double and fallen else 1):
        q = (3-u)%4 if bank or (v["crop"]==3 and fallen) else u
        if fallen:
            fall = min(1., age/1.65)**2
            rebound = .13*np.sin(8*(age-1.65))*np.exp(-2*max(0.,age-1.65)) if age>1.65 else 0.
            carry = max(0.,age-2)*(.35 if double else .23)
            if age>10:
                carry += .22*np.sin(1.5*t)+.18*e.thump
            root = -fall+rebound-carry
            length = .92 if not double else .73
        else:
            root, length = .02+.05*gnaw, .91+sway
        q = (q-root)%4
        taper = (q<length) & ((q>.16) | v["outside"] | (cut<.37))
        notch = (np.abs(q-.23)<.076*cut+.044*gnaw) & (not fallen)
        body = taper & ~notch
        joints = ((q*5+.24*np.sin(t))%1<.15)
        gain = (.58+.34*go+.24*rush)*s.hero_light*(.42+.58*dim)
        paint(rgb,i,c["leaf"],body*gain)
        paint(rgb,i,c["eyes"],(body & joints)*gain*.79)
        if fallen:
            paint(rgb,i,c["buff"],(np.abs(q-length)<.09)*gain)
        else:
            teeth = np.abs(q-.135-.14*v["peck"])<.029+.062*gnaw
            paint(rgb,i,c["buff"],teeth*(.38+.84*gnaw)*s.hero_light)
            paint(rgb,i,c["eyes"],eyes(q,3.3,.48)*teeth*s.hero_light)
    rgb *= min(1.,.34+4*f.energy)
