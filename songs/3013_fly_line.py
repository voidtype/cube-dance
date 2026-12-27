"""A primrose fly line folds back on itself over a cobalt river. A tiny
russet feather jumps with the high notes, but never quite touches the water.
When the break lands the line shoots from the back of the frame, down the
bank, and rests in a widening silver ring. Cast again from the other bank,
then both at once. Between casts the bass rolls water over the peat stones."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Cast Away", "artist":"Etherwood", "bpm":173.01, "seconds":257}
SWATCHES = {"silk":"#fff69c","hackle":"#ff4105","pool":"#123afa",
            "deep":"#061573","stone":"#a2441b","ring":"#bce7ff"}
KNOBS = {"reach":Knob(1.,.48,1.36), "current":Knob(1.,.28,1.85)}
PADS = {"cast":Pad("fire","hackle"), "double":Pad("toggle","silk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    routes,casts,radii = [],[],[]
    for sign in (1,-1):
        u = sign*x
        # Rod at the high near corner. Unroll along the lintel, then
        # bend down the far post. The outgoing and returning lines run
        # on different strips of the truss, touching at the fold.
        top = (y>.78) & (z>.78) & (abs(u)<.91)
        down = (u>.78) & (z>.78) & ~top
        i = np.flatnonzero(top | down)
        place = np.where(top,1+u,3-y)
        outer = np.where(top,y,u)>.924
        routes.append((i,place[i],outer[i]))
        # The shooting head travels a whole depth before it turns down.
        overhead = (u>.78) & (y>.78) & (z<.8)
        j = np.flatnonzero(overhead | ((u>.78) & (z>=.8)))
        casts.append((j,np.where(overhead,1+z,3-y)[j]))
        radii.append(np.sqrt((u-.92)**2+(y+.91)**2+(z-.92)**2))
    bed = np.flatnonzero((y<-.78)&~cube.posts)
    bank = np.flatnonzero(cube.posts)
    roof = np.flatnonzero((y>.78)&cube.rails&(abs(z)<.8))
    stones = np.sin(4*x[bed]+3*z[bed])+.6*np.sin(9*z[bed]-5*x[bed])
    return dict(score=Score(),hero=Hero("lead",470,1040),routes=routes,casts=casts,radii=radii,
                bed=bed,stones=stones,river=x[bed]*2.6+z[bed]*3.2,front=z[bed]>.73,
                bank=bank,up=y[bank]+1,near=z[bank]>.7,side=np.sign(x[bank]),
                roof=roof,depth=z[roof],lean=np.sign(x[roof]),time=0.,cast=999.,trip=0,
                start=0,loop=0.,flick=0.,note=9.,pitch=.3,low=0.,snap=9.,kick=9.,
                current=0.,flip=False,drive=0.)


def edge(d,w):
    return np.clip(.5+56*(w-abs(d)),0,1)


def put(rgb,idx,col,level):
    hot = np.flatnonzero(level>.008)
    if hot.size:
        rgb[idx[hot]] += col*level[hot,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",470,1040),cast=999.,trip=0,start=0,
                 flick=0.,note=9.,snap=9.,kick=9.,low=0.,drive=0.,loop=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["cast"] += b
    if s.drop or f.pad["cast"].pressed:
        v.update(cast=0.,trip=v["trip"]+1,start=e.beats,loop=.25)
        ph = getattr(f.track,"phrases",None)
        if s.drop and ph:
            v["trip"] = sum(p.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                            for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    age,t,n = v["cast"],v["time"],e.beats-v["start"]
    burst = np.clip((11-age)/3,0,1)
    v["drive"] += (s.drive-v["drive"])*(1-np.exp(-b/1.2))
    go = max(burst,v["drive"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    low = v["low"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,flick=.35+.46*h.pitch)
    jerk = v["flick"]*(1-np.exp(-b/.19))
    v["flick"] -= jerk
    hit = max(np.exp(-v["note"]/.48),h.level*.53)
    k = v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    slap = v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"] = not v["flip"]
    v["current"] += b*(.17+.52*go+.65*low)*f.knob["current"]
    drift = v["current"]
    way = int(v["trip"]==2) ^ int((n//32)%2)
    double = f.pad["double"].active or (v["trip"]>=3 and age<12)
    build = np.clip(1-s.togo/24,0,1)
    light = s.light*(1-.79*min(1.,build*1.5))
    # Only the highest stones break the surface once the sub comes in.
    # The water splits into separate cobalt ribbons as it runs past them.
    i = v["bed"]
    surface = np.sin(v["river"]+drift+.34*np.sin(v["river"]*2-drift))
    rock = v["stones"]>1.04+.37*low
    current = (surface>.045-.22*low) & ~rock
    near = np.where(v["front"],1.,.48)
    put(rgb,i,c["pool"],current*near*(.42+.44*go+.22*burst))
    put(rgb,i,c["stone"],rock*near*(.56+.21*e.thump))
    put(rgb,i,c["ring"],edge(surface-.16,.106)*near*(.17+.49*e.air))
    # The kick surges up the bank in a crest with dark blue water
    # trailing behind. The bass pulls a second tide towards it.
    j,u,side = v["bank"],v["up"],v["side"]
    face = np.where(v["near"],1.,.39)
    level = .18+.71*low+.19*np.sin(side+drift)
    tide = edge(u-level,.098+.10*low)
    put(rgb,j,c["pool"],tide*face*(.35+.6*go))
    if k<1.4:
        travel = u if n//16%2==0 else np.where(side>0,2-u,u)
        d = 1.84*k-travel
        put(rgb,j,c["deep"],edge(d-.23,.206)*face*go)
        put(rgb,j,c["pool"],edge(d,.14+.07*burst)*face*go)
        put(rgb,j,c["ring"],edge(d,.047)*face*go*.82)
    # A snap lifts the loose coils of line behind the rod. Alternate
    # the banks, then pull them together for the next cast.
    r = v["roof"]
    z = v["depth"]*v["lean"]*(-1 if v["flip"] else 1)
    if slap<1.5:
        uncoil = edge(z+.79-1.32*slap,.35+.17*low)
        put(rgb,r,c["silk"],uncoil*(.12+.75*go)*max(0.,1-.58*slap))
    if go>.2:
        put(rgb,r,c["pool"],edge(z-.48*np.sin(drift),.17+.09*low)*go)
    rgb *= light

    # One loop, with a pause at full extension. The fly trails the fold
    # on the way out. Each note snaps it up on a shorter piece of line.
    v["loop"] += b*(.047+.072*go)+jerk*.047
    angle = v["loop"]*2*np.pi
    loop = .5+.5*np.clip(1.26*np.sin(angle),-1,1)
    reach = min(3.82,(1.75+.29*(int(v["loop"])%4)+.6*go+.83*build)*f.knob["reach"])
    fold = .67+loop*(reach-.67)
    tail = min(fold-.06,.19+(.37+.28*go)*(1+np.cos(angle))+.25*hit)
    fly = fold-tail
    if age<1.8:
        fold,fly = 2.,1.88
    pairs = (way,1-way) if double else (way,)
    for bank in pairs:
        i,d,outer = v["routes"][bank]
        carrying = np.clip((age-1.5)/2,0,1)
        silk = ((d<fold)&outer) | ((d<fold)&(d>fly)&~outer)
        strength = (.48+.24*go+.18*hit)*(.77 if double else 1.)
        feather = edge(d-fly,.154+.094*hit)
        put(rgb,i,c["silk"],silk*strength*s.hero_light*(.35+.65*carrying)*(1-.94*feather))
        if age<1.15:
            # The rod snaps across the crowd before the line straightens.
            bend = 1.73-1.37*age
            put(rgb,i,c["silk"],edge(d-bend,.45)*(.95-.36*age))
            put(rgb,i,c["hackle"],edge(d-bend-.53,.13)*1.2)
        put(rgb,i,c["ring"],edge(d-fold,.069)*s.hero_light*carrying)
        put(rgb,i,c["hackle"],feather*(.87+.5*hit)*s.hero_light*carrying)
        # The line shoots out over the water, lays down and peels away.
        if age<9:
            j,p = v["casts"][bank]
            tip = min(3.94,.7+2.43*age)
            loose = max(0.,(age-1.5)*.72)
            strand = (p<tip-.13)&(p>loose)
            put(rgb,j,c["silk"],strand*(.94 if not double else .73))
            put(rgb,j,c["hackle"],edge(p-tip,.195)*max(0.,min(1.,6-age)))
            # The surface seen in cross section. A thin silver lip and a
            # broader blue underside separate as the circle grows.
            if age>1.32:
                radius = (age-1.32)*.57
                delta = v["radii"][bank]-radius
                ripple = edge(delta,.092)*.84
                swell = edge(delta+.17+.09*radius,.19)*.88
                for ch in range(3):
                    rgb[:,ch] += c["ring"][ch]*ripple+c["pool"][ch]*swell
    rgb *= min(1.,.23+3.5*f.energy)
