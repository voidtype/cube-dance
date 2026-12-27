"""Two summers for the Arctic tern. A single white dart takes three edges
from a northern sun to the far southern foot. Each note gives it a wingbeat.
The ocean bucks on kicks and the snare sends spindrift over the horizon.
At the drop the bird hangs still and the whole planet rolls beneath it.
Now two suns trade places and the route home is along the other coast."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Far Out - Joris Voorn Remix", "artist": "Sebo K, Joris Voorn", "bpm": 126.0, "seconds": 417}
SWATCHES = {"ocean": "#0723be", "ice": "#009aff", "sun": "#ffb528", "tern": "#e5fbff"}
KNOBS = {"Glide": Knob(1,.25,2.1), "Tide": Knob(1,.45,1.6)}
PADS = {"Roll": Pad("fire","sun"), "Hover": Pad("hold","tern")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll the two coastlines. Both spend two legs in sight of the crowd.
    routes = []
    for path in ((3,7,5,4),(7,3,1,0),(3,1,5,4),(7,5,1,0)):
        index,arc,barb = [],[],[]
        for k,(a,b) in enumerate(zip(path,path[1:])):
            i,d = cube.route(a,b)
            keep = ~cube.corners[i]
            if k==0:
                keep |= d<.16
            keep |= d>.84
            i,d = i[keep],d[keep]
            index.append(i)
            arc.append(d+k)
            barb.append(np.where((abs(x[i])>.89).astype(int)+(abs(y[i])>.89)+(abs(z[i])>.89)>1,1.,-1.))
        routes.append((np.concatenate(index),np.concatenate(arc).astype(np.float32),
                       np.concatenate(barb).astype(np.float32)))
    front = np.flatnonzero(z>.73)
    angle = np.arctan2(y[front],x[front])
    # Distance along a swell travelling from the waterline towards shore.
    floor = np.flatnonzero((y<-.74)&(z>-.42))
    shore = 1.-z[floor]+.88*abs(x[floor])
    ocean = np.flatnonzero((z>.55)|((z>-.76)&~cube.corners)|((z<-.76)&(abs(x)>.93)&cube.posts))
    return dict(ocean=ocean,score=Score(),hero=Hero("lead",325,1470),x=x[ocean],y=y[ocean],z=z[ocean],
                near=np.where(z[ocean]>.68,1.,np.where(z[ocean]<-.7,.43,.74)).astype(np.float32),
                routes=routes,front=front,angle=angle,floor=floor,shore=shore,
                clock=0.,kick=9.,snap=9.,roll=99.,wing=9.,
                sea=0.,tilt=0.,journey=0.,push=0.,coast=0,base=0,pitch=.5,low=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,1470),clock=0.,kick=9.,snap=9.,roll=99.,
                 wing=9.,sea=0.,tilt=0.,journey=0.,push=0.,coast=0,base=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop or f.pad["Roll"].pressed:
        v.update(roll=0.,base=e.beats,coast=0,journey=.84,push=0.,wing=0.)
    else:
        v["roll"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1.-np.exp(-b/.12))
    low = v["low"]
    n,t,r = e.beats-v["base"],v["clock"],v["roll"]
    noon = max(0.,min(1.,(13.-r)/4))
    go = max(s.drive,noon)
    act = (s.scene+int(s.drops>0))%4
    ebb = 1 if n//8%2 else -1
    wide = n//16%2
    v["wing"] += b
    if h.note or (h.on and v["wing"]>.32 and abs(h.pitch-v["pitch"])>.22):
        v.update(wing=0.,pitch=h.pitch,push=min(.28,v["push"]+.11+.08*h.pitch))
    leap = v["push"]*(1.-np.exp(-b/.12))
    v["push"] -= leap
    if not f.pad["Hover"].held and r>1.8:
        v["journey"] += (b*(.042+.105*go)+leap)*f.knob["Glide"]
    if v["journey"]>=3.:
        v["journey"] %= 3.
        v["coast"] = (v["coast"]+1)%4

    # The pole tips over half a turn in four beats. Thereafter the axis
    # precesses, shifting the direction of the wind every eight beats.
    v["sea"] += b*(.18+.3*go+.45*low)
    tilt = (.38+.13*act)*np.sin(.146*t)+.16*np.sin(.36*t)
    if s.drops:
        tilt += np.pi+.32*np.sin(v["sea"]*.24)
    if r<4:
        p = r/4
        tilt = np.pi*(p*p*(3-2*p))
    elif r<12:
        tilt = np.pi+.44*np.sin((r-4)*np.pi/4)
    v["tilt"] += (tilt-v["tilt"])*(1-np.exp(-b/.32))
    angle = np.float32(v["tilt"])
    x,y,z = v["x"],v["y"],v["z"]
    long = x*np.cos(angle)-y*np.sin(angle)
    lat = y*np.cos(angle)+x*np.sin(angle)+.23*z
    # Cold and warm currents on either side of a sharp, moving horizon.
    ripple = np.sin(3.2*long+2.7*z-v["sea"])
    swell = (.10+.14*low)*ripple
    k = v["kick"]
    thump = max(0.,1.-k)
    sea = lat+.18-swell+(.18+.31*go)*thump
    band = (.19+.18*low+.085*go+.19*noon)*f.knob["Tide"]
    water = np.clip((band-abs(sea))*20,0,1)
    line = np.clip((.083+.085*e.thump-abs(sea-band*.72))*28,0,1)
    # A snare sends a breaking wave up both posts, rolled under in summer two.
    spray = np.abs(sea+1.15-2.65*v["snap"])
    foam = np.clip((.16-spray)*22,0,1)*max(0.,1.-v["snap"]*.94)
    wind = np.sin(long*19+z*10+v["sea"]*2.8*ebb)
    hat = max(0.,1.-abs(f.audio.beat-.5)*5)*min(1.,3.2*e.air)
    fleck = (wind<-.87)&(sea<-.18)
    # A second latitude emerges in alternating phrases.
    tropic = np.abs(sea-(.92 if wide else -.91))
    current = (tropic<.09+.06*low)*(wind<.23)*go
    depth = v["near"]
    blue = (water*(.67+.33*go)+current*.81)*depth
    ice = (line*(.34+.57*go)+foam*(.24+.76*go)+fleck*hat*.69)*depth
    for ch in range(3):
        rgb[v["ocean"],ch] = c["ocean"][ch]*blue + c["ice"][ch]*ice
    # The kick breaks on the front beach, then runs back along both sides.
    i = v["floor"]
    shore = v["shore"]
    wave = np.abs(shore-3.3*k)
    comb = np.abs(shore-.58-.49*low)
    wash = np.maximum((wave<.32)*thump,(comb<.19)*low*.71)
    rgb[i] += c["ice"]*(wash*go)[:,None]
    rgb *= s.light*(.23+.77*min(1.,s.togo/8))*(1.-.22*h.shine)

    # Each sun is a disc on the front truss. During the roll the old sun
    # sinks and the far one comes up through the opposite corner.
    i = v["front"]
    orbit = 2.35-angle+.17*np.sin(.21*t)
    if s.drops and r>=12:
        orbit += .52*np.sin(t*np.pi/16)
    cosine = np.cos(v["angle"]-orbit)
    size = .285+.115*low+.05*go+.24*noon
    sun = np.clip((cosine-np.cos(size))*38+.5,0,1)
    other = np.clip((-cosine-np.cos(size+.06))*38+.5,0,1)
    swap = min(1.,max(0.,r/4)) if s.drops or r<12 else 0.
    north = max(.08,1.-swap,noon*.9)
    south = max(swap,noon)
    disc = sun*north+other*south
    power = s.hero_light*(.54+.28*go+.18*noon)
    lit = np.flatnonzero(disc>.01)
    for ch in range(3):
        rgb[i[lit],ch] = rgb[i[lit],ch]*(1.-disc[lit])+c["sun"][ch]*disc[lit]*power

    # White forked tail and a dark slot behind the point. On the dive
    # to the back foot, its reflection flies back over the near shore.
    coast = v["coast"]
    way = (coast+(2 if s.drops else 0))%4
    a = v["journey"]
    hit = max(h.level,np.exp(-v["wing"]/.37))
    for copy in (0,1):
        if copy and a<1.78:
            continue
        i,d,barb = v["routes"][way if not copy else (way^1)]
        ahead = a if not copy else 1.86-(a-1.78)*1.42
        gap = ahead-d
        wing = (.086+.135*hit)*barb
        point = (gap>-.088)&(gap<.081)
        fork = (gap>.134)&(gap<.31+wing)
        strength = min(1.,(a-1.78)*4) if copy else 1.
        feather = np.maximum(point*1.,fork*(.44+.48*hit))*strength
        lit = np.flatnonzero((gap>-.12)&(gap<.54))
        value = feather[lit]*(.72+.43*hit)*s.hero_light
        for ch in range(3):
            rgb[i[lit],ch] = rgb[i[lit],ch]*(1.-.92*strength)+c["tern"][ch]*value
    rgb *= min(1.,.18+3*f.energy)
