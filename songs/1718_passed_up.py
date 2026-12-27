"""A white crowd surfer with a lime wristband. A forest of violet hands
passes them from the front barrier up to the roof, sagging between catches.
Each new low growl gives the rider a shove. The first drop pitches them
straight over the crowd to the back rail. A second queue runs the other way
on the next drop. At the last one everyone dives back down into the pit."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Passed Up","artist":"Emperor","bpm":171.94,"seconds":322}
SWATCHES = {"uv":"#6212ee", "palm":"#bb4aff", "shirt":"#fff9ff", "band":"#98ff00"}
KNOBS = {"stride":Knob(1,.58,1.52),"reach":Knob(1,.45,1.55)}
PADS = {"dive":Pad("fire","shirt"), "encore":Pad("hold","palm")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    routes = []
    # Lay a ruler across each journey, measuring in edge lengths. The
    # couplers belong to the outgoing edge so a shoulder turns the corner.
    for path in ((1,5,7,3,2,6),(5,1,3,7,6,2),(3,2,6),(7,6,2),
                 (3,7,5,1,0,2),(7,3,1,5,4,6)):
        dist = np.full(cube.n,-9,np.float32)
        for k,(a,b) in enumerate(zip(path,path[1:])):
            i,u = cube.route(a,b)
            dist[i] = k+u
        i = np.argsort(dist)
        i = i[dist[i]>=0]
        routes.append((i,dist[i],len(path)-1))
    # Palm widths, phases and individual reach stay attached to the rail.
    xyz = np.stack((x,y,z),1)
    axis = np.abs(xyz).argmin(1)
    d = xyz[np.arange(cube.n),axis]
    group = ((d+1)*6).astype(int)+16*(axis+3*(x>0)+6*(y>0)+12*(z>0))
    rng = cube.rng
    phase = rng.uniform(0,6.283,400)[group].astype(np.float32)
    reach = rng.uniform(.45,1,400)[group].astype(np.float32)
    width = abs((d+1)*6%1-.5)
    outer = np.sort(abs(xyz),axis=1)[:,1]>.93
    return dict(score=Score(),hero=Hero("bass",58,230),routes=routes,
                x=x,y=y,z=z,phase=phase+5*x+2.8*z,amp=np.where(z>.74,1.,np.where(z>-.43,.54,0.)).astype(np.float32),width=width,reach=reach,outer=outer,
                front=z>.74,post=axis==1,roof=(axis!=1)&(y>0),floor=(axis!=1)&(y<0),
                clock=0.,riders=[],age=9.,kick=9.,snare=9.,side=1,start=0,
                shove=0.,drop=0,number=0,swing=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(riders=[],age=9.,kick=9.,snare=9.,start=0,shove=0.,drop=0,
                 number=0,swing=0.,hero=Hero("bass",58,230))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["age"] += b
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap or s.drop else v["snare"]+b
    if e.snap:
        v["side"] *= -1
    if s.drop:
        v["start"],v["drop"] = e.beats,s.drops
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                     for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
        # The heave. Clear the rail and bring the next shirt up immediately.
        v["riders"] = [[2,.16],[3,.16]] if v["drop"]==2 else [[2,.23]]
        v["age"] = 99.
    n = e.beats-v["start"]
    act = (n//32+v["drop"])%3
    burst = np.clip((10-s.since)*.5,0,1)
    go = max(s.drive,burst)
    if h.note:
        v["shove"] = 1.
    v["shove"] *= np.exp(-b/.26)
    throw = v["shove"]
    # A new pair of feet at the barrier on a downbeat. Leave more room
    # in a breakdown, then queue them shoulder to shoulder in the drop.
    interval = (2.4 if burst or f.pad["encore"].held else 4.5 if go>.5 else 11.)
    if (s.drop or f.pad["dive"].pressed or
        (v["age"]>interval and (e.kick or h.note or e.beat)) or
        (not v["riders"] and f.energy>.06)):
        direction = (v["number"]+n//8)%2 if act!=1 else n//16%2
        down = (v["drop"]>=3 and n//8%2==0) or f.pad["dive"].pressed
        v["riders"] = v["riders"][-3:]+[[direction+4*down,.5 if s.drop else .12]]
        v["age"],v["number"] = 0.,v["number"]+1

    x,y,z = v["x"],v["y"],v["z"]
    front,post,roof,floor = v["front"],v["post"],v["roof"],v["floor"]
    # Each hand reaches just before the body gets there, then lets go.
    near = np.zeros_like(y)
    shirt = np.zeros_like(y)
    band = np.zeros_like(y)
    for rider in v["riders"]:
        path,at = rider
        i,u,length = v["routes"][path]
        launch = path in (2,3)
        pace = 1.03 if launch else .19+.25*go+.15*throw+.13*e.thump
        thin = (.5+.5*np.cos(12.57*at))*(1-.55*go)
        at += b*pace*f.knob["stride"]*(1-.54*thin)
        rider[1] = at
        # When hands give way the shirt slips from outer to inner strips.
        lo,hi = np.searchsorted(u,(at-.71,at+.95))
        i = i[lo:hi]
        gap = u[lo:hi]-at
        slip = (thin>.61)&v["outer"][i]
        palm = np.clip((.8-abs(gap-.13))*2.4,0,1)
        near[i] = np.maximum(near[i],palm)
        body = (abs(gap)<.267+.054*throw)&~slip
        shirt[i] = np.maximum(shirt[i],body*np.where(gap<-.18,.53,1.))
        band[i] = np.maximum(band[i],(gap>.11)&(gap<.224))
    v["riders"] = [r for r in v["riders"] if r[1]<v["routes"][r[0]][2]+.34]

    # Bass rolls through the pit in banks of arms. Kick launches an entire
    # row, snare catches it and flings the wave across the ceiling.
    v["swing"] += b*(.75+go)
    wave = .5+.5*np.sin(v["phase"]-v["swing"])
    base = v["reach"]*(.19+.28*wave+.24*e.rumble)*f.knob["reach"]
    people = floor | (post & (y<-.33)) | (roof & (near>.16))
    density = np.clip(.15+.33*go+.27*near,0,1)
    fingers = (v["width"]<base*density)*people
    amp = v["amp"]
    palms = fingers*amp*(.37+.43*wave+.2*h.level)
    hands = (v["width"]<base*(.31+.29*go)) & (near>.05)
    support = hands*near*(.54+.27*go)*amp
    rise = -1.03+2.47*min(1.,v["kick"])**.75
    sweep = y-rise+.12*x*(-1 if n//8%2 else 1)
    catch = abs(x*v["side"]+1-2.45*v["snare"])
    mass = (post & (abs(sweep)<.235+.17*e.rumble))*max(0,1-v["kick"]**3)
    rake = roof*(catch<.42)*max(0,1-v["snare"]**2)
    gain = amp*(.22+.74*go)
    support += (mass+rake)*gain
    # At the drop a forest of wrists shoots up on both sides of the pit.
    if burst:
        salute = post & (v["width"]<.28) & (y<.65+.27*e.rumble)
        palms += salute*amp*(.76*burst)
    for ch in range(3):
        rgb[:,ch] = palms*c["uv"][ch]+support*c["palm"][ch]
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # The lime wristband punches through a white sleeve on each low note.
    level = s.hero_light*(.69+.2*throw+.12*burst)
    i = np.flatnonzero(shirt)
    rgb[i] = c["shirt"]*(shirt[i,None]*level)
    rgb[band>0] = c["band"]*level
    rgb *= min(1.,.1+f.energy*3)
