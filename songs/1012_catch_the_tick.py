"""Contagious. Twelve peach metronomes swing at unrelated speeds. A synth
note catches one of the four nearest weights and turns it ivory. A teal
tick spreads from that edge into its neighbours, taking their time with it.
The break leaves them free again. At the first drop the twelve weights
hit their stops together. At the next they bounce away in opposite pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Contagious", "artist": "Haywyre", "bpm": 115.0, "seconds": 233}
SWATCHES = {"wood": "#ff693c", "peach": "#ffb07d", "tick": "#00f9cd",
            "ivory": "#fffadf"}
KNOBS = {"arc": Knob(1., .38, 1.2), "weight": Knob(1., .52, 1.58)}
PADS = {"catch": Pad("fire","tick"), "unison": Pad("hold","ivory")}


def setup(cube):
    # Clockwise from the lintel, then the four rods pointing away from us,
    # then the far square. The weights never have to cross a joint.
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero(cube.edges)
    u = np.min(np.abs(cube.xyz[i]),axis=1)
    depth = np.abs(z[i])==u
    post = cube.posts[i]
    side = np.where(post,np.where(x[i]>0,1,3),np.where(y[i]>0,0,2))
    edge = np.where(depth,4+np.where(y[i]>0,np.where(x[i]>0,1,0),np.where(x[i]>0,2,3)),
                    side+8*(z[i]<0))
    along = np.where(depth,-z[i],np.where(post,-y[i]*np.sign(x[i]),x[i]*np.sign(y[i])))
    # Parallel rods share stations. Compute the swing once per millimetre
    # station, then copy it to the matching lights on the other rods.
    stations, index = np.unique(3000*edge+np.rint(1000*along).astype(int)+1200,return_inverse=True)
    edge, along = stations//3000, (stations%3000-1200)/1000.
    j = np.flatnonzero(cube.corners & (z>0))
    joint = np.where(y[j]>0,np.where(x[j]>0,1,0),np.where(x[j]>0,2,3))
    rods = np.arange(12)
    # Shortest distance between connected metronomes, in hinges.
    gaps = np.abs(rods[:,None]%4-rods%4)
    dist = np.minimum(gaps,4-gaps)+np.abs(rods[:,None]//4-rods//4)
    return dict(hero=Hero("lead",325,965), score=Score(), i=i, edge=edge,
                along=along.astype(np.float32), j=j, joint=joint, index=index,
                diag=cube.diagonals[j], rods=rods, dist=dist,
                phase=np.array([.0,.48,1.3,.22,1.8,.59,1.2,.73,.12,.87,1.64,1.02]),
                rates=16/np.array([17,21,14,13,23,19,15,22,12,18,25,20]),
                t=0., start=0, last=0, day=0, beat=0., k=9., sn=9., note=9., pitch=.5,
                caught=np.zeros(12,np.float32), pearl=np.zeros(12,np.float32), lock=np.zeros(12), low=0., calls=[], gap=9.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,965), t=0., start=0, day=0, beat=0., k=9., sn=9.,
                 note=9., low=0., calls=[], gap=9.)
        for key in ("caught","pearl","lock"):
            v[key].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["beat"] = 0. if e.beat else v["beat"]+b
    if s.drop:
        v.update(start=e.beats,day=s.drops,beat=0.)
        if f.track and f.track.phrase:
            v["day"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["lock"].fill(1.)
        v["caught"].fill(1.)
    n = e.beats-v["start"]
    mirror,answer = n//8%2,n//16%2
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["sn"] = 0. if e.snap else v["sn"]+b
    v["note"] += b
    k,sn = v["k"],v["sn"]
    caught,pearl = v["caught"],v["pearl"]
    v["gap"] += b
    caught *= np.exp(-b/(.31+.23*go))
    pearl *= np.exp(-b/.34)
    # Keep the solo audible above even the fast answering notes.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.17 and v["note"]>.22) or f.pad["catch"].pressed:
        p = (2,3,1,0)[min(3,max(0,int(h.pitch*4)))]
        if p==v["last"]:
            p = (p+1+2*mirror)%4
        v.update(last=p,note=0.,pitch=h.pitch)
        pearl[p] = 1.
        if v["gap"]>1.72 or f.pad["catch"].pressed:
            v["gap"] = 0.
            v["calls"] = (v["calls"]+[[0.,p]])[-3:]
    if h.on:
        pearl[v["last"]] = max(pearl[v["last"]],h.level*.72)
    for call in v["calls"]:
        lag = v["dist"][call[1]]*(.36-.14*go)
        caught[(lag>=call[0]) & (lag<call[0]+b)] = 1.
        call[0] += b
    v["calls"] = [a for a in v["calls"] if a[0]<1.6]

    # Each spring keeps running even when latched, so release restores its
    # own swing. During the build they latch in order, front to back.
    r = v["rods"]
    near = r<4
    build = max(0.,1-s.togo/32)
    latch = np.maximum(caught*(.23+.49*go),np.clip(build*12-r,0,1))
    if f.pad["unison"].held or burst:
        latch[:] = 1.
    v["lock"] += (latch-v["lock"])*(1-np.exp(-b/.33))
    clock = n+v["beat"]
    free = np.pi*(v["phase"]+v["t"]*v["rates"])
    tempo = clock if not answer else clock*.5
    if s.scene%3==1 and not burst:
        tempo = tempo-.23*(r%4)
    elif s.scene%3==2 and not burst:
        tempo = tempo*(1+(r//4==1))
    pair = (v["day"]==2) ^ bool(mirror)
    sync = np.pi*(tempo+(r%2)*pair)
    lock = v["lock"]
    swing = np.cos(free)*(1-lock)+np.cos(sync)*lock
    velocity = -np.sin(free)*(1-lock)-np.sin(sync)*lock
    # A kick throws the floor and the far ends out to the stops, while
    # bass changes how far the pendulums travel on the way back.
    throw = np.exp(-k/.36)*((r%4==2) | ((r>=4)&(r<8)))
    arc = np.clip((.49+.24*low+.09*go)*f.knob["arc"]+.29*throw,.16,.88)
    centre = swing*arc
    centre += .16*np.sign(swing)*pearl*(1-burst)
    width = (.113+.038*go+.047*low+.083*burst+.088*pearl+.11*throw)*f.knob["weight"]
    power = np.where(near,1.,np.where(r<8,.34+.33*go,.19+.22*go))
    power *= .58+.24*go+.29*burst+.14*caught
    edge,x = v["edge"],v["along"]
    off = x-centre.astype(np.float32)[edge]
    d = np.abs(off)
    half = width.astype(np.float32)[edge]
    case = np.clip((half-d)*44+.5,0,1)
    teal = np.maximum(caught,.91*burst)[edge]
    tail = -off*np.sign(velocity).astype(np.float32)[edge]
    length = (.18+.28*np.abs(velocity)+.13*low).astype(np.float32)[edge]
    trail = np.clip(1-(tail-half)/length,0,1)*(tail>half+.055)
    # A dark joint separates the weight from its stem.
    paint = c["wood"]*(case*(1-teal)+.56*trail*(1-teal))[:,None]
    paint += c["tick"]*(case*teal+.55*teal*trail)[:,None]
    paint += c["peach"]*((d<half*.61)*(1-.86*teal))[:,None]
    paint *= power.astype(np.float32)[edge,None]
    # The snare sends the end stops hurtling down the front posts.
    stop = np.abs(np.abs(x)-(1-1.66*sn))<.19
    paint += c["tick"]*(stop*(edge%2==1)*(edge<4)*max(0.,1-1.45*sn)*(.4+.7*go))[:,None]
    hat = max(0.,1-abs(f.audio.beat-.5)*6)*e.air
    paint += c["peach"]*((np.abs(x)>.83)*(edge%2==0)*hat)[:,None]

    # A pair of laced pivots clacks at each turnaround.
    j = v["joint"]
    arrival = np.clip((np.maximum(-centre[:4],np.roll(centre[:4],1))-.36)*3.6,0,1)
    pivots = arrival[j] * (.45+.55*v["diag"])
    rgb[v["j"]] = (c["peach"]*(1-burst)+c["tick"]*burst)*(pivots*(.58+.31*low+.22*burst))[:,None]
    dim = s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    rgb *= dim
    paint *= dim
    paint += c["ivory"]*((d<half*.86)*pearl[edge]*1.38*s.hero_light)[:,None]
    rgb[v["i"]] = paint[v["index"]]
    rgb *= min(1.,.12+3.8*f.energy)
