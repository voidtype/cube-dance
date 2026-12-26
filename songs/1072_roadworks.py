"""The jackhammer rattles in one corner while a violet melody picks its way towards it
along the lintel. Snare hits throw out concrete in arcs. The bass pushes up a striped piston.
When the two rhythms lock, each impact stamps another hot paving stone into the street.
The second crew paves vertically, the third unzips both sides, then the road turns overhead."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Music Is Better", "artist": "Break", "bpm": 174.0, "seconds": 336}
SWATCHES = {"paint": "#ff5600", "iron": "#ffad38", "dust": "#a8b4c1",
            "paver": "#8724ff", "joint": "#f1a3ff", "plum": "#b11278"}


def setup(cube):
    g = Place(cube)
    # Street starts at a front foot. Fold its far end up, then carry it across the roof.
    x,y,z = (np.clip(q/.765,-1,1).astype(np.float32) for q in (g.x,g.y,g.z))
    roads = []
    for sign in (-1,1):
        u = (1-sign*x)*.5
        v = (1+y)*.5
        front = z>.98
        pavement = np.where(y<-.96, u, np.where(y>.96, 3-u, np.where(u>.5,1+v,4-v)))
        branch = np.where(y<0, u, 3-u) + (1-z)*.5
        path = np.where(front,pavement,branch)
        # Seven broad slabs per beam. Corner cages are the expansion joints.
        idx = np.flatnonzero(~g.corner & (front | (cube.rails & (np.abs(z)<.97))))
        cell = (path[idx]*7).astype(int)%28
        edge = np.abs((path[idx]*7)%1-.5)
        bit = np.flatnonzero((x*sign>.94)&front & (g.post | (g.corner & (y<0))))
        debris = np.flatnonzero((z>0) & ((x*sign>.94) | (y<-.98)))
        d = 1-sign*x + 1+y + .8*(1-z)
        roads.append((idx,cell,edge,front[idx],bit,(y[bit]+1)*.5,debris,d[debris]))
    return dict(score=Score(), tune=Hero("lead",365,990), g=g, x=x,y=y,z=z, roads=roads,
                age=np.full(28,99.), hot=np.zeros(28), start=0, side=0, head=0, gear=0.,
                chips=[], kick=9., t=0., bass=0., note=0., last=9., lock=0.,
                pick=0)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(tune=Hero("lead",365,990),chips=[],kick=9.,last=9.,start=0,lock=0.)
        w["age"].fill(99.)
        w["hot"].fill(0.)
    h,g = w["tune"], w["g"]
    s = w["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    x,y,z = w["x"], w["y"], w["z"]
    if s.drop:
        w["start"], w["head"], w["side"] = e.beats, 0, (s.drops-1)%2
        w["age"].fill(99.)
        pattern = (np.arange(28)+s.drops)% (3 if s.drops%2==0 else 2) == 0
        w["age"][pattern] = 0
        w["hot"][pattern] = .88
    n = e.beats-w["start"]
    block, flip, route = n//8%2,n//16%2,(n//32+max(0,s.drops-1))%4
    crash = np.clip((12-s.since)/4,0.,1.)
    run = max(crash,s.drive)
    w["lock"] += (max(run*.84,s.storm)-w["lock"])*(1-np.exp(-dt/1.5))
    locked = max(crash,w["lock"])
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt/.19))
    w["t"] += dt
    w["kick"] = 0 if e.kick else w["kick"]+dt
    w["last"] += dt
    w["age"] += dt
    if h.note:
        w["pick"] = min(5,int(h.pitch*6))
        w["note"] = .95
    else:
        w["note"] *= np.exp(-dt/.72)
    if e.snap:
        w["chips"] = w["chips"][-2:] + [[0., w["side"]]]
    # Three road gangs. New notes choose the stride, drums do the actual stamping.
    if (e.kick or e.snap or h.note) and w["last"]>.19:
        stride = 3 if e.kick else 2 if e.snap else 1
        w["head"] = (w["head"]+stride)%28
        a = w["head"]
        if route==1:
            a = 27-a
        elif route==2:
            a = (a//2 if a%2 else 27-a//2)
        elif route==3:
            a = (a+14)%28
        stamp = (a+np.arange(stride+block+int(crash>0)))%28
        w["age"][stamp] = 0.
        w["hot"][stamp] = 1. if h.note else .74
        if flip or crash:
            w["age"][27-stamp] = .13
            w["hot"][27-stamp] = .65
        w["last"] = 0.
    def paint(ids, tone, value):
        for k in range(3):
            rgb[ids,k] += tone[k]*value

    idx,cell,edge,front,bit,up,_,_ = w["roads"][w["side"]]
    age = w["age"][cell]
    keep = 2.15+2.1*locked+2.2*crash
    live = np.clip((keep-age)*.8,0,1)
    slab = live*(edge<.345)*np.where(front,1.,.62*locked)
    paint(idx,c["paver"],slab*(.45+.35*locked+.25*crash)*(.69+.31*w["hot"][cell]))
    paint(idx,c["joint"],slab*np.clip(1-age/.82,0,1)*w["hot"][cell])
    if crash:
        # The expansion joints split open on the downbeat.
        corner = np.flatnonzero(g.corner & (z>0) & ~f.cube.diagonals)
        paint(corner,c["plum"],.82*crash)

    # Piston strokes are deliberately uneven until the start of the chorus.
    w["gear"] += dt*(1.48+.29*np.cos(w["t"]*1.5))
    swing = (1-locked)*(.5-.5*np.cos(6.283*w["gear"])) + locked*min(1.,w["kick"]*2.2)
    ram = .04+.21*swing
    length = .25+.34*w["bass"]+.13*run
    shank = up-ram
    cuts = (shank*6)%1
    rgb[bit[(up<ram+length)&(up>0)]] *= .13
    foot = (up<.012) & ((~f.cube.diagonals[bit]) | (w["kick"]<.34))
    paint(bit,c["paint"],((shank>0)&(shank<length)&(cuts<.72) | foot)*(.78+.34*run))
    paint(bit,c["iron"],((shank>-.09)&(shank<.025))*(.46+.36*e.thump))
    if w["kick"]<1.3:
        # Push a buckled ridge along the ground.
        d = w["roads"][w["side"]][7]
        ids = w["roads"][w["side"]][6]
        gap = d-1.83*w["kick"]
        paint(ids,c["paint"],(np.abs(gap)<.32)*(.88-.53*w["kick"])*(.55+.55*run))
    for chip in w["chips"]:
        chip[0] += dt
        ids,d = w["roads"][chip[1]][6:]
        for j in range(3):
            a = chip[0]/(1.1+.32*j)
            if a<1:
                dist = .17+(1.52-.29*j)*4*a*(1-a)
                dust = (np.abs(d-dist)<.18)*(g.grain[ids]>.19+.12*j)
                paint(ids,c["dust"],dust*(1-a)*(.39+.31*run))
    w["chips"] = [chip for chip in w["chips"] if chip[0]<1.75]
    # Offbeat grit in the far joint.
    grit = np.flatnonzero(g.corner & (z>0) & (y>0) & f.cube.diagonals & ((x>0)==bool(block)))
    paint(grit,c["iron"],e.air*max(0.,1-4*abs(f.audio.beat-.5)))
    pull = .39+.61*np.clip(s.togo/8,0,1)
    alive = min(1.,.23+f.energy*3)
    rgb *= alive*s.light*pull*(.74+.16*run+.26*crash)

    # The tune plays a six-key lintel. Its echo moves from the back to the front on the side beams.
    key = (w["pick"]-2.5)*.30
    if flip:
        key = -key
    lintel = (y>.98) & (z>.98) & ~g.corner
    tune = np.abs(x-key)
    note = max(w["note"],h.level)
    ids = np.flatnonzero(lintel & (tune<.15+.13*note))
    rgb[ids] *= .24
    paint(ids,c["joint"],(.58+.55*note)*alive*s.hero_light*pull)
    where = .77*np.sin(w["t"]*.39) if not s.drops else 1-1.76*min(1.,h.since/s.span)
    thread = np.flatnonzero((y>.98) & (np.abs(z-where)<.19) & ~g.corner & (np.abs(x)>.98))
    paint(thread,c["paver"],(.48+.5*note)*alive*s.hero_light*pull)
