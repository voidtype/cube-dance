"""Paths. Scouts bring a crumb from the high far corner to a low front nest.
The fast returners reinforce their trail while the detours cool to slate.
Each clear tone puts a bright grain in another ant's jaws. A finger erases
the warm route on the drop. The colony piles up at the cut, fans out in
both directions and rejoins across it, first overhead and then underfoot.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Paths - Contemplate", "artist": "M", "bpm": 120.0, "seconds": 259}
SWATCHES = {"ant":"#ff4250", "scent":"#be233a", "ash":"#44557e",
            "grain":"#fff5ac", "nest":"#ff8222"}
KNOBS = {"stride":Knob(1.,.5,1.7), "scent":Knob(1.,.35,1.8)}
PADS = {"wipe":Pad("fire","ash"), "grain":Pad("fire","grain")}
# All routes share the same two destinations. The middle two take the
# scenic route. Two shorter, less obvious shortcuts emerge at the cut.
WAYS = ((6,7,3,1), (6,7,5,1), (6,2,3,7,5,1), (6,4,5,7,3,1),
        (6,2,3,1), (6,4,5,1))
BINS = 96


def setup(cube):
    links = sorted({tuple(sorted((a,b))) for path in WAYS for a,b in zip(path,path[1:])})
    # Each cell can be visited in either direction. Corner lacing belongs
    # to the nearest end of the front path and to no other edge.
    cells = np.full(cube.n,-1,int)
    lengths = np.arange(BINS)
    for j,(a,b) in enumerate(links):
        idx,d = cube.route(a,b)
        here = ~cube.corners[idx] | (cells[idx]<0) | bool(a%2 and b%2)
        cells[idx[here]] = j*BINS+np.minimum(BINS-1,(d[here]*BINS).astype(int))
    paths = []
    for way in WAYS:
        paths.append(np.concatenate([links.index(tuple(sorted((a,b))))*BINS+
                       (lengths if a<b else lengths[::-1]) for a,b in zip(way,way[1:])]))
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    cells[cells<0] = BINS*len(links)
    dist = [np.linalg.norm(cube.xyz-cube.corner_xyz[k],axis=1).astype(np.float32)/2.6 for k in (1,7)]
    return dict(score=Score(), hero=Hero("lead",330,780), paths=paths, cells=cells,
                dust=np.zeros(BINS*len(links)+1,np.float32), lane=((cube.xyz[:,2]>1.16) & ~cube.corners),
                front=np.where(z>.79,1.,.46).astype(np.float32), corner=cube.corners,
                trim=cube.diagonals, dist=dist, count=0, ants=[], weight=np.ones(6),
                step=0, kick=9., clap=9., gap=99., cut_at=1.5, cut=0, home=0, note=0., last=.5,
                bass=0., t=0., start=0, direction=1, crumbs=cube.rng.random(cube.n)<.13)


def render(f,rgb):
    st,c = f.state, f.colour
    dust,paths = st["dust"],st["paths"]
    if f.discontinuity:
        dust.fill(0)
        st.update(ants=[],weight=np.ones(6),step=0,kick=9.,clap=9.,gap=99.,home=0,
                  count=0,hero=Hero("lead",330,780),note=0.,start=0,bass=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["gap"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.17))
    if s.drop or (f.pad["wipe"].pressed and st["gap"]>2):
        if s.drop:
            st["start"] = e.beats
        st["count"] += 1
        st["cut"] = st["home"]
        st["cut_at"] = 1.5 if st["count"]%2 else 2.5
        st["gap"] = 0.
        st["weight"][:] = 1.
        st["ants"] = [[st["cut"],st["cut_at"]+.25*side,-side,.6,True,0.] for side in (-1,1)]
        # Stop a queue at each lip. Release the search parties from
        # all three approaches to the junction just behind the break.
        for j in range(6):
            st["ants"].append([j,1.+.13*(j%3),1 if j<4 else -1,.69+.06*j,j<2,0.])
    age = st["gap"]
    fan = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,fan)
    k,a,low = st["kick"],st["clap"],st["bass"]
    n = e.beats-st["start"]
    if e.beat:
        st["weight"] *= .92
        if n%8==0 and age>6:
            st["home"] = int(np.argmax(st["weight"][:2]))
        if n%32==16:
            st["weight"][1-st["home"]] += 1.5
    # The riff recruits carriers on the visible part of the winning path.
    # Ordinary workers set out on a kick. A scout samples the other paths.
    sung = h.note or (h.on and abs(h.pitch-st["last"])>.20 and h.since>.08 and st["note"]<.35)
    if sung or f.pad["grain"].pressed:
        st["note"], st["last"] = 1.,h.pitch
        route = st["home"] if h.pitch<.62 else 1-st["home"]
        st["ants"].append([route,1.13+.47*h.pitch,1,.68,True,0.])
    st["note"] *= np.exp(-b/.44)
    if e.kick or (e.beat and go>.5) or not st["ants"]:
        st["step"] += 1
        step = st["step"]
        route = st["home"]
        if age<6 or step%4==0:
            route = (step+n//8)%6
        elif step%3==0:
            route = 1-route
        direction = -1 if (n//8+step//3)%2 else 1
        pos = .02 if direction>0 else len(paths[route])/BINS-.02
        st["ants"].append([route,pos,direction,.44+.11*(step%3),False,0.])
    # Tiny shared trail map. Each ant deposits scent only where it stepped.
    dust *= np.exp(-b/(f.knob["scent"]*(.86+.97*go)))
    bodies, cargo = np.zeros_like(dust),np.zeros_like(dust)
    kept = []
    for ant in st["ants"][-11:]:
        j,at,way,pace,grain,wait = ant
        path = paths[j]
        advance = pace*b*(.64+.59*go+.39*low)*f.knob["stride"]
        new = at+way*advance
        if j==st["cut"] and age<5 and abs(new-st["cut_at"])<.24:
            new = st["cut_at"]-.24*way
            ant[5] += b
        if new<0 or new>=len(path)/BINS:
            st["weight"][j] += 3*BINS/len(path)
            continue
        ant[1] = new
        kept.append(ant)
        head = int(new*BINS)
        lo,hi = sorted((head,int(at*BINS)))
        dust[path[max(0,lo-4):hi+5]] = 1.
        width = 1.28 if grain else 1.
        for back,radius,bright in ((0,4,1.),(12,3,.59),(24,6,.82)):
            mid = head-way*round(back*width)
            idx = path[max(0,mid-radius):max(0,mid+radius)]
            bodies[idx] = np.maximum(bodies[idx],bright)
        if grain:
            mid = head+way*11
            cargo[path[max(0,mid-6):max(0,mid+6)]] = 1.
    st["ants"] = kept
    cell = st["cells"]
    front = st["front"]
    # Cooling side paths and a warm three-edge highway, broken by the finger.
    hot = np.zeros_like(dust)
    hot[paths[st["home"]]] = 1.
    if age<8:
        spread = min(1.,max(0.,1-age/8))
        for j,path in enumerate(paths):
            dust[path] = np.maximum(dust[path],(.32+.20*spread)*min(1.,age*3+.28))
    gap = np.zeros_like(dust)
    if age<6:
        width = int(BINS*.23*min(1.,6-age))
        centre = int(BINS*st["cut_at"])
        gap[paths[st["cut"]][centre-width:centre+width]] = 1.
    glint = st["lane"] | st["trim"]
    trace = dust*(.26+.40*low+.35*fan)
    trail = (trace*hot)[:,None]*c["scent"] + (trace*(1-hot))[:,None]*c["ash"]
    rgb[:] = trail[cell]*(np.where(glint,1.,.13)*front)[:,None]
    # The low nest breathes in great concentric steps. The clap knocks
    # a cloud of crumbs off the opposite corner, sparkling on the hats.
    nest,store = st["dist"]
    mouth = .13+.22*low+.09*fan
    pit = (nest<mouth)*(.32+.46*low)*(~st["corner"] | st["trim"])
    wave = (abs(nest-.09-.77*k)<.12)*max(0.,1-k)*(.5+.52*go)
    chip = (abs(store-.08-.89*a)<.15)*max(0.,1-a)*(.4+.64*go)
    grit = st["crumbs"]*(store<.48)*min(1.,2*e.air)*go
    rgb += (pit+wave)[:,None]*c["nest"]
    rgb += (chip+grit)[:,None]*c["grain"]
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Dark belt between the body and its cargo. The leading grain is the
    # last light to leave before the whole ant column breaks apart.
    ants = bodies*(.69+.31*go+.27*fan)
    traffic = ants[:,None]*c["ant"]+cargo[:,None]*c["grain"]
    rgb += traffic[cell]*(front*s.hero_light)[:,None]
    if age<6:
        rgb *= (1-gap[cell])[:,None]
    rgb *= min(1.,.12+3.3*f.energy)
