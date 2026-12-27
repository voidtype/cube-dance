"""A scrambled disk. Each syllable picks up one white fragment and writes
it home beside its own kind. Kicks squeeze the empty space, claps swap banks.
The drop is the last piece home, four unbroken bars. The next one joins them
across corners, then the disk splits into two copies reading opposite ways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Every Little Piece (Hot Since 82 Remix)", "artist":"Thomas Schumacher, Caitlin Devlin, Hot Since 82",
        "bpm":122.0, "seconds":432}
SWATCHES = {"teal":"#00c896", "clay":"#ee502e", "cream":"#ffb96e", "read":"#f7ffff"}
KNOBS = {"piece":Knob(1.,.5,1.65), "transfer":Knob(1.,.4,2.)}
PADS = {"move":Pad("fire","read"), "pack":Pad("hold","teal")}
N = 24
SIZE = 4*N


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    front = np.flatnonzero((z>.74)&cube.edges)
    vertical = cube.posts[front]
    edge = np.where(vertical,np.where(x[front]<0,0,2),np.where(y[front]>0,1,3))
    along = np.choose(edge,[y[front],x[front],-y[front],-x[front]])
    u = np.clip((along/.77+1)*.5,0,.99999)
    data = np.flatnonzero(cube.rails & (abs(z)<.76)&(abs(x)>.74))
    hub = np.flatnonzero(cube.corners & (z>0))
    bank = np.where(y[hub]>0,np.where(x[hub]>0,2,1),np.where(x[hub]>0,3,0))
    v = dict(score=Score(), hero=Hero("voice",345,900), rng=cube.rng, front=front,
             edge=edge, u=u, pos=edge+u, data=data, side=x[data]>0, top=y[data]>0,
             b=(z[data]+.77)/1.54, hub=hub, lace=cube.diagonals[hub], bank=bank,
             disk=np.zeros(SIZE,int), goal=np.zeros(SIZE,int), order=np.arange(SIZE),
             read=0., source=0, dest=0, age=9., kick=9., clap=9., bass=0.,
             block=-1, start=0, drop=0, swap=0,  clock=0., packed=False)
    scatter(v,0)
    return v


def scatter(v,layout):
    # Same number of each colour in memory before and after the sort.
    g = v["goal"].reshape(4,N)
    g.fill(0)
    for j in range(4):
        width = (13,10,14,11)[(j+layout)%4]
        start = (N-width if j%2 else 0) if layout%2 else (N-width)//2
        g[j,start:start+width] = (1,2,1,3)[(j+layout)%4]
    v["disk"][:] = v["rng"].permutation(v["goal"])
    v["order"] = np.roll(np.arange(SIZE),-N*(layout%4))
    if layout%2:
        v["order"] = v["order"][::-1]


def pick(v,pitch,reserve):
    disk,goal,order = v["disk"],v["goal"],v["order"]
    need = order[(goal[order]!=0)&(disk[order]!=goal[order])]
    if need.size<=reserve and need.size<48:
        # Keep a few scraps loose until the last bar. In the meantime
        # revisit two files of the same colour on opposite parts of the disk.
        ready = np.flatnonzero((goal==disk)&(goal!=0))
        dest = int(ready[min(len(ready)-1,int(pitch*len(ready)))])
        twins = np.flatnonzero((disk==goal[dest])&(goal==disk))
        source = int(twins[np.argmax(abs((twins-dest+SIZE//2)%SIZE-SIZE//2))])
    else:
        dest = int(need[0])
        loose = np.flatnonzero((disk==goal[dest])&(goal!=disk))
        source = int(loose[min(len(loose)-1,int(pitch*len(loose)))])
    v.update(source=source,dest=dest,age=0.,read=0.)


def write(v):
    disk,a,b = v["disk"],v["source"],v["dest"]
    if disk[a]!=v["goal"][a]:
        disk[a],disk[b] = disk[b],disk[a]
    v["read"] = 1.


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.007)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",345,900),age=9.,kick=9.,clap=9.,bass=0.,block=-1,
                 start=0,drop=0,swap=0,clock=0.,packed=False,read=1.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,block=-1)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.5)
    n = e.beats-v["start"]
    layout = v["drop"]+n//32
    shape = (layout+v["drop"]//4)%3
    fan = np.clip((10-s.since)/2,0,1)
    go = max(fan,s.drive)
    packed = f.pad["pack"].held or (s.drops>0 and s.storm>.61 and s.togo>8)
    if v["block"]!=n//64 or v["packed"]!=packed or s.drop:
        scatter(v,layout)
        v.update(block=n//64,packed=packed,age=9.,read=1.)
    if packed:
        v["disk"][:] = v["goal"]
    v["clock"] += dt
    v["age"] += dt
    if v["read"]<1:
        v["read"] += dt*f.knob["transfer"]/.48
        if v["read"]>=1:
            write(v)
    if e.snap:
        v["swap"] ^= 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.10))
    low = v["bass"]
    if h.note or f.pad["move"].pressed or s.drop or (e.beat and v["age"]>1.65 and go>.4):
        if v["read"]<1:
            write(v)
        reserve = min(17,max(0,int(s.togo*.65)),max(0,18-4*((n%64)//16)))
        pick(v,h.pitch if h.note else (n%8)/8,reserve)
    # A kick physically moves blocks together. Each eighth beat switches
    # which end of the beam holds the first byte.
    i,u,j = v["front"],v["u"],v["edge"]
    flip = ((j%2)==1) ^ (n//8%2==1)
    k = v["kick"]
    kick = max(0.,1.-k/.8)**2
    w = np.where(flip,1-u,u)
    bond = (j%2==0) ^ (n//16%2==1)
    if packed:
        # First four bars stand alone, then fuse across adjacent corners.
        if shape==0:
            w = np.abs(w-.5)*1.55
        elif shape==1:
            w = np.where(bond,w,1-w)
        else:
            w = np.where(bond,abs(w-.5)*1.72,w)
        cut = .37+.17*low+.15*kick+.14*fan
        if shape==1:
            cut += .08*np.sin(1.57*v["clock"]+np.pi*j)
        cell = np.where(w<cut,np.take((1,2,1,3),(j+layout)%4),0)
        power = (.72+.16*low+.14*kick+.13*fan)*(1-.15*h.shine)
    else:
        # The fragments have black gutters. Close them as the next chorus approaches.
        coord = w*(1+.25*kick*bond)
        coord = np.where(flip,1-coord,coord)
        slot = np.clip((N*coord).astype(int),0,N-1)+j*N
        cell = v["disk"][slot].copy()
        gutter = .24*min(1.,s.togo/16)
        cell[(coord<0)|(coord>=1)|(N*coord%1<gutter)] = 0
        if v["read"]<1:
            cell[slot==v["source"]] = 0
        power = (.48+.27*go+.15*kick+.08*low)*(1-.18*h.shine)
    for key,tone in enumerate(("teal","clay","cream"),1):
        add(rgb,i,c[tone],(cell==key)*power)
    # Bass fills four short buffers in the depth of the cube. Snap sends
    # a clay cursor back to the front and flips the diagonal write heads.
    b,top = v["b"],v["top"]
    side = v["side"] ^ bool(v["swap"])
    idx = v["data"]
    level = (.10+.48*low)*np.where(side^top,1.,.65)
    add(rgb,idx,c["teal"],(b>1-level)*(b*10%1>.24)*go*.73)
    add(rgb,idx,c["clay"],(abs(b-1.32*v["clap"])<.135)*go)
    add(rgb,idx,c["cream"],(abs(b-1+1.45*k)<.092)*(top^side)*go*.88)
    idx,bank = v["hub"],v["bank"]
    hit = (bank%2==v["swap"])
    add(rgb,idx,c["clay"],hit*v["lace"]*go*(.24+.52*e.crack))
    if packed:
        add(rgb,idx,c["teal"],(~hit)*(~v["lace"])*(.34+.29*low+.21*fan))
    rgb *= s.light*(.20+.8*np.clip(s.togo/8,0,1))
    # The white read head takes the shorter path around the front,
    # dimming the scraps immediately beside it so the transfer reads clearly.
    a,b = (v["source"]+.5)/N,(v["dest"]+.5)/N
    progress = min(1.,v["read"])
    if packed:
        # Land within the visible bar even when its anchoring end has flipped.
        target = int(b)
        end = (j==target)&(cell!=0)
        b = target+float(np.mean(u[end]))
        a = b+2
    else:
        for_dest = ((int(b)%2==0) ^ (n//16%2==1))
        anchor = int(b)+int((int(b)%2==1) ^ (n//8%2==1))
        b = anchor+(b-anchor)/(1+.25*kick*for_dest)
    head = a+((b-a+2)%4-2)*progress**2*(3-2*progress)
    distance = abs((v["pos"]-head+2)%4-2)
    width = (.067+.036*h.level)*f.knob["piece"]
    gain = max(.24+.65*h.level,min(1.,max(0.,1.7-v["age"])))
    rgb[i[distance<width+.059]] *= 1-.93*gain
    add(rgb,i,c["read"],(distance<width)*gain*.87*s.hero_light)
    add(rgb,idx,c["read"],(abs((bank-head+2)%4-2)<width)*gain*.87*s.hero_light)
    rgb *= min(1.,.18+3.6*f.energy)
