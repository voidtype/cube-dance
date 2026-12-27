"""Meteorites, cut again. Inside a slab of blue ice the same iron crystal
shows through in three directions. Each sung note saws a new gold vein
through the frost. The break leaves a black stone and a rim of ice.
At the first drop the crystal bursts out of the cut and pins all eight
corners. At the second the two halves strike each other. At the last
the stone splits into a shower, every fragment trailing its own gold cut.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Meteorites - Danny Byrd Remix", "artist": "London Elektricity/Elsa Esmeralda", "bpm": 173.0, "seconds": 316}
SWATCHES = {"ice":"#00e6d7", "iron":"#4934ed", "nickel":"#ceffff", "gold":"#ff9507"}
KNOBS = {"crystal":Knob(1,.54,1.6), "shear":Knob(1,0,2)}
PADS = {"slice":Pad("fire","gold"), "split":Pad("fire","ice")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.76)
    # Directions in the octahedral iron slice, and the path of each
    # vein as it continues into the depth of the ice.
    a, b = .866025*x[i], .5*y[i]
    axes = (a+b, a-b, 2*b)
    d = np.flatnonzero(cube.rails & (np.abs(z)<.76))
    rear = np.flatnonzero(cube.posts & (z<0))
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",315,812), i=i, x=x[i], y=y[i],
                axes=axes, depth=d, z=z[d], skew=np.sign(x[d]*y[d]),
                rear=rear, height=y[rear], j=j, cross=cube.diagonals[j],
                close=z[j]>0, pair=x[j]*y[j]>0, top=y[i]>.75, base=y[i]<-.75,
                t=0., cut=9., pulse=9., crack=9., since=99., index=0, start=0,
                low=0., pitch=.5, count=0, lines=[], shear=0., push=0.)


def add(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.012)
    rgb[i[j]] += colour*amount[j,None]


def vein(u, width):
    return np.clip((width-np.abs(u-np.rint(u)))*35+.5,0,1)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,812), t=0., cut=9., pulse=9., crack=9., since=99.,
                 index=0, start=0, low=0., pitch=.5, count=0, lines=[], shear=0., push=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["cut"] += b
    v["pulse"] = 0. if e.kick else v["pulse"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if s.drop or f.pad["split"].pressed:
        v.update(since=0., start=e.beats, index=v["index"]+1, pulse=0., shear=0., push=0.)
        if s.drop and f.track and f.track.phrase:
            v["index"] = sum(q.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                             for a,q in enumerate(f.track.phrases) if q.time <= (f.track.elapsed or 0))
    age = v["since"]
    v["since"] += b
    n = e.beats-v["start"]
    answer, flip = n//8%2, n//16%2
    scene = (n//32+v["index"])%3
    split = max(0.,min(1.,(11-age)/3))
    go = max(s.drive,split)
    storm = max(split,s.storm*go)
    k, snap, t = v["pulse"], v["crack"], v["t"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    if e.kick:
        v["push"] += (.16+.2*low)*(-1 if answer else 1)
    v["shear"] += (v["push"]-v["shear"])*(1-np.exp(-b/.18))
    shift = (v["shear"]+.22*np.sin(.35*t))*f.knob["shear"]
    # One incision per attack, with independent release on the last two.
    if h.note or (h.on and v["cut"]>.24 and abs(h.pitch-v["pitch"])>.16) or f.pad["slice"].pressed or s.drop:
        v.update(count=v["count"]+1, cut=0., pitch=h.pitch)
        direct = (v["count"]+answer)%3
        v["lines"] = v["lines"][-2:]+[[direct, (h.pitch-.5)*1.54, 0.]]
    i,x,y = v["i"],v["x"],v["y"]
    # A tilted saw crosses the front; successive planes show behind it.
    period = (t%16)/16
    tilt = y+.31*x*(-1 if flip else 1)
    edge = tilt-1.45+2.9*min(1.,period*2.6)
    if answer:
        edge = -tilt-1.45+2.9*min(1.,period*2.6)
    saw = np.abs(edge)<.095
    reveal = np.where(edge>0,1.,.23+.42*go)
    add(rgb,i,c["nickel"],saw*(.8-.64*storm))
    # Running fractures. One plate slips on kicks, the second on bass,
    # the third shatters into pairs at the snare. In the second chorus
    # the two halves of the sample slide inwards in contrary directions.
    polish = 1. if v["index"] else min(1.,.34+t/40)
    shimmer = (.26+.53*go+.18*split)*polish
    scale = f.knob["crystal"]*(1.55+.29*scene)
    shear = shift if v["index"]!=2 else shift*np.sign(x)
    a,bx,cy = v["axes"]
    first = vein(a*scale+shear,.096+.048*low)
    other = vein(bx*scale-.71*shear+.44*low,.082+.045*storm)
    seam = vein(cy*(scale+.19)-.26*e.crack-.17*t,.057+.036*split)
    add(rgb,i,c["iron"],first*shimmer*reveal)
    add(rgb,i,c["ice"],other*shimmer*(.56+.44*reveal))
    add(rgb,i,c["nickel"],seam*(.11+.61*storm)*reveal*(np.abs(y)<.8))
    add(rgb,i,c["gold"],first*other*(.3+.7*go))
    # A slab of ice with an actual black inclusion, cut out after the
    # other bands. The kick opens two cracks outwards from its rim.
    floor, roof = v["base"], v["top"]
    centre = .46*np.sin(t*.23+v["index"])+.15*np.sin(shift)
    span = np.abs(x-centre)
    add(rgb,i,c["ice"],floor*(span<.38+.31*low)*(.39+.24*go))
    ridge = np.abs(span-.21-1.86*k)
    add(rgb,i,c["nickel"],floor*(ridge<.15)*max(0.,1-k)*go)
    # A snare splits the top sample, sending the two shards down opposite edges.
    fracture = np.abs(y-1.04+snap*1.9+.27*x*(1-2*answer))
    add(rgb,i,c["ice"],(fracture<.21)*max(0.,1-snap*.76)*go)
    add(rgb,i,c["nickel"],roof*(np.abs(x)>.27)*e.crack*go*.67)
    # The drop drives the three etchings out of the slice into a
    # lattice of bolts. The first fixes the corners, later hits free them.
    j = v["j"]
    if not v["index"] and t<24:
        rgb[j] = 0.
    bolt = v["cross"] if v["index"]!=2 else ~v["cross"]
    select = v["pair"]==bool((n//2+answer)%2)
    add(rgb,j,c["ice"],bolt*(split+(1-split)*select*go*(polish>.91))*np.where(v["close"],1.,.51))
    add(rgb,j,c["nickel"],(~bolt)*v["close"]*select*(.14+.63*e.crack)*go*polish)
    d = v["depth"]
    travel = v["z"] if v["index"]!=2 else np.abs(v["z"])*2-.75
    tip = travel-.84+min(1.75,age*1.65)
    add(rgb,d,c["gold"],(tip>0)*(tip<.58)*split)
    shard = vein(travel*(1.16+.47*flip)+v["skew"]*shift+.26*t,.065+.057*split)
    add(rgb,d,c["iron"],shard*(.18*go+.50*storm))
    add(rgb,v["rear"],c["ice"],vein(v["height"]*2.4-shift,.076)*storm*.50)
    dim = .15+.85*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*(1-.26*h.shine)
    # Sung crystal lines are hot at the moving edge and cool to gold.
    for line in v["lines"]:
        axis, pitch, life = line
        line[2] += b
        if life>1.75:
            continue
        pos = v["axes"][axis]-pitch+(.24 if flip else -.24)*life
        if v["index"]>=3 and storm>.5:
            pos = np.abs(pos)-.67*life
        gap = np.abs(pos)
        strength = max(0.,1-life/1.72)*s.hero_light*(.46+.54*dim)
        if life<.75:
            rgb[i[gap<.19]] *= .14+.66*life
        add(rgb,i,c["gold"],(gap<.14)*strength*1.15)
        add(rgb,i,c["nickel"],(gap<.029)*strength)
    rim = .12+.08*low
    if split>.15 or (v["index"]>=3 and storm>.5):
        # Each fragment now holds an eye of black iron in a frozen rim.
        span = np.abs(np.abs(x)-.43-.12*np.cos(t*1.6))
        floor = floor | roof
        rim = .105
    rgb[i[floor & (span<rim)]] = 0.
    add(rgb,i,c["nickel"],floor*(np.abs(span-rim-.036)<.036)*s.hero_light)
    rgb *= min(1.,.24+4*f.energy)
