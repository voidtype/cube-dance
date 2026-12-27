"""A perforated cherry paper cap roll clicks over the proscenium. Each
syllable picks the cap under the hammer. The snare snaps it and blue
smoke curls down the sides. At the drop a brick falls on the pavement
and the caps go off in a line, then together. Later two fuses race in
from opposite ends and the last one burns back up the standing roll."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dynamite - Radio Edit", "artist": "Taio Cruz", "bpm": 120.0, "seconds": 203}
SWATCHES = {"paper": "#ff0622", "powder": "#a00212", "spark": "#fff0d9", "smoke": "#2480ff"}
KNOBS = {"holes": Knob(1.,.48,1.46), "curl": Knob(1.,.4,2.)}
PADS = {"brick": Pad("fire","spark"), "rewind": Pad("toggle","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Strip from foot to foot with square folds at each of the top corners.
    front = np.flatnonzero((z>.70)&(cube.posts | (y>.70)))
    u = np.where(cube.posts[front],np.where(x[front]<0,.5+y[front]*.56,2.5-y[front]*.56),
                 1.5+.56*x[front])
    floor = np.flatnonzero((y<-.70)&~cube.posts&(z>-.45))
    r = np.where(abs(x[floor])<abs(z[floor]),x[floor]*.56,
                 np.sign(x[floor])*(1.-z[floor]*.56))
    smoke = np.flatnonzero((abs(x)>.7)&((z<.7)&(y>.72) | cube.posts | cube.corners))
    lane = np.zeros(cube.n,np.float32)
    for j,part in enumerate(cube.runs):
        lane[part] = cube.rng.uniform(-1,1)
    return dict(score=Score(),hero=Hero("voice",305,1040),front=front,u=u,
                fold=cube.diagonals[front],floor=floor,r=r,weight=np.where(z[floor]>.64,1.,.59),
                smoke=smoke,lane=lane[smoke],side=np.sign(x[smoke]),
                distance=np.where(cube.posts[smoke] & (z[smoke]>0),.89-y[smoke],
                                  1.78-z[smoke]-y[smoke]),
                feed=0.,target=0.,start=0,age=99.,k=8.,a=8.,hit=9.,strike=1.5,
                last=0,pitch=.5,wind=1,low=0.,time=0.,count=0)


def add(rgb,i,tone,w):
    j = np.flatnonzero(w>.009)
    led = i[j]
    value = w[j].astype(np.float32,copy=False)
    for k in range(3):
        rgb[led,k] += tone[k]*value


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,1040),feed=0.,target=0.,start=0,age=99.,k=8.,
                 a=8.,hit=9.,last=0,low=0.,time=0.,count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v["start"] = e.beats
    if s.drop or f.pad["brick"].pressed:
        v["age"],v["count"] = 0.,v["count"]+1
    else:
        v["age"] += b
    age = v["age"]
    fan = min(1.,max(0.,9.-age))
    go = max(s.drive,fan)
    n = e.beats-v["start"]
    mirror = (n//8%2) ^ f.pad["rewind"].active
    act = (s.scene+v["count"])%3
    reverse = -1 if mirror else 1
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["a"] = 0. if e.snap else v["a"]+b
    if e.snap:
        v["wind"] *= -1
    if e.beat:
        v["target"] += reverse
    v["feed"] += (v["target"]-v["feed"])*(1-np.exp(-b/.12))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.09))
    low,k,a = v["low"],v["k"],v["a"]
    v["hit"] += b
    if h.note or (h.on and v["hit"]>.32 and abs(h.pitch-v["pitch"])>.2):
        v["last"] += 1
        bank = (v["last"]+(n//16))%3
        v.update(pitch=h.pitch,hit=0.,strike=bank+(.125+.25*round(3*h.pitch)))
    # The bass swells the powder around the black primer. The strip
    # judders a whole hole on the kick and stays put between beats.
    i,u = v["front"],v["u"]
    travel = 3-u if mirror else u
    if act==2 and n//16%2:
        travel = 1.5-abs(u-1.5)
    cells = 4*travel-v["feed"]*reverse
    dot = abs(cells-np.rint(cells))
    hole = (.235+.06*(1-low))*f.knob["holes"]
    band = np.clip((dot-hole)*19,0,1)
    # Torn paper in the quiet bars, two loose ends in the breeze.
    extent = min(3.,.72+v["time"]*.23)
    if s.calm>5:
        extent = 1.27+.52*np.sin(.35*v["time"])
    visible = (travel<extent) | ((travel>2.5) & (s.calm>5))
    tension = np.clip((s.togo-1)/7,0,1)
    paper = band*visible*(~v["fold"])*(.5+.27*go+.21*low)*(.5+.5*tension)
    if fan:
        # Rolls unwind from top centre down to the feet.
        empty = np.clip((min(age,1.5)-abs(u-1.5))*7,0,1)
        paper *= 1-.84*empty*min(1.,max(0.,4.-age))
    add(rgb,i,c["paper"],paper)
    # A torn length is pulled free every other eight. Keep the
    # unburnt tape on the opposite side of the live cap.
    if n//8%2 and not fan:
        torn = (abs(travel-(.6+1.8*(n//16%2)))<.52)
        rgb[i[torn]] = 0
    # A broad heel comes down and splits the low end in two.
    j,r,w = v["floor"],v["r"],v["weight"]
    split = abs(r-.26*v["wind"]*(act==1))
    heel = np.clip((.23+.12*low-abs(split-1.75*k))*15,0,1)*max(0.,1-k)
    add(rgb,j,c["paper"],heel*w*(.34+.75*go))
    width = .15+.58*low
    jaw = (abs(r)<width)*(abs(r)>.12)*(.35+.56*low)*go
    add(rgb,j,c["powder"],jaw*w)
    # Smoke traces individual truss rods as the snare opens the hammer.
    m,d,side,lane = v["smoke"],v["distance"],v["side"],v["lane"]
    delay = (side!=v["wind"])*(.27 if act!=2 else 0.)
    curl = .12*lane*np.sin(d*6.-a*5)*f.knob["curl"]
    puff = np.clip((.29+.115*a-abs(d+curl-(a-delay)*2.62))*7,0,1)
    add(rgb,m,c["smoke"],puff*max(0.,1-a*.56)*(.37+.62*go))
    add(rgb,i,c["spark"],v["fold"]*(abs(u-1.5-v["wind"]*.5)<.18)*max(0.,1-a*2.9))
    if fan:
        # Twelve charges laid out below. The initial fuse runs through
        # them once, then the scorched holes relight under the bass.
        route = (r+1.5)/3 if v["count"]%2 else 1-abs(r)/1.5
        if v["count"]%3==0:
            route = 1-route
        lag = age-1.56*route
        row = abs(r*4-np.rint(r*4))
        wire = (row>.214)*w*fan
        add(rgb,j,c["paper"],wire*(.56+.27*low))
        fire = np.clip(1-abs(lag)*3,0,1)
        clap = max(0.,1-abs(age-1.86)*3.8)
        add(rgb,j,c["spark"],wire*np.maximum(fire,clap))
        ember = (row<.047)*fan*(.6+.35*e.air)
        add(rgb,j,c["smoke"],ember*w)
        backfire = abs(abs(u-1.5)-1.48+((age*1.32)%2))
        add(rgb,i,c["smoke"],np.clip((.34-backfire)*12,0,1)*fan)
        add(rgb,i,c["paper"],v["fold"]*fan*.84)
    rgb *= s.light*(.35+.65*tension)
    # The singer picks a primer. Punch a hole in the tape, then catch
    # the edge of that hole in white with a thin blue afterimage.
    strike = v["strike"] if not mirror else 3-v["strike"]
    dist = abs(u-strike)
    hot = max(h.level,np.exp(-v["hit"]/.42))
    stencil = np.clip((.22-dist)*26,0,1)
    mask = np.flatnonzero(stencil>.001)
    rgb[i[mask]] *= 1-(stencil[mask]*hot)[:,None]
    add(rgb,i,c["spark"],(dist<.105)*hot*1.24*s.hero_light)
    add(rgb,i,c["smoke"],(abs(dist-.157)<.021)*hot*s.hero_light)
    rgb *= min(1.,.21+3.6*f.energy)
