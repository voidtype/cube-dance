"""Closer. Watching a storm come in by counting between the flash and the thunder.
Mauve light in the clouds moves one rail nearer each time. Two stepped leaders on
the front posts reach for each other on the syllables. At zero the air breaks down,
a white fork strikes and the thunder rolls away from its foot. On the long chorus
the arc jumps from house to house. The second storm connects both posts at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Closer", "artist": "Ne-Yo", "bpm": 126.0, "seconds": 234}
SWATCHES = {"cloud": "#8533e8", "arc": "#ffdfff", "rain": "#4031a4",
            "leader": "#e085ff", "return": "#829cff"}
KNOBS = {"reach": Knob(1., .55, 1.5), "thunder": Knob(1., .4, 1.6)}
PADS = {"strike": Pad("fire","arc"), "twin forks": Pad("hold","leader")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    uprights = np.flatnonzero(cube.posts | cube.corners)
    front = z[uprights]>0
    height = np.clip(.5-.54*y[uprights],0,1)
    # Three discontinuous paths between rods of each post. The crossed
    # corner strips join the stepped segment to a branch along the roof.
    lane = np.where(abs(z[uprights])>.97, 0, 1) + 2*(abs(x[uprights])>.97)
    jag = np.floor(11*height+.17*np.sin(41*height)).astype(int)
    rods = np.array([0,1,3,2,3,1,0,2,0,1,3,2])
    rails = []
    for sign in (1,-1):
        i = np.flatnonzero(cube.rails & (sign*y>0))
        d = np.where(abs(z[i])>abs(x[i]),x[i],z[i])
        rails.append((i,x[i],z[i],d))
    groups = [r[0] for r in rails]+[uprights]
    order = np.concatenate(groups)
    return dict(order=order, buffers=[np.zeros((3,len(g)),np.float32) for g in groups],
                storm=0,hero=Hero("voice",330,1020), score=Score(), posts=uprights, front=front,
                side=x[uprights]>0, y=height, lane=lane, jag=jag, rods=rods,
                rails=rails, lace=cube.diagonals[uprights], clock=0., k=9., clap=9.,
                bolt=99., mouth=9., counter=0, side_hit=True, point=.5, first=0,
                cloud=99., delay=5., roll=99., gap=.72, charge=0., low=0.)


def put(buf,tone,a):
    for j in range(3):
        buf[j] += tone[j]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1020),clock=0.,k=9.,clap=9.,bolt=99.,
                 mouth=9.,counter=0,side_hit=True,point=.5,first=0,storm=0,cloud=99.,
                 delay=5.,roll=99.,gap=.72,charge=0.,low=0.)
    roof,floor,posts = v["buffers"]
    for buf in v["buffers"]:
        buf.fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    for name in ("mouth","bolt","cloud","roll"):
        v[name] += b
    if s.drop:
        v.update(first=e.beats, counter=0, storm=s.drops)
        if f.track and f.track.phrases:
            phrases = f.track.phrases
            v["storm"] = max(s.drops,sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                                       for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span))
    n = e.beats-v["first"]
    act = (s.scene+2*(v["storm"]>1))%4
    if h.note:
        v.update(mouth=0.,point=.28+.44*h.pitch,counter=v["counter"]+1)
    singing = max(h.level,np.exp(-v["mouth"]/.42))
    # Count the distance in beats. When there is no phrase clock, let the
    # eight-beat exchanges between the voice and the thunder count it down.
    if e.beat and (n%8==0 or v["cloud"]>10):
        lag = max(1,5-(n//8)%5) if s.togo>40 else max(1,int(s.togo//8))
        v.update(cloud=0.,delay=lag if s.storm<.6 else (n//8)%3)
    if v["cloud"]>=v["delay"] and v["roll"]>v["cloud"]:
        v["roll"] = 0.
    # One continuous bolt with a travelling return stroke. Never retrigger
    # it on the individual high-frequency peaks within a clap.
    if s.drop or (v["bolt"]>1.75 and (f.pad["strike"].pressed or
            (e.snap and s.storm>.62 and n%(4 if act in (0,3) else 2)==1))):
        v.update(bolt=0.,roll=0.,cloud=0.,delay=0.,side_hit=not v["side_hit"])
    burst = float(np.clip((11-s.since)/3,0,1))
    drive = max(s.drive,burst)
    k,clap,strike = v["k"],v["clap"],v["bolt"]
    close = max(s.storm,e.lift)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    low = v["low"]
    v["gap"] += (max(.055,.68-.28*close-.29*singing*f.knob["reach"])-v["gap"])*(1-np.exp(-b/.12))
    v["charge"] += (v["point"]-v["charge"])*(1-np.exp(-b/.20))
    # Roof. A lavender bank crawls across the rods. Claps cleave a bright
    # fault down it, always visible across the front lintel.
    i,x,z,u = v["rails"][0]
    t = v["clock"]
    bank = np.sin(4.6*x+1.7*z-.66*t)+.55*np.sin(7*z+1.3*t+2*x)
    front = z>.8
    cover = np.clip((bank-.66+.24*low)*3,0,1)*(.24+.34*drive+.18*burst)
    put(roof,c["cloud"],cover*(.42+.58*front))
    fault = abs(u-(1 if n//8%2 else -1)*(1-3.6*clap))
    put(roof,c["leader"],(fault<.21)*max(0.,1-clap)*(.22+.52*drive))
    distant = abs(z-(1-.42*v["delay"]))<.28
    put(roof,c["arc"],distant*np.exp(-v["cloud"]/.42)*(.22+.3*drive))
    # Floor. A pair of pressure waves follows the flash. Each kick punches a
    # shorter wave out of the front edge, with a dark trough between crests.
    i,x,z,u = v["rails"][1]
    dist = np.hypot(x-(1 if v["side_hit"] else -1),z-1)
    if act==2:
        dist = np.hypot(1-abs(x),z-1)
    rumbling = abs(dist-1.36*v["roll"])
    weight = (.075+.18*low)*f.knob["thunder"]
    put(floor,c["return"],(rumbling<weight)*max(0.,1-v["roll"]/2.6)*(.5+.28*burst))
    d = abs(u) if act%2==0 else 1-abs(u)
    wake = k*1.85-d
    crest = np.clip(1-wake/.40,0,1)*(wake>-.09)*max(0.,1-k)
    put(floor,c["cloud"],crest*drive)
    put(floor,c["rain"],(abs(d-.25-.34*low)<weight*.68)*(.48+.52*low)*drive)
    # Two leaders. They reach from above and below, the gap between them
    # moving with the singer. Each syllable changes the route through the rods.
    i,y = v["posts"],v["y"]
    near = v["front"]
    chosen = v["side"]==bool(v["counter"]%2)
    center = np.where(chosen,v["charge"],1-v["charge"])
    if act==3:
        center = .5+.19*np.sin(t*.96+v["side"]*np.pi)
    gap = abs(y-center)-.5*v["gap"]
    bolt = v["rods"][(v["jag"]+v["counter"])%12]==v["lane"]
    forks = bolt | (v["lace"] & (strike<.85))
    ink = (gap>0)*(forks | (gap<.049+.031*drive))
    put(posts,c["cloud"],ink*near*(.4+.48*drive))
    put(posts,c["rain"],(y<.08+.42*low)*bolt*(~near)*drive)
    # Upward streamer from the ground on kicks. The front tips stay pale.
    streamer = (abs(y-1+1.48*k)<.098)*max(0.,1-k)*drive
    put(posts,c["return"],streamer*near)
    twin = v["storm"]>=2 and s.since<10 or f.pad["twin forks"].held
    hit = near & ((v["side"]==v["side_hit"]) | twin)
    if strike<1.9:
        fork = hit & (y<.26+5.5*strike)
        stroke = np.clip(1-abs(1-y-2.5*(strike-.13))/.39,0,1)
        put(posts,c["arc"],fork*(.26+.74*forks)*np.exp(-strike/.64))
        put(posts,c["arc"],stroke*hit)
    if burst:
        put(posts,c["leader"],near*forks*burst*(.32+.26*e.thump))
    dim = s.light*(.20+.80*np.clip(s.togo/9,0,1))
    for buf in v["buffers"]:
        buf *= dim
    tips = (abs(gap)<.037+.029*singing)*near
    put(posts,c["arc"],tips*(.28+.72*chosen)*(.42+.51*singing)*s.hero_light)
    rgb[v["order"]] = np.concatenate(v["buffers"],axis=1).T
    rgb *= min(1.,.18+3*f.energy)
