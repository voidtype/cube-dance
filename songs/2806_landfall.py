"""The Arrival. A ship noses in from the left. Jan's voice swings the knot,
casts it and reels it back wet. Under the hull each kick breaks a wave.
At the first drop the knot catches on the far post. A hawser follows it,
draws taut and the cabin lights come on. At the second the stern swings
in too, with a second hawser and a double row of lit portholes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Arrival", "artist": "Metrik feat. Jan Burton", "bpm": 175.0, "seconds": 275}
SWATCHES = {"slate":"#245782", "water":"#008e94", "spray":"#43d8c8",
            "rust":"#df4712", "hemp":"#ff950a", "lamp":"#ffdf80"}
KNOBS = {"rope gauge":Knob(1.,.48,1.7), "swell":Knob(1.,.4,1.6)}
PADS = {"cast":Pad("fire","lamp"), "moor":Pad("hold","hemp")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    ax,az = abs(x),abs(z)
    # Unroll the deck rail, starting on the left side of the ship.
    line = np.where(az>ax,x,np.sign(x)*(2-z))
    deck = np.flatnonzero(cube.rails & (y>0) & (z>-.77))
    keel = np.flatnonzero(cube.rails & (y<0) & (z>-.78))
    legs = np.flatnonzero(cube.posts & ((z>0) | (az>.98) & (ax>.98)))
    # The two lines share the rail but wrap down opposite posts.
    rope = np.flatnonzero((z>.75) & (cube.posts | (cube.rails & (ax<.77) & (y>0))))
    cleat = np.flatnonzero(cube.corners & (y>0) & (z>.95))
    foam = np.flatnonzero(cube.corners & (y<0) & (z>0) & cube.diagonals)
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run]=cube.rng.random()
    return dict(score=Score(), hero=Hero("voice",335,1010), x=x,y=y,z=z,
                deck=deck, keel=keel, legs=legs, u=line, rope=rope, lane=lane,
                path=np.where(cube.posts[rope],np.sign(x[rope])*(2-y[rope]),x[rope]),
                thin=(z[rope]>.94) & (np.maximum(ax[rope],y[rope])>.94),
                cleat=cleat, braces=cube.diagonals[cleat], foam=foam,
                t=0., swing=0., cast=12., kick=9., snap=9., tug=9., roll=0.,
                start=0, berth=0, bow=-1.75, tension=0., weight=.5, wet=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",335,1010),cast=12.,kick=9.,snap=9.,tug=9.,bow=-1.75,
                 start=0,berth=0,tension=0.,wet=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    if s.drop:
        v.update(start=e.beats,berth=s.drops,cast=12.,bow=1.15,tension=1.)
        if f.track and f.track.phrase:
            v["berth"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2)
    n=e.beats-v["start"]
    second=v["berth"]>=2
    landing=max(0.,min(1.,(12-s.since)/3))
    tied=max(landing,float(f.pad["moor"].held),s.storm if s.drops and s.calm<4 else 0.)
    v["tension"]+=(tied-v["tension"])*(1-np.exp(-b/(.2 if tied>.6 else 2.)))
    taut=v["tension"]
    go=max(s.drive,landing)
    act=(s.scene+int(second))%4
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["tug"]=0. if h.note else v["tug"]+b
    v["cast"]+=b
    v["swing"]+=b*(1.2+1.6*h.level)+(.48 if h.note else 0.)
    if (h.note and v["cast"]>6 and taut<.38) or f.pad["cast"].pressed:
        v.update(cast=0.,weight=.47+.44*h.pitch)
    v["roll"]+=b*(.65+go*.8)
    v["wet"]+=(e.rumble-v["wet"])*(1-np.exp(-b/.19))
    sea=v["wet"]
    if taut<.45:
        v["bow"]+=b*.015
        if v["bow"]>1.25:
            v["bow"]=-1.75
    else:
        v["bow"]=1.15
    k,r,t=v["kick"],v["snap"],v["t"]
    x,y,z,u=v["x"],v["y"],v["z"],v["u"]
    pull=max(h.level*.68,np.exp(-v["tug"]/.5))
    dim=.17+.83*min(1.,s.togo/8)

    # Wet hull, a rust seam, and windows behind shutters. The windows
    # come on in sequence and stand still when the rope takes the strain.
    for i in (v["deck"],v["keel"]):
        upper=i is v["deck"]
        p=u[i]
        seam=v["bow"]-p
        cabin=seam+.12*np.sin(.29*t)*(1-taut)
        port=abs(cabin*2.88-np.rint(cabin*2.88))
        open_window=(port<.14+.07*pull) & (seam>0)
        reach=taut*(1. if upper or second else .24)
        wet=(seam>0) & (seam<2.8) & (v["lane"][i]<.65)
        hull=wet[:,None]*c["slate"]*(.45+.28*go)
        hull+=(abs(seam)<.067)[:,None]*c["rust"]*.92
        if upper:
            rgb[i]=hull
        glow=open_window*reach*(.65+.24*pull)
        if s.since<2:
            glow*=p<-.8+2.5*s.since
        rgb[i]+=glow[:,None]*c["lamp"]

    # Bass rolls the water. A kick peels two deep curls away from
    # the bow. Snare spray breaks off them and runs up the pilings.
    i=v["keel"]
    p=u[i]
    w=v["roll"]
    chop=np.sin(4.8*p-w+.6*np.sin(w*.6+p*3))
    water=(chop>.49-.46*sea)*(.42+.51*sea)
    if second and taut>.4:
        water*=.32  # reflection gives way to the stern lights
    centre=.38*np.sin(w*.45) if n//8%2 else 0.
    curl=abs(abs(p-centre)-2.65*k)
    breaker=np.clip((.42-curl)*9,0,1)*max(0.,1-k)*go
    rgb[i]+=water[:,None]*c["water"]+breaker[:,None]*c["spray"]
    i=v["legs"]
    side=np.sign(x[i])
    front=np.where(z[i]>0,1.,.41)
    tide=.15*np.sin(1.3*w+side*1.8)+.08*np.cos(2.7*w+z[i])
    depth=(.18+.55*sea+.35*e.thump)*f.knob["swell"]+tide-(y[i]+1.)
    curl=np.clip((.095-abs(depth))*19,0,1)
    wash=(depth>0)*(.5+.37*go)
    # Distinct jets on the four uprights. The far pair falls first.
    q=np.minimum(1.,r*(.88+.34*(z[i]<0)))
    height=4*q*(1-q)*(.94+.64*v["lane"][i])
    jet=(abs(y[i]+.76-height)<.17)*max(0.,.84-.62*r)*go
    rgb[i]=(wash*front)[:,None]*c["water"]+((curl*.56+jet)*front)[:,None]*c["spray"]
    i=v["foam"]
    rgb[i]=c["spray"]*((.19+.55*e.crack)*go*(v["lane"][i]<.62))[:,None]
    # Beads shaken off the end fall under gravity, one after another.
    if 1.6<v["cast"]<5.8 and taut<.35:
        i=v["legs"]
        j=i[(x[i]<0) & (z[i]>0)]
        for delay in (1.65,2.28,2.82):
            age=v["cast"]-delay
            if 0<age<2.5:
                rgb[j]+=c["spray"]*(abs(y[j]-.76+.31*age**2)<.072)[:,None]*.72
    rgb*=s.light*dim

    # Swing, throw, fall short and haul back. The first landing runs
    # left to right. On the second both lines pull in from the ends.
    i=v["rope"]
    a=v["path"]
    hand=-1.22+.46*np.sin(v["swing"])
    age=v["cast"]
    if age<4.5:
        out=min(1.,age/1.65)
        back=max(0.,(age-1.65)/2.85)
        hand=-1.2+2.34*v["weight"]*(1-(1-out)**2)*(1-back**1.45)
    if taut>.36 and age>4.5:
        hand=1.48+.15*np.sin(t*2.)-.42*pull
    lag=hand-a
    thin=v["thin"] & (lag>0) & (a>-1.82)
    knot=abs(lag)<.115+.09*pull
    rope=thin*(.51+.36*pull)
    if taut>.04:
        tight=max(.0,1.-s.since/1.6)
        end=1.72-2.32*tight+.42*sea-.28*e.crack
        d=abs(a) if second else a
        braid=np.cos(19*a+v["lane"][i]*5-3*pull+(.8 if n//16%2 else -.8)*w)
        if second:
            # The second rope descends both uprights in matching bights.
            end=1.45+.91*(1-tight)+.19*sea
        thick=(d<end) & ((a>-1.93-.31*e.thump) | second)
        # The taut bar separates into strands. A sung syllable travels
        # along it as a moving splice, with a reflected answer every other phrase.
        gap=abs((a if act!=2 else -a)+1.68-3.25*v["tug"])
        strand=(braid>.36-.27*f.knob["rope gauge"]) | v["thin"] | (s.since<1.7)
        rope=np.maximum(rope,taut*thick*strand*(.72+.26*braid))
        knot=knot | ((gap<.21) & thick)
        if second:
            knot |= abs(abs(a)-end)<.12
            rope*=((abs(a)<1.17) | (np.cos(a*16-3*pull)>.05) | v["thin"])
    rgb[i]+=(rope[:,None]*c["hemp"]+knot[:,None]*c["lamp"]*(.76+.32*pull))*s.hero_light
    i=v["cleat"]
    active=(x[i]<0) | (taut>.38)
    impact=np.clip(1.-abs(np.sign(x[i])-hand)*2.45,0,1)
    wrap=np.where(v["braces"],.12+.68*taut,.56+.34*pull)+impact*.62
    rgb[i]+=c["hemp"]*(active*wrap*(.28+.72*dim)*s.hero_light)[:,None]
    rgb*=min(1.,.12+3.7*f.energy)
