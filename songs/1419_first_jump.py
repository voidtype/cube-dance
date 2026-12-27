"""Faith. A guillemot chick edges towards the end of the ledge. Each call
from the water brings it a step closer. It looks down, pulls back, tries
again. At the drop the cliff flies up past the chick and it hits the water,
bounces, then swims in its father's wake. At the second drop it jumps from
the opposite ledge and dives through its own reflection into a golden sea.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "02 - Camo & Krooked - Faith (Blooom remix)", "artist": "", "bpm": 174.99, "seconds": 162}
SWATCHES = {"deep": "#133fbf", "sea": "#008ca5", "foam": "#8de6e8",
            "down": "#f1f4ff", "honey": "#ffab24", "rock": "#4d5284"}
KNOBS = {"surf": Knob(1.,.45,1.45), "wings": Knob(1.,.45,1.9)}
PADS = {"leap": Pad("fire","down"), "call": Pad("fire","honey")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    axis = np.abs(cube.xyz).argmin(1)
    # Clockwise round the front from top left. Project each corner on
    # the mitre, keeping the flight continuous through both right angles.
    a,b = x/np.maximum(abs(x),abs(y)), y/np.maximum(abs(x),abs(y))
    u = np.where(abs(x)>abs(y),np.where(x>0,1.5-.5*b,3.5+.5*b),
                 np.where(y>0,.5+.5*a,2.5-.5*a))
    page = np.flatnonzero((z>.64)&((axis!=2)|cube.corners))
    sea = np.flatnonzero((y<-.68)&((axis!=1)|cube.corners))
    cliff = np.flatnonzero(cube.posts)
    sky = np.flatnonzero((y>.68)&((axis!=1)|cube.corners))
    lane = np.zeros(cube.n,np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    return dict(score=Score(), call=Hero("voice",315,940), page=page, u=u[page],
                sea=sea, sky=sky, cliff=cliff, x=x, y=y, z=z, lane=lane,
                grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0., jump=99., age=9., boom=9., spray=9., steps=0,
                start=0, second=False, over=False, foot=.47, tide=0., flap=0.)


def bird(rgb,c,v,u,centre,width,flap,wing,child):
    # White cheek, dark back, honey bill. Two short separated feathers
    # stretch out on the upstroke. Clear the cliff behind the silhouette.
    gap = u-centre
    m = np.abs(gap)
    mask = m<width*(1.34+wing*.94)
    d = gap[mask]/width
    i = v["page"][mask]
    r = np.abs(d)
    rgb[i] *= .055
    fluff = (.43+.39*v["grain"][i]) if child else .76
    rgb[i] += c["down"]*((r<.91)*fluff)[:,None]
    rgb[i[(d>.65)&(d<1.12)]] = c["honey"]
    if not child:
        rgb[i[(d<.06)&(d>-.85)]] = c["rock"]*.62
    feather = (r>1.28)&(r<1.28+wing*(.31+.55*flap))
    rgb[i[feather]] = c["down"]*(.23+.34*flap)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(call=Hero("voice",315,940),clock=0.,jump=99.,age=9.,boom=9.,spray=9.,
                 steps=0,start=0,second=False,over=False,foot=.47,tide=0.,flap=0.)
    h = v["call"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["leap"].pressed:
        v.update(jump=0.,start=e.beats,over=True,second=s.drops>=2)
        if f.track and f.track.phrase:
            v["second"] |= sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                               for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)>1
    v["jump"] += b
    v["clock"] += b
    v["age"] += b
    if h.note or f.pad["call"].pressed:
        v["age"] = 0.
        v["steps"] += 1
    if v["jump"]>12 and (s.togo<24 or s.calm>9):
        v["over"] = False
    v["boom"] = 0. if e.kick or s.drop else v["boom"]+b
    v["spray"] = 0. if e.snap else v["spray"]+b
    t,n = v["jump"],e.beats-v["start"]
    first = min(1., max(0.,(11-t)/3))
    go = max(s.drive,first)
    act = (s.scene+int(v["second"]))%3
    left = v["second"] if v["over"] else s.drops%2==1
    u = (1-v["u"])%4 if left else v["u"]
    clock = v["clock"]
    voice = max(np.exp(-v["age"]/.49),h.level*.65)
    v["flap"] += b*(.31+.48*go+.33*h.level)
    flap = .5+.5*np.sin(6.283*v["flap"])
    v["tide"] += b*(.18+.39*e.rumble)*(-1 if n//16%2 else 1)
    # High ledge. Three shuffles forward, a pause and two back.
    step = (.48,.58,.69,.79,.86,.79,.65,.58)[v["steps"]%8]
    goal = step+(.96-step)*e.lift**2
    v["foot"] += (goal-v["foot"])*(1-np.exp(-b/.23))
    landing = 3.55 if v["second"] else 4.25
    splash = t-landing
    if not v["over"]:
        chick = v["foot"]
        dad = 2.37+.18*np.sin(clock*.44)
    elif splash<0:
        p = t/landing
        chick = .94+1.10*p**1.79
        dad = 2.42+.06*np.cos(3.14*p)
    else:
        # Bounce once, join the adult and follow it out on a long swell.
        swim = 1-np.exp(-max(0.,splash-1)/2.4)
        rock = np.sin(.43*splash+.22*np.sin(1.5*splash))
        chick = 2.04-.19*max(0.,1-((splash-.57)/.57)**2)+(.31+.26*rock)*swim
        dad = 2.36+(.31+.22*np.sin(.43*splash+.22*np.sin(1.5*splash)))*swim
    x,y,z = v["x"],v["y"],v["z"]
    # Bass heaves the sea. The kick sends a breaking crest out from
    # beneath the caller along the front and round both side rails.
    j = v["sea"]
    water = x[j]*(-1 if left else 1)
    offshore = 1-z[j]
    wave = water*(2.9 if act==1 else 2.1)+offshore*2.45+v["tide"]
    strength = f.knob["surf"]
    swells = np.cos(3.14*wave) > .75-.33*e.rumble*strength
    rgb[j[swells]] += c["sea"]*(.34+.23*go)
    depth = np.abs(water-(5-2*dad))*.5+offshore*.5
    wake = np.abs(depth-1.3*v["boom"])
    rgb[j[wake<.135*strength]] += c["deep"]*(.44+.53*go)
    rgb[j[wake<.038*strength]] += c["foam"]*(.19+.2*go)
    # Gold glints gather into a horizon after the jump.
    path = (water>.12) if n//8%2 else (water<-.12)
    gold = path & (np.sin(6.28*wave)>.76) & (y[j]<-.93)
    rgb[j[gold]] += c["honey"]*(.28+.24*go)
    # Cliff markings move up fast in free fall. Bass deepens the clefts,
    # snare shears off a slice of white chalk.
    j = v["cliff"]
    height = .5+.5*y[j]
    speed = min(t,landing)
    shift = speed**2*.14 if v["over"] else 0.
    strata = (height*(3.2 if act!=2 else 4.8)+.31*v["lane"][j]-.22*v["tide"]-shift)%1
    lit = np.where(z[j]>0,1.,.55)
    band = (strata<.094+.13*go+.081*first)
    rgb[j[band]] += c["rock"]*(lit[band]*(.67+.25*go))[:,None]
    chalk = (strata<.064)&(v["grain"][j]>.23)
    rgb[j[chalk]] += c["foam"]*(lit[chalk]*(.22+.31*first))[:,None]
    edge = np.abs(height-1.25*v["spray"])
    if n//8%2:
        edge = np.abs(1-height-1.25*v["spray"])
    rgb[j[edge<.102]] += c["sea"]*(.29+.35*go)
    rgb[j[edge<.029]] += c["foam"]*(.16+.15*go)
    if 0<=splash<4:
        # Droplets leave the water in a fan and land in order of height.
        arc = splash*(1.15+v["lane"][j]*.48)-.87*splash**2
        drops = (abs(height-arc)<.13)&(v["grain"][j]>.26)
        rgb[j[drops]] += c["foam"]*.49
    j = v["sky"]
    sun = x[j]*(-1 if left else 1)+.37*z[j]
    if v["over"]:
        ridge = np.abs(sun-.88*np.cos(.28*t))
        rgb[j[ridge<.38]] += c["honey"]*(.37+.31*go)
        rgb[j[(ridge<.69)&(y[j]>.94)]] += c["honey"]*.23
    else:
        ledge = (z[j]>.67)&(sun<1.22)&(sun>-.37)
        rgb[j[ledge]] += c["rock"]*.43
    # The father's call crosses the water and climbs the rock to the chick.
    j = v["page"]
    radius = np.abs(u-dad)
    echo = np.abs(radius-1.59*v["age"])
    rgb[j[echo<.089]] += c["honey"]*(.35+.24*voice)
    rgb[j[(echo<.026)&(v["age"]<1.3)]] += c["foam"]*.29
    if first:
        curtain = np.abs(u-chick)
        rgb[j[(curtain<.49)&(curtain>.18)]] += c["deep"]*first
        if v["second"]:
            rgb[j[np.abs(u-(4-chick))<.16]] += c["honey"]*first*.52
    rgb *= s.light*min(1.,.21+.1*s.togo)
    # The pair stay distinct even at the waterline.
    bird(rgb,c,v,u,dad,.103+.046*voice,voice,.44,False)
    bird(rgb,c,v,u,chick,.086+.025*voice+.026*first,flap,
         f.knob["wings"]*(.44+.65*first+.19*voice),True)
    rgb *= s.hero_light*min(1.,.18+3*f.energy)
