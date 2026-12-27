"""Water divining. Two hazel switches balance on the upper rail. Their
white tips cross, shiver and dip to the voice above a fractured clay bed.
On the drop they point straight down and strike water. A spout hits the
roof, breaks into falling beads, and leaves a shifting spring in the clay.
On the return the two wells erupt together, flooding the roof from its ends."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "What You Need", "artist": "Flume", "bpm": 150., "seconds": 250}
SWATCHES = {"clay":"#c04a0a", "hazel":"#ffa63b", "tip":"#ffecbc",
            "deep":"#0045ed", "water":"#009fff", "spray":"#adf4ff"}
KNOBS = {"Thirst":Knob(1,.4,1.5), "Pressure":Knob(1,.65,1.45)}
PADS = {"Dip":Pad("fire","tip"), "Spring":Pad("fire","water")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    # Resolve the two sticks onto different rods of the front truss.
    front = (z>.76)&(cube.posts | cube.corners | (abs(x)<abs(z)))
    upper = np.flatnonzero(front & (cube.posts | (y>0)))
    path = np.where(abs(x)>abs(y), np.sign(x)*(2-y),x)[upper]
    layer = ((z[upper]>.91) ^ cube.diagonals[upper])
    floor = np.flatnonzero(~cube.posts & (y<0) & (z>-.54))
    roof = np.flatnonzero(~cube.posts & (y>0) & (z>-.7))
    posts = np.flatnonzero(cube.posts)
    along = np.where(abs(x)<abs(z), x, np.sign(x)*(2-z))
    # Irregular earth plates, with a raised edge on the outside of each crack.
    edges = np.array([-2.7,-2.08,-1.74,-1.21,-.91,-.61,-.17,.13,.55,.81,1.23,1.9,2.37,2.8])
    coord = along[floor]+.32*(abs(y[floor])-.87)
    cell = np.clip(np.searchsorted(edges,coord)-1,0,len(edges)-2)
    crack = np.minimum(coord-edges[cell],edges[cell+1]-coord).astype(np.float32)
    return dict(score=Score(),voice=Hero("voice",380,1070),x=x,y=y,z=z,
                upper=upper,path=path,layer=layer,along=along,floor=floor,roof=roof,posts=posts,
                crack=crack,cell=cell,grain=cube.rng.random(cube.n).astype(np.float32),
                t=0.,drift=0.,seek=0.,dip=0.,pitch=.5,call=9.,kick=9.,snap=9.,spring=99.,
                hand=1,well=1,low=0.,start=0,order=0,rain=[],phase=0.)


def add(rgb,i,tone,light):
    j = np.flatnonzero(light>.008)
    if j.size:
        rgb[i[j]] += tone*light[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",380,1070),t=0.,drift=0.,seek=0.,dip=0.,call=9.,kick=9.,
                 snap=9.,spring=99.,low=0.,start=0,order=0,rain=[],phase=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,order=s.drops)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["order"] = max(1,sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                                   for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["start"]
    swap = n//8%2
    double = n//16%2
    scene = (s.scene+max(0,v["order"]-1))%4
    v["spring"] = 0. if s.drop or f.pad["Spring"].pressed else v["spring"]+b
    age = v["spring"]
    flood = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,flood)
    wet = max(flood,s.storm if s.drops and s.calm<4 else 0.)
    v["t"] += b
    t = v["t"]
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["call"]>.38) or f.pad["Dip"].pressed:
        v.update(hand=-v["hand"],call=0.,pitch=h.pitch)
        v["seek"] = v["hand"]*(.34+.58*h.pitch)
    if e.kick or s.drop:
        v["well"] = -v["well"] if not swap else v["hand"]
        v["kick"] = 0.
    else:
        v["kick"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,clap = v["kick"],v["snap"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    v["drift"] += (v["seek"]-v["drift"])*(1-np.exp(-b/.69))
    strike = np.exp(-v["call"]/.54)
    v["dip"] += (max(strike,h.level*.82)-v["dip"])*(1-np.exp(-b/.19))
    v["phase"] += b*(.31+.35*go+.34*low)
    surge = np.exp(-k/.63)
    pressure = f.knob["Pressure"]
    # The fault opens at the low note, then the kick lifts the two banks.
    i = v["floor"]
    u,d,cell = v["along"][i],v["crack"],v["cell"]
    fault = .038+.051*low+.025*surge
    front = v["z"][i]>.7
    depth = np.where(front,1.,.12+.36*go)
    plate = .53+.23*np.sin(2.8*cell+.45*t)
    impact = abs(abs(u-.32*v["drift"])-k*1.83)
    land = (d>fault)*depth*(front | ((cell+swap)%2==0))
    add(rgb,i,c["clay"],land*plate*(.67+.42*low)*(1-.68*wet))
    add(rgb,i,c["hazel"],land*((impact<.39)*(.42+.42*go)+.21*(d<fault+.047)))
    pool = abs(u-.69*np.sin(.55*t))<.42+.49*low
    add(rgb,i,c["deep"],land*pool*wet*.85)
    add(rgb,i,c["water"],(d<fault*.51)*depth*wet*(.58+.23*low))

    # Find a spring under the chosen post. Its crown slows as it rises.
    # During a chorus one column becomes a siphon or a pair of fountains.
    i = v["posts"]
    y,side,front = v["y"][i],np.sign(v["x"][i]),v["z"][i]>0
    up = .5+.5*y
    depth = np.where(front,1.,.48*flood*(side==v["well"]))
    chosen = side==v["well"]
    both = (v["order"]>1 and flood>.1) or scene==2
    active = chosen | both
    level = .17+.34*low+.36*surge
    if scene==1:
        level += .23*side*np.sin(t*1.16)
    if scene==3:
        level += .23*np.cos(t*1.3+side)
    head = np.minimum(1.1,level*pressure)
    if flood:
        shoot = 1.03*(1-max(0.,1-age/1.38)**2)
        head = head*(1-flood)+flood*(shoot+.09*np.sin(3*t+side))
    column = np.where(active,head,.16+.24*low)
    jet = (up<column)*depth*wet
    thread = np.sin(17*up-6*v["phase"]+side*2)>.24
    add(rgb,i,c["deep"],jet*(.22+.65*wet+.18*go))
    add(rgb,i,c["water"],jet*thread*(.18+.43*wet+.15*go))
    add(rgb,i,c["spray"],(abs(up-column)<.054)*depth*wet*.73)
    # Dry strata split around the hidden water table. Leave a black
    # course between the two fault lines until the spring breaks through.
    strata = (abs(up-column)<.063) | ((abs(up-column+.21)<.05)&(up<.46))
    add(rgb,i,c["clay"],strata*depth*(1-wet)*(.58+.34*go))
    add(rgb,i,c["hazel"],(abs(up-column)<.033)*depth*(1-wet)*(.38+.42*surge))
    # A clap breaks the water into droplets. Gravity takes each back to the well.
    if e.snap or s.drop:
        v["rain"] = v["rain"][-2:]+[[0.,v["well"]]]
    for drop in v["rain"]:
        drop[0] += b
        q = drop[0]
        gap = up-(1-.32*q*q)
        spray = (abs(gap)<.046+.036*q)&((side!=drop[1]) | (flood>.05))
        add(rgb,i,c["spray"] if wet>.3 else c["tip"],spray*depth*(.37+.31*wet))
    v["rain"] = [r for r in v["rain"] if r[0]<2.]
    # Water strikes the roof, fans out, then runs down the depth rails.
    i = v["roof"]
    u = v["along"][i]
    distance = abs((abs(u) if both else u*v["well"])-1)
    wall = abs(distance-1.45*clap)
    fan = abs(distance-1.17*max(0.,age-1.05))
    add(rgb,i,c["water"] if wet>.3 else c["clay"],(wall<.28)*(.29+.51*go))
    add(rgb,i,c["deep"],(fan<.78)*flood)
    hat = min(1.,2.7*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    add(rgb,i,c["spray"] if wet>.3 else c["tip"],(v["grain"][i]>.61)*(wall<.65)*(.25*go+.6*hat))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))

    # The two ends cross on a syllable and kick out over the side. In the
    # last bar they point to the ground. The falling tips trace the bore.
    i,u,layer = v["upper"],v["path"],v["layer"]
    slam = max(0.,min(1.,(2.4-age)/.89))
    ready = min(1.,max(0.,(8-s.togo)/8))
    centre = v["drift"]+.16*np.sin(.47*t)
    for hand in (-1,1):
        tremor = .085*np.sin(7.2*t+hand)*(.35+v["dip"])
        reach = (v["dip"]*1.07+.17*strike)*f.knob["Thirst"]
        end = -.34+reach+.38*ready+tremor+centre*hand
        end = end*(1-slam)+2.81*slam
        along = u*hand
        base = .91*(1-slam)+1.04*slam
        wood = (along>=min(base,end)) & (along<=max(base,end)) & (layer==(hand>0))
        tip = abs(along-end)<.122+.063*strike
        rgb[i[tip]] *= .18
        add(rgb,i,c["hazel"],wood*(.49+.29*h.level+.17*slam)*s.hero_light)
        add(rgb,i,c["tip"],tip*(.56+.31*strike+.15*(v["hand"]==hand))*s.hero_light)
    rgb *= min(1.,.18+3.4*f.energy)
