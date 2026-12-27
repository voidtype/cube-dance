"""Disconnected. The copper contact wire and a row of lit windows move at
different speeds. Each chip note springs the shoe to a new point on the wire.
Ice makes it skip and the carriage coasts between contacts. At the drop the arm
comes off, lashing the posts with pool-blue arcs that light the windows from
outside. On the return two loose ends strike in contrary motion."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Disconnected", "artist": "Pegboard Nerds", "bpm": 128.0, "seconds": 241}
SWATCHES = {"copper": "#ff490a", "lamp": "#ffad42", "pool": "#00ffd8",
            "arc": "#bcffff", "glass": "#0076fe"}
KNOBS = {"train": Knob(1.,.25,2.), "voltage": Knob(1.,.4,1.65)}
PADS = {"break": Pad("fire","pool"), "connect": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = abs(x)>abs(z)
    along = np.where(side,np.where(x>0,3-z,7+z),np.where(z>0,1+x,5-x))
    lane = np.empty(cube.n,np.float32)
    for section in cube.runs:
        lane[section] = cube.rng.random()
    roof = np.flatnonzero(cube.rails & (y>0))
    floor = np.flatnonzero(cube.rails & (y<0))
    post = np.flatnonzero(cube.posts)
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(),hero=Hero("lead",360,1130),x=x,y=y,z=z,u=along,lane=lane,
                wire=(y[roof]>.90), near=np.where(z>.77,1.,.055).astype(np.float32),
                roof=roof,floor=floor,post=post,corners=corners,diag=cube.diagonals,
                time=0.,train=0.,pitch=.48,count=0,shoe=0.,target=0.,snap=9.,kick=9.,
                sparks=[],note=9.,gap=0.,fault=99.,bass=0.,start=0,second=False)


def add(rgb,i,paint,q):
    j = np.flatnonzero(q>.009)
    if len(j):
        v,w = q[j].astype(np.float32),i[j]
        for k in range(3):
            rgb[w,k] += paint[k]*v


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",360,1130),time=0.,train=0.,pitch=.48,count=0,
                 shoe=0.,target=0.,snap=9.,kick=9.,sparks=[],note=9.,gap=0.,
                 fault=99.,bass=0.,start=0,second=False)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,count=0,second=s.drops%2==0)
        if f.track and f.track.phrase:
            p = f.track.phrases
            a["second"] = sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                               for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.15*s.span)>1
    torn = s.drop or f.pad["break"].pressed
    a["fault"] = 0. if torn else a["fault"]+db
    n = e.beats-a["start"]
    swap, twin = n//8%2, a["second"]
    act = (s.scene+2*twin)%4
    loose = max(0.,min(1.,(11-a["fault"])*.5))
    broken = (loose>0 or (s.drops and s.storm>.63 and s.calm<4)) and not f.pad["connect"].held
    go = max(s.drive,loose)
    a["time"] += db
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-db/.13))
    low = a["bass"]
    a["train"] += (0 if f.freeze else -1 if f.reverse else 1)*db*f.knob["train"]*(.14+.21*go+.32*low)
    a["kick"] = 0. if e.kick or torn else a["kick"]+db
    a["snap"] = 0. if e.snap else a["snap"]+db
    k,snap,t = a["kick"],a["snap"],a["time"]
    a["note"] += db
    a["gap"] = max(0.,a["gap"]-db)
    # An attack even at the same pitch moves the carbon shoe. Detect
    # legato jumps too. The black notch briefly outruns the sprung shoe.
    hit = h.note or (h.on and abs(h.pitch-a["pitch"])>.135 and a["note"]>.21)
    if hit or torn:
        a["count"] += 1
        key = (round(7*h.pitch)-3.5)*.187
        if swap:
            key = -key
        if abs(a["target"]-key)<.14:
            key += -.25 if key>0 else .25
        a.update(note=0.,pitch=h.pitch,target=key)
        if not broken and (a["count"]%3==0 or e.lift>.34):
            a["gap"] = .2+.56*e.lift+.17*(s.opened>32)
    a["shoe"] += (a["target"]-a["shoe"])*(1-np.exp(-db/.075))
    spark = max(np.exp(-a["note"]/.33),.64*h.level)
    contact = not broken and (a["gap"]==0 or f.pad["connect"].held)
    hot = f.knob["voltage"]
    cold = min(1.,.22+.74*e.lift)
    if torn or (hit and not contact) or (broken and (e.snap or e.kick)):
        right = a["target"]>0 if hit else (n%2==swap)
        double = torn or (broken and (twin or (n//16%2 and e.snap)))
        a["sparks"] = a["sparks"][-2:]+[[0.,right,double,1. if hit or torn else .55]]
    # The overhead wire is a single narrow conductor with a gap in it.
    i = a["roof"]
    x,z,u = a["x"][i],a["z"][i],a["u"][i]
    front = z>.76
    wire = a["wire"]
    d = abs(x-a["shoe"])
    ice = (np.cos(8*u+2.7*a["train"])>.67)
    notch = front & (d<.17+.2*(not contact))
    if not broken:
        add(rgb,i,c["copper"],wire*(~notch)*np.where(front,.72,.26)*(z>-.56))
        add(rgb,i,c["arc"],wire*ice*(~notch)*cold*(z>0))
    else:
        # Whiplash down each end of the severed line, with a dark gap
        # that shifts at the pitch of the lead.
        wave = (x-a["shoe"])*np.where(x>a["shoe"],1.,-1.)
        strand = abs(wave-(.21+.64*np.sin(2.6*t)**2))<.24+.14*low
        add(rgb,i,c["pool"],strand*front*(.49+.25*spark))
        add(rgb,i,c["glass"],wire*ice*(~front)*(z>-.45)*(.38+.39*low))
    # A clap shears the two insulators away from the wire.
    clip = abs(abs(x)-.74+min(1.,snap*2)*.56)<.17
    add(rgb,i,c["arc"],clip*front*(~wire)*.53*max(0.,1-snap*1.25)*go)
    add(rgb,i,c["arc"],front*(abs(d-.16)<.094)*(.40+.39*spark)*s.hero_light)
    add(rgb,i,c["pool"],front*(d<.12)*.63*spark*(not contact)*hot)
    if twin and broken:
        add(rgb,i,c["pool"],front*(abs(x+a["shoe"])<.14)*spark)
    # The saloon. Black mullions and a pair of doors every six panes.
    # Hind wheels follow the fronts by half a sleeper on every kick.
    i = a["floor"]
    route = a["u"][i]
    q = route*(2.25 if act in (0,2) else 2.75)-a["train"]
    pane = q-np.floor(q)
    glass = (pane>.16)&(pane<.70)&(np.floor(q)%6!=0)
    sill = a["y"][i]<-.91
    depth = a["near"][i]
    outside = max(0.,1-2*a["note"],1-2.5*snap)
    if contact:
        add(rgb,i,c["lamp"],glass*depth*(.42+.29*low))
    else:
        add(rgb,i,c["pool"],glass*depth*(.08+.37*outside+.19*loose))
    wheel = abs(abs(a["x"][i])-.68+.53*min(1.,k*2))
    add(rgb,i,c["glass" if broken else "copper"],sill*depth*(wheel<.17+.27*low)*(.33+.57*go))
    add(rgb,i,c["arc" if broken else "lamp"],(wheel<.12)*max(0.,1-k*1.5)*depth*.65)
    # The windows on the front vestibule go out from the top down.
    i = a["post"]
    y,z,x,r = a["y"][i],a["z"][i],a["x"][i],a["lane"][i]
    ahead = z>0
    top = -.18+.51*low+.065*np.sin(2.1*t+x)
    if contact:
        lit = (y<top)&(y>-.65)&(abs(y+.36)>.055)
        add(rgb,i,c["lamp"],lit*a["near"][i]*(.31+.25*go))
    # The suspension compresses on the kick and rebounds once.
    bounce = -.73+.89*max(0.,1.-k*1.25)*np.sin(min(1.,k*1.25)*np.pi)
    add(rgb,i,c["glass" if broken else "copper"],(abs(y-bounce)<.14+.17*low)*go*a["near"][i])
    # Lightning forks by strip, leaving a thin blue ion trail.
    for bolt in a["sparks"]:
        age,right,both,power = bolt
        bolt[0] += db
        if age>1.14:
            continue
        pick = ((x>0)==right)|both
        if act==3 and not both:
            pick ^= ~ahead
        dist = 1-y if not twin else 1+y*np.sign(x)
        gap = age*(3.45+1.55*r)+.18-dist
        stripe = np.clip(1.-abs(gap-.17)/(.36+.19*loose),0,1)
        boltlight = pick*power*np.where(ahead,.76,.085)*hot
        add(rgb,i,c["pool"],stripe*boltlight)
        add(rgb,i,c["arc"],(abs(gap)<.095)*boltlight*.65)
        trail = (gap>.34)&(gap<1.67)&(r<.64)
        add(rgb,i,c["glass"],trail*boltlight*np.clip((1.67-gap)*.6,0,1))
    a["sparks"] = [w for w in a["sparks"] if w[0]<1.14]
    # Hats strike the upper insulators. Low end pulls the blue return
    # current back up the far uprights after the conductor tears.
    if broken:
        return_ = abs(y-.61*np.sin(t*1.57+2*x))<.11+.33*low
        add(rgb,i,c["glass"],return_*(~ahead)*(r<.61)*(.32+.28*loose))
    i = a["corners"]
    cap = a["y"][i]>0
    side = (a["x"][i]>0)==(a["target"]>0)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1.
    hat = max(0.,1-abs(phase-.5)*5.4)*min(1.,e.air*3.)
    add(rgb,i,c["arc"],a["diag"][i]*cap*hat*a["near"][i])
    add(rgb,i,c["pool" if broken else "copper"],cap*side*(.29+.33*spark)*a["near"][i])
    add(rgb,i,c["glass" if broken else "lamp"],(~cap)*(~a["diag"][i])*
        (.10+.38*e.thump+.25*low)*a["near"][i])
    if broken:
        add(rgb,i,c["pool"],(~side|(~cap))*a["diag"][i]*(loose*.52+.23*outside)*(a["z"][i]>0))
    rgb *= (.18+.82*min(1.,f.energy*3.6))*s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
