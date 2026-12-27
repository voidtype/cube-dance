"""Four steel pistons fire one, three, four, two. A four-window distributor on
the lintel points out even the two rear strokes. Each stab strikes a window.
Down to three in the break, then all four caps blow off within a beat.
The next bank fires upside down and later the two banks oppose one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"1_2_3_4", "artist":"Rockwell", "bpm":174.0, "seconds":283}
SWATCHES = {"oil":"#34516e", "plug":"#a5c5cf", "spark":"#ff884a",
            "heat":"#ff5125", "arc":"#93edff"}
KNOBS = {"stroke":Knob(1.,.48,1.15), "bore":Knob(1.,.55,1.5)}
PADS = {"misfire":Pad("hold","heat"), "ignite":Pad("fire","arc")}
ORDER = (0,2,3,1)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Cylinder labels as read from the front. Cross the block at every other stroke.
    no = np.where(x<0,np.where(z>0,0,1),np.where(z>0,3,2))
    p = np.flatnonzero(cube.posts)
    caps = np.flatnonzero(cube.corners)
    axle = np.flatnonzero(cube.rails & (np.abs(x)<np.abs(z)))
    port = np.flatnonzero(cube.rails & (np.abs(x)>=np.abs(z)))
    u = x[axle]/1.62+.5
    return dict(score=Score(), lead=Hero("stab",364,1080),
                posts=(p,y[p],no[p],(abs(x[p])+abs(z[p])>1.94)),
                caps=(caps,np.sign(y[caps]),no[caps],cube.diagonals[caps]),
                axle=(axle,np.clip((u*4).astype(int),0,3),abs((u*4)%1-.5),
                      y[axle],z[axle],x[axle]),
                ports=(port,(.83-abs(z[port]))/.83,no[port],np.sign(y[port])),
                order=np.array([0,3,1,2]), heat=np.full(4,12.), calls=np.full(4,12.),
                clock=0., k=9., slap=9., start=0, lap=0, count=-1, fired=-1, blast=99.,
                bass=0., hit=9., gear=0., pitch=0.)


def put(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        at = i[j]
        w = a[j].astype(np.float32)
        for k in range(3):
            rgb[at,k] += w*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(k=9.,slap=9.,start=0,lap=0,count=-1,fired=-1,blast=99.,hit=9.,
                 gear=0.,lead=Hero("stab",364,1080))
        v["heat"].fill(12.)
        v["calls"].fill(12.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["blast"] += b
    v["heat"] += b
    v["calls"] += b
    v["hit"] += b
    if s.drop or f.pad["ignite"].pressed:
        v.update(blast=0.,lap=v["lap"]+1,start=e.beats,count=-1,fired=-1,gear=0.)
        if s.drop and f.track and f.track.phrase:
            v["lap"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
        v["heat"].fill(12.)
    age = v["blast"]
    n = e.beats-v["start"]
    surge = min(1.,max(0.,(10-age)/2))
    weight = max(s.drive,surge)
    on = .24+.76*weight
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low = v["bass"]
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    kick = np.exp(-v["k"]/.45)
    snap = np.exp(-v["slap"]/.47)
    # Continue the flywheel between beats. With no beat grid the kick still drives it.
    v["gear"] += b
    if e.beat:
        v["gear"] = float(n)
    cycle = v["gear"]
    limp = (s.calm>4 and not surge) or f.pad["misfire"].held
    failed = 2 if limp else -1
    if age<1.:
        # One ignition on each sixteenth, with an overlapping exhaust stroke.
        step = min(3,int(age*4))
        while v["fired"]<step:
            v["fired"] += 1
            v["heat"][ORDER[v["fired"]]] = 0.
    elif e.beat or e.kick and not getattr(f.audio,"beat_confidence",0.)>.4:
        number = ORDER[(n-int(v["lap"]>0))%4]
        if number!=failed:
            v["heat"][number] = 0.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.2 and v["hit"]>.32):
        v["count"] += 1
        v["calls"][ORDER[v["count"]%4]] = 0.
        v.update(hit=0.,pitch=h.pitch)
    # A crank and short connecting rods, rather than a constant speed bounce.
    phase = np.pi*(cycle-int(v["lap"]>0)-v["order"])
    if age<1.:
        phase = np.pi*(age*4-v["order"])
    crank = np.cos(phase)
    centre = .64*crank+.14*(crank*crank-.5)
    centre = centre*f.knob["stroke"]-.13*kick
    if failed>=0:
        centre[failed] = -.54+.04*snap
    flip = np.ones(4)
    if v["lap"] and v["lap"]%3==2:
        flip *= -1.
    elif v["lap"] and v["lap"]%3==0:
        flip[[1,3]] = -1.
    if n//16%2 and weight>.5:
        flip[[1,2]] *= -1.
    boil = np.exp(-v["heat"]/.5)
    note = np.exp(-v["calls"]/.59)
    ignition = c["arc"] if surge>.15 else c["spark"]
    # Each piston is a thick steel crown, a black gasket and a narrow rod.
    i,y,num,rod = v["posts"]
    yy = y*flip[num]
    diff = yy-centre[num]
    front = (num==0)|(num==3)
    gain = np.where(front,1.,.57)
    width = (.145+.065*low+.045*surge)*f.knob["bore"]
    crown = abs(diff)<width
    put(rgb,i,c["plug"],crown*gain*(.48+.21*weight+.25*kick))
    put(rgb,i,c["oil"],(diff<-width-.08)*rod*front*gain*(.64+.36*low))
    put(rgb,i,c["heat"],(abs(diff+width+.115)<.04)*front*gain*(.49+.46*low))
    # Hot gas fills the space above a firing piston and cools on the way down.
    gas = (diff>width+.08)*(yy>.65-1.55*boil[num])
    put(rgb,i,ignition,gas*boil[num]*gain*(.81+.17*surge))
    put(rgb,i,c["spark"],(abs(yy+.73-.68*kick)<.091)*front*gain*on)
    i,y,num,lace = v["caps"]
    head = (y==flip[num])
    flare = boil[num]
    put(rgb,i,ignition,head*flare*(.91+.25*surge))
    put(rgb,i,c["heat"],(~head)*lace*(.78*kick+.17*surge)*on)
    if surge:
        put(rgb,i,c["arc"],head*lace*surge*.77)
    # A snare vents the exhaust back along both sides. At ignition all four
    # covers leave the head and fall back with a separate bounce.
    i,d,num,y = v["ports"]
    travel = 1.-abs(1.-min(2.,v["slap"]*1.8))
    vent = (abs(d-travel)<.24)*(y==flip[num])
    put(rgb,i,c["spark"],vent*(num!=2)*on*min(1.,max(0.,1.24-v["slap"])))
    put(rgb,i,c["oil"],(d<.09+.21*low)*(num%3==0)*(y!=flip[num])*on*.89)
    if surge:
        distance = np.maximum(0.,age-.25*v["order"][num])
        cap = np.abs(d-np.abs(np.sin(1.7*distance))*np.exp(-.16*distance))
        put(rgb,i,c["arc"],(cap<.18)*(y==flip[num])*surge*(distance>0))
    # The crank throws sit under four separate windows. Every eight beats
    # the lower dials trade places with the upper distributor.
    i,num,r,y,z,x = v["axle"]
    upper = (y>0) if n//8%2==0 else (y<0)
    bank = np.where(z>0,1.,.10)
    key = (r<.31)&upper
    throw = abs(x-.45*np.sin(np.pi*cycle))
    put(rgb,i,c["oil"],key*bank*(.53+.21*weight))
    put(rgb,i,c["spark"],(r<.17)*(~upper)*bank*(.16+.39*low+.23*kick))
    put(rgb,i,c["heat"],(throw<.13+.11*kick)*(~upper)*bank*on)
    put(rgb,i,ignition,key*bank*boil[num]*.83)
    # The call cuts through the clatter, left to right in firing order.
    put(rgb,i,c["arc"] if surge else c["plug"],key*note[num]*bank*(.83+.31*h.level))
    if surge:
        put(rgb,i,c["arc"],(r<.27)*(~upper)*bank*surge*.68)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*min(1.,.2+3*f.energy)
