"""A thief hangs from the lintel by two blue threads. On the glassy high
notes a bead runs down a thread and catches in a black glove. At the drop
it slips through, strikes the coral tripwire and throws both hands into
the air. Each return changes the trick, from a flat float to a cartwheel
to two reflections passing right through one another.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Levitate (Original Mix)", "artist": "Maduk", "bpm": 173.0, "seconds": 340}
SWATCHES = {"pool": "#ff2940", "crest": "#ff9066", "rope": "#066dfc",
            "silk": "#18dcff", "dew": "#cdfaff"}
KNOBS = {"buoyancy": Knob(1.,.42,1.35), "tilt": Knob(1.,0.,1.7)}
PADS = {"release": Pad("fire","crest"), "twin": Pad("hold","silk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance along the waterline from the front centre. Separate the
    # tiny diagonal braces from the straight rails in each corner.
    m = np.maximum(abs(x),abs(z))
    shore = np.where(abs(x)>abs(z), 2-z/m, np.where(z>0,abs(x)/m,4-abs(x)/m))
    roof = np.flatnonzero(~cube.posts & (y>0))
    pool = np.flatnonzero(~cube.posts & (y<0))
    i = np.flatnonzero(cube.posts)
    strand = (abs(x[i])>.94) & (abs(z[i])>.94)
    return dict(hero=Hero("lead",410,1290), score=Score(), pool=pool, roof=roof, posts=i,
                shore=shore, strand=strand, brace=cube.diagonals, side=np.sign(x), y=y[i],
                near=z[i]>0, away=(z<0), beat=0., swing=0., pitch=.5, wait=9.,
                hand=1, drip=np.full(2,9.), kick=9., snap=9., hit=99., trick=0,
                height=.58, roll=0., bass=0., count=0)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.006)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",410,1290),hit=99.,wait=9.,kick=9.,snap=9.,trick=0,
                 height=.58,roll=0.,count=0,bass=0.)
        v["drip"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["beat"] += b
    v["wait"] += b
    v["drip"] += b
    if h.note or (h.on and v["wait"]>.34 and abs(h.pitch-v["pitch"])>.155):
        v.update(wait=0.,pitch=h.pitch,hand=-v["hand"])
        v["drip"][int(v["hand"]>0)] = 0.
    if s.drop or f.pad["release"].pressed:
        v.update(hit=0.,trick=v["trick"]+1,count=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["trick"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
    else:
        v["hit"] += b
    t,age = v["beat"],v["hit"]
    trick = (v["trick"]-1)%3
    rise = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,rise)
    flying = age<10 or (s.storm>.56 and s.calm<4 and v["trick"]>0)
    n = e.beats-v["count"]
    reverse = -1 if n//8%2 else 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,a = v["kick"],v["snap"]
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.23))
    low = v["bass"]
    tension = min(1.,max(0.,1-s.togo/32))
    dim = min(1.,max(.14,s.togo/9))
    note = max(np.exp(-v["wait"]/.61),h.level)
    # The winch pays out slowly. A held note arrests the descent. In the
    # last eight bars the hands have to stay level just above the water.
    v["swing"] += b*(.16+.11*go+.22*low)
    if not flying:
        drop = min(1.,t/44)
        level = .57-.76*drop+.19*np.sin(v["swing"])+.17*h.shine
        level += (-.49-level)*tension
        tilt = .055*np.cos(t*.4)*(1-tension)
    elif age<4:
        # Start at the tripwire, decelerate as the thief reaches the roof.
        p = min(1.,age/(2.9 if trick==0 else 1.9))
        level = -.49+1.04*(2*p-p*p)*f.knob["buoyancy"]
        tilt = (.17 if trick==0 else .44)*np.sin(2*np.pi*p)
    else:
        cycle = (age-4)*np.pi/(8 if (trick+s.scene)%2==0 else 4)
        level = (.38*np.cos(cycle)+.14*(low-.5))*f.knob["buoyancy"]
        tilt = (.18+.2*(trick==1)+.11*(n//16%2))*np.sin(cycle)*reverse
    v["height"] += (level-v["height"])*(1-np.exp(-b/(.17 if flying else 1.6)))
    v["roll"] += (tilt*f.knob["tilt"]-v["roll"])*(1-np.exp(-b/.23))

    # The coral alarm. A pair of kick ripples races outwards from the
    # front, while bass pushes the water up the foot of each post.
    i = v["pool"]
    d = v["shore"][i]
    edge = np.where(v["away"][i],.34*go,1.)
    depth = .36+.23*np.sin(1.9*d-v["swing"])+.46*low
    pool = np.clip((depth-d)*14,0,1)*(.46+.30*low)
    pool *= 1-.93*(abs(d-.39-.23*np.sin(v["swing"]))<.102)
    wake = np.abs(d-.16-2.28*k)
    paint(rgb,i,c["pool"],(pool+(wake<.42)*go*.76)*edge)
    paint(rgb,i,c["crest"],(wake<.125)*max(0.,1-k*.58)*go)
    if rise:
        wave = (d-2.1*age)%2
        paint(rgb,i,c["crest"],(wave<.64)*rise)
        paint(rgb,i,c["pool"],(wave>=.64)*(wave<1.28)*rise)
    # A snap yanks the two carabiners apart. Their catch on the roof
    # throws a thin line down to each glove.
    i = v["roof"]
    d = v["shore"][i]
    wire = abs(d-1)
    tip = abs(d-.12-min(2.1,2.35*a))
    front = np.where(v["away"][i],.23*go,1.)
    paint(rgb,i,c["rope"],(wire<.14+.2*low)*front*(.52+.3*go)*(~v["brace"][i])*(v["side"][i]*reverse>0 if not flying else 1.))
    paint(rgb,i,c["silk"],(tip<.34)*max(0.,1-a*.91)*(.3+.7*go))
    paint(rgb,i,c["dew"],v["brace"][i]*(wire<.31)*front*(.07+.68*note))
    if flying:
        span = abs(d-1.76+.83*np.cos(v["swing"]))
        paint(rgb,i,c["silk"],(span<.27+.24*rise)*front*(.56+.31*rise))
    i,y,near = v["posts"],v["y"],v["near"]
    side = v["side"][i]
    height = np.clip(v["height"]+side*v["roll"],-.54,.56)
    off = y-height
    feet = np.clip((-.74+.48*low-y)*12,0,1)
    paint(rgb,i,c["pool"],feet*(near+.07*go)*(go*.74+.16))
    paint(rgb,i,c["rope"],v["strand"]*(off>.16)*(near+.07*go)*(.64+.28*e.crack))
    if flying:
        # Horizontal wave as the drop hits, then smaller ripples that
        # run through the reflection on alternate beats.
        crest = abs(y+.77-1.63*(age%2))
        paint(rgb,i,c["crest"],(crest<.31)*(near+.36)*rise*.69)
        echo = abs(y+.73-1.12*k)
        paint(rgb,i,c["pool"],(echo<.18)*go*(.47+.24*near))
    rgb *= s.light*dim

    # Hands have a broad satin cuff separated from the bright fingertip
    # by a slit of black. The other end of the wire is visible in reflection.
    twin = f.pad["twin"].held or (flying and (trick==2 or s.scene%3==2))
    vis = s.hero_light*(.58+.42*dim)
    mirror = abs(y+height)
    paint(rgb,i,c["rope"],(mirror<.19)*~near*go*.39*vis*flying)
    if twin:
        twin_y = -.52*np.sin(1.42*age+side*.63)
        paint(rgb,i,c["silk"],(abs(y-twin_y)<.148)*near*.87*vis)
        paint(rgb,i,c["dew"],(abs(y-twin_y-.09)<.045)*near*vis)
    rgb[i[near & (abs(off)<.255)]] = 0.
    paint(rgb,i,c["silk"],(abs(off-.081)<.112)*near*vis*(.81+.36*note))
    paint(rgb,i,c["dew"],(abs(off+.146)<.043)*near*vis*(.63+.37*note))
    elapsed = np.where(side>0,v["drip"][1],v["drip"][0])
    slip = np.minimum(1.,elapsed/(.65+.44*v["pitch"]))**2
    bead = .8+slip*(height-.146-.8)
    if s.togo<3:
        bead = height-.146-.21*max(0.,1-s.togo)**2
    delta = y-bead
    power = (side==v["hand"])*.75+.25
    paint(rgb,i,c["silk"],near*(delta>.05)*(delta<.31)*power*np.exp(-elapsed/.85)*vis)
    paint(rgb,i,c["dew"],near*(abs(delta)<.079)*power*vis)
    rgb *= min(1.,.2+3.6*f.energy)
