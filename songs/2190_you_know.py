"""A private code transmitted under tension. A slate string crosses the back
and comes forward to two hands. Each short utterance plucks one hand, the
other answers it twice. The bass makes standing waves between them.
At the first drop both posts bend inwards on every kick. At the second they
trade opposite halves of the rhythm. At the last, the code passes through
itself in both directions, leaving bright knots at the crossings."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "You Know", "artist": "Adam Beyer, Ida Engberg", "bpm": 124.0, "seconds": 472}
SWATCHES = {"slate": "#204f88", "steel": "#3e82df", "cold": "#bde2ff"}
KNOBS = {"tension": Knob(1,.3,1.45), "reply": Knob(1,.5,1.8)}
PADS = {"pluck": Pad("fire","cold"), "duet": Pad("toggle","steel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    hands = np.flatnonzero(cube.posts & (z>0))
    ends = np.flatnonzero(cube.corners & (z>0))
    rails = cube.rails & (np.abs(x)<np.abs(z))
    lines = np.flatnonzero(rails & (z>0))
    side = np.flatnonzero(cube.rails & ~rails)
    rear = np.flatnonzero(rails & (z<0) & (y>.91) & (z<-.91))
    return dict(score=Score(), voice=Hero("voice",298,796), hands=hands, y=y[hands],
                side=np.sign(x[hands]), inner=np.abs(x[hands])<.89, face=z[hands]>.89,
                ends=ends, high=y[ends]>0, right=x[ends]>0, lace=cube.diagonals[ends],
                lines=lines, x=x[lines], upper=y[lines]>0, rod=np.abs(y[lines])>.89,
                return_line=side, d=(1-z[side])*.5, sign=np.sign(x[side]), roof=y[side]>0,
                rear=rear, time=0., kick=9., clap=9., last=0., bass=0., motion=0.,
                notes=[], who=1, beats=0, drop=0, count=0, slot=-1, tension=.0)


def put(rgb,i,c,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",298,796), time=0., kick=9., clap=9., last=0.,
                 bass=0., motion=0., notes=[], who=1, beats=0, drop=0, count=0, slot=-1, tension=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(beats=e.beats,drop=s.drops,notes=[],count=0,who=1,motion=0.,last=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                            for m,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16*s.span)
    n = e.beats-v["beats"]
    block = n//8%2
    reverse = n//16%2
    act = (s.scene+v["drop"])%4
    v["time"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    k,j = v["kick"],v["clap"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,e.air*2.3)*max(0.,1-abs(phase-.55)*5)
    slam = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,slam)
    go = drive*(.63+.37*min(1.,s.opened/30)) if not s.drops else drive
    duet = f.pad["duet"].active or (v["drop"]>=3 and go>.5 and (not block or slam))
    # Actual bass steps displace the nodes by a quarter wavelength.
    slot = int(4*phase)
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and e.rumble>.23:
            v["last"] += (.23+.94*e.rumble)*(-1 if reverse else 1)
    v["motion"] += (v["last"]-v["motion"])*(1-np.exp(-dt/.13))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.155))
    low = min(1.,v["bass"])
    # A displacement of one truss width is real movement. Transfer the
    # centre of each post from its outside rod to the inside and back.
    hit = min(1.,max(0.,(1.03-k)/.78))
    target = min(1.,(.03+hit*.81+.22*low)*f.knob["tension"])
    v["tension"] += (target-v["tension"])*(1-np.exp(-dt/.105))
    y,side,inner = v["y"],v["side"],v["inner"]
    hand = v["hands"]
    bow = v["tension"]*(1-2.35*y*y)
    if v["drop"]==2 or act==3:
        bow += .26*side*(1 if block else -1)
    bend = (bow>.33)==inner
    span = .16+.21*low+.42*hit+.23*slam
    centre = .19*np.sin(.77*v["time"])*side*(1-slam)
    if act==2 and not slam:
        centre = .26*(1-2*block)*side
    drawn = (np.abs(y-centre)<span) & bend
    strength = (.18+.65*go+.17*slam)*(.57+.43*hit)
    put(rgb,hand,c["steel"],drawn*strength)
    put(rgb,hand,c["cold"],drawn*v["face"]*hit*(.14+.65*slam+.42*s.storm))
    # The clap opens the two upper crosses, then the shock runs down the
    # outside of the posts. The hat releases the opposite pair of catches.
    ends,top,lace = v["ends"],v["high"],v["lace"]
    cross = (v["right"]==bool(block)) ^ top
    put(rgb,ends,c["slate"],(~lace)*(cross | (slam>.1))*(.18+.66*go)*(.51+.48*low))
    put(rgb,ends,c["cold"],lace*(top if not reverse else ~top)*e.crack*go)
    put(rgb,ends,c["steel"],lace*(~top if not reverse else top)*hat*go)
    if j<1.22:
        release = np.abs(y*(1-2*reverse)-.84+1.53*j)
        put(rgb,hand,c["steel"],(release<.181)*(~bend)*go*min(1.,1.4-j))
    # A quiet, unbroken thread across the back. From the audience, its
    # harmonics appear as opposing sets of bright nodes above and below.
    rgb[v["rear"]] += c["slate"]*(.47+.33*low)
    x,upper,rod = v["x"],v["upper"],v["rod"]
    freq = (1.5,2.,2.5,1.)[act]+.5*block
    phase_shift = np.where(upper,1.,-1.).astype(np.float32)*v["motion"]
    peaks = np.cos(np.pi*freq*x+phase_shift+.67*rod)
    active = upper if not reverse else ~upper
    strings = (peaks>.84-.33*low) & (active | ((go>.53) & ~rod))
    put(rgb,v["lines"],c["steel"],strings*(.33+.6*go)*(.37+.62*low))
    put(rgb,v["lines"],c["slate"],active*rod*(.37+.41*go))
    d = v["d"]
    echo = np.abs(d-.18-.63*low)<.092
    put(rgb,v["return_line"],c["slate"],echo*(.16+.68*go))
    put(rgb,v["return_line"],c["steel"],(np.abs(d-.52)<.19)*v["roof"]*hat*go)
    if slam:
        # A single pluck splits into two reflections on the last return.
        if v["drop"]>=3:
            knot = abs(1-(s.since*1.45)%2)
            strike = np.abs(np.abs(x)-np.where(upper,knot,1-knot))<.205
            put(rgb,v["lines"],c["cold"],strike*slam*.8)
        else:
            put(rgb,v["lines"],c["cold"],(~active)*(peaks<-.23)*slam*.71)
        put(rgb,v["return_line"],c["steel"],(d<.42)*(~v["roof"])*slam*.71)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))*(1-.26*h.shine)

    # Keep the exact intervals between calls. Two delayed answers travel
    # on the other wire and land on the far hand. A high syllable pulls up.
    if h.note or f.pad["pluck"].pressed:
        if v["count"]%4==0:
            v["who"] *= -1
        v["count"] += 1
        v["notes"] = v["notes"][-6:]+[[0.,v["who"],1.16*(h.pitch-.5),bool(block)]]
    voices = np.zeros_like(y)
    light = np.zeros_like(x)
    delay = f.knob["reply"]
    for note in v["notes"]:
        age,who,where,wire = note
        note[0] += dt
        for lag,sign,amp in ((0.,who,1.),(delay,-who,.75),(1.5*delay,-who,.54)):
            life = age-lag
            if not 0<=life<.47:
                continue
            gap = np.abs(y-where*sign-.13*np.sin(7*life))
            grip = (gap<.238)*(1-life/.47)*amp
            np.maximum(voices,grip if duet else grip*(side==sign),out=voices)
        if age<delay:
            travel = who*(1-2*age/delay)
            gap = np.abs(np.abs(x)-abs(travel)) if duet else np.abs(x-travel)
            mark = (upper==wire)*np.clip((.214-gap)*13,0,1)
            np.maximum(light,mark,out=light)
    v["notes"] = [p for p in v["notes"] if p[0]<1.5*delay+.68]
    # Keep the dark cut between the knot and the strand. During a bow
    # the grip moves to the selected rod so its silhouette stays visible.
    voices *= np.where(bend | (slam<.2),1.,0.)
    put(rgb,hand,c["cold"],voices*s.hero_light)
    put(rgb,v["lines"],c["cold"],light*.97*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
