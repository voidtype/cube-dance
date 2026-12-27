"""Two spotted masks play a pair of impossibly crowded guitar necks.
Each pluck aims one red nose at a new fret. The necks run from the front
posts to the centre of the top beam, growing extra frets between the dots.
On the drop they pass through each other. Two tunings crawl against each
other, leaving a fat pink inlay wherever the frets agree."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Fabienk (deadmau5 Remake)", "artist": "Angine De Poitrine", "bpm": 128.0, "seconds": 330}
SWATCHES = {"chalk": "#fff6ef", "ruby": "#ff0716", "gum": "#ff3779", "wine": "#ac0018"}
KNOBS = {"tuning": Knob(1.,.84,1.18), "bend": Knob(1.,0.,2.2)}
PADS = {"cross": Pad("hold","gum"), "pluck": Pad("fire","ruby")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero((z>.75)&(cube.posts | (cube.rails & (y>0))))
    # Distance from the nut at each upper corner, negative down the post.
    neck = np.where(cube.posts[i],y[i]-.84,.84-abs(x[i]))
    axes = np.where(x[i]>0,1,0)
    return dict(score=Score(),hero=Hero("lead",405,1250),x=x,y=y,z=z,
                i=i,axis=axes,neck=neck,outer=(z[i]>.94),vert=cube.posts[i],
                pegs=np.flatnonzero(cube.corners & (z>0)),
                bridge=np.flatnonzero(cube.rails & (y<0)),
                string=np.flatnonzero(cube.rails & (y>0) & (z<.75)),
                cross=cube.diagonals,clock=0.,start=0,roll=0.,k=9.,sn=9.,
                hit=np.full(2,9.),target=np.array([-.35,.29]),hand=0,
                pitch=.4,bass=0.,shift=np.zeros(2),goal=np.zeros(2),slant=1)


def slot(t,w):
    return np.clip((w-abs(t-np.rint(t)))*22+.5,0.,1.)


def mark(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",405,1250),k=9.,sn=9.,start=0,bass=0.)
        v["hit"][:] = 9.
        v["shift"][:] = v["goal"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,roll=0.)
        v["goal"][:] = v["shift"][:] = 0.
    v["clock"] += b
    n = e.beats-v["start"]
    change = n//8%2
    invert = n//16%2
    act = s.scene%5
    slam = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,slam)
    clash = s.drops and (s.storm>.62 or slam) or f.pad["cross"].held
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.11))
    low = v["bass"]
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["sn"] = 0. if e.snap or s.drop else v["sn"]+b
    if e.snap:
        v["slant"] *= -1
    k,sn = v["k"],v["sn"]
    v["hit"] += b
    pluck = h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and min(v["hit"])>.23)
    if pluck or f.pad["pluck"].pressed:
        v["hand"] ^= 1
        j = v["hand"]
        v["hit"][j] = 0.
        v["pitch"] = h.pitch
        # The same pitch lands at the same fret, slightly sharp or flat.
        v["target"][j] = -1.46+round(h.pitch*9)*.224+.046*(1-2*j)
        v["goal"][j] += (.39 if j else -.39)*(1-2*change)
    if s.drop:
        v["hit"][:] = 0.
        v["target"][:] = [.38,.38]
    # The left hand plays in groups of three, the right in fives.
    if e.beat:
        v["goal"] += np.array([.50*(n%3!=2),-.50*(n%5 in (0,2,3))])*go
    v["shift"] += (v["goal"]-v["shift"])*(1-np.exp(-b/.105))
    v["roll"] += b*(.08+.31*go+.22*low)*(-1 if invert else 1)
    drift = v["roll"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,2.6*e.air)*max(0.,1-abs(phase-.5)*5)
    # The bridge. A kick tears a pair of picks outwards along the low
    # string. Each bass swell stretches the dark spaces between windings.
    i = v["bridge"]
    x,z = v["x"][i],v["z"][i]
    u = np.where(abs(x)<.765,x,z)
    d = abs(abs(u)-1.32*k)
    pull = slot(u*(1.5+1.8*low)+.22*drift,.13+.09*low)
    mark(rgb,i,c["ruby"],pull*go*(.35+.65*low)*(z>0))
    mark(rgb,i,c["chalk"],(d<.16)*(z>.76)*go*.77)
    # Overtones run away from the headstock. The hats touch only
    # alternating harmonic nodes, leaving the rest of the string dead.
    i = v["string"]
    z,x = v["z"][i],v["x"][i]
    u = np.where(abs(x)<.765,x,z)
    mark(rgb,i,c["gum"],(abs(u-.77+sn*1.94)<.20)*go)
    mark(rgb,i,c["chalk"],slot(3.8*u+.5*change,.108)*hat*.68*(z>-.71))
    mark(rgb,i,c["wine"],slot(1.84*u+drift,.075)*go*.8*(z>-.71))
    # Two fretted necks curl over the shoulders. Every eight beats a new
    # set of half frets crowds in. Sometimes only the outer strings slide.
    i,a,u = v["i"],v["axis"],v["neck"]
    outside = v["outer"]
    side = 2*a-1
    pitch = (1.62,2.04,1.46,2.27,1.78)[act]*f.knob["tuning"]
    rate = pitch*(1+.083*a)
    crawl = np.where(outside,1.,-1. if act in (1,4) else 1.)
    t = u*rate+v["shift"][a]*crawl+.12*np.sin(drift+side)
    extra = max(e.lift, (n%32)/38 if go>.4 else 0.)
    frets = slot(t,.095+.024*low)
    micro = slot(t+.5,.056)*np.clip((u+2.3*extra-.66)*8,0,1)
    thin = np.maximum(frets,micro)
    if clash:
        # The two scales cross at speed, then creep past one another.
        zipby = 3.1*min(s.since/3,1.)
        q = (u-.84)*side
        t1 = q*pitch+zipby+drift
        t2 = q*(pitch+.39+.21*change)-zipby-.74*drift+.17*e.thump
        one = slot(t1,.20+.07*slam)
        two = slot(t2,.19+.07*slam)
        # On impact the neck on the left goes solid red, then a
        # broad white band slides through it to the other shoulder.
        handoff = np.sin(1.57*s.since+q*1.5)
        cut = np.clip(4*handoff+.5,0.,1.)
        both = one*two
        mark(rgb,i,c["chalk"],one*(1-two)*(.44+.42*slam)*cut)
        mark(rgb,i,c["ruby"],np.maximum(two*(1-one),one*(1-cut))*(.76+.24*slam))
        mark(rgb,i,c["gum"],both*(.67+.51*cut))
    else:
        # A negative print changes hands at the end of the phrase.
        neg = (a==invert)&outside&(go>.42)&(act in (1,2,4))
        pattern = np.where(neg,1-thin,thin)*(outside | (a==change) | (e.lift>.68))
        mark(rgb,i,c["chalk"],pattern*(.51+.18*go))
        mark(rgb,i,c["wine"],slot(t+.28,.066)*go*(~outside)*(a!=change))
    # The snare rakes down one neck and up the other.
    pick = abs(u+.39-side*v["slant"]*(1.2-3.4*sn))
    mark(rgb,i,c["gum"],(pick<.32)*go*max(0.,1-sn))
    # Spotted masks. One blinks while the opposite cheek expands on
    # the bass. At the crossing both masks turn into vibrating strings.
    j = v["pegs"]
    x,y,z = v["x"][j],v["y"][j],v["z"][j]
    diag = v["cross"][j]
    top = y>0
    player = (x>0).astype(int)
    eye = (z>.94)&~diag
    mark(rgb,j,c["chalk"],eye*top*(.32+.38*(player==change)))
    mark(rgb,j,c["ruby"],(~top)*diag*(z>.93)*(player==change)*go*(.25+.73*low))
    mark(rgb,j,c["wine"],eye*(~top)*(player!=change)*go*e.thump)
    if clash:
        lattice = slot((x+y*1.2+z*.3)*3.6+drift,.16+.085*slam)
        mark(rgb,j,c["ruby"],lattice*(~diag)*(z>.92)*(.54+.4*slam))
        mark(rgb,j,c["chalk"],diag*top*slam*.7)
    rgb *= s.light*min(1.,.18+.10*max(0.,s.togo))
    # The nose points straight to the sounding fret, its point is a
    # fat white dot. Separate envelopes preserve rapid alternating plucks.
    hit = np.maximum(np.exp(-v["hit"]/.64),h.level*.77*(np.arange(2)==v["hand"]))
    bend = .082*np.sin(16*v["hit"])*hit*f.knob["bend"]
    target = (v["target"]+bend)[a]
    dist = abs(u-target)
    nose = (u*target>0)&(abs(u)<abs(target))&outside
    gain = s.hero_light*hit[a]*min(1.,.25+.19*max(0.,s.togo))
    tip = (dist<.13)
    rgb[i] *= (1-np.maximum(tip,nose)*np.minimum(1.,gain*1.8))[:,None]
    mark(rgb,i,c["ruby"],nose*gain*1.15)
    mark(rgb,i,c["gum"],tip*gain)
    mark(rgb,i,c["chalk"],(dist<.081)*gain*1.1)
    mark(rgb,j,c["ruby"],top*diag*(z>.92)*hit[player]*s.hero_light)
    rgb *= min(1.,.42+3*f.energy)
