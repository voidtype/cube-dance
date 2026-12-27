"""Pleasantries. Two square guests in primrose and dove grey lean out
from opposite sides. Each synth syllable tips a hat and earns a bow.
They step up together, back away together and leave the door politely ajar.
The bass wedges them together at the drop. The jambs bend out under the
strain until the guests squeeze past and exchange places. Next time they
try the other door, then get stuck halfway up the posts instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pleasantries", "artist": "Ark Patrol", "bpm": 178.0, "seconds": 240}
SWATCHES = {"primrose": "#ffdf18", "dove": "#829bb1", "hat": "#fffce2",
            "pinch": "#ff5305", "slate": "#396087"}
KNOBS = {"stride": Knob(1.,.48,1.42), "bow": Knob(1.,.25,1.75)}
PADS = {"squeeze": Pad("fire","pinch"), "after you": Pad("toggle","primrose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each guest has one fine square on the outside of a side truss.
    # The sleeves unfold around the two corners facing the audience.
    guest = []
    for sign in (-1,1):
        edge = np.flatnonzero((x*sign>.975) & ((abs(y)>.955) | (abs(z)>.955)))
        ankle = (z[edge]<-.8) | (y[edge]<-.85)
        post = np.flatnonzero(cube.posts & (x*sign>0) & (z>0))
        corner = np.flatnonzero(cube.corners & (x*sign>0) & (z>0))
        rail = np.flatnonzero(cube.rails & (z>.85) & (x*sign>=0))
        side = np.flatnonzero(cube.rails & (x*sign>.85) & (abs(z)<.8))
        guest.append((edge,ankle,post,y[post],corner,y[corner],rail,abs(x[rail]),y[rail],side,z[side],y[side]))
    return dict(score=Score(),hero=Hero("lead",385,630),guest=guest, time=0.,
                step=0., pitch=.4, note=9., speaker=0, age=99., door=0, start=0,
                kick=9., clap=9., low=0., bow=np.full(2,8.), foot=0, shift=0.)


def ink(rgb, led, tone, mask, strength):
    if strength>.01:
        rgb[led[mask]] += tone*strength


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",385,630),time=0.,step=0.,note=9.,age=99.,door=0,
                 start=0,kick=9.,clap=9.,low=0.,foot=0,shift=0.)
        v["bow"].fill(8.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["squeeze"].pressed:
        v.update(age=0.,door=v["door"]+1,start=e.beats,step=1.)
        if s.drop and f.track and f.track.phrase:
            v["door"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                   for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    v["age"] += dt
    age = v["age"]
    n = e.beats-v["start"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.kick:
        v["foot"] ^= 1
    v["note"] += dt
    v["bow"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.29):
        v.update(note=0.,pitch=h.pitch,speaker=1-v["speaker"])
        v["bow"][v["speaker"]] = 0.
    jam = min(1.,max(0.,(10-age)*.5))
    drive = max(jam,s.drive)
    v["time"] += dt*(.33+.67*drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.18))
    low = v["low"]
    # Four hesitant steps, then four quick ones. On the drum fill one
    # shoulder stays while the other pushes past it.
    steps = (.08,.34,.64,.27,.05,.72,.94,.21)
    goal = steps[(n//(1 if n//16%2 else 2))%8]
    v["step"] += (goal-v["step"])*(1-np.exp(-dt/.24))
    cross = (int(age>=5) if age<16 else n//16%2)
    change = cross ^ (v["door"]%2) ^ f.pad["after you"].active
    door = 1 if (v["door"]+n//8)%2 else -1
    sidelong = (s.scene+v["door"])%3==0 and age>9
    push = jam*(.75+.25*np.cos(np.pi*age))
    step = (.12+.63*v["step"]+.13*low)*f.knob["stride"]
    step = min(1., step*(1-jam)+push)
    dim = s.light*(.24+.76*max(0.,min(1.,s.togo/8)))
    kick, clap = v["kick"], v["clap"]
    v["shift"] += ((.67 if n//8%2 else -.67)-v["shift"])*(1-np.exp(-dt/.45))
    for a,(edge,ankle,p,y,b,by,r,x,ry,i,z,iy) in enumerate(v["guest"]):
        coat = c["primrose"] if a==change else c["dove"]
        tone = c["dove"] if a==change else c["primrose"]
        sign = 1 if a else -1
        # A bow is down fast, with a much slower recovery.
        elapsed = v["bow"][a]
        bow = min(1.,elapsed*3)*np.exp(-max(0.,elapsed-.32)/.74)
        if age<2.:
            bow = .5+.5*np.cos(np.pi*age)
        nod = bow*f.knob["bow"]
        lift = .09*np.sin(.6*v["time"]+a)
        level = .69-.58*nod-.23*step+lift
        if sidelong:
            level = v["shift"]*sign-.24*nod
        # Square outline. The rear hem disappears as the guest leans in.
        ink(rgb,edge,coat,~ankle,(.21+.23*drive)*dim)
        ink(rgb,edge,c["slate"],ankle,(.24+.3*drive)*(1-.75*step)*dim)
        # Two cuffs separated by a dark buttonhole. Bass swells the sleeves.
        cuff = abs(y-door*level)
        wide = .19+.15*low+.11*jam
        ink(rgb,p,coat,(cuff<wide)&(cuff>.132),(.58+.3*drive)*dim)
        ink(rgb,p,coat,abs(y+door*(.61-.49*step))<.084+.113*low,(.33+.31*drive)*dim)
        ink(rgb,b,coat,(by*door>0) & (f.cube.diagonals[b] | (jam>.2)),(.4+.48*step)*dim)
        # Angular arms close on the centre of the front top or bottom bar.
        reach = .77-.69*step
        elbow = (ry*door>0) & (x>reach) & (x<reach+.275+.21*jam)
        ink(rgb,r,coat,elbow,(.66+.27*drive)*dim)
        ink(rgb,r,c["pinch"],(ry*door>0)&(x<.18+.13*low),jam*dim)
        if jam:
            bulge = .66-.96*abs(np.sin(.39*age))
            ink(rgb,i,c["pinch"],abs(z-bulge)<.21+.12*low,jam*.91*dim)
            ink(rgb,p,c["pinch"],abs(abs(y)-.46-.22*np.cos(age*1.57))<.12,jam*dim)
        # Half-time footsteps kick back through the sides. Clap snaps the
        # other sleeve straight across the front, then folds it back in.
        if kick<1.15:
            foot = .76-min(1.,kick)*1.5
            ink(rgb,i,coat,(abs(z-foot)<.33)&(iy*door<0),drive*dim*(1-.68*kick))
            ink(rgb,b,tone,by*door<0,drive*dim*max(0.,1.-kick*1.8)*(.8 if a==v["foot"] else .29))
        if clap<.88:
            hand = .08+.83*clap if n//8%2 else .8-.84*clap
            ink(rgb,r,tone,(ry*door<0)&(abs(x-hand)<.24),drive*dim*(1.-clap))
            ink(rgb,i,c["slate"],(iy*door>0)&(abs(z-.8+clap*2)<.35),drive*dim*(1.-clap))
        # A hat has a narrow peak, a black line, and a broad bright brim.
        brim = (y-door*level)*door
        accent = max(np.exp(-elapsed/.53),h.level if a==v["speaker"] else .0)
        rgb[p[abs(brim)<.137]] *= .025
        ink(rgb,p,c["hat"],abs(brim)<.045+.04*accent,(.36+.85*accent)*s.hero_light)
        ink(rgb,p,c["pinch"],(brim>.134)&(brim<.24),accent*s.hero_light)
        tip = .18+.21*v["pitch"]
        ink(rgb,r,c["hat"],(ry*door>0)&(abs(x-tip)<.082),accent*s.hero_light)
    rgb *= min(1.,.13+3.4*f.energy)
