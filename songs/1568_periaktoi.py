"""Periaktoi for Night and Day. Each piano attack turns one painted prism,
trading brass sunbursts for an indigo star field. The moving gilt edge shows
the turn from the stalls. A kick slides out the marble steps and the snare
splits the pediment. At the drop the secret third side faces out on all four:
a white thunderbolt. Later it forks, rolls sideways and turns back into sky."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Night and Day", "artist": "Sigma, I-kay, Foxrox, Geetox", "bpm": 172.0, "seconds": 295}
SWATCHES = {"day":"#ff970a","night":"#3722ff","gilt":"#ffe883","storm":"#ccdfff","bronze":"#e55204"}
KNOBS = {"turn": Knob(1,.4,2.), "forks": Knob(3,1,6)}
PADS = {"eclipse": Pad("hold","night"), "thunder": Pad("fire","storm")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    p,r,a = [np.flatnonzero(m) for m in (cube.posts,cube.rails,cube.corners)]
    # Near left, near right, far left, far right. The strips of each truss
    # turn in succession, the outer vertical catching the light first.
    who = ((x>0)+2*(z<0)).astype(int)
    lane = ((np.abs(x[p])>1.15).astype(np.float32)+2*(np.abs(z[p])<1.15))/3
    cross = np.abs(x[r]) < np.abs(z[r])
    return dict(score=Score(), hero=Hero("stab",330,1050),
                p=p,r=r,a=a,post=who[p],cap=who[a],lane=lane,y=y[p],
                stars=cube.rng.random(len(p)).astype(np.float32),
                roof=y[r]>0,across=cross,d=np.where(cross,x[r],z[r]),
                edge=who[r],trim=cube.diagonals[a],upper=y[a]>0,
                face=np.array([0,1,1,0]),before=np.array([0,1,1,0]),
                age=np.full(4,5.,np.float32),clock=0., count=0, start=0, low=0.,
                hit=9.,clap=9.,bolt=99.,which=0,act=0,aim=0.,sun=0.)


def paint(rgb,i,tone,x):
    j = np.flatnonzero(x>.009)
    rgb[i[j]] += tone*x[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("stab",330,1050),clock=0.,count=0,start=0,low=0.,
                  hit=9.,clap=9.,bolt=99.,act=0,aim=0.,sun=0.)
        st["face"][:] = st["before"][:] = [0,1,1,0]
        st["age"][:] = 5
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["clock"] += db
    st["age"] += db*f.knob["turn"]
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.14))
    st["hit"] = 0. if e.kick or s.drop else st["hit"]+db
    st["clap"] = 0. if e.snap else st["clap"]+db
    st["bolt"] += db
    if s.drop:
        st.update(start=e.beats,act=s.drops,count=0)
        if f.track and f.track.phrase:
            st["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    scene,rev,twin = n//32%3,n//8%2,n//16%2
    if s.drop or f.pad["thunder"].pressed:
        st["bolt"] = 0.
    stroke = st["bolt"]
    reveal = np.clip((10-stroke)/2,0,1)
    go = max(s.drive,reveal)
    t,low,k,snap = st["clock"],st["low"],st["hit"],st["clap"]
    # Piano alternates the near columns with a quieter echo at the back.
    age,face = st["age"],st["face"]
    if h.note or (s.calm>5 and age.min()>5):
        order = (0,1,0,3,1,0,1,2) if scene!=1 else (1,2,0,1,3,0,1,0)
        j = order[st["count"]%8]^rev
        st["count"] += 1
        st["which"] = j
        st["aim"] = (1 if j%2 else -1)*(.19+.64*h.pitch)
        for q in ([j,j^3] if twin or j>1 else [j]):
            st["before"][q] = face[q]
            face[q] ^= 1
            age[q] = 0.
    st["sun"] += (st["aim"]-st["sun"])*(1-np.exp(-db/.19))
    day = face==0
    if f.pad["eclipse"].held:
        day = np.zeros(4,bool)
    p,y,lane,which = st["p"],st["y"],st["lane"],st["post"]
    front = which<2
    side = np.where(which%2==0,-1.,1.).astype(np.float32)
    fold = lane if rev else 1-lane
    # A sloping seam takes just over half a beat to cross a prism.
    seam = age[which]*1.9-.24-.54*fold-.23*y*side
    sunny = np.where(seam>0,day[which],st["before"][which]==0)
    power = np.where(front,1.,.095+.035*go+.23*reveal).astype(np.float32)
    flutes = ((lane<.38) | (np.abs(y)<.10+.41*low)) & (np.abs(y+.40*side)>.15)
    horizon = .54*np.sin(.39*t+side*1.4) + .24*side*low
    rays = np.abs(y-horizon)
    sky = (rays<.39) | ((lane>.52) & (rays>.62))
    stars = (st["stars"]>.945) & ~sunny
    # Storm replaces the painted image. The lightning crosses the strips in a
    # zigzag rather than turning on the whole post. Second drop has two forks,
    # third peels up from the floor on one side and down on the other.
    charge = reveal
    if s.drops and s.storm>.5 and stroke>=10:
        charge = (.66 if scene!=2 else .93)*np.exp(-snap/.65)
    arc = y*(side if st["act"]>=3 or scene==2 else 1)
    wave = (arc*f.knob["forks"]+.40*min(stroke,10)+.33*min(snap,1.)+.32*low+side*.18)
    zig = np.abs(wave-np.rint(wave))*2
    gap = np.abs(zig-lane)
    if st["act"]==2 or twin:
        gap = np.minimum(gap,np.abs(zig+lane-1))
    bolt = np.clip((.18+.067*low-gap)*14,0,1)
    ground = power*(1-.90*charge)
    paint(rgb,p,c["day"],sunny*flutes*ground*(.51+.34*low))
    paint(rgb,p,c["gilt"],sunny*(rays<.14)*ground*.68)
    paint(rgb,p,c["night"],(~sunny)*sky*ground*(.78+.22*go))
    paint(rgb,p,c["storm"],stars*ground*.92)
    paint(rgb,p,c["night"],(gap<.40)*(1-bolt)*charge*power*.44)
    paint(rgb,p,c["storm"],bolt*power*charge*.94)

    # Frieze with a moving solar disc and a black cut through the middle
    # of its rays. The two halves spring apart on every snare.
    r,d,roof = st["r"],st["d"],st["roof"]
    cross,edge = st["across"],st["edge"]
    gain = np.where(cross,np.where(edge<2,1.,.10),.08+.018*go+.36*reveal).astype(np.float32)
    gap = np.abs(d-st["sun"]*.65)
    disc = (gap<.25+.18*h.level)
    rays = (gap<.71) & (gap>.42) & (np.cos(gap*53)>0)
    split = np.abs(np.abs(d)-min(1.3,.11+snap*1.5))
    paint(rgb,r,c["day"],roof*(disc|rays)*gain*.86)
    paint(rgb,r,c["storm"],roof*(split<.21)*gain*max(0.,1.08-snap)*(.24+.76*go))
    # Each kick thrusts out three steps, with the lowest extending furthest.
    foot = np.abs(d) if not twin else np.abs(d-.35*(1-2*rev))
    ledge = .19+.39*low+.61*np.exp(-k/.42)
    tread = (foot<ledge) & ((foot<.19) | (foot>.46))
    paint(rgb,r,c["bronze"],(~roof)*tread*gain*(.44+.55*go))
    paint(rgb,r,c["gilt"],(~roof)*(np.abs(foot-ledge)<.115)*gain*(.24+.75*go))
    if reveal:
        crown = np.abs(d-.34*np.sin(stroke*2.2))
        paint(rgb,r,c["storm"],((crown<.46) & (crown>.12))*gain*.65*reveal)
    a,cap,trim = st["a"],st["cap"],st["trim"]
    cornice = np.where(cap<2,1.,.09)*np.where(st["upper"],.54+.41*e.crack,.36+.58*e.thump)
    paint(rgb,a,c["day"],day[cap]*(~trim)*(st["upper"] | (k<.5))*cornice*(1-reveal))
    paint(rgb,a,c["night"],(~day[cap])*trim*cornice)
    paint(rgb,a,c["storm"],trim*cornice*reveal)
    build = .22+.78*np.clip(s.togo/8,0,1)
    rgb *= s.light*build
    # Polished leading edge of the new face. Only the struck pair shines.
    glint = (np.abs(seam)<.18)*power
    paint(rgb,p,c["gilt"],glint*s.hero_light)
    paint(rgb,a,c["gilt"],trim*(cap<2)*st["upper"]*np.exp(-age[cap]/.36)*s.hero_light)
    rgb *= min(1.,.19+3*f.energy)
