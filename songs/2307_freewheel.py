"""A seized bearing lurches forward a tooth at a time. The high squeal burns
orange at the pinch point. A bead of violet gel creeps along the upper race.
On the drop the rust peels away in an arc, the chrome balls roll freely and
the clap flings pearls down the axle. On the second drop the races counterrotate."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Silicone Lube", "artist": "Feed Me", "bpm": 128.0, "seconds": 363}
SWATCHES = {"rust": "#be3608", "hot": "#ff6506", "gel": "#7420fc",
            "steel": "#5665ee", "pearl": "#c4cfff", "arc": "#fff6ed"}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    outer = np.abs(z)>.80
    rings = []
    # Top centre is zero. A quarter turn is one rail in either direction.
    side = np.maximum(np.abs(x),np.abs(y))
    distance = np.where(np.abs(y)>=np.abs(x),np.where(y>0,.5*x,2-.5*x),
                        np.where(x>0,1-.5*y,3+.5*y))%4
    for face in (z>0,z<0):
        ix = np.flatnonzero(outer & face)
        rings.append((ix,distance[ix],side[ix],np.abs(z[ix])))
    shaft = np.flatnonzero(~outer)
    corner = (x[shaft]>0)*2+(y[shaft]>0)
    return dict(score=Score(), hero=Hero("lead",400,1210), rings=rings,
                shaft=shaft, axial=.5-.5*z[shaft], which=corner,
                roll=0., jerk=9., spill=9., pinch=.1, squeal=0.,
                fling=0, time=0., origin=0, rpm=0., load=0., gel=0.)


def paint(rgb, ix, weight, colour):
    n = np.flatnonzero(weight>.006)
    rgb[ix[n]] += weight[n,None]*colour


def render(f,rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(roll=0., jerk=9., spill=9., time=0., origin=0, rpm=0., gel=0., squeal=0.)
    if s.drop:
        st.update(origin=e.beats, roll=.5, rpm=1.35)
    b = e.beats-st["origin"]
    answer, twice, part = b//8%2, b//16%2, b//32%4
    st["time"] += db
    st["jerk"] = 0. if e.kick or s.drop else st["jerk"]+db
    st["spill"] = 0. if e.snap or s.drop else st["spill"]+db
    if e.snap:
        st["fling"] = (st["fling"]+3)%4
    if h.note:
        # Pitch selects the binding point. It sticks to the housing, not the shaft.
        st["pinch"] = (round(8*h.pitch)*.44+.25+answer*2)%4
        st["squeal"] = 1.
    st["squeal"] *= np.exp(-db/.35)
    st["load"] += (e.rumble-st["load"])*(1-np.exp(-db/.16))
    bass = min(1.,1.28*st["load"])
    launch = min(1.,max(0.,(12-s.since)/3))
    go = max(launch,s.drive,.54*e.drive)
    alive = min(1.,3.5*f.energy)
    build = min(1.,max(0.,s.togo/8)) if s.since>16 else 1.
    slip = float(bool(s.drops))
    if s.drops and s.togo<20 and s.since>20:
        slip = max(0.,(s.togo-5)/15)
    st["gel"] += (slip-st["gel"])*(1-np.exp(-db/(.29 if slip else 2.)))
    k = st["jerk"]
    # The dry wheel catches, slips a fraction and jams again. Once released
    # the flywheel stores impulse from each kick, braked by the bass.
    stick = np.exp(-k*6)*(2.3+.66*np.cos(21*k))-.5*np.exp(-((k-.43)*9)**2)
    speed = (.32+.55*go+.24*answer+.22*launch-.19*bass+.72*e.thump)
    st["rpm"] += (speed-st["rpm"])*(1-np.exp(-db/.21))
    velocity = (.035+stick)* (1-st["gel"]) + st["rpm"]*st["gel"]
    direction = -1 if (part==2) ^ (s.drops==2) else 1
    st["roll"] = (st["roll"]+direction*velocity*db)%4
    pulse = np.exp(-k*3)
    off = e.air*max(0.,1-abs(f.audio.beat-.51)*6)
    active = h.level*.72+st["squeal"]*.78
    for rear,(idx,u,r,z) in enumerate(st["rings"]):
        if rear and (go<.35 or (not s.drops and s.opened<32)):
            continue
        # Uneven ball spacing. At the bottom the loaded race bunches up,
        # then releases at the top. A highlight rolls against the travel.
        roll = st["roll"]*(-1 if rear and (s.drops>=2 or twice) else 1)
        p = u - roll + (.12*bass+.055*pulse)*np.sin(1.571*u+part*1.57)
        if rear:
            p += .29
        count = (5 if not twice else 7) if not rear else 4
        phase = p*(count*.25)
        d = (phase+.5)%1-.5
        reach = .134+.054*go+.046*bass+.028*launch+.031*pulse
        if rear:
            reach *= .66
        # Curved ends and a dark crescent on the retreating side.
        shape = np.sqrt(d*d+(.67*(1-r))**2+(.69*(1-z))**2)
        ball = np.clip((reach-shape)*32,0,1)
        bevel = np.clip(1-np.abs(reach-.044-shape)*20,0,1)
        reflection = .097*np.sin(phase*2.2+roll*7)
        silver = np.clip((.074-np.abs(d-reflection))*21,0,1)*ball
        shade = np.clip(.65+1.52*d+.15*e.thump,.22,1)
        wet = np.full_like(u,st["gel"])
        if s.since<2:
            wet = np.clip((.28+2.45*s.since-(u*direction)%4)*5,0,1)
        gain = (.83+.12*go+.22*launch) if not rear else (.32+.19*launch)*go
        if rear:
            gain *= (np.sin(3.14159*u+roll*1.57)>-.28)
        paint(rgb,idx,ball*shade*gain*(1-wet),c["rust"])
        paint(rgb,idx,bevel*(.38+.55*pulse)*gain*(1-wet),c["hot"])
        paint(rgb,idx,ball*shade*gain*wet,c["steel"])
        paint(rgb,idx,silver*gain*wet*(.69+.3*bass),c["pearl"])
        paint(rgb,idx,bevel*wet*(.18+.65*off)*gain,c["pearl"])
        # Kick flexes a pair of opposing shoes. The clap opens them at right angles.
        axis = u - (.5*part if twice else 0) - answer
        shoe = np.abs((axis+1)%2-1)
        bite = np.clip((.04+.32*pulse-shoe)*18,0,1)*go
        paint(rgb,idx,bite*gain*(.53+.46*pulse),c["gel"] if s.drops else c["hot"])
        spray = np.clip((.115-np.abs(1-shoe-1.54*st["spill"]))*18,0,1)
        paint(rgb,idx,spray*gain*go*.74,c["pearl"] if s.drops else c["hot"])
        if rear:
            continue
        # A single fat drop creeps over the rim, stretching a purple thread.
        if st["gel"]<.98:
            nose = -.53+.86*min(1.,s.opened/80+.5*e.lift)
            tail = (nose-u+2)%4-2
            paint(rgb,idx,np.clip((.58-tail)*2,0,1)*(tail>0)*(.81-st["gel"]*.8),c["gel"])
            paint(rgb,idx,np.clip((.126-np.abs(tail))*21,0,1)*(1-st["gel"]),c["pearl"])
        if launch:
            angle = abs((u-direction*2.45*s.since+2)%4-2)
            paint(rgb,idx,(angle<.34)*launch,c["pearl"])
    # Pearls run into depth on alternate diagonals, leaving purple threads.
    idx,depth,corner = st["shaft"],st["axial"],st["which"]
    alt = (corner==st["fling"]) | (corner==3-st["fling"])
    gap = 1.62*st["spill"]-depth
    if part==3:
        gap = 1.62*st["spill"]-1+depth
    trail = np.clip(1.13-gap*2.5,0,1)*(gap>0)
    paint(rgb,idx,trail*go*(.14+.76*alt), c["gel"] if s.drops else c["rust"])
    paint(rgb,idx,(np.abs(gap)<.093)*alt*go, c["pearl"] if s.drops else c["hot"])
    # The low end squeezes the hub axially. Leave a clean gap in the middle.
    band = np.abs(depth-(.13+.22*bass+.13*answer))
    load = np.clip((.069+.062*bass-band)*30,0,1)*go*(.35+.51*bass)
    paint(rgb,idx,load*(alt | (launch>.2)), c["steel"] if s.drops else c["rust"])
    rgb *= alive*s.light*(.17+.83*build)*(1-.18*h.level)
    # The squeal cuts through everything at the point of contact.
    idx,u,r,z = st["rings"][0]
    contact = np.abs((u-st["pinch"]+2)%4-2)
    if (twice or s.drops>=2 and launch) and go>.5:
        contact = np.minimum(contact,2-contact)
    flare = np.clip((.176+.165*st["squeal"]-contact)*16,0,1)
    weight = alive*s.hero_light*(.39+.61*build)*active
    paint(rgb,idx,flare*weight,c["gel"] if s.drops else c["hot"])
    paint(rgb,idx,np.clip((.113-contact)*21,0,1)*weight,c["arc"])
