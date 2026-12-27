"""Fragments. One jade tree in the high right corner breaks on the stairs.
Its fleshy leaves bounce out in all directions and settle in little plum bruises.
A clear note sends out a white root and a pair of red lips opens. At the drop all
24 cuttings stand up. They turn to face each other on the second and grow away
from the middle like the spokes of a wheel on the last, throwing leaves again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fragments", "artist": "KOAN Sound", "bpm": 180.1, "seconds": 206}
SWATCHES = {"jade":"#00d77e", "shadow":"#780855", "rim":"#ff1825",
            "root":"#e2ffe1", "bud":"#96ff48"}
KNOBS = {"flesh": Knob(1.,.5,1.55), "curl": Knob(1.,0.,2.)}
PADS = {"scatter": Pad("fire","rim"), "bloom": Pad("hold","bud")}


def setup(cube):
    # Two cuttings per edge, a metre apiece. The outer chord is the stem,
    # the two beside it are alternate leaves. Each has its own spring.
    i = np.flatnonzero(cube.edges)
    p = cube.xyz[i].astype(np.float32)
    axis = abs(p).argmin(1)
    a,b = np.arange(len(i)),(axis+1)%3
    u = p[a,axis]
    x,y,z = p.T
    box = ((x>0)*4+(y>0)*2+(z>0)).astype(int)
    plant = box*3+axis
    A,B = abs(p[a,b])>1.15,abs(p[a,(axis+2)%3])>1.15
    audience = (axis!=2)&(z>0)
    far = (axis!=2)&(z<0)
    lane = (A.astype(np.float32)-B.astype(np.float32))
    level = np.where(audience,1.,np.where(far,.20,.52)).astype(np.float32)
    steps = (3.9-x-y-z)/2.6
    k = np.flatnonzero(cube.corners)
    where = cube.xyz[k]
    return dict(score=Score(),hero=Hero("lead",285,790),edge=i,joint=k,
                plant=plant, u=abs(u), axis=axis, stem=A&B, blade=lane, front=audience, level=level,
                shift=cube.rng.uniform(-.04,.04,24).astype(np.float32)[plant],
                wave=cube.rng.uniform(0,6.28,24).astype(np.float32)[plant],
                steps=steps, side=x>0, higher=y>0, near=(where[:,2]>0),
                diag=cube.diagonals[k], top=where[:,1]>0, east=where[:,0]>0,
                tap=np.zeros(24,np.float32), t=0., start=0, act=0, kick=9., snap=9.,
                fall=99., fallen=False, leaf=0, bass=0., note=9., pitch=.5, wind=0.)


def paint(rgb,tone,power):
    v = power.astype(np.float32,copy=False)
    for ch in range(3):
        rgb[:,ch] += tone[ch]*v


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,790),t=0.,start=0,act=0,kick=9.,snap=9.,fall=99.,
                 fallen=False,leaf=0,bass=0.,note=9.,wind=0.)
        v["tap"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    t = v["t"]
    if s.drop:
        v["act"],v["start"] = s.drops,e.beats
        if f.track and f.track.phrase:
            q = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (not a or q[a-1].kind!="chorus")
                                 for a,p in enumerate(q) if p.time <= (f.track.elapsed or 0)+.2*s.span))
    act,n = v["act"],e.beats-v["start"]
    surge = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,surge)
    beat = n//8
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.19))
    low = v["bass"]
    v["wind"] += dt*(.25+go*(.66+1.4*low))
    if f.pad["scatter"].pressed or (not v["fallen"] and t>9 and (h.note or e.snap or e.kick)) or (s.drop and act==3):
        v.update(fall=0.,fallen=True)
    v["fall"] += dt
    flying = v["fall"]
    intact = not v["fallen"] and not act
    kick = np.exp(-v["kick"]/.36)
    slap = np.exp(-v["snap"]/.42)
    lift = min(1.,max(0.,1-s.togo/32))
    grow = max(surge,go*s.storm, float(f.pad["bloom"].held))
    turn = (s.scene+act)%4

    # A new note roots a particular cutting. Upper notes reach the crown,
    # lower ones the two feet. Repeated notes jump to the other side.
    v["note"] += dt
    v["tap"] *= np.exp(-dt/(.86 if go>.5 else 1.7))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,leaf=v["leaf"]+1)
        branch = 1 + 2*(h.pitch>.42) + 4*(v["leaf"]%2)
        axis = (v["leaf"]//2)%2
        v["tap"][3*branch+axis] = 1.
        if grow>.44:
            v["tap"][3*(branch^6)+axis] = .75
            v["tap"][3*branch+2] = .81
    i,k = v["edge"],v["joint"]
    edge = np.zeros((i.size,3),np.float32)
    joint = np.zeros((k.size,3),np.float32)
    stem,blade,plant = v["stem"],v["blade"],v["plant"]
    depth = v["level"]
    shoot = v["tap"][plant]
    sway = np.sin(v["wave"]+v["wind"])
    # Each cutting is drawn in its own local coordinates. Leaves lie at
    # ground level until bass and buds unfold them, then nod independently.
    u = 1-v["u"]
    if act==2 or (turn==3 and beat%2):
        u = np.where(v["axis"]==1,v["u"],u)
    if act>=3:
        u = v["u"]
    push = .09*np.sin(7*v["kick"])*kick
    size = (.19+.16*low*go+.24*grow+.073*surge+.09*shoot)
    # Each bank of leaves opens in answer to the opposite bank.
    response = np.where(v["side"]^v["higher"],1.,-1.)
    if act:
        size *= 1-.16*(1+response*np.cos(v["wind"]*1.26))
    base = .205+v["shift"]+.111*sway*(1-grow)+push
    if act>=3:
        base += .10+.086*np.sin(v["wind"]+v["wave"])
    if not act and not intact:
        base += (.16+.13*sway)*(1-lift)
    lean = (.065*sway+.09*slap*np.where(v["side"],1.,-1.))*f.knob["curl"]
    if n//16%2:
        lean *= -1
    height = u-base-lean*blade
    # A single much larger branch at the start.
    if intact:
        depth = np.where(plant//3==7,1.,.02)
        size = .71+.09*h.level
    elif not act:
        depth = depth*np.where(v["front"],1.,.28+.72*go)
    else:
        depth = depth*np.where(v["front"] | (v["axis"]==2),1.,.16+.84*grow)
    if not intact and not surge:
        rest = ((plant+beat)%3==0)&(~v["front"])
        depth = depth*np.where(rest,.16,1.)
    # A plum hollow under each broken end. Pearly root on just one chord.
    wound = abs(u-base)
    paint(edge,c["shadow"],(wound<.080)*depth*(.58+.25*go))
    root = stem & (depth>.32) & (u<base)&(u>base-.055-.20*max(lift,h.shine)-.13*shoot)
    paint(edge,c["root"],root*depth*(.25+.34*lift+.33*shoot))
    trunk = stem & (height>0)&(height<size)&((depth>.32) | (shoot>.2))
    paint(edge,c["jade"],trunk*depth*(.52+.37*low))
    # Fat, staggered opposite leaves. Keep a slit of black between pairs.
    broad = (.078+.014*low)*f.knob["flesh"]
    tip = height-size
    lip = abs(tip+.058)
    lower = abs(height-.29*size)
    leaf = ((lip<broad) | ((lower<broad*.75)&(size>.36))) & (~stem)
    paint(edge,c["jade"],leaf*depth*(.74+.22*go))
    paint(edge,c["rim"],((abs(tip-.045)<.033) | ((wound<.026)&(~stem)))*depth*(.57+.36*grow))
    paint(edge,c["bud"],(lip<.036)*depth*(.26+.56*surge+.29*kick))
    # A kick dislodges a pair of seed leaves. The break sends them from
    # alternate ends, the chorus down all four front edges at once.
    first = (v["side"]==bool(beat%2)) if turn%2 else (v["higher"]==bool(beat%2))
    pulse = abs(u-1.18*v["kick"])
    paint(edge,c["rim"],(pulse<.106)*depth*go*(first | (surge>.77)))
    # Snare lifts the leaves sharply and exposes a pale underside.
    underside = (blade>0) if n//8%2 else (blade<0)
    paint(edge,c["root"],leaf*underside*slap*depth*go*.66)
    crown = v["near"] & (v["top"]==v["east"] if beat%2 else v["top"]!=v["east"])
    if intact:
        crown = v["near"] & v["top"] & v["east"]
    paint(joint,c["jade"],crown*(~v["diag"])*(.44+.35*low))
    paint(joint,c["rim"],v["diag"]*v["near"]*(crown | (surge>.6))*(.42+.55*slap))
    paint(joint,c["bud"],(~v["diag"])*v["near"]*(~crown)*grow*(.44+.55*kick)*(not intact)*(surge>.2 or beat%2==0))
    if flying<6:
        # The farthest stair is three edge lengths away. A second,
        # shorter bounce follows the first scattering front.
        lag = .72*flying-v["steps"]
        if not act:
            edge *= np.clip(4*lag,0,1)[:,None]
        bounce = abs(lag-.42-.11*sway)
        paint(edge,c["jade"],(abs(lag)<.23)*depth)
        paint(edge,c["rim"],(bounce<.10)*depth)
        paint(edge,c["root"],(abs(lag)<.058)*depth*.72)
    hold = .25+.75*min(1.,max(0.,s.togo/8))
    dim = hold*s.light*(1-.22*h.shine)
    edge *= dim
    joint *= dim
    # One bud breaks white right on the note, then runs down into its root.
    gleam = np.clip(1.55-abs(tip+.43*(1-shoot))*11,0,1)*shoot*depth
    paint(edge,c["root"],gleam*1.13*s.hero_light)
    rgb[i],rgb[k] = edge,joint
    rgb *= .34+.66*min(1.,3.8*f.energy)
