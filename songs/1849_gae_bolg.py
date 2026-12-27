"""A spear skims a dark green river beneath a shield of crossed iron.
Every growl drives its bright point at another seam. At the drop the shaft
splits into thirty backward hooks. They snag, then wrench free on the snare.
When the heavy drums return the hooks turn on the shield from both sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "The Weapon", "artist": "Raiser", "bpm": 174.0, "seconds": 258}
SWATCHES = {"water": "#00897c", "iron": "#74ada7", "blood": "#ab000c",
            "barb": "#ff0a19", "bone": "#ffdec8"}
KNOBS = {"barbs": Knob(1., .4, 1.5), "current": Knob(1., .25, 2.)}
PADS = {"pierce": Pad("fire","bone"), "wrench": Pad("hold","barb")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = abs(z)<np.minimum(abs(x),abs(y))
    front = (z>0) & ~depth
    floor = (y<0) & (depth | (abs(x)<abs(y)))
    # Ten hooks on each upright and ten across the lintel. Each one
    # folds back along the inside rod of the truss like a fishhook.
    shield = np.flatnonzero(front & ~floor)
    i = shield
    along = np.where(abs(x)>abs(y),np.where(x<0,.5+.5*y,2.5-.5*y),1.5+.5*x)
    outer = (np.maximum(abs(x),abs(y))>.935)
    inside = np.where(outer,0.,1.).astype(np.float32)
    stream = np.flatnonzero(floor)
    bend = np.where(depth,np.sign(x)*(2-z),np.where(z>0,x,4-x))
    # Continuous path including the river and both sides of the shield.
    path = np.where(floor, .5*(1-x)+3, along)
    face = np.flatnonzero(front)
    return dict(hero=Hero("bass",55,244),score=Score(), shield=i, along=along[i],
                inside=inside[i], outer=outer[face], face=face, path=path[face],
                trim=np.flatnonzero(front & cube.diagonals),stream=stream, bend=bend[stream],
                bank=np.where(z[stream]>.7,1.,.54).astype(np.float32),
                branches=np.flatnonzero(depth & ~floor), z=z[depth & ~floor],
                time=0., water=0., shot=99., kick=9., snap=9.,
                note=9., hook=0., flip=1, count=0, start=0, aimed=0.,
                low=0., twist=0., checked=False, spent=False)


def paint(rgb, i, ink, level):
    lit = np.flatnonzero(level>.014)
    if lit.size:
        rgb[i[lit]] += ink*level[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,244), time=0., water=0., shot=99., kick=9., snap=9.,
                 note=9., hook=0.,flip=1,count=0,start=0,aimed=0.,low=0.,
                 twist=0.,checked=False,spent=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["shot"] += dt
    v["note"] += dt
    if e.snap:
        v["flip"] *= -1
    if not v["checked"] and f.track and f.track.phrase:
        v["checked"] = True
        v["spent"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)
                         for p in f.track.phrases)
    if s.drop or f.pad["pierce"].pressed:
        v.update(shot=0.,start=e.beats,spent=True,flip=1)
    if h.note:
        v["count"] += 1
        v.update(note=0.,aimed=h.pitch)
    age,k,r,t = v["shot"],v["kick"],v["snap"],v["time"]
    n = e.beats-v["start"]
    mirror, paired, scene = n//8%2,n//16%2,n//32%4
    burst = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,burst)
    lift = max(0.,min(1.,1-s.togo/12))
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-dt/.13))
    low = v["low"]
    note = max(np.exp(-v["note"]/.42),.62*h.level)
    v["water"] += dt*f.knob["current"]*(.14+.22*low+.26*drive)
    opened = max(burst,drive*(.92 if v["spent"] else 0.),float(f.pad["wrench"].held))
    v["hook"] += (opened-v["hook"])*(1-np.exp(-dt/.8))
    hook = max(v["hook"],burst)
    # Water runs against the direction of the point. Kicks throw two
    # breakers from the centre, over the banks and up the shield.
    i,b = v["stream"],v["bend"]
    wave = b*(1.15+.23*paired)+v["water"]*(1-2*mirror)
    ripple = np.abs(wave-np.rint(wave))
    current = (ripple<.125+.14*low)*(.37+.48*low)*v["bank"]
    paint(rgb,i,c["water"],current*(1-.75*burst))
    breaker = np.abs(abs(b)-k*3.5)
    paint(rgb,i,c["iron"],(breaker<.43)*max(0.,1-k)*(.48+.5*drive)*v["bank"])
    # Two iron plates. Their gap tracks the tilt of the spear. As the
    # snare rings a crack opens in the opposite plate.
    i,u = v["shield"],v["along"]
    post = np.minimum(u,3-u)
    side = np.sign(u-1.5)
    gap = .24+.42*v["aimed"]+.11*np.sin(.49*t)
    brace = np.abs(post-gap-side*.18*np.sin(.32*t))
    plates = (brace>.10+.12*e.crack)*(brace<.29+.14*low)
    paint(rgb,i,c["iron"],plates*(.52+.24*e.air)*(1-.88*hook))
    rgb[v["trim"]] += c["iron"]*(.38+.51*e.crack)*(1-.8*hook)
    jet = np.abs(post-k*1.65)
    paint(rgb,i,c["barb"] if v["spent"] else c["water"],
          (jet<.18+.07*low)*max(0.,1-k)*(.45+.55*drive))
    slit = np.abs(u-(1.5+v["flip"]*min(1.5,2.1*r)))
    paint(rgb,i,c["bone"],(slit<.26)*max(0.,1-r)*(.44+.46*drive))
    # Thirty teeth. Paired strips form a long shank and a short return.
    # On impact they split outwards. Later the shaft buckles in sections.
    if hook>.04:
        pull = max(e.crack,float(f.pad["wrench"].held))
        v["twist"] += (pull-v["twist"])*(1-np.exp(-dt/.075))
        yank = v["twist"]
        along = 3-u if mirror else u
        if paired or age<8:
            along = np.minimum(u,3-u)
        if scene==1:
            along = along+.05*np.sin(8*along+t*1.67)
        elif scene==2:
            along = along+.085*np.sign(u-1.5)*low
        elif scene==3:
            along = along+.067*np.sin(t*2.2+side)
        a = 10*along+1.42*yank-.52*low+.08*v["inside"]
        tooth = a-np.floor(a)
        spread = min(.86,(.25+.23*low+.24*burst+.10*note)*f.knob["barbs"])
        flank = tooth<spread*(1-.55*v["inside"])
        tip = tooth<.115+.08*yank
        # Each of the two sets of fifteen catches in turn.
        lock = (np.floor(a).astype(np.int32)%2)==(v["count"]%2)
        reveal = np.clip((age*2.8+.47-np.abs(u-1.5))*7,0,1) if age<1 else 1.
        heat = flank*(.65+.39*lock+.48*burst)*hook*reveal
        paint(rgb,i,c["barb"],heat)
        paint(rgb,i,c["bone"],tip*lock*heat*(.36+.51*note))
        # Hooked splinters behind the shield retract on the backbeat.
        j,z = v["branches"],v["z"]
        depth = z*1.8-yank+low
        torn = (abs(depth-np.rint(depth))<.17+.12*burst) & ((z>-.38) | (age<8))
        paint(rgb,j,c["barb"],torn*hook*(.61+.33*note))
        # The foot strikes the riverbed. The floor breaks into a second
        # set of red cuts, mirrored left to right for the opening eight beats.
        j,b = v["stream"],v["bend"]
        cut = abs(b)*1.6-.44*yank
        wound = (abs(cut-np.rint(cut))<.26) & (abs(b)<2.35)
        paint(rgb,j,c["barb"],wound*burst*.96)
    rgb *= s.light*(1-.75*lift)
    # The spear stays black in the middle, one red rod along its back.
    # A fresh bass attack punches the pale tip through the next seam.
    i,p = v["face"],v["path"]
    if age<2:
        point = 3.48-1.98*min(1.,age*1.7)
    elif v["spent"] and drive>.45:
        point = (v["count"]%6+.5)*.5+(.13 if mirror else -.13)*low
    else:
        point = 3.47+.37*np.sin(t*.68)+.23*note
        point = (1-lift)*point+lift*3.03
    way = -1 if mirror and age>=2 else 1
    dist = (p-point)*way
    dist -= 4*np.rint(dist/4)
    shaft = (dist>-.08) & (dist<.49+.26*low)
    rgb[i[shaft]] *= .025
    paint(rgb,i,c["blood"],shaft*v["outer"]*(.74+.48*low)*s.hero_light)
    head = (abs(dist)<.095+.065*note)
    paint(rgb,i,c["barb"],head*(1.33+.46*note)*s.hero_light)
    paint(rgb,i,c["bone"],(abs(dist+.062)<.042+.04*note)*(.79+.74*note)*s.hero_light)
    rgb *= min(1.,.28+3.3*f.energy)
