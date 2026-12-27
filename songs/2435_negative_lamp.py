"""Schwarzlicht. A black lamp in a front corner erases a frame drawn in bone.
Each short synth call clicks the lens to a new angle. Bass works the iris,
the kick knocks a shutter through the beam and claps bare a row of teeth.
The negative becomes a violet spotlight at the drop. Only the dust and enamel
inside it fluoresce. Later a second lamp catches the first one in a crossbeam,
then both close down to a pair of pinholes before the last exposure."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Schwarzlicht", "artist": "Oliver Huntemann", "bpm": 121.0, "seconds": 492}
SWATCHES = {"uv": "#4000ff", "rim": "#7c39ff", "bone": "#f4ffcb", "dust": "#b7ff1c"}
KNOBS = {"aperture": Knob(1., .55, 1.36), "focus": Knob(1., .35, 1.8)}
PADS = {"negative": Pad("toggle","uv"), "split beam": Pad("hold","bone")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # The bulb sits just in front of the corner. Cache unit rays through
    # the truss so a moving cone is only a dot product and a cutoff.
    lamps = []
    for sx,sy in ((-1,1),(1,1),(1,-1),(-1,-1)):
        a,b,d = 1-sx*x,1-sy*y,1.36-z
        length = np.sqrt(a*a+b*b+d*d)
        lamps.append((a/length,b/length,d/length,length))
    flat = np.where(abs(x)<abs(z),x,z)
    along = np.where(cube.posts,y,flat)
    front = z>.78
    rim = (abs(x)>.964).astype(int)+(abs(y)>.964)+(abs(z)>.964)
    ribs = (rim==2) | (cube.diagonals & front)
    return dict(hero=Hero("lead",297,498),score=Score(), lamps=lamps, ribs=ribs,
                front=front, strength=np.clip(.65+.44*z,.18,1), along=along,
                floor=cube.rails & (y<0), ceiling=cube.rails & (y>0),
                dust=cube.rng.random(cube.n).astype(np.float32),
                time=0., kick=9., clap=9., note=9., tilt=0., aim=0., step=0,
                low=0., first=0, exposure=0, wheel=0., last=-1, notch=0.)


def cone(lamp,angle,width):
    a,b,d,length = lamp
    # Aim down either adjoining wall, cutting across the front on the way.
    ca,sa = np.cos(angle),np.sin(angle)
    dz = .26+.09*np.sin(angle*2)
    dot = (a*ca+b*sa+d*dz)/np.sqrt(1+dz*dz)
    return dot-np.cos(width)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",297,498),time=0.,kick=9.,clap=9.,note=9.,tilt=0.,aim=0.,
                 step=0,low=0.,first=0,exposure=0,wheel=0.,last=-1,notch=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    if s.drop:
        exposure = s.drops
        if f.track and f.track.phrases:
            ps = f.track.phrases
            exposure = max(exposure,sum(p.kind=="chorus" and (j==0 or ps[j-1].kind!="chorus")
                                        for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.25*s.span))
        v.update(first=e.beats,exposure=exposure,step=0,aim=0.,tilt=0.,wheel=0.)
    n = e.beats-v["first"]
    act = (s.scene+v["exposure"])%4
    sign = 1 if n//8%2 else -1
    lamp = (v["exposure"]+n//16)%4
    big = float(np.clip((11-s.since)/3,0,1))
    drive = max(big,s.drive)
    positive = (s.storm>.59 and s.drops>0) ^ f.pad["negative"].active
    if h.note:
        v["step"] += sign
        v["note"] = 0.
        v["aim"] = .46*(h.pitch-.42)+.19*np.sin(v["step"]*2.4)
    v["tilt"] += (v["aim"]-v["tilt"])*(1-np.exp(-b/.10))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    attack = np.exp(-v["note"]/.36)
    low,k,snap = v["low"],v["kick"],v["clap"]
    # Between the kicks, quantise the iris teeth to the bass actually there.
    phase = f.audio.beat if f.audio.beat_confidence>.4 else k%1
    slot = int(4*phase)
    if slot!=v["last"]:
        if slot and low>.24:
            v["notch"] += sign*(.12+.24*low)*drive
        v["last"] = slot
    v["wheel"] += (v["notch"]-v["wheel"])*(1-np.exp(-b/.095))
    t = v["time"]
    sweep = (.32,.48,.41,.52)[act]*np.sin(np.pi*t/(8 if act<2 else 4))
    angle = .785+sign*sweep+v["tilt"]*f.knob["focus"]
    if big:
        angle = angle*(1-big)+(.785+.39*np.sin(s.since*np.pi/4)+v["tilt"]*.5)*big
    width = (.234+.068*drive+.103*low+.105*big)*f.knob["aperture"]
    if not positive:
        width *= 1.23
    if s.togo<8:
        width *= .38+.62*s.togo/8
    lens = v["lamps"][lamp]
    cut = cone(lens,angle,width)
    split = f.pad["split beam"].held or (positive and (v["exposure"]%2==0 or act==3))
    if split:
        second = cone(v["lamps"][(lamp+2)%4],1.57-angle,width*.74)
        overlap = (second>0)&(cut>0)
        cut = np.maximum(cut,second)
    beam = cut>0
    edge = np.clip(1-abs(cut)/(.019+.019*attack),0,1)
    front,u,depth = v["front"],v["along"],v["strength"]
    # Blade traverses the cone in a beat. Kick strikes the lamp housing;
    # its shadow follows just behind the bright lip.
    r = lens[3]
    shutter = 3.8*k+.42-r
    blade = (abs(shutter)<.33)*max(0.,1-k)*drive
    grille = u*(3 if act in (0,2) else 4.5)+v["wheel"]
    teeth = abs(grille-np.rint(grille))<.105+.083*low
    dust = (v["dust"]>.84)*(.5+.5*np.sin(44*v["dust"]+4*t+u*6))
    if positive:
        ink = beam*(.72+.27*low+.32*big)*(1-.74*((shutter>.33)&(shutter<.8)))
        # A wider opening on the first eight beats exposes solid enamel.
        # Take the violet out from under each tooth so it stays yellow-green.
        ink *= 1-.76*teeth
        enamel = beam*teeth*(.34+.53*e.crack+.51*big)
        if split:
            enamel += overlap*.42
        powder = dust*beam*(.65+.61*e.air)
    else:
        # Only the outside chord catches the bone light. In the breakdown
        # it breaks into a dashed outline, still missing wherever the lamp looks.
        enamel = (~beam)*v["ribs"]*(.25+.105*drive)*np.where(front,1.,.36)
        ink = (~beam)*teeth*drive*.34*front*v["ribs"]
        powder = dust*(~beam)*.115
    # Snare opens the jaws across the front. Hats pick out single specks
    # in the lintel and the sub slides the rack below the beam.
    jaw = (abs(u)<.18+min(1.,2.65*snap))*teeth*max(0.,1-snap*1.38)
    found = beam if positive else ~beam
    enamel += found*jaw*(v["ceiling"] | v["floor"])*drive*.62
    hat = max(0.,1-abs(phase-.5)*5)*e.air
    powder += found*v["ceiling"]*(v["dust"]>.73)*hat
    ink += found*v["floor"]*teeth*(.18+.62*low)*drive
    lip = edge*(.92+.65*attack)+blade*found*(.60+.26*beam)
    # Keep a clear sight of the lens when the target swings into the sides.
    barrel = (r<.48+.095*h.level+.094*attack)
    ink += barrel*(.60+.4*e.thump)
    enamel += barrel*attack*v["ribs"]*.78
    gain = depth*np.where(front,1.,.72 if positive else .77)*min(1.,.22+3*f.energy)*s.light*(.22+.78*np.clip(s.togo/9,0,1))
    gain *= (.88 if not positive else 1.+.21*big)
    tooth = c["dust"] if positive else c["bone"]
    for j in range(3):
        rgb[:,j] += (c["uv"][j]*ink + tooth[j]*enamel +
                     c["rim"][j]*lip + c["dust"][j]*powder)*gain
