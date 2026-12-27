"""Strangers take turns at the peephole. The piano shuffles a queue down a crooked
violet hallway. Two staring eyes press against the glass, ears bulge out to the
sides and the voice opens a crooked, gold-toothed grin. A snare makes one eye wink.
The chorus reverses the lens. A single rainy blue eye stares back at the crowd,
looking for the singer. On its return the pupil splits and the two eyes look away."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "People Are Strange", "artist": "The Doors, Strange Days", "bpm": 119.75, "seconds": 132}
SWATCHES = {"brass": "#ec9c0b", "hall": "#8561bc", "ivory": "#ffe7a3",
            "rain": "#0b67ff", "glass": "#96edff"}
KNOBS = {"bulge": Knob(1,.55,1.5), "stride": Knob(1,.3,2.)}
PADS = {"wink": Pad("fire","ivory"), "reverse lens": Pad("toggle","rain")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    return dict(score=Score(fade=False), voice=Hero("voice",330,825), piano=Hero("stab",810,1820),
                x=x, y=y, z=z, beam=np.flatnonzero(cube.rails & (z>.80)),
                sides=np.flatnonzero(cube.posts), hall=np.flatnonzero(cube.rails & (abs(x)>.80)),
                trim=np.flatnonzero(cube.corners), cross=cube.diagonals,
                clock=0., foot=0., queue=0., wink=9., side=1, mouth=9., gaze=0., aim=0.,
                heel=9., notes=0, walk=0., swell=0., turn=0.)


def band(d,w):
    return np.clip((w-abs(d))*40+.5,0,1)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        k, light = i[j], a[j].astype(np.float32)
        for ch in range(3):
            rgb[k,ch] += tone[ch]*light


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(foot=0., queue=0., wink=9., mouth=9., heel=9., gaze=0., aim=0.,
                 notes=0, walk=0., turn=0., swell=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    piano = v["piano"].hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    t = v["clock"]
    if piano.note:
        v["foot"] += .26*f.knob["stride"]
    v["queue"] += (v["foot"]-v["queue"])*(1-np.exp(-b/.23))
    if h.note:
        v["notes"] += 1
        v["aim"] = np.clip((h.pitch-.5)*.74+(.14 if v["notes"]%2 else -.14),-.5,.5)
    v["mouth"] = 0. if h.note else v["mouth"]+b
    v["heel"] = 0. if e.kick else v["heel"]+b
    v["wink"] += b
    if f.pad["wink"].pressed or (e.snap and v["wink"]>.75):
        v["side"] *= -1
        v["wink"] = 0.
    if s.drop:
        v["turn"] = 1.
        v["aim"] = 0.
        v["gaze"] = 0.
    v["turn"] *= np.exp(-b/2.4)
    v["gaze"] += (v["aim"]-v["gaze"])*(1-np.exp(-b/.12))
    v["swell"] += (e.rumble-v["swell"])*(1-np.exp(-b/.22))
    bass = v["swell"]
    sing = max(h.level,np.exp(-v["mouth"]/.45))
    kick = max(0.,1-v["heel"]*1.25)
    wink = max(0.,1-abs(v["wink"]-.15)*3.6)
    life = min(1.,.24+3*f.energy)
    go = max(s.drive, min(1.,1.6*f.energy))
    second = s.drops>1
    eye = (s.since < 12 or (s.drops and s.storm>.72 and s.calm<5)) != f.pad["reverse lens"].active
    # Each visitor leans in and backs away. Change faces while out of focus.
    v["walk"] += b*(.044+.038*go)+.075*(piano.note)
    person = int(v["walk"])%4
    near = np.sin(np.pi*v["walk"])**2
    lean = (.15,-.12,.04,-.05)[person]*near
    size = f.knob["bulge"]*(.62*near+.38*bass)
    iris = v["gaze"]+.15*np.sin(.82*t)*(1-v["turn"])
    turn = v["turn"]
    dim = .28+.72*min(1.,s.togo/8)
    x,y,z = v["x"],v["y"],v["z"]

    # Receding doorways on the depth rails. Unequal steps between pairs
    # of shoes, then the little bright heads looking in through the glass.
    i = v["hall"]
    q = z[i]+.18*x[i]*y[i]+.23*z[i]**2
    step = q*1.68-v["queue"]-.12*kick*np.sign(x[i])
    d = step-np.rint(step)
    gate = band(d,.076+.041*bass)
    paint(rgb,i,c["rain" if eye else "hall"],gate*(.23+.43*go+.25*kick))
    feet = band(abs(d)-.22,.034+.014*kick)
    paint(rgb,i,c["ivory" if eye else "brass"],feet*(y[i]<0)*(.32+.55*go))
    paint(rgb,i,c["glass" if eye else "ivory"],band(d,.045)*(y[i]>0)*(.23+.62*piano.level))

    i = v["sides"]
    u = y[i]
    front = z[i]>0
    side = np.sign(x[i])
    if not eye:
        # Ears, a double curl on each side at different heights.
        high = .12+.21*np.sin(.74*t)+lean*side
        curve = abs(u-high-.15*kick)
        rim = .17+.32*size
        paint(rgb,i,c["brass"],band(curve-rim,.06+.04*go)*front*(.6+.35*kick))
        paint(rgb,i,c["hall"],band(curve,.35*rim)*front*(.44+.4*bass))
        # The snare pulls a curl away and round the back.
        lift = u+.58-1.55*min(1.,v["wink"])
        paint(rgb,i,c["ivory"],band(lift,.17)*max(0.,1-v["wink"])*go*(side==v["side"]))
        paint(rgb,i,c["hall"],band(abs(u+.22*side)-.56*near,.085+.062*bass)*(~front)*go*.54*(x[i]*v["side"]<0))
    else:
        # The far sides of the iris. A kick dilates the pupil and
        # the blue outer ring ripples away down the posts.
        r = abs(u-.48*iris*side)
        wave = abs(r-(.12+.83*(1-kick)))
        lid = band(r-.51,.102+.062*bass)
        paint(rgb,i,c["rain"],(lid+band(wave,.14)*kick)*np.where(front,1.,.39)*(front | (side==v["side"])))
        paint(rgb,i,c["glass"],band(r-.51,.046+.06*turn)*front*.94)
        paint(rgb,i,c["rain"],band(r,.08+.19*turn)*front*(.54+.4*sing))

    i = v["trim"]
    facing = z[i]>0
    left = x[i]*v["side"]>0
    if eye:
        paint(rgb,i,c["rain"],(facing & ~v["cross"][i])*(.48+.35*bass+.35*turn))
        paint(rgb,i,c["glass"],v["cross"][i]*facing*(.34+.58*wink))
    else:
        brow = facing & (y[i]>0)
        paint(rgb,i,c["hall"],v["cross"][i]*(.35+.44*go)*facing*(y[i]<0))
        paint(rgb,i,c["brass"],brow*np.where(near>.55,~v["cross"][i],v["cross"][i])*(.22+.57*near)*np.where(left,1-wink,1))
        paint(rgb,i,c["brass"],(y[i]<0)*facing*v["cross"][i]*kick)
    rgb *= dim*s.light*(1-.2*sing)

    # The front rail carries the expression. Cut real holes for the pupils.
    i = v["beam"]
    top = y[i]>0
    u = x[i]
    if not eye:
        centre = lean + .10*iris
        a = abs(u-centre)-(.37+.11*near)
        width = .167+.127*size
        shut = np.where(u*v["side"]>0,1-.94*wink,1)
        pupil = a-.13*iris*np.sign(u-centre)
        sclera = band(a,width*shut)*(1-band(pupil,.064+.047*bass))
        paint(rgb,i,c["ivory"],top*sclera*(.53+.38*sing))
        paint(rgb,i,c["brass"],top*band(u-centre,.06+.09*size)*(.63+.35*bass))
        smile = abs(u+lean-.11*iris)
        lip = .12+.24*size+.29*sing
        teeth = np.cos((19,32,13,26)[person]*(u+lean)+person) > -.35
        paint(rgb,i,c["brass"],(~top)*band(smile,lip)*(.42+.54*sing)*teeth)
        paint(rgb,i,c["ivory"],(~top)*band(smile-lip,.068+.05*sing)*(.5+.5*sing))
    else:
        a = abs(u-iris) if not second else abs(abs(u)-.39-.42*iris)
        scale = 1. if not second else .56
        p = (.13+.10*bass+.12*kick)*scale
        ring = band(a,(.49+.14*turn)*scale)*(1-band(a,p))
        paint(rgb,i,c["rain"],ring*(1+.33*turn))
        paint(rgb,i,c["glass"],band(a-p-.055*scale,.066*scale)*(.71+.44*sing))
        paint(rgb,i,c["glass"],band(a-.59*scale,.085*scale)*(.62+.36*turn))
        paint(rgb,i,c["ivory"],top*band(u-iris+.08,.048)*sing)
    rgb[i] *= s.hero_light*(.54+.46*dim)
    rgb *= life
