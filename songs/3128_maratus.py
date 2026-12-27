"""A peacock spider on the foot rail. Two steps left, two right, then freeze.
Each bass bark hoists one white glove. The snare flicks the other out past it.
At the drop the whole back flips up into a barred enamel fan that shakes from
the hips. The next display splits it into independent wings. Eight eyes watch
from above, then come forward over the dancer's head."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "PLAISIR PLAISIR", "artist": "Phace/Affe Maria", "bpm": 172.0, "seconds": 260}
SWATCHES = {"fur": "#d57935", "tip": "#fff5db", "blue": "#045aff", "rim": "#12cffc",
            "red": "#ff190d", "zest": "#ff8200"}
KNOBS = {"strut": Knob(1,.25,1.55), "plumes": Knob(1,.55,1.45)}
PADS = {"salute": Pad("fire","tip"), "display": Pad("hold","blue")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    face = (z>.76)
    # Distance round the upper arch from the crown to either foot.
    arc = np.where(g.post, 1.84-y, np.abs(x))
    arc = np.where(g.corner & (y>0), .89+.5*(np.abs(x)-y), arc)
    return dict(score=Score(), hero=Hero("bass",55,255), g=g, x=x,y=y,z=z,
                arch=np.flatnonzero(face & (g.post | (y>0))),
                feet=np.flatnonzero(face & ~g.post & (y<0)),
                arms=np.flatnonzero(g.post & face), arc=arc, side=np.sign(x),
                legs=np.flatnonzero(cube.rails & (np.abs(x)>np.abs(z))),
                watch=np.flatnonzero(cube.rails & (y>0) & (np.abs(x)<np.abs(z))),
                hind=np.flatnonzero((z<-.76) & (g.post | g.corner)),
                guard=(g.lane>.45), time=0., n=0, step=0, display=0, hip=0., kick=9., slap=9.,
                flag=9., hand=1, shimmy=0., rise=.5, bass=0.)


def ink(rgb,i,col,amount):
    k = np.flatnonzero(amount>.01)
    rgb[i[k]] += col*amount[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,255), time=0., n=0, step=0, display=0, hip=0., kick=9., slap=9.,
                 flag=9., hand=1, shimmy=0., rise=.5, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    if s.drop:
        v.update(step=0, n=0, display=s.drops)
        if f.track and f.track.phrase:
            v["display"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    elif e.beat:
        v["n"] += 1
    if e.kick or s.drop:
        v["step"] += 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["flag"] += dt
    if h.note or f.pad["salute"].pressed or s.drop:
        v.update(flag=0.,hand=-v["hand"],rise=1. if f.pad["salute"].pressed else h.pitch)
    n,k,t = v["n"],v["kick"],v["time"]
    left = 1-2*(n//8%2)
    show = v["display"]
    twin = (show%2==0) ^ bool(n//16%2)
    act = (s.scene+show)%3
    land = min(1.,max(0.,(12-s.since)/3))
    go = max(land,s.drive)
    fan = max(land, float(f.pad["display"].held), min(1.,s.storm*1.3) if s.drops and s.calm<4 else 0.)
    v["bass"] += (max(h.level,e.rumble)-v["bass"])*(1-np.exp(-dt/.16))
    bass = v["bass"]
    move = v["step"] if go>.4 else n//2
    hip = (.46,0.,-.46,-.46,0.,.46,.46,.46)[move%8]*left
    v["hip"] += (hip-v["hip"])*(1-np.exp(-dt/.11))
    v["shimmy"] += ((1-2*(v["step"]%2))*.29*np.exp(-k/.57)-v["shimmy"])*(1-np.exp(-dt/.085))
    shake = v["shimmy"]*f.knob["strut"]
    x,y,z = v["x"],v["y"],v["z"]
    # Soft bristles, two palps. The kick throws the palps apart.
    i = v["feet"]
    d = np.abs(x[i]-v["hip"]*(1-.58*fan)-shake*.32)
    fluff = .115+.084*bass+.036*go
    ink(rgb,i,c["fur"], (d<fluff+.055*v["g"].grain[i])*(.43+.48*v["g"].grain[i]))
    ink(rgb,i,c["zest"], (np.abs(d-fluff-.105-.23*e.thump)<.062)*(.42+.58*go))
    ink(rgb,i,c["tip"], (d<.06)*(.38+.52*h.level))
    # Three pairs of bent legs meet the depth rails. Knees alternate on the break.
    i = v["legs"]
    joint = z[i]+.34*np.sign(x[i]*y[i])*shake+.13*np.sin(1.5*t+3*y[i])
    a = joint*1.5+.24*np.sign(y[i])*left
    dist = np.abs(a-np.rint(a))
    flex = .065+.088*bass+.04*e.thump
    ink(rgb,i,c["blue"] if fan>.5 else c["fur"], (dist<flex)*(.17+.52*go+.2*land)*(z[i]>-.13-.89*go))
    ink(rgb,i,c["tip"], (dist<.055)*min(1.,2*e.air)*(.28+.55*go))
    # Back pair snaps out like a folding rule.
    i = v["hind"]
    r = np.abs(y[i]-.18*left*np.sign(x[i]))
    ink(rgb,i,c["red"] if fan>.3 else c["fur"], (np.abs(r-.67+.54*e.crack)<.10+.10*bass)*go*.74)
    # The fan is hinged at the foot. Break its outline into broad blue
    # feathers and short red bars, leaving a black slot between each pair.
    i = v["arch"]
    side = v["side"][i]
    arc = v["arc"][i]
    if fan<.1 and n//8%2:
        # The female answers from the canopy with a second pair of feelers.
        reach = .24+.41*h.level+.23*e.crack*side*left
        ink(rgb,i,c["fur"],(arc<reach)*.55)
        ink(rgb,i,c["tip"],(np.abs(arc-reach)<.055)*.84)
    if fan>.02:
        reach = 2.46+.38*bass
        if s.since<1:
            reach = 1.45+1.28*(1-(1-s.since)**4)
        roll = shake*(1 if twin else side)+.18*np.sin(t*2.4+side*act)
        u = (arc+roll)*(.99,1.35,1.66)[act] + (.42*side if twin else 0.)
        u -= np.floor(u)
        open_ = (arc<reach)*fan*f.knob["plumes"]
        ink(rgb,i,c["blue"], (u<.43+.13*bass)*open_*(.79+.21*e.thump))
        ink(rgb,i,c["rim"], (u<.085)*open_*(.45+.55*h.level))
        ink(rgb,i,c["red"], ((u>.61)&(u<.92))*open_)
        ink(rgb,i,c["zest"], ((u>.79)&(u<.92))*open_*.92)
    # Eight dark pupils in bronze rims. On later drops they move to the near beam.
    i = v["watch"]
    near = show>=2 and fan>.5 and (n//16%2==0 if show%2==0 else n//8%2==1)
    row = ((z[i]>0)==near)
    pupil = np.abs((x[i]*4.75+.12*np.sin(t)+.5)%1-.5)
    eyes = row*(pupil>.24+.09*e.crack)
    if near:
        rgb[i] *= .025
    ink(rgb,i,c["zest"], eyes*(.30+.55*go))
    ink(rgb,i,c["tip"], eyes*(pupil>.44)*(.31+.64*e.crack))
    rgb *= s.light*(.34+.66*min(1.,max(0.,s.togo/8)))*(.81+.19*land)
    # The gloves stay in front of the display. One answers every bass onset.
    i = v["arms"]
    match = v["side"][i]==v["hand"]
    leap = np.exp(-v["flag"]/.66)
    flick = np.exp(-v["slap"]/.37)
    high = np.where(match, .27+.35*v["rise"]+.24*leap, -.15+.76*flick)
    high += .1*np.sin(t*1.2)+shake*v["side"][i]*.48
    delta = high-y[i]
    stem = (delta>.14)&(delta<.78+.46*bass)&(v["guard"][i] | (fan<.3))
    ink(rgb,i,c["fur"],stem*(.13+.47*(1-fan))*s.hero_light)
    cap = np.abs(delta)<.092+np.where(match,.19*leap,.18*flick)
    rgb[i] *= (1-.9*(np.abs(delta)<.18+np.where(match,.19*leap,.18*flick)))[:,None]
    ink(rgb,i,c["tip"],cap*(.57+np.where(match,.65*leap,.67*flick))*s.hero_light)
    rgb *= .18+.82*min(1.,3*f.energy)
