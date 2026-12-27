"""Dawn seen from low orbit above a serrated crater. Through the notches between
indigo bluffs little pearls escape, one per note, above a chain of amber towns.
Bass rolls the ridge under us, kicks lift the valley lights and the snare
cuts long shafts through the high ground. At sunrise every notch pours gold.
The cliffs become black teeth in a fan of light, then we bank over the far rim."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Dawn", "artist": "Culprate", "bpm": 172.0, "seconds": 249}
SWATCHES = {"rock": "#3925db", "rim": "#478bff", "town": "#ff540d",
            "sun": "#ff982a", "pearl": "#fff4c9"}
KNOBS = {"bank": Knob(1, 0, 1.8), "rays": Knob(1, .4, 1.6)}
PADS = {"sunrise": Pad("fire", "sun"), "eclipse": Pad("hold", "rock")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # One arc continuous from the foot of the left pillar over to the right.
    sky = np.flatnonzero((z>.74) & (y>-.86))
    u = np.where(np.abs(x)>y, np.sign(x)*(2-y), x)
    ground = np.flatnonzero(y<-.79)
    side = np.flatnonzero((np.abs(z)<.75) & (y>.76))
    far = np.flatnonzero((z<-.76) & (y>-.79))
    q = np.where(np.abs(x)>np.abs(z), np.sign(x)*(2-z),np.where(z>0,x,4-x))
    return dict(score=Score(), hero=Hero("lead",310,770), sky=sky, u=u[sky],
                lane=g.lane[sky].astype(np.float32), ground=ground, q=q[ground],
                grain=g.grain[ground], side=side, depth=z[side], sign=np.sign(x[side]),
                far=far, back=u[far], stars=g.grain[far], time=0., roll=0.,
                kick=5., snap=5., dawn=99., flashes=[], n=0, low=0., hand=1)


def ink(rgb, i, hue, a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += hue*a[j,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,770), flashes=[], dawn=99., kick=5., snap=5., low=0., roll=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["dawn"] = 0. if s.drop or f.pad["sunrise"].pressed else v["dawn"]+dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["hand"] *= -1
    t,k,a,r = v["time"],v["kick"],v["snap"],v["dawn"]
    opening = max(0.,min(1.,(12-r)/3))
    go = max(s.drive, opening)
    day = 0. if f.pad["eclipse"].held else max(opening, .79*s.storm if s.drops else 0.)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.15))
    low = v["low"]
    act = (s.scene+s.drops)%4
    flip = -1 if e.beats//16%2 else 1
    v["roll"] += dt*(.034 + go*(.055+.32*low))*flip*f.knob["bank"]
    roll = v["roll"]
    # Lights seen through breaks in the crater floor, surging out from ground zero.
    i,q = v["ground"],v["q"]
    dist = np.abs(q-.37*np.sin(t*.43))
    avenue = np.sin(8*q+roll*2)+.52*np.cos(q*18-roll)
    towns = (avenue>.27)*(v["grain"]<.34+.29*low)
    ink(rgb,i,c["town"],towns*(.36+.36*go)*(1-.72*day))
    blast = np.abs(dist-(.1+3.75*k))
    ink(rgb,i,c["sun"], np.clip((.61-blast)*6,0,1)*(.24+.69*go)*max(0.,1-k*.71))
    # Far ridge in deep shadow. The fracture lit by the snare travels away from us.
    i,u = v["far"],v["back"]
    ridge = np.cos(4*u-2*roll)+.45*np.sin(10*u+roll)
    ink(rgb,i,c["rock"], (ridge>.86)*(.12+.33*go)*(u*flip<.85))
    ink(rgb,i,c["pearl"], (v["stars"]>.978)*(.35+.25*np.sin(11*u+t))*(1-day))
    i,z = v["side"],v["depth"]
    shear = .67-1.95*a+v["sign"]*v["hand"]*.24
    ink(rgb,i,c["rim"], (np.abs(z-shear)<.40)*(.35+.55*go)*max(0.,1.22-a))
    ink(rgb,i,c["sun"], (np.abs(z-.5*np.cos(t*.55+v["sign"]))<.24)*day)
    # The foreground silhouette. One bank of rock or its mirror on alternate phrases.
    i,u = v["sky"],v["u"]
    step = (1.03,.78,1.27,.88)[act]
    mirror = (e.beats//8)%2 or opening>0
    w = np.abs(u) if mirror else u
    phase = (w-roll)*step+.072*v["lane"]
    d = np.abs(phase-np.rint(phase))
    width = .086+.084*low+.05*go
    cliff = np.clip((width-d)*32,0,1)
    lip = np.clip((.049-np.abs(width-d))*36,0,1)
    # An accelerating turn into the sun. Invert the cliffs to throw black shadows.
    split = np.abs(u)-min(3.,.36+r*1.3)
    ray = np.clip((.25+.095*opening-np.abs(.5-d))*20,0,1)
    ink(rgb,i,c["rock"],cliff*(.48+.37*go)*(1-day))
    ink(rgb,i,c["rim"],lip*(.29+.43*go)*(1-day))
    ink(rgb,i,c["sun"],ray*day*(.78+.23*low)*f.knob["rays"])
    ink(rgb,i,c["pearl"], (d>.422)*day*.76)
    if r<2.4:
        ink(rgb,i,c["pearl"],np.clip((.46-np.abs(split))*9,0,1)*min(1.,2.4-r))
    # Shafts race down one shoulder then the other, bifurcating after sunrise.
    cut = np.abs((np.abs(u) if act in (1,3) else u*v["hand"])-3.35*a)
    ink(rgb,i,c["rim"] if day<.4 else c["sun"],np.clip((.57-cut)*7,0,1)*go*max(0.,1.25-a))
    build = .15+.85*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.23*h.shine)
    # Hold a bright disc in the newest notch. Old pearls stretch away from it.
    if h.note or s.drop or f.pad["sunrise"].pressed:
        v["n"] += 1
        at = (1 if v["n"]%2 else -1)*(.24+2.16*(1-h.pitch))
        notch = (np.floor(((abs(at) if mirror else at)-roll)*step)+.5)/step+roll
        if mirror:
            notch *= np.sign(at)
        v["flashes"] = v["flashes"][-4:]+[[float(np.clip(notch,-2.52,2.52)),0.]]
    for p in v["flashes"]:
        last = p is v["flashes"][-1]
        if not (last and h.on):
            p[1] += dt
        age = p[1]
        strength = np.exp(-age/1.18)*s.hero_light*build**.5
        gap = np.abs(u-p[0]+np.sign(p[0])*.33*age)
        if last and age<1.2:
            j = i[gap<.53]
            rgb[j] *= 1-.92*(1-age/1.2)
        ink(rgb,i,c["town"],np.clip((.36+.08*h.level-gap)*10,0,1)*strength)
        ink(rgb,i,c["pearl"],np.clip((.16+.09*h.level-gap)*19,0,1)*strength**1.45)
    v["flashes"] = [p for p in v["flashes"] if p[1]<3.]
    rgb *= min(1.,.23+3*f.energy)
