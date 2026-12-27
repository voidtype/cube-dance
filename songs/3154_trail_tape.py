"""The torch keeps finding the same pink trail tape, tied at knee height.
The lead flicks its loose ends up, the bass bends the trunks, and every snare
catches the branches overhead. On the drop they all have the same knot.
The tapes whip over the crown and the second run brings them back upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Been Here Before", "artist": "Skepsis", "bpm": 174.01, "seconds": 170}
SWATCHES = {"fern":"#008652", "torch":"#b7ffae", "tape":"#ff006c", "fold":"#ffadd2"}
KNOBS = {"wind": Knob(1.,.25,1.8), "focus": Knob(1.,.55,1.65)}
PADS = {"snag": Pad("fire","fold"), "lost": Pad("hold","tape")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unfold each U from the root, up the post then along the canopy.
    # Two sides of the same post take different lengths of loose tape.
    across = np.abs(x)<np.abs(z)
    crown = cube.rails & (y>0) & across
    tree = np.flatnonzero(cube.posts | cube.corners | crown)
    u = np.where(crown, 2.0-np.abs(x), y)[tree]
    side = np.sign(x[tree])
    split = np.where(np.abs(z[tree])>.92,1.,-1.).astype(np.float32)
    floor = np.flatnonzero(cube.rails & (y<0))
    branch = np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(), lead=Hero("lead",360,1130), tree=tree, u=u, side=side,
                split=split, front=z[tree]>0, floor=floor, branch=branch, x=x, z=z,
                path=np.where(across,x,z), seam=cube.diagonals[tree],
                t=0., wind=0., walk=0., step=9., snap=9., tug=9., start=0,
                pitch=.5, here=1, count=0, return_in=0, caught=0., lamp=0.)


def add(rgb,i,colour,a):
    m = np.flatnonzero(a>.01)
    if not m.size:
        return
    j,w = i[m],a[m].astype(np.float32)
    for k in range(3):
        rgb[j,k] += w*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",360,1130),step=9.,snap=9.,tug=9.,caught=0.,
                 start=0,here=1,count=0,return_in=0,walk=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    song = f.track
    phrase = song.phrase.kind if song and song.phrase else ""
    home = phrase=="outro"
    lost = f.pad["lost"].held
    surge = min(1.,max(0.,(12-s.since)/4))
    loud = max(surge,s.drive)
    many = max(surge,float(lost),loud*float(home or s.storm>.65))
    hush = max(0.,min(1.,(8-s.togo)/8))
    if s.drop:
        v.update(start=e.beats,here=1,walk=0.,wind=0.,caught=1.)
    t = v["t"] = v["t"]+b
    n = e.beats-v["start"]
    act = (n//32+int(home)*2+s.drops//2)%4
    if e.beat:
        # Walk the same trail in successively shorter loops.
        v["return_in"] -= 1
        if v["return_in"]<=0:
            v["return_in"] = (16,12,8,4)[min(3,v["count"])] if s.togo>16 else 2
            v["count"] = (v["count"]+1)%5
            v["here"] *= -1
            v["caught"] = 1.
    v["caught"] *= np.exp(-b/3.1)
    v["step"] = 0. if e.kick or s.drop else v["step"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["tug"] += b
    if h.note or f.pad["snag"].pressed or s.drop:
        v.update(tug=0.,pitch=1. if f.pad["snag"].pressed else h.pitch)
    tug = np.exp(-v["tug"]/.57)
    bass = min(1.,e.rumble)
    v["wind"] += b*(.65+1.7*loud+e.air)*f.knob["wind"]
    v["walk"] += b*(.085+.23*loud+.20*e.thump)*(1-.76*hush)
    w,walk = v["wind"],v["walk"]
    sweep = np.sin(walk*1.8+.45*np.sin(t*.53))
    v["lamp"] += (sweep-v["lamp"])*(1-np.exp(-b/.36))
    lamp = v["lamp"]
    here = v["here"]
    live = min(1.,.16+3.8*f.energy)

    # A moving cone cuts black silhouettes out of the forest. A low hit
    # throws the cone out from the centre of the path to both feet.
    i = v["floor"]
    x,z = v["x"][i],v["z"][i]
    path = v["path"][i]
    root = (1-np.abs(x))*.5+z*.5
    beam = np.clip((.57*f.knob["focus"]-np.abs(x-.82*lamp+.24*z))*5,0,1)
    shadow = np.sin(path*9+walk*6+1.9*z)>.61-.25*bass
    add(rgb,i,c["fern"],shadow*(.41+.5*bass)*(.23+.77*loud)*(.65+.55*beam))
    add(rgb,i,c["torch"],shadow*beam*(.25+.23*bass)*(z>.35))
    stride = np.clip((.23-np.abs(root-1+1.88*v["step"]))*10,0,1)
    add(rgb,i,c["torch"],stride*loud*.53*(z>-.3))
    # Thin leaves tilt together on the hats. Snare cleaves an opening.
    i = v["branch"]
    path,z = v["path"][i],v["z"][i]
    blade = np.sin(path*(12 if n//8%2 else 7)+3*z+2*walk)>.61
    cut = np.abs(path-here*(1-2.7*v["snap"]))
    add(rgb,i,c["fern"],blade*(.32+.75*e.air)*(.26+.74*loud)*(z>-.39))
    add(rgb,i,c["torch"],(cut<.23)*(z>-.51)*(.20+.48*loud)*np.clip(1.3-v["snap"],0,1))
    if many>.1:
        # The trail doubles back past the sides with the snare.
        flutter = np.abs(z-.94+2.1*v["snap"])
        add(rgb,i,c["tape"],(flutter<.26)*(np.abs(v["x"][i])>.78)*many)

    i,u,side,front = v["tree"],v["u"],v["side"],v["front"]
    grain = u+.13*np.sin(4*u+side*1.7+walk*3)*bass
    trunks = np.cos(6*grain+side*2+walk*4+1.6*front)
    rim = np.clip((.37+.19*bass-np.abs(trunks))*6,0,1)
    find = np.clip(1.2-np.abs(.78*side-lamp)*.81,0,1)
    height = -.27+.55*np.sin(walk*2.1+side)
    spill = np.clip((.56*f.knob["focus"]-np.abs(grain-height))*6,0,1)
    glow = (.26+.74*loud)*np.where(front,1.,.24)
    add(rgb,i,c["fern"],rim*glow*(.52+.58*bass)*(u<.98))
    add(rgb,i,c["torch"],front*spill*rim*find*(.38+.35*loud)*(u<1))
    # A kick rocks the entire tree from the roots, a snap shakes the crown.
    heel = np.abs(u+.95-1.4*v["step"])
    add(rgb,i,c["fern"],(heel<.20)*loud*(front|(side==here))*np.clip(1.45-v["step"],0,1)*1.55)
    add(rgb,i,c["torch"],(u>.78)*(u<1.15)*v["seam"]*e.crack*loud)
    rgb *= s.light*(1-.8*hush)*(1-.28*tug)

    # One double wrap with a pale fold, then a pair of loose, forked ends.
    # All four knots line up on impact before the gust lifts them apart.
    tagged = front & (side==here)
    wind = np.sin(w+side+.7*~front)
    phase = (walk*1.7 if s.since>16 else s.since*.25*np.pi)
    swing = np.sin(phase + (0 if act==0 else side*1.4)+(.85*~front))
    knot = -.48 + .09*wind + many*(.52+.67*swing)
    if act==2 or home:
        knot = .1-knot
    if s.since<1:
        knot = -.48+(knot+.48)*s.since
    if s.calm>6 and not many:
        knot = -.48+.03*wind
    pull = (1.3+tug*2.3)*v["tug"]
    snap = min(1.,pull)*np.exp(-v["tug"]/.76)
    direction = np.where(knot>.82,-1.,1.)
    d = (u-knot)*direction
    tail = (.32+.17*v["split"]+.1*wind+.18*many+snap*(.49+.46*v["pitch"]))
    tail *= np.where(front,1.,.68)
    bow = np.abs(d)
    wrap = (bow<.107+.046*many)
    end = (d>.23)&(d<tail)
    lit = np.maximum(tagged*(.63+.38*v["caught"]),many*np.where(front,1.,.77))
    if not many and s.calm<4:
        lit = np.maximum(lit,(~tagged & front)*v["caught"]*.34)
    fold = (bow<.048)|((np.abs(d-tail)<.05)&end)
    tape = lit*(wrap|end)
    ink = np.flatnonzero(tape>.01)
    for channel in range(3):
        rgb[i[ink],channel] *= 1-.96*tape[ink]
    add(rgb,i,c["tape"],tape*(.95+.42*tug+.27*surge)*s.hero_light)
    add(rgb,i,c["fold"],fold*lit*(.21+.49*tug+.15*h.level)*s.hero_light)
    # In the last two bars the light goes out on the path, leaving the
    # original marker at the audience's feet.
    if home and song.elapsed is not None and song.duration:
        out = max(0.,min(1.,(8-(song.duration-song.elapsed)/s.span)/6))
        if out:
            rgb *= 1-out
            add(rgb,i,c["tape"],front*(side>0)*(np.abs(u+.48)<.14)*out)
    rgb *= live*(1-.33*hush)
