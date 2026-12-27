"""Spiral over Norway. A white vent wobbles on the front lintel, spitting a new
curl of frost with each pluck. A turquoise exhaust threads down to black hills.
The kick tugs the plume off centre, bass fattens the spiral and the snare
throws a bright shock through it. At burnout a black disc eats the spiral,
leaving one last turning edge. The second rocket breaks into two opposite spins."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Spiral", "artist": "CloZee", "bpm": 174.0, "seconds": 241}
SWATCHES = {"polar": "#0641ff", "ice": "#20aeff", "vent": "#e4fbff", "gas": "#00ffc2"}
KNOBS = {"winding": Knob(1, .6, 1.65), "nozzle": Knob(1, .3, 1.7)}
PADS = {"burnout": Pad("fire", "ice"), "split": Pad("toggle", "gas")}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # Distance in a tilted sky plane, with the depth of the frame folded into the jet.
    skies = []
    for centre in (-.29, .29):
        u, v = x-centre, .89-y
        r = np.sqrt(u*u + v*v + .48*(1-z)**2)
        angle = np.arctan2(v+.42*(1-z), u)/(2*np.pi)
        skies.append((r, angle, u))
    return dict(score=Score(), hero=Hero("lead", 300, 1050), skies=skies,
                x=x, y=y, z=z, front=z>.71, lane=g.lane.astype(np.float32),
                post=cube.posts, horizon=-.79+.074*np.sin(7*x+3*z)+.04*np.sin(13*z),
                t=0., turn=0., jets=[], snap=9., kick=9., hole=99., side=0, pitch=.5, push=0., bass=0.)


def band(d, w):
    return np.clip((w-np.abs(d))*28+.5, 0, 1)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",300,1050), jets=[], snap=9., kick=9., hole=99., push=0., bass=0.)
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop or f.pad["burnout"].pressed:
        a.update(hole=0., turn=0., jets=[], side=int(s.drops>1 and s.drops%2==0))
    if h.note:
        a["jets"] = a["jets"][-2:]+[(0., h.pitch)]
        a["pitch"], a["push"] = h.pitch, .14
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["snap"] = 0. if e.snap else a["snap"]+dt
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.21))
    a["t"] += dt
    t, age, low = a["t"], a["hole"], a["bass"]
    a["hole"] += dt
    burst = max(0., min(1., (10-age)/2))
    go = max(s.drive, burst)
    act = (s.scene + 2*a["side"])%4
    split = bool(a["side"] or act == 3 and s.storm>.6) ^ f.pad["split"].active
    way = (-1 if f.reverse else 1)*(-1 if act==1 else 1)
    jolt = a["push"]*(1-np.exp(-dt/.12))
    a["push"] -= jolt
    if not f.freeze:
        a["turn"] += way*(jolt+dt*(.046+.094*go+.086*low+.09*burst))
    turn = a["turn"]
    r, theta, u = a["skies"][a["side"]]
    x, y, z, front = a["x"], a["y"], a["z"], a["front"]
    sky = y>a["horizon"]
    face = .36+.64*np.clip((z+1)*.56,0,1)
    wind = min(1., s.togo/8) if s.since>8 else 1.
    depth = (.65+.35*wind)*(.45+.55*go)
    def add(tone, power):
        for i in range(3):
            rgb[:,i] += power*c[tone][i]

    # The exhaust doubles back on the opposite post as the kick hits the hills.
    gap = .88-y
    screw = 1.28*gap+.36*a["lane"]+turn*1.75+.34*np.sign(x)
    cork = band(screw-np.rint(screw), .083+.04*low)
    tail = a["post"] & sky & ((x>0)==bool((e.beats//8+a["side"])%2) if go<.35 else front)
    add("gas", tail*cork*face*(.48+.38*go))
    if a["kick"] < 1.15:
        k = a["kick"]
        wave = band(y-a["horizon"]-1.96*k+.5*np.abs(x)+.3*z, .15+.07*low)
        add("gas", wave*(z>-.42)*face*(.38+.62*go)*(1-.45*k))
    # A spiral with a cut leading edge. Its pitch changes when the rocket turns over.
    phase = r*f.knob["winding"]*(1.18+.25*(act==1)+.16*np.sin(t*.18)) + theta - turn
    if split:
        phase = np.where(x>0, 1.34*r*f.knob["winding"]-theta-turn+.38, phase)
    d = phase-np.rint(phase)
    width = .061+.044*go+.032*low+.086*burst
    reach = min(2.95, 1.18+t*.088) if not s.drops else 2.8
    if s.calm>6:
        reach = 1.33+.37*h.shine+.23*np.sin(t*.24)
    fog = sky*face*(front | (a["lane"]<.46) | (burst>.1))*np.clip((reach-r)*7,0,1)*depth
    plume = band(d,width)*fog
    add("polar", plume*(.72+.32*s.storm))
    add("ice", plume*band(d-width*.51,width*.41)*(.32+.32*go))
    if a["snap"]<1.35:
        shock = band(r-.26-1.95*a["snap"], .12)*sky*face*(z>-.52)
        add("ice", shock*(.28+.5*go))
    rgb *= s.light*(.21+.79*wind)
    # Every new tone flings a thin white curl from the nozzle.
    a["jets"] = [(b+dt,p) for b,p in a["jets"] if b<2.5]
    for b,p in a["jets"]:
        jet = band(r-(.8+.5*p)*b,.083+.021*h.level)*sky*front
        add("vent", jet*(1-b/3)*s.hero_light*.69)
    dot = np.hypot(u-.19*np.cos(6.283*turn), y-.89-.07*np.sin(6.283*turn))
    add("vent", front*band(dot,(.105+.09*h.level)*f.knob["nozzle"])*s.hero_light)
    # Fuel cut. One solid bright lip, scalloped into a rotating last curl.
    if age<10:
        radius = .10+2.03*(min(1.,age/8)**.79)
        rim = r-radius
        rgb *= (1-burst*np.clip(-rim*25,0,1))[:,None]
        arc = band(rim-.16,.21+.12*low)*face*burst
        add("ice", arc*(.75+.35*np.cos(6.283*d)))
        add("vent", arc*band(rim,.067))
        if split:
            twin = a["skies"][0][0]
            add("gas", band(twin-(2.3-radius),.16)*burst*face)
    rgb *= .12+.88*min(1.,3.6*f.energy)
