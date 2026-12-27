"""Compressor. Through the inspection glass, a violet scroll orbits a
fixed one. Lemon gas squeezes into three narrowing pockets. Every rasp
welds a white point onto the moving seal. At the drop the valve lifts
and jets blast out along the pipes. On the return stroke the pipes suck
backwards and the fixed scroll comes loose and counter-rotates."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Compressor", "artist": "Flowidus", "bpm": 174.0, "seconds": 229}
SWATCHES = {"casting": "#4d0fc9", "scroll": "#9a32ff", "gas": "#ffe000", "seal": "#fffacd"}
KNOBS = {"eccentric": Knob(1., .25, 1.65), "pressure": Knob(1., .4, 1.55)}
PADS = {"vent": Pad("fire", "gas"), "reverse": Pad("toggle", "scroll")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    pipe = cube.rails & (np.abs(z)<np.abs(x))
    face = np.flatnonzero(~pipe & (z>0))
    rear = np.flatnonzero(~pipe & (z<0))
    # Unwrap the two annular housings. The slight radial offset between
    # truss rods makes the spiral cross a different point on each one.
    angle = np.arctan2(y,x)/TAU
    radius = np.hypot(x,y)
    rings = []
    for i in (face,rear):
        rings.append((i,angle[i],x[i]/radius[i],y[i]/radius[i],radius[i]-1.04))
    i = np.flatnonzero(pipe)
    return dict(score=Score(), lead=Hero("lead",280,650), bass=Hero("bass",52,218),
                rings=rings, pipes=i, depth=.5+.5*z[i], diagonal=(x[i]*y[i]>0),
                lane=(np.abs(cube.xyz[i])>1.25).sum(axis=1)>=2,
                rotor=0., shaft=0., click=0., start=0, back=False, pitch=.5, note=9.,
                index=0, kick=9., snap=9., vent=99., pressure=.25, cam=0., step=0)


def ink(rgb,idx,tone,power):
    j = np.flatnonzero(power>.012)
    rgb[idx[j]] += tone*power[j,None]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(lead=Hero("lead",280,650), bass=Hero("bass",52,218), rotor=0.,
                 shaft=0., click=0., start=0, back=False, note=9., index=0,
                 kick=9., snap=9., vent=99., pressure=.25, cam=0., step=0)
    h,bass = a["lead"],a["bass"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        back = s.drops%2==0
        if f.track and f.track.phrase and f.track.elapsed is not None:
            back = any(p.kind=="chorus" and p.time<f.track.elapsed-16*s.span for p in f.track.phrases)
        a.update(start=e.beats, back=back, shaft=0., rotor=0., vent=0., index=0, cam=0., click=0.)
    if f.pad["vent"].pressed:
        a["vent"] = 0.
    n = e.beats-a["start"]
    scene, mirror, bank = s.scene%4, n//8%2, n//16%2
    rev = a["back"] ^ f.pad["reverse"].active
    direction = -1 if rev else 1
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    a["note"] += b
    a["vent"] += b
    if e.snap:
        a["step"] += 1
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["note"]>.32) or s.drop:
        a["note"],a["pitch"] = 0.,h.pitch
        a["index"] += direction*(1+int(h.pitch>.62))
    purge = max(0.,min(1.,(10-a["vent"])/2))
    go = max(s.drive,purge)
    load = max(s.storm*go,purge)
    tight = max(0.,1-s.togo/16)
    k, clap = a["kick"], a["snap"]
    rasp = max(np.exp(-a["note"]/.48),.62*h.level)
    # A kick indexes the crank. A separate low growl turns the eccentric
    # back against it. In the build the trapped gas gets almost invisible.
    if e.kick or s.drop:
        a["click"] += direction*(.16 if bank else .09)
    if bass.note:
        a["click"] -= direction*.042*(1+bank)
    a["cam"] += (a["click"]-a["cam"])*(1-np.exp(-b/.135))
    a["pressure"] += (bass.level-a["pressure"])*(1-np.exp(-b/.16))
    pressure = a["pressure"]*f.knob["pressure"]
    a["rotor"] += direction*b*(.026+.063*go+.062*load+.055*tight)
    a["shaft"] += direction*b*(.085+.14*go+.065*pressure)
    orbit = a["rotor"]+a["cam"]
    shaft = a["shaft"]*TAU
    lobes = (3,4,2,3)[scene] if load>.53 else 3
    if rev and load>.6:
        lobes = (4,2,3,5)[scene]
    # Each pipe has a dark collar and two sliding gas slugs. On the
    # snare the vent jumps to the opposite pair across the diagonal.
    i = a["pipes"]
    depth = 1-a["depth"] if rev else a["depth"]
    diag = a["diagonal"] == bool((a["step"]+mirror)%2)
    pos = abs(depth-.14-.58*min(1.,clap*1.4))
    ink(rgb,i,c["scroll"],(pos<.137)*diag*max(0.,1.1-clap)*go)
    if load>.05:
        flow = (depth*1.56-a["shaft"]*3.1+.46*diag)%1
        gas = (flow<.109+.092*pressure) & (diag | (purge>.2) | a["lane"])
        ink(rgb,i,c["gas"],gas*load*(.42+.39*e.rumble))
        ink(rgb,i,c["seal"],(flow<.045)*gas*load*.75)
    if a["vent"]<2.:
        jet = abs(depth+.13-1.37*(a["vent"]%1))<.29
        ink(rgb,i,c["seal"],jet*.84)
    # Two different cuts through the same scroll. The orbiting centre
    # shortens the arc on one side while the opposite pocket takes air.
    for side,(i,angle,ux,uy,r) in enumerate(a["rings"]):
        if side and go<.25:
            continue
        eccentric = (.09+.14*pressure+.09*e.thump)*f.knob["eccentric"]
        offset = (ux*np.cos(shaft)+uy*np.sin(shaft))*eccentric
        fixed = angle*lobes+.32*r
        if (rev and load>.5) or scene==3:
            fixed = fixed+orbit*.76
        turning = lobes*(angle-orbit)-.29*r+offset
        if side:
            turning = -turning+.12
        # A port in each stationary arc splits apart on the snare.
        jaw = abs(fixed-np.rint(fixed))
        rot = abs(turning-np.rint(turning))
        static = (jaw<.084) & (jaw>.048*e.crack)
        moving = rot<.067+.022*go
        chamber = (turning+.5)%1-.5
        span = (.215+.12*load-.135*pressure)*(1-.83*tight)
        trapped = (chamber>.153)&(chamber<.153+span+offset*.31)&(jaw>.134)
        weight = (.23*go if side else .77+.23*load)
        if side:
            static &= (uy>0) if bank else (uy<0)
            moving &= (ux*uy>0) & (uy>0)
            trapped &= (uy<0)&(load>.57)&(ux<0)
        strength = weight*(.60+.27*go+.13*purge)
        ink(rgb,i,c["casting"],static*strength)
        ink(rgb,i,c["scroll"],moving*strength*(.65+.29*e.thump))
        ink(rgb,i,c["gas"],trapped*weight*(.53+.36*pressure))
        if side:
            continue
        # Kick squeezes all moving seals. The gas valve burps on each
        # snare, stepping one chamber at a time.
        if k<.85:
            ink(rgb,i,c["scroll"],(abs(rot-.37*k)<.061)*go*(.85-k))
        burst = abs(angle-a["step"]/lobes)
        burst = abs(burst-np.rint(burst))
        if clap<.87:
            ink(rgb,i,c["gas"],(burst<.076)*(rot>.09)*go*max(0.,.71-clap))
        if purge:
            ink(rgb,i,c["gas"],(jaw<.077)*purge*.75)
        # The seal is the only white object on the face. The high rasp
        # skips a pocket. A held rasp stays locked to the moving vane.
        target = orbit+a["index"]/lobes
        difference = angle-target
        spot = np.abs(difference-np.rint(difference))
        seal = spot<(.021+.031*rasp+.009*purge)
        rgb[i[spot<.041+.035*rasp+.009*purge]] *= .08
        power = (.31+.75*rasp+.12*purge)*s.hero_light
    rgb *= (.24+.76*max(0.,min(1.,s.togo/8)))*s.light*(1-.23*rasp)
    ink(rgb,a["rings"][0][0],c["seal"],seal*power)
    rgb *= min(1.,.09+3.5*f.energy)
