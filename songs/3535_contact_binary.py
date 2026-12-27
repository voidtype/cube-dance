"""Two red suns so close that gas streams from one to the other.
The bigger one deforms on the sub, the smaller steals a pale curl on
every lead note. Kicks launch jets along the depth beams and the clap
blows off loops of gas. They slowly eclipse during the break.
A nova rips them apart on the drop, leaving a much faster contact
binary with a ragged disc, then a dark revolving bite in each sun.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "I Want You (Forever) - Deadmau5 Remix", "artist": "Carl Cox, deadmau5", "bpm": 128.0, "seconds": 407}
SWATCHES = {"dwarf": "#ff2914", "giant": "#ec0015", "rim": "#ffab97", "dust": "#a7000e"}
KNOBS = {"orbit": Knob(1.,.3,1.9), "tides": Knob(1.,.3,1.7)}
PADS = {"nova": Pad("fire","rim"), "eclipse": Pad("hold","giant")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Angle measured in eighths of a turn. Each front corner is
    # centred on an odd number. Keep the apparent discs circular.
    ang = (np.arctan2(y,x)*(4/np.pi)).astype(np.float32)
    r = np.hypot(x,y)
    ring = []
    for facing in (1,-1):
        i = np.flatnonzero(z*facing>.765)
        ring.append((i,ang[i],r[i],a.grain[i],cube.diagonals[i],a.corner[i]))
    j = np.flatnonzero(abs(z)<=.765)
    return dict(score=Score(),voice=Hero("lead",315,1020),sub=Hero("bass",45,180),
                ring=ring,jets=(j,1-z[j]*1.3,np.sign(x[j]*y[j]),y[j]>0,a.grain[j]),
                phase=.0,clock=0.,low=0.,pull=0.,beat=0,note=9.,pitch=.4,stolen=[],
                eclipse=0.,nova=99.,hit=9.,snap=9.,wind=0.,hat=9.,order=1,side=1)


def offset(u,centre):
    d = u-centre
    return d-8*np.rint(d*.125)


def light(rgb,i,c,m):
    k = np.flatnonzero(m>.012)
    rgb[i[k]] += c*m[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("lead",315,1020),sub=Hero("bass",45,180),stolen=[],low=0.,
                 pull=0.,beat=0,note=9.,eclipse=0.,nova=99.,hit=9.,snap=9.,hat=9.,order=1)
    h,sub = v["voice"],v["sub"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(beat=e.beats,phase=2.,order=1,stolen=[])
    n = e.beats-v["beat"]
    act = (n//32+2*s.drops)%5
    turn = (n//8)%2
    inside = (n//16)%2
    v["clock"] += b
    t = v["clock"]
    age = v["nova"] = 0. if s.drop or f.pad["nova"].pressed else v["nova"]+b
    blast = min(1.,max(0.,(10-age)*.5))
    go = max(blast,s.drive)
    v["note"] += b
    hit = v["hit"] = 0. if e.kick or age==0 else v["hit"]+b
    snap = v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"] *= -1
    if sub.note:
        v["pull"] = 1.
    v["pull"] *= np.exp(-b/.36)
    v["low"] += (max(e.rumble,sub.level*.87)-v["low"])*(1-np.exp(-b/.14))
    tide = (.52*v["low"]+.48*v["pull"])*f.knob["tides"]
    phase = f.audio.beat if f.audio.bpm else t%1
    v["hat"] += b
    if .44<phase<.67 and e.air>.12 and v["hat"]>.45:
        v["hat"] = 0.
    # Lose angular speed in the shadow. The last sliver of the dwarf
    # hangs behind the giant until the two really separate.
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind=="down")
    target = max(.76*quiet,float(f.pad["eclipse"].held),1-s.togo/32,.68*min(1.,s.calm/12))
    v["eclipse"] += (target-v["eclipse"])*(1-np.exp(-b/(.15 if blast else 2.)))
    eclipse = v["eclipse"]
    go *= 1-.86*eclipse
    v["wind"] += b*(.2+.58*go+.28*tide)
    speed = (.26,.43,.62,.35,.53)[act]*(1+.36*turn+.41*(s.storm>.7))
    v["phase"] += b*(.055+go*speed*(1+.51*v["pull"]))*(1-.75*eclipse)*f.knob["orbit"]*(-1 if act==3 else 1)
    main = v["phase"]%8
    span = (3.52+.40*np.sin(.58*t)-.62*tide)*(1-.96*eclipse)
    if blast:
        span = 3.86*min(1.,age/.93)+.26*np.sin(t*2)
    if act==4:
        span -= .63*np.sin(.81*t)
    other = main+span
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.165 and v["note"]>.26):
        v.update(note=0.,pitch=h.pitch,order=-v["order"])
        # Each arc takes its own way round, so close notes braid.
        route = span if v["order"]>0 or eclipse>.45 else span-8
        v["stolen"] = v["stolen"][-2:]+[[0.,route,h.pitch]]
    for curl in v["stolen"]:
        curl[0] += b*(1.19+.62*curl[2])
    v["stolen"] = [q for q in v["stolen"] if q[0]<1.28]
    alive = min(1.,.16+3*f.energy)
    dim = alive*s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    voice = max(h.level,np.exp(-v["note"]/.38))
    weight = (.58+.30*go+.12*blast)*(1-.17*h.shine)
    # Accretion lobes. The far orbit precesses on alternate phrases.
    for back,(i,u,r,grain,diagonal,corner) in enumerate(v["ring"]):
        if back and not blast and (go<.5 or (act%2==0 and not turn)):
            continue
        q = (u+(.32*np.sin(t*.41) if not inside else -.43*t)) if back else u
        d = offset(q,main)
        p = offset(q,other)
        limb = (r-1.09)*(.67 if inside else -.61)
        size = ( .59+.40*tide+.17*blast)*(.55 if back else 1.)
        # A steep sunward edge with a long, scalloped red photosphere.
        hot = abs(d+limb)
        far = abs(p-limb)
        skin = size+.08*np.cos(11*d-v["wind"]*4)+.055*grain
        star = np.clip((skin-hot)*7,0,1)
        shade = np.clip((.41+.27*voice+.14*blast-far)*7,0,1)
        if act in (1,4) or eclipse>.32:
            star *= 1-.97*np.clip((size*.60-abs(d-.23+limb))*12,0,1)
        show = (.38*go+.22*blast) if back else 1.
        if back:
            star *= (~corner | diagonal)
            shade *= diagonal & ((turn==1) | (blast>.1))
        light(rgb,i,c["giant"],star*weight*dim*show)
        light(rgb,i,c["dwarf"],shade*(1-eclipse)*weight*dim*show)
        light(rgb,i,c["rim"],np.clip((.096-abs(hot-size+.14))*11,0,1)*show*dim*(.37+.45*tide))
        if back:
            continue
        # A crescent brightens on the leading edge of the small star.
        lip = abs(far-.30-.18*voice)
        light(rgb,i,c["rim"],(lip<.095)*(.38+.61*voice)*alive*s.hero_light)
        if snap<.93:
            loop = abs(abs(d-v["side"]*.28)-.58-2.36*snap)
            light(rgb,i,c["dwarf"],(loop<.27)*(1-snap)*dim*(.36+.81*go))
        if blast or (go>.4 and act in (2,3)):
            disc = np.cos((3+turn)*np.pi*.5*u + 2*v["wind"] + 6*limb)
            light(rgb,i,c["dust"],(disc>.66)*(.43+.5*blast)*dim)
        for a,distance,pitch in v["stolen"]:
            path = offset(u,main+distance*min(1.,a**.82)+limb)
            curl = np.clip((.30+.17*pitch-abs(path))*6,0,1)
            hot = np.clip((.155-abs(path))*9,0,1)
            strength = min(1.,(1.28-a)*2.45)*alive*s.hero_light
            light(rgb,i,c["dwarf"],curl*strength)
            light(rgb,i,c["rim"],hot*strength)
        if age<2.2:
            gap = abs(abs(offset(u,main))-age*2.05)
            light(rgb,i,c["rim"],np.clip((.69-gap)*3,0,1)*dim*.79)

    # Jets from the kick on alternate diagonals. Hats pick out
    # standing shocks between the jet and the returning gas.
    i,z,bank,top,grain = v["jets"]
    pick = bank==(1 if (n//(1+inside)+turn)%2 else -1)
    axis = np.where(pick,z,2-z) if inside else z
    sheet = axis-2.73*hit
    power = np.where(pick,1.,.08+.45*blast)
    light(rgb,i,c["giant"],(abs(sheet)<.46)*power*dim*go)
    light(rgb,i,c["rim"],(abs(sheet)<.154)*power*dim*go*.68)
    ripple = (.5+.5*np.cos(8*z-2*v["wind"]))**2
    light(rgb,i,c["dust"],ripple*(z<.24+.62*tide)*go*dim*.72)
    if v["hat"]<.43:
        light(rgb,i,c["rim"],((z*2.4)%1<.26)*(top==bool(turn))*(1-v["hat"]/.43)*dim*go*.75)
    if blast:
        light(rgb,i,c["dwarf"],((z*1.28-age*.72+grain*.19)%1<.27)*blast*dim)
