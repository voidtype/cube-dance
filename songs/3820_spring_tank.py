"""A haunted spring reverb. The green turns bunch up under the bass, the
opposite pickup answers a dotted eighth late. A plucked wire sends a pale
kink through the winding. At the drop the springs rip loose into the depth
rails. On the return the tank tips sideways, then all four springs fight."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Evil Dub - Original Mix", "artist":"trentemøller", "bpm":118.0, "seconds":366}
SWATCHES = {"coil":"#73f500", "oxide":"#00864b", "current":"#deff96", "pickup":"#00ff89"}
KNOBS = {"turns":Knob(5, 2, 9), "delay":Knob(.75, .25, 1.5)}
PADS = {"pluck":Pad("fire","current"), "tip":Pad("toggle","pickup")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Express each long beam in its own coordinates, from -1 to 1.
    axis = np.abs(cube.xyz).argmin(1)
    beams = []
    for a in (1,0,2):
        i = np.flatnonzero(cube.edges & (axis==a))
        u = cube.xyz[i,a]
        side = y[i] if a==0 else x[i]
        depth = y[i] if a==2 else z[i]
        lag = .11*(np.abs(side)>1.15) + .08*(np.abs(depth)>1.15)
        beams.append((i,u/np.max(abs(u)),side>0,depth>0,lag.astype('f')))
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",300,660), bass=Hero("bass",45,152),
                beams=beams, ends=(j,x[j]>0,y[j]>0,z[j]>0,cube.diagonals[j]),
                tap=[], hit=8., snap=8., phase=0., start=0, note=0, take=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(tap=[],hit=8.,snap=8.,start=0,phase=0.,note=0,take=0,
                 hero=Hero("lead",300,660),bass=Hero("bass",45,152))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    low = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,take=s.drops,tap=[])
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    n = e.beats-v["start"]
    act = (s.scene+v["take"])%4
    invert = (n//8)%2
    tipped = bool((act==2 or (n//16)%2 and act==3) and s.drive>.36) ^ f.pad["tip"].active
    blast = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,blast)
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["phase"] += b*(.55+.8*go)
    t = v["phase"]
    if h.note or f.pad["pluck"].pressed or s.drop:
        v["note"] += 1
        v["tap"].append([0.,v["note"]%2,.55+.65*h.pitch])
    elif low.note and v["hit"]>.19:
        v["tap"].append([0.,n%2,.55])
    delay = f.knob["delay"]
    v["tap"] = [a for a in v["tap"][-10:] if a[0]<delay*2+.86]
    # Echoes excite each end of the spring. A run of notes can collide.
    rings = np.zeros(2)
    waves = []
    for tap in v["tap"]:
        age,side,force = tap
        tap[0] += b
        echo = min(2,int(age/delay))
        age -= echo*delay
        side ^= echo%2
        force *= .69**echo
        rings[side] += force*np.sin(8*age)*np.exp(-3*age)
        if age<.76:
            waves.append((side,1-2.65*age,force))
    push = .46*low.level+.54*e.rumble
    k = min(1.,v["hit"]*1.45)
    slam = np.sin(k*np.pi)*(1-k)**.4
    clap = max(0.,1-v["snap"]*1.35)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["hit"]%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    alive = .24+.76*min(1.,f.energy*3)
    dim = .18+.82*min(1.,max(0.,s.togo/8))
    power = s.light*dim*(.7+.3*go)*alive
    # Kick drives the bottom plate in from both ends. A sharp snare
    # pulls the top one apart. They turn into side plates when tipped.
    i,u,right,front,lane = v["beams"][1-int(tipped)]
    r = np.abs(u)
    centre = np.where(right,.16+.58*(1-clap),.77-.61*slam)
    block = abs(r-centre)
    plate = (block<.17+.11*push)*(.42+.49*np.where(right,clap,e.thump))
    weight = (.32+.68*go)*np.where(front,1.,.42*blast)
    if not v["take"] and n<24:
        weight *= (right if n<12 else ~right)
    rgb[i] += (plate*weight)[:,None]*c["pickup"]
    rgb[i] += ((block<.069)*weight)[:,None]*c["current"]
    # The return leads become live coils as they fly out of their sockets.
    i,u,right,top,lane = v["beams"][2]
    reach = max(blast,s.storm*.75) if v["take"] else 0.
    release = min(1.,s.since*.68)
    spring = np.abs(1.7*u+.28*np.sin(t*2+right*2)+lane)
    wire = (abs(spring-np.rint(spring))<.135+.065*blast) & (u>1-2.1*release)
    rgb[i] += (wire*reach*(.49+.42*push))[:,None]*c["coil"]
    rgb[i] += ((abs(u-(1-2*release))<.24)*(s.since<1.58))[:,None]*c["current"]
    rgb[i] += ((abs(u+.53-.35*invert)<.21)*hat*(top==bool(n%2)))[:,None]*c["current"]
    # Cross-laced sockets latch in diagonal pairs. The other pair is
    # pulled free on the third drop, leaving the X alone.
    i,x,y,z,lace = v["ends"]
    pair = (x^y)==bool((n//2+invert)%2)
    snap = np.where(y,clap,1-k)
    lock = np.where(lace,pair,~pair & (snap>.23))
    rgb[i] += (lock*(.27+.52*go)*z)[:,None]*c["oxide"]
    rgb[i] += (lace*z*(.72*snap+.64*blast)*(pair | (blast>0)))[:,None]*c["pickup"]
    rgb *= power
    # Displace turns, keeping both ends anchored. Depth copies are out
    # of phase except at the instant of release.
    i,u,right,front,lane = v["beams"][int(tipped)]
    side = right ^ bool(invert)
    mirror = side if act in (1,3) else ~front
    q = np.where(mirror,-u,u)
    strain = (.44*push+.33*slam+.20*clap)*(.6+.4*go)
    bend = .17*np.sin(t*1.6+side*2.7+1.6*q)+strain*(.38+.47*np.cos(t*1.3))
    bend += .45*np.where(side,rings[1],rings[0])
    bend += .36*np.sin(8*s.since)*np.exp(-s.since*.6)
    # Unwind to two great loops on release, winding back in eight beats.
    coils = f.knob["turns"]*(1-.62*max(0.,1-s.since/8))
    a = (q+bend*(1-q*q))*.5*coils+lane
    turns = np.abs(a-np.rint(a))
    spring = (turns<.165+.045*go+.05*blast)*(.7+.27*push)
    gain = np.where(front,1.,.08+.47*blast+.34*(v["take"]>0)*go)
    if not v["take"] and n<14:
        gain *= np.where(right,.05,1.)
    rgb[i] += (spring*gain*power)[:,None]*c["coil"]
    # The pluck itself jumps the air gap, followed by its two repeats.
    bright = np.zeros_like(q)
    for end,at,force in waves:
        np.maximum(bright,(side==end)*np.clip((.31-abs(q-at))*9,0,1)*force,out=bright)
    rgb[i] += (bright*np.where(front,1.,.25*blast)*s.hero_light*alive)[:,None]*c["current"]
