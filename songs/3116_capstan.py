"""Tentacles re-spooled. The same eight cut power cables, now on four pairs of rusty winches.
Growls snatch one live plug on the front and its mate overhead. A kick races down the copper,
a snare parts the strands. On the drop the plugs slam nose to nose, striking lime arcs across
the breaks. Winches very slowly haul them apart again, one pair per half-time beat.
The next short drops reverse the winding and cross-connect roof to floor at the elbows."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Tentacles - Ivy Lab Remix", "artist":"Noisia, Ivy Lab", "bpm":172.0, "seconds":262}
SWATCHES = {"copper":"#ff5506","sleeve":"#a40959","arc":"#abff08","core":"#f5ffca"}
KNOBS = {"reel": Knob(1,.28,1.85), "fray": Knob(1,.1,1.8)}
PADS = {"splice": Pad("fire","arc"), "unwind": Pad("hold","copper")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    axis = abs(cube.xyz).argmin(1)
    crown = ((y>0) & ~cube.posts)
    wire = (x>0).astype(int)+2*(z<0)+4*crown
    # Each hanging cable runs the length of a post and turns inwards. Each roof
    # cable runs along a depth rail, through its corner, then towards its twin.
    floor = np.where(cube.posts,(1-y)/3,1-np.minimum(abs(x),abs(z))/3)
    roof = np.where(axis==2,.5*abs(z),1-.5*abs(x))
    u = np.where(crown,roof,floor).astype(np.float32)
    run = np.empty(cube.n,np.float32)
    for strip in cube.runs:
        run[strip] = cube.rng.uniform(-1,1)
    return dict(hero=Hero("bass",82,302),score=Score(),wire=wire,u=u,due=99.,
                front=z>.68,side=(z>0)&(z<=.68),run=run,lace=cube.diagonals,
                spark=cube.rng.random(cube.n).astype(np.float32),
                speed=np.zeros(8),end=np.linspace(.26,.81,8),charge=np.zeros(8),
                phase=np.array([0.,2.8,1.8,5.1,3.8,.8,4.4,2.4]),t=0.,reel=0.,note=0,
                age=99.,kick=9.,snap=9.,start=0,turn=0,low=0.,clutch=0.)


def band(d,width):
    return np.clip((width-abs(d))*75+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",82,302),age=99.,kick=9.,snap=9.,start=0,turn=0,low=0.,
                 due=99.,clutch=0.,reel=0.,note=0)
        v["speed"].fill(0)
        v["charge"].fill(0)
        v["end"][:] = np.linspace(.26,.81,8)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # A syncopated return can precede the kick by nearly a beat. Catch the
    # transition while the growl is already audible, then ignore the late kick cue.
    cue = v["due"]<.35 and s.togo>90 and f.track and f.track.phrase
    landing = bool(cue and cue.kind=="chorus" and f.energy>.12)
    v["due"] = s.togo
    connect = (landing or s.drop) and v["age"]>3
    new = connect or f.pad["splice"].pressed
    if connect:
        v.update(start=e.beats,turn=max(v["turn"]+1,s.drops),reel=0.)
        if f.track and f.track.phrase:
            visited = sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                          for m,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.35*s.span)
            v["turn"] = max(v["turn"],visited)
    v["age"] = 0. if new else v["age"]+b
    v["kick"] = 0. if e.kick or new else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    age,k,a = v["age"],v["kick"],v["snap"]
    n = e.beats-v["start"]
    reverse = (v["turn"]+n//16)%2
    act = (s.scene+v["turn"])%4
    lock = min(1.,max(0.,(11-age)/3))
    go = max(lock,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]
    v["t"] += b
    v["reel"] += b*(.16+.19*go+.21*bass)*f.knob["reel"]*(1-2*reverse)
    v["charge"] *= np.exp(-b/.83)
    # The growl jerks the original pairs. Let each plug coast on its own spool until
    # the pawl catches it, leaving a little slack between hits.
    if h.note or new:
        v["note"] += 1
        grab = (0,5,1,4)[v["note"]%4]
        pair = [grab,grab^5,grab^2]
        v["charge"][pair] = 1.
        v["speed"][pair] += (.83 if v["note"]%2 else -.83)*f.knob["reel"]
    if new:
        v["charge"].fill(1)
        v["speed"].fill(0)
    j = np.arange(8)
    phase = v["phase"]
    bank = (j%2+j//4+n//8)%2
    # Alternating clockwise, counterwound, then roof and floor on the same axle.
    reel = v["reel"]
    if act==0:
        theta = reel+phase+.4*np.sin(.28*v["t"]+j)
    elif act==1:
        theta = reel*(1-2*(j%2))+phase
    elif act==2:
        theta = reel*(1-2*(j//4))+np.pi*(j%2)
    else:
        theta = reel+np.pi*bank+.56*np.sin(phase+v["t"]*.39)
    feed = .54+.32*np.sin(theta)+.085*(2*bank-1)*bass
    build = min(1.,max(0.,1-s.togo/15))
    feed = feed*(1-build)+(.23+.09*np.sin(theta*2))*build
    v["clutch"] += (float(f.pad["unwind"].held)-v["clutch"])*(1-np.exp(-b/.36))
    feed += (.95-feed)*v["clutch"]
    dt = min(.12,b)
    v["speed"] += (feed-v["end"])*dt*9
    v["speed"] *= np.exp(-dt*3.8)
    v["end"] = np.clip(v["end"]+v["speed"]*dt,.09,.98)
    # Four different contacts. Twins meet at centre, cross at the bends, then the
    # high and low reels trade roles on the last connection. One slow release per pair.
    contact = v["turn"]%4
    joint = np.where(j<4,2/3,.5)
    if contact==1:
        socket = np.full(8,.978)
    elif contact==2:
        socket = joint
    elif contact==3:
        socket = np.where(j<4,.98,joint)
    else:
        socket = np.where(j<4,joint,.98)
    order = ((j//2)*3+int(reverse))%4
    roll = np.clip((age-1.65*order)/6,0,1)
    pull = (.54-.16*bank)*roll**2
    locked = socket-pull+.042*np.sin(v["t"]*2+phase)*roll
    end = locked*lock+v["end"]*(1-lock)
    wire,u,lane = v["wire"],v["u"],v["run"]
    charge = v["charge"].astype(np.float32)[wire]
    gap = end.astype(np.float32)[wire]-u
    # Rust-red jackets have a black cut before the exposed lime terminals.
    # Windings turn in the opposite sense on alternate strands.
    strand = gap + .024*lane*np.sin(12*u+reel)
    width = .058+.024*bass+.02*charge+.016*lock
    plug = band(gap,width)
    core = band(gap,.021+.016*charge)
    length = .19+.12*bass+.036*lock
    coil = (strand>width+.026)&(strand<width+length)
    rings = np.sin(78*strand+lane*2.5-5*reel)>.01
    jacket = coil*(.36+.54*rings)
    # An audible kick drives a return current. A snare combs out the torn ends
    # beyond the plug, exposing sparks on separate strips and the lacing at each bend.
    delay = (bank*.14).astype(np.float32)[wire]
    wave = gap if reverse else u
    push = band(wave-(k-delay)*1.24,.089+.031*bass)*max(0.,1-.72*k)*go
    rake = gap+(.31+.14*lane)*a+.07*lane*f.knob["fray"]
    fork = band(rake,.061)*max(0.,1-a*.86)*(.34+.66*go)
    cross = v["lace"]*(bank[wire]==0)*e.crack*go
    sparks = (abs(gap+.1*lane)<.19)*(v["spark"]>.86)*(.23+.54*h.level)
    # Keep the rear plugs visible in isolation. The big connection lights the
    # bare copper on all eight at once, then leaves just the exposed tips.
    weight = np.where(v["front"],1.,np.where(v["side"],.54,.18+.09*lock)).astype(np.float32)
    weight *= np.where(v["front"] | (lane>.08),1.,.23).astype(np.float32)
    live = plug*(.51+.17*go+.26*charge+.13*lock)+sparks+push*.40
    white = core*(.22+.65*charge+.24*lock)
    copper = jacket*(.56+.28*go+.26*lock)+push*.76
    torn = fork*.88+cross*.76+coil*(~rings)*.39
    shine = weight*min(1.,.17+f.energy*3.8)
    for ch in range(3):
        rgb[:,ch] = shine*((live*c["arc"][ch]+white*c["core"][ch])*max(lock,s.hero_light)*(1-.63*build**2)
                           +(copper*c["copper"][ch]+torn*c["sleeve"][ch])*max(lock,s.light)*(1-.85*build))
    np.minimum(rgb,.76+.09*lock,out=rgb)
