"""Brainstitch. Two hemispheres separated by a black cleft. Each bass attack
prints one fold in the red brain. The mint brain repeats the impulse late.
The snare reaches across the cleft, the kick forces blood up from below.
As the graft takes, the lag disappears. The first drop connects corresponding
folds in unison. The next crosses the nerves and turns one memory upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Brainstitch", "artist": "Noisia", "bpm": 172.0, "seconds": 388}
SWATCHES = {"lobe": "#ff003b", "graft": "#00ef95", "nerve": "#e4ffcc", "blood": "#bd0019"}
KNOBS = {"delay": Knob(1.,.1,2.), "folds": Knob(1.,.55,1.4)}
PADS = {"splice": Pad("hold","graft"), "reflex": Pad("fire","nerve")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    p = np.flatnonzero(cube.posts & (z>0))
    beam = np.concatenate((cube.paths[1],cube.paths[3]))
    root = np.concatenate(cube.paths[8:])
    joint = np.flatnonzero(cube.corners & (z>0))
    u = np.clip((y[p]+.78)/1.56,0,.9999)*7
    return dict(hero=Hero("bass",48,255), score=Score(), p=p, cell=u.astype(int),
                curve=abs(u-np.floor(u)-.5), right=x[p]>0, y=y[p],
                beam=beam, x=x[beam]/.78, roof=y[beam]>0, outer=z[beam]>.90,
                root=root, deep=(.78-z[root])/1.56, upper=y[root]>0, bank=x[root]>0,
                joint=joint, upper_j=y[joint]>0, side=x[joint]>0, 
                lace=cube.diagonals[joint], charge=np.zeros((2,7),np.float32),
                traces=np.zeros((2,7),np.float32), events=[], beat=0,
                kick=99., snap=99., reflex=99., clock=0., connected=0.,
                step=0, pressure=0., flip=False)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("bass",48,255), kick=99.,snap=99.,reflex=99.,
                 connected=0.,events=[],step=0,beat=0,flip=False,pressure=0.)
        a["charge"].fill(0)
        a["traces"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    t = a["clock"]
    for key in ("kick","snap","reflex"):
        a[key] += b
    if s.drop:
        a.update(beat=e.beats,kick=0.,snap=0.,connected=1.,step=0,events=[],
                 flip=s.drops%2==0)
        if f.track and f.track.phrase:
            a["flip"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.5*s.span)%2==0
    n = e.beats-a["beat"]
    act = (s.scene+2*a["flip"])%4
    swap = n//16%2
    hit = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,hit)
    link = max(hit, float(f.pad["splice"].held), min(1.,e.lift**2+.84*s.storm))
    a["connected"] += (link-a["connected"])*(1-np.exp(-b/.55))
    join = a["connected"]
    a["pressure"] += (e.rumble-a["pressure"])*(1-np.exp(-b/.18))
    low = min(1.,.56*h.level+.62*a["pressure"])
    if s.drop:
        a["charge"][:,::2] = .85
        a["traces"][:,::2] = 1.
    if e.kick:
        a["kick"] = 0.
    if e.snap:
        a["snap"] = 0.
    if f.pad["reflex"].pressed:
        a["reflex"] = 0.
    k,clap = a["kick"],min(a["snap"],a["reflex"])
    # Two independent seven-fold memories. A note stores both strength and
    # address. The waiting nerve impulses keep their original destination.
    live,old = a["charge"],a["traces"]
    live *= np.exp(-b/.51)
    old *= np.exp(-b/(3.6+3*(1-go)))
    if h.note or s.drop or f.pad["reflex"].pressed:
        step = a["step"]
        slot = ((step*2)%7, (3+(-1)**step*((step+1)//2))%7,
                (step*3+1)%7, (6-step)%7)[act]
        if n//8%2:
            slot = 6-slot
        other = 6-slot if a["flip"] or act==1 else slot
        delay = (1-join)*(.72+.5*swap)*f.knob["delay"]
        a["events"].extend([(t,swap,slot,1.),(t+delay,1-swap,other,.91)])
        a["step"] = (step+1)%7
    for due,side,cell,power in a["events"]:
        if t>=due:
            live[side,cell] = power
            old[side,cell] = .66+.34*low
    a["events"] = [item for item in a["events"] if item[0]>t]
    # Read memory down the posts. On the second operation its two halves
    # pull apart vertically and exchange colours.
    p = a["p"]
    right,cell = a["right"],a["cell"]
    side = right.astype(int)
    pulse = live[side,cell]
    memory = old[side,cell]
    fold = np.clip((f.knob["folds"]*(.14+.13*low+.065*hit)-a["curve"])*16,0,1)
    wave = .5+.5*np.cos(1.23*cell-1.8*t+right*3.14*(1-join))
    tissue = np.maximum(memory, (.29+.59*wave)*(.6+.4*go))
    tissue = np.maximum(tissue,hit*(.76+.24*wave))
    # Quiet brains sleep in patches. Later take a slice out of the
    # pattern and shift it from one side of the head to the other.
    weight = np.maximum(pulse, (wave>.45-.18*go) | (memory>.51) | (hit>.1))
    crossed = (a["y"] > .32*np.sin(t*.81)) if a["flip"] else False
    ink = np.where((right ^ crossed)[:,None],c["graft"],c["lobe"])
    rgb[p] = ink*(fold*tissue*weight*(.68+.29*go))[:,None]
    # On each kick a travelling compression runs up a pair of vessels.
    rise = a["y"]+.76-min(2.,k*2.45)
    if a["flip"]:
        rise = np.where(right,-a["y"]+.76-min(2.,k*2.45),rise)
    pump = (abs(rise)<.21)*max(0.,1-k)*(.48+.52*go)
    rgb[p] += ink*pump[:,None]
    # The cut across the top closes from both sides on snare hits.
    # After the graft the ends meet and a pale knot runs out the other side.
    i,x,roof = a["beam"],a["x"],a["roof"]
    d = abs(x)
    gap = (.12+.42*(1-join))*(1-.86*e.crack)
    stitch = d-(1.02-(1.1-gap)*min(1.,clap*2.7))
    thread = (abs(stitch)<.19+.12*join)*max(0.,1-clap*.9)
    fibres = (d>gap)*(d<gap+.18+.21*low)
    bridge = np.maximum(fibres*(.35+.34*low),thread)
    if s.since<2:
        bridge = np.maximum(bridge,(d<min(1.,.28+1.6*s.since))*max(0.,1-.5*s.since))
    if join>.48:
        knot = abs(x-(-1 if swap else 1)*np.sin(t*2.1)*join)
        bridge = np.maximum(bridge,(knot<.23)*join)
    foot = abs(d-min(1.,k*2.4))
    feed = np.maximum((foot<.34)*max(0.,1-k), (d<.11+.49*low)*(.34+.41*low))
    gain = (a["outer"] | (go>.48) | (hit>.1)).astype(np.float32)
    tint = np.where(((x>0) ^ (roof & a["flip"]))[:,None],c["graft"],c["lobe"])
    rgb[i] = tint*(np.where(roof,bridge,feed)*gain*(.61+.4*go))[:,None]
    rgb[i] += c["nerve"]*(np.where(roof,thread,(foot<.1)*max(0.,1-k))*gain*.56)[:,None]
    # Along the depth rails, the signal travels into the skull and comes
    # back on the opposite bank. Hats pick out the exposed tips.
    z = a["deep"]
    phase = np.where(a["upper"],clap,k)
    relay = np.where(a["bank"]==bool(swap),z,1-z)
    dist = abs(relay-1.42*phase)
    flash = (dist<.12+.07*low)*np.maximum(0.,1-phase)*go
    fibre = abs(z-(.5+.27*np.cos(t*1.32+3*a["bank"])))
    line = (fibre<.066+.066*hit)*(.26+.32*go+.34*hit)*(a["upper"] | (go>.6))
    rgb[a["root"]] = np.where(a["bank"][:,None],c["graft"],c["blood"])*np.maximum(line,flash)[:,None]
    rgb[a["root"]] += c["nerve"]*((dist<.055)*e.air*.72)[:,None]
    # Only the actual X braces take a stitch. At the graft the bare metal
    # around the opposite two Xs conducts as well.
    chosen = a["side"] ^ a["upper_j"] ^ bool(n//2%2)
    knots = a["lace"] & chosen
    current = np.where(a["upper_j"],e.crack,e.thump)
    scar = knots*(.39+.43*low+.18*current)
    scar += (~chosen & ~a["lace"])*hit*.83
    rgb[a["joint"]] = np.where((a["side"] ^ (a["upper_j"] & a["flip"]))[:,None],c["graft"],c["lobe"])*scar[:,None]
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/9)))
    # The individual fresh nerve always wins over the memory behind it.
    nerve = np.clip((.44-a["curve"])*19,0,1)*pulse
    rgb[p] += c["nerve"]*(nerve*s.hero_light*1.13)[:,None]
    rgb *= min(1.,4*f.energy)
