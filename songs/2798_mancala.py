"""Remember the Future. Twelve carved pits round a mancala board collect
jade seeds, each lead note choosing the next sowing. Violet hollows show
where the last handful lay. At the drop the seeds climb out in reverse
rhythm and the board plays its own past. The next player captures the
opposite pit as well, then both sow towards one another."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Remember The Future", "artist": "London Elektricity", "bpm": 172.74, "seconds": 337}
SWATCHES = {"seed": "#0aff92", "eye": "#d5ffce", "pit": "#871aff", "shell": "#de71ff"}
KNOBS = {"handful": Knob(1., .45, 1.46), "rewind speed": Knob(1., .5, 2.)}
PADS = {"rewind": Pad("fire","shell"), "capture": Pad("hold","seed")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = cube.posts | cube.corners | (abs(z)>abs(x))
    i = np.flatnonzero(face)
    # Square perimeter with one hollow in each corner, two on each bar.
    u,v = x[i],y[i]
    scale = np.maximum(abs(u),abs(v))
    u,v = u/scale,v/scale
    arc = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,
                   np.where(-v>=abs(u),5-u,7+v)))*1.5
    k = np.rint(arc)
    d = np.flatnonzero(~face)
    index = k.astype(int)%12
    pit = np.where(z[i]>0,index,(3-index)%12)
    ids = np.arange(12,dtype=np.float32)

    keep = (z[i]>0) | (pit%3==0)
    i,pit,arc,k = i[keep],pit[keep],arc[keep],k[keep]
    return dict(score=Score(), hero=Hero("lead",320,970), i=i, d=d,
                front=z[i]>0, pit=pit, offset=arc-k, ids=ids,
                depth=z[d], high=y[d]>0, east=x[d]>0,
                pile=np.zeros(12,np.float32), jump=np.full(12,99.,np.float32),
                back=np.full(12,99.,np.float32), moves=[], replay=[],
                age=99., clock=0., hand=0, start=0, snare=9., kick=9., last=.5, wait=9.)


def paint(rgb,i,colour,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += colour*a[j,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",320,970), moves=[], replay=[], age=99., clock=0.,
                 start=0, wait=9., snare=9., kick=9., hand=0)
        w["pile"].fill(0)
        w["jump"].fill(99)
        w["back"].fill(99)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w["clock"] += dt
    w["wait"] += dt
    w["age"] += dt*f.knob["rewind speed"]
    w["jump"] += dt
    w["back"] += dt
    w["pile"] *= np.exp(-dt/10)
    if s.drop or f.pad["rewind"].pressed:
        w["age"] = 0.
        w["start"] = e.beats
        w["replay"] = [(w["clock"]-when, pit) for when,pit in w["moves"]
                       if w["clock"]-when<12]
        w["pile"] *= .2
    age = w["age"]
    call = min(1.,max(0.,(12-age)/3))
    go = max(s.drive,call)
    n = e.beats-w["start"]
    pair = f.pad["capture"].held or (s.drops >= 2 and s.storm>.55)
    way = -1 if (n//16+s.drops)%2 else 1
    scene = (s.scene+s.drops)%3
    while w["replay"] and w["replay"][-1][0] <= age:
        _,pit = w["replay"].pop()
        w["back"][pit] = 0.
        w["pile"][pit] = 1.
    if h.note or (h.on and w["wait"]>.26 and abs(h.pitch-w["last"])>.17):
        # A higher note skips more pits. Keep the exact interval between
        # moves, even across the silence leading into the chorus.
        w["wait"],w["last"] = 0.,h.pitch
        pit = w["hand"] = (w["hand"]+way*(1+int(h.pitch*4)))%12
        w["moves"] = w["moves"][-63:]+[(w["clock"],pit)]
        w["pile"][pit] = 1.
        w["jump"][pit] = 0.
        if pair:
            w["jump"][(pit+6)%12] = .04
    if e.kick or s.drop:
        w["kick"] = 0.
    else:
        w["kick"] += dt
    if e.snap:
        w["snare"] = 0.
    else:
        w["snare"] += dt

    i,pit,q,front = w["i"],w["pit"],w["offset"],w["front"]
    k,a = w["kick"],w["snare"]
    # One player sees the pits in reverse order. Snare flicks the top
    # handful over, kick rolls the bottom one into the two end stores.
    ids = w["ids"]
    top,base = ids<=3,(ids>=6)&(ids<=9)
    turn = np.where(ids%2,1.,-1.) if n//8%2 else np.full_like(ids,way)
    flick,roll = max(0.,1-a/.86),max(0.,1-k/.95)
    rock = (top*flick*.28-base*roll*.26)*turn*go
    sweep = age*1.54 - (.51*ids if not pair else .92*abs(ids-6))
    wave = np.clip(np.cos(sweep)*1.5,0,1)*call
    rock += .22*call*np.sin(sweep)
    stake = w["pile"]
    bank = (ids//3+n//8)%2==0
    echo = ((ids+n//4)%4==0) | (call>.5)
    weight = np.where(front,1.,echo[pit]*(.19+.33*go)).astype(np.float32)
    j,b = w["jump"],w["back"]
    glow = np.maximum(np.exp(-j/.57),(ids==w["hand"])*(.36+.68*h.level))
    weight *= 1-.94*front*glow[pit]
    edge = abs(abs(q)-(.31+.07*go))
    rim = np.clip((.050+.026*go-edge)*44,0,1)
    hint = .52+.35*np.cos(ids*1.57-.78*w["clock"])
    carve = (.19+.32*go+.21*hint+.24*stake)*(bank | (stake>.62) | (call>.5))
    paint(rgb,i,c["pit"],rim*carve[pit]*weight)
    home = .09*np.sin(ids*2.1+.4*w["clock"])
    dist = abs(q-(home+rock)[pit])
    soot = np.clip(((.086+.085*e.rumble+.05*stake)[pit]-dist)*30,0,1)
    ready = (ids%2==n%2) if scene==2 else (ids+n//2)%3!=0
    filled = np.maximum(stake*(stake>.37),ready*go*.77*bank)
    seeds = soot*filled[pit]+(dist<.22)*((top*flick+base*roll)*go)[pit]
    paint(rgb,i,c["seed"],seeds*weight*.84)
    paint(rgb,i,c["shell"],(dist<.23)*weight*wave[pit]*.85)
    # Bass collects along the deep troughs, in groups of two, three
    # or four. A hit empties one pair towards the audience.
    d,z,high = w["d"],w["depth"],w["high"]
    pockets = (z*(2+scene)+.5*w["east"])
    bed = abs(pockets-np.rint(pockets))
    low = min(1.,e.rumble)
    gate = np.where(high, .3+.5*flick, .78+.22*roll)
    paint(rgb,d,c["pit"],(bed<.04+.094*low)*(.23+.72*go)*gate)
    push = np.where(high,a,k)
    run = abs(z+.84-2.14*np.minimum(push,.86))
    paint(rgb,d,c["seed"],(run<.19)*go*np.clip(1.3-push,0,1)*.82)
    rgb *= s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1-.21*h.shine)
    # Live and remembered notes keep separate clocks.
    arc = np.maximum(0,1-j/.64)
    center = home+turn*(.35*arc*np.cos(6*j))
    size = f.knob["handful"]*(.22+.25*np.maximum(0,1-j))[pit]
    delta = abs(q-center[pit])
    live = np.clip((size-delta)*24,0,1)
    hero = front*glow[pit]*s.hero_light
    paint(rgb,i,c["seed"],live*hero*1.16)
    paint(rgb,i,c["eye"],(delta<size*.63)*hero)
    shadow = abs(q+(turn*np.minimum(.42,.45*b))[pit])
    paint(rgb,i,c["shell"],(shadow<.26)*np.exp(-b/.88)[pit]*s.hero_light*weight)
    rgb *= .24+.76*min(1.,3.4*f.energy)
