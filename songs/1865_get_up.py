"""People Get Up. A wooden push-up giraffe on a blue tin drum. A kick
pushes in the base and the knees go first. The neck falls after them in
a heap of spotted blocks, then the horn pulls the string tight and the
head hits the roof with a bounce. A clap flaps both ears. At the drop
all four legs spring loose. They canter, high step, splay and finally
dance in pairs while the snout pokes further and further across the top."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "People Get Up (ft. Granular Sumo)", "artist": "Slynk", "bpm": 174.0, "seconds": 377}
SWATCHES = {"wood": "#ffb710", "spot": "#a43809", "drum": "#134cff",
            "nose": "#ff7130", "eye": "#fff6b5"}
KNOBS = {"spring": Knob(1., .55, 1.55), "stride": Knob(1., .4, 1.55)}
PADS = {"press": Pad("hold","drum"), "stand": Pad("fire","wood")}
GAITS = np.array([[0.,.5,.75,.25], [0.,.5,.5,0.], [0.,.25,.5,.75], [0.,0.,.5,.5]])


def setup(cube):
    x, y, z = cube.xyz.T
    foot = (x>0).astype(int) + 2*(z<0)
    # Four stacks of beads. Keep the head and its ears separate from
    # the neck so that they can overshoot it on the way up.
    legs = np.flatnonzero(cube.posts)
    base = np.flatnonzero(cube.rails & (y<0))
    toe = np.flatnonzero(cube.corners & (y<0))
    ear = np.flatnonzero(cube.corners & (y>0))
    brow = np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(), horn=Hero("stab",280,930),
                legs=legs, foot=foot[legs], height=(y[legs]+1.01)/2.02,
                outside=(np.abs(x[legs])+np.abs(z[legs])>2.31),
                base=base, rim=np.where(np.abs(x[base])>1,z[base],x[base]),
                toe=toe, sole=foot[toe], toe_y=y[toe]+1.30, diag=cube.diagonals,
                ear=ear, head=foot[ear], brow=brow, x=x, z=z,
                front=z>0, high=np.abs(y)>1.15, clock=0., stamp=9., clap=9.,
                up=9., pitch=.5, nod=0, act=0, begin=0, low=0.,
                knee=np.full(4,.17), neck=np.full(4,.43), velocity=np.zeros(4))


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    if len(j):
        rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(horn=Hero("stab",280,930), clock=0., stamp=9., clap=9., up=9.,
                 act=0, begin=0, low=0., nod=0)
        v["knee"].fill(.17)
        v["neck"].fill(.43)
        v["velocity"].fill(0.)
    h = v["horn"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["act"], v["begin"], v["clock"] = s.drops, e.beats, 0.
        if f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    n = e.beats-v["begin"]
    act = (max(0,v["act"]-1)+s.scene)%4
    v["clock"] += b
    if e.beat:
        v["clock"] = round(v["clock"])
    v["stamp"] = 0. if e.kick else v["stamp"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["up"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    if h.note or s.drop or f.pad["stand"].pressed:
        v.update(up=0., pitch=h.pitch, nod=1-v["nod"])
    big = max(0., min(1., (11-s.since)/3))
    drive = max(s.drive,big)
    t, low, side = v["clock"], v["low"], v["nod"] ^ (n//8%2)
    wind = min(1.,max(0.,1-s.togo/12))
    hit = max(0.,1-1.42*v["stamp"])**1.3
    flap = max(0.,1-1.18*v["clap"])
    pop = max(0.,min(1.,(.76-v["up"])*2.35))
    # The compression goes round by foot, the tension goes up the
    # whole string at once. A slack string lets the heavy head lag.
    phase = GAITS[act] + t*(.5 if act in (0,3) else .25)
    step = (.5+.5*np.cos(2*np.pi*phase))**2
    if n//16%2:
        step = step[[1,0,3,2]]
    depth = (.32+.68*drive)*f.knob["stride"]
    press = np.clip((.34*low+.84*hit+.51*step)*depth+.52*wind,0,1)
    release = np.maximum(pop, .32*h.level)
    if big:
        # Flop, up, half flop, up. Reverse the argument on the return.
        seq = (0.,1.,.48,1.) if act%2 else (1.,0.,1.,.48)
        cue = seq[int(s.since)%4]
        press = press*(.32+.32*step)+(.68-.47*step)*(1-cue)
        release = max(.42*release,cue)
    if f.pad["press"].held:
        press, release = np.ones(4), 0.
    target = np.clip(.29-.24*press+.10*release,.055,.39)
    v["knee"] += (target-v["knee"])*(1-np.exp(-b/.082))
    # The free end of the string takes all the slack. Only that
    # side gets the long neck until both catch on a downbeat.
    taut = np.where(np.arange(4)%2==side,1.,.29+.46*big)
    neck = np.clip(.34+.33*drive+.12*np.sin(phase*6.283)-.51*press
                   +.90*release*taut-.14*(1-taut),.17,1.05)
    neck[side] += .13
    neck = np.maximum(neck, v["knee"]+.115)
    # Damped wood spring with short steps even on a dropped frame.
    count = max(1,int(np.ceil(b/.038)))
    dt = b/count*f.knob["spring"]
    for _ in range(count):
        v["velocity"] += dt*(135*(neck-v["neck"])-16*v["velocity"])
        v["neck"] += dt*v["velocity"]
    tops = np.clip(v["neck"],.17,1.09)
    front = v["front"]
    # The drum. A bass roll climbs its blue lacquer, the thumb pushes
    # two brass rims into each other from opposite ends of the base.
    i = v["base"]
    r = np.abs(v["rim"])
    edge = np.abs(r-(.13+.76*hit))
    panel = np.cos(10*r+3.5*low+np.sign(v["rim"])*t*.73)
    show = np.where(v["z"][i]>.9,1.,.41*drive*(v["z"][i]>.0)*(panel>0))
    paint(rgb,i,c["drum"],(panel>-.14)*show*(.56+.42*low))
    paint(rgb,i,c["wood"],(edge<.21)*show*(.16+.92*hit))
    i = v["toe"]
    band = (v["toe_y"]<.078+.20*low)
    stomp = step[v["sole"]]
    foot = np.where(front[i],1.,.48*(stomp>.66)*big)
    foot *= (v["diag"][i] | (v["toe_y"]<.045) | ((stomp>.79) & front[i]) | (big>.5))
    paint(rgb,i,c["drum"],band*foot*(.53+.54*hit+.24*big))
    paint(rgb,i,c["nose"],(~band)*v["diag"][i]*foot*(.31+.63*stomp+.46*big))
    # Legs and concertina necks. A break between every pair of beads,
    # brown spots on alternating rods. The lead can pull one straight.
    i, which, y = v["legs"], v["foot"], v["height"]
    knee = v["knee"][which]
    top = tops[which]
    fore = which<2
    leg = (y<knee-.038) & (y>.015)
    q = (y-knee)/np.maximum(top-knee,.07)
    bead = q*(4 if act!=2 else 5)
    block = (q>.022)&(q<.94)&(bead%1<.69)
    pattern = ((bead.astype(int)+which+n//8)%2==v["outside"])
    weight = np.where(fore,.82+.23*big,.46*drive*(step[which]>.72)+.39*big)
    paint(rgb,i,c["wood"],(leg | (block & pattern))*weight)
    paint(rgb,i,c["spot"],(block & ~pattern)*weight)
    paint(rgb,i,c["nose"],(np.abs(y-knee)<.036)*weight*(.6+.5*hit))
    paint(rgb,i,c["wood"],(np.abs(y-top)<.081)*weight)
    paint(rgb,i,c["eye"],(np.abs(y-top+.019)<.025)*fore*(.53+.58*pop))
    # A flap opens the two ears from the hinges, travels inward along
    # the roof, then snaps back. At full stretch a long blunt muzzle
    # shoots out from the taller of the two front stacks.
    i = v["ear"]
    high = np.clip((tops[v["head"]]-.71)*4.3,0,1)
    ears = np.where(front[i],1.,0.)
    paint(rgb,i,c["wood"],v["diag"][i]*ears*(.055+.82*high+.55*big))
    paint(rgb,i,c["nose"],(~v["diag"][i])*ears*(v["head"]==side)*(.85*flap+.52*big+.53*high*(v["head"]==side))*(v["high"][i] | (big>.35)))
    i = v["brow"]
    back = np.abs(v["x"][i])>1.
    d = np.where(back,1-v["z"][i],1-np.abs(v["x"][i]))
    paint(rgb,i,c["nose"],(np.abs(d-(1-flap)*1.1)<.27)*flap*(.47+.64*drive)*front[i])
    rgb *= s.light*(1-.78*wind)
    snout = 1-v["x"][i]*(2*side-1)
    length = .43+.46*v["pitch"]+.39*pop+.36*big
    mask = (~back)&front[i]&(snout<length)&((snout<length-.28)|(snout>length-.19))
    chin = np.clip((tops[side]-.67)*4.,0.,1.)
    power = max(chin,pop)*s.hero_light*(1-.5*wind)
    paint(rgb,i,c["wood"],mask*power)
    paint(rgb,i,c["nose"],mask*(snout>length-.21)*power)
    paint(rgb,i,c["eye"],mask*(np.abs(snout-.24)<.081)*power)
    rgb *= .33+.67*min(1.,3*f.energy)
