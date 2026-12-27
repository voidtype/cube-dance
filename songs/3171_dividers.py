"""The Golden Section. A gold rule on the sill, nicked in ivory at .618.
Its short end swings up, gets cut itself and swings again. The lead moves
the blade one division at a time. Bass draws the dividers apart, kick seats
the hinges, snare sends cuttings skimming backwards. In the hush the rule
folds back onto itself. The drop unfolds the pieces in reverse, through the
corners until the long arm overflows the frame. The return is a double fan."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Golden Section", "artist": "Technimatic", "bpm": 175.0, "seconds": 332}
SWATCHES = {"leaf": "#ffc52a", "brass": "#b26209", "nick": "#fffde1", "rim": "#ffe488"}
KNOBS = {"reach": Knob(1., .62, 1.28), "blade": Knob(1., .5, 2.)}
PADS = {"unfold": Pad("fire", "leaf"), "mirror": Pad("toggle", "nick")}
G = (np.sqrt(5)-1)/2


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype('f').T
    # Front perimeter in edges, zero at the left end of the sill.
    r = np.maximum(np.maximum(abs(x),abs(y)), .001)
    u, v = x/r, y/r
    arc = np.where(abs(v)>abs(u),np.where(v<0,1+u,5-u),np.where(u>0,3+v,7-v))*.5
    front = np.flatnonzero(z>.78)
    side = np.flatnonzero((abs(z)<=.78)&cube.rails&(abs(x)>.78))
    rear = np.flatnonzero(z<-.78)
    return dict(hero=Hero("lead",315,921),score=Score(),arc=arc,front=front,side=side,rear=rear,
                depth=(.8-z[side])/1.6, diagonal=x[side]*y[side]>0,
                outer=(np.maximum(abs(x),abs(y))>.965), lace=cube.diagonals,
                age=99., k=9., snap=9., hand=0., goal=0., mark=0, tone=.5,
                note=9., last=0, second=False, swing=0., bass=0., t=0., pair=False)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",315,921),age=99.,k=9.,snap=9.,hand=0.,goal=0.,
                 note=9.,mark=0,last=0,second=False,swing=0.,bass=0.,t=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        a.update(last=e.beats,second=s.drops>1,goal=0.,hand=0.,mark=0)
        if f.track and f.track.phrase:
            a["second"] |= any(p.kind=="chorus" and p.time < f.track.phrase.time
                               for p in f.track.phrases)
    a["age"] = 0. if s.drop or f.pad["unfold"].pressed else a["age"]+b
    age = a["age"]
    fan = np.clip((12-age)/4,0,1)
    go = max(fan,s.drive)
    n = e.beats-a["last"]
    act = (s.scene+2*a["second"])%4
    a["t"] += b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.19))
    bass = a["bass"]
    a["k"] = 0. if e.kick or s.drop else a["k"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    if e.snap:
        a["pair"] = not a["pair"]
    a["note"] += b
    if h.note or (h.on and abs(h.pitch-a["tone"])>.17 and a["note"]>.32):
        a.update(note=0.,tone=h.pitch,mark=(a["mark"]+1)%4)
    if e.beat and go>.4 and n and n% (4 if act==1 else 8)==0 and age>7:
        a["goal"] += 1 if n//16%2==0 else -1
    a["hand"] += (a["goal"]-a["hand"])*(1-np.exp(-b/.23))
    # A hinged end seen edge-on shortens to a point, then appears
    # on the neighbouring edge. Its two projections share one pivot.
    a["swing"] += b*(.17+.34*go+.18*h.level)
    angle = np.pi*(.25-.25*np.cos(np.pi*a["swing"]))
    fold = np.sin(angle)
    k, snap = a["k"], a["snap"]
    hit = np.exp(-k/.38)
    sing = max(np.exp(-a["note"]/.48), h.level)
    reverse = f.pad["mirror"].active ^ bool(n//32%2)
    sign = -1 if reverse else 1
    turn = a["hand"]
    pull = min(1., max(0., s.togo/8))
    level = (.55+.28*go+.39*fan)*s.light*(.23+.77*pull)
    # Early on there is only one rule. In the break the echoes
    # fold back into the sill, one division still ticking above it.
    many = min(1., s.opened/18) if not s.drops else 1.
    open_ = max(fan,many*go)
    i = a["front"]
    p = (sign*a["arc"][i]-turn)%4
    edge = p.astype(int)%4
    u = (p-edge).astype("f")
    # Long pieces face one way. On the second opening two hinges
    # unfold towards each other, leaving a dark V in the middle.
    paired = a["second"] ^ bool(n//16%2)
    if paired:
        u = np.where(edge%2==1,1-u,u)
    if act==3:
        u = np.where(edge>=2,1-u,u)
    # Unfold in golden powers. Each arm is the previous length
    # divided by .618. The last one extends beyond the visible rule.
    order = (3-edge) if not paired else abs(2-edge)
    travel = np.clip((age-.54*order)*1.7,0,1)
    extension = np.sin(travel*np.pi/2)
    length = (.37+.19*bass+.11*hit+.09*fold)*f.knob["reach"]
    stop = length * np.where(edge%2, .78+.28*fold,1.)
    if age<12:
        reach = (.22+.88*G**(3-order))*extension
        stop = (1-fan)*stop+fan*(reach+.24+.15*hit)
    stop = np.where(edge==0,stop*open_+(1-open_)*(.618+.382*np.cos(angle)),stop)
    stop = np.where(edge==1,stop*open_+(1-open_)*.382*fold,stop)
    visible = np.where(edge==0,1.,np.where(edge==1,.79,open_))
    metal = np.where((u<stop)&(u>.032),1.,0.) * visible
    # Keep clean air around every cut. A darker leaf beyond the cut
    # actually pivots during the kick instead of dimming in place.
    pos = np.minimum(1.,stop)*G
    pos = np.where((edge==0)&(open_<.35),G,pos)
    blade = (edge==a["mark"]) | ((open_<.4)&(edge==0))
    wide = (.012+blade*(.034+.062*sing))*f.knob["blade"]
    gap = abs(u-pos)
    metal *= gap>wide+.026+.033*blade
    if paired:
        # Paired arms hinge at the middle of the rail instead. Scalp
        # their ends at the corners, exposing the ivory blade between.
        metal *= np.minimum(u,1-u)>.115
    outside = a["outer"][i]
    metal *= np.where(outside | (open_>.36),1.,.23)
    after = u>pos
    gold = (metal*level*(~after)*(.78+.40*bass))[:,None]*c["leaf"]
    gold += (metal*level*after*(.76+.55*hit))[:,None]*c["brass"]
    # Hammer heads at the joints drive into both arms.
    hinge = np.minimum(u,1-u)
    head = (hinge<(.045+.18*hit))*(.22+.86*hit)*open_
    if paired:
        head = (abs(u-.5)<.046+.17*hit)*open_*(.37+.7*hit)*(gap>wide+.04)
    else:
        head *= np.where(a["lace"][i],.20,.72)
    gold += (head*level)[:,None]*c["leaf"]
    # The opposite impression in the mould, visible through the gap.
    j = a["rear"]
    q = (a["arc"][j]*sign+turn+.5*int(paired))%4
    slot = q%1
    active = (q.astype(int)%2==n//8%2) | (fan>.5)
    shadow = (abs(slot-(.78-.36*bass))<.105+.065*fan)*active
    rgb[j] += (shadow*go*level*.73)[:,None]*c["brass"]
    # Clap shears off a short section. The two cuttings on opposite
    # diagonals tumble end for end as they fly towards the back.
    j = a["side"]
    lag = a["depth"]-1.48*snap
    chip = (abs(lag)<.16+.09*abs(np.cos(8*snap))) & (a["diagonal"]==a["pair"])
    rgb[j] += (chip*max(0.,1-snap)*level)[:,None]*c["nick"]
    if fan or go>.45:
        ruler = abs(a["depth"]-G*bass)<(.092+.086*fan)
        rgb[j] += (ruler*level*go*(.7+.32*e.air))[:,None]*c["leaf"]
    # The nick lands last and throws a finer ivory splinter on the
    # next short section. Each lead attack gets a new face of the cut.
    light = s.hero_light*(.5+.5*pull)
    cut = (gap<wide)*visible*(.42+blade*(.56+sing))
    split = abs(u-pos-(1-G)*pos*fold)<.024
    rgb[i] += gold+((cut+split*blade*sing)*light)[:,None]*c["nick"]
    rgb *= min(1.,.17+f.energy*3)
