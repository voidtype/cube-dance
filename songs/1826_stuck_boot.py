"""Stamp Out. A crouching red figure stamps around a heap of spun gold.
His heel dents the coils and the growl winds them tighter. At the drop
a boot goes through the floor. The snare yanks him up by the collar until
he tears into two halves running in opposite directions on a gold thread.
Later it is the roof he stamps through, then he falls between two holes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stamp Out - Original Mix", "artist": "Noisia", "bpm": 172.0, "seconds": 341}
SWATCHES = {"coat":"#f80703", "heel":"#ff5224", "coin":"#ff9909"}
KNOBS = {"hop": Knob(1.,.35,1.55), "spool": Knob(1.,.5,1.4)}
PADS = {"stamp": Pad("fire","heel"), "tear": Pad("fire","coat")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Signed distance around the proscenium, measured from the trapdoor.
    axis = np.abs(cube.xyz).argmin(1)
    arc = np.where(axis==1,np.sign(x)*(2+y),np.where(y<0,x,4*np.sign(x)-x))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1.,1.)
    depth = (axis==2)&~cube.corners
    return dict(score=Score(), hero=Hero("bass",49,235), arc=arc, lane=lane,
                z=z, y=y, x=x, depth=depth, front=(z>0)&~depth, diagonal=cube.diagonals,
                step=0, kick=9., pull=9., start=0, act=0, tear=99., growl=9., wind=0.,
                pos=-1., target=-1., here=-1., low=0., clock=0., tug=1, pitch=0.)


def render(f, rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(step=0,kick=9.,pull=9.,start=0,act=0,tear=99.,growl=9.,wind=0.,
                 pos=-1.,target=-1.,here=-1.,low=0.,hero=Hero("bass",49,235))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w["clock"] += dt
    if s.drop:
        w.update(start=e.beats, step=0, act=s.drops, pos=0., here=0., target=0.)
        if f.track and f.track.phrase:
            w["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-w["start"]
    act = w["act"]
    big = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,big)
    w["tear"] = 0. if f.pad["tear"].pressed else w["tear"]+dt
    w["growl"] += dt
    if h.note:
        w.update(growl=0.,pitch=h.pitch)
    if e.snap:
        w.update(pull=0.,tug=-w["tug"])
    else:
        w["pull"] += dt
    if e.kick or s.drop or f.pad["stamp"].pressed:
        w["step"] += 1
        w["kick"] = 0.
        # Alternating short and long steps around the heap.
        w["here"] = w["pos"]
        w["target"] = (-.46,.28,1.,.52,-.36,-1.,-.67,1.)[w["step"]%8]
    else:
        w["kick"] += dt
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-dt/.13))
    low = w["low"]
    w["wind"] += dt*(.18+.83*low+.44*h.level)
    foot, pull = w["kick"], w["pull"]
    stamp = np.exp(-foot/.46)
    yank = min(1.,pull*7)*np.exp(-pull/1.02)*1.45
    bite = np.exp(-w["growl"]/.56)
    hop = min(1.,foot/1.04)
    w["pos"] = w["here"]+(w["target"]-w["here"])*hop*hop*(3-2*hop)
    jam = act>0 and (s.storm>.56 or big>0)
    cycle = s.since%16 if jam else 99.
    if w["tear"]<6:
        cycle = 4+w["tear"]
    broken = cycle<12
    flip = (act in (2,4) or (act>=3 and n//16%2)) and jam
    q = w["arc"]
    if flip:
        q = np.sign(q)*(4-abs(q))
    r,depth,z,lane = np.abs(q),w["depth"],w["z"],w["lane"]
    back = np.where(w["front"],1.,.075+.14*big).astype(np.float32)
    wall = back*~depth
    # On the bass the spun thread tightens and piles up on both jambs.
    # The stamp kicks a kink out from under the boot along the side beams.
    skew = lane*.087
    loops = (r+skew)*(1.6+.81*h.pitch)+w["wind"]*.62
    winding = np.abs(loops-np.rint(loops))
    length = (1.18+.77*low+.45*h.level+.5*big)*f.knob["spool"]
    silk = (winding<.102+.091*low)&(r<length)
    gold = silk*wall*(.57+.29*h.level+.19*bite)
    gold += ((r<1.07)&(winding<.28))*wall*.35
    # Long coils behind the gold heap, paid out by each low onset.
    reel = z*1.65+w["wind"]-.32*lane
    floor = w["y"]>0 if flip else w["y"]<0
    coil = (abs(reel-np.rint(reel))<.07+.105*low)&depth&floor
    gold += coil*(.33+.45*go)
    kick = np.abs(1-z-2.8*foot)
    orange = (kick<.32)*depth*(floor | (n//8%2==1))*(.46+.54*go)
    # Snare wrenches a cord across the overhead beam, then it whips back.
    hand = w["tug"]*(1-1.95*yank)
    cord = abs(w["x"]-hand)
    tug = (r>2.93)&(cord<.32)&~depth
    gold += tug*back*(.16+.75*yank)
    if not broken:
        # A seated coat with a black belt, pointed cap and outsize boot.
        place = w["pos"]*(1-e.lift)
        direction = 1 if place>=0 else -1
        lift = 4*hop*(1-hop)*w["here"]**2*f.knob["hop"]
        heel = place+direction*lift*.77
        d = (q-heel)*direction
        tall = .75+.48*go+.40*yank-.26*stamp
        body = (d>-.28)&(d<tall)&(abs(d-tall*.63)>.058)
        red = body*wall*(.74+.32*stamp)
        orange += (d<.05)*(d>-.31)*wall*(.82+.3*stamp)
        gold += (abs(d-tall*.68)<.06)*wall
        # Growl unspools a taut thread from his cap across to the other post.
        thread = (r>1.1)&(r<1.35+1.52*low)&(winding<.33)&(q*direction<0)
        gold += thread*wall*(.23+.47*bite+.22*h.level)
    else:
        # Fresh black splinters on the floor. One red stocking stretches
        # horribly on the backbeat, then the coat rips on the fourth beat.
        hole = .26+.31*(1-np.exp(-cycle*1.3))+.13*stamp+.16*lane
        fracture = (r<hole)&~depth
        gold[fracture] = 0.
        orange += (abs(r-hole)<.10)*wall*(.65+.36*stamp)
        reach = 1.02+1.25*yank+.38*h.level+.30*big
        if cycle<4:
            a = r-hole
            caught = (a>0)&(a<reach*np.where(q*w["tug"]>0,1.,.57))
            red = wall*caught
            orange += (a>0)*(a<.36)*wall
            red += depth*(abs(z-.53)<.29+.19*stamp)*(.46+.39*go)
        else:
            # The halves rush from the hole to the crown and rebound.
            travel = (cycle-4)/4
            if act>=3:
                travel *= 2
            run = 1-abs(1-travel%2)
            lead = .83+2.66*run+.41*yank*np.sign(q)*w["tug"]
            d = r-lead
            red = (abs(d)<.42+.29*low+.26*big)*wall
            orange += (abs(d-.37)<.14)*wall
            strand = (r>hole)&(r<lead-.53)&(np.cos(14*r-w["wind"]*4)>.05)
            gold += strand*wall*.86
            if act>=3:
                red += (kick<.35)*depth*.82
    # The bass makes a hot gold buckle jump to a new point on the coat.
    buckle = (red>.31)&(abs(r-(.86+1.98*w["pitch"]+.32*yank))<.21+.12*bite)
    red[buckle] *= .19
    gold *= 1-.93*np.minimum(red,1.)
    gold += buckle*(.48+.63*bite)
    red += w["diagonal"]*(z>0)*go*(.10+.68*stamp)*(floor | (n//8%2==1))
    gain = (.64+.31*go+.24*big)*s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    for k in range(3):
        rgb[:,k] += gain*(c["coat"][k]*red+c["heel"][k]*orange+c["coin"][k]*gold)
    rgb *= min(1.,.21+3*f.energy)
