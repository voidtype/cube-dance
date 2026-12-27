"""Oh Oh. One orange rope quoit, one mint. Each call bowls a hoop
over a bone peg, where it rattles down to rest on the previous throw.
On the drop two players throw at once. A kick bounces the pile, the
snare flicks a missed hoop off the roof. The second volley starts at
the ceiling and the giant last quoit slips over the whole square."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Oh Oh", "artist": "Noisia", "bpm": 172., "seconds": 406}
SWATCHES = {"rope":"#ff5304", "twine":"#ff9c09", "mint":"#00efbf", "bone":"#fff2c2"}
KNOBS = {"wobble":Knob(1.,0.,1.8), "bounce":Knob(1.,.1,1.6)}
PADS = {"throw":Pad("fire","rope"), "big O":Pad("fire","mint")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    top = np.flatnonzero((z>abs(x)) & (y>0) & ~cube.posts)
    # A peg has four surfaces. Opposite sides of a tilted ring land
    # at different heights until the last little rattle dies away.
    axis = (x[i]>0)*1+2*(z[i]<0)
    phase = np.arctan2(abs(x[i])-.9,abs(z[i])-.9)
    rail = np.where(abs(x[j])<abs(z[j]),x[j],z[j])
    rim = np.flatnonzero(cube.rails | cube.corners)
    angle = np.arctan2(z[rim],x[rim])
    return dict(score=Score(), hero=Hero("lead",275,605),
                x=x,y=y,z=z, i=i,j=j,top=top,axis=axis,phase=phase,
                peg=abs(z[i])>.9, rail=rail, rim=rim, angle=angle,
                corner=np.flatnonzero(cube.corners),
                count=np.zeros(4,int), colour=np.zeros((4,6),bool),
                flight=[], note=9., pitch=.45, strike=9., miss=9., clock=0.,
                big=99., start=0, hand=0, target=0, bass=0., spin=1, rounds=0)


def paint(rgb,i,tone,a):
    k = np.flatnonzero(a>.012)
    rgb[i[k]] += tone*a[k,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",275,605), flight=[], hand=0, target=0,
                 note=9., strike=9., miss=9., big=99., start=0, rounds=0, bass=0.)
        w["count"].fill(0)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w["note"] += dt
    w["clock"] += dt
    w["big"] += dt
    w["strike"] = 0. if e.kick or s.drop else w["strike"]+dt
    w["miss"] = 0. if e.snap else w["miss"]+dt
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt/.15))
    if s.drop:
        # Preserve the return volley when the deck cues straight into it.
        rounds = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            rounds = max(rounds, sum(p.kind=="chorus" and
                         (not j or phrases[j-1].kind!="chorus")
                         for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span))
        w.update(start=e.beats, flight=[], hand=0, rounds=rounds)
        w["count"][:] = (3,3,2,2) if rounds==1 else (5,4,4,5)
        w["colour"][:] = (np.arange(6)[None,:]+np.arange(4)[:,None])%2
    n = e.beats-w["start"]
    scene = (s.scene+max(0,w["rounds"]-1))%4
    fan = np.clip((12-s.since)/3,0,1)
    go = max(fan,s.drive)
    game = s.storm>.55 and s.drops>0
    pair = game or (go>.65 and n//8%2==1)
    if e.snap:
        w["spin"] *= -1
    # Once the chorus is under way, the big hoop marks the end of
    # the long exchanges. Its rebound reverses with the next verse.
    if s.drop or f.pad["big O"].pressed or (game and e.beat and n%32==28):
        w["big"] = 0.
    big = w["big"]
    k,a,b = w["strike"],w["miss"],w["bass"]
    if s.calm>6 and e.beat and n%2==0:
        w["count"][:] = np.maximum(0,w["count"]-1)
    # A pitched change inside a continuous call also earns a throw.
    call = h.note or (h.on and w["note"]>.26 and abs(h.pitch-w["pitch"])>.16)
    if call or s.drop or f.pad["throw"].pressed:
        w.update(note=0.,pitch=h.pitch)
        w["hand"] += 1
        w["target"] = target = (w["hand"]+n//16)%2
        for peg in ([target,1-target] if pair else [target]):
            # Stagger the colour of the next quoit on each peg, including
            # throws that have left the hand but are still in flight.
            queued = sum(one[0]==peg for one in w["flight"])
            mint = (int(w["count"][peg])+queued+peg)%2==1
            w["flight"].append([peg,mint,0.,.76+.39*h.pitch])
            if game:
                w["flight"].append([peg+2,not mint,-.24,1.18-.28*h.pitch])
        w["flight"] = w["flight"][-20:]
    land = []
    for one in w["flight"]:
        one[2] += dt
        peg,mint,t,duration = one
        if t>=duration:
            if w["count"][peg]>=6:
                w["count"][peg] = 1
                w["colour"][peg,0] = not mint
            w["colour"][peg,w["count"][peg]] = mint
            w["count"][peg] += 1
        else:
            land.append(one)
    w["flight"] = land
    x,y,z = w["x"],w["y"],w["z"]
    i,j,idx = w["i"],w["j"],w["axis"]
    face = idx<2
    # Bass stretches the rope. The impulse reaches each layer later,
    # so the pile opens like a spring. Later throws cling to the roof.
    ceiling = game and (w["rounds"]>=2 or scene==2) and n//16%2==0
    flip = np.where((idx%2==1) & (scene==3),-1.,1.) if game else 1.
    sign = -flip if ceiling else flip
    up = sign*y[i]
    lean = np.sin(w["phase"]+3.1*w["clock"]+idx)*f.knob["wobble"]
    jump = max(0.,1-k/1.17)
    bounce = jump*abs(np.sin(5.9*k))*.23*go*f.knob["bounce"]
    step = .243+.043*b+.037*jump
    base = -.72+bounce
    q = (up-base-.045*lean*(.3+jump))/step
    layer = np.clip(np.rint(q).astype(int),0,5)
    edge = abs(q-layer)
    width = .266+.080*b
    hoop = np.clip((width-edge)*14,0,1)*(layer<w["count"][idx])
    light = np.where(face,1.,.115+.28*go)
    fresh = layer==w["count"][idx]-1
    rope = hoop*light*(.57+.26*fresh+.14*jump)
    mint = w["colour"][idx,layer]
    paint(rgb,i,c["mint"],rope*mint)
    paint(rgb,i,c["rope"],rope*~mint)
    paint(rgb,i,c["bone"],(edge<.075)*rope*.25)
    # The peg is visible above the stack, between throws.
    shaft = face & w["peg"] & (idx==w["target"]) & (q>w["count"][idx]-.42)
    paint(rgb,i,c["bone"],shaft*(.31+.24*(1-go)))
    # A throw that hit the mat rolls away edge on. Two arcs skid along
    # the ground with the sub, from the near edge round the sides.
    u = w["rail"]
    front = z[j]>.76
    low = y[j]<0
    arc = abs(abs(u)-(.22+.41*b+.17*jump))
    skid = np.clip((.119+.12*b-arc)*21,0,1)*low
    paint(rgb,j,c["rope"],skid*(.32+.64*go)*np.where(front,1.,.49))
    paint(rgb,j,c["twine"],(arc<.08)*low*jump*go)
    # Snare: the bad throw spins back across the roof, two clear rims.
    roll = u*w["spin"]+.95-2.5*min(1.,a)
    bounce_out = abs(abs(roll)-.31)<.175
    paint(rgb,j,c["mint"],(~low)*bounce_out*go*np.clip(1.4-a,0,1)*np.where(front,1.,.46))
    g = w["corner"]
    catch = np.where(y[g]>0,max(0.,1-a*1.61),jump)
    paint(rgb,g,c["twine"],catch*go*(z[g]>0)*(.41+.41*f.cube.diagonals[g]))
    # The giant hoop encircles the top, descends with a bank on it,
    # hits the bottom and hops back. Its rope is twisted in two colours.
    if big<6:
        high = big<1.35
        r,angle = w["rim"],w["angle"]
        bank = np.sin(angle+big*2.2)
        wind = np.sin(angle*4-3*big)
        reverse = w["rounds"]>=2
        seat = (-1. if reverse else 1.)*(1. if high else -1.)
        hold = 1. if high else np.clip((big-2.4)*2,0,1)*min(1.,6-big)
        bright = (y[r]*seat>0)*hold*(.79+.20*bank)
        paint(rgb,r,c["rope"],bright*(wind>-.12))
        paint(rgb,r,c["mint"],bright*(wind<=-.12))
        t = max(0.,big-1.24)
        fall = 1-min(2.,t*t*1.22)+max(0.,.55-.43*abs(t-1.78))*float(t>1.28)*abs(np.sin(3.6*(t-1.28)))
        if reverse:
            fall = -fall
        sling = abs(y[i]-fall-.17*np.sin(2.3*big+1.7*idx))
        paint(rgb,i,c["twine"],(sling<.22)*light)
    rgb *= s.light*(.17+.83*np.clip(s.togo/8,0,1))*(1-.22*h.shine)
    # Throw in a shallow arc across the lintel, then accelerate down
    # the peg. Keep front throws bright and rear ones in the distance.
    for peg,mint,t,duration in land:
        if t<0:
            continue
        p = t/duration
        tone = c["mint" if mint else "rope"]
        if p<.35 and peg<2:
            if ceiling ^ (game and peg==1 and scene==3):
                r = j[front & low]
            else:
                r = w["top"]
            d = x[r]*(1 if peg else -1)-(-.41+3.95*p)
            paint(rgb,r,tone,(abs(d)<.38)*s.hero_light)
            paint(rgb,r,c["bone"],(abs(d)<.13)*s.hero_light)
        else:
            r = np.flatnonzero(idx==peg)
            v = max(0.,(p-.27)/.73)
            gap = max(.13,.86-(base+step*min(5,w["count"][peg])))
            center = .86-gap*v*v
            d = abs(up[r]-center-.127*lean[r]*(1-p))
            power = s.hero_light*(1. if peg<2 else .42)
            paint(rgb,i[r],tone,(d<.188)*power)
            paint(rgb,i[r],c["bone"],(d<.051)*power*.91)
    rgb *= .24+.76*min(1.,3.5*f.energy)
