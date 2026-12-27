"""Rock horns against the barrier. Two crooked violet fingers flex over a studded
wristband. One lime nail catches each squeal, its partner answers the next.
The fist clenches before the drop, then punches to the roof. A second crowd
answers from behind, then from overhead, then they trade places on the backbeat.
In the break only the waving fingertips and a loose bracelet remain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rock That Beat", "artist": "Far Too Loud", "bpm": 130.0, "seconds": 427}
SWATCHES = {"skin": "#8422ff", "nail": "#baff05", "stud": "#f3ffd1", "leather": "#5511bc"}
KNOBS = {"reach": Knob(1, .55, 1.3), "studs": Knob(1, .4, 1.7)}
PADS = {"punch": Pad("fire", "nail"), "invert": Pad("toggle", "skin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Include the wrist and fingertip joints but leave the rails between hands free.
    post = (abs(x)>.79) & (abs(z)>.79)
    band = (abs(y)>.79) & (abs(z)>.79) & ~post
    side = ~(post | band)
    i,j,k = map(np.flatnonzero,(post,band,side))
    return dict(hero=Hero("lead",355,1350), score=Score(), digit=(i,(y[i]+1)*.5,
                np.sign(x[i]),z[i]>0,cube.diagonals[i]), band=(j,x[j],y[j]>0,z[j]>0),
                pit=(k,z[k],x[k]>0,y[k]>0), time=0., punch=9., clap=9., pick=9.,
                hit=1, pitch=.5, base=0, low=0., twist=0., turn=1, manual=9., crowd=0)


def paint(rgb, idx, tone, amount):
    on = np.flatnonzero(amount>.015)
    rgb[idx[on]] += tone*amount[on,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",355,1350), punch=9., clap=9., pick=9., manual=9.,
                 twist=0., low=0., base=0, time=0., crowd=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats, turn=1, crowd=s.drops)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["crowd"] = max(1, sum(p.kind=="chorus" and (not a or parts[a-1].kind!="chorus")
                                    for a,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["base"]
    act = (s.scene+max(0,v["crowd"]-1))%4
    echo,swap = n//8%2,n//16%2
    v["time"] += b
    v["manual"] = 0. if f.pad["punch"].pressed else v["manual"]+b
    v["punch"] = 0. if e.kick or s.drop else v["punch"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["pick"]>.24):
        v.update(pick=0., hit=-v["hit"], pitch=h.pitch)
    else:
        v["pick"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    v["twist"] += ((-1 if echo else 1)*(.16+.55*v["low"])*s.drive+.05)*b
    launch = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,launch)
    big = max(launch, s.storm*go)
    kick = min(v["manual"],v["punch"])
    fist = max(0.,1-kick*1.28)**2
    crack = max(0.,1-v["clap"]*1.35)
    bite = max(np.exp(-v["pick"]/.42), h.level*.65)
    squeeze = max(0.,1-s.togo/8)
    force = max(launch, float(v["manual"]<.8))
    # Successive crowds lift in unison, head to head, then on alternate downbeats.
    inverted = (s.drops>0 and ((act==2 and swap==0) or (act==3 and n//4%2==0)))
    inverted ^= f.pad["invert"].active
    i,t,hand,front,lace = v["digit"]
    flipped = np.where(front,inverted,inverted ^ (act in (1,3) or bool(swap)))
    u = np.where(flipped,1-t,t)
    lead = hand==v["hit"]
    wave = np.sin(v["time"]*(.57 if go<.4 else 1.55))
    rock = hand*(.13*wave+.12*crack*v["turn"])*(-1 if echo else 1)
    bend = (.24+.21*go+.19*v["low"]+rock + .37*fist + .19*lead*bite
            + .17*v["pitch"]*lead + .13*big)
    if act==1:
        bend += .15*np.where(front,1,-1)*wave
    elif act==3:
        bend -= .22*(~lead)*(1-fist)
    tip = np.clip((bend*f.knob["reach"])*(1-.61*squeeze),.18,.98)
    tip += (1-tip)*force*(.20+.42*lead+.38*fist)
    gap = tip-u
    # Black creases move with the joints. The fingers uncurl from their bases.
    knuckle = abs(u-.47*tip)<.032
    second = abs(u-.72*tip)<.023
    body = (gap>.085) & ~knuckle & ~second & (~lace | (force>.7))
    answer = (hand == (-1 if echo else 1)) & ((big>.39) | (go>.6))
    power = np.where(front,1.,answer*(.13+.34*big)).astype(np.float32)
    paint(rgb,i,c["skin"],body*power*(.36+.31*go+.22*fist+.19*force)*(.56+.44*(u>.14))*(front | (u>.28)))
    nail = (gap>-.038)&(gap<.091+.04*lead)
    paint(rgb,i,c["nail"],nail*power*(.44+.37*go+.33*force))
    # Kick buckles the band out from the centre, bass drags the studs sideways.
    j,x,high,near = v["band"]
    wrist = high==np.where(near,inverted,inverted ^ (act in (1,3) or bool(swap)))
    cuff = wrist*(near | ((big>.65) & (abs(x)<.55)))
    tooth = np.abs((x*(3+swap)+v["twist"]+.5)%1-.5)
    buckle = abs(x)<.14+.44*fist
    paint(rgb,j,c["leather"],cuff*(.54+.46*go)*(tooth>.28))
    paint(rgb,j,c["stud"],cuff*(tooth<.127*f.knob["studs"])*(.36+.41*go))
    paint(rgb,j,c["nail"],cuff*buckle*(.42+.58*fist))
    # The slap breaks across the open side of the hand and knocks the barrier back.
    cut = x*v["turn"] if not swap else abs(x)*2-.75
    slash = abs(cut+.74-2.65*min(.6,v["clap"]))<.32
    paint(rgb,j,c["nail"],(~wrist)*slash*crack*near*1.15*(.4+.6*go))
    k,z,right,up = v["pit"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["punch"]%1
    hats = max(0.,1-abs(phase-.52)*5)*min(1.,e.air*3)
    rail = (up==inverted) ^ (right & bool(swap))
    shove = abs(z-.8+2.7*v["clap"])<.38
    paint(rgb,k,c["skin"],shove*(right==bool(echo))*min(1.,2*crack)*(.24+.76*go))
    studs = abs((z*3-v["twist"])%1-.5)<.105
    paint(rgb,k,c["stud"],studs*hats*(~rail)*.88)
    # A row of fists deeper in the pit, swelling up in answer to the front pair.
    beat = z+v["twist"]*(1 if act<2 else -1)
    row = abs((beat*(1.4+.55*echo))%1-.5)<.12+.115*v["low"]
    paint(rgb,k,c["skin"],rail*row*(.16+.39*go+.25*big)*(right | (big>.45)))
    paint(rgb,k,c["nail"],(~rail)*row*force*.87*(z>0))
    rgb *= s.light*(1-.75*squeeze)
    # A note catches just one nail. Its pitch also places a ring below that nail.
    ring = abs(u-tip*(.30+.37*v["pitch"]))<.05
    paint(rgb,i,c["stud"],(nail|ring)*lead*front*bite*s.hero_light*1.15)
    rgb *= min(1.,.20+3.3*f.energy)
