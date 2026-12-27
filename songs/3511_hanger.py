"""What I Might Do. A brass knob turns at every syllable. The sign nearly
flips, revealing a sliver of raspberry, then falls back to green. Bass tugs
its tail while a kick lets the light under the door and claps knock twice.
At the drop the card finally flips and swings around the punched hole.
The second drop passes the decision down both sides of a hotel corridor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "What I Might Do - Club Mix", "artist": "Ben Pearce", "bpm": 122.0, "seconds": 389}
SWATCHES = {"vacant":"#00d8ab","deep":"#006958","busy":"#ec015d",
            "brass":"#ffb348","glint":"#fff0ae"}
KNOBS = {"swing":Knob(1.,.15,1.6), "card":Knob(1.,.65,1.3)}
PADS = {"turn":Pad("fire","brass"), "privacy":Pad("toggle","busy")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unfold the front frame at twelve o'clock. Two signs can swing across
    # a corner without changing speed or jumping to a different strip.
    r = np.maximum(abs(x),abs(y))
    a,b = abs(x)/r,y/r
    arc = np.where(b>a,a,np.where(b< -a,4-a,2-b))
    front = np.flatnonzero(z>.76)
    hall = np.flatnonzero(cube.rails & (abs(z)<.76) & (abs(x)>.77))
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),hero=Hero("voice",274,720),front=front,hall=hall,rear=rear,
                arc=arc[front],left=x[front]<0, outer=r[front]>.92, diag=cube.diagonals[front],
                x=x,y=y,z=z, age=10.,snap=10.,kick=10.,time=0.,knob=0.,goal=0.,
                side=0,change=0,drop=0,turn=10.,start=0,low=0.,bass=0.,pitch=.4,
                twist=0.,swing=0.,flip=0,knock=0)


def add(rgb,i,col,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",274,720),age=10.,snap=10.,kick=10.,time=0.,knob=0.,goal=0.,
                 side=0,change=0,drop=0,turn=10.,start=0,low=0.,bass=0.,pitch=.4,
                 twist=0.,swing=0.,flip=0,knock=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,side=0,turn=0.,flip=1,twist=1.)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["drop"] = max(1,sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                                  for i,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.1*s.span))
    v["time"] += dt
    t = v["time"]
    n = e.beats-v["start"]
    act = (s.scene + (v["drop"]>1))%4
    blast = min(1.,max(0.,(12-s.since)/3))
    go = max(blast,s.drive,.55*e.drive)
    twin = v["drop"]>=2 and s.storm>.46
    v["age"] += dt
    v["turn"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["knock"] ^= 1
    if f.pad["turn"].pressed or e.beat and n%8==0 and s.storm>.57 and s.since>4:
        v.update(turn=0.,flip=1-v["flip"])
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.35):
        v.update(age=0.,pitch=h.pitch,change=v["change"]+1)
        v["goal"] = (-1 if v["change"]%2 else 1)*(.08+.34*h.pitch)
    if e.beat and n%16==0 and s.since>3:
        v["side"] ^= 1
    v["knob"] += (v["goal"]-v["knob"])*(1-np.exp(-dt/.115))
    low = min(1.,max(e.rumble,f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-dt/.095))
    v["bass"] += (v["low"]-v["bass"])*(1-np.exp(-dt/.4))
    bass = v["low"]
    tug = bass-v["bass"]
    voice = max(np.exp(-v["age"]/.43),h.level)
    v["swing"] += dt*(.43+1.12*go+.6*tug)
    flip = v["flip"] if s.storm>.51 or v["turn"]<4 else 0
    if f.pad["privacy"].active:
        flip = 1-flip
    v["twist"] += (flip-v["twist"])*(1-np.exp(-dt/.23))
    k,snap = v["kick"],v["snap"]
    # Sound under the door. Two shutters kick apart from the centre,
    # disclosing a brass line with a deep green reflection on the parquet.
    i,p = v["front"],v["arc"]
    left = v["left"]
    other = left==bool(v["side"])
    floor = 4-p
    hit = max(0.,1-k/1.04)
    slit = .14+.8*min(1.,k*2.3)
    add(rgb,i,c["brass"],(abs(floor-slit)<.19+.09*bass)*hit*(.48+.52*go))
    add(rgb,i,c["deep"],(floor<.26+.75*bass)*v["outer"]*(.5+.47*go))
    # Clap on the two panels of the door. At the offbeat the little
    # brass numbers catch the light in sequence down the corridor.
    d = p if v["knock"] else floor
    mark = abs(d-(.32+1.52*min(1.,snap*1.55)))
    add(rgb,i,c["busy"],(mark<.26)*max(0.,1-snap)*(.44+.56*go))
    add(rgb,i,c["brass"],(abs(mark-.34)<.074)*max(0.,1-snap)*go)
    j = v["hall"]
    z = v["z"][j]
    doors = (z+.75)*2
    row = abs(doors-np.rint(doors))
    glint = max(0.,1-abs(f.audio.beat-.52)*5)*e.air
    down = v["y"][j]<0
    wave = abs(z-.72+min(1.8,1.65*k))
    add(rgb,j,c["vacant"],(wave<.24)*down*hit*go)
    add(rgb,j,c["brass"],(row<.12)*(~down)*glint)
    if twin or blast:
        # Reflections turn one door at a time, the farthest one last.
        rot = (t*.49+.31*np.rint(doors)) if twin else v["turn"]-.38*(1-z)
        face = np.sin(rot*np.pi)
        add(rgb,j,c["busy"],(face>.23)*(row<.23)*go*.58)
        add(rgb,j,c["vacant"],(face<-.23)*(row<.19)*go*.48)
    j = v["rear"]
    echo = abs(v["y"][j]-.51*np.sin(v["swing"]+v["x"][j]))<.27+.10*blast
    add(rgb,j,c["deep"],echo*(.4+.38*bass)*go)
    rgb *= 1-.36*voice

    # The hanger. A black hole surrounded by a gold ring, a heavy printed
    # face with a ruled margin, and a dog-ear peeling up in the other colour.
    for right in (False,True):
        take = other==right
        off = .57*right if twin else 0.
        wobble = np.sin(v["swing"]-off+(.5*np.pi if act==2 else 0.))
        pivot = .96+.57*v["knob"]+.435*wobble*f.knob["swing"]
        if twin:
            pivot += .22*np.sin(t*1.57+off*4)
        if act==3:
            pivot += .42*np.sin(t*.37)
        u = p-pivot
        second = twin or (s.storm>.53 and n//8%2==1) or blast>.1
        scale = 1. if not right else (.86 if second else .34+.27*go)
        turn = v["twist"] if not right or not twin else 1-v["twist"]
        if right and twin and v["turn"]<off:
            turn = v["twist"]
        edge = abs(turn-.5)*2
        length = (1.10+.72*bass+.42*tug+.32*blast)*f.knob["card"]
        if right and not second:
            length *= .56
            pivot += .37
            u = p-pivot
        length *= (.69+.31*edge)*(.91+.12*wobble)
        if right and ((act==2 and not twin) or (twin and act!=3)):
            # Second drop. The latch below answers the one above.

            u = (4-p)-pivot
        length *= .54+.46*min(1.,max(0.,s.togo/8))
        end = length-u
        peel = .075+.34*voice+.24*(1-edge)
        face = take & (u>-.33) & (end>peel) & (abs(u)>.195)
        if right and not second:
            face &= v["outer"]
        a = c["vacant"]*(1-turn)+c["busy"]*turn
        b = c["busy"]*(1-turn)+c["vacant"]*turn
        weight = (.45+.32*go+.26*blast)*scale
        print_ = (1-.66*v["diag"])*(.68+.32*v["outer"])*(abs(end-.65)>.066)
        add(rgb,i,a,face*print_*weight)
        add(rgb,i,b,take*(end>=0)*(end<=peel)*weight)
        rim = take & (abs(abs(u)-.18)<.069)
        add(rgb,i,c["brass"],rim*scale*(.67+.39*voice))
        # A sharp quarter turn, and the underside of the knob catches light.
        spot = .145*np.sin(7*v["knob"]+2*voice)
        add(rgb,i,c["glint"],take*(abs(u-spot)<.096)*scale*(.35+.95*voice))
    rgb *= (.25+.75*min(1.,f.energy*4))*s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
