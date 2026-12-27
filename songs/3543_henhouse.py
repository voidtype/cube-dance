"""He Not In. A fox with a white brush sniffs along the crack under a slatted door.
The bass moves his muzzle, the clap knocks twice, pairs of eyes peek through.
The door falls flat on the kick at the drop. All the hens were on the roof!
The squawk throws a notched scarlet comb across the lintel. Each new raid
sets the flock off differently, down the posts, in two files, then upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "He Not In", "artist": "Chicken Lips", "bpm": 126.02, "seconds": 511}
SWATCHES = {"fox": "#ff4806", "straw": "#ffc52c", "comb": "#ff0326",
            "birch": "#9b2910", "egg": "#fff3c1"}
KNOBS = {"Brush": Knob(1, .45, 1.65), "Flutter": Knob(1, .4, 1.7)}
PADS = {"Knock": Pad("fire", "straw"), "Roost": Pad("hold", "comb")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unroll the lower front U, then continue up each jamb.
    path = np.where(cube.posts, np.sign(x)*(2+y), x)
    path = np.where(cube.corners, np.sign(x)*np.where(y>0, 3., 1.), path)
    front = np.flatnonzero((z>.79) & ((y<0) | cube.posts | cube.corners))
    return dict(score=Score(), lead=Hero("lead", 312, 1388), bass=Hero("bass", 77, 255),
                x=x, y=y, z=z, front=front, path=path[front], post=np.flatnonzero(cube.posts),
                beam=np.where(abs(x)<abs(z), x, z), roof=np.flatnonzero(cube.rails & (y>0)),
                sill=np.flatnonzero(cube.rails & (y<0)), eyes=np.flatnonzero(cube.corners),
                lintel=np.flatnonzero((z>.79)&(y>.79)), outer=(abs(y)>.91),
                tick=0., trot=0., pounce=0., step=0, squawk=0, crow=8., knock=8.,
                boot=8., start=0, flap=0., side=1, low=0., hole=0.)


def put(rgb, i, col, a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",312,1388), bass=Hero("bass",77,255), start=0,
                 step=0, knock=8., boot=8., crow=8., pounce=0., trot=0., hole=0.)
    h, b = v["lead"], v["bass"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    b.hear(f.audio, e, f.dt, s.span)
    if s.drop:
        v.update(start=e.beats, trot=0., step=0, pounce=0., squawk=0)
    n = e.beats-v["start"]
    scene = (s.scene + max(0,s.drops-1))%5
    turn, split = n//8%2, n//16%2
    raid = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive, raid)
    up = f.pad["Roost"].held or raid or (s.drops and s.storm>.61 and s.drive>.38)
    v["tick"] += dt
    v["boot"] = 0. if e.kick or s.drop else v["boot"]+dt
    v["knock"] += dt
    if e.snap or f.pad["Knock"].pressed:
        v["side"] *= -1
        v["knock"] = 0.
    v["crow"] += dt
    if h.note or s.drop:
        v["squawk"] += 1
        v["crow"] = 0.
    k, rap = v["boot"], v["knock"]
    low = max(e.rumble, b.level)
    v["low"] += (low-v["low"])*(1-np.exp(-dt/.12))
    low = v["low"]
    if b.note:
        v["pounce"] += (.36+.36*b.pitch)*(1+.38*split)
        v["step"] += 1
    hop = v["pounce"]*(1-np.exp(-dt/.105))
    v["pounce"] -= hop
    v["trot"] += hop+dt*(.17+.42*low)
    v["flap"] += dt*f.knob["Flutter"]*(.22+.22*go+.23*e.air)
    v["hole"] += (float(bool(up))-v["hole"])*(1-np.exp(-dt/.34))
    open_ = v["hole"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,3*e.air)*max(0.,1-abs(phase-.52)*4)
    x,y,z = v["x"],v["y"],v["z"]
    # The latch is on one jamb. Knock rebounds across to the other.
    i = v["post"]
    a, rear = y[i], z[i]<0
    near = np.where(rear, .46*((x[i]>0)==bool(turn)) if up else 0., 1.)
    delay = (x[i]*v["side"]<0)*.24
    ring = abs(a-(.21 if turn else -.18))
    bang = np.clip(1.2-abs(ring-(rap-delay)*1.93)*6,0,1)*(rap>=delay)
    height = 1.-2*min(1.,s.since*1.65)**2 if up else 1.
    plank = (a<height)*((a*3+.13*e.thump+.12*x[i])%1<.49)
    if not up or height>-1:
        put(rgb,i,c["birch"],plank*near*(.49+.31*go+.32*e.thump))
        peep = (abs((a*2.2+.3*turn)%1-.5)<.115)*(abs(a-.38*np.sin(v["tick"]*.83))<.5)
        put(rgb,i,c["egg"],peep*near*(.3+.6*h.level)*(rap>.5))
    if up and s.since>.52:
        # Escaping in files. One side flies out while the other comes home.
        direction = np.sign(x[i]) if scene in (1,4) else 1.
        off = a*direction if scene!=2 else abs(a)
        flock = (off*(1.5+.5*split)+v["flap"]*(1-2*turn)+.38*rear)%1
        put(rgb,i,c["straw"],(flock<.25+.12*low)*near*(.48+.32*low+.18*raid))
        put(rgb,i,c["comb"],(flock>.83)*near*(.58+.4*e.thump))
    put(rgb,i,c["egg"],bang*near*(.73+.22*go))
    # As it falls the planks reappear on the floor, hinged at the front.
    i = v["sill"]
    u = v["beam"][i]
    tread = abs(u) if not split else abs(u+.24*np.sign(x[i]))
    pound = np.clip((.29-abs(tread-.9+min(1.,k*1.7)))*22,0,1)*max(0.,1-k)
    gap = (z[i]>.79)*(abs(u)<.32+.51*low)*(1-.85*max(0.,1-rap*3))
    wood = ((u*2.8+.4*e.thump)%1<.44)*(z[i]>height)*(z[i]>-.78)
    put(rgb,i,c["straw"],gap*(1-open_)*.58 + pound*(.38+.56*go)*(z[i]>-.36))
    put(rgb,i,c["fox"],wood*open_*(.44+.38*e.thump))
    # Forty hens in four rows, heads and wings on separate strips.
    i = v["roof"]
    u = v["beam"][i]
    row = (u*5+v["flap"]*np.where((x[i]>0)&bool(split),-1.,1.))%1
    fill = (row<.27+.15*hat) & (v["outer"][i] | (row<.13))
    roost = np.where(z[i]>.72, .93, .65*((x[i]>0)==bool(turn))*(z[i]>-.67))
    put(rgb,i,c["egg"],fill*roost*(.29+.65*open_+.2*hat))
    put(rgb,i,c["straw"],(row>.71)*roost*(open_*.78+hat*.43))
    i = v["eyes"]
    wink = ((x[i]*y[i]>0)==bool(turn)) & (z[i]>0)
    put(rgb,i,c["comb"],f.cube.diagonals[i]*wink*(.31+.57*go+.28*raid))
    put(rgb,i,c["egg"],(~f.cube.diagonals[i])*((x[i]*v["side"]>0) & (z[i]>0))*.74*hat)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # A brisk step per bass attack, black nose, rust coat and a pale brush.
    span = (1.12+.26*go+.48*open_+.20*turn)*(.6+.4*min(1.,s.togo/8))
    pos = v["trot"]%(4*span)
    sign = 1 if pos<2*span else -1
    muzzle = span-abs(pos-2*span)
    i = v["front"]
    tail = (muzzle-v["path"])*sign
    length = min(2.90-abs(muzzle), (.82+.52*low)*f.knob["Brush"])
    coat = (tail>0)&(tail<length)
    rgb[i[(tail>-.16)&(tail<length+.12)]] *= .03
    put(rgb,i,c["fox"],coat*(.68+.47*low))
    put(rgb,i,c["egg"],(tail>length*.72)*coat*(.64+.4*b.level))
    put(rgb,i,c["egg"],(abs(tail-.11)<.058)*(.52+.48*b.level))
    # Three lobes, with the centre tooth reaching across all the strips.
    i = v["lintel"]
    centre = (.49,-.12,.24,-.54)[v["squawk"]%4] if up else .53*np.sin(.65*v["tick"])
    d = x[i]-centre
    if scene in (2,4) and up:
        d = abs(x[i])-.43
    red = (abs(d)<.126) | ((abs(abs(d)-.28)<.08)&(y[i]>.86))
    crow = max(h.level, np.exp(-v["crow"]/.45))
    rgb[i[abs(d)<.4]] *= .04
    put(rgb,i,c["comb"],red*(.5+.64*open_+.85*crow))
    put(rgb,i,c["egg"],(abs(d)<.06)*crow*.83)
    rgb *= s.hero_light*min(1.,.20+3*f.energy)*(1+.27*raid)
